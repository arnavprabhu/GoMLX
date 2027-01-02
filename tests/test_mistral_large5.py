# SPDX-License-Identifier: Apache-2.0

import base64
import json
import tempfile
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest
from jinja2 import Template
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from omlx import oq
from omlx.adapter.output_parser import detect_output_parser
from omlx.api.thinking import prompt_opens_thinking
from omlx.api.utils import chat_template_preserves_mid_system
from omlx.cache.paged_ssd_cache import numerics_revision_for_model
from omlx.custom_kernels.nax import is_nax_available
from omlx.engine.vlm import VLMBatchedEngine, _apply_template_thinking_mode
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.mistral_large5 import loading as mistral5_loading
from omlx.patches.mistral_large5 import oq as mistral5_oq
from omlx.patches.mistral_large5 import sparse_mqa as mistral5_sparse_mqa
from omlx.patches.mistral_large5.config import (
    ModelConfig,
    TextConfig,
    VisionConfig,
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
)
from omlx.patches.mistral_large5.gdp import gdp_recurrence
from omlx.patches.mistral_large5.kernels import (
    clamped_relu2_fast,
    rms_norm_gated_64,
    wide_read2_rms_norm,
    wide_read_rms_norm,
    wide_write,
)
from omlx.patches.mistral_large5.model import Model
from omlx.patches.mistral_large5.moe import SwitchClampedReLU2MLP, clamped_relu2
from omlx.patches.mistral_large5.processing import CHAT_TEMPLATE, load_tokenizer
from omlx.patches.mistral_large5.vision import MistralLarge5PatchMerger
from omlx.patches.qwen35_verify_qmm import _is_armed, set_verify_qmm_armed
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig
from omlx.utils.model_loading import cast_bf16_params_to_fp16

NEMOCHONK_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

needs_nax = pytest.mark.skipif(
    not is_nax_available() or mx.default_device() != mx.gpu,
    reason="requires a NAX GPU",
)


def _tiny_config(
    *, with_vision: bool = False, index_topk: int = 8, pattern: str = "M-M*E"
) -> ModelConfig:
    text = TextConfig(
        vocab_size=128,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        rms_norm_eps=1e-5,
        hybrid_layer_pattern=pattern,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        activation_tanh_clamp_scale=16.0,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_latent_size=32,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        use_load_balancing_bias=True,
        router_bias_space="score",
        index_topk=index_topk,
        index_n_heads=2,
        index_head_dim=16,
        unemb_logits_in_fp32=True,
        mtp_config={
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {"topk": index_topk, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
        },
    )
    vis = (
        VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=8,
            image_size=56,
            patch_size=14,
        )
        if with_vision
        else None
    )
    return ModelConfig(text_config=text, vision_config=vis, spatial_merge_size=2)


class _TemplateTok:
    chat_template = CHAT_TEMPLATE
    bos_token = "<s>"
    eos_token = "</s>"

    def apply_chat_template(
        self, messages, *, tokenize=False, add_generation_prompt=False, **kwargs
    ):
        del tokenize, add_generation_prompt
        return Template(CHAT_TEMPLATE).render(
            messages=messages,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **kwargs,
        )


def _greedy_logprobs(model: Model, prompts: list[list[int]], steps: int = 8):
    gen = BatchGenerator(
        VLMModelAdapter(model),
        max_tokens=steps,
        prefill_step_size=64,
        prefill_batch_size=len(prompts),
        completion_batch_size=len(prompts),
        sampler=lambda logprobs: mx.argmax(logprobs, -1),
    )
    try:
        uids = gen.insert(prompts)
        rows: dict[int, list[mx.array]] = {uid: [] for uid in uids}
        while any(len(row) < steps for row in rows.values()):
            for response in gen.next()[1]:
                rows[response.uid].append(response.logprobs)
    finally:
        gen.close()
    return [mx.stack(rows[uid]) for uid in uids]


def test_nemochonk_hybrid_layer_pattern() -> None:
    mixers, ffns = parse_hybrid_layer_pattern(NEMOCHONK_PATTERN)
    assert len(NEMOCHONK_PATTERN) == 72
    assert len(mixers) == 40
    assert mixers.count("linear_attention") == 32
    assert mixers.count("full_attention") == 8
    assert ffns.count("moe") == 28
    assert ffns.count("dense") == 4
    assert ffns.count("none") == 8
    sub_blocks = blocks_of_sublayers(NEMOCHONK_PATTERN)
    assert len(sub_blocks) == 72
    assert sub_blocks[0] == 0 and sub_blocks[1] == 0
    assert sub_blocks[4] == 2 and sub_blocks[5] == 3 and sub_blocks[6] == 3
    assert sub_blocks[-1] == 39


def test_clamped_relu2_bounds() -> None:
    x = mx.array([-100.0, -1.0, 0.0, 2.0, 100.0], dtype=mx.float32)
    y = clamped_relu2(x, clamp_scale=16.0)
    mx.eval(y)
    vals = y.tolist()
    assert vals[0] == 0.0 and vals[1] == 0.0 and vals[2] == 0.0
    assert 3.9 < vals[3] < 4.0
    assert abs(vals[4] - 256.0) < 1e-2


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_fused_kernels_match_pure_mlx_path() -> None:
    mx.random.seed(99)
    streams = mx.random.normal((2, 3, 3, 128)).astype(mx.bfloat16)
    logits = [mx.random.normal((3,)) for _ in range(4)]
    w1, w2 = (mx.random.normal((128,)).astype(mx.bfloat16) for _ in range(2))
    x, gate = (mx.random.normal((2, 4, 256)).astype(mx.bfloat16) for _ in range(2))
    q = mx.random.normal((1, 24, 4, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, 24, 4, 3, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 24, 4, 3, 64)).astype(mx.bfloat16)
    g = mx.exp(-mx.abs(mx.random.normal((1, 24, 4))) * 0.1)
    beta = mx.sigmoid(mx.random.normal((1, 24, 4, 3)))
    state = mx.random.normal((1, 4, 64, 128)) * 0.1
    mask = mx.arange(24)[None] % 3 != 0
    cases = [
        (wide_read_rms_norm, (streams, logits[0], w1, 1e-5)),
        (wide_read2_rms_norm, (streams, logits[0], w1, logits[1], w2, 1e-5)),
        (wide_write, (streams, streams[:, :, 0], logits[2], logits[3], 0.1)),
        (rms_norm_gated_64, (x, gate, mx.concatenate([w1, w2]), 1e-5)),
        (clamped_relu2_fast, (x * 4.0, 16.0)),
        (gdp_recurrence, (q, k, v, g, beta, state, mask)),
        (gdp_recurrence, (q, k, v, g, beta, state, mask, True)),
    ]
    for fn, args in cases:
        assert callable(fn)
        got = fn(*args)
        with mx.stream(mx.cpu):
            ref = fn(*args)
        if not isinstance(got, tuple):
            got, ref = (got,), (ref,)
        for a, b in zip(got, ref):
            assert mx.allclose(
                a.astype(mx.float32), b.astype(mx.float32), rtol=2e-2, atol=2e-2
            ).item(), fn.__name__

    indexer = mistral5_sparse_mqa.MistralLarge5Indexer(
        hidden_size=128, n_heads=4, head_dim=128, topk=512
    )
    k_idx = mx.random.normal((1, 1, 600, 128)).astype(mx.bfloat16)
    for rows in (64, 4):
        q_idx = mx.random.normal((1, rows, 4, 128)).astype(mx.bfloat16)
        w_idx = mx.random.normal((1, rows, 4))
        got = indexer._score_chunk(q_idx, k_idx, w_idx, 600 - rows, None)
        with mx.stream(mx.cpu):
            ref = indexer._score_chunk(q_idx, k_idx, w_idx, 600 - rows, None)
        visible = ref > -1e29
        assert mx.array_equal(got.astype(mx.float32) > -1e29, visible).item()
        scale = mx.max(mx.abs(mx.where(visible, ref, 0))).item()
        err = mx.where(visible, got.astype(mx.float32) - ref, 0)
        assert mx.max(mx.abs(err)).item() <= 2e-2 * scale

    scores = mx.stack([mx.random.permutation(1000) for _ in range(2)])[None]
    picked = mistral5_sparse_mqa._select_topk(scores.astype(mx.float16), 512)
    with mx.stream(mx.cpu):
        expected = mistral5_sparse_mqa._select_topk(scores.astype(mx.float16), 512)
    for row in range(2):
        assert sorted(picked[0, row].tolist()) == sorted(expected[0, row].tolist())


def test_tiny_model_prefill_decode_equivalence_and_sparse_topk() -> None:
    mx.random.seed(123)
    lm = Model(_tiny_config(index_topk=4)).language_model
    mx.eval(lm.parameters())
    tokens = mx.array([[1, 5, 12, 33, 7, 19, 42]], dtype=mx.int32)
    full = lm(tokens, cache=lm.make_cache()).logits[:, 4:, :]
    cache = lm.make_cache()
    lm(tokens[:, :4], cache=cache)
    steps = [lm(tokens[:, pos : pos + 1], cache=cache).logits for pos in range(4, 7)]
    assert mx.max(mx.abs(mx.concatenate(steps, axis=1) - full)).item() < 1e-3


def test_logits_are_projected_in_float32() -> None:
    mx.random.seed(5)
    lm = Model(_tiny_config()).language_model
    assert lm.lm_head is not None
    vocab, hidden = lm.lm_head.weight.shape
    head = nn.Linear(hidden, vocab, bias=False)
    head.weight = head.weight.astype(mx.bfloat16)
    lm.lm_head = nn.QuantizedLinear.from_linear(head, group_size=32, bits=8)
    h = (mx.random.normal((1, 1, hidden)) * 4).astype(mx.bfloat16)
    q = lm.lm_head
    w = mx.dequantize(
        q.weight, q.scales.astype(mx.float32), q.biases.astype(mx.float32), 32, 8
    )
    expected = h.astype(mx.float32) @ w.T
    assert mx.max(mx.abs(lm._project_logits(h) - expected)).item() < 1e-4


@needs_nax
def test_decode_logits_match_fp32_quantized_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = Model(_tiny_config()).language_model
    head = nn.Linear(3072, 4096, bias=False)
    head.set_dtype(mx.bfloat16)
    lm.lm_head = nn.QuantizedLinear.from_linear(head, group_size=64, bits=8)
    lm.eval()
    h = mx.random.normal((1, 5, 3072), key=mx.random.key(17)).astype(mx.bfloat16)
    expected = [lm.lm_head(h[:, :n].astype(mx.float32)) for n in range(1, 6)]
    mx.eval(expected)

    fallback_rows = []
    quantized_call = nn.QuantizedLinear.__call__

    def record_head_fallback(layer, x):
        if layer is lm.lm_head:
            fallback_rows.append(x.shape[1])
        return quantized_call(layer, x)

    monkeypatch.setattr(nn.QuantizedLinear, "__call__", record_head_fallback)
    for n, reference in enumerate(expected, start=1):
        actual = lm._project_logits(h[:, :n])
        assert actual.shape == reference.shape
        assert actual.dtype == mx.float32
        assert mx.array_equal(actual.view(mx.uint8), reference.view(mx.uint8)).item()
    assert fallback_rows == [5]


@needs_nax
def test_decode_switch_mlp_matches_stock_expert_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experts = 12
    switch = SwitchClampedReLU2MLP(768, 4096, experts, clamp_scale=16.0)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    x = mx.random.normal((1, 7, 768), key=mx.random.key(23)).astype(mx.bfloat16)
    indices = ((mx.arange(70).reshape(1, 7, 10) * 7 + 9) % experts).astype(mx.uint32)
    widths = (1, 6)
    expected = []
    for n in widths:
        h = switch.w1(mx.expand_dims(x[:, :n], (-2, -3)), indices[:, :n])
        h = switch.w2(clamped_relu2(h, switch.clamp_scale), indices[:, :n])
        expected.append(h.squeeze(-2))
    mx.eval(expected)

    fallback_slots = []
    w1_type = type(switch.w1)
    switch_call = w1_type.__call__

    def record_w1_fallback(layer, x, ids, sorted_indices=False):
        if layer is switch.w1:
            fallback_slots.append(ids.size)
        return switch_call(layer, x, ids, sorted_indices=sorted_indices)

    switch.eval()
    monkeypatch.setattr(w1_type, "__call__", record_w1_fallback)
    for n, reference in zip(widths, expected):
        actual = switch(x[:, :n], indices[:, :n])
        assert actual.shape == reference.shape
        assert actual.dtype == reference.dtype
        assert mx.array_equal(actual.view(mx.uint8), reference.view(mx.uint8)).item()
    assert fallback_slots == []


@pytest.mark.parametrize("pattern", ["*-*-", "M-M-"])
def test_short_row_batched_with_long_row_matches_alone(pattern: str) -> None:
    mx.random.seed(7)
    model = Model(_tiny_config(pattern=pattern))
    mx.eval(model.parameters())
    long_prompt = mx.random.randint(3, 128, (40,), key=mx.random.key(1)).tolist()
    short_prompt = mx.random.randint(3, 128, (5,), key=mx.random.key(2)).tolist()
    (alone,) = _greedy_logprobs(model, [short_prompt])
    _, batched = _greedy_logprobs(model, [long_prompt, short_prompt])
    assert mx.max(mx.abs(batched - alone)).item() < 1e-4


def test_load_reads_per_path_quantization(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tiny_config()
    model = Model(cfg)
    mxfp4 = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    quantization = {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
        "language_model.lm_head": {"group_size": 64, "bits": 8, "mode": "affine"},
        "language_model.model.layers.2.mlp.switch_mlp.w1": mxfp4,
        "language_model.model.layers.2.mlp.switch_mlp.w2": mxfp4,
    }
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda path, module: hasattr(module, "to_quantized")
        and quantization.get(path, True),
    )
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    (tmp_path / "config.json").write_text(
        json.dumps({**cfg.to_dict(), "quantization": quantization})
    )
    monkeypatch.setattr(mistral5_loading, "load_processor", lambda *a, **k: None)

    loaded, _ = mistral5_loading.load(tmp_path)

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    assert mx.array_equal(loaded(ids).logits, model(ids).logits).item()


def test_load_skips_the_vision_encoder_and_unrequested_mtp(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tiny_config(with_vision=True)
    model = Model(cfg)
    model.language_model.attach_mtp()
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    monkeypatch.setattr(mistral5_loading, "load_processor", lambda *a, **k: None)
    read: list[str] = []
    original_load = mx.load

    def tracked_load(*args, **kwargs):
        values = original_load(*args, **kwargs)
        read.extend(values)
        return values

    monkeypatch.setattr(mx, "load", tracked_load)

    loaded, _ = mistral5_loading.load(tmp_path, load_vision=False)

    assert loaded.vision_tower is None
    assert any(key.startswith("language_model.") for key in read)
    skipped = ("vision_tower.", "multi_modal_projector.", "language_model.mtp.")
    assert not any(key.startswith(skipped) for key in read)
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    assert mx.array_equal(loaded(ids).logits, model(ids).logits).item()


_RELEASE_VOCAB = 128
_RELEASE_SPECIALS = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
]


def _release_params() -> dict:
    dsa = {"topk": 8, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6}
    return {
        "dim": 64,
        "n_layers": 4,
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "vocab_size": _RELEASE_VOCAB,
        "hybrid_layer_pattern": "M-*E",
        "dsa": {**dsa, "sharing": "off,off,full,off"},
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 64,
            "routed_scale": 3.16,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": dsa,
        },
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        "residual": {
            "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}
        },
        "vision_encoder": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 56,
        },
    }


def _release_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {
        "tok_embeddings.weight": (_RELEASE_VOCAB, 64),
        "output.weight": (_RELEASE_VOCAB, 64),
        "norm.weight": (64,),
        "wide_residual_readout.read_logit": (3,),
        "mtp_linear.weight": (64, 128),
        "mtp_norm.weight": (64,),
        "mtp_norm_e.weight": (64,),
        "mtp_norm_h.weight": (64,),
        "layers.0.attention.decay.A_log": (2,),
        "layers.0.attention.decay.dt_bias": (2,),
        "layers.0.attention.o_norm.weight": (64,),
        "layers.1.ffn.ffn.w1.weight": (128, 64),
        "layers.1.ffn.ffn.w2.weight": (64, 128),
        "layers.3.shortcut_moe_reader.read_logit": (3,),
        "vision_encoder.patch_conv.weight": (64, 3, 14, 14),
        "vision_encoder.ln_pre.weight": (64,),
        "patch_merger.merging_layer.weight": (64, 256),
        "pre_mm_projector_norm.weight": (64,),
        "vision_language_adapter.w_in.weight": (64, 64),
        "vision_language_adapter.w_out.weight": (64, 64),
    }
    gdp = {"wq": 64, "wk": 192, "wv": 192, "wo_gate": 64, "w_decay": 2, "w_beta": 6}
    for name, rows in gdp.items():
        shapes[f"layers.0.attention.{name}.weight"] = (rows, 64)
    for name in ("q", "k", "v"):
        shapes[f"layers.0.attention.{name}_conv1d.weight"] = (gdp[f"w{name}"], 4)
    shapes["layers.0.attention.wo.weight"] = (64, 64)
    mqa = {"wq": (64, 64), "wk": (32, 64), "wv": (32, 64), "wo": (64, 64)}
    indexer = {"wq_b": (64, 64), "wk": (32, 64), "weights_proj": (2, 64)}
    moe = {
        "gate.weight": (4, 64),
        "routed_expert_down_proj.weight": (64, 64),
        "routed_expert_norm.weight": (64,),
        "routed_expert_up_proj.weight": (64, 64),
        "shared_experts.w1.weight": (64, 64),
        "shared_experts.w2.weight": (64, 64),
        "shortcut_moe_pre_norm.weight": (64,),
        "ffn_norm.weight": (64,),
    }
    for attention, ffn in (("layers.2", "layers.3"), ("mtp_layers.0", "mtp_layers.0")):
        for name, shape in mqa.items():
            shapes[f"{attention}.attention.{name}.weight"] = shape
        for name, shape in indexer.items():
            shapes[f"{attention}.attention.indexer.{name}.weight"] = shape
        for norm, width in (("k_norm", 32), ("q_input_norm", 64)):
            for part in ("weight", "bias"):
                shapes[f"{attention}.attention.indexer.{norm}.{part}"] = (width,)
        shapes[f"{attention}.attention_norm.weight"] = (64,)
        for name, m_shape in moe.items():
            shapes[f"{ffn}.{name}"] = m_shape
    for layer, kind in (
        ("0", "attention"),
        ("1", "ffn"),
        ("2", "attention"),
        ("3", "ffn"),
    ):
        shapes[f"layers.{layer}.{kind}_norm.weight"] = (64,)
        for part in ("reader.read", "writer.write", "writer.discount.retention"):
            shapes[f"layers.{layer}.{kind}_connection.{part}_logit"] = (3,)
    vision = "vision_encoder.transformer.layers.0"
    for name in ("wq", "wk", "wv", "wo"):
        shapes[f"{vision}.attention.{name}.weight"] = (64, 64)
    for name, shape in (("w1", (128, 64)), ("w2", (64, 128)), ("w3", (128, 64))):
        shapes[f"{vision}.feed_forward.{name}.weight"] = shape
    shapes[f"{vision}.attention_norm.weight"] = (64,)
    shapes[f"{vision}.ffn_norm.weight"] = (64,)
    return shapes


def _write_release(path):
    path.mkdir()
    keys = iter(mx.random.split(mx.random.key(0), 256))
    tensors = {
        name: (0.1 * mx.random.normal(shape, key=next(keys))).astype(mx.bfloat16)
        for name, shape in _release_shapes().items()
    }
    for name in [
        n
        for n, t in tensors.items()
        if t.ndim == 2 and t.shape[1] % 32 == 0 and not n.startswith("vision_encoder.")
    ]:
        rows, cols = tensors[name].shape
        tensors[name.removesuffix("weight") + "qscale_weight"] = mx.ones(
            (rows, cols // 32)
        )
    for layer in ("layers.3", "mtp_layers.0"):
        tensors[f"{layer}.router_biases"] = mx.zeros((4,))
        for expert in range(4):
            for proj in ("w1", "w2"):
                weight = mx.random.normal((64, 64), key=next(keys))
                packed, scales = mx.quantize(
                    weight, group_size=32, bits=4, mode="mxfp4"
                )
                stem = f"{layer}.experts.{expert}.{proj}"
                tensors[f"{stem}.weight"] = packed.view(mx.uint8)
                tensors[f"{stem}.weight_scale"] = scales
    mx.save_safetensors(str(path / "consolidated-00001-of-00001.safetensors"), tensors)
    (path / "params.json").write_text(json.dumps(_release_params()))
    tekken = {
        "config": {
            "pattern": r"\s+|\S+",
            "default_vocab_size": 256 + len(_RELEASE_SPECIALS),
            "default_num_special_tokens": len(_RELEASE_SPECIALS),
        },
        "vocab": [
            {"rank": rank, "token_bytes": base64.b64encode(bytes([rank])).decode()}
            for rank in range(256)
        ],
        "special_tokens": [
            {"rank": rank, "token_str": token, "is_control": True}
            for rank, token in enumerate(_RELEASE_SPECIALS)
        ],
    }
    (path / "tekken.json").write_text(json.dumps(tekken))
    return tensors


def test_oq_builds_load_from_the_release_directory(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "release"
    released = _write_release(source)
    tokens = mx.random.randint(14, _RELEASE_VOCAB, (4, 32), key=mx.random.key(1))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    with pytest.raises(ValueError, match="oQ4 keeps those experts"):
        oq.quantize_oq_streaming(str(source), str(tmp_path / "oq5"), 5)
    image_ids = mx.array([[1, 3, 10, 4, 20]], dtype=mx.int32)
    pixels = mx.random.normal((1, 3, 28, 28), key=mx.random.key(2))
    has_metal = mx.metal.is_available()
    for level, enhanced in ((4, False), (3, has_metal)):
        output = tmp_path / f"oq{level}"
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            level,
            enhanced=enhanced,
            preserve_mtp=True,
            imatrix_num_samples=len(tokens),
            imatrix_seq_length=tokens.shape[1],
        )
        model, processor = mistral5_loading.load(output, load_mtp=True)
        language = model.language_model
        assert language.get_mtp_module() is not None
        assert processor.tokenizer.convert_tokens_to_ids("[IMG]") == 10
        logits = model(image_ids, pixel_values=pixels, image_sizes=[[28, 28]]).logits
        assert mx.all(mx.isfinite(logits)).item()
        mlp = language.model.layers[1].mlp
        assert mlp is not None
        experts = mlp.switch_mlp.w1
        if level == 4:
            packed = mx.stack(
                [released[f"layers.3.experts.{e}.w1.weight"] for e in range(4)]
            )
            assert mx.array_equal(experts.weight.view(mx.uint8), packed).item()
        else:
            assert (experts.bits, experts.mode) == (3, "affine")
            if enhanced:
                report = json.loads((output / "oq_imatrix_report.json").read_text())
                assert report["refine"]["status"] == "done"


def test_oq3_5_keeps_the_oq3_plan_and_the_release_routed_up(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "release"
    _write_release(source)
    tokens = mx.random.randint(14, _RELEASE_VOCAB, (4, 32), key=mx.random.key(1))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    with pytest.raises(ValueError, match="choose oQ3 or a higher level"):
        oq.quantize_oq_streaming(str(source), str(tmp_path / "oq2.5"), 2.5)
    with pytest.raises(ValueError, match="does not support"):
        oq.quantize_oq_streaming(
            str(source), str(tmp_path / "oq3.5h"), 3.5, hadamard=True
        )
    plans = {}
    for level in (3, 3.5):
        output = tmp_path / f"oq{level}"
        oq.quantize_oq_streaming(str(source), str(output), level)
        plans[level] = json.loads((output / "config.json").read_text())["quantization"]
    up = plans[3.5].pop("language_model.model.layers.1.mlp.switch_mlp.w1")
    assert up == {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    assert plans[3.5] == plans[3]


def test_patch_merger_matches_unfold_order() -> None:
    merger = MistralLarge5PatchMerger(_tiny_config(with_vision=True))
    x = mx.arange(16 * 32, dtype=mx.float32).reshape(16, 32)
    merger.merging_layer.weight = mx.eye(32, 32 * 4, dtype=mx.float32)
    out = merger(x, mx.array([[56, 56]]))
    mx.eval(out)
    assert out.shape == (4, 32)
    assert out[0, 0].item() == x[0, 0].item()
    assert out[0, 1].item() == x[1, 0].item()
    assert out[0, 2].item() == x[4, 0].item()
    assert out[0, 3].item() == x[5, 0].item()


def test_output_parser_normalizes_mistral5_think_tokens() -> None:
    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return {"[THINK]": [34], "[/THINK]": [35]}.get(text, [100])

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(
                {34: "[THINK]", 35: "[/THINK]", 100: "hi"}.get(i, "") for i in ids
            )

    tok = _FakeTok()
    factory = detect_output_parser("nemochonk", tok, {"model_type": "mistral_large5"})
    assert factory is not None
    assert factory.kind == "mistral_large5"
    session = factory.create_session(tok)
    assert session.process_token(34).stream_text == "<think>"
    assert session.process_token(100).stream_text == "hi"
    assert session.process_token(35).stream_text == "</think>"


@pytest.mark.parametrize("accepted", [0, 1, 3])
def test_mtp_verify_and_gdp_rollback_matches_clean_decode(accepted: int) -> None:
    mx.random.seed(123)
    lm = Model(_tiny_config()).language_model
    prefix = mx.array([[3, 7, 11]], dtype=mx.int32)
    draft_block = mx.array([[15, 21, 29, 37]], dtype=mx.int32)
    next_tok = mx.array([[42]], dtype=mx.int32)

    spec_cache = lm.make_cache()
    lm(prefix, cache=spec_cache)
    verify_out = lm(draft_block, cache=spec_cache, return_hidden=True)
    lm.rollback_speculative_cache(spec_cache, verify_out.gdn_states, accepted, 4)
    spec_next = lm(next_tok, cache=spec_cache).logits

    ref_cache = lm.make_cache()
    lm(prefix, cache=ref_cache)
    lm(draft_block[:, : accepted + 1], cache=ref_cache)
    ref_next = lm(next_tok, cache=ref_cache).logits

    assert mx.max(mx.abs(spec_next - ref_next)).item() < 1e-4


def test_gdp_prefill_conv_state_does_not_hold_the_chunk() -> None:
    lm = Model(_tiny_config()).language_model
    attn = lm.model.layers[0].self_attn
    cache = lm.make_cache()[0]
    x = mx.random.normal((1, 4096, attn.hidden_size), key=mx.random.key(3))
    mx.eval(lm.parameters(), x)
    mx.eval(attn(x, cache=cache), cache[0], cache[1])
    del x
    mx.synchronize()
    state_bytes = cache[0].nbytes
    before = mx.get_active_memory()
    cache[0] = None
    mx.synchronize()
    assert before - mx.get_active_memory() < 2 * state_bytes


@needs_nax
def test_gdp_decode_compile_preserves_verify_mode_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = Model(_tiny_config(pattern="M-")).language_model
    lm.set_dtype(mx.bfloat16)
    projection = lm.layers[0].self_attn.wqkv_gate
    linear_call = nn.Linear.__call__
    timed = set()

    def project(layer, x):
        y = linear_call(layer, x)
        if layer is projection and _is_armed():
            if x.shape not in timed:
                timed.add(x.shape)
                mx.eval(layer.weight)
            return y + mx.array(0.25, dtype=y.dtype)
        return y

    monkeypatch.setattr(nn.Linear, "__call__", project)
    prefix = mx.array([[3, 7, 11, 13, 17]], dtype=mx.int32)
    draft = mx.array([[15, 21, 29, 37]], dtype=mx.int32)
    next_token = mx.array([[42]], dtype=mx.int32)

    def replay(armed):
        cache = lm.make_cache()
        mx.eval(lm(prefix, cache=cache).logits)
        set_verify_qmm_armed(armed)
        try:
            verify = lm(draft, cache=cache, return_hidden=True, n_confirmed=1)
        finally:
            set_verify_qmm_armed(False)
        result = [verify.logits, verify.hidden_states]
        result.extend(
            value
            for _, value in tree_flatten(verify.gdn_states)
            if isinstance(value, mx.array)
        )
        mx.eval(result)
        lm.rollback_speculative_cache(cache, verify.gdn_states, 1, draft.shape[1])
        result.extend(cache[0].cache)
        result.append(lm(next_token, cache=cache).logits)
        mx.eval(result)
        return result

    lm.train()
    expected = {armed: replay(armed) for armed in (True, False)}
    assert not mx.array_equal(expected[True][0], expected[False][0]).item()

    compile_modes = set()
    compile_graph = mx.compile

    def record_compile(fun, *args, **kwargs):
        compile_modes.add(_is_armed())
        return compile_graph(fun, *args, **kwargs)

    lm.eval()
    timed.clear()
    monkeypatch.setattr(mx, "compile", record_compile)
    for armed in (True, False, True):
        actual, reference = replay(armed), expected[armed]
        assert len(actual) == len(reference)
        for a, b in zip(actual, reference):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
    assert compile_modes == {True, False}

    projection.update({"weight": mx.zeros_like(projection.weight)})
    lm.train()
    updated = replay(True)
    assert not mx.array_equal(updated[0], expected[True][0]).item()
    lm.eval()
    for a, b in zip(replay(True), updated):
        assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()


@pytest.mark.parametrize(
    ("head_dim", "q_len", "kv_len", "topk"), [(64, 20, 40, 16), (256, 64, 96, 64)]
)
def test_sparse_mqa_gathered_matches_dense_masked_sdpa(
    head_dim: int, q_len: int, kv_len: int, topk: int
) -> None:
    mx.random.seed(37)
    cfg = TextConfig(
        hidden_size=128,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=head_dim,
        intermediate_size=256,
        hybrid_layer_pattern="*",
        index_topk=topk,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)

    for batch in (1, 2):
        q = mx.random.normal((batch, 16, q_len, head_dim)).astype(mx.bfloat16)
        k = mx.random.normal((batch, 1, kv_len, head_dim)).astype(mx.bfloat16)
        v = mx.random.normal((batch, 1, kv_len, head_dim)).astype(mx.bfloat16)
        q_pos = mx.arange(kv_len - q_len, kv_len, dtype=mx.int32)[None, :, None]
        rand_scores = mx.random.normal((batch, q_len, kv_len))
        rand_scores = mx.where(
            mx.arange(kv_len)[None, None, :] <= q_pos, rand_scores, -1e9
        )
        idx = mx.argpartition(-rand_scores, kth=topk - 1, axis=-1)[..., :topk].astype(
            mx.int32
        )
        valid = idx <= q_pos

        got = attn._sparse_mqa(q, k, v, idx, None)
        sel_mask = mx.zeros((batch, q_len, kv_len), dtype=mx.bool_)
        b_i = mx.arange(batch, dtype=mx.int32)[:, None, None]
        l_i = mx.arange(q_len, dtype=mx.int32)[None, :, None]
        sel_mask = sel_mask.at[b_i, l_i, idx].add(valid)
        ref = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=attn.scale, mask=sel_mask[:, None, :, :]
        )
        diff = mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()
        assert diff < 2e-2


@pytest.mark.parametrize(
    ("dtype", "expected_bits"),
    [(mx.float16, 0xFBFF), (mx.bfloat16, 0xFF7F)],
)
def test_indexer_16bit_sentinels_are_finite_and_clamped(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, expected_bits: int
) -> None:
    from omlx.patches.mistral_large5.kernels import (
        indexer_mask_sentinel,
        indexer_scores_h4_d128,
    )

    assert indexer_mask_sentinel(dtype) == float(mx.finfo(dtype).min)
    assert indexer_mask_sentinel(mx.float32) == -float("inf")

    mx.random.seed(41)
    lc, kv_len, q_offset = 4, 16, 4
    q = mx.random.normal((1, lc, 4, 128)).astype(dtype)
    k = mx.random.normal((1, 1, kv_len, 128)).astype(dtype)
    w = (mx.random.normal((1, lc, 4)) * 1e4).astype(mx.float32)

    scores_k = indexer_scores_h4_d128(
        q, k, w, q_offset, out_dtype=dtype, sentinel=indexer_mask_sentinel(dtype)
    )
    mx.eval(scores_k)
    assert scores_k.dtype == dtype
    assert not bool(mx.any(mx.isinf(scores_k)).item())
    assert not bool(mx.any(mx.isnan(scores_k)).item())
    for row in range(lc):
        future = scores_k[0, row, q_offset + row + 1 :].view(mx.uint16)
        assert future.size > 0 and bool(mx.all(future == expected_bits).item())

    indexer = mistral5_sparse_mqa.MistralLarge5Indexer(
        hidden_size=128, n_heads=4, head_dim=128, topk=512
    )
    add_mask = (mx.random.normal((1, 1, lc, kv_len)) * 1e4).astype(mx.float32)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(
        mistral5_sparse_mqa.index_fast, "is_native_available", lambda: True
    )
    monkeypatch.setattr(mistral5_sparse_mqa, "is_nax_available", lambda: False)
    scores_chunk = indexer._score_chunk(q, k, w, q_offset, add_mask)
    mx.eval(scores_chunk)
    assert scores_chunk.dtype == dtype
    assert not bool(mx.any(mx.isinf(scores_chunk)).item())
    assert not bool(mx.any(mx.isnan(scores_chunk)).item())
    for row in range(lc):
        future = scores_chunk[0, row, q_offset + row + 1 :].view(mx.uint16)
        assert future.size > 0 and bool(mx.all(future == expected_bits).item())


@pytest.mark.parametrize(
    ("q_len", "kv_len", "topk"),
    [(1, 24, 16), (10, 32, 16), (64, 80, 32)],
)
@pytest.mark.parametrize("mask_dtype", [mx.bool_, mx.float32, mx.float16])
def test_sparse_mqa_4d_boolean_and_additive_float_masks(
    q_len: int, kv_len: int, topk: int, mask_dtype: mx.Dtype
) -> None:
    mx.random.seed(53)
    cfg = TextConfig(
        hidden_size=128,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=64,
        intermediate_size=256,
        hybrid_layer_pattern="*",
        index_topk=topk,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)

    for batch in (1, 2):
        q = mx.random.normal((batch, 16, q_len, 64)).astype(mx.bfloat16)
        k = mx.random.normal((batch, 1, kv_len, 64)).astype(mx.bfloat16)
        v = mx.random.normal((batch, 1, kv_len, 64)).astype(mx.bfloat16)
        q_pos = mx.arange(kv_len - q_len, kv_len, dtype=mx.int32)[None, :, None]
        rand_scores = mx.where(
            mx.arange(kv_len)[None, None, :] <= q_pos,
            mx.random.normal((batch, q_len, kv_len)),
            -1e9,
        )
        rand_scores = rand_scores.at[:, :, 0].add(1e6)
        idx = mx.argpartition(-rand_scores, kth=topk - 1, axis=-1)[..., :topk].astype(
            mx.int32
        )
        valid = idx <= q_pos
        sel_mask = mx.zeros((batch, q_len, kv_len), dtype=mx.bool_)
        b_i = mx.arange(batch, dtype=mx.int32)[:, None, None]
        l_i = mx.arange(q_len, dtype=mx.int32)[None, :, None]
        sel_mask = sel_mask.at[b_i, l_i, idx].add(valid)

        if mask_dtype == mx.bool_:
            mask = mx.random.uniform(shape=(batch, 1, q_len, kv_len)) > 0.25
            mask = mask.at[:, :, :, 0].add(True)
            dense_mask = sel_mask[:, None, :, :] & mask
        else:
            mask = (mx.random.normal((batch, 1, q_len, kv_len)) * 0.5).astype(
                mask_dtype
            )
            dense_mask = mx.where(
                sel_mask[:, None, :, :],
                mask.astype(mx.float32),
                mx.array(-mx.inf, dtype=mx.float32),
            )

        got = attn._sparse_mqa(q, k, v, idx, mask)
        ref = mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32),
            k.astype(mx.float32),
            v.astype(mx.float32),
            scale=attn.scale,
            mask=dense_mask,
        )
        max_diff = mx.max(mx.abs(got.astype(mx.float32) - ref))
        assert bool((max_diff < 2e-2).item())


def test_sparse_mqa_nax_supports_rejects_invalid_layouts_and_dtypes() -> None:
    from omlx.patches.mistral_large5 import sparse_mqa_nax

    q_ok = mx.zeros((1, 16, 64, 256), dtype=mx.bfloat16)
    k_ok = mx.zeros((1, 1, 96, 256), dtype=mx.bfloat16)
    v_ok = mx.zeros((1, 1, 96, 256), dtype=mx.bfloat16)
    idx_ok = mx.zeros((1, 64, 64), dtype=mx.int32)

    assert sparse_mqa_nax.supports(q_ok, k_ok, v_ok, idx_ok) is True
    assert sparse_mqa_nax.supports(q_ok, k_ok, v_ok.astype(mx.float16), idx_ok) is False
    assert sparse_mqa_nax.supports(q_ok, k_ok, v_ok.astype(mx.float32), idx_ok) is False
    assert (
        sparse_mqa_nax.supports(
            q_ok, mx.zeros((1, 1, 96, 128), dtype=mx.bfloat16), v_ok, idx_ok
        )
        is False
    )
    assert (
        sparse_mqa_nax.supports(
            q_ok, k_ok, mx.zeros((1, 2, 96, 256), dtype=mx.bfloat16), idx_ok
        )
        is False
    )
    assert (
        sparse_mqa_nax.supports(
            q_ok, mx.zeros((2, 1, 96, 256), dtype=mx.bfloat16), v_ok, idx_ok
        )
        is False
    )
    assert (
        sparse_mqa_nax.supports(
            q_ok, k_ok, mx.zeros((2, 1, 96, 256), dtype=mx.bfloat16), idx_ok
        )
        is False
    )
    assert (
        sparse_mqa_nax.supports(q_ok, k_ok, v_ok, mx.zeros((2, 64, 64), dtype=mx.int32))
        is False
    )
    assert (
        sparse_mqa_nax.supports(
            q_ok, k_ok, v_ok, mx.zeros((1, 64, 64, 1), dtype=mx.int32)
        )
        is False
    )


@pytest.mark.parametrize(
    ("kwargs", "effort"),
    [
        ({"enable_thinking": False}, "low"),
        ({"reasoning_effort": "none"}, "low"),
        ({"reasoning_effort": "minimal"}, "low"),
        ({"enable_thinking": False, "reasoning_effort": "off"}, "low"),
        ({"reasoning_effort": "medium"}, "high"),
        ({"reasoning_effort": "xhigh"}, "max"),
    ],
)
def test_reasoning_effort_renders_a_trained_level(kwargs, effort) -> None:
    _apply_template_thinking_mode("mistral_large5", kwargs)
    prompt = _TemplateTok().apply_chat_template(
        [{"role": "user", "content": "hi"}], **kwargs
    )
    assert (
        prompt
        == f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS][INST]hi[/INST]'
    )


def test_chat_template_keeps_mid_system_and_history_prefix() -> None:
    tok = _TemplateTok()
    assert chat_template_preserves_mid_system(
        tok, preceding_role="user", placement="tail"
    )
    assert chat_template_preserves_mid_system(
        tok, preceding_role="tool", placement="tail"
    )

    t1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
        {"role": "system", "content": "reminder"},
        {"role": "user", "content": "next"},
    ]
    assert tok.apply_chat_template(t2).startswith(tok.apply_chat_template(t1))


def test_scheduler_hot_cache_only_prefix_hit_mistral_large5() -> None:
    cfg = _tiny_config(with_vision=False, index_topk=8)
    model = Model(cfg)
    adapter = VLMModelAdapter(model)

    class _FakeTok:
        eos_token_id = 2
        eos_token_ids = {2}

        def encode(self, text: str, **kw):
            del kw
            return [int(x) for x in text.split()]

        def decode(self, ids, **kw):
            del kw
            return " ".join(str(i) for i in ids)

    with tempfile.TemporaryDirectory() as td:
        sc = SchedulerConfig(
            paged_cache_block_size=256,
            max_num_seqs=2,
            paged_ssd_cache_dir=td,
            hot_cache_only=True,
            hot_cache_max_size=256 * 1024 * 1024,
            completion_batch_size=2,
            prefill_step_size=512,
        )
        sched = Scheduler(adapter, _FakeTok(), sc)

        p1 = [10 + (i % 100) for i in range(2100)]
        r1 = Request(
            request_id="ml5-t1",
            prompt=" ".join(str(x) for x in p1),
            prompt_token_ids=p1,
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        sched.add_request(r1)
        while not r1.is_finished():
            sched.step()
        assert r1.cached_tokens == 0

        p2 = p1 + [50, 51, 52, 53]
        r2 = Request(
            request_id="ml5-t2",
            prompt=" ".join(str(x) for x in p2),
            prompt_token_ids=p2,
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        sched.add_request(r2)
        while not r2.is_finished():
            sched.step()
        assert r2.cached_tokens == 2099


class _SpaceTok:
    eos_token_id = 2
    eos_token_ids = {2}

    def encode(self, text: str, **kw):
        del kw
        return [int(x) for x in text.split()]

    def decode(self, ids, **kw):
        del kw
        return " ".join(str(i) for i in ids)


def _run_rounds(model: Model, cache_dir: str, rounds: list[list[int]], *, keep: bool):
    sched = Scheduler(
        VLMModelAdapter(model),
        _SpaceTok(),
        SchedulerConfig(
            paged_cache_block_size=256,
            max_num_seqs=2,
            paged_ssd_cache_dir=cache_dir,
            hot_cache_only=True,
            hot_cache_max_size=256 * 1024 * 1024,
            completion_batch_size=2,
            prefill_step_size=512,
        ),
    )
    rebuilds = []
    assert sched.block_aware_cache is not None
    rebuild = sched.block_aware_cache.reconstruct_cache

    def _record_rebuild(table, **kw):
        rebuilds.append(table.num_tokens)
        return rebuild(table, **kw)

    sched.block_aware_cache.reconstruct_cache = _record_rebuild
    prompts = [
        [10 + (i % 100) for i in range(700)],
        [90 - (i % 70) for i in range(650)],
    ]
    reply_tokens = [4, 9]
    turns = []
    try:
        for n, group in enumerate(rounds):
            if not keep:
                sched._kept_turn_cache = None
            requests = [
                Request(
                    request_id=f"round-{n}-conversation-{c}",
                    prompt=" ".join(str(t) for t in prompts[c]),
                    prompt_token_ids=list(prompts[c]),
                    sampling_params=SamplingParams(
                        max_tokens=reply_tokens[c], temperature=0.0
                    ),
                )
                for c in group
            ]
            for request in requests:
                sched.add_request(request)
            while (
                any(not request.is_finished() for request in requests)
                or sched._pending_async_removes
            ):
                sched.step()
            for c, request in zip(group, requests):
                turns.append((c, request.cached_tokens, list(request.output_token_ids)))
                prompts[c] += list(request.output_token_ids) + [50 + n, 51, 52, 53]
    finally:
        sched.shutdown()
    return turns, rebuilds


@pytest.mark.parametrize(
    ("rounds", "kept_turns"),
    [
        ([[0], [0], [0]], 2),
        ([[0], [0], [1], [0]], 1),
        ([[0, 1], [0, 1], [1], [1, 0], [0, 1], [1, 0]], None),
    ],
)
def test_scheduler_hands_a_finished_turn_its_cache_on_the_next_turn(
    tmp_path, rounds, kept_turns
) -> None:
    mx.random.seed(7)
    model = Model(_tiny_config(with_vision=False, index_topk=8))
    model.language_model.attach_mtp()
    model.language_model.configure_mtp(True)
    mx.eval(model.parameters())

    from_blocks, block_rebuilds = _run_rounds(
        model, str(tmp_path / "blocks"), rounds, keep=False
    )
    kept, kept_rebuilds = _run_rounds(model, str(tmp_path / "kept"), rounds, keep=True)

    assert sum(cached > 0 for _, cached, _ in from_blocks) == len(block_rebuilds)
    assert kept == from_blocks
    saved = len(block_rebuilds) - len(kept_rebuilds)
    assert saved == kept_turns if kept_turns is not None else saved > 0


def test_vlm_prompt_formatting_preserves_text_prefix_for_image_turns() -> None:
    tok = _TemplateTok()
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng.__dict__.update(
        _tokenizer=tok,
        _processor=SimpleNamespace(tokenizer=tok),
        _vlm_model=SimpleNamespace(config=_tiny_config(with_vision=True)),
        _model_type="mistral_large5",
        _enable_thinking=None,
    )

    tools = [{"type": "function", "function": {"name": "Read", "parameters": {}}}]
    t1: list[dict] = [
        {"role": "system", "content": "You are Claude Code."},
        {"role": "user", "content": "Read diagram.png"},
        {
            "role": "assistant",
            "reasoning_content": "reading file",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.png"}}}
            ],
        },
        {"role": "tool", "content": "Image loaded"},
    ]
    t2: list[dict] = t1 + [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,xxx"},
                },
                {"type": "text", "text": "What is in this diagram?"},
            ],
        }
    ]

    p_text = eng._apply_chat_template(t1, tools=tools, add_generation_prompt=True)
    fmt_msgs, img_ranges = eng._format_messages_for_vlm_template(
        t2,
        num_images=1,
        num_audios=0,
        num_videos=0,
    )
    tpl_target = eng._chat_template_target("mistral_large5")
    p_vlm = tpl_target.apply_chat_template(
        fmt_msgs,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
    )
    assert tpl_target is tok
    assert img_ranges == [(4, 1)]
    assert p_vlm.startswith(p_text)
    assert "[IMG]What is in this diagram?" in p_vlm
    p_prefix = tpl_target.apply_chat_template(
        fmt_msgs[: img_ranges[0][0]],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    assert p_prefix == p_text


def test_snapshot_rollback_all_accept_lengths_matches_serial() -> None:
    """Force rejection at every accept length (0, 1, 2) for depth=3 (block_size=4)
    and verify conv_state, GDP state, cache offsets, and subsequent decode logits
    match serial decoding."""
    from omlx.patches.mistral_large5.language import LanguageModel

    mx.random.seed(7)
    cfg = _tiny_config(with_vision=False).text_config
    lm = LanguageModel(cfg)
    mx.eval(lm.parameters())

    prompt = mx.array([[1, 4, 7, 11, 15]], dtype=mx.int32)
    block = [21, 22, 23, 24]  # block_size = 4 (depth = 3)
    follow = [31, 32]

    for accepted in (0, 1, 2):
        # 1. Speculative verify + snapshot rollback + 2 follow-up decode steps
        spec_cache = lm.make_cache()
        _ = lm(prompt, cache=spec_cache)
        mx.eval(spec_cache)

        v_out = lm(
            mx.array([block], dtype=mx.int32), cache=spec_cache, return_hidden=True
        )
        mx.eval(v_out.logits, spec_cache)
        assert v_out.gdn_states is not None and len(v_out.gdn_states) > 0
        assert all(entry[0] == "snapshot" for entry in v_out.gdn_states)

        lm.rollback_speculative_cache(
            spec_cache, v_out.gdn_states, accepted, block_size=len(block)
        )
        mx.eval(spec_cache)

        spec_logits = []
        for tok in follow:
            o = lm(mx.array([[tok]], dtype=mx.int32), cache=spec_cache)
            mx.eval(o.logits)
            spec_logits.append(o.logits)

        # 2. Pure serial decoding over the exact confirmed prefix + follow-up tokens
        ser_cache = lm.make_cache()
        _ = lm(prompt, cache=ser_cache)
        for tok in block[: accepted + 1]:
            _ = lm(mx.array([[tok]], dtype=mx.int32), cache=ser_cache)
        ser_logits = []
        for tok in follow:
            o = lm(mx.array([[tok]], dtype=mx.int32), cache=ser_cache)
            mx.eval(o.logits)
            ser_logits.append(o.logits)

        mx.eval(spec_cache, ser_cache)

        # Verify cache states (conv_state, GDP recurrent state, and offsets) match
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

        gdp_checked = 0
        kv_checked = 0
        for sc, rc in zip(spec_cache, ser_cache):
            if isinstance(sc, ArraysCache):
                gdp_checked += 1
                conv_diff = mx.max(
                    mx.abs(sc[0].astype(mx.float32) - rc[0].astype(mx.float32))
                ).item()
                gdp_diff = mx.max(
                    mx.abs(sc[1].astype(mx.float32) - rc[1].astype(mx.float32))
                ).item()
                assert conv_diff < 1e-4, f"accepted={accepted} conv_diff={conv_diff}"
                assert gdp_diff < 1e-4, f"accepted={accepted} gdp_diff={gdp_diff}"
            elif isinstance(sc, KVCache):
                kv_checked += 1
                assert sc.offset == rc.offset
            elif isinstance(sc, CacheList):
                for s_sub, r_sub in zip(sc.caches, rc.caches):
                    kv_checked += 1
                    assert s_sub.offset == r_sub.offset
        assert gdp_checked > 0 and kv_checked > 0

        # Verify follow-up decode logits match serial decode
        for step_idx, (sl, rl) in enumerate(zip(spec_logits, ser_logits)):
            diff = mx.max(mx.abs(sl.astype(mx.float32) - rl.astype(mx.float32))).item()
            assert diff < 1e-3, f"accepted={accepted} step={step_idx} logit_diff={diff}"


def test_mistral_large5_routes_metal_kernels_through_shared_metal() -> None:
    """All Metal/NAX kernels in mistral_large5 must go through _shared_metal."""
    from pathlib import Path

    pkg_dir = (
        Path(__file__).resolve().parents[1] / "omlx" / "patches" / "mistral_large5"
    )
    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert "mx.fast.metal_kernel" not in text, f"raw metal_kernel in {path.name}"
        assert "mx.eval(picks[-1])" not in text, f"loop GPU sync in {path.name}"
        assert (
            "positions.tolist()" not in text
        ), f"positions.tolist() sync in {path.name}"


def test_mistral_large5_lazy_imports_avoid_eager_mlx_vlm_and_transformers() -> None:
    """No mistral_large5 module may import mlx_vlm or transformers at module top level."""
    import ast
    from pathlib import Path

    pkg_dir = (
        Path(__file__).resolve().parents[1] / "omlx" / "patches" / "mistral_large5"
    )
    for path in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in (
                        "mlx_vlm",
                        "transformers",
                    ), f"Top-level import {alias.name} in {path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in (
                    "mlx_vlm",
                    "transformers",
                ), f"Top-level from {node.module} import in {path.name}"


def test_oqh_remains_v1_without_trellis() -> None:
    """GoMLX keeps oQh at FORMAT_VERSION = 1 without mistral_large5 trellis."""
    from omlx.oqh import format as oqh_format
    from omlx.oqh import targets as oqh_targets

    assert oqh_format.FORMAT_VERSION == 1
    assert not oqh_targets.supports({"model_type": "mistral_large5"})


def test_mistral5_prompt_uses_native_think_ids(tmp_path) -> None:
    backend = Tokenizer(WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>"))
    boundaries = ["[/INST]", "[/TOOL_RESULTS]", "[/SYSTEM_PROMPT]"]
    backend.add_special_tokens(["[THINK]", "[/THINK]", *boundaries])
    backend.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load_tokenizer(tmp_path)

    assert prompt_opens_thinking(tokenizer, "[THINK]a") == (True, "<think>")
    assert prompt_opens_thinking(tokenizer, "[THINK]a[/THINK]") == (False, "<think>")
    for boundary in boundaries:
        assert not prompt_opens_thinking(tokenizer, "[THINK]" + boundary)[0]


def test_fp16_recast_keeps_image_features_finite() -> None:
    model = Model(_tiny_config(with_vision=True))
    assert model.vision_tower is not None
    down_proj = model.vision_tower.transformer.layers[-1].feed_forward.down_proj
    down_proj.weight = mx.full(down_proj.weight.shape, 6e4)
    model.set_dtype(mx.bfloat16)
    ids = mx.array([[10, 10, 10, 10, 1]])
    pixels = mx.random.normal((1, 3, 56, 56))
    before = model.get_input_embeddings(ids, pixels, image_sizes=[(56, 56)])

    cast_bf16_params_to_fp16(model)
    after = model.get_input_embeddings(ids, pixels, image_sizes=[(56, 56)])

    assert mx.allclose(after.inputs_embeds, before.inputs_embeds, atol=1e-2)
    assert numerics_revision_for_model(model) == "fp16-recast-lm"


def test_stacked_images_are_encoded_one_at_a_time() -> None:
    model = Model(_tiny_config(with_vision=True))
    img = model.config.image_token_index
    pixels = mx.random.normal((2, 3, 56, 56), key=mx.random.key(0))
    sizes = mx.array([[56, 56], [28, 56]])
    alone = [
        model.get_input_embeddings(
            mx.array([[img] * count]),
            pixel_values=pixels[i : i + 1],
            image_sizes=sizes[i : i + 1],
        ).inputs_embeds
        for i, count in enumerate((4, 2))
    ]
    tower = model.vision_tower
    assert tower is not None
    batches: list[int] = []

    def tracked_tower(x, **kwargs):
        batches.append(x.shape[0])
        return tower(x, **kwargs)

    model_any: Any = model
    model_any.vision_tower = tracked_tower

    stacked = model.get_input_embeddings(
        mx.array([[img] * 6]), pixel_values=pixels, image_sizes=sizes
    ).inputs_embeds

    assert batches == [1, 1]
    assert mx.array_equal(stacked, mx.concatenate(alone, axis=1)).item()


def test_merge_image_features_preserves_bf16_values() -> None:
    image_token = 9
    input_ids = mx.array([[1, 1, 1], [9, 1, 9], [1, 9, 1]])
    inputs_embeds = mx.ones((3, 3, 1), dtype=mx.bfloat16)
    image_features = mx.array([[1 / 512], [2], [3]], dtype=mx.bfloat16)

    merged = Model._merge_image_features(
        image_token, image_features, inputs_embeds, input_ids
    )

    assert merged.dtype == mx.bfloat16
    assert merged.squeeze(-1).tolist() == [[1, 1, 1], [1 / 512, 1, 2], [1, 3, 1]]
    assert mx.all(inputs_embeds == 1).item()


def test_preserve_thinking_false_drops_history_and_stays_append_only() -> None:
    tok = _TemplateTok()
    t1 = [{"role": "user", "content": "hi"}]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": [
                {"type": "thinking", "thinking": "more"},
                {"type": "text", "text": "answer"},
            ],
        },
        {"role": "tool", "content": "ok"},
    ]
    t3 = t2 + [{"role": "user", "content": "automated notice"}]
    kept = tok.apply_chat_template(t2)
    assert "[THINK]plan[/THINK][THINK]more[/THINK]answer" in kept
    assert tok.apply_chat_template(t2, preserve_thinking=True) == kept

    p1, p2, p3 = (
        tok.apply_chat_template(t, preserve_thinking=False) for t in (t1, t2, t3)
    )
    assert p2 == p1 + "answer</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]"
    assert p3 == p2 + "[INST]automated notice[/INST]"


def test_load_tokenizer_replaces_the_first_shipped_template_in_memory(tmp_path) -> None:
    Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")).save(
        str(tmp_path / "tokenizer.json")
    )
    first = "".join(
        line
        for line in CHAT_TEMPLATE.splitlines(keepends=True)
        if "set keep_thinking" not in line
    ).replace("keep_thinking and ", "")
    path = tmp_path / "chat_template.jinja"
    path.write_text(first, encoding="utf-8")
    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.chat_template == CHAT_TEMPLATE
    assert path.read_text(encoding="utf-8") == first

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "reasoning_content": "old", "content": "answer"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "reasoning_content": "now", "content": "partial"},
        ],
        tokenize=False,
        continue_final_message=True,
        preserve_thinking=False,
    )
    assert prompt.endswith(
        "[INST]hi[/INST]answer[INST]next[/INST][THINK]now[/THINK]partial"
    )

    path.write_text(first + "custom", encoding="utf-8")
    assert load_tokenizer(tmp_path).chat_template == first + "custom"


def test_snap_to_fp8_rounds_to_nearest_even_e4m3() -> None:
    row = [1.0625, 1.1875, -0.0, 500.0, 0.0029296875, 0.0107421875] + [0.0] * 26
    expected = [1.0, 1.25, -0.0, 448.0, 0.00390625, 0.01171875] + [0.0] * 26
    weight = mx.array([row, [2 * v for v in row]], dtype=mx.bfloat16)
    want = mx.array([expected, [2 * v for v in expected]], dtype=mx.bfloat16)
    for scale in (mx.array([[1.0], [2.0]]), mx.array([[127], [128]], dtype=mx.uint8)):
        got = mistral5_oq.snap_to_fp8(weight, scale)
        assert mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item()


def test_oq_replay_snaps_qscaled_weights_like_eager_sanitize(tmp_path) -> None:
    source = tmp_path / "release"
    released = _write_release(source)
    config = mistral5_oq.release_config(source)
    sanitize = mistral5_oq.sanitizer(config, text_only=False)
    index = oq._LazyTensorIndex(oq._source_weight_files(source), config=config)
    plan = oq._DiscoveredPlan(oq._discover_sanitize_plan(sanitize, index), index)
    raw = {k: v for k, v in released.items() if ".experts." not in k}
    unsnapped = sanitize({k: v for k, v in raw.items() if "qscale" not in k})
    changed = 0
    for key, value in sanitize(raw).items():
        assert mx.array_equal(plan.pop(key), value).item(), key
        changed += not mx.array_equal(value, unsnapped[key]).item()
    assert changed


def test_oq_calibration_skips_lm_head_and_releases_embed_tokens(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "release"
    _write_release(source)
    tokens = mx.random.randint(14, _RELEASE_VOCAB, (2, 16), key=mx.random.key(3))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    popped, embed_sizes = [], []
    pop, forward = oq._DiscoveredPlan.pop, mistral5_oq._forward

    def record_pop(plan, key):
        popped.append(key)
        return pop(plan, key)

    def record_forward(language, *args):
        embed_sizes.append(language.model.embed_tokens.weight.size)
        return forward(language, *args)

    monkeypatch.setattr(oq._DiscoveredPlan, "pop", record_pop)
    monkeypatch.setattr(mistral5_oq, "_forward", record_forward)
    entries, _ = mistral5_oq.collect_checkpoint_imatrix(
        source,
        mistral5_oq.release_config(source),
        calib_dataset="unused",
        num_samples=len(tokens),
        seq_length=tokens.shape[1],
        progress_callback=None,
        progress_start=0.0,
        progress_end=1.0,
    )
    assert "language_model.model.embed_tokens.weight" in popped
    assert "language_model.lm_head.weight" not in popped
    assert embed_sizes == [0, 0]
    assert entries["language_model.lm_head"].counts[0] == tokens.size


@pytest.mark.parametrize(("block", "resident"), [(200, 1010), (3000, 3010)])
def test_oq_calibration_bytes_count_embedding_or_largest_block(block, resident) -> None:
    sizes = {
        "tok_embeddings.weight": 1000,
        "output.weight": 5000,
        "norm.weight": 10,
        "layers.0.attention.wq.weight": block,
        "layers.2.attention.wq.weight": 100,
    }
    index = SimpleNamespace(
        _index={key: (None, None, 0, size, None, None) for key, size in sizes.items()}
    )
    config = {"text_config": {"hybrid_layer_pattern": "M-*E"}}
    assert mistral5_oq.calibration_bytes(index, config) == resident
