# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 8: Quantization & Custom Kernels (Families 8.1-8.4)."""

from __future__ import annotations

import io
import json
import shutil
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from omlx import oq
from omlx.gguf import (
    GgufError,
    _Reader,
    file_kind,
    find_models,
    is_split_variant,
    projector_rank,
    split_file_groups,
)
from omlx.model_discovery import VLM_NATIVE_TEXT_MODEL_TYPES, detect_model_type
from omlx.model_settings import QWEN4_EXP_MODEL_TYPES
from omlx.oq import (
    OQImatrixCollector,
    OQImatrixEntry,
    _TrackedTensor,
    resolve_output_name,
    universal_quant_predicate,
    validate_gemma4_assistant_pair,
)
from omlx.oqh.quantize import dequantize, quantize
from omlx.sym_block_int import (
    SymBlockLinear,
    SymSwitchLinear,
    compute_block_hessian,
    fast,
    pack_sym_weights,
)


# ---------------------------------------------------------------------------
# Family 8.1: oQ/oQh/SymBlock Quantization Plan, Sanitization & MTP Merge
# ---------------------------------------------------------------------------


@settings(max_examples=8)
@given(
    out_dim=st.sampled_from([64, 128]),
    in_dim=st.sampled_from([128, 256]),
    bits=st.sampled_from([4, 6, 8]),
    oq_level=st.sampled_from([3, 4, 5, 6, 8]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oqh_quantize_dequantize_and_pack_sym_weights_invariants(
    out_dim: int,
    in_dim: int,
    bits: int,
    oq_level: int,
    seed: int,
) -> None:
    mx.random.seed(seed)
    w = mx.random.normal((out_dim, in_dim), dtype=mx.float32) * 0.1
    packed, scales = pack_sym_weights(w, bits=bits, hadamard=True, mse_clip=True)
    mx.eval(packed, scales)
    assert packed.shape[0] == out_dim
    assert bool(mx.all(mx.isfinite(scales)).item())

    if bits == 4 and mx.metal.is_available():
        gram = mx.eye(in_dim, dtype=mx.float32)[None]
        signs = mx.ones((in_dim,), dtype=mx.float32)
        q_packed, rscale, before, after = quantize(w, gram, bits=bits, signs=signs, block=128)
        assert after <= before + 1e-4
        recon = dequantize(q_packed, rscale, bits=bits, signs=signs, block=128)
        mx.eval(recon)
        assert recon.shape == w.shape
        assert bool(mx.all(mx.isfinite(recon)).item())

    out_name = resolve_output_name("org/MyModel", oq_level=oq_level, hadamard=True)
    assert f"oQ{oq_level}" in out_name or "MyModel" in out_name

    # universal_quant_predicate skips MoE router, vision, audio, and SSM dt_bias tensors
    assert (
        universal_quant_predicate("model.layers.0.mlp.gate", object(), {"num_experts": 8}, oq_level=oq_level)
        is False
    )
    assert (
        universal_quant_predicate("vision_tower.encoder.layers.0.fc1", object(), {}, oq_level=oq_level)
        is False
    )
    # validate_gemma4_assistant_pair accepts matching hidden_size and rejects mismatch
    base_cfg = {"model_type": "gemma4", "text_config": {"hidden_size": 256}}
    asst_cfg = {
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 256,
        "text_config": {"num_hidden_layers": 2},
    }
    validate_gemma4_assistant_pair(base_cfg, asst_cfg)
    try:
        validate_gemma4_assistant_pair(base_cfg, {**asst_cfg, "backbone_hidden_size": 999})
        raise AssertionError("Expected ValueError on mismatched backbone_hidden_size")
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Family 8.2: Custom Metal/NAX Kernels, Quantized GEMM/QMV & Row-Exact Verify
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not fast.sym_int_available(),
    reason="GoMLX symmetric block-integer native kernels unavailable",
)
@settings(max_examples=8)
@given(
    m=st.integers(min_value=1, max_value=18),
    k=st.sampled_from([128, 256]),
    n=st.sampled_from([64, 128]),
    bits=st.sampled_from([4, 6, 8]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_sym_fwht_involution_and_sym_block_linear_row_exactness(
    m: int,
    k: int,
    n: int,
    bits: int,
    seed: int,
) -> None:
    mx.random.seed(seed)
    x = mx.random.normal((m, k), dtype=mx.bfloat16) * 0.25
    fwht_twice = fast.sym_fwht_128(fast.sym_fwht_128(x))
    mx.eval(x, fwht_twice)
    inv_diff = float(mx.max(mx.abs(x.astype(mx.float32) - fwht_twice.astype(mx.float32))).item())
    assert inv_diff < 0.05

    layer = SymBlockLinear(k, n, bits=bits, hadamard=True, dtype=mx.bfloat16, a8_min_tokens=16)
    w = mx.random.normal((n, k), dtype=mx.bfloat16) * 0.1
    packed, scales = pack_sym_weights(w, bits=bits, hadamard=True, mse_clip=True)
    layer.weight = packed
    layer.scales = scales
    mx.eval(layer.weight, layer.scales)

    y_batch = layer(x)
    y_serial = mx.concatenate([layer(x[i : i + 1]) for i in range(m)], axis=0)
    mx.eval(y_batch, y_serial)
    assert y_batch.shape == (m, n)
    assert bool(mx.all(mx.isfinite(y_batch)).item())
    assert bool(mx.all(mx.isfinite(y_serial)).item())

    diff = y_batch.astype(mx.float32) - y_serial.astype(mx.float32)
    ref_rms = mx.maximum(mx.sqrt(mx.mean(y_serial.astype(mx.float32) ** 2)), mx.array(1e-6))
    rel_rmse = float((mx.sqrt(mx.mean(diff ** 2)) / ref_rms).item())
    if m < layer.a8_min_tokens:
        max_abs = float(mx.max(mx.abs(diff)).item())
        assert max_abs < 0.05
        assert rel_rmse < 0.015
    else:
        assert rel_rmse < 0.03


@pytest.mark.skipif(
    not fast.sym_int_available(),
    reason="GoMLX symmetric block-integer native kernels unavailable",
)
@settings(max_examples=12)
@given(
    n_experts=st.integers(min_value=2, max_value=4),
    top_k=st.integers(min_value=1, max_value=2),
    batch=st.integers(min_value=1, max_value=4),
    k=st.sampled_from([128, 256]),
    n=st.sampled_from([64, 128]),
    bits=st.sampled_from([4, 6, 8]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_sym_switch_linear_rmsnorm_and_hessian_monotonicity(
    n_experts: int,
    top_k: int,
    batch: int,
    k: int,
    n: int,
    bits: int,
    seed: int,
) -> None:
    mx.random.seed(seed)
    sw = SymSwitchLinear(k, n, n_experts, bits=bits, hadamard=True, dtype=mx.bfloat16)
    pw_list, sc_list = [], []
    for _ in range(n_experts):
        wf = mx.random.normal((n, k), dtype=mx.bfloat16) * 0.05
        pw, sc = pack_sym_weights(wf, bits=bits, hadamard=True, mse_clip=False)
        pw_list.append(pw)
        sc_list.append(sc)
    sw.weight = mx.stack(pw_list, axis=0)
    sw.scales = mx.stack(sc_list, axis=0)
    x = mx.random.normal((batch, 1, 1, k), dtype=mx.bfloat16) * 0.3
    idx = mx.array(
        [[(b + t) % n_experts for t in range(top_k)] for b in range(batch)],
        dtype=mx.uint32,
    )
    out = sw(x, idx)
    mx.eval(out)
    assert out.shape == (batch, top_k, 1, n)
    assert bool(mx.all(mx.isfinite(out)).item())

    # RMSNorm + FWHT-128 fusion matches unfused rms_norm + sym_fwht_128
    nw = mx.ones((k,), dtype=mx.bfloat16)
    x2d = x.reshape(batch, k)
    rot, plain = fast.sym_rmsnorm_fwht_128(x2d, nw, 1e-6)
    ref_rot = fast.sym_fwht_128(mx.fast.rms_norm(x2d, nw, 1e-6))
    mx.eval(rot, plain, ref_rot)
    assert float(mx.max(mx.abs(rot.astype(mx.float32) - ref_rot.astype(mx.float32)))) < 0.04

    # Hessian coordinate descent never worsens quadratic error
    w0 = mx.random.normal((n, k), dtype=mx.bfloat16) * 0.05
    H = compute_block_hessian(mx.random.normal((16, k), dtype=mx.bfloat16), hadamard=True)
    p0, s0 = pack_sym_weights(w0, bits=bits, hadamard=True, mse_clip=False)
    p1, s1 = pack_sym_weights(w0, bits=bits, hadamard=True, mse_clip=False, hessian=H)
    w_rot = fast.sym_fwht_128(w0).astype(mx.float32).reshape(n, k // 128, 128)
    e0 = w_rot - fast.sym_dequant(p0, s0, bits).astype(mx.float32).reshape(n, k // 128, 128)
    e1 = w_rot - fast.sym_dequant(p1, s1, bits).astype(mx.float32).reshape(n, k // 128, 128)
    obj0 = sum(float(mx.sum(e0[:, g] * (e0[:, g] @ H[g]))) for g in range(k // 128))
    obj1 = sum(float(mx.sum(e1[:, g] * (e1[:, g] @ H[g]))) for g in range(k // 128))
    assert obj1 <= obj0 + 1e-4


# ---------------------------------------------------------------------------
# Family 8.3: oQ/oQe Calibration, iMatrix & Streamed Hessian Refinement
# ---------------------------------------------------------------------------


@given(
    rows_a=st.integers(min_value=1, max_value=16),
    rows_b=st.integers(min_value=1, max_value=16),
    dim=st.integers(min_value=4, max_value=32),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_oq_imatrix_additivity_and_tracked_tensor_algebra(
    rows_a: int,
    rows_b: int,
    dim: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    xa = rng.normal(size=(rows_a, dim)).astype(np.float32)
    xb = rng.normal(size=(rows_b, dim)).astype(np.float32)
    x_all = np.concatenate([xa, xb], axis=0)

    entry_full = OQImatrixEntry(
        in_sum2=(x_all * x_all).sum(axis=0),
        counts=np.full((dim,), rows_a + rows_b, dtype=np.int64),
    )
    entry_split = OQImatrixEntry(
        in_sum2=(xa * xa).sum(axis=0) + (xb * xb).sum(axis=0),
        counts=np.full((dim,), rows_a, dtype=np.int64) + np.full((dim,), rows_b, dtype=np.int64),
    )
    assert np.allclose(entry_full.in_sum2, entry_split.in_sum2, rtol=1e-5, atol=1e-5)
    assert np.array_equal(entry_full.counts, entry_split.counts)

    t = _TrackedTensor((4, dim), mx.float16, sources=["w0"])
    t_t = t.T
    assert t_t.shape == (dim, 4)
    t_rs = t.reshape((2, 2 * dim))
    assert t_rs.shape == (2, 2 * dim)
    assert t_rs.sources == ["w0"]


@settings(max_examples=12)
@given(
    model_type=st.sampled_from(sorted(QWEN4_EXP_MODEL_TYPES)),
    text_only=st.booleans(),
    has_vision=st.booleans(),
)
def test_qwen4_exp_text_only_sanitizer_and_model_type_invariants(
    model_type: str,
    text_only: bool,
    has_vision: bool,
) -> None:
    assert model_type in VLM_NATIVE_TEXT_MODEL_TYPES

    config: dict[str, object] = {"model_type": model_type}
    if has_vision:
        config["vision_config"] = {"hidden_size": 64}

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_qwen4_type_"))
    try:
        (tmp_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        detected = detect_model_type(tmp_dir)
        assert detected == ("vlm" if has_vision else "llm")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    called_vlm: list[dict[str, object]] = []

    class _FakeModelConfig:
        vision_config = None
        text_config = None

        @classmethod
        def from_dict(cls, _cfg: dict[str, object]) -> "_FakeModelConfig":
            return cls()

    class _FakeModel:
        def sanitize(self, weights: dict[str, object]) -> dict[str, object]:
            return weights

    fake_vlm_module = SimpleNamespace(ModelConfig=_FakeModelConfig, Model=_FakeModel)

    def _fake_vlm_get_model_and_args(cfg: dict[str, object]) -> tuple[SimpleNamespace, dict[str, object]]:
        called_vlm.append(cfg)
        return fake_vlm_module, cfg

    def _forbid_mlx_lm(_cfg: dict[str, object]) -> tuple[type, type]:
        raise AssertionError("Qwen4-Exp must not fall back to mlx-lm sanitizer")

    with (
        patch("omlx.patches.mlx_vlm_qwen4_exp_compat.apply_mlx_vlm_qwen4_exp_compat_patch", return_value=True),
        patch("mlx_vlm.utils.get_model_and_args", side_effect=_fake_vlm_get_model_and_args),
        patch("mlx_lm.utils._get_classes", side_effect=_forbid_mlx_lm),
    ):
        sanitizer = oq._build_model_sanitizer(config, text_only=text_only)
        assert sanitizer is not None
        assert len(called_vlm) == 1
        sample_weights = {"model.embed_tokens.weight": mx.zeros((2, 2))}
        assert sanitizer(sample_weights) is sample_weights


@settings(max_examples=12)
@given(
    model_type=st.sampled_from(sorted(QWEN4_EXP_MODEL_TYPES)),
    skip_lm_head=st.booleans(),
    seq_len=st.integers(min_value=1, max_value=6),
    hidden_size=st.sampled_from([16, 32]),
)
def test_qwen4_exp_imatrix_signature_and_final_mixer_capture_invariants(
    model_type: str,
    skip_lm_head: bool,
    seq_len: int,
    hidden_size: int,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_qwen4_sig_"))
    try:
        (tmp_dir / "config.json").write_text(
            json.dumps({"model_type": model_type}), encoding="utf-8"
        )
        sig = oq._source_imatrix_signature(
            tmp_dir,
            {"model_type": model_type},
            num_samples=2,
            seq_length=seq_len,
            calib_dataset="wikitext",
        )
        assert sig["layer_walk"] == "qwen4_mtp_final_mixer_lm_head_v2"
        assert sig["layer_walk"] != "qwen4_mtp_batch_positions_v1"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    class _TinyMixer(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)

        def _forward(self, x: mx.array) -> mx.array:
            return self.proj(x)

    mixer = _TinyMixer(hidden_size)
    root = nn.Module()
    root.language_model = nn.Module()
    root.language_model.model = nn.Module()
    root.language_model.model.hyper_connection_mixer = mixer
    root.language_model.model.layers = []
    root.language_model.lm_head = nn.Linear(hidden_size, 16, bias=False)

    skip = frozenset({"language_model.lm_head"}) if skip_lm_head else frozenset()
    collector = OQImatrixCollector(skip=skip)
    collector.install(root)
    hidden = mx.random.normal((1, seq_len, hidden_size))
    mixer_key = "language_model.model.hyper_connection_mixer.proj"
    try:
        captured_head = oq._collect_qwen4_exp_lm_head_imatrix(root, hidden, collector)
        assert captured_head is (not skip_lm_head)
        assert ("language_model.lm_head" in collector.entries) is (not skip_lm_head)
        assert mixer_key in collector.entries
    finally:
        collector.restore(root)

    captured_modules: list[set[str]] = []

    def _record_refine(gram_collector, modules, _writer, _stats) -> None:
        captured_modules.append(set(modules.keys()))
        assert mixer_key in gram_collector.grams

    class _MixerOnlyWriter:
        def spec(self, name: str) -> tuple[int, int] | None:
            return (4, 32) if name == mixer_key else None

    stats = {"tensors": 0, "kept": 0, "before": 0.0, "after": 0.0, "quantized": 0}
    with patch.object(oq, "_refine_captured", side_effect=_record_refine):
        oq._refine_head(root, root.language_model.model.layers, [hidden], _MixerOnlyWriter(), stats)
    assert captured_modules == [{mixer_key}]


# ---------------------------------------------------------------------------
# Family 8.4: GGUF Binary Parsing, Split Variants & Projector Discovery
# ---------------------------------------------------------------------------


@given(
    strings=st.lists(
        st.text(alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), max_codepoint=127), min_size=1, max_size=12),
        min_size=1,
        max_size=8,
    ),
    truncate_by=st.integers(min_value=1, max_value=16),
    local_projector=st.booleans(),
    include_sibling_projector=st.booleans(),
)
def test_gguf_reader_roundtrip_skip_strings_and_split_discovery(
    strings: list[str],
    truncate_by: int,
    local_projector: bool,
    include_sibling_projector: bool,
) -> None:
    # Build an array of strings (GGUF ARRAY=9, item type STRING=8)
    buf = bytearray()
    buf += struct.pack("<I", 8)  # item type = STRING
    buf += struct.pack("<Q", len(strings))
    for s in strings:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b)) + b

    r_keep = _Reader(io.BytesIO(bytes(buf)))
    decoded = r_keep.value(9, keep=True)
    assert decoded == strings
    pos_keep = r_keep._stream.tell()

    r_skip = _Reader(io.BytesIO(bytes(buf)))
    r_skip.value(9, keep=False)
    assert r_skip._stream.tell() == pos_keep

    # Truncated buffer must raise GgufError cleanly (never raw struct.error)
    cut = max(0, len(buf) - truncate_by)
    r_bad = _Reader(io.BytesIO(bytes(buf[:cut])))
    try:
        r_bad.value(9, keep=True)
        raise AssertionError("Expected GgufError on truncated GGUF buffer")
    except GgufError:
        pass

    # Split variant + projector discovery inside tmp_path:
    # subfolder projectors pair with their own split variant, falling back to root projectors,
    # and sibling variant projectors must never bleed across variants.
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_gguf_"))
    try:
        split_dir = tmp_dir / "Q4_K_M"
        split_dir.mkdir(parents=True)
        (split_dir / "model-Q4_K_M-00001-of-00002.gguf").write_bytes(b"GGUF")
        (split_dir / "model-Q4_K_M-00002-of-00002.gguf").write_bytes(b"GGUF")
        root_proj = tmp_dir / "mmproj-model-f16.gguf"
        root_proj.write_bytes(b"GGUF")
        local_proj = split_dir / "mmproj-local-f16.gguf"
        if local_projector:
            local_proj.write_bytes(b"GGUF")
        if include_sibling_projector:
            sib_dir = tmp_dir / "Q8_0"
            sib_dir.mkdir(parents=True)
            (sib_dir / "model-Q8_0-00001-of-00002.gguf").write_bytes(b"GGUF")
            (sib_dir / "model-Q8_0-00002-of-00002.gguf").write_bytes(b"GGUF")
            (sib_dir / "mmproj-sibling-f16.gguf").write_bytes(b"GGUF")
        assert file_kind("mmproj-model-f16.gguf") == "mmproj"
        assert is_split_variant("Q4_K_M/model-Q4_K_M-00001-of-00002.gguf")
        assert not is_split_variant("model-Q4_K_M-00001-of-00002.gguf")
        models = {m.parts[0].parent.name: m for m in find_models(tmp_dir)}
        q4_model = models["Q4_K_M"]
        assert len(q4_model.parts) == 2
        expected_proj = (local_proj,) if local_projector else (root_proj,)
        assert q4_model.projectors == expected_proj
        if include_sibling_projector:
            q8_model = models["Q8_0"]
            assert q8_model.projectors == (tmp_dir / "Q8_0/mmproj-sibling-f16.gguf",)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@settings(max_examples=8, deadline=None)
@given(
    m_tok=st.sampled_from([16, 24, 32]),
    top_k=st.sampled_from([2, 4]),
    num_experts=st.sampled_from([4, 8]),
    bits=st.sampled_from([4, 6, 8]),
    sorted_flag=st.booleans(),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties(
    m_tok: int,
    top_k: int,
    num_experts: int,
    bits: int,
    sorted_flag: bool,
    seed: int,
) -> None:
    if not (fast.sym_int_nax_available() and fast.has_symbol("sym_gather_qmm_nax")):
        pytest.skip("NAX kernels unavailable")
    mx.random.seed(seed)
    N, K = 128, 256
    sw = SymSwitchLinear(K, N, num_experts, bits=bits, hadamard=True)
    sw.nax_min_routes = 1  # Always exercise the NAX gather path
    pws, scs = [], []
    for _ in range(num_experts):
        pw, sc = pack_sym_weights(
            mx.random.normal((N, K)).astype(mx.bfloat16) * 0.05,
            bits,
            hadamard=True,
            mse_clip=False,
        )
        pws.append(pw)
        scs.append(sc)
    sw.weight = mx.contiguous(mx.stack(pws, axis=0))
    sw.scales = mx.contiguous(mx.stack(scs, axis=0))

    x_tok = mx.random.normal((m_tok, K)).astype(mx.bfloat16)
    idx = mx.random.randint(0, num_experts + 1, (m_tok, top_k)).astype(mx.uint32)
    if sorted_flag:
        order = mx.argsort(idx.reshape(-1)).astype(mx.uint32)
        idx_in = mx.take(idx.reshape(-1), order, axis=0)
        x_in = mx.expand_dims(mx.take(x_tok, order // top_k, axis=0), -2)
        ref = fast.sym_gather_qmv(
            fast.sym_fwht_128(x_in.squeeze(-2)),
            sw.weight,
            sw.scales,
            idx_in,
            bits,
            hadamard=False,
        )
        got = sw(x_in, idx_in, sorted_indices=True).squeeze(-2)
        oob_mask = (idx_in >= num_experts)[:, None]
    else:
        x_in = mx.expand_dims(x_tok, (-2, -3))
        ref = fast.sym_gather_qmv(
            fast.sym_fwht_128(x_tok),
            sw.weight,
            sw.scales,
            idx,
            bits,
            hadamard=False,
        )
        got = sw(x_in, idx, sorted_indices=False).squeeze(-2)
        oob_mask = mx.expand_dims(idx >= num_experts, -1)

    mx.eval(got, ref)
    assert float(mx.max(mx.abs(mx.where(oob_mask, got, 0)))) == 0.0
    rel = float(
        mx.sqrt(mx.mean((got.astype(mx.float32) - ref.astype(mx.float32)) ** 2))
        / mx.maximum(mx.sqrt(mx.mean(ref.astype(mx.float32) ** 2)), mx.array(1e-6))
    )
    assert rel < 0.025

    if fast.has_symbol("sym_rmsnorm_a8_stage_a"):
        nw = mx.random.normal((K,)).astype(mx.bfloat16)
        plain, qa, sa = fast.sym_rmsnorm_a8_stage_a(x_tok, nw, 1e-6, hadamard=True)
        plain_ref = mx.fast.rms_norm(x_tok, nw, 1e-6)
        qa_ref, sa_ref = fast.sym_a8_stage_a(plain_ref, hadamard=True)
        mx.eval(plain, qa, sa, plain_ref, qa_ref, sa_ref)
        assert plain.shape == plain_ref.shape
        assert qa.shape == qa_ref.shape
        assert sa.shape == sa_ref.shape
        assert float(mx.max(mx.abs(plain.astype(mx.float32) - plain_ref.astype(mx.float32))).item()) < 0.05
        assert float(mx.min(sa).item()) >= 0.0
        assert bool(mx.all(mx.isfinite(sa)).item())
        deq = qa.reshape(m_tok, K // 128, 128).astype(mx.float32) * sa[..., None].astype(mx.float32)
        deq_ref = qa_ref.reshape(m_tok, K // 128, 128).astype(mx.float32) * sa_ref[..., None].astype(mx.float32)
        a8_rel = float(
            (
                mx.sqrt(mx.mean((deq - deq_ref) ** 2))
                / mx.maximum(mx.sqrt(mx.mean(deq_ref ** 2)), mx.array(1e-6))
            ).item()
        )
        assert a8_rel < 0.03


@settings(max_examples=12, deadline=None)
@given(
    out_dim=st.sampled_from([128, 256]),
    in_dim=st.sampled_from([128, 256]),
    num_layers=st.integers(min_value=1, max_value=3),
    hessian_refine=st.booleans(),
    auto_preset=st.sampled_from(["auto_45", "auto_47", "auto_50", "auto_60", "v4_2bpw", "v4_4bpw"]),
)
def test_sym_auto_presets_budget_monotonicity_and_streaming_delegation(
    out_dim: int,
    in_dim: int,
    num_layers: int,
    hessian_refine: bool,
    auto_preset: str,
) -> None:
    import json
    from unittest.mock import patch
    import omlx.sym_block_int as sbi

    tmp_dir = Path(tempfile.mkdtemp(prefix="prop_sym_auto_"))
    try:
        src_dir = tmp_dir / "src"
        out_dir = tmp_dir / "out"
        src_dir.mkdir()
        tensors: dict[str, mx.array] = {}
        for idx in range(num_layers):
            tensors[f"layers.{idx}.self_attn.q_proj.weight"] = mx.zeros(
                (out_dim, in_dim), dtype=mx.bfloat16
            )
            tensors[f"layers.{idx}.mlp.down_proj.weight"] = mx.zeros(
                (out_dim, in_dim), dtype=mx.bfloat16
            )
        tensors["lm_head.weight"] = mx.zeros((64, in_dim), dtype=mx.bfloat16)
        mx.eval(*tensors.values())
        mx.save_safetensors(str(src_dir / "model.safetensors"), tensors)
        (src_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "tiny_lm",
                    "num_hidden_layers": num_layers,
                    "hidden_size": in_dim,
                }
            )
        )

        ordered = sorted(sbi._AUTO_BUDGET_BPW.items(), key=lambda item: item[1])
        estimates = [sbi.estimate_sym_block_int(src_dir, preset=name) for name, _ in ordered]
        for prev_est, next_est in zip(estimates, estimates[1:]):
            assert prev_est["estimated_size_bytes"] < next_est["estimated_size_bytes"]
            assert prev_est["effective_bpw"] < next_est["effective_bpw"]
        for est in estimates:
            assert est["memory_streaming"] == max(256 * 1024 * 1024, est["source_size_bytes"])

        delegated: dict[str, object] = {}

        def _fake_quantize_checkpoint(*args, **kwargs):
            delegated["kwargs"] = kwargs
            return {"preset": kwargs["preset"], "hessian_refine": kwargs["hessian_refine"]}

        with patch.object(sbi, "quantize_checkpoint", side_effect=_fake_quantize_checkpoint):
            res = sbi.quantize_checkpoint_streaming(
                src_dir,
                out_dir,
                preset=auto_preset,
                hessian_refine=hessian_refine,
            )
        assert res["preset"] == auto_preset
        assert delegated["kwargs"]["hessian_refine"] is hessian_refine
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@settings(max_examples=20, deadline=None)
@given(
    target_bpw=st.floats(min_value=4.0, max_value=8.5, allow_nan=False, allow_infinity=False),
    n_layers=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_sym_rate_distortion_knapsack_universal_properties(
    target_bpw: float,
    n_layers: int,
    seed: int,
) -> None:
    """Rate-distortion knapsack always respects byte budget and assigns bits in {4, 6, 8}."""
    from omlx.sym_block_int import _solve_bit_knapsack

    rng = np.random.default_rng(seed)
    sens: dict[str, tuple[dict[int, float], int]] = {}
    for i in range(n_layers):
        elems = int(rng.integers(1, 17)) * 128 * 64
        e8 = float(rng.uniform(0.0, 0.02))
        e6 = e8 + float(rng.uniform(0.0, 0.2))
        e4 = e6 + float(rng.uniform(0.0, 1.0))
        sens[f"layer.{i}"] = ({4: e4, 6: e6, 8: e8}, elems)

    plan = _solve_bit_knapsack(sens, target_bpw)
    assert set(plan.keys()) == set(sens.keys())
    assert set(plan.values()).issubset({4, 6, 8})
    total_elems = sum(elems for _, elems in sens.values())
    budget = int((max(0.0, target_bpw - 4.125) * total_elems) / 8.0)
    used = sum(((plan[p] - 4) * elems) // 8 for p, (_, elems) in sens.items())
    assert 0 <= used <= budget
    if target_bpw <= 4.125:
        assert all(b == 4 for b in plan.values())


@settings(max_examples=20, deadline=None)
@given(
    target_bpw=st.floats(min_value=2.0, max_value=6.5, allow_nan=False, allow_infinity=False),
    n_layers=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_sym_v4_multi_tier_knapsack_budget_and_monotonicity(
    target_bpw: float,
    n_layers: int,
    seed: int,
) -> None:
    """V4/V4.6 multi-tier knapsack over (W2V8, W25V4, W3V4, W4N, W5N, W6S, W8S) respects exact byte budget."""
    from omlx.sym_block_int import _solve_bit_knapsack, _sym_eff_bits

    tiers = (22, 25, 23, 14, 5, 6, 8)
    rng = np.random.default_rng(seed)
    sens: dict[str, tuple[dict[int, float], int]] = {}
    for i in range(n_layers):
        elems = int(rng.integers(1, 17)) * 128 * 64
        # Strictly decreasing distortion as effective bpw rises
        cur = float(rng.uniform(0.0, 0.005))
        errs: dict[int, float] = {}
        for b in reversed(tiers):
            errs[b] = cur
            cur += float(rng.uniform(0.001, 0.25))
        sens[f"layer.{i}"] = (errs, elems)

    plan = _solve_bit_knapsack(sens, target_bpw, tiers=tiers)
    assert set(plan.keys()) == set(sens.keys())
    assert set(plan.values()).issubset(set(tiers))
    total_elems = sum(elems for _, elems in sens.values())
    base_eff = _sym_eff_bits(tiers[0])
    budget = int((max(0.0, target_bpw - (base_eff + 0.125)) * total_elems) / 8.0)
    used = sum(
        int(((_sym_eff_bits(plan[p]) - base_eff) * elems) / 8.0)
        for p, (_, elems) in sens.items()
    )
    assert 0 <= used <= budget
    if target_bpw <= base_eff + 0.125:
        assert all(b == tiers[0] for b in plan.values())
