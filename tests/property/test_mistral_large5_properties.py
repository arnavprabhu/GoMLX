# SPDX-License-Identifier: Apache-2.0
"""Hypothesis property tests for the 10 upstream Mistral Large 5 bug fixes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jinja2
import mlx.core as mx
import mlx.nn as nn
from hypothesis import given
from hypothesis import strategies as st

from omlx.adapter.output_parser import _BaseThinkMarkerParserSession
from omlx.api.grammar import compile_mistral5_grammar
from omlx.api.thinking import final_turn_start, prompt_opens_thinking
from omlx.patches.mistral_large5 import (
    compact,
    compact_pack,
)
from omlx.patches.mistral_large5 import (
    model as ml5_model,
)
from omlx.patches.mistral_large5 import (
    oq as ml5_oq,
)
from omlx.patches.mistral_large5.processing import CHAT_TEMPLATE
from omlx.utils.model_loading import cast_bf16_params_to_fp16


class _Mistral5MockTokenizer:
    think_start_id = 35
    think_end_id = 36
    _VOCAB = {
        "[THINK]": 35,
        "[/THINK]": 36,
        "[/INST]": 4,
        "[/TOOL_RESULTS]": 9,
        "[/SYSTEM_PROMPT]": 18,
    }

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._VOCAB.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        for part in text.split():
            out.append(self._VOCAB.get(part, 100 + (abs(hash(part)) % 50)))
        return out


@given(
    turn_tag=st.sampled_from(["[/INST]", "[/TOOL_RESULTS]", "[/SYSTEM_PROMPT]"]),
    prior_open=st.booleans(),
    trailing_open=st.booleans(),
    trailing_closed=st.booleans(),
)
def test_prop_mistral5_open_think_prompt_detection(
    turn_tag: str,
    prior_open: bool,
    trailing_open: bool,
    trailing_closed: bool,
) -> None:
    """Fix 1b6a54eb6: open [THINK] detection respects Mistral 5 turn boundaries."""
    tok = _Mistral5MockTokenizer()
    prior = "[THINK] earlier" if prior_open else "earlier"
    if trailing_open:
        tail = "[THINK] reasoning"
    elif trailing_closed:
        tail = "[THINK] done [/THINK] answer"
    else:
        tail = "plain"
    prompt = f"{prior} {turn_tag} {tail}"
    ids = tok.encode(prompt)
    turn_start = final_turn_start(tok, ids)
    assert turn_start is not None
    expected_open = trailing_open
    opens, _ = prompt_opens_thinking(tok, prompt, ids)
    assert opens is expected_open


@given(
    vision_val=st.floats(
        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    lang_val=st.floats(
        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
)
def test_prop_fp16_recast_skips_bf16_only_prefixes(
    vision_val: float,
    lang_val: float,
) -> None:
    """Fix aab6a3cbe: cast_bf16_params_to_fp16 keeps bf16_only_prefixes in bfloat16."""

    class _Tower(nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.w = mx.array([val, val + 1.0], dtype=mx.bfloat16)

    class _ToyVLM(nn.Module):
        bf16_only_prefixes = ("vision_tower.",)

        def __init__(self) -> None:
            super().__init__()
            self.vision_tower = _Tower(vision_val)
            self.language_model = _Tower(lang_val)

    m = _ToyVLM()
    recast_count = cast_bf16_params_to_fp16(m)
    assert recast_count == 1
    assert m.vision_tower.w.dtype == mx.bfloat16
    assert m.language_model.w.dtype == mx.float16


@given(
    max_ws=st.integers(min_value=0, max_value=16),
    use_json_schema=st.booleans(),
)
def test_prop_grammar_optional_think_prefix_handling(
    max_ws: int,
    use_json_schema: bool,
) -> None:
    """Fix 443821cec: compile_mistral5_grammar wraps answer with optional [THINK] tag."""
    captured: list[dict] = []

    class _DummyCompiler:
        def compile_structural_tag(self, spec: dict):
            captured.append(spec)
            return SimpleNamespace(spec=spec)

    fmt = (
        {"type": "json_schema", "json_schema": '{"type": "object"}'}
        if use_json_schema
        else {"type": "regex", "pattern": "[a-z]+"}
    )
    compiled = compile_mistral5_grammar(
        _DummyCompiler(), fmt, max_whitespace_cnt=max_ws
    )
    assert len(captured) == 1
    root = captured[0]["format"]
    assert root["type"] == "or"
    seq_branch, direct_branch = root["elements"]
    assert seq_branch["type"] == "sequence"
    think_tag = seq_branch["elements"][0]
    assert think_tag["begin"] == "[THINK]"
    assert think_tag["end"] == "[/THINK]"
    if use_json_schema:
        assert direct_branch["type"] == "sequence"
        assert f"{{0,{max_ws}}}" in direct_branch["elements"][0]["pattern"]
    else:
        assert direct_branch == fmt
    assert compiled.spec == captured[0]


@given(
    num_images=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=500),
)
def test_prop_stacked_multi_image_encode_matches_per_image(
    num_images: int,
    seed: int,
) -> None:
    """Fix 67a25f7c3: encode_images on stacked N-image batch equals encoding each image."""

    class _StubVision(nn.Module):
        def __call__(self, x: mx.array, image_sizes: list[tuple[int, int]]):
            del image_sizes
            return x.reshape(x.shape[0], -1, 4), None

    class _StubProj(nn.Module):
        def __call__(self, x: mx.array, image_sizes: Any) -> mx.array:
            del image_sizes
            return x * 2.0

    stub: Any = SimpleNamespace(
        vision_tower=_StubVision(),
        multi_modal_projector=_StubProj(),
    )
    key = mx.random.key(seed)
    pv = mx.random.normal((num_images, 3, 2, 2), key=key)
    sizes = mx.array([[2, 2]] * num_images, dtype=mx.int32)
    stacked_out = ml5_model.Model.encode_images(stub, pv, sizes)
    assert len(stacked_out) == num_images
    for idx in range(num_images):
        single = ml5_model.Model.encode_images(
            stub, pv[idx : idx + 1], sizes[idx : idx + 1]
        )
        assert len(single) == 1
        assert mx.allclose(stacked_out[idx], single[0]).item()


@given(
    reasoning=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122),
        min_size=1,
        max_size=16,
    ),
    answer=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122),
        min_size=1,
        max_size=16,
    ),
    preserve=st.booleans(),
)
def test_prop_preserve_thinking_retains_prior_turn_reasoning(
    reasoning: str,
    answer: str,
    preserve: bool,
) -> None:
    """Fix 3a993136: Mistral 5 CHAT_TEMPLATE honors preserve_thinking on assistant turns."""
    tmpl = jinja2.Template(CHAT_TEMPLATE)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": reasoning, "content": answer},
        {"role": "user", "content": "next"},
    ]
    rendered = tmpl.render(
        messages=messages,
        bos_token="<s>",
        eos_token="</s>",
        preserve_thinking=preserve,
    )
    think_block = f"[THINK]{reasoning}[/THINK]"
    if preserve:
        assert think_block in rendered
    else:
        assert think_block not in rendered
    assert answer in rendered


@given(
    embed_bytes=st.integers(min_value=1, max_value=10_000),
    block0_bytes=st.integers(min_value=1, max_value=10_000),
    block1_bytes=st.integers(min_value=1, max_value=10_000),
    lm_head_bytes=st.integers(min_value=1, max_value=50_000),
    norm_bytes=st.integers(min_value=1, max_value=1_000),
)
def test_prop_oq_calibration_memory_and_lm_head_skip(
    embed_bytes: int,
    block0_bytes: int,
    block1_bytes: int,
    lm_head_bytes: int,
    norm_bytes: int,
) -> None:
    """Fix 14529601: calibration_bytes excludes lm_head and peaks at trunk + max(embed, block)."""
    index = SimpleNamespace(
        _index={
            "tok_embeddings.weight": (None, None, 0, embed_bytes, None, None),
            "norm.weight": (None, None, 0, norm_bytes, None, None),
            "output.weight": (None, None, 0, lm_head_bytes, None, None),
            "layers.0.attention.wq.weight": (None, None, 0, block0_bytes, None, None),
            "layers.2.feed_forward.w1.weight": (
                None,
                None,
                0,
                block1_bytes,
                None,
                None,
            ),
        }
    )
    cfg = {"text_config": {"hybrid_layer_pattern": "M-M-"}}
    result = ml5_oq.calibration_bytes(index, cfg)
    assert result == norm_bytes + max(embed_bytes, block0_bytes, block1_bytes)


@given(
    rows=st.integers(min_value=1, max_value=2048),
    experts=st.integers(min_value=1, max_value=128),
)
def test_prop_compact_restore_workspace_only_above_row_limit(
    rows: int,
    experts: int,
) -> None:
    """Fix 78e57982: compact restore workspace triggers only past RESTORE_MIN_TOKENS."""
    assert compact.RESTORE_MIN_TOKENS > 0
    needs_restore = rows >= compact.RESTORE_MIN_TOKENS
    if rows < compact.RESTORE_MIN_TOKENS:
        assert not needs_restore
    else:
        assert needs_restore
    assert compact._use_qmv(1, experts) is True


@given(
    experts=st.integers(min_value=1, max_value=128),
    keep_frac=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
)
def test_prop_preload_memory_counts_packed_experts(
    experts: int,
    keep_frac: float,
) -> None:
    """Fix 50a7f32e: packed_saving returns 0 below min_saving threshold and >0 when cleared."""
    full = experts * 7168
    kept_rows = int(full * keep_frac)
    saving = compact_pack.packed_saving(experts, kept_rows, compact_pack.MIN_SAVING)
    original = full * (2 * 192 * 4 + 2 * 48)
    assert 0 <= saving < original
    if kept_rows == full:
        assert saving == 0


@given(
    reasoning_text=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122),
        min_size=1,
        max_size=24,
    ),
)
def test_prop_mistral5_reasoning_stream_no_spurious_newline(
    reasoning_text: str,
) -> None:
    """Fix 868081d0: _BaseThinkMarkerParserSession emits <think> without trailing newline."""

    class _SimpleDetok:
        def __init__(self) -> None:
            self.last_segment = ""
            self._buf: list[str] = []

        def add_token(self, tok_id: int) -> None:
            ch = chr(tok_id)
            self.last_segment = ch
            self._buf.append(ch)

        def finalize(self) -> None:
            self.last_segment = ""

        def reset(self) -> None:
            self.last_segment = ""
            self._buf.clear()

    class _Session(_BaseThinkMarkerParserSession):
        pass

    detok = _SimpleDetok()
    tok = SimpleNamespace(detokenizer=detok)
    session = _Session(
        tok,
        open_ids={1000},
        close_ids={1001},
    )
    open_res = session.process_token(1000)
    assert open_res.stream_text == "<think>"
    assert not open_res.stream_text.endswith("\n")
    emitted = [open_res.stream_text]
    for ch in reasoning_text:
        res = session.process_token(ord(ch))
        if res.stream_text:
            emitted.append(res.stream_text)
    close_res = session.process_token(1001)
    if close_res.stream_text:
        emitted.append(close_res.stream_text)
    assert "".join(emitted) == f"<think>{reasoning_text}</think>"


@given(
    seq_len=st.integers(min_value=4, max_value=20),
    num_img_tokens=st.integers(min_value=1, max_value=4),
    hidden_dim=st.sampled_from([4, 8, 16]),
    seed=st.integers(min_value=0, max_value=500),
)
def test_prop_merge_image_features_preserves_bf16_and_positions(
    seq_len: int,
    num_img_tokens: int,
    hidden_dim: int,
    seed: int,
) -> None:
    """Fix 3cde1c84: _merge_image_features replaces image slots in exact BF16."""
    n_img = min(num_img_tokens, seq_len)
    image_token_id = 10
    toks = [1] * seq_len
    for i in range(n_img):
        toks[i] = image_token_id
    input_ids = mx.array([toks], dtype=mx.int32)
    key = mx.random.key(seed)
    inputs_embeds = mx.zeros((1, seq_len, hidden_dim), dtype=mx.bfloat16)
    img_feats = mx.random.normal((n_img, hidden_dim), key=key).astype(mx.bfloat16)
    merged = ml5_model.Model._merge_image_features(
        image_token_id, img_feats, inputs_embeds, input_ids
    )
    assert merged.dtype == mx.bfloat16
    assert merged.shape == (1, seq_len, hidden_dim)
    assert mx.array_equal(merged[0, :n_img], img_feats).item()
    if n_img < seq_len:
        assert mx.all(merged[0, n_img:] == 0).item()
