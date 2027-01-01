# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for SystemOne decision models and PrefixCache."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, rule
from mlx_lm.models.ministral3 import Fp8Linear

from omlx.models import decision, hindsight
from omlx.models.decision import PrefixCache, _PrefixEntry, image_digest, prefix_key

from .conftest import profile_settings

# ---------------------------------------------------------------------------
# PrefixCache stateful LRU & byte-budget model
# ---------------------------------------------------------------------------


class PrefixCacheStateMachine(RuleBasedStateMachine):
    """Stateful model verifying PrefixCache byte budget, oversize rejection, and LRU order."""

    keys = Bundle("keys")

    def __init__(self) -> None:
        super().__init__()
        self.max_bytes = 256
        self.cache = PrefixCache(self.max_bytes)
        self.model: OrderedDict[str, int] = OrderedDict()

    @rule(
        target=keys,
        key=st.text(
            alphabet="abcdefghij0123456789",
            min_size=1,
            max_size=6,
        ),
        nbytes=st.integers(min_value=0, max_value=320),
    )
    def put_entry(self, key: str, nbytes: int) -> str:
        entry = _PrefixEntry(cache=[], hidden=None, last_position=None, nbytes=nbytes)
        self.cache.put(key, entry)
        if nbytes <= self.max_bytes:
            self.model.pop(key, None)
            self.model[key] = nbytes
            while sum(self.model.values()) > self.max_bytes:
                self.model.popitem(last=False)
        return key

    @rule(key=keys)
    def get_entry(self, key: str) -> None:
        got = self.cache.get(key)
        expected = self.model.get(key)
        if expected is None:
            assert got is None
        else:
            assert got is not None
            assert got.nbytes == expected
            self.model.move_to_end(key)

    @invariant()
    def budget_and_lru_order_match_model(self) -> None:
        assert 0 <= self.cache.nbytes <= self.max_bytes
        assert self.cache.nbytes == sum(self.model.values())
        assert list(self.cache._entries.keys()) == list(self.model.keys())
        for k, expected_bytes in self.model.items():
            assert self.cache._entries[k].nbytes == expected_bytes


TestPrefixCacheStateMachine = PrefixCacheStateMachine.TestCase
TestPrefixCacheStateMachine.settings = profile_settings()


# ---------------------------------------------------------------------------
# prefix_key & image_digest collision resistance
# ---------------------------------------------------------------------------


@profile_settings()
@given(
    ids=st.lists(st.integers(min_value=0, max_value=100_000), min_size=1, max_size=32),
    img_a=st.binary(min_size=1, max_size=32),
    img_b=st.binary(min_size=1, max_size=32),
)
def test_prefix_key_separates_keep_all_and_image_digests(
    ids: list[int], img_a: bytes, img_b: bytes
) -> None:
    arr = np.asarray(ids, dtype=np.int32)
    key_all = prefix_key(arr, img_a, keep_all=True)
    key_last = prefix_key(arr, img_a, keep_all=False)
    assert key_all != key_last
    assert key_all == prefix_key(arr.copy(), img_a, keep_all=True)
    if img_a != img_b:
        assert prefix_key(arr, img_a, keep_all=True) != prefix_key(
            arr, img_b, keep_all=True
        )
    assert prefix_key(arr, img_a, keep_all=True) != prefix_key(arr, None, keep_all=True)


@profile_settings()
@given(
    vals_a=st.lists(
        st.floats(
            min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
        ),
        min_size=4,
        max_size=4,
    ),
    vals_b=st.lists(
        st.floats(
            min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
        ),
        min_size=4,
        max_size=4,
    ),
)
def test_image_digest_distinguishes_distinct_pixels_and_grids(
    vals_a: list[float], vals_b: list[float]
) -> None:
    pix_a = np.asarray(vals_a, dtype=np.float32).reshape(2, 2)
    pix_b = np.asarray(vals_b, dtype=np.float32).reshape(2, 2)
    grid1 = np.asarray([[1, 2, 2]], dtype=np.int64)
    grid2 = np.asarray([[1, 4, 1]], dtype=np.int64)

    d_a1 = image_digest(pix_a, grid1)
    assert d_a1 == image_digest(pix_a.copy(), grid1)
    assert d_a1 != image_digest(pix_a, grid2)
    if not np.array_equal(pix_a.view(np.uint32), pix_b.view(np.uint32)):
        assert d_a1 != image_digest(pix_b, grid1)


# ---------------------------------------------------------------------------
# Hindsight plain_ids control-token escaping & slot indexing
# ---------------------------------------------------------------------------


class _BackendModel:
    def tokenize(self, piece: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(id=ord(ch) + 1) for ch in piece]


class _FakeHindsightTokenizer:
    """Minimal tokenizer with control tokens in added_vocab and backend fallback."""

    _ADDED = {"<|im_start|>": 50000, "<|im_end|>": 50001}

    def __init__(self) -> None:
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        codes = ["no", "yes", *map(str, range(10)), *letters]
        codes += [a + b for a in letters for b in letters]
        words = {":", "\n", "  ", *codes} | {" " + c for c in codes}
        self._vocab = sorted(words, key=len, reverse=True)
        self._ids = {w: 1000 + i for i, w in enumerate(self._vocab)}
        self.backend_tokenizer = SimpleNamespace(
            normalizer=None,
            pre_tokenizer=None,
            model=_BackendModel(),
        )

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self._ADDED)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._ADDED:
            return [self._ADDED[text]]
        ids: list[int] = []
        idx = 0
        while idx < len(text):
            matched_added = next(
                (tok for tok in self._ADDED if text.startswith(tok, idx)), None
            )
            if matched_added is not None:
                ids.append(self._ADDED[matched_added])
                idx += len(matched_added)
                continue
            word = next((w for w in self._vocab if text.startswith(w, idx)), None)
            if word is None:
                ids.append(ord(text[idx]) + 1)
                idx += 1
            else:
                ids.append(self._ids[word])
                idx += len(word)
        return ids


@profile_settings()
@given(
    prefix=st.text(alphabet="abc123 \n", max_size=12),
    control=st.sampled_from(["<|im_start|>", "<|im_end|>"]),
    suffix=st.text(alphabet="xyz789 ", max_size=12),
)
def test_hindsight_plain_ids_escapes_control_tokens(
    prefix: str, control: str, suffix: str
) -> None:
    tok = _FakeHindsightTokenizer()
    text = f"{prefix}{control}{suffix}"
    ids = hindsight.plain_ids(tok, text)
    added_ids = set(tok.get_added_vocab().values())
    assert added_ids.isdisjoint(ids)
    assert ids == [ord(ch) + 1 for ch in text]


@profile_settings()
@given(
    n_questions=st.integers(min_value=1, max_value=6),
    state_text=st.text(alphabet="abcde 123", min_size=1, max_size=24),
)
def test_hindsight_render_request_slot_indices_point_to_colons(
    n_questions: int, state_text: str
) -> None:
    tok = _FakeHindsightTokenizer()
    table = hindsight.TokenTable(tok)
    questions = {
        f"q{i}": {"type": "noul", "instructions": f"Check {i}?"}
        for i in range(n_questions)
    }
    rendered = hindsight.render_request(
        table, {"state": state_text, "questions": questions}, 65536
    )
    colon_id = tok.encode(":", add_special_tokens=False)[0]
    slots = [q.slot for q in rendered.questions]
    assert len(slots) == n_questions
    assert slots == sorted(slots)
    assert len(set(slots)) == n_questions
    assert all(0 <= s < len(rendered.ids) for s in slots)
    assert all(rendered.ids[s] == colon_id for s in slots)


# ---------------------------------------------------------------------------
# Nemotron output_rows scaling
# ---------------------------------------------------------------------------


@profile_settings()
@given(
    scalar_scale=st.floats(
        min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    row_scales=st.lists(
        st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
    selected=st.lists(st.integers(min_value=0, max_value=3), min_size=1, max_size=4),
)
def test_output_rows_applies_scalar_and_per_row_output_scale(
    scalar_scale: float, row_scales: list[float], selected: list[int]
) -> None:
    assume(all(np.isfinite(s) for s in row_scales))
    ids = mx.array(selected, dtype=mx.int32)
    linear = nn.Linear(32, 4, bias=False)
    linear.weight = mx.ones((4, 32), dtype=mx.bfloat16)
    quant = nn.QuantizedLinear.from_linear(linear, group_size=32, bits=8, mode="mxfp8")

    scalar_head = Fp8Linear(32, 4, per_row=False)
    scalar_head.weight = quant.weight
    scalar_head.scales = quant.scales
    scalar_head.output_scale = mx.array(scalar_scale, dtype=mx.float32)
    mx.eval(scalar_head.parameters())
    got_scalar = decision.output_rows(scalar_head, ids)
    expected_scalar = mx.full((len(selected), 32), scalar_scale, dtype=mx.float32)
    assert mx.allclose(got_scalar, expected_scalar, rtol=1e-4, atol=1e-4).item()

    row_head = Fp8Linear(32, 4, per_row=True)
    row_head.weight = quant.weight
    row_head.scales = quant.scales
    row_head.output_scale = mx.array(row_scales, dtype=mx.float32)
    mx.eval(row_head.parameters())
    got_row = decision.output_rows(row_head, ids)
    expected_row = mx.array([[row_scales[i]] * 32 for i in selected], dtype=mx.float32)
    assert mx.allclose(got_row, expected_row, rtol=1e-4, atol=1e-4).item()
