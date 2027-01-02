# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Mistral Large 5 sparse MQA sentinels, masks, and NAX guards."""

from __future__ import annotations

from unittest.mock import patch

import mlx.core as mx
from hypothesis import given
from hypothesis import strategies as st

from omlx.patches.mistral_large5 import sparse_mqa as mistral5_sparse_mqa
from omlx.patches.mistral_large5 import sparse_mqa_nax
from omlx.patches.mistral_large5.config import TextConfig
from omlx.patches.mistral_large5.kernels import (
    indexer_mask_sentinel,
    indexer_scores_h4_d128,
)

from .conftest import profile_settings


@profile_settings(ci_max_examples=25)
@given(
    dtype_name=st.sampled_from(["float16", "bfloat16"]),
    lc=st.integers(min_value=1, max_value=10),
    q_offset=st.integers(min_value=0, max_value=12),
    extra_future=st.integers(min_value=1, max_value=12),
    score_scale=st.sampled_from([1.0, 1e3, 1e5]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_mistral5_indexer_16bit_sentinel_and_clamping_never_overflow(
    dtype_name: str,
    lc: int,
    q_offset: int,
    extra_future: int,
    score_scale: float,
    seed: int,
) -> None:
    """16-bit indexer outputs use finite finfo.min sentinels with zero +/-inf or NaN."""
    dt = mx.float16 if dtype_name == "float16" else mx.bfloat16
    expected_bits = 0xFBFF if dt == mx.float16 else 0xFF7F
    kv_len = q_offset + lc + extra_future

    assert indexer_mask_sentinel(dt) == float(mx.finfo(dt).min)
    assert indexer_mask_sentinel(mx.float32) == -float("inf")

    mx.random.seed(seed)
    q = mx.random.normal((1, lc, 4, 128)).astype(dt)
    k = mx.random.normal((1, 1, kv_len, 128)).astype(dt)
    w = (mx.random.normal((1, lc, 4)) * score_scale).astype(mx.float32)

    # Direct kernel/helper check
    scores_k = indexer_scores_h4_d128(
        q,
        k,
        w,
        q_offset,
        out_dtype=dt,
        sentinel=indexer_mask_sentinel(dt),
    )
    mx.eval(scores_k)
    assert scores_k.dtype == dt
    assert not bool(mx.any(mx.isinf(scores_k)).item())
    assert not bool(mx.any(mx.isnan(scores_k)).item())
    for row in range(lc):
        future = scores_k[0, row, q_offset + row + 1 :].view(mx.uint16)
        assert future.size > 0 and bool(mx.all(future == expected_bits).item())

    # _score_chunk native-topk 16-bit cast path (simulate GPU + native topk availability)
    indexer = mistral5_sparse_mqa.MistralLarge5Indexer(
        hidden_size=64, n_heads=4, head_dim=128, topk=512
    )
    add_mask = (mx.random.normal((1, 1, lc, kv_len)) * score_scale).astype(mx.float32)
    with (
        patch.object(mx, "default_device", return_value=mx.gpu),
        patch.object(
            mistral5_sparse_mqa.index_fast, "is_native_available", return_value=True
        ),
        patch.object(mistral5_sparse_mqa, "is_nax_available", return_value=False),
    ):
        scores_chunk = indexer._score_chunk(q, k, w, q_offset, add_mask)
        mx.eval(scores_chunk)

    assert scores_chunk.dtype == dt
    assert not bool(mx.any(mx.isinf(scores_chunk)).item())
    assert not bool(mx.any(mx.isnan(scores_chunk)).item())
    for row in range(lc):
        future = scores_chunk[0, row, q_offset + row + 1 :].view(mx.uint16)
        assert future.size > 0 and bool(mx.all(future == expected_bits).item())


@profile_settings(ci_max_examples=20)
@given(
    batch=st.sampled_from([1, 2]),
    q_len=st.sampled_from([1, 5, 18, 64]),
    extra_kv=st.integers(min_value=0, max_value=16),
    topk=st.sampled_from([4, 8, 16]),
    q_dtype_name=st.sampled_from(["bfloat16", "float16", "float32"]),
    mask_kind=st.sampled_from(["none", "bool", "float32", "float16"]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_mistral5_sparse_mqa_matches_dense_across_mask_types_and_paths(
    batch: int,
    q_len: int,
    extra_kv: int,
    topk: int,
    q_dtype_name: str,
    mask_kind: str,
    seed: int,
) -> None:
    """_sparse_mqa matches dense masked SDPA across decode, micro-chunk, batched, and mask types."""
    kv_len = max(q_len + extra_kv, topk + 1)
    q_dt = {
        "bfloat16": mx.bfloat16,
        "float16": mx.float16,
        "float32": mx.float32,
    }[q_dtype_name]

    mx.random.seed(seed)
    cfg = TextConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        hybrid_layer_pattern="*",
        index_topk=topk,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)

    q = (mx.random.normal((batch, 4, q_len, 32)) * 0.5).astype(q_dt)
    k = (mx.random.normal((batch, 1, kv_len, 32)) * 0.5).astype(q_dt)
    v = (mx.random.normal((batch, 1, kv_len, 32)) * 0.5).astype(q_dt)

    q_pos = mx.arange(kv_len - q_len, kv_len, dtype=mx.int32)[None, :, None]
    rand_scores = mx.where(
        mx.arange(kv_len)[None, None, :] <= q_pos,
        mx.random.normal((batch, q_len, kv_len)),
        -1e9,
    )
    # Guarantee key 0 is always selected so at least one valid position exists per row
    rand_scores = rand_scores.at[:, :, 0].add(1e6)
    topk_idx = mx.argpartition(-rand_scores, kth=topk - 1, axis=-1)[..., :topk].astype(
        mx.int32
    )
    valid = topk_idx <= q_pos

    sel_valid = mx.zeros((batch, q_len, kv_len), dtype=mx.bool_)
    b_i = mx.arange(batch, dtype=mx.int32)[:, None, None]
    l_i = mx.arange(q_len, dtype=mx.int32)[None, :, None]
    sel_valid = sel_valid.at[b_i, l_i, topk_idx].add(valid)

    if mask_kind == "none":
        mask = None
        dense_mask = sel_valid[:, None, :, :]
    elif mask_kind == "bool":
        mask = mx.random.uniform(shape=(batch, 1, q_len, kv_len)) > 0.25
        mask = mask.at[:, :, :, 0].add(True)
        dense_mask = (sel_valid[:, None, :, :]) & mask
    else:
        mask_dt = mx.float32 if mask_kind == "float32" else mx.float16
        mask = (mx.random.normal((batch, 1, q_len, kv_len)) * 0.5).astype(mask_dt)
        dense_mask = mx.where(
            sel_valid[:, None, :, :],
            mask.astype(mx.float32),
            mx.array(-mx.inf, dtype=mx.float32),
        )

    got = attn._sparse_mqa(q, k, v, topk_idx, mask)
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        scale=attn.scale,
        mask=dense_mask,
    )
    mx.eval(got, ref)
    assert got.shape == (batch, 4, q_len, 32)
    assert got.dtype == q_dt
    assert not bool(mx.any(mx.isnan(got)).item())
    max_diff = mx.max(mx.abs(got.astype(mx.float32) - ref))
    assert bool(
        (max_diff < 2e-2).item()
    ), f"mask_kind={mask_kind}, q_len={q_len}, q_dt={q_dt}, diff={max_diff.item()}"


@profile_settings(ci_max_examples=35)
@given(
    q_b=st.sampled_from([1, 2]),
    k_b=st.sampled_from([1, 2]),
    v_b=st.sampled_from([1, 2]),
    idx_b=st.sampled_from([1, 2]),
    q_h=st.sampled_from([0, 8, 16, 32]),
    k_h=st.sampled_from([1, 2]),
    v_h=st.sampled_from([1, 2]),
    q_d=st.sampled_from([128, 256]),
    k_d=st.sampled_from([128, 256]),
    v_d=st.sampled_from([128, 256]),
    q_dt_name=st.sampled_from(["bfloat16", "float16", "float32"]),
    k_dt_name=st.sampled_from(["bfloat16", "float16", "float32"]),
    v_dt_name=st.sampled_from(["bfloat16", "float16", "float32"]),
    topk=st.sampled_from([0, 16, 32, 64]),
    bad_rank=st.booleans(),
)
def test_mistral5_sparse_mqa_nax_supports_exact_preconditions(
    q_b: int,
    k_b: int,
    v_b: int,
    idx_b: int,
    q_h: int,
    k_h: int,
    v_h: int,
    q_d: int,
    k_d: int,
    v_d: int,
    q_dt_name: str,
    k_dt_name: str,
    v_dt_name: str,
    topk: int,
    bad_rank: bool,
) -> None:
    """sparse_mqa_nax.supports() returns True iff every Metal NAX kernel precondition holds."""
    dt_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
    q = mx.zeros((q_b, q_h, 4, q_d), dtype=dt_map[q_dt_name])
    k = mx.zeros((k_b, k_h, 8, k_d), dtype=dt_map[k_dt_name])
    v = mx.zeros((v_b, v_h, 8, v_d), dtype=dt_map[v_dt_name])
    idx = (
        mx.zeros((idx_b, 4, topk, 1), dtype=mx.int32)
        if bad_rank
        else mx.zeros((idx_b, 4, topk), dtype=mx.int32)
    )

    expected = (
        not bad_rank
        and q_b == 1
        and k_b == 1
        and v_b == 1
        and idx_b == 1
        and k_h == 1
        and v_h == 1
        and q_h > 0
        and q_h % sparse_mqa_nax.HEADS_PER_TILE == 0
        and q_d == sparse_mqa_nax.HEAD_DIM
        and k_d == sparse_mqa_nax.HEAD_DIM
        and v_d == sparse_mqa_nax.HEAD_DIM
        and q_dt_name == "bfloat16"
        and k_dt_name == "bfloat16"
        and v_dt_name == "bfloat16"
        and topk > 0
        and topk % 32 == 0
    )
    assert sparse_mqa_nax.supports(q, k, v, idx) is expected
