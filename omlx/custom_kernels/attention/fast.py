"""Attention kernels: sparse, block-mask, FA-256, decode SDPA and verify GEMM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx

from .._loader import (
    ext_dir,
    ext_getattr,
    ext_has_symbol,
    load_extension,
    require_symbol,
)
from .._loader import native_stream_kwargs as _native_stream_kwargs

_ext, _IMPORT_ERROR = load_extension(__package__, Path(__file__).parent)


def is_native_available() -> bool:
    return _ext is not None


def import_error() -> Exception | None:
    return _IMPORT_ERROR


def has_symbol(name: str) -> bool:
    return ext_has_symbol(_ext, name)


NATIVE_AVAILABLE = _ext is not None


def sparse_mla_attention(
    q_latent: mx.array,
    q_pe: mx.array,
    kv_latent: mx.array,
    k_pe: mx.array,
    topk_indices: mx.array,
    scale: float,
    causal: bool = True,
    topk_valid_prefix: bool = False,
    causal_prefix_indices: bool = False,
    topk_length: mx.array | None = None,
    causal_prefix_rows: int = 0,
    *,
    sinks: mx.array | None = None,
    stream=None,
) -> mx.array:
    fn = require_symbol(_ext, "sparse_mla_attention")
    extra = {} if sinks is None else {"sinks": sinks}
    return fn(
        q_latent,
        q_pe,
        kv_latent,
        k_pe,
        topk_indices,
        scale,
        causal=causal,
        topk_valid_prefix=topk_valid_prefix,
        causal_prefix_indices=causal_prefix_indices,
        topk_length=topk_length,
        causal_prefix_rows=causal_prefix_rows,
        **extra,
        **_native_stream_kwargs(stream),
    )


def block_mask_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    block_mask: mx.array,
    block_token_mask: mx.array,
    scale: float,
    causal: bool = True,
    *,
    sinks: mx.array | None = None,
    stream=None,
) -> mx.array:
    fn = require_symbol(_ext, "block_mask_attention")
    extra = {} if sinks is None else {"sinks": sinks}
    return fn(
        q,
        k,
        v,
        block_mask,
        block_token_mask,
        scale,
        causal=causal,
        **extra,
        **_native_stream_kwargs(stream),
    )


def compressed_sparse_attention(
    q: mx.array,
    local_kv: mx.array,
    pooled: mx.array,
    topk_indices: mx.array,
    sinks: mx.array,
    scale: float,
    q_offset: int,
    compress_ratio: int,
    local_window: int,
    *,
    stream=None,
) -> mx.array:
    return require_symbol(_ext, "compressed_sparse_attention")(
        q,
        local_kv,
        pooled,
        topk_indices,
        sinks,
        scale,
        q_offset,
        compress_ratio,
        local_window,
        **_native_stream_kwargs(stream),
    )


def packed_sparse_attention(
    q: mx.array,
    local_kv: mx.array,
    pooled: mx.array,
    topk_indices: mx.array,
    sinks: mx.array,
    scale: float,
    q_offset: int,
    compress_ratio: int,
    local_window: int,
    *,
    stream=None,
) -> mx.array:
    return require_symbol(_ext, "packed_sparse_attention")(
        q,
        local_kv,
        pooled,
        topk_indices,
        sinks,
        scale,
        q_offset,
        compress_ratio,
        local_window,
        **_native_stream_kwargs(stream),
    )


def sparse_gqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected_blocks: mx.array,
    scale: float,
    q_offset: int,
    *,
    key_tile: int = 128,
    dimension_tile: int = 32,
    stream=None,
) -> mx.array:
    """Exact Qwen4 main GQA over query-specific selected cache rows.

    The narrow native ABI consumes 512 chronological uint32 block IDs directly,
    expands each to four tokens, appends the causal tail in-kernel, and
    keeps QK scores, online softmax state, and the weighted output in fp32.
    It supports the batch-one ``16q/2kv/D256`` and ``24q/2kv/D256`` Qwen4
    geometries; callers own the portable gathered fallback for every other shape.
    """
    return require_symbol(_ext, "sparse_gqa_attention")(
        queries,
        keys,
        values,
        selected_blocks,
        scale,
        q_offset,
        key_tile,
        dimension_tile,
        **_native_stream_kwargs(stream),
    )


def roll_rows(
    x: mx.array,
    shifts: mx.array,
    axis: int,
    length: int,
    max_shift: int,
    *,
    stream=None,
) -> mx.array:
    return require_symbol(_ext, "roll_rows")(
        x,
        shifts,
        axis,
        length,
        max_shift,
        **_native_stream_kwargs(stream),
    )


def rowwise_gemm(
    lhs: mx.array,
    rhs: mx.array,
    transpose_rhs: bool,
    *,
    stream=None,
) -> mx.array:
    return require_symbol(_ext, "rowwise_gemm")(
        lhs,
        rhs,
        transpose_rhs,
        **_native_stream_kwargs(stream),
    )


def ring_gemm(
    lhs: mx.array,
    source: mx.array,
    indices: mx.array,
    transpose_rhs: bool,
    *,
    stream=None,
) -> mx.array:
    return require_symbol(_ext, "ring_gemm")(
        lhs,
        source,
        indices,
        transpose_rhs,
        **_native_stream_kwargs(stream),
    )


# Extensions built before the chunked-dispatch fix (issue #2225) reject the
# dispatch_budget kwarg, so only forward it when the rebuilt binding is
# present; those older builds keep the single-dispatch behavior.
_EXT_HAS_FA256_DISPATCH_BUDGET = ext_has_symbol(_ext, "FA256_HAS_DISPATCH_BUDGET")


def fa256_supports_dispatch_budget() -> bool:
    return _EXT_HAS_FA256_DISPATCH_BUDGET


def fa256_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    causal: bool = True,
    q_block: int = 32,
    k_block: int = 8,
    dispatch_budget: int = 0,
    *,
    stream=None,
) -> mx.array:
    fn = require_symbol(_ext, "fa256_attention")
    budget_kwargs: dict[str, int] = {}
    if _EXT_HAS_FA256_DISPATCH_BUDGET:
        budget_kwargs["dispatch_budget"] = int(dispatch_budget)
    return fn(
        q,
        k,
        v,
        scale,
        causal=causal,
        q_block=q_block,
        k_block=k_block,
        **budget_kwargs,
        **_native_stream_kwargs(stream),
    )


def sdpa_decode(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    causal: bool = False,
    mask: mx.array | None = None,
    sinks: mx.array | None = None,
    *,
    stream: mx.Stream | None = None,
    force_fallback: bool = False,
) -> mx.array:
    """Run native decode SDPA when its exact ABI accepts the inputs."""
    if (
        not force_fallback
        and _ext is not None
        and _ext.sdpa_decode_supported(q, k, v, stream)
    ):
        return _ext.sdpa_decode(q, k, v, scale, causal, mask, sinks, stream)
    return mx.fast.scaled_dot_product_attention(
        q,
        k,
        v,
        scale=scale,
        mask="causal" if causal and mask is None else mask,
        sinks=sinks,
    )


def __getattr__(name: str) -> Any:
    return ext_getattr(_ext, __name__, name)


def __dir__() -> list[str]:
    return ext_dir(globals(), _ext)
