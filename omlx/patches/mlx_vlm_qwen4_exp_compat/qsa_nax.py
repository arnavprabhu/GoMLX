# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) QSA main attention, one query per threadgroup.

Qwen4-Exp QSA lets every query attend its own top-512 four-token key blocks
plus the zero-to-three token causal tail. Each threadgroup here is one
(query, KV head): its 8 or 12 grouped heads are the rows of one 16-row
tensor-unit tile (the rest idle) and two simdgroups split the head dim (MLX
attention_nax_dsplit organization: each owns 128 of the 256 dims of Q K^T and
of P V, and they add their partial scores through threadgroup memory). The
threadgroup walks the query's ascending selection list 8 blocks (32 keys) per
step, then its tail block, so every step is exactly the query's own keys: no
block unions, no per-row masks (only tail tokens past the query and the slots
past the list are -inf).

Throughput: the key loop is latency bound, so the kernel keeps its register
and threadgroup-memory footprint small for occupancy: Q is re-read from
device memory (L1) each step instead of held in registers, S and O live in
persistent tensor-unit cooperative tensors (no per-MMA operand copies),
tensor ops are 16x32x32 (Q K^T over 32 head dims; P V with the fp16 hi and lo
pieces of P packed along K), and O is only rescaled when a row max changed.

Numerics: scores are bf16 x bf16 products accumulated in fp32 and
the online softmax runs in fp32. The tensor unit truncates a float operand to
tf32, so ``P @ V`` takes the fp32 probabilities as two fp16 pieces, hi =
fp16(P) and lo = fp16(P - hi), whose sum is P within 2^-24 absolute (the size
of P's own fp32 rounding); the softmax denominator uses the fp32 P. Only the
fp32 summation grouping differs from the native kernel.
"""

from __future__ import annotations

import functools
import logging

import mlx.core as mx

from omlx.patches._shared_metal import (
    MPP_METAL_HEADER as _ATTN_HEADER,
)
from omlx.patches._shared_metal import (
    build_nax_dsplit_attention,
)
from omlx.patches._shared_metal import (
    nax_available as nax_available,
)

logger = logging.getLogger(__name__)

# How P (fp32 probabilities) enters the P @ V tensor-unit MMA:
#   "half2" (default): fp16 hi + fp16 lo pieces, |error| <= 2^-24 per probability.
#   "bf16x3": three bf16 pieces (8+8+8 mantissa bits), fp32-exact for normal P.
PV_MODE = "half2"
_PV_MODES = {
    "half2": (mx.float16, 2),
    "bf16x3": (mx.bfloat16, 3),
}
HEAD_DIM = 256
COMPRESS = 4
TOPK = 512

_ATTN_SOURCE = build_nax_dsplit_attention(
    head_dim=256,
    setup_src="""
    constexpr int SB = 8;
    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const int q_offset = params[0], kL = params[1];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);
    const int ntail = p + 1 - (complete << 2);
    const int U = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (U + SB - 1) / SB;
    const bool r1_ok = fm + 8 < GQA;
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);
    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v + kvh * v_strides[1] + dh * 128 + fcol;
    const device bfloat* qp0 = (const device bfloat*)q + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + h1 * sqh + tq * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;""",
    step_loop_begin="""
    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4], ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(0);
    for (int step = 0; step < nsteps; ++step) {
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r)
        krow[r] = uint(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) nvis[f] = ncol_n[f];
      if (step + 1 < nsteps) fetch((step + 1) * SB);""",
    krow_ok_expr="j < nvis[f]",
    r1_guard_src="      if (i == 1 && !r1_ok) continue;",
    out_ptr_src="(device bfloat*)out + (size_t(tq) * (2 * GQA) + (i == 0 ? h0 : h1)) * D + dh * 128 + fcol",
    pt_type="PT",
    pv_k_expr="PV_TERMS == 2 ? 32 : 16",
    pv_terms_expr="PV_TERMS",
    qb_mask_expr="r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0)",
)


@functools.cache
def _attn_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_query_attention",
        input_names=["q", "k", "v", "sel", "params", "scale"],
        output_names=["out"],
        source=_ATTN_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


def sparse_gqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected_blocks: mx.array,
    *,
    q_offset: int,
    scale: float | None = None,
) -> mx.array:
    """QSA main attention for ``queries`` [1, H, Lq, 256] at absolute rows
    ``q_offset ..``, K/V [1, 2, kL, 256], chronological ``selected_blocks``
    [1, Lq, 512]. Returns [1, Lq, H, 256].

    Q/K/V may be strided views (cache buffers with spare capacity, sequence
    slices) but their head dim must be contiguous and 16-byte aligned, as for
    the native kernel.
    """

    lq = queries.shape[2]
    kl = keys.shape[2]
    gqa = queries.shape[1] // keys.shape[1]
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = selected_blocks.reshape(lq, TOPK)
    if sel.dtype != mx.int32:
        sel = sel.astype(mx.int32)
    sel = mx.contiguous(sel)
    pt, terms = _PV_MODES[PV_MODE]
    params = mx.array([q_offset, kl], dtype=mx.int32)
    (out,) = _attn_kernel()(
        inputs=[
            queries,
            keys,
            values,
            sel,
            params,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("GQA", gqa),
            ("TOPK", TOPK),
            ("PT", pt),
            ("PV_TERMS", terms),
        ],
        grid=(lq * 64, keys.shape[1], 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, lq, queries.shape[1], HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out
