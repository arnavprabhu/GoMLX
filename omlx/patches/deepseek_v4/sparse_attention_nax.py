# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) window + top-k pooled attention for DeepSeek V4 prefill.

Same math as the ``dsv4_wsdpa_topk`` kernel (``wsdpa_attention.py``): query
``p`` attends its sliding-window rows ``(p - window, p]`` of the local KV,
then its indexer-selected pooled rows ``i < (p + 1) // ratio``, with fp32
scores, an fp32 online softmax and a per-head sink in the denominator.

The layout is the GLM-5.3 sparse MLA tensor-unit kernel's
(``patches/glm_moe_dsa/sparse_mla_nax.py``): one threadgroup per (query,
32-head half), 8 simdgroups, 128-slot tiles; Q K^T and P V run on the tensor
units with fp32 accumulation, and the fp32 probabilities enter P V as two
fp16 pieces (hi + lo). Added for V4: the slot list is the window rows
(computed from the offset, no index array) followed by the top-k rows, each
slot reads from its own KV source, and the sink joins the final denominator.

Versus ``dsv4_wsdpa_topk`` only the fp32 summation order differs (and the
running maximum advances per 128-slot tile instead of per row), so outputs
agree to bf16 rounding. A top-k row counts when ``idx < (p + 1) // ratio``;
with the indexer's temporally sorted rows that is the native kernel's
break-at-first-invisible rule.

DeepSeek V4.1 reuses the kernel on its decoded KV rows with two template
switches: ``QT`` reads the query token-major ``[L, H, 512]`` instead of
``[H, L, 512]``, and ``PLO = 0`` drops the low fp16 piece of P, since V4.1's
reference already rounds P to bf16 before P V.
"""

from __future__ import annotations

import logging
from typing import Optional

import mlx.core as mx

from omlx.patches._shared_metal import (
    MPP_HEADER as _HEADER,
    build_nax_sparse_mla_512,
    get_or_compile_kernel,
    nax_available as nax_sparse_attention_available,
)

logger = logging.getLogger(__name__)

_D = 512
_HEADS_PER_GROUP = 32
# Short verify blocks stay on the native kernel.
MIN_ROWS = 16

_BROKEN: set = set()
_READY: set = set()

_SOURCE = build_nax_sparse_mla_512(
    setup_src="""
    const int offset = params[0], W = params[1], ratio = params[2], NP = params[3];
    const int NS = params[4], L = params[5], K = params[6], H = params[7];
    const int SLOTS = W + K;
    const float scale = scalep[0];""",
    stage_src="""
    const int p_abs = offset + qi;
    const int base = offset + L - NS;
    const int j0 = max(base, p_abs - W + 1) - base;
    const int n_local = p_abs - base - j0 + 1;
    const int pvis = min((p_abs + 1) / ratio, NP);
    const device T* qr0 = q + (QT ? ulong(qi) * H + head0 + fm : ulong(head0 + fm) * L + qi) * D + fn;
    const device T* qr1 = q + (QT ? ulong(qi) * H + head0 + fm + 8 : ulong(head0 + fm + 8) * L + qi) * D + fn;
    const device T* qt0 = qtail + (ulong(qi) * H + head0 + fm) * QTAIL + fn - (D - QTAIL);
    const device T* qt1 = qt0 + 8 * QTAIL;
    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) row = slot < n_local ? j0 + slot : -1;
            else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * K + slot - W];
                row = idx < uint(pvis) ? int(idx) : -1;
            }
            sel[b][tid] = row;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0) live[b][sg] = any_live ? 1 : 0;
        }
    };""",
    n_slots_expr="SLOTS",
    kv_src_k_expr="t * BK + k < W ? kv : pooled",
    kv_src_v0_expr="t * BK + k0 < W ? kv : pooled",
    kv_src_v1_expr="t * BK + k1 < W ? kv : pooled",
    m_init="-INFINITY",
    scale_mul="scale",
    cand_expr="m * scale",
    factor_expr="m_run[i] == -INFINITY ? 0.0f : exp(m_run[i] - mnew[i])",
    exp_fn="exp",
    plo_cond="PLO",
    epilogue_decl="const float denom = l_run[i] + exp(float(sinks[head]) - m_run[i]);\n        const float inv = denom == 0.0f ? 0.0f : 1.0f / denom;",
    out_scale_op="* inv",
    qk_q_setup=(
        "                const device T* q0 = kk < D - QTAIL ? qr0 : qt0;\n"
        "                const device T* q1 = kk < D - QTAIL ? qr1 : qt1;\n"
    ),
    q0_var="q0",
    q1_var="q1",
)

_KERNELS: dict[str, object] = {}


def _get_kernel():
    return get_or_compile_kernel(
        _KERNELS,
        "omlx_dsv4_sparse_attention_nax",
        ["q", "kv", "pooled", "topk", "sinks", "params", "scalep", "qtail"],
        ["out"],
        _SOURCE,
        _HEADER,
    )


def nax_sparse_attention_ready(q_token_major: bool = False, p_lo: bool = True) -> bool:
    """True once that kernel instantiation has run in this process."""
    return any(key[:2] == (q_token_major, p_lo) for key in _READY)


def sparse_topk_attention_nax(
    q: mx.array,
    kv: mx.array,
    pooled: mx.array,
    topk: mx.array,
    sinks: mx.array,
    scale: float,
    offset: int,
    window: int,
    ratio: int,
    *,
    q_token_major: bool = False,
    p_lo: bool = True,
    q_tail: Optional[mx.array] = None,
) -> Optional[mx.array]:
    """``wsdpa_topk_prefill`` on the tensor units, or None.

    q: [1, H, L, 512] bf16 with H a multiple of 32 ([1, L, H, 512] with
    ``q_token_major``); kv: [1, 1, S, 512] bf16 local rows (row 0 is absolute
    position ``offset + L - S``); pooled: [1, P, 512] bf16; topk: [1, L, K]
    uint32, temporally sorted; sinks: [H]. ``p_lo=False`` feeds P V a single
    fp16 piece of P. ``q_tail`` [1, L, H, R] replaces the last R channels of
    ``q``. Returns [1, H, L, 512] bf16.
    """
    tail = 0 if q_tail is None else q_tail.shape[-1]
    key = (bool(q_token_major), bool(p_lo), tail)
    if key in _BROKEN or not nax_sparse_attention_available() or q.ndim != 4:
        return None
    heads, length = (q.shape[2], q.shape[1]) if q_token_major else q.shape[1:3]
    if (
        q.shape[0] != 1
        or heads % _HEADS_PER_GROUP
        or q.shape[3] != _D
        or q.dtype != mx.bfloat16
        or length < MIN_ROWS
        or kv.ndim != 4
        or kv.shape[:2] != (1, 1)
        or kv.shape[3] != _D
        or kv.dtype != mx.bfloat16
        or kv.shape[2] == 0
        or pooled is None
        or pooled.ndim != 3
        or pooled.shape[0] != 1
        or pooled.shape[1] == 0
        or pooled.shape[2] != _D
        or pooled.dtype != mx.bfloat16
        or topk.dtype != mx.uint32
        or topk.ndim != 3
        or topk.shape[:2] != (1, length)
        or topk.shape[2] == 0
        or sinks.shape != (heads,)
        or window < 1
        or ratio < 1
        or offset < 0
        or not scale > 0
    ):
        return None
    try:
        params = mx.array(
            [
                offset,
                window,
                ratio,
                pooled.shape[1],
                kv.shape[2],
                length,
                topk.shape[2],
                heads,
            ],
            dtype=mx.int32,
        )
        q = mx.contiguous(q.squeeze(0))
        out = _get_kernel()(
            inputs=[
                q,
                mx.contiguous(kv.squeeze((0, 1))),
                mx.contiguous(pooled.squeeze(0)),
                mx.contiguous(topk.squeeze(0)),
                sinks.astype(mx.float32),
                params,
                mx.array([scale], dtype=mx.float32),
                q if q_tail is None else q_tail,
            ],
            template=[
                ("T", mx.bfloat16),
                ("QT", key[0]),
                ("PLO", key[1]),
                ("QTAIL", tail),
            ],
            grid=(length * 256, heads // _HEADS_PER_GROUP, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(heads, length, _D)],
            output_dtypes=[mx.bfloat16],
        )[0]
        if key not in _READY:
            # Compile and run once here so a kernel failure falls back.
            mx.eval(out)
            _READY.add(key)
    except Exception:
        _BROKEN.add(key)
        logger.warning(
            "DSV4 tensor-unit sparse attention kernel failed; using wsdpa topk",
            exc_info=True,
        )
        return None
    return out[None]
