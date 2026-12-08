# SPDX-License-Identifier: Apache-2.0
"""Fused windowed + pooled-sparse prefill attention for DeepSeek-V4.

During chunked prefill the stock path runs full N^2 scaled_dot_product_attention
with a materialized boolean mask, even though each query can only see
  local rows j: (p - window, p]          (causal + sliding window)
  pool rows  i: i < (p + 1) // ratio     (compressed KV, ratio in {4, 128})
plus a per-head attention sink. At ratio-4 chunk boundaries that is ~4x the
necessary FLOPs (measured 39-48 ms per layer-call at L=2048, head_dim=512).

This module computes the identical math with a single fused Metal kernel that
visits only visible rows (fp32 online softmax in fixed row order, sink in the
denominator). Any setup/runtime failure permanently falls back to the stock
path.
"""

import logging

import mlx.core as mx

from .sparse_attention_nax import sparse_topk_attention_nax

logger = logging.getLogger(__name__)

_kernel = None
_broken = False
_ready = False
_topk_ready = False


def wsdpa_prefill_route_active(*, topk: bool = False) -> bool:
    """Whether the matching WSDPA route is proven active in this process.

    Stay conservative until the matching kernel output has evaluated once.
    Setup/dispatch failures set ``_broken`` before returning to stock attention,
    and this live predicate then makes the memory profile price that fallback.
    """
    if _broken:
        return False
    return _topk_ready if topk else _ready


_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_KERNELS = {}


def _build_source(topk: bool) -> str:
    step = """
        float4 k0 = float4(row[lane + 0]), k1 = float4(row[lane + 32]);
        float4 k2 = float4(row[lane + 64]), k3 = float4(row[lane + 96]);
        float d = dot(qa0, k0) + dot(qa1, k1) + dot(qa2, k2) + dot(qa3, k3);
        d = simd_sum(d) * scale;
        float mn = max(m, d);
        float c = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float w = exp(d - mn);
        m = mn; s = s * c + w;
        a0 = a0 * c + w * k0; a1 = a1 * c + w * k1;
        a2 = a2 * c + w * k2; a3 = a3 * c + w * k3;"""
    k_decl = "    const int K = prm[6];\n" if topk else ""
    if topk:
        loops = f"""
    for (int r = 0; r < n_local; r++) {{
        const uint idx = (uint)(j0 + r);
        device const bfloat4 *row = kvr + (uint64_t)idx * 128;{step}
    }}
    device const uint *tk = (device const uint *)topk;
    const uint64_t tk_base = (uint64_t)t * (uint)K;
    for (int r = 0; r < K; r++) {{
        const uint idx = tk[tk_base + (uint)r];
        if ((int)idx >= pvis) break;
        device const bfloat4 *row = pol + (uint64_t)idx * 128;{step}
    }}"""
    else:
        loops = f"""
    const int total = n_local + pvis;
    for (int r = 0; r < total; r++) {{
        const bool is_pool = r >= n_local;
        const uint idx = is_pool ? (uint)(r - n_local) : (uint)(j0 + r);
        device const bfloat4 *row = (is_pool ? pol : kvr) + (uint64_t)idx * 128;{step}
    }}"""
    return f"""
    const uint t = threadgroup_position_in_grid.y, tid = thread_index_in_threadgroup;
    const uint head = threadgroup_position_in_grid.x * 4 + (tid / 32), lane = tid % 32;
    constant int *prm = (constant int *)&params[0];
    const int offset = prm[0], window = prm[1], ratio = prm[2], P = prm[3], S = prm[4], L = prm[5];
{k_decl}    const float scale = ((constant float *)&scalep[0])[0];
    const uint D = 512, p = (uint)offset + t;
    device const bfloat4 *qh = (device const bfloat4 *)(q + ((uint64_t)head * L + t) * D);
    float4 qa0 = float4(qh[lane + 0]), qa1 = float4(qh[lane + 32]), qa2 = float4(qh[lane + 64]), qa3 = float4(qh[lane + 96]);
    float m = -INFINITY, s = 0.0f;
    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const bfloat4 *kvr = (device const bfloat4 *)kv, *pol = (device const bfloat4 *)pooled;
    const int base = offset + L - S;
    const int j0 = max(base, (int)p - window + 1) - base, j1 = (int)p - base;
    const int pvis = min((int)((p + 1) / (uint)ratio), P), n_local = j1 - j0 + 1;
{loops}
    s += exp(float(((device const bfloat *)sinks)[head]) - m);
    const float inv = (s == 0.0f) ? 0.0f : 1.0f / s;
    device bfloat4 *oh = (device bfloat4 *)(out + ((uint64_t)head * L + t) * D);
    oh[lane + 0] = bfloat4(a0 * inv); oh[lane + 32] = bfloat4(a1 * inv);
    oh[lane + 64] = bfloat4(a2 * inv); oh[lane + 96] = bfloat4(a3 * inv);
"""


def _build_kernel(topk: bool):
    global _broken
    if _broken:
        return None
    if topk not in _KERNELS:
        try:
            _KERNELS[topk] = mx.fast.metal_kernel(
                name="dsv4_wsdpa_topk" if topk else "dsv4_wsdpa",
                input_names=(
                    ["q", "kv", "pooled", "topk", "sinks", "params", "scalep"]
                    if topk
                    else ["q", "kv", "pooled", "sinks", "params", "scalep"]
                ),
                output_names=["out"],
                source=_build_source(topk),
                header=_HEADER,
            )
        except Exception:
            _broken = True
            logger.warning(
                "DSV4 wsdpa kernel setup failed; using stock attention", exc_info=True
            )
            return None
    return _KERNELS[topk]


def _get_kernel():
    return _build_kernel(False)


def _get_topk_kernel():
    return _build_kernel(True)


def _run_wsdpa(q, kv, pooled, sinks, scale, offset, window, ratio, *, topk=None):
    global _broken, _ready, _topk_ready
    is_topk = topk is not None
    if isinstance(offset, mx.array) or _broken:
        return None
    if q.dtype != mx.bfloat16 or q.shape[0] != 1 or q.shape[1] != 64 or q.shape[3] != 512:
        return None
    if is_topk and (
        topk.dtype != mx.uint32
        or topk.ndim != 3
        or topk.shape[0] != 1
        or topk.shape[1] != q.shape[2]
        or pooled is None
        or pooled.shape[1] == 0
    ):
        return None
    kfn = _get_topk_kernel() if is_topk else _get_kernel()
    if kfn is None:
        return None
    try:
        heads, q_len, head_dim = q.shape[1], q.shape[2], q.shape[3]
        kv_len = kv.shape[2]
        pooled_len = 0 if pooled is None else pooled.shape[1]
        pol = (
            mx.contiguous(pooled[0])
            if pooled_len
            else mx.zeros((1, head_dim), dtype=q.dtype)
        )
        pvals = [offset, window, ratio, pooled_len, kv_len, q_len]
        if is_topk:
            pvals.append(topk.shape[2])
        inputs = (
            [mx.contiguous(q[0]), mx.contiguous(kv[0, 0]), pol, mx.contiguous(topk[0]), sinks]
            if is_topk
            else [mx.contiguous(q[0]), mx.contiguous(kv[0, 0]), pol, sinks]
        )
        inputs += [mx.array(pvals, dtype=mx.int32), mx.array([scale], dtype=mx.float32)]
        out = kfn(
            inputs=inputs,
            grid=(16 * 128, q_len, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(heads, q_len, head_dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
        if is_topk and not _topk_ready:
            mx.eval(out)
            _topk_ready = True
        elif not is_topk and not _ready:
            mx.eval(out)
            _ready = True
        return out[None]
    except Exception:
        _broken = True
        logger.warning("DSV4 wsdpa kernel disabled; using stock attention", exc_info=True)
        return None


def wsdpa_prefill(
    q: mx.array,
    kv: mx.array,
    pooled: mx.array | None,
    sinks: mx.array,
    scale: float,
    offset: int,
    window: int,
    ratio: int,
) -> mx.array | None:
    """Fused window+pool attention; returns [B, H, L, D] or None (fallback)."""
    return _run_wsdpa(q, kv, pooled, sinks, scale, offset, window, ratio)


def wsdpa_topk_prefill(
    q: mx.array,
    kv: mx.array,
    pooled: mx.array,
    topk: mx.array,
    sinks: mx.array,
    scale: float,
    offset: int,
    window: int,
    ratio: int,
) -> mx.array | None:
    """Fused window + indexer-topk pooled attention for ratio-4 prefill."""
    if not isinstance(offset, mx.array):
        out = sparse_topk_attention_nax(
            q, kv, pooled, topk, sinks, scale, offset, window, ratio
        )
        if out is not None:
            global _topk_ready
            _topk_ready = True
            return out
    return _run_wsdpa(q, kv, pooled, sinks, scale, offset, window, ratio, topk=topk)
