"""Tensor-unit (NAX) sparse MLA attention for GLM-5.3 on M5 GPUs.

GLM-5.3's DSA layers attend every query over its own top-k latent rows
(2048 + 3 tail slots, 64 heads, 512-wide NoPE latent; values are the same
latent rows). The native ``sparse_mla_attention`` kernel computes
this in fp32 on the classic SIMD matrix units at ~10-13 TFLOPS: ~42-54 ms
per layer per 2048-token chunk (4k-64k context, M5 Ultra).

This kernel keeps the native kernel's arithmetic -- fp32 scores scaled by
``scale * log2(e)``, unused slots excluded, online ``exp2`` softmax in
fp32, probabilities times bf16 values accumulated in fp32, one division at
the end -- but runs both products on the tensor units with fp32
accumulation. The fp32 probabilities enter the P x V product as two fp16
pieces (hi + lo, within 2^-24 absolute of p, the precision of p's own fp32
rounding at 1.0), each in one mixed fp16 x bf16 tensor op, as in the Qwen4
QSA tensor-unit kernel. With ``relaxed_precision`` the tensor unit would
round fp32 operands to ~11 significant bits (measured), which the native
kernel does not do.

Layout: one threadgroup per (query, 32-head half), 8 simdgroups. Per tile
of 128 top-k slots, simdgroup ``(hg, j4)`` computes the scores of heads
``hg * 16 .. + 16`` for key quarter ``j4`` over the whole latent (key rows
are read through the top-k indices, never gathered into memory), the
partial row max from its registers and, after one exchange of the four
partial maxima, exp2 and the hi / lo split of its 16 heads x 32 keys. The
pieces go to threadgroup memory in the tensor-op fragment layout (the QK
destination and the P x V left operand map lanes to the same (row, key)
pairs); then simdgroup ``(hg, j4)`` multiplies all of the tile's
probabilities with its 128-wide value slice. Tiles without any usable slot
(the indexer sorts unused slots last) are skipped. Every load's result is
used: in-flight loads whose destination registers are dead made a
software-pipelined variant nondeterministic on M5.
"""

from __future__ import annotations

from typing import Optional

import mlx.core as mx

from omlx.patches._shared_metal import (
    MPP_HEADER as _HEADER,
    build_nax_sparse_mla_512,
    nax_available as nax_sparse_mla_available,
)

_D_LATENT = 512
_HEADS_PER_GROUP = 32

_SOURCE = build_nax_sparse_mla_512(
    setup_src="""
    const int L = params[0], Kn = params[1], TOPK = params[2], q_off = params[3];
    const float scale_log2 = scale[0] * 1.44269504088896341f;
    const int q_abs = q_off + qi;""",
    sink_init="__SINK_INIT__",
    pe_setup="""
    const device T* qr0 = q + (ulong(head0 + fm) * L + qi) * D + fn;
    const device T* qr1 = q + (ulong(head0 + fm + 8) * L + qi) * D + fn;
__PE_SETUP__""",
    stage_src="""
    const device int32_t* idx_row = idx + ulong(qi) * TOPK;
    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int kp = slot < TOPK ? int(idx_row[slot]) : -1;
            if (kp < 0 || kp >= Kn || kp > q_abs) kp = -1;
            sel[b][tid] = kp;
            const bool any_live = simd_any(kp >= 0);
            if (lane == 0) live[b][sg] = any_live ? 1 : 0;
        }
    };""",
    n_slots_expr="TOPK",
    kv_src_k_expr="kv",
    kv_src_v0_expr="kv",
    kv_src_v1_expr="kv",
    m_init="-FLT_MAX",
    scale_mul="scale_log2",
    cand_expr="m == -FLT_MAX ? -FLT_MAX : m * scale_log2",
    factor_expr="fast::exp2(m_run[i] - mnew[i])",
    exp_fn="fast::exp2",
    plo_cond="1",
    pe_qk="__PE_QK__",
    epilogue_decl="const float denom = l_run[i] > 0.0f ? l_run[i] : 1.0f;",
    out_scale_op="/ denom",
)

# Hy4's variant: a 64-wide RoPE part added to every score (q_pe . k_pe of the
# same key row) and one learned sink per head, a key with a zero value that
# only joins the softmax denominator (as in MLX's attention: the running max
# starts at the sink, the running sum at one).
_SINK_INIT = """\
    for (short i = 0; i < 2; ++i) {
        m_run[i] = float(sinks[head0 + fm + i * 8]) * 1.44269504088896341f;
        l_run[i] = 1.0f;
    }
"""
_PE_SETUP = """\
    constexpr int DP = 64;
    const device T* qp0 = q_pe + (ulong(head0 + fm) * L + qi) * DP + fn;
    const device T* qp1 = q_pe + (ulong(head0 + fm + 8) * L + qi) * DP + fn;
"""
_PE_QK = """\
            const device T* pr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    pr[tn][i] = k_pe + ulong(max(kp, 0)) * DP + fn;
                }
            }
            for (short kk = 0; kk < DP; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qp0[kk + j];
                    qa[4 + j] = qp1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = pr[tn][i][kk + j];
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
"""
_D_PE = 64
_KERNELS: dict = {}


def _source(rope: bool, sinks: bool) -> str:
    return (
        _SOURCE.replace("__SINK_INIT__", _SINK_INIT if sinks else "")
        .replace("__PE_SETUP__", _PE_SETUP if rope else "")
        .replace("__PE_QK__", _PE_QK if rope else "")
    )


def _kernel(rope: bool = False, sinks: bool = False):
    if (rope, sinks) not in _KERNELS:
        inputs = ["q", "kv", "idx", "params", "scale"]
        if rope:
            inputs += ["q_pe", "k_pe"]
        if sinks:
            inputs.append("sinks")
        name = "omlx_glm_sparse_mla_nax_v2"
        if rope:
            name = "omlx_hy4_sparse_mla_nax" if sinks else "omlx_glm_dsa_sparse_mla_nax"
        _KERNELS[rope, sinks] = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=["out"],
            header=_HEADER,
            source=_source(rope, sinks),
        )
    return _KERNELS[rope, sinks]


def sparse_mla_attention_nax(
    q_latent: mx.array,
    kv_latent: mx.array,
    topk_indices: mx.array,
    scale: float,
    *,
    q_pe: mx.array | None = None,
    k_pe: mx.array | None = None,
    sinks: mx.array | None = None,
) -> Optional[mx.array]:
    """Causal sparse MLA for NoPE latents on the tensor units.

    q_latent: [1, H, L, 512], kv_latent: [1, 1, K, 512] (bf16/fp16, the
    last L rows are the queries' own positions), topk_indices:
    [1, 1, L, TOPK] int32 key rows (negative, >= K or past the query's
    position = unused slot). Hy4 also passes its RoPE part, q_pe
    [1, H, L, 64] and k_pe [1, 1, K, 64] (as does the GLM DSA family), and
    per-head sinks [H]. Returns
    [1, H, L, 512] or None when the inputs are outside what the kernel
    handles.
    """
    if not nax_sparse_mla_available():
        return None
    if (
        q_latent.ndim != 4
        or kv_latent.ndim != 4
        or topk_indices.ndim != 4
        or q_latent.shape[0] != 1
        or kv_latent.shape[:2] != (1, 1)
        or topk_indices.shape[:2] != (1, 1)
        or q_latent.shape[-1] != _D_LATENT
        or kv_latent.shape[-1] != _D_LATENT
        or q_latent.shape[1] % _HEADS_PER_GROUP != 0
        or q_latent.dtype not in (mx.float16, mx.bfloat16)
        or kv_latent.dtype != q_latent.dtype
        or topk_indices.dtype not in (mx.int32, mx.uint32)
    ):
        return None
    _, H, L, _ = q_latent.shape
    K = kv_latent.shape[2]
    topk = topk_indices.shape[-1]
    if L < 1 or K < L or topk_indices.shape[2] != L or topk < 1:
        return None
    rope = q_pe is not None
    if rope and (
        k_pe is None
        or q_pe.shape != (1, H, L, _D_PE)
        or k_pe.shape != (1, 1, K, _D_PE)
    ):
        return None
    if sinks is not None and (not rope or sinks.shape != (H,)):
        return None
    idx = topk_indices[0, 0]
    if idx.dtype != mx.int32:
        idx = idx.astype(mx.int32)
    params = mx.array([L, K, topk, K - L], dtype=mx.int32)
    inputs = [q_latent[0], kv_latent[0, 0], idx, params, mx.array([scale], mx.float32)]
    if rope:
        inputs += [
            mx.contiguous(q_pe[0].astype(q_latent.dtype)),
            mx.contiguous(k_pe[0, 0].astype(q_latent.dtype)),
        ]
    if sinks is not None:
        inputs.append(sinks.astype(mx.float32))
    out = _kernel(rope, sinks is not None)(
        inputs=inputs,
        template=[("T", q_latent.dtype)],
        grid=(L * 256, H // _HEADS_PER_GROUP, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(H, L, _D_LATENT)],
        output_dtypes=[q_latent.dtype],
    )[0]
    return out[None]
