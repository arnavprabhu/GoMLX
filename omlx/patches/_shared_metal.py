# SPDX-License-Identifier: Apache-2.0
"""Shared Metal header loaders and MLX primitive extracts for patch kernels."""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import mlx.core as mx

MLX_UTILS_HEADERS = (
    "mlx/backend/metal/kernels/utils.h",
    "mlx/backend/metal/kernels/bf16.h",
    "mlx/backend/metal/kernels/bf16_math.h",
    "mlx/backend/metal/kernels/complex.h",
    "mlx/backend/metal/kernels/defines.h",
    "mlx/backend/metal/kernels/logging.h",
)

_DEQUANTIZE_END_RE = re.compile(
    r"template <typename U, int N, int bits, typename W>\s*"
    r"inline void dequantize\b.*?\n\}",
    re.S,
)


@lru_cache(maxsize=32)
def read_mlx_headers(
    paths: tuple[str, ...],
    skip: tuple[str, ...] = (),
) -> Optional[str]:
    """Flatten quoted mlx/ Metal headers from the installed mlx package."""
    root = Path(mx.__file__).parent / "include"
    if not root.is_dir():
        return None
    seen = {root / p for p in skip}

    def expand(rel: str) -> str:
        path = root / rel
        if path in seen:
            return ""
        seen.add(path)
        lines = []
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith('#include "mlx/') and stripped.endswith('"'):
                lines.append(expand(stripped[len('#include "') : -1]))
            elif stripped != "#pragma once":
                lines.append(line)
        return "\n".join(lines)

    try:
        return "\n".join(expand(p) for p in paths) + "\n"
    except OSError:
        return None


@lru_cache(maxsize=1)
def read_quantized_primitives() -> str:
    """Return get_pack_factor/get_bytes_per_pack/load_vector/qdot/dequantize from MLX quantized.h."""
    path = Path(mx.__file__).parent / "include/mlx/backend/metal/kernels/quantized.h"
    text = path.read_text()
    match = _DEQUANTIZE_END_RE.search(text)
    if match is None:
        raise RuntimeError("Could not locate dequantize() in MLX quantized.h")
    return "\n".join(
        line
        for line in text[: match.end()].splitlines()
        if "function_constant(" not in line and not line.startswith("#include <metal_")
    )


MPP_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

MPP_METAL_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
"""


_NAX_MODULE = None


def nax_available() -> bool:
    """True when the host GPU exposes Apple M5 tensor-unit (NAX) kernels."""
    global _NAX_MODULE
    try:
        mod = _NAX_MODULE
        if mod is None:
            from omlx.custom_kernels import nax as mod

            _NAX_MODULE = mod
        return bool(mod.is_nax_available())
    except Exception:
        return False


TOPK_ARGMAX_MSL = """
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = -1;
        for (int e = int(t); e < E; e += TG) {
            float v = choice[e];
            if (!(v < bv)) { bv = v; bi = e; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi > bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { red_v[sg] = bv; red_i[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            bv = lane < uint(NSG) ? red_v[lane] : -INFINITY;
            bi = lane < uint(NSG) ? red_i[lane] : -1;
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi > bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                if (CLAMP_BI) bi = bi < 0 ? 0 : bi;
                sel[k] = bi;
                sel_v[k] = bv;
                choice[bi] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def build_nax_sparse_mla_512(
    *,
    setup_src: str,
    stage_src: str,
    n_slots_expr: str,
    kv_src_k_expr: str,
    kv_src_v0_expr: str,
    kv_src_v1_expr: str,
    m_init: str,
    scale_mul: str,
    cand_expr: str,
    factor_expr: str,
    exp_fn: str,
    plo_cond: str,
    epilogue_decl: str,
    out_scale_op: str,
    sink_init: str = "",
    pe_setup: str = "",
    pe_qk: str = "",
    qk_q_setup: str = "",
    q0_var: str = "qr0",
    q1_var: str = "qr1",
) -> str:
    """Build 512-dim 128-slot NAX sparse attention source for DSV4 and GLM/Hy4."""
    return f"""
    constexpr int D = 512;
    constexpr int BK = 128;
    const int qi = int(threadgroup_position_in_grid.x);
    const int hh = int(threadgroup_position_in_grid.y);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;
    const int head0 = hh * 32 + hg * 16;
{setup_src}

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup half p_hi[2][BK / 16][32 * 8];
    threadgroup half p_lo[2][BK / 16][32 * 8];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pm = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) {{
        o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f;
    }}
    float m_run[2] = {{{m_init}, {m_init}}};
    float l_run[2] = {{0.0f, 0.0f}};
{sink_init}
{pe_setup}
{stage_src}
    const int n_tiles = ({n_slots_expr} + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < n_tiles; ++t) {{
        const int buf = t & 1;
        const int tile_slots = min(BK, {n_slots_expr} - t * BK);
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }}
        auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;
        if (j4 * 32 < tile_slots) {{
            const device T* kr[2][2];
            for (short tn = 0; tn < 2; ++tn) {{
                for (short i = 0; i < 2; ++i) {{
                    const int k = j4 * 32 + tn * 16 + fm + i * 8;
                    const int row = sel[buf][k];
                    kr[tn][i] = ({kv_src_k_expr}) + ulong(max(row, 0)) * D + fn;
                }}
            }}
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < D; kk += 16) {{
{qk_q_setup}                for (short j = 0; j < 4; ++j) {{
                    qa[j] = {q0_var}[kk + j];
                    qa[4 + j] = {q1_var}[kk + j];
                }}
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i)
                        for (short j = 0; j < 4; ++j)
                            kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
                qk_op.run(qa, kb, sc);
            }}
{pe_qk}
        }}
        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = sel[buf][j4 * 32 + tn * 16 + fn + j] >= 0;
        float pmx[2];
        for (short i = 0; i < 2; ++i) {{
            float m = {m_init};
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }}
        if (row_writer) {{
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {{
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                                max(red_max[hg][2][r], red_max[hg][3][r]));
            const float cand = {cand_expr};
            mnew[i] = max(m_run[i], cand);
            factor[i] = {factor_expr};
            m_run[i] = mnew[i];
        }}
        float rs[2] = {{0.0f, 0.0f}};
        for (short tn = 0; tn < 2; ++tn) {{
            vec<half, 8> h, lo;
            for (short i = 0; i < 2; ++i) {{
                for (short j = 0; j < 4; ++j) {{
                    const float e = ok[tn][j]
                        ? {exp_fn}(float(sc[tn * 8 + i * 4 + j]) * {scale_mul} - mnew[i])
                        : 0.0f;
                    const half hi = half(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = ({plo_cond}) ? half(e - float(hi)) : half(0.0f);
                    rs[i] += e;
                }}
            }}
            const int ks = j4 * 2 + tn;
            *(threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]) = h;
            if ({plo_cond}) *(threadgroup vec<half, 8>*)(&p_lo[hg][ks][lane * 8]) = lo;
        }}
        for (short i = 0; i < 2; ++i) {{
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }}
        if (row_writer) {{
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {{
            for (short e = 0; e < 16; ++e) {{
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }}
        }}
        for (short i = 0; i < 2; ++i) {{
            const int r = fm + i * 8;
            const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }}
        const int n_ks = (tile_slots + 15) / 16;
        for (short ks = 0; ks < n_ks; ++ks) {{
            const vec<half, 8> h = *(const threadgroup vec<half, 8>*)(&p_hi[hg][ks][lane * 8]);
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
            if ({plo_cond}) {{
                const vec<half, 8> lo = *(const threadgroup vec<half, 8>*)(&p_lo[hg][ks][lane * 8]);
                for (short e = 0; e < 8; ++e) pm[e] = lo[e];
            }}
            const int k0 = ks * 16 + fm;
            const int k1 = ks * 16 + fm + 8;
            const device T* v0 = ({kv_src_v0_expr}) + ulong(max(sel[buf][k0], 0)) * D + j4 * 128 + fn;
            const device T* v1 = ({kv_src_v1_expr}) + ulong(max(sel[buf][k1], 0)) * D + j4 * 128 + fn;
            for (short np = 0; np < 4; ++np) {{
                for (short tn = 0; tn < 2; ++tn)
                    for (short j = 0; j < 4; ++j) {{
                        pb[tn * 8 + j] = v0[np * 32 + tn * 16 + j];
                        pb[tn * 8 + 4 + j] = v1[np * 32 + tn * 16 + j];
                    }}
                if (np == 0) {{ pv_op.run(pa, pb, o0); if ({plo_cond}) pv_op.run(pm, pb, o0); }}
                else if (np == 1) {{ pv_op.run(pa, pb, o1); if ({plo_cond}) pv_op.run(pm, pb, o1); }}
                else if (np == 2) {{ pv_op.run(pa, pb, o2); if ({plo_cond}) pv_op.run(pm, pb, o2); }}
                else {{ pv_op.run(pa, pb, o3); if ({plo_cond}) pv_op.run(pm, pb, o3); }}
            }}
        }}
    }}
    for (short i = 0; i < 2; ++i) {{
        const int head = head0 + fm + i * 8;
        {epilogue_decl}
        device T* orow = out + (ulong(head) * L + qi) * D + j4 * 128 + fn;
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) {{
                const short e = tn * 8 + i * 4 + j;
                orow[tn * 16 + j] = T(o0[e] {out_scale_op});
                orow[32 + tn * 16 + j] = T(o1[e] {out_scale_op});
                orow[64 + tn * 16 + j] = T(o2[e] {out_scale_op});
                orow[96 + tn * 16 + j] = T(o3[e] {out_scale_op});
            }}
    }}
"""


def build_nax_dsplit_attention(
    *,
    head_dim: int,
    setup_src: str,
    step_loop_begin: str,
    krow_ok_expr: str,
    r1_guard_src: str,
    out_ptr_src: str,
    inv_sum_expr: str = "1.0f / sum_s[i]",
    pt_type: str = "half",
    pv_k_expr: str = "32",
    pv_terms_expr: str = "2",
    qb_mask_expr: str = "*(const device vec<bfloat, 8>*)(qp1 + 32 * jj)",
) -> str:
    """Build 2-simdgroup dsplit NAX attention source for QSA (D=256) and MSA (D=128)."""
    tdh = head_dim // 32
    of_decls = "\n".join(
        f"    auto of{k} = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();"
        for k in range(tdh // 2)
    )
    of_zero = " ".join(f"of{k}[i] = 0.0f;" for k in range(tdh // 2))
    of_scale = "\n".join(
        f"            of{k}[8 * h + j] *= factor[0];\n"
        f"            of{k}[8 * h + 4 + j] *= factor[1];"
        for k in range(tdh // 2)
    )
    def _branch(idx_name, k, total):
        cond = f" ({idx_name} == {2 * k})" if k < total - 1 else ""
        kw = "if" if k == 0 else "else if" if k < total - 1 else "else"
        return f"{kw}{cond}"

    def _branch_jj(k, total):
        cond = f" (jj == {k})" if k < total - 1 else ""
        kw = "if" if k == 0 else "else if" if k < total - 1 else "else"
        return f"{kw}{cond}"

    pv_dispatch = "\n            ".join(
        f"{_branch('id', k, tdh // 2)} {{ pv_op.run(pa_ct, vb_ct, of{k}); }}"
        for k in range(tdh // 2)
    )
    out_cases = "\n          ".join(
        f"{_branch_jj(k, tdh // 2)} {{ e0 = of{k}[4 * i + j]; e1 = of{k}[8 + 4 * i + j]; }}"
        for k in range(tdh // 2)
    )
    return f"""
    constexpr int D = {head_dim};
    constexpr int TDH = {tdh};
    constexpr int PV_K = {pv_k_expr};
    threadgroup float xchg[2][8 * 32];
{setup_src}
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<{pt_type}, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<{pt_type}, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
{of_decls}
    UNROLL for (short i = 0; i < 16; ++i) {{ {of_zero} }}
    float max_s[2] = {{-FLT_MAX, -FLT_MAX}};
    float sum_s[2] = {{0.0f, 0.0f}};
{step_loop_begin}
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {{
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = {qb_mask_expr};
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
        UNROLL for (short j = 0; j < 4; ++j) {{
          qa_ct[j] = qa[j]; qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j]; qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j]; kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j]; kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j]; kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j]; kb_ct[28 + j] = a3[4 + j];
        }}
        qk_op.run(qa_ct, kb_ct, s_ct);
      }}
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {{ s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }}
      UNROLL for (short f = 0; f < 2; ++f) {{
        threadgroup float* mine = xchg[dh];
        const threadgroup float* peer = xchg[1 - dh];
        UNROLL for (short i = 0; i < 8; ++i) mine[lane * 8 + i] = s[f][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) s[f][i] += peer[lane * 8 + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
      UNROLL for (short f = 0; f < 2; ++f) {{
        UNROLL for (short j = 0; j < 4; ++j) {{
          const bool ok = {krow_ok_expr};
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }}
      }}
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {{
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f)
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f)
          UNROLL for (short j = 0; j < 4; ++j) {{
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }}
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }}
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {{
        UNROLL for (short h = 0; h < 2; ++h) {{
          UNROLL for (short j = 0; j < 4; ++j) {{
{of_scale}
          }}
        }}
      }}
      UNROLL for (short f = 0; f < 2; ++f) {{
        vec<{pt_type}, 8> pc[{pv_terms_expr}];
        {{
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < {pv_terms_expr}; ++tt) {{
            UNROLL for (short i = 0; i < 8; ++i) {{
              const {pt_type} piece = {pt_type}(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }}
          }}
        }}
        UNROLL for (short id = 0; id < TDH; id += 2) {{
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
          UNROLL for (short j = 0; j < 4; ++j) {{
            vb_ct[j] = ra[j]; vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j]; vb_ct[12 + j] = rb[4 + j];
            if (PV_K == 32) {{
              vb_ct[16 + j] = ra[j]; vb_ct[20 + j] = rb[j];
              vb_ct[24 + j] = ra[4 + j]; vb_ct[28 + j] = rb[4 + j];
            }}
          }}
          UNROLL for (short tt = 0; tt < {pv_terms_expr}; tt += PV_K / 16) {{
            UNROLL for (short i = 0; i < 8; ++i) {{
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) pa_ct[8 + i] = pc[tt + 1][i];
            }}
            {pv_dispatch}
          }}
        }}
      }}
    }}
    UNROLL for (short i = 0; i < 2; ++i) {{
{r1_guard_src}
      const float rr = {inv_sum_expr};
      device bfloat* o = {out_ptr_src};
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {{
        vec<bfloat, 8> w;
        UNROLL for (short j = 0; j < 4; ++j) {{
          float e0, e1;
          {out_cases}
          w[j] = bfloat(e0 * rr);
          w[4 + j] = bfloat(e1 * rr);
        }}
        *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
      }}
    }}
"""


_GPU_ARCH_GEN_RE = re.compile(r"applegpu_g(\d+)")


@lru_cache(maxsize=1)
def gpu_arch_name() -> str:
    """Return the active GPU architecture string (e.g. 'applegpu_g17d'), or ''."""
    try:
        return str(mx.device_info().get("architecture", ""))
    except Exception:
        return ""


@lru_cache(maxsize=1)
def gpu_arch_generation() -> Optional[int]:
    """Return the Apple GPU generation number (e.g. 15 for 'applegpu_g15d'), or None."""
    match = _GPU_ARCH_GEN_RE.match(gpu_arch_name())
    return int(match.group(1)) if match is not None else None


@lru_cache(maxsize=1)
def gpu_arch_class() -> str:
    """Return the final architecture character of the active GPU (e.g. 'd' or 's')."""
    return gpu_arch_name()[-1:]


def get_or_compile_kernel(
    cache: dict[str, object],
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str | Callable[[], str],
    header: str = "",
    *,
    ensure_row_contiguous: bool = True,
    compile_options: dict[str, object] | None = None,
):
    """Return a cached Metal kernel compiled with ``mx.fast.metal_kernel``."""
    kernel = cache.get(name)
    if kernel is None:
        src = source() if callable(source) else source
        if compile_options is not None:
            kernel = mx.fast.metal_kernel(
                name=name,
                input_names=input_names,
                output_names=output_names,
                header=header,
                source=src,
                ensure_row_contiguous=ensure_row_contiguous,
                compile_options=compile_options,
            )
        else:
            kernel = mx.fast.metal_kernel(
                name=name,
                input_names=input_names,
                output_names=output_names,
                header=header,
                source=src,
                ensure_row_contiguous=ensure_row_contiguous,
            )
        cache[name] = kernel
    return kernel


HC_TG_LOAD_HEADER = r"""
template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}
"""

RMS_INV_HEADER = r"""
inline float omlx_rms_inv(
    float acc,
    threadgroup float* local_sums,
    threadgroup float* inv_mean,
    uint lane,
    uint sg,
    float width,
    float eps) {
    acc = simd_sum(acc);
    if (sg == 0) {
        local_sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        local_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        acc = simd_sum(local_sums[lane]);
        if (lane == 0) {
            inv_mean[0] = metal::precise::rsqrt(acc / width + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return inv_mean[0];
}

template <uint KV, bool ZERO = true>
inline float omlx_rms_inv(
    thread float (&acc)[KV],
    uint stride,
    threadgroup float* local_sums,
    threadgroup float* inv_mean,
    uint lane,
    uint sg,
    float width,
    float eps) {
    if (ZERO) {
        if (sg == 0) {
            local_sums[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k = 0; k < KV; ++k) {
        const float s = simd_sum(acc[k]);
        if (lane == 0) {
            local_sums[k * stride + sg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float t = simd_sum(local_sums[lane]);
        if (lane == 0) {
            inv_mean[0] = metal::precise::rsqrt(t / width + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return inv_mean[0];
}
"""


def build_sdpa_pass2_source(*, gated: bool = False, rows_indexed: bool = False) -> str:
    """Build MLX-compatible 2-pass FlashDecoding combine kernel source."""
    if rows_indexed:
        q_offset_src = (
            "    const int q_head = threadgroup_position_in_grid.x;\n"
            "    const int row = threadgroup_position_in_grid.y;\n"
            "    const int H = threadgroups_per_grid.x;\n"
            "    const size_t q_offset = (size_t)row * H + q_head;"
        )
    else:
        q_offset_src = "    const size_t q_offset = threadgroup_position_in_grid.x;"
    store_expr = (
        "static_cast<T>(o[i]) * gate[out_base + i]" if gated else "static_cast<T>(o[i])"
    )
    return f"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    thread U o[elem_per_thread] = {{0}};
    threadgroup U outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
{q_offset_src}
    const device T* pp = partials + q_offset * BLOCKS * D + simd_gid * D
        + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;

    U sum_exp_score = 0.0;
    U max_score = Limits<U>::finite_min;

    for (int b = 0; b < BLOCKS / BN; ++b) {{
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }}
    max_score = simd_max(max_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {{
        U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }}
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {{
        U factor = fast::exp(mp[simd_gid] - max_score);
        if constexpr (metal::is_same_v<T, half>) {{
            factor *= sp[simd_gid];
        }}
        for (int i = 0; i < elem_per_thread; i++) {{
            o[i] += factor * static_cast<U>(pp[i]);
        }}
        mp += BN;
        sp += BN;
        pp += BN * D;
    }}

    for (int i = 0; i < elem_per_thread; i++) {{
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (simd_lid == 0) {{
        const size_t out_base = q_offset * D + simd_gid * elem_per_thread;
        for (int i = 0; i < elem_per_thread; i++) {{
            out[out_base + i] = {store_expr};
        }}
    }}
"""


def install_sdpa_hook(
    wrap_factory: Callable[[Callable, bool], Callable],
    *,
    require_lm: bool = False,
) -> bool:
    """Wrap scaled_dot_product_attention on mlx_lm/mlx_vlm base and imported models."""
    targets = (("mlx_lm.models", False), ("mlx_vlm.models", True))
    patched_any = False
    for pkg_prefix, is_vlm in targets:
        try:
            base_mod = __import__(f"{pkg_prefix}.base", fromlist=["scaled_dot_product_attention"])
        except ImportError:
            if require_lm and not is_vlm:
                return False
            continue
        original = getattr(base_mod, "scaled_dot_product_attention", None)
        if original is None:
            continue
        wrapped = wrap_factory(original, is_vlm)
        base_mod.scaled_dot_product_attention = wrapped
        prefix = f"{pkg_prefix}."
        for mod_name, mod in list(sys.modules.items()):
            if mod is not None and mod_name.startswith(prefix):
                current = getattr(mod, "scaled_dot_product_attention", None)
                if current is original:
                    mod.scaled_dot_product_attention = wrapped
                elif current is not None and current is not wrapped:
                    rebind = getattr(current, "_omlx_rebind_sdpa", None)
                    if callable(rebind):
                        rebind(wrapped)
        patched_any = True
    return patched_any
