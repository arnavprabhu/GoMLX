// Symmetric block-integer (W8S / W6S / W4S, GS=128, zero-point=0) INT8 x INT8
// -> INT32 NAX GEMM for Apple M5 (Metal 4).
//
// All three bit widths share ONE natural-order GS=128 Stage-A input (Qa, Sa)
// with zero bias metadata, zero activation code sums Ra, and 128-element INT32
// accumulation (8 NAX steps) per FP32 epilogue boundary.

// clang-format off
#include <metal_stdlib>

#if __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "sym_vq_tables.h"
// clang-format on

using namespace metal;
using namespace mlx::steel;

namespace {
constant constexpr int kSymFragM = 16;
constant constexpr int kSymFragN = 32;
constant constexpr int kSymFragK = 16;
constant constexpr int kSymElemsPerFrag = 8;
constant constexpr int kSymDestElems = 2 * kSymElemsPerFrag;
constant constexpr int kSymGroup = 128;

constant constexpr int8_t kSymNaxLut3[8] = {-35, -22, -12, -4, 4, 12, 22, 35};
constant constexpr int8_t kSymNaxLut4[16] = {
    -64, -48, -38, -29, -22, -16, -9, -3, 3, 9, 16, 22, 29, 38, 48, 64};
constant constexpr int8_t kSymNaxLut5[32] = {
    -127, -108, -95, -84, -76, -68, -60, -53,
    -47,  -40,  -34, -28, -22, -15, -9,  -3,
    3,    9,    15,  22,  28,  34,  40,  47,
    53,   60,   68,  76,  84,  95,  108, 127};

METAL_FUNC char4 sym_nax_lut2_swar(uint32_t u) {
  const uint32_t shifted = (u * 7u) - ((u >> 1) & 0x01010101u);
  return as_type<char4>(shifted) - char4(10);
}
METAL_FUNC char4 sym_nax_lut3_v4(uchar4 u) {
  return char4(
      kSymNaxLut3[u.x], kSymNaxLut3[u.y], kSymNaxLut3[u.z], kSymNaxLut3[u.w]);
}
METAL_FUNC char4 sym_nax_lut4_v4(uchar4 u) {
  return char4(
      kSymNaxLut4[u.x], kSymNaxLut4[u.y], kSymNaxLut4[u.z], kSymNaxLut4[u.w]);
}
METAL_FUNC char4 sym_nax_lut5_v4(uchar4 u) {
  return char4(
      kSymNaxLut5[u.x], kSymNaxLut5[u.y], kSymNaxLut5[u.z], kSymNaxLut5[u.w]);
}

METAL_FUNC float sym_nax_load_scale(
    const device uint16_t* scales,
    size_t idx,
    int scale_fp16) {
  const uint16_t raw = scales[idx];
  return (scale_fp16 != 0) ? float(as_type<half>(raw))
                           : float(as_type<bfloat>(raw));
}

METAL_FUNC char4 sym_nax_apply_sign4(char4 mag, uint sgn) {
  return select(
      mag,
      -mag,
      bool4(
          (sgn & 1u) != 0u,
          (sgn & 2u) != 0u,
          (sgn & 4u) != 0u,
          (sgn & 8u) != 0u));
}

template <int BITS>
METAL_FUNC char4 sym_nax_decode_quad(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t w3,
    int t,
    int run_odd = 0) {
  if (BITS == 8) {
    const uint32_t w = (t == 0) ? w0 : (t == 1) ? w1 : (t == 2) ? w2 : w3;
    return as_type<char4>(w);
  }
  if (BITS == 2) {
    return sym_nax_lut2_swar((w0 >> (2 * t)) & 0x03030303u);
  }
  if (BITS == 22) {
    const uint32_t oct16 = (t < 2) ? (w0 & 0xffffu) : (w0 >> 16);
    const uint idx = oct16 & 0xffu;
    const uint sgn = (oct16 >> (8 + 4 * (t & 1))) & 0xfu;
    const char4 mag = (t & 1) ? kSymV8LutHi[idx] : kSymV8LutLo[idx];
    return sym_nax_apply_sign4(mag, sgn);
  }
  if (BITS == 25) {
    const uint b = (w0 >> (8 * t)) & 0xffu;
    const uint idx = b & 63u;
    const uint sgn = (b >> 6) | (((w1 >> (run_odd * 8 + 2 * t)) & 3u) << 2);
    return sym_nax_apply_sign4(kSymV4Lut64[idx], sgn);
  }
  if (BITS == 23) {
    const uint idx = (w0 >> (8 * t)) & 0xffu;
    const uint sgn = (w1 >> (run_odd * 16 + 4 * t)) & 0xfu;
    return sym_nax_apply_sign4(kSymV4Lut256[idx], sgn);
  }
  if (BITS == 3) {
    const uint32_t lo = (w0 >> (2 * t)) & 0x03030303u;
    const uint32_t hi = ((w1 >> (run_odd * 4 + t)) & 0x01010101u) << 2;
    return sym_nax_lut3_v4(as_type<uchar4>(lo | hi));
  }
  const uint32_t wp = (t < 2) ? w0 : w1;
  const uint32_t lo = (wp >> (4 * (t & 1))) & 0x0f0f0f0fu;
  if (BITS == 4) {
    return as_type<char4>(lo) - char4(8);
  }
  if (BITS == 14) {
    return sym_nax_lut4_v4(as_type<uchar4>(lo));
  }
  if (BITS == 5) {
    const uint32_t hi = ((w2 >> (run_odd * 4 + t)) & 0x01010101u) << 4;
    return sym_nax_lut5_v4(as_type<uchar4>(lo | hi));
  }
  const uint32_t hi = ((w2 >> (2 * t)) & 0x03030303u) << 4;
  return as_type<char4>(lo | hi) - char4(32);
}
} // namespace

// One simdgroup owns 32 weight rows (two 16x16 A fragments) x 32 tokens (one B
// fragment). WM simdgroups tile tokens and WN tile weight rows.
template <typename T, int BITS, int WM, int WN>
[[kernel]] void sym_qmm_t_nax(
    const device int8_t* qa [[buffer(0)]],
    const device float* sa [[buffer(1)]],
    const device uint32_t* w [[buffer(2)]],
    const device uint16_t* scales [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& scale_fp16 [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  constexpr int BM = kSymFragN * WM;
  constexpr int BN = 2 * kSymFragM * WN;
  constexpr int kGroupWords = (BITS == 25)
      ? 10
      : (BITS == 22)
      ? 8
      : (BITS == 23)
      ? 12
      : (BITS == 14)
      ? 16
      : 4 * BITS;
  constexpr int kSubWords = kGroupWords / 2;
  constexpr int kRunWords =
      (BITS == 8) ? 4 : (BITS == 6) ? 3 : (BITS == 2 || BITS == 22) ? 1 : 2;

  const int groups = K / kSymGroup;
  const int sg_m = int(simd_gid) % WM;
  const int sg_n = int(simd_gid) / WM;
  const int tok_base = int(tid.y) * BM + sg_m * kSymFragN;
  const int n_base = int(tid.x) * BN + sg_n * (2 * kSymFragM);

  const short2 coord = BaseNAXFrag::get_coord();
  const int y = int(coord.y);
  const int x = int(coord.x);
  const int cx = x >> 2;

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      kSymFragM,
      kSymFragN,
      kSymFragK,
      /* transpose_left = */ false,
      /* transpose_right = */ true,
      /* relaxed_precision = */ false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
      kSymFragM,
      kSymFragN,
      kSymFragK,
      false,
      true,
      false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);

  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

  auto ct_a =
      op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b =
      op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(ct_b),
      int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(ct_b),
      int32_t>();

  float Cf[2][kSymDestElems];
  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < 2; ++i) {
    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kSymDestElems; ++e) {
      Cf[i][e] = 0.0f;
    }
  }

  const int n_lane = n_base + y;
  const size_t w_row_words = size_t(groups) * size_t(kGroupWords);
  const size_t w_cx_off = (BITS == 25)
      ? size_t(0)
      : (BITS == 3 || BITS == 23)
      ? size_t(cx >> 1) * 3
      : (BITS == 5)
      ? size_t(cx >> 1) * 5
      : size_t(cx) * size_t(kRunWords);
  const int run_odd = cx & 1;
  const device uint32_t* w_rows[4];
  STEEL_PRAGMA_UNROLL
  for (int q = 0; q < 4; ++q) {
    const int nr = n_lane + (q & 1) * 8 + (q >> 1) * 16;
    w_rows[q] = w + size_t(nr) * w_row_words + w_cx_off;
  }

  const device int8_t* qa_rows[4];
  STEEL_PRAGMA_UNROLL
  for (int q = 0; q < 4; ++q) {
    const int m = min(tok_base + y + (q & 1) * 8 + (q >> 1) * 16, M - 1);
    qa_rows[q] = qa + size_t(m) * size_t(K) + size_t(cx) * 16;
  }

  const device uint16_t* srow = scales + size_t(n_lane) * size_t(groups);
  const size_t meta_stride8 = size_t(8) * size_t(groups);
  const size_t meta_stride16 = size_t(16) * size_t(groups);
  const bool vec_ok = (M & 3) == 0;

  for (int g = 0; g < groups; ++g) {
    const size_t g_w_off = size_t(g) * size_t(kGroupWords);
    const size_t g_qa_off = size_t(g) * size_t(kSymGroup);

    STEEL_PRAGMA_UNROLL
    for (int sub = 0; sub < 2; ++sub) {
      const size_t sub_w_off = g_w_off + size_t(sub) * size_t(kSubWords);
      const size_t sub_qa_off = g_qa_off + size_t(sub) * 64;

      uint wg2[4];
      uint2 wg4[4];
      uint3 wg6[4];
      uint4 wg8[4];
      STEEL_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) {
        const device uint32_t* wr = w_rows[q] + sub_w_off;
        if (BITS == 8) {
          wg8[q] = *reinterpret_cast<const device uint4*>(wr);
        } else if (BITS == 6) {
          wg6[q] = uint3(wr[0], wr[1], wr[2]);
        } else if (BITS == 5) {
          wg6[q] = uint3(wr[run_odd * 2], wr[run_odd * 2 + 1], wr[4]);
        } else if (BITS == 2 || BITS == 22) {
          wg2[q] = wr[0];
        } else if (BITS == 25) {
          wg4[q] = uint2(wr[cx], wr[4]);
        } else if (BITS == 3 || BITS == 23) {
          wg4[q] = uint2(wr[run_odd], wr[2]);
        } else {
          wg4[q] = *reinterpret_cast<const device uint2*>(wr);
        }
      }

      STEEL_PRAGMA_UNROLL
      for (int t = 0; t < 4; ++t) {
        STEEL_PRAGMA_UNROLL
        for (int q = 0; q < 4; ++q) {
          const int base = (q >> 1) * kSymElemsPerFrag + (q & 1) * 4;
          const char4 quad = as_type<char4>(
              *reinterpret_cast<const device uint32_t*>(
                  qa_rows[q] + sub_qa_off + size_t(t) * 4));
          ct_b[base + 0] = quad.x;
          ct_b[base + 1] = quad.y;
          ct_b[base + 2] = quad.z;
          ct_b[base + 3] = quad.w;
        }
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < 2; ++i) {
          STEEL_PRAGMA_UNROLL
          for (int r = 0; r < 2; ++r) {
            const int idx = i * 2 + r;
            char4 quad;
            if (BITS == 8) {
              quad = as_type<char4>(wg8[idx][t]);
            } else if (BITS == 6) {
              quad = sym_nax_decode_quad<6>(
                  wg6[idx].x, wg6[idx].y, wg6[idx].z, 0u, t);
            } else if (BITS == 5) {
              quad = sym_nax_decode_quad<5>(
                  wg6[idx].x, wg6[idx].y, wg6[idx].z, 0u, t, run_odd);
            } else if (BITS == 2) {
              quad = sym_nax_decode_quad<2>(wg2[idx], 0u, 0u, 0u, t);
            } else if (BITS == 22) {
              quad = sym_nax_decode_quad<22>(wg2[idx], 0u, 0u, 0u, t);
            } else if (BITS == 25) {
              quad = sym_nax_decode_quad<25>(wg4[idx].x, wg4[idx].y, 0u, 0u, t, cx);
            } else if (BITS == 23) {
              quad = sym_nax_decode_quad<23>(
                  wg4[idx].x, wg4[idx].y, 0u, 0u, t, run_odd);
            } else if (BITS == 3) {
              quad = sym_nax_decode_quad<3>(
                  wg4[idx].x, wg4[idx].y, 0u, 0u, t, run_odd);
            } else if (BITS == 14) {
              quad = sym_nax_decode_quad<14>(
                  wg4[idx].x, wg4[idx].y, 0u, 0u, t);
            } else {
              quad = sym_nax_decode_quad<4>(wg4[idx].x, wg4[idx].y, 0u, 0u, t);
            }
            ct_a[r * 4 + 0] = quad.x;
            ct_a[r * 4 + 1] = quad.y;
            ct_a[r * 4 + 2] = quad.z;
            ct_a[r * 4 + 3] = quad.w;
          }
          if (sub == 0 && t == 0) {
            if (i == 0) {
              op_set.run(ct_a, ct_b, acc0);
            } else {
              op_set.run(ct_a, ct_b, acc1);
            }
          } else {
            if (i == 0) {
              op.run(ct_a, ct_b, acc0);
            } else {
              op.run(ct_a, ct_b, acc1);
            }
          }
        }
      }
    }

    const device float* arow = sa + size_t(g) * size_t(M);
    float s_g[2][4];
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int t0 = tok_base + h * kSymFragM + x;
      if (vec_ok) {
        const float4 v =
            *reinterpret_cast<const device float4*>(arow + min(t0, M - 4));
        s_g[h][0] = v.x;
        s_g[h][1] = v.y;
        s_g[h][2] = v.z;
        s_g[h][3] = v.w;
      } else {
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          s_g[h][c] = arow[min(t0 + c, M - 1)];
        }
      }
    }

    float swv[2][2];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int r = 0; r < 2; ++r) {
        swv[i][r] = sym_nax_load_scale(
            srow,
            size_t(r) * meta_stride8 + size_t(i) * meta_stride16 + size_t(g),
            scale_fp16);
      }
    }

    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kSymDestElems; ++e) {
      const int h = e >> 3;
      const int r = (e & 7) >> 2;
      const int c = e & 3;
      const float sg = s_g[h][c];
      Cf[0][e] = metal::fma(sg * swv[0][r], float(acc0[e]), Cf[0][e]);
      Cf[1][e] = metal::fma(sg * swv[1][r], float(acc1[e]), Cf[1][e]);
    }
  }

  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < 2; ++i) {
    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kSymDestElems; ++e) {
      const int h = e >> 3;
      const int r = (e & 7) >> 2;
      const int c = e & 3;
      const int m = tok_base + h * kSymFragM + x + c;
      if (m < M) {
        const int n = n_base + i * kSymFragM + y + r * 8;
        out[size_t(m) * size_t(N) + size_t(n)] = static_cast<T>(Cf[i][e]);
      }
    }
  }
}

#define instantiate_sym_qmm_t_nax(bits, type, wm, wn)                         \
  instantiate_kernel(                                                         \
      "sym_qmm_t_nax_q" #bits "_" #type "_wm_" #wm "_wn_" #wn,                \
      sym_qmm_t_nax,                                                          \
      type,                                                                   \
      bits,                                                                   \
      wm,                                                                     \
      wn)

#define instantiate_sym_qmm_t_nax_tiles(bits, type)                           \
  instantiate_sym_qmm_t_nax(bits, type, 1, 2);                                \
  instantiate_sym_qmm_t_nax(bits, type, 2, 2);                                \
  instantiate_sym_qmm_t_nax(bits, type, 4, 2)

instantiate_sym_qmm_t_nax_tiles(2, float16_t);
instantiate_sym_qmm_t_nax_tiles(2, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(22, float16_t);
instantiate_sym_qmm_t_nax_tiles(22, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(25, float16_t);
instantiate_sym_qmm_t_nax_tiles(25, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(23, float16_t);
instantiate_sym_qmm_t_nax_tiles(23, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(3, float16_t);
instantiate_sym_qmm_t_nax_tiles(3, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(4, float16_t);
instantiate_sym_qmm_t_nax_tiles(4, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(14, float16_t);
instantiate_sym_qmm_t_nax_tiles(14, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(5, float16_t);
instantiate_sym_qmm_t_nax_tiles(5, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(6, float16_t);
instantiate_sym_qmm_t_nax_tiles(6, bfloat16_t);
instantiate_sym_qmm_t_nax_tiles(8, float16_t);
instantiate_sym_qmm_t_nax_tiles(8, bfloat16_t);

// Sorted-RHS M5 NAX INT8xINT8->INT32 gathered GEMM for routed MoE experts.
// Each threadgroup computes 64 output rows (wn=2, 2 simdgroups) x up to 32
// routes belonging to a single expert from tile_meta[tid.y].
// ORDER_MODE:
//   0: contiguous-in (pos), contiguous-out (pos)
//   1: gather-in (row_order[pos]), scatter-out (row_order[pos])
//   2: gather-in (row_order[pos]), contiguous-out (pos) [SwitchGLU up/gate]
//   3: contiguous-in (pos), scatter-out (row_order[pos]) [SwitchGLU down]
template <typename T, int BITS, int ORDER_MODE>
[[kernel]] void sym_gather_qmm_nax(
    const device int8_t* qa [[buffer(0)]],
    const device float* sa [[buffer(1)]],
    const device uint32_t* w [[buffer(2)]],
    const device uint16_t* scales [[buffer(3)]],
    const device uint4* tile_meta [[buffer(4)]],
    const device uint32_t* tile_count [[buffer(5)]],
    const device uint32_t* row_order [[buffer(6)]],
    device T* out [[buffer(7)]],
    const constant int& K [[buffer(8)]],
    const constant int& N [[buffer(9)]],
    const constant int& E [[buffer(10)]],
    const constant int& M_x [[buffer(11)]],
    const constant int& routes_per_x [[buffer(12)]],
    const constant int& scale_fp16 [[buffer(13)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int kGroupWords = (BITS == 25)
      ? 10
      : (BITS == 22)
      ? 8
      : (BITS == 23)
      ? 12
      : (BITS == 14)
      ? 16
      : 4 * BITS;
  constexpr int kSubWords = kGroupWords / 2;
  constexpr int kRunWords =
      (BITS == 8) ? 4 : (BITS == 6) ? 3 : (BITS == 2 || BITS == 22) ? 1 : 2;
  constexpr int BN = 2 * kSymFragM * 2; // 64 output rows per TG (wn=2)
  constexpr bool kGatherIn = (ORDER_MODE == 1) || (ORDER_MODE == 2);
  constexpr bool kScatterOut = (ORDER_MODE == 1) || (ORDER_MODE == 3);

  const uint tile_id = tid.y;
  if (tile_id >= tile_count[0]) {
    return;
  }

  const uint4 meta = tile_meta[tile_id];
  const uint expert = meta.x;
  const int pos_start = int(meta.y);
  const int pos_len = int(meta.z);
  const int n_base = int(tid.x) * BN + int(simd_gid) * (2 * kSymFragM);

  if (expert >= uint(E)) {
    const int n_col = n_base + int(simd_lid);
    for (int p = 0; p < pos_len; ++p) {
      const int pos = pos_start + p;
      const int out_r = kScatterOut ? int(row_order[pos]) : pos;
      out[size_t(out_r) * size_t(N) + size_t(n_col)] = T(0.0f);
    }
    return;
  }

  const int groups = K / kSymGroup;
  const short2 coord = BaseNAXFrag::get_coord();
  const int y = int(coord.y);
  const int x = int(coord.x);
  const int cx = x >> 2;

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      kSymFragM,
      kSymFragN,
      kSymFragK,
      /* transpose_left = */ false,
      /* transpose_right = */ true,
      /* relaxed_precision = */ false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
      kSymFragM,
      kSymFragN,
      kSymFragK,
      false,
      true,
      false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);

  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

  auto ct_a =
      op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b =
      op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(ct_b),
      int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(ct_b),
      int32_t>();

  float Cf[2][kSymDestElems];
  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < 2; ++i) {
    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kSymDestElems; ++e) {
      Cf[i][e] = 0.0f;
    }
  }

  const int n_lane = n_base + y;
  const size_t w_row_words = size_t(groups) * size_t(kGroupWords);
  const size_t w_expert_base = size_t(expert) * size_t(N) * w_row_words;
  const size_t w_cx_off = (BITS == 25)
      ? size_t(0)
      : (BITS == 3 || BITS == 23)
      ? size_t(cx >> 1) * 3
      : (BITS == 5)
      ? size_t(cx >> 1) * 5
      : size_t(cx) * size_t(kRunWords);
  const int run_odd = cx & 1;
  const device uint32_t* w_rows[4];
  STEEL_PRAGMA_UNROLL
  for (int q = 0; q < 4; ++q) {
    const int nr = n_lane + (q & 1) * 8 + (q >> 1) * 16;
    w_rows[q] = w + w_expert_base + size_t(nr) * w_row_words + w_cx_off;
  }

  const device int8_t* qa_rows[4];
  STEEL_PRAGMA_UNROLL
  for (int q = 0; q < 4; ++q) {
    const int p_off = y + (q & 1) * 8 + (q >> 1) * 16;
    const int pos = pos_start + min(p_off, pos_len - 1);
    const int in_r = kGatherIn ? int(row_order[pos]) : pos;
    const int x_row = (routes_per_x == 1) ? in_r : (in_r / routes_per_x);
    qa_rows[q] = qa + size_t(x_row) * size_t(K) + size_t(cx) * 16;
  }

  int sa_xrow[2][4];
  int out_route[2][4];
  STEEL_PRAGMA_UNROLL
  for (int h = 0; h < 2; ++h) {
    STEEL_PRAGMA_UNROLL
    for (int c = 0; c < 4; ++c) {
      const int p = h * kSymFragM + x + c;
      const int pos = pos_start + min(p, pos_len - 1);
      const int in_r = kGatherIn ? int(row_order[pos]) : pos;
      out_route[h][c] = kScatterOut ? int(row_order[pos]) : pos;
      sa_xrow[h][c] = (routes_per_x == 1) ? in_r : (in_r / routes_per_x);
    }
  }

  const device uint16_t* srow =
      scales + (size_t(expert) * size_t(N) + size_t(n_lane)) * size_t(groups);
  const size_t meta_stride8 = size_t(8) * size_t(groups);
  const size_t meta_stride16 = size_t(16) * size_t(groups);

  for (int g = 0; g < groups; ++g) {
    const size_t g_w_off = size_t(g) * size_t(kGroupWords);
    const size_t g_qa_off = size_t(g) * size_t(kSymGroup);

    STEEL_PRAGMA_UNROLL
    for (int sub = 0; sub < 2; ++sub) {
      const size_t sub_w_off = g_w_off + size_t(sub) * size_t(kSubWords);
      const size_t sub_qa_off = g_qa_off + size_t(sub) * 64;

      uint wg2[4];
      uint2 wg4[4];
      uint3 wg6[4];
      uint4 wg8[4];
      STEEL_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) {
        const device uint32_t* wr = w_rows[q] + sub_w_off;
        if (BITS == 8) {
          wg8[q] = *reinterpret_cast<const device uint4*>(wr);
        } else if (BITS == 6) {
          wg6[q] = uint3(wr[0], wr[1], wr[2]);
        } else if (BITS == 5) {
          wg6[q] = uint3(wr[run_odd * 2], wr[run_odd * 2 + 1], wr[4]);
        } else if (BITS == 2 || BITS == 22) {
          wg2[q] = wr[0];
        } else if (BITS == 25) {
          wg4[q] = uint2(wr[cx], wr[4]);
        } else if (BITS == 3 || BITS == 23) {
          wg4[q] = uint2(wr[run_odd], wr[2]);
        } else {
          wg4[q] = *reinterpret_cast<const device uint2*>(wr);
        }
      }

      STEEL_PRAGMA_UNROLL
      for (int t = 0; t < 4; ++t) {
        STEEL_PRAGMA_UNROLL
        for (int q = 0; q < 4; ++q) {
          const int base = (q >> 1) * kSymElemsPerFrag + (q & 1) * 4;
          const char4 quad = as_type<char4>(
              *reinterpret_cast<const device uint32_t*>(
                  qa_rows[q] + sub_qa_off + size_t(t) * 4));
          ct_b[base + 0] = quad.x;
          ct_b[base + 1] = quad.y;
          ct_b[base + 2] = quad.z;
          ct_b[base + 3] = quad.w;
        }
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < 2; ++i) {
          STEEL_PRAGMA_UNROLL
          for (int r = 0; r < 2; ++r) {
            const int idx = i * 2 + r;
            char4 quad;
            if (BITS == 8) {
              quad = as_type<char4>(wg8[idx][t]);
            } else if (BITS == 6) {
              quad = sym_nax_decode_quad<6>(
                  wg6[idx].x, wg6[idx].y, wg6[idx].z, 0u, t);
            } else if (BITS == 5) {
              quad = sym_nax_decode_quad<5>(
                  wg6[idx].x, wg6[idx].y, wg6[idx].z, 0u, t, run_odd);
            } else if (BITS == 2) {
              quad = sym_nax_decode_quad<2>(wg2[idx], 0u, 0u, 0u, t);
            } else if (BITS == 22) {
              quad = sym_nax_decode_quad<22>(wg2[idx], 0u, 0u, 0u, t);
            } else if (BITS == 25) {
              quad = sym_nax_decode_quad<25>(wg4[idx].x, wg4[idx].y, 0u, 0u, t, cx);
            } else if (BITS == 23) {
              quad = sym_nax_decode_quad<23>(
                  wg4[idx].x, wg4[idx].y, 0u, 0u, t, run_odd);
            } else if (BITS == 3) {
              quad = sym_nax_decode_quad<3>(
                  wg4[idx].x, wg4[idx].y, 0u, 0u, t, run_odd);
            } else if (BITS == 14) {
              quad = sym_nax_decode_quad<14>(
                  wg4[idx].x, wg4[idx].y, 0u, 0u, t);
            } else {
              quad = sym_nax_decode_quad<4>(wg4[idx].x, wg4[idx].y, 0u, 0u, t);
            }
            ct_a[r * 4 + 0] = quad.x;
            ct_a[r * 4 + 1] = quad.y;
            ct_a[r * 4 + 2] = quad.z;
            ct_a[r * 4 + 3] = quad.w;
          }
          if (sub == 0 && t == 0) {
            if (i == 0) {
              op_set.run(ct_a, ct_b, acc0);
            } else {
              op_set.run(ct_a, ct_b, acc1);
            }
          } else {
            if (i == 0) {
              op.run(ct_a, ct_b, acc0);
            } else {
              op.run(ct_a, ct_b, acc1);
            }
          }
        }
      }
    }

    const device float* arow = sa + size_t(g) * size_t(M_x);
    float s_g[2][4];
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      STEEL_PRAGMA_UNROLL
      for (int c = 0; c < 4; ++c) {
        s_g[h][c] = arow[sa_xrow[h][c]];
      }
    }

    float swv[2][2];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int r = 0; r < 2; ++r) {
        swv[i][r] = sym_nax_load_scale(
            srow,
            size_t(r) * meta_stride8 + size_t(i) * meta_stride16 + size_t(g),
            scale_fp16);
      }
    }

    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kSymDestElems; ++e) {
      const int h = e >> 3;
      const int r = (e & 7) >> 2;
      const int c = e & 3;
      const float sg = s_g[h][c];
      Cf[0][e] = metal::fma(sg * swv[0][r], float(acc0[e]), Cf[0][e]);
      Cf[1][e] = metal::fma(sg * swv[1][r], float(acc1[e]), Cf[1][e]);
    }
  }

  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < 2; ++i) {
    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kSymDestElems; ++e) {
      const int h = e >> 3;
      const int r = (e & 7) >> 2;
      const int c = e & 3;
      const int p = h * kSymFragM + x + c;
      if (p < pos_len) {
        const int n = n_base + i * kSymFragM + y + r * 8;
        out[size_t(out_route[h][c]) * size_t(N) + size_t(n)] =
            static_cast<T>(Cf[i][e]);
      }
    }
  }
}

#define instantiate_sym_gather_qmm_nax(bits, type, use_order)                 \
  instantiate_kernel(                                                         \
      "sym_gather_qmm_nax_q" #bits "_" #type "_o" #use_order,                 \
      sym_gather_qmm_nax,                                                     \
      type,                                                                   \
      bits,                                                                   \
      use_order)

#define instantiate_sym_gather_qmm_nax_all(bits, type)                        \
  instantiate_sym_gather_qmm_nax(bits, type, 0);                              \
  instantiate_sym_gather_qmm_nax(bits, type, 1);                              \
  instantiate_sym_gather_qmm_nax(bits, type, 2);                              \
  instantiate_sym_gather_qmm_nax(bits, type, 3)

instantiate_sym_gather_qmm_nax_all(2, float16_t);
instantiate_sym_gather_qmm_nax_all(2, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(22, float16_t);
instantiate_sym_gather_qmm_nax_all(22, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(25, float16_t);
instantiate_sym_gather_qmm_nax_all(25, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(23, float16_t);
instantiate_sym_gather_qmm_nax_all(23, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(3, float16_t);
instantiate_sym_gather_qmm_nax_all(3, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(4, float16_t);
instantiate_sym_gather_qmm_nax_all(4, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(14, float16_t);
instantiate_sym_gather_qmm_nax_all(14, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(5, float16_t);
instantiate_sym_gather_qmm_nax_all(5, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(6, float16_t);
instantiate_sym_gather_qmm_nax_all(6, bfloat16_t);
instantiate_sym_gather_qmm_nax_all(8, float16_t);
instantiate_sym_gather_qmm_nax_all(8, bfloat16_t);

#endif // __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
