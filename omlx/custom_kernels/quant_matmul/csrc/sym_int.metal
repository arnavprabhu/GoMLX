// Symmetric block-integer (GS=128, zero-point=0) Stage A, FWHT-128,
// A16 decode GEMV, and dequantization reference kernels for GoMLX.
//
// Compiles into the classic metallib so all Apple Silicon GPUs can run Stage A,
// FWHT-128, and symmetric decode GEMV; M5 NAX prefill GEMM lives in
// sym_int_nax.metal.

// clang-format off
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"
#include "sym_vq_tables.h"
// clang-format on

using namespace metal;

namespace {
constant constexpr int kSymGroup = 128;
constant constexpr float kInvSqrt128 = 0.08838834764831845f;

// In-register 128-point orthonormal Fast Walsh-Hadamard Transform across
// 16 consecutive lanes (lane16 = simd_lid & 15), 8 elements per lane.
METAL_FUNC void sym_fwht_128_in_reg(thread float f[8], int lane16) {
  // Stage 1: stride 1
  {
    float a0 = f[0] + f[1], b0 = f[0] - f[1];
    float a1 = f[2] + f[3], b1 = f[2] - f[3];
    float a2 = f[4] + f[5], b2 = f[4] - f[5];
    float a3 = f[6] + f[7], b3 = f[6] - f[7];
    f[0] = a0; f[1] = b0; f[2] = a1; f[3] = b1;
    f[4] = a2; f[5] = b2; f[6] = a3; f[7] = b3;
  }
  // Stage 2: stride 2
  {
    float a0 = f[0] + f[2], b0 = f[0] - f[2];
    float a1 = f[1] + f[3], b1 = f[1] - f[3];
    float a2 = f[4] + f[6], b2 = f[4] - f[6];
    float a3 = f[5] + f[7], b3 = f[5] - f[7];
    f[0] = a0; f[2] = b0; f[1] = a1; f[3] = b1;
    f[4] = a2; f[6] = b2; f[5] = a3; f[7] = b3;
  }
  // Stage 3: stride 4
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    float a = f[i] + f[i + 4];
    float b = f[i] - f[i + 4];
    f[i] = a;
    f[i + 4] = b;
  }
  // Stages 4..7: strides 8, 16, 32, 64 across the 16-lane sub-group.
  #pragma clang loop unroll(full)
  for (int mask = 1; mask <= 8; mask <<= 1) {
    const bool upper = (lane16 & mask) != 0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      const float p = simd_shuffle_xor(f[i], mask);
      f[i] = upper ? (p - f[i]) : (f[i] + p);
    }
  }
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) {
    f[i] *= kInvSqrt128;
  }
}

constant constexpr int8_t kSymLut3[8] = {-35, -22, -12, -4, 4, 12, 22, 35};
constant constexpr int8_t kSymLut4[16] = {
    -64, -48, -38, -29, -22, -16, -9, -3, 3, 9, 16, 22, 29, 38, 48, 64};
constant constexpr int8_t kSymLut5[32] = {
    -127, -108, -95, -84, -76, -68, -60, -53,
    -47,  -40,  -34, -28, -22, -15, -9,  -3,
    3,    9,    15,  22,  28,  34,  40,  47,
    53,   60,   68,  76,  84,  95,  108, 127};

METAL_FUNC char4 sym_lut2_swar(uint32_t u) {
  const uint32_t shifted = (u * 7u) - ((u >> 1) & 0x01010101u);
  return as_type<char4>(shifted) - char4(10);
}
METAL_FUNC char4 sym_lut3_v4(uchar4 u) {
  return char4(kSymLut3[u.x], kSymLut3[u.y], kSymLut3[u.z], kSymLut3[u.w]);
}
METAL_FUNC char4 sym_lut4_v4(uchar4 u) {
  return char4(kSymLut4[u.x], kSymLut4[u.y], kSymLut4[u.z], kSymLut4[u.w]);
}
METAL_FUNC char4 sym_lut5_v4(uchar4 u) {
  return char4(kSymLut5[u.x], kSymLut5[u.y], kSymLut5[u.z], kSymLut5[u.w]);
}

METAL_FUNC float sym_load_scale(
    const device uint16_t* scales,
    size_t idx,
    int scale_fp16) {
  const uint16_t raw = scales[idx];
  return (scale_fp16 != 0) ? float(as_type<half>(raw))
                           : float(as_type<bfloat>(raw));
}

METAL_FUNC char4 sym_apply_sign4(char4 mag, uint sgn) {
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
METAL_FUNC char4 sym_decode_quad(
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
    return sym_lut2_swar((w0 >> (2 * t)) & 0x03030303u);
  }
  if (BITS == 22) {
    const uint32_t oct16 = (t < 2) ? (w0 & 0xffffu) : (w0 >> 16);
    const uint idx = oct16 & 0xffu;
    const uint sgn = (oct16 >> (8 + 4 * (t & 1))) & 0xfu;
    const char4 mag = (t & 1) ? kSymV8LutHi[idx] : kSymV8LutLo[idx];
    return sym_apply_sign4(mag, sgn);
  }
  if (BITS == 25) {
    const uint b = (w0 >> (8 * t)) & 0xffu;
    const uint idx = b & 63u;
    const uint sgn = (b >> 6) | (((w1 >> (run_odd * 8 + 2 * t)) & 3u) << 2);
    return sym_apply_sign4(kSymV4Lut64[idx], sgn);
  }
  if (BITS == 23) {
    const uint idx = (w0 >> (8 * t)) & 0xffu;
    const uint sgn = (w1 >> (run_odd * 16 + 4 * t)) & 0xfu;
    return sym_apply_sign4(kSymV4Lut256[idx], sgn);
  }
  if (BITS == 3) {
    const uint32_t lo = (w0 >> (2 * t)) & 0x03030303u;
    const uint32_t hi = ((w1 >> (run_odd * 4 + t)) & 0x01010101u) << 2;
    return sym_lut3_v4(as_type<uchar4>(lo | hi));
  }
  const uint32_t wp = (t < 2) ? w0 : w1;
  const uint32_t lo = (wp >> (4 * (t & 1))) & 0x0f0f0f0fu;
  if (BITS == 4) {
    return as_type<char4>(lo) - char4(8);
  }
  if (BITS == 14) {
    return sym_lut4_v4(as_type<uchar4>(lo));
  }
  if (BITS == 5) {
    const uint32_t hi = ((w2 >> (run_odd * 4 + t)) & 0x01010101u) << 4;
    return sym_lut5_v4(as_type<uchar4>(lo | hi));
  }
  const uint32_t hi = ((w2 >> (2 * t)) & 0x03030303u) << 4;
  return as_type<char4>(lo | hi) - char4(32);
}
} // namespace

// Standalone in-place-equivalent orthonormal FWHT-128 on [..., K] (K % 128 == 0).
template <typename T>
[[kernel]] void sym_fwht_128(
    const device T* x [[buffer(0)]],
    device T* y [[buffer(1)]],
    const constant int& K [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int groups = K / kSymGroup;
  const int sub = int(simd_lid >> 4); // 0..1 (2 blocks per simdgroup)
  const int lane16 = int(simd_lid & 15);
  const int g = int(tgid.x) * 8 + int(simd_gid) * 2 + sub;
  const int row = int(tgid.y);
  if (g >= groups) {
    return;
  }
  const size_t off =
      size_t(row) * size_t(K) + size_t(g) * kSymGroup + size_t(lane16) * 8;
  const device vec<T, 4>* xr4 = reinterpret_cast<const device vec<T, 4>*>(x + off);
  const vec<T, 4> a0 = xr4[0];
  const vec<T, 4> a1 = xr4[1];
  float f[8] = {
      float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]),
      float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]),
  };
  sym_fwht_128_in_reg(f, lane16);
  device vec<T, 4>* yr4 = reinterpret_cast<device vec<T, 4>*>(y + off);
  yr4[0] = vec<T, 4>(T(f[0]), T(f[1]), T(f[2]), T(f[3]));
  yr4[1] = vec<T, 4>(T(f[4]), T(f[5]), T(f[6]), T(f[7]));
}

#define instantiate_sym_fwht_128(type)                                        \
  instantiate_kernel("sym_fwht_128_" #type, sym_fwht_128, type)

instantiate_sym_fwht_128(float16_t);
instantiate_sym_fwht_128(bfloat16_t);

// Fused GS=128 Stage A: optional FWHT-128 + symmetric INT8 quantization.
// Emits natural-order Qa [..., K] and group-major Sa [K/128, M]. Zero Ra.
template <typename T, int HADAMARD>
[[kernel]] void sym_a8_stage_a(
    const device T* x [[buffer(0)]],
    device int8_t* qa [[buffer(1)]],
    device float* sa [[buffer(2)]],
    const constant int& K [[buffer(3)]],
    const constant int& M [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int groups = K / kSymGroup;
  const int sub = int(simd_lid >> 4);
  const int lane16 = int(simd_lid & 15);
  const int g = int(tgid.x) * 8 + int(simd_gid) * 2 + sub;
  const int row = int(tgid.y);
  if (g >= groups) {
    return;
  }

  const size_t off =
      size_t(row) * size_t(K) + size_t(g) * kSymGroup + size_t(lane16) * 8;
  const device vec<T, 4>* xr4 = reinterpret_cast<const device vec<T, 4>*>(x + off);
  const vec<T, 4> a0 = xr4[0];
  const vec<T, 4> a1 = xr4[1];
  float f[8] = {
      float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]),
      float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]),
  };

  if (HADAMARD != 0) {
    sym_fwht_128_in_reg(f, lane16);
  }

  float amax = max(
      max(max(abs(f[0]), abs(f[1])), max(abs(f[2]), abs(f[3]))),
      max(max(abs(f[4]), abs(f[5])), max(abs(f[6]), abs(f[7]))));
  amax = max(amax, simd_shuffle_xor(amax, 1));
  amax = max(amax, simd_shuffle_xor(amax, 2));
  amax = max(amax, simd_shuffle_xor(amax, 4));
  amax = max(amax, simd_shuffle_xor(amax, 8));

  const float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
  if (lane16 == 0) {
    sa[size_t(g) * size_t(M) + size_t(row)] = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  }

  device char4* qr4 = reinterpret_cast<device char4*>(qa + off);
  qr4[0] = char4(
      int(clamp(rint(f[0] * inv_scale), -127.0f, 127.0f)),
      int(clamp(rint(f[1] * inv_scale), -127.0f, 127.0f)),
      int(clamp(rint(f[2] * inv_scale), -127.0f, 127.0f)),
      int(clamp(rint(f[3] * inv_scale), -127.0f, 127.0f)));
  qr4[1] = char4(
      int(clamp(rint(f[4] * inv_scale), -127.0f, 127.0f)),
      int(clamp(rint(f[5] * inv_scale), -127.0f, 127.0f)),
      int(clamp(rint(f[6] * inv_scale), -127.0f, 127.0f)),
      int(clamp(rint(f[7] * inv_scale), -127.0f, 127.0f)));
}

#define instantiate_sym_a8_stage_a(type, hadamard)                            \
  instantiate_kernel(                                                         \
      "sym_a8_stage_a_" #type "_h" #hadamard,                                 \
      sym_a8_stage_a,                                                         \
      type,                                                                   \
      hadamard)

instantiate_sym_a8_stage_a(float16_t, 0);
instantiate_sym_a8_stage_a(float16_t, 1);
instantiate_sym_a8_stage_a(bfloat16_t, 0);
instantiate_sym_a8_stage_a(bfloat16_t, 1);

// Decode 8 consecutive signed symmetric weights (elements 0..7 when hi_half==0,
// elements 8..15 when hi_half==1) from one 16-element packed run at row base w_row.
template <int BITS>
METAL_FUNC void sym_decode_oct_run(
    const device uint32_t* w_row,
    int run,
    int hi_half,
    thread float4& q0,
    thread float4& q1) {
  if (BITS == 8) {
    const device uint32_t* wr = w_row + size_t(run) * 4;
    const uint2 ab = *reinterpret_cast<const device uint2*>(wr + hi_half * 2);
    q0 = float4(as_type<char4>(ab.x));
    q1 = float4(as_type<char4>(ab.y));
    return;
  }
  if (BITS == 2) {
    const uint32_t w0 = w_row[size_t(run)];
    q0 = float4(sym_lut2_swar((w0 >> (hi_half * 4)) & 0x03030303u));
    q1 = float4(sym_lut2_swar((w0 >> (hi_half * 4 + 2)) & 0x03030303u));
    return;
  }
  if (BITS == 22) {
    const uint32_t w0 = w_row[size_t(run)];
    const uint32_t oct16 = (hi_half == 0) ? (w0 & 0xffffu) : (w0 >> 16);
    const uint idx = oct16 & 0xffu;
    const uint sgn0 = (oct16 >> 8) & 0xfu;
    const uint sgn1 = (oct16 >> 12) & 0xfu;
    q0 = float4(sym_apply_sign4(kSymV8LutLo[idx], sgn0));
    q1 = float4(sym_apply_sign4(kSymV8LutHi[idx], sgn1));
    return;
  }
  if (BITS == 25) {
    const int sub_idx = run >> 2;
    const int rx = run & 3;
    const device uint32_t* wr = w_row + size_t(sub_idx) * 5;
    const uint32_t w0 = wr[rx];
    const uint32_t w1 = wr[4];
    q0 = float4(sym_decode_quad<25>(w0, w1, 0u, 0u, hi_half * 2, rx));
    q1 = float4(sym_decode_quad<25>(w0, w1, 0u, 0u, hi_half * 2 + 1, rx));
    return;
  }
  if (BITS == 23) {
    const int pair = run >> 1;
    const int odd = run & 1;
    const device uint32_t* wr = w_row + size_t(pair) * 3;
    const uint32_t w0 = wr[odd];
    const uint32_t w1 = wr[2];
    q0 = float4(sym_decode_quad<23>(w0, w1, 0u, 0u, hi_half * 2, odd));
    q1 = float4(sym_decode_quad<23>(w0, w1, 0u, 0u, hi_half * 2 + 1, odd));
    return;
  }
  if (BITS == 3) {
    const int pair = run >> 1;
    const int odd = run & 1;
    const device uint32_t* wr = w_row + size_t(pair) * 3;
    const uint32_t w_lo = wr[odd];
    const uint32_t w_hi = wr[2];
    const uint32_t lo0 = (w_lo >> (hi_half * 4)) & 0x03030303u;
    const uint32_t lo1 = (w_lo >> (hi_half * 4 + 2)) & 0x03030303u;
    const int hs = odd * 4 + hi_half * 2;
    const uint32_t hi0 = ((w_hi >> hs) & 0x01010101u) << 2;
    const uint32_t hi1 = ((w_hi >> (hs + 1)) & 0x01010101u) << 2;
    q0 = float4(sym_lut3_v4(as_type<uchar4>(lo0 | hi0)));
    q1 = float4(sym_lut3_v4(as_type<uchar4>(lo1 | hi1)));
    return;
  }
  if (BITS == 5) {
    const int pair = run >> 1;
    const int odd = run & 1;
    const device uint32_t* wr = w_row + size_t(pair) * 5;
    const uint32_t wp = wr[odd * 2 + hi_half];
    const uint32_t w_hi = wr[4];
    const uint32_t lo0 = wp & 0x0f0f0f0fu;
    const uint32_t lo1 = (wp >> 4) & 0x0f0f0f0fu;
    const int hs = odd * 4 + hi_half * 2;
    const uint32_t hi0 = ((w_hi >> hs) & 0x01010101u) << 4;
    const uint32_t hi1 = ((w_hi >> (hs + 1)) & 0x01010101u) << 4;
    q0 = float4(sym_lut5_v4(as_type<uchar4>(lo0 | hi0)));
    q1 = float4(sym_lut5_v4(as_type<uchar4>(lo1 | hi1)));
    return;
  }
  constexpr int kRunWords = (BITS == 6) ? 3 : 2;
  const device uint32_t* wr = w_row + size_t(run) * size_t(kRunWords);
  const uint32_t wp = wr[hi_half];
  const uint32_t lo0 = wp & 0x0f0f0f0fu;
  const uint32_t lo1 = (wp >> 4) & 0x0f0f0f0fu;
  if (BITS == 4) {
    q0 = float4(as_type<char4>(lo0) - char4(8));
    q1 = float4(as_type<char4>(lo1) - char4(8));
    return;
  }
  if (BITS == 14) {
    q0 = float4(sym_lut4_v4(as_type<uchar4>(lo0)));
    q1 = float4(sym_lut4_v4(as_type<uchar4>(lo1)));
    return;
  }
  const uint32_t w2 = wr[2];
  const uint32_t hi0 = ((w2 >> (hi_half * 4)) & 0x03030303u) << 4;
  const uint32_t hi1 = ((w2 >> (hi_half * 4 + 2)) & 0x03030303u) << 4;
  q0 = float4(as_type<char4>(lo0 | hi0) - char4(32));
  q1 = float4(as_type<char4>(lo1 | hi1) - char4(32));
}

template <int BITS>
METAL_FUNC size_t sym_row_words(int K) {
  if (BITS == 22) {
    return (size_t(K) * 2) / 32;
  }
  if (BITS == 23) {
    return (size_t(K) * 3) / 32;
  }
  if (BITS == 25) {
    return (size_t(K) * 5) / 64;
  }
  constexpr int kEffBits = (BITS == 14) ? 4 : BITS;
  return (size_t(K) * size_t(kEffBits)) / 32;
}

// High-bandwidth symmetric A16 GEMV/small-M tile matching M5's optimal
// 8-values/lane x 4-output-rows/simdgroup layout with zero bias, GS=128
// scales, compile-time unrolled ROWS (1..4), and optional fused in-register
// FWHT-128 (shared across all 4 output rows).
// Grid: (ceil(N / 8), ceil(M / ROWS), 1), threadgroup: (32, 2, 1).
template <typename T, int BITS, int ROWS, int HADAMARD>
[[kernel]] void sym_qmv_tile(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device uint16_t* scales [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant int& N [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant int& scale_fp16 [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int kRps = 4;

  const int m_base = int(tgid.y) * ROWS;
  const int n_base = int(tgid.x) * (2 * kRps) + int(simd_gid) * kRps;
  if (n_base >= N || m_base >= M) {
    return;
  }
  const int n_rows = min(kRps, N - n_base);
  const int m_rows = min(ROWS, M - m_base);
  const int groups = K / kSymGroup;
  const size_t w_stride = sym_row_words<BITS>(K);

  const device uint32_t* wbase = w + size_t(n_base) * w_stride;
  const device uint16_t* sbase = scales + size_t(n_base) * size_t(groups);

  const device uint32_t* w_ptrs[kRps];
  const device uint16_t* s_ptrs[kRps];
  #pragma clang loop unroll(full)
  for (int r = 0; r < kRps; ++r) {
    const int r_eff = min(r, n_rows - 1);
    w_ptrs[r] = wbase + size_t(r_eff) * w_stride;
    s_ptrs[r] = sbase + size_t(r_eff) * size_t(groups);
  }

  float acc[ROWS][kRps];
  #pragma clang loop unroll(full)
  for (int i = 0; i < ROWS; ++i) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < kRps; ++r) {
      acc[i][r] = 0.0f;
    }
  }

  const int lane = int(simd_lid);
  const int hi_half = lane & 1;
  const int lane16 = lane & 15;
  const int k_full = K & ~255;

  for (int k = 0; k < k_full; k += 256) {
    const int k_elem = k + lane * 8;
    const int run = k_elem >> 4;
    const int g = k_elem >> 7;

    float4 xs0[ROWS], xs1[ROWS];
    #pragma clang loop unroll(full)
    for (int i = 0; i < ROWS; ++i) {
      const int row_idx = m_base + min(i, m_rows - 1);
      const device vec<T, 4>* xr4 = reinterpret_cast<const device vec<T, 4>*>(
          x + size_t(row_idx) * size_t(K) + size_t(k_elem));
      const vec<T, 4> a0 = xr4[0];
      const vec<T, 4> a1 = xr4[1];
      if (HADAMARD) {
        float xf[8] = {
            float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]),
            float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3])};
        sym_fwht_128_in_reg(xf, lane16);
        xs0[i] = float4(xf[0], xf[1], xf[2], xf[3]);
        xs1[i] = float4(xf[4], xf[5], xf[6], xf[7]);
      } else {
        xs0[i] = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
        xs1[i] = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
      }
    }

    #pragma clang loop unroll(full)
    for (int r = 0; r < kRps; ++r) {
      float4 q0, q1;
      sym_decode_oct_run<BITS>(w_ptrs[r], run, hi_half, q0, q1);
      const float sw = sym_load_scale(s_ptrs[r], size_t(g), scale_fp16);
      #pragma clang loop unroll(full)
      for (int i = 0; i < ROWS; ++i) {
        const float dot = metal::dot(xs0[i], q0) + metal::dot(xs1[i], q1);
        acc[i][r] = metal::fma(sw, dot, acc[i][r]);
      }
    }
  }

  if (k_full < K && lane < 16) {
    const int k_elem = k_full + lane * 8;
    const int run = k_elem >> 4;
    const int g = k_elem >> 7;

    float4 xs0[ROWS], xs1[ROWS];
    #pragma clang loop unroll(full)
    for (int i = 0; i < ROWS; ++i) {
      const int row_idx = m_base + min(i, m_rows - 1);
      const device vec<T, 4>* xr4 = reinterpret_cast<const device vec<T, 4>*>(
          x + size_t(row_idx) * size_t(K) + size_t(k_elem));
      const vec<T, 4> a0 = xr4[0];
      const vec<T, 4> a1 = xr4[1];
      if (HADAMARD) {
        float xf[8] = {
            float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]),
            float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3])};
        sym_fwht_128_in_reg(xf, lane16);
        xs0[i] = float4(xf[0], xf[1], xf[2], xf[3]);
        xs1[i] = float4(xf[4], xf[5], xf[6], xf[7]);
      } else {
        xs0[i] = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
        xs1[i] = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
      }
    }

    #pragma clang loop unroll(full)
    for (int r = 0; r < kRps; ++r) {
      float4 q0, q1;
      sym_decode_oct_run<BITS>(w_ptrs[r], run, hi_half, q0, q1);
      const float sw = sym_load_scale(s_ptrs[r], size_t(g), scale_fp16);
      #pragma clang loop unroll(full)
      for (int i = 0; i < ROWS; ++i) {
        const float dot = metal::dot(xs0[i], q0) + metal::dot(xs1[i], q1);
        acc[i][r] = metal::fma(sw, dot, acc[i][r]);
      }
    }
  }

  #pragma clang loop unroll(full)
  for (int i = 0; i < ROWS; ++i) {
    if (i < m_rows) {
      #pragma clang loop unroll(full)
      for (int r = 0; r < kRps; ++r) {
        if (r < n_rows) {
          const float sum = simd_sum(acc[i][r]);
          if (simd_lid == 0) {
            out[size_t(m_base + i) * size_t(N) + size_t(n_base + r)] = T(sum);
          }
        }
      }
    }
  }
}

#define instantiate_sym_qmv_tile_rows(type, bits, hadamard)                   \
  instantiate_kernel(                                                         \
      "sym_qmv_q" #bits "_" #type "_r1_h" #hadamard,                          \
      sym_qmv_tile,                                                           \
      type,                                                                   \
      bits,                                                                   \
      1,                                                                      \
      hadamard);                                                              \
  instantiate_kernel(                                                         \
      "sym_qmv_q" #bits "_" #type "_r2_h" #hadamard,                          \
      sym_qmv_tile,                                                           \
      type,                                                                   \
      bits,                                                                   \
      2,                                                                      \
      hadamard);                                                              \
  instantiate_kernel(                                                         \
      "sym_qmv_q" #bits "_" #type "_r3_h" #hadamard,                          \
      sym_qmv_tile,                                                           \
      type,                                                                   \
      bits,                                                                   \
      3,                                                                      \
      hadamard);                                                              \
  instantiate_kernel(                                                         \
      "sym_qmv_q" #bits "_" #type "_r4_h" #hadamard,                          \
      sym_qmv_tile,                                                           \
      type,                                                                   \
      bits,                                                                   \
      4,                                                                      \
      hadamard)

instantiate_sym_qmv_tile_rows(float16_t, 2, 0);
instantiate_sym_qmv_tile_rows(float16_t, 22, 0);
instantiate_sym_qmv_tile_rows(float16_t, 25, 0);
instantiate_sym_qmv_tile_rows(float16_t, 23, 0);
instantiate_sym_qmv_tile_rows(float16_t, 3, 0);
instantiate_sym_qmv_tile_rows(float16_t, 4, 0);
instantiate_sym_qmv_tile_rows(float16_t, 14, 0);
instantiate_sym_qmv_tile_rows(float16_t, 5, 0);
instantiate_sym_qmv_tile_rows(float16_t, 6, 0);
instantiate_sym_qmv_tile_rows(float16_t, 8, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 2, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 22, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 25, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 23, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 3, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 4, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 14, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 5, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 6, 0);
instantiate_sym_qmv_tile_rows(bfloat16_t, 8, 0);
instantiate_sym_qmv_tile_rows(float16_t, 2, 1);
instantiate_sym_qmv_tile_rows(float16_t, 22, 1);
instantiate_sym_qmv_tile_rows(float16_t, 25, 1);
instantiate_sym_qmv_tile_rows(float16_t, 23, 1);
instantiate_sym_qmv_tile_rows(float16_t, 3, 1);
instantiate_sym_qmv_tile_rows(float16_t, 4, 1);
instantiate_sym_qmv_tile_rows(float16_t, 14, 1);
instantiate_sym_qmv_tile_rows(float16_t, 5, 1);
instantiate_sym_qmv_tile_rows(float16_t, 6, 1);
instantiate_sym_qmv_tile_rows(float16_t, 8, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 2, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 22, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 25, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 23, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 3, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 4, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 14, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 5, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 6, 1);
instantiate_sym_qmv_tile_rows(bfloat16_t, 8, 1);

// Reference dequantization kernel: packed [N, K*eff_bits/32] + scales [N, K/128]
// -> [N, K] in scales.dtype.
template <typename T, int BITS>
[[kernel]] void sym_dequant(
    const device uint32_t* w [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& K [[buffer(3)]],
    const constant int& N [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int run = int(gid.x);
  const int n = int(gid.y);
  const int runs = K / 16;
  if (run >= runs || n >= N) {
    return;
  }
  const int groups = K / kSymGroup;
  const int g = run >> 3;
  const float sw = float(scales[size_t(n) * size_t(groups) + size_t(g)]);
  const device uint32_t* w_row = w + size_t(n) * sym_row_words<BITS>(K);
  uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
  int run_odd = 0;
  if (BITS == 2 || BITS == 22) {
    w0 = w_row[size_t(run)];
  } else if (BITS == 25) {
    const int sub_idx = run >> 2;
    run_odd = run & 3;
    const device uint32_t* wr = w_row + size_t(sub_idx) * 5;
    w0 = wr[run_odd];
    w1 = wr[4];
  } else if (BITS == 3 || BITS == 23) {
    const int pair = run >> 1;
    run_odd = run & 1;
    const device uint32_t* wr = w_row + size_t(pair) * 3;
    w0 = wr[run_odd];
    w1 = wr[2];
  } else if (BITS == 5) {
    const int pair = run >> 1;
    run_odd = run & 1;
    const device uint32_t* wr = w_row + size_t(pair) * 5;
    w0 = wr[run_odd * 2];
    w1 = wr[run_odd * 2 + 1];
    w2 = wr[4];
  } else {
    constexpr int kRunWords = (BITS == 8) ? 4 : (BITS == 6) ? 3 : 2;
    const device uint32_t* wr = w_row + size_t(run) * size_t(kRunWords);
    w0 = wr[0];
    w1 = wr[1];
    w2 = (BITS == 6 || BITS == 8) ? wr[2] : 0u;
    w3 = (BITS == 8) ? wr[3] : 0u;
  }

  device vec<T, 4>* dst =
      reinterpret_cast<device vec<T, 4>*>(out + size_t(n) * size_t(K) + size_t(run) * 16);
  #pragma clang loop unroll(full)
  for (int t = 0; t < 4; ++t) {
    const char4 q = sym_decode_quad<BITS>(w0, w1, w2, w3, t, run_odd);
    dst[t] = vec<T, 4>(
        T(float(q.x) * sw),
        T(float(q.y) * sw),
        T(float(q.z) * sw),
        T(float(q.w) * sw));
  }
}

#define instantiate_sym_dequant(type, bits)                                   \
  instantiate_kernel("sym_dequant_q" #bits "_" #type, sym_dequant, type, bits)

instantiate_sym_dequant(float16_t, 2);
instantiate_sym_dequant(float16_t, 22);
instantiate_sym_dequant(float16_t, 25);
instantiate_sym_dequant(float16_t, 23);
instantiate_sym_dequant(float16_t, 3);
instantiate_sym_dequant(float16_t, 4);
instantiate_sym_dequant(float16_t, 14);
instantiate_sym_dequant(float16_t, 5);
instantiate_sym_dequant(float16_t, 6);
instantiate_sym_dequant(float16_t, 8);
instantiate_sym_dequant(bfloat16_t, 2);
instantiate_sym_dequant(bfloat16_t, 22);
instantiate_sym_dequant(bfloat16_t, 25);
instantiate_sym_dequant(bfloat16_t, 23);
instantiate_sym_dequant(bfloat16_t, 3);
instantiate_sym_dequant(bfloat16_t, 4);
instantiate_sym_dequant(bfloat16_t, 14);
instantiate_sym_dequant(bfloat16_t, 5);
instantiate_sym_dequant(bfloat16_t, 6);
instantiate_sym_dequant(bfloat16_t, 8);

// Fused RMSNorm + orthonormal FWHT-128: computes plain = rmsnorm(x, weight, eps)
// and rot = fwht_128(plain) in a single launch with zero extra DRAM pass for
// the Hadamard rotation.
// Grid: (1, M, 1), threadgroup: (128, 1, 1) (4 simdgroups = 8 x 16-lane sub-groups).
template <typename T>
[[kernel]] void sym_rmsnorm_fwht_128(
    const device T* x [[buffer(0)]],
    const device T* weight [[buffer(1)]],
    device T* rot [[buffer(2)]],
    device T* plain [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant float& eps [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float sg_sums[4];
  const int row = int(tgid.y);
  const int groups = K / kSymGroup;
  const int sub = int(simd_lid >> 4);
  const int lane16 = int(simd_lid & 15);
  const int sub_id = int(simd_gid) * 2 + sub;
  const size_t row_off = size_t(row) * size_t(K);

  float sum_sq = 0.0f;
  for (int g = sub_id; g < groups; g += 8) {
    const size_t col = size_t(g) * kSymGroup + size_t(lane16) * 8;
    const device vec<T, 4>* xr4 =
        reinterpret_cast<const device vec<T, 4>*>(x + row_off + col);
    const float4 a0 = float4(xr4[0]);
    const float4 a1 = float4(xr4[1]);
    sum_sq += metal::dot(a0, a0) + metal::dot(a1, a1);
  }
  const float sg_total = simd_sum(sum_sq);
  if (simd_lid == 0) {
    sg_sums[simd_gid] = sg_total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float row_sum_sq =
      sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
  const float inv_rms = metal::rsqrt(row_sum_sq / float(K) + eps);

  for (int g = sub_id; g < groups; g += 8) {
    const size_t col = size_t(g) * kSymGroup + size_t(lane16) * 8;
    const device vec<T, 4>* xr4 =
        reinterpret_cast<const device vec<T, 4>*>(x + row_off + col);
    const device vec<T, 4>* wr4 =
        reinterpret_cast<const device vec<T, 4>*>(weight + col);
    const float4 x0 = float4(xr4[0]) * inv_rms;
    const float4 x1 = float4(xr4[1]) * inv_rms;
    const float4 w0 = float4(wr4[0]);
    const float4 w1 = float4(wr4[1]);
    const vec<T, 4> p0 = vec<T, 4>(T(x0.x * w0.x), T(x0.y * w0.y), T(x0.z * w0.z), T(x0.w * w0.w));
    const vec<T, 4> p1 = vec<T, 4>(T(x1.x * w1.x), T(x1.y * w1.y), T(x1.z * w1.z), T(x1.w * w1.w));

    device vec<T, 4>* pr4 =
        reinterpret_cast<device vec<T, 4>*>(plain + row_off + col);
    pr4[0] = p0;
    pr4[1] = p1;

    float f[8] = {
        float(p0[0]), float(p0[1]), float(p0[2]), float(p0[3]),
        float(p1[0]), float(p1[1]), float(p1[2]), float(p1[3]),
    };
    sym_fwht_128_in_reg(f, lane16);
    device vec<T, 4>* rr4 =
        reinterpret_cast<device vec<T, 4>*>(rot + row_off + col);
    rr4[0] = vec<T, 4>(T(f[0]), T(f[1]), T(f[2]), T(f[3]));
    rr4[1] = vec<T, 4>(T(f[4]), T(f[5]), T(f[6]), T(f[7]));
  }
}

#define instantiate_sym_rmsnorm_fwht_128(type)                                \
  instantiate_kernel(                                                         \
      "sym_rmsnorm_fwht_128_" #type, sym_rmsnorm_fwht_128, type)

instantiate_sym_rmsnorm_fwht_128(float16_t);
instantiate_sym_rmsnorm_fwht_128(bfloat16_t);

// Gathered symmetric A16 GEMV for routed MoE experts (SymSwitchLinear).
// Grid: (ceil(N / 8), total_routes, 1), threadgroup: (32, 2, 1).
template <typename T, int BITS, int HADAMARD>
[[kernel]] void sym_gather_qmv(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device uint16_t* scales [[buffer(2)]],
    const device uint32_t* rhs_indices [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& E [[buffer(7)]],
    const constant int& total_routes [[buffer(8)]],
    const constant int& routes_per_x [[buffer(9)]],
    const constant int& scale_fp16 [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int kRps = 4;

  const int route = int(tgid.y);
  const int n_base = int(tgid.x) * (2 * kRps) + int(simd_gid) * kRps;
  if (n_base >= N || route >= total_routes) {
    return;
  }
  const int n_rows = min(kRps, N - n_base);
  const uint32_t expert = rhs_indices[route];
  if (expert >= uint32_t(E)) {
    if (simd_lid == 0) {
      for (int r = 0; r < n_rows; ++r) {
        out[size_t(route) * size_t(N) + size_t(n_base + r)] = T(0.0f);
      }
    }
    return;
  }

  const int groups = K / kSymGroup;
  const size_t w_stride = sym_row_words<BITS>(K);
  const size_t w_expert_off = (size_t(expert) * size_t(N) + size_t(n_base)) * w_stride;
  const size_t s_expert_off = (size_t(expert) * size_t(N) + size_t(n_base)) * size_t(groups);
  const device uint32_t* wbase = w + w_expert_off;
  const device uint16_t* sbase = scales + s_expert_off;
  const int x_row = route / routes_per_x;
  const size_t x_row_off = size_t(x_row) * size_t(K);

  float acc[kRps] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int lane = int(simd_lid);
  const int hi_half = lane & 1;
  const int lane16 = lane & 15;

  for (int k = 0; k < K; k += 256) {
    const int k_elem = k + lane * 8;
    if (k_elem >= K) {
      break;
    }
    const int run = k_elem >> 4;
    const int g = k_elem >> 7;

    const device vec<T, 4>* xr4 =
        reinterpret_cast<const device vec<T, 4>*>(x + x_row_off + size_t(k_elem));
    const vec<T, 4> a0 = xr4[0];
    const vec<T, 4> a1 = xr4[1];
    float4 xs0, xs1;
    if (HADAMARD) {
      float xf[8] = {
          float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]),
          float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]),
      };
      sym_fwht_128_in_reg(xf, lane16);
      xs0 = float4(xf[0], xf[1], xf[2], xf[3]);
      xs1 = float4(xf[4], xf[5], xf[6], xf[7]);
    } else {
      xs0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
      xs1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
    }

    #pragma clang loop unroll(full)
    for (int r = 0; r < kRps; ++r) {
      if (r < n_rows) {
        float4 q0, q1;
        sym_decode_oct_run<BITS>(wbase + size_t(r) * w_stride, run, hi_half, q0, q1);
        const float sw = sym_load_scale(
            sbase, size_t(r) * size_t(groups) + size_t(g), scale_fp16);
        const float dot = metal::dot(xs0, q0) + metal::dot(xs1, q1);
        acc[r] = metal::fma(sw, dot, acc[r]);
      }
    }
  }

  #pragma clang loop unroll(full)
  for (int r = 0; r < kRps; ++r) {
    if (r < n_rows) {
      const float sum = simd_sum(acc[r]);
      if (simd_lid == 0) {
        out[size_t(route) * size_t(N) + size_t(n_base + r)] = T(sum);
      }
    }
  }
}

#define instantiate_sym_gather_qmv(type, bits, hadamard)                      \
  instantiate_kernel(                                                         \
      "sym_gather_qmv_q" #bits "_" #type "_h" #hadamard,                      \
      sym_gather_qmv,                                                         \
      type,                                                                   \
      bits,                                                                   \
      hadamard)

instantiate_sym_gather_qmv(float16_t, 2, 0);
instantiate_sym_gather_qmv(float16_t, 22, 0);
instantiate_sym_gather_qmv(float16_t, 25, 0);
instantiate_sym_gather_qmv(float16_t, 23, 0);
instantiate_sym_gather_qmv(float16_t, 3, 0);
instantiate_sym_gather_qmv(float16_t, 4, 0);
instantiate_sym_gather_qmv(float16_t, 14, 0);
instantiate_sym_gather_qmv(float16_t, 5, 0);
instantiate_sym_gather_qmv(float16_t, 6, 0);
instantiate_sym_gather_qmv(float16_t, 8, 0);
instantiate_sym_gather_qmv(bfloat16_t, 2, 0);
instantiate_sym_gather_qmv(bfloat16_t, 22, 0);
instantiate_sym_gather_qmv(bfloat16_t, 25, 0);
instantiate_sym_gather_qmv(bfloat16_t, 23, 0);
instantiate_sym_gather_qmv(bfloat16_t, 3, 0);
instantiate_sym_gather_qmv(bfloat16_t, 4, 0);
instantiate_sym_gather_qmv(bfloat16_t, 14, 0);
instantiate_sym_gather_qmv(bfloat16_t, 5, 0);
instantiate_sym_gather_qmv(bfloat16_t, 6, 0);
instantiate_sym_gather_qmv(bfloat16_t, 8, 0);
instantiate_sym_gather_qmv(float16_t, 2, 1);
instantiate_sym_gather_qmv(float16_t, 22, 1);
instantiate_sym_gather_qmv(float16_t, 25, 1);
instantiate_sym_gather_qmv(float16_t, 23, 1);
instantiate_sym_gather_qmv(float16_t, 3, 1);
instantiate_sym_gather_qmv(float16_t, 4, 1);
instantiate_sym_gather_qmv(float16_t, 14, 1);
instantiate_sym_gather_qmv(float16_t, 5, 1);
instantiate_sym_gather_qmv(float16_t, 6, 1);
instantiate_sym_gather_qmv(float16_t, 8, 1);
instantiate_sym_gather_qmv(bfloat16_t, 2, 1);
instantiate_sym_gather_qmv(bfloat16_t, 22, 1);
instantiate_sym_gather_qmv(bfloat16_t, 25, 1);
instantiate_sym_gather_qmv(bfloat16_t, 23, 1);
instantiate_sym_gather_qmv(bfloat16_t, 3, 1);
instantiate_sym_gather_qmv(bfloat16_t, 4, 1);
instantiate_sym_gather_qmv(bfloat16_t, 14, 1);
instantiate_sym_gather_qmv(bfloat16_t, 5, 1);
instantiate_sym_gather_qmv(bfloat16_t, 6, 1);
instantiate_sym_gather_qmv(bfloat16_t, 8, 1);

// Speculative-verify symmetric A16 GEMV tile (ROWS=8, kRps=2, 4 simdgroups/TG):
// streams weights once for M=5..8 (DFlash2/MTP verify) while keeping register
// pressure low by decoding 2 weight rows once and streaming 8 L1-cached x rows.
// Grid: (ceil(N / 8), ceil(M / 8), 1), threadgroup: (32, 4, 1).
template <typename T, int BITS, int HADAMARD>
[[kernel]] void sym_qmv_verify8(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device uint16_t* scales [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant int& N [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant int& scale_fp16 [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int kRows = 8;
  constexpr int kRps = 2;

  const int m_base = int(tgid.y) * kRows;
  const int n_base = int(tgid.x) * (4 * kRps) + int(simd_gid) * kRps;
  if (n_base >= N || m_base >= M) {
    return;
  }
  const int n_rows = min(kRps, N - n_base);
  const int m_rows = min(kRows, M - m_base);
  const int groups = K / kSymGroup;
  const size_t w_stride = sym_row_words<BITS>(K);

  const device uint32_t* w0_ptr = w + size_t(n_base) * w_stride;
  const device uint32_t* w1_ptr =
      w + size_t(n_base + (n_rows > 1 ? 1 : 0)) * w_stride;
  const device uint16_t* s0_ptr = scales + size_t(n_base) * size_t(groups);
  const device uint16_t* s1_ptr =
      scales + size_t(n_base + (n_rows > 1 ? 1 : 0)) * size_t(groups);

  float acc[kRows][kRps];
  #pragma clang loop unroll(full)
  for (int i = 0; i < kRows; ++i) {
    acc[i][0] = 0.0f;
    acc[i][1] = 0.0f;
  }

  const int lane = int(simd_lid);
  const int hi_half = lane & 1;
  const int lane16 = lane & 15;
  const int k_full = K & ~255;

  for (int k = 0; k < k_full; k += 256) {
    const int k_elem = k + lane * 8;
    const int run = k_elem >> 4;
    const int g = k_elem >> 7;

    float4 q0_0, q1_0, q0_1, q1_1;
    sym_decode_oct_run<BITS>(w0_ptr, run, hi_half, q0_0, q1_0);
    sym_decode_oct_run<BITS>(w1_ptr, run, hi_half, q0_1, q1_1);
    const float sw0 = sym_load_scale(s0_ptr, size_t(g), scale_fp16);
    const float sw1 = sym_load_scale(s1_ptr, size_t(g), scale_fp16);

    #pragma clang loop unroll(full)
    for (int i = 0; i < kRows; ++i) {
      const int row_idx = m_base + min(i, m_rows - 1);
      const device vec<T, 4>* xr4 = reinterpret_cast<const device vec<T, 4>*>(
          x + size_t(row_idx) * size_t(K) + size_t(k_elem));
      const vec<T, 4> a0 = xr4[0];
      const vec<T, 4> a1 = xr4[1];
      float4 xs0, xs1;
      if (HADAMARD) {
        float xf[8] = {
            float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]),
            float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3])};
        sym_fwht_128_in_reg(xf, lane16);
        xs0 = float4(xf[0], xf[1], xf[2], xf[3]);
        xs1 = float4(xf[4], xf[5], xf[6], xf[7]);
      } else {
        xs0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
        xs1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
      }
      acc[i][0] = metal::fma(
          sw0, metal::dot(xs0, q0_0) + metal::dot(xs1, q1_0), acc[i][0]);
      acc[i][1] = metal::fma(
          sw1, metal::dot(xs0, q0_1) + metal::dot(xs1, q1_1), acc[i][1]);
    }
  }

  if (k_full < K && lane < 16) {
    const int k_elem = k_full + lane * 8;
    const int run = k_elem >> 4;
    const int g = k_elem >> 7;

    float4 q0_0, q1_0, q0_1, q1_1;
    sym_decode_oct_run<BITS>(w0_ptr, run, hi_half, q0_0, q1_0);
    sym_decode_oct_run<BITS>(w1_ptr, run, hi_half, q0_1, q1_1);
    const float sw0 = sym_load_scale(s0_ptr, size_t(g), scale_fp16);
    const float sw1 = sym_load_scale(s1_ptr, size_t(g), scale_fp16);

    #pragma clang loop unroll(full)
    for (int i = 0; i < kRows; ++i) {
      const int row_idx = m_base + min(i, m_rows - 1);
      const device vec<T, 4>* xr4 = reinterpret_cast<const device vec<T, 4>*>(
          x + size_t(row_idx) * size_t(K) + size_t(k_elem));
      const vec<T, 4> a0 = xr4[0];
      const vec<T, 4> a1 = xr4[1];
      float4 xs0, xs1;
      if (HADAMARD) {
        float xf[8] = {
            float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]),
            float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3])};
        sym_fwht_128_in_reg(xf, lane16);
        xs0 = float4(xf[0], xf[1], xf[2], xf[3]);
        xs1 = float4(xf[4], xf[5], xf[6], xf[7]);
      } else {
        xs0 = float4(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]));
        xs1 = float4(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]));
      }
      acc[i][0] = metal::fma(
          sw0, metal::dot(xs0, q0_0) + metal::dot(xs1, q1_0), acc[i][0]);
      acc[i][1] = metal::fma(
          sw1, metal::dot(xs0, q0_1) + metal::dot(xs1, q1_1), acc[i][1]);
    }
  }

  #pragma clang loop unroll(full)
  for (int i = 0; i < kRows; ++i) {
    if (i < m_rows) {
      #pragma clang loop unroll(full)
      for (int r = 0; r < kRps; ++r) {
        if (r < n_rows) {
          const float sum = simd_sum(acc[i][r]);
          if (simd_lid == 0) {
            out[size_t(m_base + i) * size_t(N) + size_t(n_base + r)] = T(sum);
          }
        }
      }
    }
  }
}

#define instantiate_sym_qmv_verify8(type, bits, hadamard)                     \
  instantiate_kernel(                                                         \
      "sym_qmv_q" #bits "_" #type "_r8_h" #hadamard,                          \
      sym_qmv_verify8,                                                        \
      type,                                                                   \
      bits,                                                                   \
      hadamard)

instantiate_sym_qmv_verify8(float16_t, 2, 0);
instantiate_sym_qmv_verify8(float16_t, 22, 0);
instantiate_sym_qmv_verify8(float16_t, 25, 0);
instantiate_sym_qmv_verify8(float16_t, 23, 0);
instantiate_sym_qmv_verify8(float16_t, 3, 0);
instantiate_sym_qmv_verify8(float16_t, 4, 0);
instantiate_sym_qmv_verify8(float16_t, 14, 0);
instantiate_sym_qmv_verify8(float16_t, 5, 0);
instantiate_sym_qmv_verify8(float16_t, 6, 0);
instantiate_sym_qmv_verify8(float16_t, 8, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 2, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 22, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 25, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 23, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 3, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 4, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 14, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 5, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 6, 0);
instantiate_sym_qmv_verify8(bfloat16_t, 8, 0);
instantiate_sym_qmv_verify8(float16_t, 2, 1);
instantiate_sym_qmv_verify8(float16_t, 22, 1);
instantiate_sym_qmv_verify8(float16_t, 25, 1);
instantiate_sym_qmv_verify8(float16_t, 23, 1);
instantiate_sym_qmv_verify8(float16_t, 3, 1);
instantiate_sym_qmv_verify8(float16_t, 4, 1);
instantiate_sym_qmv_verify8(float16_t, 14, 1);
instantiate_sym_qmv_verify8(float16_t, 5, 1);
instantiate_sym_qmv_verify8(float16_t, 6, 1);
instantiate_sym_qmv_verify8(float16_t, 8, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 2, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 22, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 25, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 23, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 3, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 4, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 14, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 5, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 6, 1);
instantiate_sym_qmv_verify8(bfloat16_t, 8, 1);

// Fused RMSNorm + optional FWHT-128 + GS=128 INT8 Stage A:
// emits plain [..., K], Qa [..., K] (int8), and Sa [K/128, M] (float32)
// in one pass with zero intermediate BF16 rot DRAM round-trip.
// Grid: (1, M, 1), threadgroup: (128, 1, 1).
template <typename T, int HADAMARD>
[[kernel]] void sym_rmsnorm_a8_stage_a(
    const device T* x [[buffer(0)]],
    const device T* weight [[buffer(1)]],
    device T* plain [[buffer(2)]],
    device int8_t* qa [[buffer(3)]],
    device float* sa [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& M [[buffer(6)]],
    const constant float& eps [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float sg_sums[4];
  const int row = int(tgid.y);
  const int groups = K / kSymGroup;
  const int sub = int(simd_lid >> 4);
  const int lane16 = int(simd_lid & 15);
  const int sub_id = int(simd_gid) * 2 + sub;
  const size_t row_off = size_t(row) * size_t(K);

  float sum_sq = 0.0f;
  for (int g = sub_id; g < groups; g += 8) {
    const size_t col = size_t(g) * kSymGroup + size_t(lane16) * 8;
    const device vec<T, 4>* xr4 =
        reinterpret_cast<const device vec<T, 4>*>(x + row_off + col);
    const float4 a0 = float4(xr4[0]);
    const float4 a1 = float4(xr4[1]);
    sum_sq += metal::dot(a0, a0) + metal::dot(a1, a1);
  }
  const float sg_total = simd_sum(sum_sq);
  if (simd_lid == 0) {
    sg_sums[simd_gid] = sg_total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float row_sum_sq =
      sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
  const float inv_rms = metal::rsqrt(row_sum_sq / float(K) + eps);

  for (int g = sub_id; g < groups; g += 8) {
    const size_t col = size_t(g) * kSymGroup + size_t(lane16) * 8;
    const device vec<T, 4>* xr4 =
        reinterpret_cast<const device vec<T, 4>*>(x + row_off + col);
    const device vec<T, 4>* wr4 =
        reinterpret_cast<const device vec<T, 4>*>(weight + col);
    const float4 x0 = float4(xr4[0]) * inv_rms;
    const float4 x1 = float4(xr4[1]) * inv_rms;
    const float4 w0 = float4(wr4[0]);
    const float4 w1 = float4(wr4[1]);
    const vec<T, 4> p0 = vec<T, 4>(
        T(x0.x * w0.x), T(x0.y * w0.y), T(x0.z * w0.z), T(x0.w * w0.w));
    const vec<T, 4> p1 = vec<T, 4>(
        T(x1.x * w1.x), T(x1.y * w1.y), T(x1.z * w1.z), T(x1.w * w1.w));

    device vec<T, 4>* pr4 =
        reinterpret_cast<device vec<T, 4>*>(plain + row_off + col);
    pr4[0] = p0;
    pr4[1] = p1;

    float f[8] = {
        float(p0[0]), float(p0[1]), float(p0[2]), float(p0[3]),
        float(p1[0]), float(p1[1]), float(p1[2]), float(p1[3]),
    };
    if (HADAMARD != 0) {
      sym_fwht_128_in_reg(f, lane16);
    }

    float amax = max(
        max(max(abs(f[0]), abs(f[1])), max(abs(f[2]), abs(f[3]))),
        max(max(abs(f[4]), abs(f[5])), max(abs(f[6]), abs(f[7]))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    amax = max(amax, simd_shuffle_xor(amax, 8));

    const float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lane16 == 0) {
      sa[size_t(g) * size_t(M) + size_t(row)] =
          amax > 0.0f ? (amax / 127.0f) : 0.0f;
    }

    device char4* qr4 = reinterpret_cast<device char4*>(qa + row_off + col);
    qr4[0] = char4(
        int(clamp(rint(f[0] * inv_scale), -127.0f, 127.0f)),
        int(clamp(rint(f[1] * inv_scale), -127.0f, 127.0f)),
        int(clamp(rint(f[2] * inv_scale), -127.0f, 127.0f)),
        int(clamp(rint(f[3] * inv_scale), -127.0f, 127.0f)));
    qr4[1] = char4(
        int(clamp(rint(f[4] * inv_scale), -127.0f, 127.0f)),
        int(clamp(rint(f[5] * inv_scale), -127.0f, 127.0f)),
        int(clamp(rint(f[6] * inv_scale), -127.0f, 127.0f)),
        int(clamp(rint(f[7] * inv_scale), -127.0f, 127.0f)));
  }
}

#define instantiate_sym_rmsnorm_a8_stage_a(type, hadamard)                    \
  instantiate_kernel(                                                         \
      "sym_rmsnorm_a8_stage_a_" #type "_h" #hadamard,                         \
      sym_rmsnorm_a8_stage_a,                                                 \
      type,                                                                   \
      hadamard)

instantiate_sym_rmsnorm_a8_stage_a(float16_t, 0);
instantiate_sym_rmsnorm_a8_stage_a(float16_t, 1);
instantiate_sym_rmsnorm_a8_stage_a(bfloat16_t, 0);
instantiate_sym_rmsnorm_a8_stage_a(bfloat16_t, 1);

METAL_FUNC uint sym_lower_bound(
    const device uint32_t* arr,
    uint n,
    uint target) {
  uint lo = 0u;
  uint hi = n;
  while (lo < hi) {
    const uint mid = lo + ((hi - lo) >> 1);
    if (arr[mid] < target) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// Single-threadgroup 256-thread MoE tile scheduler over sorted expert IDs.
// Emits 32-route NAX tiles into tile_meta (expert, pos_start, pos_len, 0) and
// total active tile count into tile_count[0] with zero host synchronization.
// Out-of-bounds expert IDs (>= E) collapse into sentinel bucket E.
[[kernel]] void sym_moe_tile_scan(
    const device uint32_t* sorted_experts [[buffer(0)]],
    device uint4* tile_meta [[buffer(1)]],
    device uint32_t* tile_count [[buffer(2)]],
    const constant int& R [[buffer(3)]],
    const constant int& E [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_totals[8];
  threadgroup uint sg_offsets[8];
  threadgroup uint chunk_total_tg;

  uint tg_base = 0u;
  const uint n_routes = uint(R);
  const uint n_experts = uint(E);

  for (uint b_base = 0u; b_base <= n_experts; b_base += 256u) {
    const uint b = b_base + tid;
    uint start_b = 0u;
    uint count_b = 0u;
    uint tiles_b = 0u;
    if (b <= n_experts) {
      start_b = sym_lower_bound(sorted_experts, n_routes, b);
      const uint end_b = (b == n_experts)
          ? n_routes
          : sym_lower_bound(sorted_experts, n_routes, b + 1u);
      count_b = (end_b > start_b) ? (end_b - start_b) : 0u;
      tiles_b = (count_b + 31u) >> 5;
    }

    const uint excl_in_sg = simd_prefix_exclusive_sum(tiles_b);
    if (simd_lid == 31u) {
      sg_totals[simd_gid] = excl_in_sg + tiles_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
      const uint v = (simd_lid < 8u) ? sg_totals[simd_lid] : 0u;
      const uint ex = simd_prefix_exclusive_sum(v);
      if (simd_lid < 8u) {
        sg_offsets[simd_lid] = ex;
      }
      if (simd_lid == 7u) {
        chunk_total_tg = ex + v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint off = tg_base + sg_offsets[simd_gid] + excl_in_sg;
    for (uint t = 0u; t < tiles_b; ++t) {
      const uint p0 = start_b + t * 32u;
      const uint plen = min(32u, count_b - t * 32u);
      tile_meta[off + t] = uint4(b, p0, plen, 0u);
    }
    tg_base += chunk_total_tg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    tile_count[0] = tg_base;
  }
}
