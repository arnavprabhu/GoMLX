// Stage-A activation quantization and the weight-decode reference kernel for
// the oQ mixed-bit QxA8 path.
//
// These compile into the classic metallib: neither kernel touches the M5
// tensor units, so they must keep working on hardware that has no NAX. Only
// the GEMM in oq_a8_nax.metal needs the 26.2 deployment floor.

// clang-format off
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"

#include "oq_a8_decode.h"
// clang-format on

using namespace metal;
using namespace omlx::oq_a8;

// Simdgroups per Stage-A threadgroup for ACT_MODE 0 (one threadgroup per row).
// Each simdgroup handles 4 GS64 groups (8 lanes per group, 8 elements per lane).
// The host launches 32 * kQuantSimdgroups threads per group for ACT_MODE 0; see
// kQuantSimdgroups in oq_a8.cpp.
constant constexpr int kQuantSimdgroups = 8;

template <typename T, int LAYOUT>
METAL_FUNC void oq_a8_store_group(
    float f0,
    float f1,
    float f2,
    float f3,
    float f4,
    float f5,
    float f6,
    float f7,
    float inv_scale,
    device int8_t* dst,
    int lane8,
    device short* ra,
    size_t meta_idx) {
  const int q0 = int(clamp(rint(f0 * inv_scale), -127.0f, 127.0f));
  const int q1 = int(clamp(rint(f1 * inv_scale), -127.0f, 127.0f));
  const int q2 = int(clamp(rint(f2 * inv_scale), -127.0f, 127.0f));
  const int q3 = int(clamp(rint(f3 * inv_scale), -127.0f, 127.0f));
  const int q4 = int(clamp(rint(f4 * inv_scale), -127.0f, 127.0f));
  const int q5 = int(clamp(rint(f5 * inv_scale), -127.0f, 127.0f));
  const int q6 = int(clamp(rint(f6 * inv_scale), -127.0f, 127.0f));
  const int q7 = int(clamp(rint(f7 * inv_scale), -127.0f, 127.0f));

  device char4* qr4 = reinterpret_cast<device char4*>(dst);
  if (LAYOUT == 2) {
    qr4[0] = char4(q0, q2, q4, q6);
    qr4[1] = char4(q1, q3, q5, q7);
  } else {
    qr4[0] = char4(q0, q1, q2, q3);
    qr4[1] = char4(q4, q5, q6, q7);
  }

  int gsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
  gsum += simd_shuffle_xor(gsum, 1);
  gsum += simd_shuffle_xor(gsum, 2);
  gsum += simd_shuffle_xor(gsum, 4);
  if (lane8 == 0) {
    ra[meta_idx] = short(gsum);
  }
}

// ACT_MODE 0: one scale per row. ACT_MODE 1: one scale per group of 64.
// LAYOUT 0: natural Qa, row-major [M, G] Ra/Sa.
// LAYOUT 1: natural Qa, group-major [G, M] Ra/Sa (Q8 Stage A).
// LAYOUT 2: v8-permuted Qa, group-major [G, M] Ra/Sa (Q4-Q6 Stage A).
template <typename T, int ACT_MODE, int LAYOUT>
[[kernel]] void oq_a8_quantize(
    const device T* x [[buffer(0)]],
    device int8_t* qa [[buffer(1)]],
    device float* sa [[buffer(2)]],
    device short* ra [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant int& M [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int groups = K / kGroupSize;
  const int sub = int(simd_lid >> 3);
  const int lane8 = int(simd_lid & 7);

  if (ACT_MODE == 1) {
    const int g = int(tgid.x) * 16 + int(simd_gid) * 4 + sub;
    const int row = int(tgid.y);
    if (g >= groups) {
      return;
    }
    const size_t elem_off = size_t(row) * size_t(K) + size_t(g) * kGroupSize +
        size_t(lane8) * 8;
    const device vec<T, 4>* xr4 =
        reinterpret_cast<const device vec<T, 4>*>(x + elem_off);
    const vec<T, 4> a0 = xr4[0];
    const vec<T, 4> a1 = xr4[1];
    const float f0 = float(a0[0]);
    const float f1 = float(a0[1]);
    const float f2 = float(a0[2]);
    const float f3 = float(a0[3]);
    const float f4 = float(a1[0]);
    const float f5 = float(a1[1]);
    const float f6 = float(a1[2]);
    const float f7 = float(a1[3]);

    float amax = max(
        max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3))),
        max(max(abs(f4), abs(f5)), max(abs(f6), abs(f7))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    const float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const size_t meta_idx = LAYOUT == 0
        ? size_t(row) * size_t(groups) + size_t(g)
        : size_t(g) * size_t(M) + size_t(row);
    if (lane8 == 0) {
      sa[meta_idx] = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    }
    oq_a8_store_group<T, LAYOUT>(
        f0, f1, f2, f3, f4, f5, f6, f7, inv_scale, qa + elem_off, lane8, ra,
        meta_idx);
    return;
  }

  const int row = int(tgid.x);
  const int sg_sub = int(simd_gid) * 4 + sub;
  const device T* xr = x + size_t(row) * size_t(K);
  device int8_t* qr = qa + size_t(row) * size_t(K);

  threadgroup float partial_amax[kQuantSimdgroups];
  float amax = 0.0f;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

  if (groups <= 32) {
    if (sg_sub < groups) {
      const size_t off = size_t(sg_sub) * kGroupSize + size_t(lane8) * 8;
      const device vec<T, 4>* xr4 =
          reinterpret_cast<const device vec<T, 4>*>(xr + off);
      const vec<T, 4> a0 = xr4[0];
      const vec<T, 4> a1 = xr4[1];
      f0 = float(a0[0]);
      f1 = float(a0[1]);
      f2 = float(a0[2]);
      f3 = float(a0[3]);
      f4 = float(a1[0]);
      f5 = float(a1[1]);
      f6 = float(a1[2]);
      f7 = float(a1[3]);
      amax = max(
          max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3))),
          max(max(abs(f4), abs(f5)), max(abs(f6), abs(f7))));
    }
  } else {
    for (int g = sg_sub; g < groups; g += 32) {
      const size_t off = size_t(g) * kGroupSize + size_t(lane8) * 8;
      const device vec<T, 4>* xr4 =
          reinterpret_cast<const device vec<T, 4>*>(xr + off);
      const vec<T, 4> a0 = xr4[0];
      const vec<T, 4> a1 = xr4[1];
      const float m0 = max(
          max(abs(float(a0[0])), abs(float(a0[1]))),
          max(abs(float(a0[2])), abs(float(a0[3]))));
      const float m1 = max(
          max(abs(float(a1[0])), abs(float(a1[1]))),
          max(abs(float(a1[2])), abs(float(a1[3]))));
      amax = max(amax, max(m0, m1));
    }
  }

  amax = simd_max(amax);
  if (simd_lid == 0) {
    partial_amax[simd_gid] = amax;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float row_amax = 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < kQuantSimdgroups; ++i) {
    row_amax = max(row_amax, partial_amax[i]);
  }
  const float row_inv_scale = row_amax > 0.0f ? (127.0f / row_amax) : 0.0f;
  if (simd_gid == 0 && simd_lid == 0) {
    sa[row] = row_amax > 0.0f ? (row_amax / 127.0f) : 0.0f;
  }

  if (groups <= 32) {
    if (sg_sub < groups) {
      const size_t off = size_t(sg_sub) * kGroupSize + size_t(lane8) * 8;
      const size_t meta_idx = LAYOUT == 0
          ? size_t(row) * size_t(groups) + size_t(sg_sub)
          : size_t(sg_sub) * size_t(M) + size_t(row);
      oq_a8_store_group<T, LAYOUT>(
          f0, f1, f2, f3, f4, f5, f6, f7, row_inv_scale, qr + off, lane8, ra,
          meta_idx);
    }
  } else {
    for (int g = sg_sub; g < groups; g += 32) {
      const size_t off = size_t(g) * kGroupSize + size_t(lane8) * 8;
      const device vec<T, 4>* xr4 =
          reinterpret_cast<const device vec<T, 4>*>(xr + off);
      const vec<T, 4> a0 = xr4[0];
      const vec<T, 4> a1 = xr4[1];
      const size_t meta_idx = LAYOUT == 0
          ? size_t(row) * size_t(groups) + size_t(g)
          : size_t(g) * size_t(M) + size_t(row);
      oq_a8_store_group<T, LAYOUT>(
          float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3]),
          float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3]),
          row_inv_scale, qr + off, lane8, ra, meta_idx);
    }
  }
}

#define instantiate_oq_a8_quantize(type, act_mode, layout)                    \
  instantiate_kernel(                                                         \
      "oq_a8_quantize_" #type "_am" #act_mode "_l" #layout,                   \
      oq_a8_quantize,                                                         \
      type,                                                                   \
      act_mode,                                                               \
      layout)

#define instantiate_oq_a8_quantize_layouts(type, act_mode)                    \
  instantiate_oq_a8_quantize(type, act_mode, 0);                              \
  instantiate_oq_a8_quantize(type, act_mode, 1);                              \
  instantiate_oq_a8_quantize(type, act_mode, 2)

instantiate_oq_a8_quantize_layouts(float16_t, 0);
instantiate_oq_a8_quantize_layouts(float16_t, 1);
instantiate_oq_a8_quantize_layouts(bfloat16_t, 0);
instantiate_oq_a8_quantize_layouts(bfloat16_t, 1);

// Weight-decode reference kernel.
//
// Test-only: it writes unpacked INT8 to device memory, which is exactly what
// the production path must never do, so the bit-exactness tests have something
// to compare against MLX's dequantize. The GEMM never calls it.
template <int BITS>
[[kernel]] void oq_a8_decode_weights(
    const device uint32_t* w [[buffer(0)]],
    device int8_t* out [[buffer(1)]],
    const constant int& K [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int group = int(gid.x);
  const int row = int(gid.y);
  const int groups = K / kGroupSize;
  if (group >= groups) {
    return;
  }

  const device uint32_t* words =
      w + (size_t(row) * size_t(groups) + size_t(group)) * oq_group_words(BITS);

  int8_t codes[kGroupSize];
  oq_decode_group<BITS>(words, codes);

  device int8_t* dst = out + size_t(row) * size_t(K) + size_t(group) * kGroupSize;
#pragma clang loop unroll(full)
  for (int i = 0; i < kGroupSize; ++i) {
    dst[i] = codes[i];
  }
}

#define instantiate_oq_a8_decode_weights(bits)                                \
  instantiate_kernel(                                                         \
      "oq_a8_decode_weights_q" #bits, oq_a8_decode_weights, bits)

instantiate_oq_a8_decode_weights(4);
instantiate_oq_a8_decode_weights(5);
instantiate_oq_a8_decode_weights(6);
instantiate_oq_a8_decode_weights(8);
