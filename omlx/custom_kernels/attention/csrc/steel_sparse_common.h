// SPDX-License-Identifier: Apache-2.0
// Copyright © 2026 OpenAI

#pragma once

#include "mlx/backend/metal/kernels/steel/attn/attn.h"

namespace omlx {
namespace steel {

struct SparseMaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::max(x, y);
  }
};

struct SparseSumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x + y;
  }
};

struct SparseMulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x * y;
  }
};

template <bool UseFastExp2 = true>
struct SparseExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return fast::exp2(x - y);
  }
};

template <>
struct SparseExpSubOp<false> {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::exp(x - y);
  }
};

struct SparseDivOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x / y;
  }
};

template <typename StileT>
METAL_FUNC void mask_invalid_keys(
    thread StileT& Stile,
    const threadgroup int* selected,
    short sn) {
  using selem_t = typename StileT::elem_type;
  // Early or sparse rows can have entire leading tiles with no valid keys.
  // True -INFINITY makes those tiles contribute exp(-inf - finite_max) == 0;
  // finite_min would incorrectly add one to the softmax denominator when
  // max_score starts at finite_min.
  constexpr auto neg_inf = selem_t(-INFINITY);

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < StileT::kTileRows; ++i) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < StileT::kTileCols; ++j) {
      const short col_pos = sn + j * StileT::kFragCols;
      STEEL_PRAGMA_UNROLL
      for (short jj = 0; jj < StileT::MMAFrag_t::kElemCols; ++jj) {
        if (selected[col_pos + jj] < 0) {
          Stile.frag_at(i, j)[jj] = neg_inf;
        }
      }
    }
  }
}

} // namespace steel
} // namespace omlx
