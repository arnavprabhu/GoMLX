# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA kernel compilation, verification, and scalar helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import mlx.core as mx

THIRD_PARTY_DIR = Path(__file__).resolve().parents[1] / "third_party"

CUDA_SCALAR_HEADER = """
__device__ inline float to_float(float x) { return x; }
__device__ inline float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ inline float to_float(__half x) { return __half2float(x); }
__device__ inline void from_float(float x, float* out) { *out = x; }
__device__ inline void from_float(float x, __nv_bfloat16* out) {
  *out = __float2bfloat16(x);
}
__device__ inline void from_float(float x, __half* out) { *out = __float2half(x); }
template <typename T> __device__ inline float rounded(float x, const T* like) {
  T value;
  from_float(x, &value);
  return to_float(value);
}
"""

CUDA_FUNCTORS_HEADER = """
#include "mlx/backend/cuda/device/binary_ops.cuh"
#include "mlx/backend/cuda/device/unary_ops.cuh"
#include <cuda_bf16.h>
"""

_DEPTHWISE_CONV_SOURCE = """
  const size_t elem = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t rows = x_shape[1] - (TAPS - 1) * DILATION;
  const size_t channels = x_shape[2];
  if (elem >= rows * channels) return;
  const size_t t = elem / channels;
  const size_t c = elem % channels;
  float acc = __fmul_rn(to_float(x[t * channels + c]), w[c * TAPS]);
  for (int i = 1; i < TAPS; ++i) {
    const float tap = to_float(x[(t + size_t(i) * DILATION) * channels + c]);
    acc = __fadd_rn(acc, __fmul_rn(tap, w[c * TAPS + i]));
  }
  from_float(acc, y + elem);
"""

_DEPTHWISE_CONV_KERNELS: dict[tuple[str, mx.Dtype], object] = {}


def cuda_available() -> bool:
    """Whether MLX's CUDA backend is present and available."""
    cuda = getattr(mx, "cuda", None)
    return cuda is not None and bool(cuda.is_available())


def third_party_text(project: str, *parts: str) -> str:
    """Read a borrowed kernel source file under ``third_party/<project>``."""
    return THIRD_PARTY_DIR.joinpath(project, *parts).read_text()


def cached_kernel(
    cache: dict,
    key,
    *,
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
    **kwargs,
):
    """Compile and cache one ``mx.fast.cuda_kernel`` instance."""
    cache_key = (key, source)
    kernel = cache.get(cache_key)
    if kernel is None:
        kernel = cache[cache_key] = mx.fast.cuda_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            source=source,
            **kwargs,
        )
    return kernel


def rel_l2_error(got: mx.array, want: mx.array) -> float:
    """Relative L2 error between ``got`` and ``want`` in float32."""
    a, b = got.astype(mx.float32), want.astype(mx.float32)
    return (mx.linalg.norm(a - b) / mx.maximum(mx.linalg.norm(b), 1e-30)).item()


def arrays_close(
    got: mx.array,
    want: mx.array,
    what: str,
    log: logging.Logger,
    *,
    max_differ_fraction: float | None = 0.02,
    f32_limit: float = 1e-5,
    low_prec_limit: float = 1e-3,
) -> bool:
    """Check whether a kernel result matches its plain-ops reference."""
    error = rel_l2_error(got, want)
    limit = f32_limit if want.dtype == mx.float32 else low_prec_limit
    if max_differ_fraction is None:
        if error <= limit:
            return True
        log.warning(
            "%s differs from its reference (relative error %.2e); using the reference",
            what,
            error,
        )
        return False
    differ = (got != want).astype(mx.float32).mean().item()
    if error <= limit and (want.dtype == mx.float32 or differ <= max_differ_fraction):
        return True
    log.warning(
        "%s kernel differs from its reference (relative error %.2e, %.1f%% of "
        "values); using the reference",
        what,
        error,
        100 * differ,
    )
    return False


def run_depthwise_conv_kernel(
    prefix: str, x: mx.array, taps: mx.array, dilation: int = 1
) -> mx.array:
    """Run the shared causal depthwise conv CUDA kernel."""
    dtype_tag = str(x.dtype).rsplit(".", 1)[-1]
    kernel = cached_kernel(
        _DEPTHWISE_CONV_KERNELS,
        (prefix, x.dtype),
        name=f"{prefix}_depthwise_conv_{dtype_tag}",
        input_names=["x", "w"],
        output_names=["y"],
        source=_DEPTHWISE_CONV_SOURCE,
        header=CUDA_SCALAR_HEADER,
    )
    rows = x.shape[1] - (taps.shape[1] - 1) * dilation
    channels = x.shape[2]
    threads = -(-rows * channels // 256) * 256
    return kernel(
        inputs=[x, taps],
        template=[("TAPS", taps.shape[1]), ("DILATION", dilation)],
        grid=(threads, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, channels)],
        output_dtypes=[x.dtype],
    )[0]
