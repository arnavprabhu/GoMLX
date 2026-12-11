#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify built native custom kernels, NAX Metal library, and sdpa_decode dispatch."""

from __future__ import annotations

import math
from pathlib import Path

NAX_METALLIB_NAME = "omlx_quant_matmul_kernels_nax.metallib"
SDPA_DECODE_MAX_ABS_TOL = 5e-3


def verify_native_packages() -> None:
    """Assert every native custom kernel package is available."""
    from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES, native_kernel_status

    status = native_kernel_status()
    failed: list[str] = []
    for pkg in NATIVE_KERNEL_PACKAGES:
        report = status.get(pkg)
        ok = bool(report and report.get("available"))
        err = report.get("import_error") if report else "missing from status"
        print(f"{pkg}: native_available={ok} import_error={err}")
        if not ok:
            failed.append(pkg)
    if failed:
        raise SystemExit(f"native kernels missing or unavailable: {failed}")


def verify_nax_metallib() -> Path:
    """Assert the compiled NAX Metal library exists and is non-empty."""
    from omlx.custom_kernels import quant_matmul

    pkg_file = getattr(quant_matmul, "__file__", None)
    if not pkg_file:
        raise SystemExit("omlx.custom_kernels.quant_matmul has no __file__ path")
    nax_path = Path(pkg_file).resolve().parent / NAX_METALLIB_NAME
    if not nax_path.is_file() or nax_path.stat().st_size == 0:
        raise SystemExit(f"NAX Metal library missing or empty: {nax_path}")
    print(f"nax_metallib: {nax_path} ({nax_path.stat().st_size} bytes)")
    return nax_path


def verify_sdpa_decode() -> float:
    """Exercise sdpa_decode runtime dispatch and check numerical accuracy."""
    import mlx.core as mx

    from omlx.custom_kernels.attention import fast as attention_fast

    ext = getattr(attention_fast, "_ext", None)
    if ext is None:
        raise SystemExit("attention native extension is not loaded")

    mx.random.seed(3142)
    q = mx.random.normal((1, 4, 1, 64)).astype(mx.float16)
    k = mx.random.normal((1, 2, 128, 64)).astype(mx.float16)
    v = mx.random.normal((1, 2, 128, 64)).astype(mx.float16)
    if not ext.sdpa_decode_supported(q, k, v):
        raise SystemExit("sdpa_decode rejected the smoke shape")

    scale = 64**-0.5
    out = attention_fast.sdpa_decode(q, k, v, scale)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    mx.eval(out, ref)
    error = float(
        mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
    )
    print(f"sdpa_decode: shape={out.shape} max_abs={error}")
    if math.isnan(error) or error >= SDPA_DECODE_MAX_ABS_TOL:
        raise SystemExit(f"sdpa_decode mismatch: max_abs={error}")
    return error


def main() -> None:
    """Run all native custom kernel verification checks."""
    verify_native_packages()
    verify_nax_metallib()
    verify_sdpa_decode()


if __name__ == "__main__":
    main()
