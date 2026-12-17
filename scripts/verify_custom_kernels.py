#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify built native custom kernels, NAX Metal library, and sdpa_decode dispatch."""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

NAX_METALLIB_NAME = "omlx_quant_matmul_kernels_nax.metallib"
SDPA_DECODE_MAX_ABS_TOL = 5e-3
REQUIRED_SYM_INT_PROPERTY_TESTS = (
    "test_sym_fwht_involution_and_sym_block_linear_row_exactness",
    "test_sym_switch_linear_rmsnorm_and_hessian_monotonicity",
)
NAX_PROPERTY_TEST = "test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties"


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


def _testcase_status(testcase: ET.Element) -> str:
    if testcase.find("failure") is not None:
        return "failed"
    if testcase.find("error") is not None:
        return "error"
    if testcase.find("skipped") is not None:
        return "skipped"
    return "passed"


def verify_native_property_junit(junit_path: Path) -> dict[str, str]:
    """Verify native-kernel property tests ran without silent skips in JUnit XML."""
    if not junit_path.is_file():
        raise SystemExit(f"native property JUnit report missing: {junit_path}")
    try:
        root = ET.parse(junit_path).getroot()
    except ET.ParseError as exc:
        raise SystemExit(
            f"invalid native property JUnit XML at {junit_path}: {exc}"
        ) from exc

    statuses: dict[str, str] = {}
    for tc in root.iter("testcase"):
        name = tc.attrib.get("name")
        if name:
            statuses[name] = _testcase_status(tc)

    failures: list[str] = []
    for test_name in REQUIRED_SYM_INT_PROPERTY_TESTS:
        status = statuses.get(test_name)
        if status != "passed":
            failures.append(f"{test_name}={status or 'missing'}")
        else:
            print(f"native_property: {test_name}=passed")

    from omlx.custom_kernels.quant_matmul import fast as quant_matmul_fast

    nax_available = bool(quant_matmul_fast.sym_int_nax_available())
    nax_status = statuses.get(NAX_PROPERTY_TEST)
    if nax_status is None:
        failures.append(f"{NAX_PROPERTY_TEST}=missing")
    elif nax_available:
        if nax_status != "passed":
            failures.append(
                f"{NAX_PROPERTY_TEST}={nax_status} "
                "(expected passed with M5 NAX available)"
            )
        else:
            print(
                f"native_property: {NAX_PROPERTY_TEST}=passed "
                "(sym_int_nax_available=True)"
            )
    elif nax_status == "skipped":
        print(
            f"native_property: {NAX_PROPERTY_TEST}=skipped "
            "(hardware skip: sym_int_nax_available=False on non-M5 runner)"
        )
    elif nax_status == "passed":
        print(
            f"native_property: {NAX_PROPERTY_TEST}=passed "
            "(sym_int_nax_available=False)"
        )
    else:
        failures.append(f"{NAX_PROPERTY_TEST}={nax_status}")

    if failures:
        raise SystemExit(
            "native kernel property test verification failed: " + ", ".join(failures)
        )
    return statuses


def main(argv: list[str] | None = None) -> None:
    """Run all native custom kernel verification checks."""
    parser = argparse.ArgumentParser(
        description="Verify native custom kernels or native property JUnit results."
    )
    parser.add_argument(
        "--property-junit",
        type=Path,
        default=None,
        help="Path to pytest JUnit XML report for native_kernel property tests.",
    )
    args = parser.parse_args(argv)
    if args.property_junit is not None:
        verify_native_property_junit(args.property_junit)
        return
    verify_native_packages()
    verify_nax_metallib()
    verify_sdpa_decode()


if __name__ == "__main__":
    main()
