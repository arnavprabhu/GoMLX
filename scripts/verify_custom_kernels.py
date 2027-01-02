#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify built native custom kernels, NAX Metal library, and sdpa_decode dispatch."""

from __future__ import annotations

import argparse
import ast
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
FORMAL_LIVE_CONFORMANCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "formal"
    / "test_formal_live_conformance.py"
)
_NAX_AVAILABILITY_GUARDS = frozenset(
    {
        "sym_int_nax_available",
        "oq_a8_available",
        "is_nax_available",
    }
)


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


def _decorator_has_mark(decorator: ast.expr, mark_name: str) -> bool:
    for sub in ast.walk(decorator):
        if isinstance(sub, ast.Attribute) and sub.attr == mark_name:
            return True
        if isinstance(sub, ast.Name) and sub.id == mark_name:
            return True
    return False


def _expr_references_names(expr: ast.expr, names: frozenset[str]) -> bool:
    return any(
        (isinstance(sub, ast.Attribute) and sub.attr in names)
        or (isinstance(sub, ast.Name) and sub.id in names)
        for sub in ast.walk(expr)
    )


def _call_name(call_node: ast.Call) -> str | None:
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _function_is_nax_gated(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call) and _call_name(decorator) == "skipif":
            if decorator.args and _expr_references_names(
                decorator.args[0], _NAX_AVAILABILITY_GUARDS
            ):
                return True
            for kw in decorator.keywords:
                if kw.arg == "condition" and _expr_references_names(
                    kw.value, _NAX_AVAILABILITY_GUARDS
                ):
                    return True
    for sub in ast.walk(node):
        if isinstance(sub, ast.If) and _expr_references_names(
            sub.test, _NAX_AVAILABILITY_GUARDS
        ):
            for body_node in ast.walk(ast.Module(body=sub.body, type_ignores=[])):
                if isinstance(body_node, ast.Call) and _call_name(body_node) == "skip":
                    return True
    return False


def discover_native_formal_live_tests(
    live_test_path: Path = FORMAL_LIVE_CONFORMANCE_PATH,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """Discover all @pytest.mark.native_kernel formal live tests and NAX-gated subset."""
    if not live_test_path.is_file():
        raise SystemExit(f"formal live conformance file missing: {live_test_path}")
    tree = ast.parse(live_test_path.read_text(encoding="utf-8"))
    discovered: list[str] = []
    nax_gated: set[str] = set()
    for node in tree.body:
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) or not node.name.startswith("test_"):
            continue
        if not any(
            _decorator_has_mark(dec, "native_kernel") for dec in node.decorator_list
        ):
            continue
        if any(
            _decorator_has_mark(dec, "slow") or _decorator_has_mark(dec, "integration")
            for dec in node.decorator_list
        ):
            continue
        discovered.append(node.name)
        if _function_is_nax_gated(node):
            nax_gated.add(node.name)
    if not discovered:
        raise SystemExit(
            f"no @pytest.mark.native_kernel tests discovered in {live_test_path}"
        )
    return tuple(discovered), frozenset(nax_gated)


def _testcase_status(testcase: ET.Element) -> str:
    if testcase.find("failure") is not None:
        return "failed"
    if testcase.find("error") is not None:
        return "error"
    if testcase.find("skipped") is not None:
        return "skipped"
    return "passed"


def _parse_junit_statuses(junit_path: Path) -> dict[str, str]:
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
    return statuses


def _check_formal_live_junit_statuses(
    statuses: dict[str, str],
    *,
    nax_available: bool,
    live_test_path: Path = FORMAL_LIVE_CONFORMANCE_PATH,
) -> list[str]:
    formal_tests, nax_gated = discover_native_formal_live_tests(live_test_path)
    failures: list[str] = []
    for test_name in formal_tests:
        matching = [
            status
            for name, status in statuses.items()
            if name == test_name or name.startswith(f"{test_name}[")
        ]
        if not matching:
            failures.append(f"{test_name}=missing")
            continue
        if test_name in nax_gated:
            if nax_available:
                bad = [s for s in matching if s != "passed"]
                if bad:
                    failures.append(
                        f"{test_name}={bad[0]} "
                        "(expected passed with M5 NAX available)"
                    )
                else:
                    print(
                        f"native_formal: {test_name}=passed "
                        "(sym_int_nax_available=True)"
                    )
            else:
                bad = [s for s in matching if s not in ("skipped", "passed")]
                if bad:
                    failures.append(f"{test_name}={bad[0]}")
                elif all(s == "skipped" for s in matching):
                    print(
                        f"native_formal: {test_name}=skipped "
                        "(hardware skip: sym_int_nax_available=False on non-M5 runner)"
                    )
                else:
                    print(
                        f"native_formal: {test_name}=passed "
                        "(sym_int_nax_available=False)"
                    )
        else:
            bad = [s for s in matching if s != "passed"]
            if bad:
                failures.append(f"{test_name}={bad[0]}")
            else:
                print(f"native_formal: {test_name}=passed")
    return failures


def verify_native_formal_live_junit(
    junit_path: Path,
    *,
    live_test_path: Path = FORMAL_LIVE_CONFORMANCE_PATH,
) -> dict[str, str]:
    """Verify every @pytest.mark.native_kernel formal live test ran in JUnit XML."""
    statuses = _parse_junit_statuses(junit_path)
    from omlx.custom_kernels.quant_matmul import fast as quant_matmul_fast

    nax_available = bool(quant_matmul_fast.sym_int_nax_available())
    failures = _check_formal_live_junit_statuses(
        statuses, nax_available=nax_available, live_test_path=live_test_path
    )
    if failures:
        raise SystemExit(
            "native kernel formal live test verification failed: " + ", ".join(failures)
        )
    return statuses


def verify_native_property_junit(
    junit_path: Path,
    *,
    live_test_path: Path = FORMAL_LIVE_CONFORMANCE_PATH,
) -> dict[str, str]:
    """Verify native-kernel property and formal live tests ran without silent skips in JUnit XML."""
    statuses = _parse_junit_statuses(junit_path)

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

    failures.extend(
        _check_formal_live_junit_statuses(
            statuses, nax_available=nax_available, live_test_path=live_test_path
        )
    )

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
