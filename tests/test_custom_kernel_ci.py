# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared custom-kernel verification script and CI workflow."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = REPO_ROOT / "tests"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
BUILD_WHEELS_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "build-wheels.yml"
VERIFY_SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_custom_kernels.py"
MAKEFILE_PATH = REPO_ROOT / "Makefile"
PROPERTY_KERNEL_TESTS_PATH = (
    TESTS_ROOT / "property" / "test_prop_quantization_and_kernels.py"
)

EXPECTED_KERNEL_PACKAGES = (
    "attention",
    "lowbit",
    "oqh",
    "quant_matmul",
    "sparse_index",
)

NATIVE_KERNEL_MARKER_EXPR = '-m "native_kernel and not slow and not integration"'
XDIST_GPU_SERIAL_FLAGS = "-n 3 --dist loadgroup --no-loadscope-reorder"

_NON_NAX_NATIVE_GUARD_RE = re.compile(
    r"(has_symbol|is_native_available|has_native|NATIVE_AVAILABLE|sym_int_available|"
    r"sparse_prefill_available|STAGING_AVAILABLE|_native_available|"
    r"_native_indexer_available|_MASK_FOLD_AVAILABLE|_MMA_SCORE_AVAILABLE|"
    r"indexing\.available|pair_eligible|apply_muse_glimmer_q4_prefill_patch|"
    r"omlx\.custom_kernels|native extension|native kernel|native build|"
    r"oQh kernels|native t5|native DSpark|native Qwen4|native MoE staging|"
    r"native sparse|native fa256|GLM.*native|quant_matmul extension|"
    r"lowbit native|sym_int native|requires the native extension|"
    r"sparse_index kernels)",
    re.IGNORECASE,
)

_HARDWARE_ONLY_GUARD_RE = re.compile(
    r"(?:not\s+[^,\)]*(?:is_nax_available|_nax_available|nax_enabled|"
    r"nax_indexer_available|nax_sparse_mla_available|sym_int_nax_available|"
    r"_on_nax|_a8_ready|_nax_weighted_sum_ready|_nax_qmm_ready|"
    r"oq_a8_available|ane_available|_kernel_defective_here)|"
    r"OMLX_TEST_K2_ANE|needs_nax|_needs_nax|"
    r"tensor[- ]unit|M5\s*\(NAX\)|M5\s+NAX|NAX\s+GPU|NAX\s+kernel|"
    r"NAX\s+hosts|split-K\s+decode\s+needs\s+NAX|"
    r"requires\s+(?:local\s+)?ANE|Live\s+ANE|oQ\s+A8\s+NAX|bundled\s+NAX)",
    re.IGNORECASE,
)


def _node_has_native_kernel_mark(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == "native_kernel":
            return True
    return False


def _expr_is_non_nax_native_guard(text: str) -> bool:
    if not _NON_NAX_NATIVE_GUARD_RE.search(text):
        return False
    # `is_nax_available() or not fast.is_native_available()` targets non-NAX GPUs.
    if re.search(r"\bnon-NAX\b", text, re.IGNORECASE):
        return True
    return not _HARDWARE_ONLY_GUARD_RE.search(text)


def _expr_is_hardware_only_guard(text: str) -> bool:
    if re.search(r"\bnon-NAX\b", text, re.IGNORECASE):
        return False
    return bool(_HARDWARE_ONLY_GUARD_RE.search(text))


def _decorator_list_has_hardware_guard(
    decorators: list[ast.expr], skip_vars: dict[str, str]
) -> bool:
    for dec in decorators:
        dec_s = ast.unparse(dec)
        resolved = skip_vars.get(dec_s, dec_s)
        if _expr_is_hardware_only_guard(resolved):
            return True
    return False


def _decorator_list_has_native_mark(decorators: list[ast.expr]) -> bool:
    return any(_node_has_native_kernel_mark(dec) for dec in decorators)


def _find_unmarked_non_nax_native_guards(source: str, label: str) -> list[str]:
    """Return descriptions of non-NAX native skip guards outside native_kernel scope."""
    tree = ast.parse(source, filename=label)

    parent: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    skip_vars: dict[str, str] = {}
    module_marked = False
    module_hardware_only = False
    module_non_nax_guard = False

    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            continue
        value_s = ast.unparse(stmt.value)
        for target in stmt.targets:
            if not isinstance(target, ast.Name):
                continue
            if target.id == "pytestmark":
                if _node_has_native_kernel_mark(stmt.value):
                    module_marked = True
                if _expr_is_hardware_only_guard(value_s):
                    module_hardware_only = True
                if _expr_is_non_nax_native_guard(value_s):
                    module_non_nax_guard = True
            elif "skipif" in value_s:
                skip_vars[target.id] = value_s

    if module_marked or module_hardware_only:
        return []

    violations: list[str] = []
    if module_non_nax_guard:
        violations.append(f"{label}: module pytestmark skips on native extension")

    # Collect top-level functions and methods.
    functions: dict[
        str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, list[ast.expr]]
    ] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[stmt.name] = (stmt, [])
        elif isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions[f"{stmt.name}.{item.name}"] = (item, stmt.decorator_list)

    # Find helper functions and fixtures that contain direct non-NAX native skips.
    helper_guards: dict[str, list[int]] = {}
    fixture_native_param_marked: set[str] = set()

    for _qual, (fn, cls_decs) in functions.items():
        if fn.name.startswith("test_"):
            continue
        is_fixture = any("fixture" in ast.unparse(d) for d in fn.decorator_list)
        if is_fixture:
            for dec in fn.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "params" and _node_has_native_kernel_mark(
                            kw.value
                        ):
                            fixture_native_param_marked.add(fn.name)
        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Call):
                continue
            if ast.unparse(sub.func) not in ("pytest.skip", "skip"):
                continue
            cond = ""
            cur: ast.AST = sub
            while cur in parent:
                cur = parent[cur]
                if isinstance(cur, ast.If):
                    cond = ast.unparse(cur.test)
                    break
                if cur is fn:
                    break
            guard_text = f"{cond} {ast.unparse(sub)}"
            if _expr_is_non_nax_native_guard(
                guard_text
            ) and not _decorator_list_has_hardware_guard(
                [*cls_decs, *fn.decorator_list], skip_vars
            ):
                helper_guards.setdefault(fn.name, []).append(sub.lineno)

    for qual, (fn, cls_decs) in functions.items():
        if not fn.name.startswith("test_"):
            continue
        all_decs = [*cls_decs, *fn.decorator_list]
        if _decorator_list_has_native_mark(all_decs):
            continue
        if _decorator_list_has_hardware_guard(all_decs, skip_vars):
            continue

        # 1. Check skipif decorators on function or enclosing class.
        for dec in all_decs:
            dec_s = ast.unparse(dec)
            resolved = skip_vars.get(dec_s, dec_s)
            if "skipif" in resolved and _expr_is_non_nax_native_guard(resolved):
                violations.append(
                    f"{label}:{fn.lineno} {qual} has unmarked native skipif"
                )
                break

        # 2. Check pytest.param(..., marks=...) inside parametrize decorators.
        for dec in all_decs:
            for sub in ast.walk(dec):
                if (
                    isinstance(sub, ast.Call)
                    and ast.unparse(sub.func) == "pytest.param"
                ):
                    for kw in sub.keywords:
                        if kw.arg != "marks":
                            continue
                        marks_s = ast.unparse(kw.value)
                        resolved = marks_s
                        for var_name, var_val in skip_vars.items():
                            if re.search(rf"\b{re.escape(var_name)}\b", resolved):
                                resolved = f"{resolved} {var_val}"
                        if _expr_is_non_nax_native_guard(
                            resolved
                        ) and not _node_has_native_kernel_mark(kw.value):
                            violations.append(
                                f"{label}:{sub.lineno} {qual} has unmarked native pytest.param"
                            )

        # 3. Check direct pytest.skip calls inside the test body.
        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Call):
                continue
            call_fn = ast.unparse(sub.func)
            if call_fn in ("pytest.skip", "skip"):
                cond = ""
                cur = sub
                while cur in parent:
                    cur = parent[cur]
                    if isinstance(cur, ast.If):
                        cond = ast.unparse(cur.test)
                        break
                    if cur is fn:
                        break
                guard_text = f"{cond} {ast.unparse(sub)}"
                if _expr_is_non_nax_native_guard(guard_text):
                    violations.append(
                        f"{label}:{sub.lineno} {qual} has unmarked native pytest.skip"
                    )
                    break
            elif isinstance(sub.func, ast.Name) and sub.func.id in helper_guards:
                violations.append(
                    f"{label}:{sub.lineno} {qual} calls native-guarded helper {sub.func.id}"
                )
                break

        # 4. Check fixtures with native skip guards unless native param is marked.
        arg_names = {a.arg for a in fn.args.args}
        for fix_name in arg_names & helper_guards.keys():
            if fix_name not in fixture_native_param_marked:
                violations.append(
                    f"{label}:{fn.lineno} {qual} uses native-guarded fixture {fix_name}"
                )

    return violations


def _load_verify_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "verify_custom_kernels_under_test", VERIFY_SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeScalar:
    def __init__(self, value: float) -> None:
        self._value = value

    def item(self) -> float:
        return self._value


class _FakeArray:
    def __init__(self, value: float, shape: tuple[int, ...] = (1, 4, 1, 64)) -> None:
        self.value = value
        self.shape = shape

    def astype(self, _dtype: object) -> _FakeArray:
        return self

    def __sub__(self, other: _FakeArray) -> _FakeArray:
        return _FakeArray(self.value - other.value, self.shape)


def _install_fake_mlx(
    monkeypatch: pytest.MonkeyPatch,
    *,
    supported: bool = True,
    out_value: float = 1.0,
    ref_value: float = 1.0,
    has_ext: bool = True,
) -> None:
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.__dict__.update(
        {
            "float16": "float16",
            "float32": "float32",
            "random": types.SimpleNamespace(
                seed=lambda _s: None,
                normal=lambda shape: _FakeArray(0.0, shape),
            ),
            "fast": types.SimpleNamespace(
                scaled_dot_product_attention=lambda _q, _k, _v, scale: _FakeArray(
                    ref_value
                ),
            ),
            "eval": lambda *_args: None,
            "abs": lambda arr: _FakeArray(abs(arr.value), arr.shape),
            "max": lambda arr: _FakeScalar(arr.value),
        }
    )

    fake_mlx = types.ModuleType("mlx")
    fake_mlx.__dict__["core"] = fake_mx

    ext = (
        types.SimpleNamespace(sdpa_decode_supported=lambda _q, _k, _v: supported)
        if has_ext
        else None
    )
    fake_attention_fast = types.ModuleType("omlx.custom_kernels.attention.fast")
    fake_attention_fast.__dict__.update(
        {
            "_ext": ext,
            "sdpa_decode": lambda _q, _k, _v, _scale: _FakeArray(out_value),
        }
    )
    fake_attention = types.ModuleType("omlx.custom_kernels.attention")
    fake_attention.__dict__["fast"] = fake_attention_fast

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "omlx.custom_kernels.attention", fake_attention)
    monkeypatch.setitem(
        sys.modules, "omlx.custom_kernels.attention.fast", fake_attention_fast
    )


def _install_fake_custom_kernels(
    monkeypatch: pytest.MonkeyPatch,
    status: dict[str, dict[str, object]],
    quant_init_path: Path | None = None,
) -> None:
    fake_ck = types.ModuleType("omlx.custom_kernels")
    fake_ck.__dict__.update(
        {
            "NATIVE_KERNEL_PACKAGES": EXPECTED_KERNEL_PACKAGES,
            "native_kernel_status": lambda: status,
        }
    )
    monkeypatch.setitem(sys.modules, "omlx.custom_kernels", fake_ck)

    if quant_init_path is not None:
        fake_qm = types.ModuleType("omlx.custom_kernels.quant_matmul")
        fake_qm.__file__ = str(quant_init_path)
        fake_ck.__dict__["quant_matmul"] = fake_qm
        monkeypatch.setitem(sys.modules, "omlx.custom_kernels.quant_matmul", fake_qm)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_temp_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")
    (repo / "README.md").write_text("initial\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial")
    base_sha = _git(repo, "rev-parse", "HEAD")
    return repo, base_sha


def _run_change_detector_outputs(
    repo: Path,
    *,
    event_name: str,
    pr_base_sha: str = "",
    push_before_sha: str = "",
) -> dict[str, str]:
    workflow = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["changes"]["steps"]
    detect_step = next(step for step in steps if step.get("id") == "detect")
    output_file = repo / ".github_output"
    output_file.write_text("", encoding="utf-8")
    env = {
        **os.environ,
        "EVENT_NAME": event_name,
        "PR_BASE_SHA": pr_base_sha,
        "PUSH_BEFORE_SHA": push_before_sha,
        "GITHUB_OUTPUT": str(output_file),
    }
    proc = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", detect_step["run"]],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    outputs: dict[str, str] = {}
    for line in output_file.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            outputs[key] = value
    return outputs


def _run_change_detector(
    repo: Path,
    *,
    event_name: str,
    pr_base_sha: str = "",
    push_before_sha: str = "",
) -> str:
    return _run_change_detector_outputs(
        repo,
        event_name=event_name,
        pr_base_sha=pr_base_sha,
        push_before_sha=push_before_sha,
    )["custom_kernels"]


def _run_custom_kernels_gate(
    *,
    changes_result: str,
    custom_kernels_changed: str,
    kernels_result: str,
) -> subprocess.CompletedProcess[str]:
    workflow = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["custom-kernels"]["steps"]
    assert len(steps) == 1
    run_script = steps[0].get("run")
    assert isinstance(run_script, str)
    env = {
        **os.environ,
        "CHANGES_RESULT": changes_result,
        "CUSTOM_KERNELS_CHANGED": custom_kernels_changed,
        "KERNELS_RESULT": kernels_result,
    }
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", run_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _install_fake_quant_matmul_fast(
    monkeypatch: pytest.MonkeyPatch, *, nax_available: bool
) -> None:
    fake_fast = types.ModuleType("omlx.custom_kernels.quant_matmul.fast")
    fake_fast.__dict__["sym_int_nax_available"] = lambda: nax_available
    fake_qm = types.ModuleType("omlx.custom_kernels.quant_matmul")
    fake_qm.__dict__["fast"] = fake_fast
    monkeypatch.setitem(sys.modules, "omlx.custom_kernels.quant_matmul", fake_qm)
    monkeypatch.setitem(sys.modules, "omlx.custom_kernels.quant_matmul.fast", fake_fast)


def _write_property_junit(tmp_path: Path, statuses: dict[str, str]) -> Path:
    cases: list[str] = []
    for name, status in statuses.items():
        if status == "passed":
            cases.append(f'    <testcase classname="prop" name="{name}" />')
        elif status == "skipped":
            cases.append(
                f'    <testcase classname="prop" name="{name}">'
                '<skipped message="skip" /></testcase>'
            )
        elif status == "failed":
            cases.append(
                f'    <testcase classname="prop" name="{name}">'
                '<failure message="fail" /></testcase>'
            )
        elif status == "error":
            cases.append(
                f'    <testcase classname="prop" name="{name}">'
                '<error message="err" /></testcase>'
            )
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<testsuites><testsuite name="pytest">\n'
        + "\n".join(cases)
        + "\n</testsuite></testsuites>\n"
    )
    path = tmp_path / "native-property-results.xml"
    path.write_text(xml, encoding="utf-8")
    return path


class TestVerifyCustomKernelsScript:
    def test_verify_native_packages_passes_when_all_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        verify = _load_verify_module()
        status: dict[str, dict[str, object]] = {
            pkg: {"available": True, "import_error": None}
            for pkg in EXPECTED_KERNEL_PACKAGES
        }
        _install_fake_custom_kernels(monkeypatch, status)
        verify.verify_native_packages()

    def test_verify_native_packages_fails_when_package_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        verify = _load_verify_module()
        status: dict[str, dict[str, object]] = {
            pkg: {
                "available": pkg != "oqh",
                "import_error": "boom" if pkg == "oqh" else None,
            }
            for pkg in EXPECTED_KERNEL_PACKAGES
        }
        _install_fake_custom_kernels(monkeypatch, status)
        with pytest.raises(SystemExit, match="oqh"):
            verify.verify_native_packages()

    def test_verify_nax_metallib_passes_when_present_and_non_empty(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        verify = _load_verify_module()
        qm_dir = tmp_path / "quant_matmul"
        qm_dir.mkdir()
        init_file = qm_dir / "__init__.py"
        init_file.write_text("", encoding="utf-8")
        metallib = qm_dir / verify.NAX_METALLIB_NAME
        metallib.write_bytes(b"MTLB\x00\x01")
        _install_fake_custom_kernels(monkeypatch, {}, quant_init_path=init_file)
        assert verify.verify_nax_metallib() == metallib.resolve()

    def test_verify_nax_metallib_fails_when_missing_or_empty(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        verify = _load_verify_module()
        qm_dir = tmp_path / "quant_matmul"
        qm_dir.mkdir()
        init_file = qm_dir / "__init__.py"
        init_file.write_text("", encoding="utf-8")
        _install_fake_custom_kernels(monkeypatch, {}, quant_init_path=init_file)
        with pytest.raises(SystemExit, match="NAX Metal library"):
            verify.verify_nax_metallib()

        metallib = qm_dir / verify.NAX_METALLIB_NAME
        metallib.write_bytes(b"")
        with pytest.raises(SystemExit, match="NAX Metal library"):
            verify.verify_nax_metallib()

    def test_verify_sdpa_decode_checks_support_and_tolerance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        verify = _load_verify_module()
        _install_fake_mlx(monkeypatch, supported=True, out_value=1.0, ref_value=1.001)
        err = verify.verify_sdpa_decode()
        assert err == pytest.approx(0.001)

        _install_fake_mlx(monkeypatch, supported=False)
        with pytest.raises(SystemExit, match="rejected"):
            verify.verify_sdpa_decode()

        _install_fake_mlx(monkeypatch, supported=True, out_value=1.0, ref_value=1.01)
        with pytest.raises(SystemExit, match="mismatch"):
            verify.verify_sdpa_decode()

        _install_fake_mlx(
            monkeypatch, supported=True, out_value=float("nan"), ref_value=1.0
        )
        with pytest.raises(SystemExit, match="mismatch"):
            verify.verify_sdpa_decode()

    def test_discover_native_formal_live_tests_finds_all_13_and_nax_subset(
        self,
    ) -> None:
        verify = _load_verify_module()
        formal_tests, nax_gated = verify.discover_native_formal_live_tests()
        assert len(formal_tests) == 13
        assert {
            "test_live_bug_q3_oq_a8_qmm_t_rejects_layout0_metadata",
            "test_live_inv_q15_sorted_gather_qmm_contiguous_runs_and_tiles",
            "test_live_inv_q16_skinny_nax_split_and_5bit_packing",
            "test_live_inv_q18_split_n_affine_nax_tile_bounds",
        } <= set(formal_tests)
        assert nax_gated == frozenset(
            {
                "test_live_bug_q3_oq_a8_qmm_t_rejects_layout0_metadata",
                "test_live_inv_q21_sym_moe_tile_scan_and_gather_qmm_nax",
            }
        )

    def test_verify_native_property_junit_passes_when_required_pass_and_nax_matches(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        verify = _load_verify_module()
        t1, t2 = verify.REQUIRED_SYM_INT_PROPERTY_TESTS
        nax = verify.NAX_PROPERTY_TEST
        formal_tests, nax_gated = verify.discover_native_formal_live_tests()
        formal_passed = {name: "passed" for name in formal_tests}

        _install_fake_quant_matmul_fast(monkeypatch, nax_available=True)
        all_passed = {t1: "passed", t2: "passed", nax: "passed", **formal_passed}
        junit = _write_property_junit(tmp_path, all_passed)
        assert verify.verify_native_property_junit(junit) == all_passed

        _install_fake_quant_matmul_fast(monkeypatch, nax_available=False)
        nax_skipped = {
            t1: "passed",
            t2: "passed",
            nax: "skipped",
            **{
                name: ("skipped" if name in nax_gated else "passed")
                for name in formal_tests
            },
        }
        junit_skip = _write_property_junit(tmp_path, nax_skipped)
        verify.main(["--property-junit", str(junit_skip)])
        out = capsys.readouterr().out
        assert "hardware skip" in out
        assert "sym_int_nax_available=False" in out

    @pytest.mark.parametrize(
        ("statuses_override", "nax_available", "expected_match"),
        [
            (
                {
                    "test_sym_fwht_involution_and_sym_block_linear_row_exactness": "skipped"
                },
                False,
                "test_sym_fwht_involution_and_sym_block_linear_row_exactness=skipped",
            ),
            (
                {"test_sym_switch_linear_rmsnorm_and_hessian_monotonicity": "skipped"},
                False,
                "test_sym_switch_linear_rmsnorm_and_hessian_monotonicity=skipped",
            ),
            (
                {"test_sym_fwht_involution_and_sym_block_linear_row_exactness": None},
                False,
                "test_sym_fwht_involution_and_sym_block_linear_row_exactness=missing",
            ),
            (
                {
                    "test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties": "skipped"
                },
                True,
                "expected passed with M5 NAX available",
            ),
            (
                {
                    "test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties": "failed"
                },
                False,
                "test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties=failed",
            ),
            (
                {"test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties": None},
                False,
                "test_sym_gather_qmm_nax_and_rmsnorm_a8_universal_properties=missing",
            ),
            (
                {"test_live_inv_q15_sorted_gather_qmm_contiguous_runs_and_tiles": None},
                False,
                "test_live_inv_q15_sorted_gather_qmm_contiguous_runs_and_tiles=missing",
            ),
            (
                {
                    "test_live_inv_q16_skinny_nax_split_and_5bit_packing": "skipped",
                },
                False,
                "test_live_inv_q16_skinny_nax_split_and_5bit_packing=skipped",
            ),
            (
                {
                    "test_live_inv_q21_sym_moe_tile_scan_and_gather_qmm_nax": "skipped",
                },
                True,
                "expected passed with M5 NAX available",
            ),
            (
                {
                    "test_live_bug_q3_oq_a8_qmm_t_rejects_layout0_metadata": "skipped",
                },
                True,
                "expected passed with M5 NAX available",
            ),
            (
                {
                    "test_live_inv_q21_sym_moe_tile_scan_and_gather_qmm_nax": "failed",
                },
                False,
                "test_live_inv_q21_sym_moe_tile_scan_and_gather_qmm_nax=failed",
            ),
        ],
    )
    def test_verify_native_property_junit_fails_on_skip_missing_or_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        statuses_override: dict[str, str | None],
        nax_available: bool,
        expected_match: str,
    ) -> None:
        verify = _load_verify_module()
        formal_tests, _ = verify.discover_native_formal_live_tests()
        statuses: dict[str, str] = {
            verify.REQUIRED_SYM_INT_PROPERTY_TESTS[0]: "passed",
            verify.REQUIRED_SYM_INT_PROPERTY_TESTS[1]: "passed",
            verify.NAX_PROPERTY_TEST: "passed",
            **{name: "passed" for name in formal_tests},
        }
        for key, value in statuses_override.items():
            if value is None:
                statuses.pop(key, None)
            else:
                statuses[key] = value
        _install_fake_quant_matmul_fast(monkeypatch, nax_available=nax_available)
        junit = _write_property_junit(tmp_path, statuses)
        with pytest.raises(SystemExit, match=expected_match):
            verify.verify_native_property_junit(junit)

    def test_verify_native_property_junit_fails_on_missing_or_malformed_xml(
        self, tmp_path: Path
    ) -> None:
        verify = _load_verify_module()
        with pytest.raises(SystemExit, match="missing"):
            verify.verify_native_property_junit(tmp_path / "absent.xml")
        bad = tmp_path / "bad.xml"
        bad.write_text("<testsuite><unclosed>", encoding="utf-8")
        with pytest.raises(SystemExit, match="invalid native property JUnit XML"):
            verify.verify_native_property_junit(bad)


class TestCustomKernelsWorkflow:
    def test_workflows_parse_and_preserve_guardrails(self) -> None:
        ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))

        assert ci["permissions"] == {"contents": "read"}
        on_section = ci.get("on", ci.get(True))
        assert "paths" not in on_section["pull_request"]
        assert "paths" not in on_section["push"]

        for path in (CI_WORKFLOW_PATH, BUILD_WHEELS_WORKFLOW_PATH):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            for job in data["jobs"].values():
                for step in job.get("steps", []):
                    run_cmd = step.get("run", "")
                    assert "${{" not in run_cmd, f"expression in run: in {path.name}"
                    for ref in re.findall(
                        r"(?:\.github/scripts|scripts)/[A-Za-z0-9_.-]+\.(?:py|js|sh)",
                        run_cmd,
                    ):
                        assert (REPO_ROOT / ref).is_file(), f"missing script: {ref}"

    @pytest.mark.parametrize(
        "changed_path",
        [
            "omlx/custom_kernels/quant_matmul/csrc/affine_qmm_nax.metal",
            "omlx/patches/_shared_metal.py",
            "omlx/oq.py",
            "omlx/sym_block_int.py",
            "omlx/_sym_streaming.py",
            "omlx/_sym_vq.py",
            "omlx/oqh/runtime.py",
            "omlx/utils/fast_attention.py",
            "omlx/utils/nax_attention.py",
            "omlx/utils/model_loading.py",
            "omlx/diagnostics.py",
            "omlx/cli.py",
            "omlx/scheduler.py",
            "setup.py",
            "pyproject.toml",
            "pytest.ini",
            "Makefile",
            ".github/workflows/ci.yml",
            ".github/workflows/build-wheels.yml",
            "scripts/verify_custom_kernels.py",
            "tests/property/conftest.py",
        ],
    )
    def test_path_filter_runs_on_kernel_relevant_pr_changes(
        self, tmp_path: Path, changed_path: str
    ) -> None:
        repo, base_sha = _init_temp_repo(tmp_path)
        target = repo / changed_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("changed\n", encoding="utf-8")
        _git(repo, "add", changed_path)
        _git(repo, "commit", "-m", f"edit {changed_path}")

        assert (
            _run_change_detector(repo, event_name="pull_request", pr_base_sha=base_sha)
            == "true"
        )
        assert (
            _run_change_detector(repo, event_name="push", push_before_sha=base_sha)
            == "true"
        )

    @pytest.mark.parametrize(
        "changed_path",
        [
            "tests/test_native_example.py",
            "tests/formal/test_native_nested.py",
        ],
    )
    def test_path_filter_runs_on_native_kernel_marked_test_edits_and_removals(
        self, tmp_path: Path, changed_path: str
    ) -> None:
        repo, base_sha = _init_temp_repo(tmp_path)
        target = repo / changed_path
        target.parent.mkdir(parents=True, exist_ok=True)
        # Pad past pipe buffer size to ensure base-commit checks never trip SIGPIPE.
        target.write_text(
            "import pytest\n\n@pytest.mark.native_kernel\ndef test_ok():\n    pass\n"
            + ("# padding\n" * 10_000),
            encoding="utf-8",
        )
        _git(repo, "add", changed_path)
        _git(repo, "commit", "-m", f"add marked {changed_path}")

        assert (
            _run_change_detector(repo, event_name="pull_request", pr_base_sha=base_sha)
            == "true"
        )
        assert (
            _run_change_detector(repo, event_name="push", push_before_sha=base_sha)
            == "true"
        )

        # Removing the marker or deleting the file must still trigger via base commit.
        marked_sha = _git(repo, "rev-parse", "HEAD")
        target.write_text("def test_ok():\n    pass\n", encoding="utf-8")
        _git(repo, "add", changed_path)
        _git(repo, "commit", "-m", f"unmark {changed_path}")
        assert (
            _run_change_detector(
                repo, event_name="pull_request", pr_base_sha=marked_sha
            )
            == "true"
        )

        _git(repo, "rm", changed_path)
        _git(repo, "commit", "-m", f"delete {changed_path}")
        assert (
            _run_change_detector(
                repo, event_name="pull_request", pr_base_sha=marked_sha
            )
            == "true"
        )

    def test_all_non_nax_native_extension_guards_have_native_kernel_marker(
        self,
    ) -> None:
        violations: list[str] = []
        marked_files = 0
        for path in sorted(TESTS_ROOT.rglob("test_*.py")):
            if path.resolve() == Path(__file__).resolve():
                continue
            source = path.read_text(encoding="utf-8")
            if "native_kernel" in source:
                marked_files += 1
            rel = str(path.relative_to(REPO_ROOT))
            violations.extend(_find_unmarked_non_nax_native_guards(source, rel))

        assert (
            marked_files >= 30
        ), f"expected >= 30 marked test files, found {marked_files}"
        assert not violations, (
            "Non-NAX native extension tests must be tagged with @pytest.mark.native_kernel:\n"
            + "\n".join(violations)
        )

    def test_ast_gate_rejects_unmarked_non_nax_native_guard_and_allows_nax_only(
        self,
    ) -> None:
        unmarked_skip = (
            "import pytest\n"
            "def test_unmarked():\n"
            "    if not fast.has_symbol('t5_qmv'):\n"
            "        pytest.skip('native t5 kernels unavailable')\n"
        )
        assert _find_unmarked_non_nax_native_guards(unmarked_skip, "tmp.py")

        unmarked_skipif = (
            "import pytest\n"
            "@pytest.mark.skipif(not oqh_fast.has_native(), reason='oQh kernels not built')\n"
            "def test_unmarked_skipif():\n"
            "    pass\n"
        )
        assert _find_unmarked_non_nax_native_guards(unmarked_skipif, "tmp.py")

        marked_skip = (
            "import pytest\n"
            "@pytest.mark.native_kernel\n"
            "def test_marked():\n"
            "    if not fast.has_symbol('t5_qmv'):\n"
            "        pytest.skip('native t5 kernels unavailable')\n"
        )
        assert not _find_unmarked_non_nax_native_guards(marked_skip, "tmp.py")

        nax_only = (
            "import pytest\n"
            "needs_nax = pytest.mark.skipif(not is_nax_available(), reason='needs an M5 (NAX) GPU')\n"
            "@needs_nax\n"
            "def test_nax_only():\n"
            "    if not fast.has_symbol('moe_weighted_sum'):\n"
            "        pytest.skip('moe_weighted_sum native kernel unavailable')\n"
        )
        assert not _find_unmarked_non_nax_native_guards(nax_only, "tmp.py")

    def test_custom_kernels_runs_all_native_suites_and_uploads_results(self) -> None:
        ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
        steps = ci["jobs"]["custom-kernels-run"]["steps"]

        pytest_step = next(
            step
            for step in steps
            if step.get("name") == "Run targeted native kernel tests"
        )
        run_cmd = pytest_step["run"]
        assert NATIVE_KERNEL_MARKER_EXPR in run_cmd
        assert XDIST_GPU_SERIAL_FLAGS in run_cmd
        assert "--junitxml=custom-kernels-test-results.xml" in run_cmd
        assert "native_kernel" in run_cmd
        assert "tests/" in run_cmd

        upload_step = next(
            step
            for step in steps
            if step.get("name") == "Upload custom-kernels test results"
        )
        assert upload_step["with"]["name"] == "custom-kernels-test-results"
        assert upload_step["with"]["path"] == "custom-kernels-test-results.xml"
        assert upload_step["if"] == "always()"

    def test_makefile_test_kernels_matches_ci_suite(self) -> None:
        makefile_text = MAKEFILE_PATH.read_text(encoding="utf-8")
        match = re.search(
            r"^test-kernels:\n((?:\t.*\n)+)", makefile_text, flags=re.MULTILINE
        )
        assert match is not None, "missing test-kernels target in Makefile"
        recipe = match.group(1)
        assert "scripts/verify_custom_kernels.py" in recipe
        assert NATIVE_KERNEL_MARKER_EXPR in recipe
        assert XDIST_GPU_SERIAL_FLAGS in recipe
        assert "--junitxml=custom-kernels-test-results.xml" in recipe
        assert "tests/" in recipe
        assert (
            "scripts/verify_custom_kernels.py --property-junit custom-kernels-test-results.xml"
            in recipe
        )

    @pytest.mark.parametrize(
        "changed_path",
        [
            "README.md",
            "docs/TESTING.md",
            "apps/omlx-web/README.md",
            "tests/test_unrelated_pure_python.py",
        ],
    )
    def test_path_filter_skips_unrelated_pr_and_runs_schedule(
        self, tmp_path: Path, changed_path: str
    ) -> None:
        repo, base_sha = _init_temp_repo(tmp_path)
        target = repo / changed_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("docs update\n", encoding="utf-8")
        _git(repo, "add", changed_path)
        _git(repo, "commit", "-m", f"edit {changed_path}")

        assert (
            _run_change_detector(repo, event_name="pull_request", pr_base_sha=base_sha)
            == "false"
        )
        assert (
            _run_change_detector(repo, event_name="push", push_before_sha=base_sha)
            == "false"
        )
        assert _run_change_detector(repo, event_name="schedule") == "true"
        assert _run_change_detector(repo, event_name="workflow_dispatch") == "true"

    def test_custom_kernels_runs_and_verifies_native_property_tests(self) -> None:
        verify = _load_verify_module()
        ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
        steps = ci["jobs"]["custom-kernels-run"]["steps"]
        verify_idx = next(
            i
            for i, step in enumerate(steps)
            if step.get("run", "").strip() == "python scripts/verify_custom_kernels.py"
        )
        prop_step = steps[verify_idx + 1]
        gate_step = steps[verify_idx + 2]

        profile_expr = prop_step.get("env", {}).get("HYPOTHESIS_PROFILE", "")
        assert "schedule" in profile_expr
        assert "workflow_dispatch" in profile_expr
        assert "'deep'" in profile_expr and "'ci'" in profile_expr
        assert NATIVE_KERNEL_MARKER_EXPR in prop_step["run"]
        assert "--junitxml=custom-kernels-test-results.xml" in prop_step["run"]
        pytest_runs = [
            step
            for step in steps
            if "python -m pytest" in step.get("run", "")
            and NATIVE_KERNEL_MARKER_EXPR in step.get("run", "")
        ]
        assert pytest_runs == [prop_step]

        assert (
            "scripts/verify_custom_kernels.py --property-junit custom-kernels-test-results.xml"
            in gate_step["run"]
        )

        # Confirm the three required native property tests carry @pytest.mark.native_kernel.
        tree = ast.parse(PROPERTY_KERNEL_TESTS_PATH.read_text(encoding="utf-8"))
        marked_props = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and _decorator_list_has_native_mark(node.decorator_list)
        }
        expected_props = {
            *verify.REQUIRED_SYM_INT_PROPERTY_TESTS,
            verify.NAX_PROPERTY_TEST,
        }
        assert expected_props <= marked_props, expected_props - marked_props


class TestCustomKernelsGateWiring:
    def test_workflow_jobs_and_shallow_checkout_wiring(self) -> None:
        ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
        jobs = ci["jobs"]

        changes = jobs["changes"]
        assert changes["runs-on"] == "ubuntu-latest"
        assert isinstance(changes["timeout-minutes"], int)
        assert changes["timeout-minutes"] <= 10
        assert changes["outputs"] == {
            "mac_app": "${{ steps.detect.outputs.mac_app }}",
            "custom_kernels": "${{ steps.detect.outputs.custom_kernels }}",
        }
        assert changes["steps"][0]["with"]["fetch-depth"] == 0

        kernels_run = jobs["custom-kernels-run"]
        assert kernels_run["runs-on"] == "macos-26"
        assert kernels_run["needs"] == ["changes"]
        assert (
            kernels_run["if"] == "${{ needs.changes.outputs.custom_kernels == 'true' }}"
        )
        assert (
            kernels_run["env"]["DEVELOPER_DIR"]
            == "/Applications/Xcode_26.5.app/Contents/Developer"
        )
        checkout_step = kernels_run["steps"][0]
        assert checkout_step["uses"].startswith("actions/checkout@")
        assert "with" not in checkout_step or "fetch-depth" not in checkout_step["with"]
        for step in kernels_run["steps"]:
            step_if = step.get("if")
            if isinstance(step_if, str):
                assert "steps.changes.outputs.run" not in step_if

        gate = jobs["custom-kernels"]
        assert gate["runs-on"] == "ubuntu-latest"
        assert gate["needs"] == ["changes", "custom-kernels-run"]
        assert gate["if"] == "always()"

        for job_name in ("changes", "custom-kernels-run", "custom-kernels"):
            for step in jobs[job_name]["steps"]:
                run_cmd = step.get("run", "")
                if isinstance(run_cmd, str):
                    assert "${{" not in run_cmd

    def test_changes_detects_mac_app_and_custom_kernels_independently_and_together(
        self, tmp_path: Path
    ) -> None:
        repo, base_sha = _init_temp_repo(tmp_path)

        app_file = repo / "apps/omlx-mac/Sources/oMLX/Main.swift"
        app_file.parent.mkdir(parents=True, exist_ok=True)
        app_file.write_text("struct Main {}\n", encoding="utf-8")
        _git(repo, "add", "apps/omlx-mac/Sources/oMLX/Main.swift")
        _git(repo, "commit", "-m", "edit mac app only")
        assert _run_change_detector_outputs(
            repo, event_name="pull_request", pr_base_sha=base_sha
        ) == {"mac_app": "true", "custom_kernels": "false"}

        kernel_file = repo / "omlx/cli.py"
        kernel_file.parent.mkdir(parents=True, exist_ok=True)
        kernel_file.write_text("x = 1\n", encoding="utf-8")
        _git(repo, "add", "omlx/cli.py")
        _git(repo, "commit", "-m", "edit kernel path too")
        assert _run_change_detector_outputs(
            repo, event_name="pull_request", pr_base_sha=base_sha
        ) == {"mac_app": "true", "custom_kernels": "true"}

    @pytest.mark.parametrize(
        ("changes_result", "custom_kernels_changed", "kernels_result", "expected_ok"),
        [
            ("success", "false", "skipped", True),
            ("success", "true", "success", True),
            ("success", "true", "failure", False),
            ("success", "true", "cancelled", False),
            ("success", "true", "skipped", False),
            ("success", "false", "failure", False),
            ("success", "", "skipped", False),
            ("failure", "", "skipped", False),
            ("cancelled", "", "skipped", False),
        ],
    )
    def test_custom_kernels_gate_outcomes(
        self,
        changes_result: str,
        custom_kernels_changed: str,
        kernels_result: str,
        expected_ok: bool,
    ) -> None:
        proc = _run_custom_kernels_gate(
            changes_result=changes_result,
            custom_kernels_changed=custom_kernels_changed,
            kernels_result=kernels_result,
        )
        if expected_ok:
            assert proc.returncode == 0, proc.stderr or proc.stdout
        else:
            assert proc.returncode != 0
            assert "::error::" in proc.stdout
