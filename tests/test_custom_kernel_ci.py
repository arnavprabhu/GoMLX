# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared custom-kernel verification script and CI workflow."""

from __future__ import annotations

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
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
BUILD_WHEELS_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "build-wheels.yml"
VERIFY_SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_custom_kernels.py"
MAKEFILE_PATH = REPO_ROOT / "Makefile"

EXPECTED_KERNEL_PACKAGES = (
    "attention",
    "lowbit",
    "oqh",
    "quant_matmul",
    "sparse_index",
)

EXPECTED_NATIVE_KERNEL_TESTS = (
    "tests/test_custom_kernel_abi_probe.py",
    "tests/test_custom_kernel_import_warning.py",
    "tests/test_oqh.py",
    "tests/formal/test_formal_live_conformance.py",
    "tests/test_sym_block_int.py",
    "tests/test_decode_fast_sdpa.py",
    "tests/test_qwen4_qsa_native_indexer.py",
    "tests/test_qwen4_qsa_native_topk.py",
    "tests/test_qwen4_qsa_sparse_gqa.py",
    "tests/test_dsa_indexer_scores_mma.py",
    "tests/test_deepseek_v41_native_attention.py",
    "tests/property/test_prop_quantization_and_kernels.py",
)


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


def _run_change_detector(
    repo: Path,
    *,
    event_name: str,
    pr_base_sha: str = "",
    push_before_sha: str = "",
) -> str:
    workflow = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["custom-kernels"]["steps"]
    detect_step = next(step for step in steps if step.get("id") == "changes")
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
    return outputs["run"]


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

    def test_verify_native_property_junit_passes_when_required_pass_and_nax_matches(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        verify = _load_verify_module()
        t1, t2 = verify.REQUIRED_SYM_INT_PROPERTY_TESTS
        nax = verify.NAX_PROPERTY_TEST

        _install_fake_quant_matmul_fast(monkeypatch, nax_available=True)
        junit = _write_property_junit(
            tmp_path, {t1: "passed", t2: "passed", nax: "passed"}
        )
        assert verify.verify_native_property_junit(junit) == {
            t1: "passed",
            t2: "passed",
            nax: "passed",
        }

        _install_fake_quant_matmul_fast(monkeypatch, nax_available=False)
        junit_skip = _write_property_junit(
            tmp_path, {t1: "passed", t2: "passed", nax: "skipped"}
        )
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
        statuses: dict[str, str] = {
            verify.REQUIRED_SYM_INT_PROPERTY_TESTS[0]: "passed",
            verify.REQUIRED_SYM_INT_PROPERTY_TESTS[1]: "passed",
            verify.NAX_PROPERTY_TEST: "passed",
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
            "Makefile",
            ".github/workflows/ci.yml",
            ".github/workflows/build-wheels.yml",
            "scripts/verify_custom_kernels.py",
            *EXPECTED_NATIVE_KERNEL_TESTS,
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

    def test_custom_kernels_runs_all_native_suites_and_uploads_results(self) -> None:
        ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
        steps = ci["jobs"]["custom-kernels"]["steps"]

        pytest_step = next(
            step
            for step in steps
            if step.get("name") == "Run targeted native kernel tests"
        )
        run_cmd = pytest_step["run"]
        assert '-m "not slow and not integration"' in run_cmd
        assert "-n 3 --dist loadgroup --no-loadscope-reorder" in run_cmd
        assert "--junitxml=custom-kernels-test-results.xml" in run_cmd
        for test_path in EXPECTED_NATIVE_KERNEL_TESTS:
            assert (REPO_ROOT / test_path).is_file(), f"missing test file: {test_path}"
            assert (
                test_path in run_cmd
            ), f"missing from custom-kernels step: {test_path}"

        upload_step = next(
            step
            for step in steps
            if step.get("name") == "Upload custom-kernels test results"
        )
        assert upload_step["with"]["name"] == "custom-kernels-test-results"
        assert upload_step["with"]["path"] == "custom-kernels-test-results.xml"
        assert "always()" in upload_step["if"]
        assert "steps.changes.outputs.run == 'true'" in upload_step["if"]

    def test_makefile_test_kernels_matches_ci_suite(self) -> None:
        makefile_text = MAKEFILE_PATH.read_text(encoding="utf-8")
        match = re.search(
            r"^test-kernels:\n((?:\t.*\n)+)", makefile_text, flags=re.MULTILINE
        )
        assert match is not None, "missing test-kernels target in Makefile"
        recipe = match.group(1)
        assert "scripts/verify_custom_kernels.py" in recipe
        assert '-m "not slow and not integration"' in recipe
        assert "-n 3 --dist loadgroup --no-loadscope-reorder" in recipe
        for test_path in EXPECTED_NATIVE_KERNEL_TESTS:
            assert test_path in recipe, f"missing from make test-kernels: {test_path}"

    @pytest.mark.parametrize(
        "changed_path",
        [
            "README.md",
            "docs/TESTING.md",
            "apps/omlx-web/README.md",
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
        ci = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
        steps = ci["jobs"]["custom-kernels"]["steps"]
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
        assert (
            "tests/property/test_prop_quantization_and_kernels.py" in prop_step["run"]
        )
        assert "--junitxml=custom-kernels-test-results.xml" in prop_step["run"]
        property_runs = [
            step
            for step in steps
            if "python -m pytest" in step.get("run", "")
            and "tests/property/test_prop_quantization_and_kernels.py"
            in step.get("run", "")
        ]
        assert property_runs == [prop_step]

        assert (
            "scripts/verify_custom_kernels.py --property-junit custom-kernels-test-results.xml"
            in gate_step["run"]
        )
