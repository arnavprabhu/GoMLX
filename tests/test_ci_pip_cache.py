# SPDX-License-Identifier: Apache-2.0
"""Regression tests for job-scoped Linux pip caches in CI."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

LINUX_PIP_JOBS = ("governance", "web-ui", "web-ui-browser", "lint", "formal")
MACOS_PIP_JOBS = ("test", "custom-kernels-run")
SETUP_PYTHON_PREFIX = "actions/setup-python@"
CACHE_ACTION_PREFIX = "actions/cache@"
EXPECTED_CACHE_ACTION = "actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9"
EXPECTED_PIP_CACHE_KEY = (
    "${{ runner.os }}-pip-${{ github.job }}-"
    "py${{ steps.setup-python.outputs.python-version }}-"
    "${{ steps.pip-deps.outputs.hash }}"
)
EXPECTED_PIP_RESTORE_KEY = (
    "${{ runner.os }}-pip-${{ github.job }}-"
    "py${{ steps.setup-python.outputs.python-version }}-"
)


def _load_ci_jobs() -> dict[str, dict[object, object]]:
    loaded: object = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), "ci.yml did not parse to a YAML mapping"
    jobs = loaded.get("jobs")
    assert isinstance(jobs, dict)
    result: dict[str, dict[object, object]] = {}
    for name, job in jobs.items():
        assert isinstance(name, str)
        assert isinstance(job, dict)
        result[name] = {key: value for key, value in job.items()}
    return result


def _get_job_steps(job_name: str) -> list[dict[object, object]]:
    jobs = _load_ci_jobs()
    assert job_name in jobs, f"missing CI job: {job_name}"
    steps = jobs[job_name].get("steps")
    assert isinstance(steps, list)
    result: list[dict[object, object]] = []
    for step in steps:
        assert isinstance(step, dict)
        result.append({key: value for key, value in step.items()})
    return result


def _find_pip_cache_step(
    steps: list[dict[object, object]],
) -> tuple[int, dict[object, object]]:
    for idx, step in enumerate(steps):
        uses = step.get("uses")
        step_with = step.get("with")
        if (
            isinstance(uses, str)
            and uses.startswith(CACHE_ACTION_PREFIX)
            and isinstance(step_with, dict)
            and step_with.get("path") == "~/.cache/pip"
        ):
            return idx, step
    raise AssertionError("pip actions/cache step not found")


def _run_pip_deps_step(
    run_cmd: str, workdir: Path, runner_temp: Path, github_output: Path
) -> tuple[str, list[str]]:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    assert bash is not None
    shim_dir = runner_temp / "bin"
    shim_dir.mkdir(exist_ok=True)
    python_shim = shim_dir / "python"
    if not python_shim.exists():
        python_shim.symlink_to(sys.executable)
    env = dict(os.environ)
    env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
    env["RUNNER_TEMP"] = str(runner_temp)
    env["GITHUB_OUTPUT"] = str(github_output)
    result = subprocess.run(
        [bash, "-euo", "pipefail", "-c", run_cmd],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    output_lines = github_output.read_text(encoding="utf-8").strip().splitlines()
    hash_lines = [line for line in output_lines if line.startswith("hash=")]
    assert len(hash_lines) == 1, output_lines
    digest = hash_lines[0].removeprefix("hash=")
    assert len(digest) == 64
    int(digest, 16)
    reqs = (
        (runner_temp / "pip-reqs.txt").read_text(encoding="utf-8").strip().splitlines()
    )
    return digest, reqs


@pytest.mark.parametrize("job_name", LINUX_PIP_JOBS)
def test_linux_jobs_scope_pip_cache_per_job(job_name: str) -> None:
    jobs = _load_ci_jobs()
    assert jobs[job_name].get("runs-on") == "ubuntu-latest"
    steps = _get_job_steps(job_name)

    setup_idx: int | None = None
    deps_idx: int | None = None
    install_idx: int | None = None
    for idx, step in enumerate(steps):
        uses = step.get("uses")
        if isinstance(uses, str) and uses.startswith(SETUP_PYTHON_PREFIX):
            setup_idx = idx
            assert step.get("id") == "setup-python"
            step_with = step.get("with")
            assert isinstance(step_with, dict)
            assert "cache" not in step_with
        if step.get("id") == "pip-deps":
            deps_idx = idx
            run_cmd = step.get("run")
            assert isinstance(run_cmd, str)
            assert "${{" not in run_cmd
        run_cmd = step.get("run")
        if (
            install_idx is None
            and isinstance(run_cmd, str)
            and "python -m pip install" in run_cmd
        ):
            install_idx = idx

    cache_idx, cache_step = _find_pip_cache_step(steps)
    assert cache_step.get("uses") == EXPECTED_CACHE_ACTION
    cache_with = cache_step.get("with")
    assert isinstance(cache_with, dict)
    assert cache_with.get("path") == "~/.cache/pip"
    assert cache_with.get("key") == EXPECTED_PIP_CACHE_KEY
    restore_keys = cache_with.get("restore-keys")
    assert isinstance(restore_keys, str)
    assert restore_keys.strip() == EXPECTED_PIP_RESTORE_KEY

    assert setup_idx is not None
    assert deps_idx is not None
    assert install_idx is not None
    assert setup_idx < deps_idx < cache_idx < install_idx

    install_run = steps[install_idx].get("run")
    assert isinstance(install_run, str)
    if job_name == "web-ui-browser":
        assert "python -m pip install --group web-ui" in install_run
    else:
        assert 'python -m pip install -r "$RUNNER_TEMP/pip-reqs.txt"' in install_run


def test_web_ui_browser_pip_cache_steps_are_change_gated() -> None:
    steps = _get_job_steps("web-ui-browser")
    expected_if = "steps.changes.outputs.run == 'true'"
    _, cache_step = _find_pip_cache_step(steps)
    assert cache_step.get("if") == expected_if
    for step_id in ("setup-python", "pip-deps"):
        matching = [step for step in steps if step.get("id") == step_id]
        assert len(matching) == 1
        assert matching[0].get("if") == expected_if


def test_macos_jobs_keep_setup_python_pip_cache() -> None:
    for job_name in MACOS_PIP_JOBS:
        steps = _get_job_steps(job_name)
        setup_steps = [
            step
            for step in steps
            if isinstance(step.get("uses"), str)
            and str(step.get("uses")).startswith(SETUP_PYTHON_PREFIX)
        ]
        assert len(setup_steps) == 1
        step_with = setup_steps[0].get("with")
        assert isinstance(step_with, dict)
        assert step_with.get("cache") == "pip"


def test_linux_pip_dep_hashes_are_distinct_and_ignore_macos_pins(
    tmp_path: Path,
) -> None:
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    assert '"mlx==0.33.0"' in pyproject_text
    assert '"nanobind==3.1.0"' in pyproject_text
    mutated_mlx_dir = tmp_path / "mutated-mlx"
    mutated_mlx_dir.mkdir()
    (mutated_mlx_dir / "pyproject.toml").write_text(
        pyproject_text.replace('"mlx==0.33.0"', '"mlx==0.99.0"'),
        encoding="utf-8",
    )
    mutated_macos_dir = tmp_path / "mutated-macos"
    mutated_macos_dir.mkdir()
    (mutated_macos_dir / "pyproject.toml").write_text(
        pyproject_text.replace('"nanobind==3.1.0"', '"nanobind==9.9.9"'),
        encoding="utf-8",
    )

    digests: dict[str, str] = {}
    for job_name in LINUX_PIP_JOBS:
        steps = _get_job_steps(job_name)
        deps_step = next(step for step in steps if step.get("id") == "pip-deps")
        run_cmd = deps_step.get("run")
        assert isinstance(run_cmd, str)

        base_tmp = tmp_path / f"{job_name}-base"
        base_tmp.mkdir()
        base_digest, reqs = _run_pip_deps_step(
            run_cmd, REPO_ROOT, base_tmp, base_tmp / "github_output.txt"
        )
        digests[job_name] = base_digest

        macos_tmp = tmp_path / f"{job_name}-mutated-macos"
        macos_tmp.mkdir()
        macos_digest, macos_reqs = _run_pip_deps_step(
            run_cmd, mutated_macos_dir, macos_tmp, macos_tmp / "github_output.txt"
        )
        assert macos_digest == base_digest
        assert macos_reqs == reqs

        mut_tmp = tmp_path / f"{job_name}-mutated-mlx"
        mut_tmp.mkdir()
        mut_digest, mut_reqs = _run_pip_deps_step(
            run_cmd, mutated_mlx_dir, mut_tmp, mut_tmp / "github_output.txt"
        )
        if job_name == "web-ui":
            # web-ui runs the offloaded web UI Python suite against mlx[cpu].
            assert "mlx[cpu]==0.33.0" in reqs
            assert "mlx[cpu]==0.99.0" in mut_reqs
            assert mut_digest != base_digest
        else:
            assert mut_digest == base_digest
            assert mut_reqs == reqs

        if job_name == "lint":
            assert "uv==0.13.5" in reqs

    assert len(set(digests.values())) == len(LINUX_PIP_JOBS)
