# SPDX-License-Identifier: Apache-2.0
"""Regression tests for CUDA helper Dockerfile and shell checks in CI."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_CUDA_WORKFLOW_PATH = (
    REPO_ROOT / ".github" / "workflows" / "release-cuda-helper.yml"
)
CUDA_HELPER_DIR = REPO_ROOT / "apps" / "omlx-cuda-helper"
CUDA_HELPER_DOCKERFILE = CUDA_HELPER_DIR / "Dockerfile"
MLX_BUILD_DIR = CUDA_HELPER_DIR / "mlx-build"
BUILDX_ACTION_PREFIX = "docker/setup-buildx-action@"


def _load_workflow(path: Path) -> dict[object, object]:
    loaded: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"{path.name} did not parse to a YAML mapping"
    return {key: value for key, value in loaded.items()}


def _get_lint_steps() -> list[dict[object, object]]:
    workflow = _load_workflow(CI_WORKFLOW_PATH)
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    lint_job = jobs.get("lint")
    assert isinstance(lint_job, dict)
    steps = lint_job.get("steps")
    assert isinstance(steps, list)
    result: list[dict[object, object]] = []
    for step in steps:
        assert isinstance(step, dict)
        result.append({key: value for key, value in step.items()})
    return result


def _release_buildx_pin() -> str:
    workflow = _load_workflow(RELEASE_CUDA_WORKFLOW_PATH)
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    build_job = jobs.get("build")
    assert isinstance(build_job, dict)
    steps = build_job.get("steps")
    assert isinstance(steps, list)
    for step in steps:
        if isinstance(step, dict):
            uses = step.get("uses")
            if isinstance(uses, str) and uses.startswith(BUILDX_ACTION_PREFIX):
                return uses
    raise AssertionError("docker/setup-buildx-action pin not found in release workflow")


def test_ci_workflow_schema_and_triggers() -> None:
    workflow = _load_workflow(CI_WORKFLOW_PATH)
    assert workflow.get("name") == "CI"
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    assert "pull_request" in triggers
    assert "push" in triggers
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    assert "lint" in jobs


def test_ci_lint_runs_buildx_dockerfile_check_with_matching_pin() -> None:
    steps = _get_lint_steps()
    expected_pin = _release_buildx_pin()

    buildx_idx: int | None = None
    check_idx: int | None = None
    for idx, step in enumerate(steps):
        uses = step.get("uses")
        if uses == expected_pin:
            buildx_idx = idx
        run_cmd = step.get("run")
        if (
            isinstance(run_cmd, str)
            and "docker buildx build --check apps/omlx-cuda-helper" in run_cmd
        ):
            check_idx = idx

    assert buildx_idx is not None, f"lint job missing {expected_pin}"
    assert check_idx is not None, "lint job missing docker buildx build --check"
    assert buildx_idx < check_idx, "Buildx setup must run before Dockerfile check"


def test_ci_lint_runs_cuda_helper_shell_checks() -> None:
    steps = _get_lint_steps()
    run_blocks: list[str] = []
    for step in steps:
        run_cmd = step.get("run")
        if isinstance(run_cmd, str):
            run_blocks.append(run_cmd)
    combined = "\n".join(run_blocks)
    assert "git ls-files '*.sh'" in combined
    assert 'bash -n "$script"' in combined
    assert 'shellcheck "${scripts[@]}"' in combined

    tracked = subprocess.run(
        ["git", "ls-files", "*.sh"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert "apps/omlx-cuda-helper/mlx-build/apply_patches.sh" in tracked
    assert "apps/omlx-cuda-helper/mlx-build/build_wheel.sh" in tracked
    assert "apps/omlx-mac/Scripts/build.sh" in tracked


def test_ci_lint_new_run_steps_have_no_expression_injection() -> None:
    for step in _get_lint_steps():
        run_cmd = step.get("run")
        if isinstance(run_cmd, str):
            assert (
                "${{" not in run_cmd
            ), f"expression found in lint run block ({step.get('name')}): {run_cmd}"


def test_cuda_helper_dockerfile_and_scripts_exist() -> None:
    assert CUDA_HELPER_DOCKERFILE.is_file()
    scripts = sorted(MLX_BUILD_DIR.glob("*.sh"))
    script_names = [script.name for script in scripts]
    assert "apply_patches.sh" in script_names
    assert "build_wheel.sh" in script_names


def test_mlx_build_scripts_pass_bash_syntax_check() -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
        return
    scripts = sorted(MLX_BUILD_DIR.glob("*.sh"))
    assert scripts, "no shell scripts found under apps/omlx-cuda-helper/mlx-build"
    result = subprocess.run(
        [bash, "-n", *[str(script) for script in scripts]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_mlx_build_scripts_pass_shellcheck_when_available() -> None:
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        pytest.skip("shellcheck is not installed")
        return
    scripts = sorted(MLX_BUILD_DIR.glob("*.sh"))
    assert scripts, "no shell scripts found under apps/omlx-cuda-helper/mlx-build"
    result = subprocess.run(
        [shellcheck, *[str(script) for script in scripts]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
