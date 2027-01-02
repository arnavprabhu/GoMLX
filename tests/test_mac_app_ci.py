# SPDX-License-Identifier: Apache-2.0
"""Tests for macOS app CI path detection and status-check gating."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
ZERO_SHA = "0" * 40


def _load_ci_jobs() -> dict[str, dict[str, object]]:
    loaded: object = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    jobs = loaded.get("jobs")
    assert isinstance(jobs, dict)
    result: dict[str, dict[str, object]] = {}
    for name, job in jobs.items():
        assert isinstance(name, str) and isinstance(job, dict)
        result[name] = {str(k): v for k, v in job.items()}
    return result


def _get_job_steps(job: dict[str, object]) -> list[dict[str, object]]:
    steps = job.get("steps")
    assert isinstance(steps, list)
    result: list[dict[str, object]] = []
    for step in steps:
        assert isinstance(step, dict)
        result.append({str(k): v for k, v in step.items()})
    return result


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


def _commit_file(repo: Path, rel_path: str, content: str = "changed\n") -> str:
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(repo, "add", rel_path)
    _git(repo, "commit", "-m", f"edit {rel_path}")
    return _git(repo, "rev-parse", "HEAD")


def _run_mac_app_change_detector(
    repo: Path,
    *,
    event_name: str,
    pr_base_sha: str = "",
    push_before_sha: str = "",
) -> str:
    jobs = _load_ci_jobs()
    steps = _get_job_steps(jobs["changes"])
    detect_step = next(step for step in steps if step.get("id") == "detect")
    run_script = detect_step.get("run")
    assert isinstance(run_script, str)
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
        ["bash", "-euo", "pipefail", "-c", run_script],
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
    return outputs["mac_app"]


def _run_mac_app_gate(
    *,
    changes_result: str,
    mac_app_changed: str,
    build_result: str,
) -> subprocess.CompletedProcess[str]:
    jobs = _load_ci_jobs()
    steps = _get_job_steps(jobs["mac-app-build"])
    assert len(steps) == 1
    run_script = steps[0].get("run")
    assert isinstance(run_script, str)
    env = {
        **os.environ,
        "CHANGES_RESULT": changes_result,
        "MAC_APP_CHANGED": mac_app_changed,
        "BUILD_RESULT": build_result,
    }
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", run_script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestMacAppChangeDetector:

    @pytest.mark.parametrize(
        "changed_path",
        [
            "apps/omlx-mac/Makefile",
            "apps/omlx-mac/Sources/oMLX/AppDelegate.swift",
            "apps/omlx-mac/Tests/oMLXTests/ServerProcessIntegrationTests.swift",
            "apps/omlx-mac/oMLX.xcodeproj/project.pbxproj",
            ".github/workflows/ci.yml",
            ".github/scripts/summarize_xcresult.py",
        ],
    )
    def test_matches_mac_app_and_workflow_paths(
        self, tmp_path: Path, changed_path: str
    ) -> None:
        repo, base_sha = _init_temp_repo(tmp_path)
        _commit_file(repo, changed_path)

        assert (
            _run_mac_app_change_detector(
                repo, event_name="pull_request", pr_base_sha=base_sha
            )
            == "true"
        )
        assert (
            _run_mac_app_change_detector(
                repo, event_name="push", push_before_sha=base_sha
            )
            == "true"
        )

    @pytest.mark.parametrize(
        "changed_path",
        [
            "README.md",
            "omlx/cli.py",
            "apps/omlx-web/README.md",
            "apps/omlx-mac-extra/notes.txt",
            "tests/test_mac_app_ci.py",
        ],
    )
    def test_skips_unrelated_paths_on_pr_and_push(
        self, tmp_path: Path, changed_path: str
    ) -> None:
        repo, base_sha = _init_temp_repo(tmp_path)
        _commit_file(repo, changed_path)

        assert (
            _run_mac_app_change_detector(
                repo, event_name="pull_request", pr_base_sha=base_sha
            )
            == "false"
        )
        assert (
            _run_mac_app_change_detector(
                repo, event_name="push", push_before_sha=base_sha
            )
            == "false"
        )

    @pytest.mark.parametrize("push_before_sha", ["", ZERO_SHA])
    def test_push_falls_back_to_head_parent_when_before_is_empty_or_zero(
        self, tmp_path: Path, push_before_sha: str
    ) -> None:
        repo, _ = _init_temp_repo(tmp_path)
        _commit_file(repo, "omlx/server.py")
        assert (
            _run_mac_app_change_detector(
                repo, event_name="push", push_before_sha=push_before_sha
            )
            == "false"
        )

        _commit_file(repo, "apps/omlx-mac/Sources/oMLX/Main.swift")
        assert (
            _run_mac_app_change_detector(
                repo, event_name="push", push_before_sha=push_before_sha
            )
            == "true"
        )

    @pytest.mark.parametrize("event_name", ["schedule", "workflow_dispatch"])
    def test_fails_open_on_schedule_and_workflow_dispatch(
        self, tmp_path: Path, event_name: str
    ) -> None:
        repo, _ = _init_temp_repo(tmp_path)
        _commit_file(repo, "README.md", "docs update\n")

        assert _run_mac_app_change_detector(repo, event_name=event_name) == "true"

    def test_fails_open_when_base_ref_is_unresolvable(self, tmp_path: Path) -> None:
        repo, _ = _init_temp_repo(tmp_path)

        assert (
            _run_mac_app_change_detector(
                repo, event_name="pull_request", pr_base_sha="deadbeef" * 5
            )
            == "true"
        )
        assert _run_mac_app_change_detector(repo, event_name="pull_request") == "true"
        assert (
            _run_mac_app_change_detector(
                repo, event_name="push", push_before_sha=ZERO_SHA
            )
            == "true"
        )


class TestMacAppBuildGateWiring:
    def test_workflow_jobs_and_xcodebuild_flags_preserved(self) -> None:
        jobs = _load_ci_jobs()

        changes = jobs["changes"]
        assert changes["runs-on"] == "ubuntu-latest"
        assert isinstance(changes["timeout-minutes"], int)
        assert changes["timeout-minutes"] <= 10
        assert changes["outputs"] == {
            "mac_app": "${{ steps.detect.outputs.mac_app }}",
            "custom_kernels": "${{ steps.detect.outputs.custom_kernels }}",
        }
        changes_steps = _get_job_steps(changes)
        checkout_with = changes_steps[0].get("with")
        assert isinstance(checkout_with, dict)
        assert checkout_with.get("fetch-depth") == 0

        build_run = jobs["mac-app-build-run"]
        assert build_run["runs-on"] == "macos-26"
        assert build_run["needs"] == ["changes"]
        assert build_run["if"] == "${{ needs.changes.outputs.mac_app == 'true' }}"
        build_env = build_run.get("env")
        assert isinstance(build_env, dict)
        assert (
            build_env.get("DEVELOPER_DIR")
            == "/Applications/Xcode_26.5.app/Contents/Developer"
        )
        build_steps = _get_job_steps(build_run)
        spm_cache_step = next(
            step for step in build_steps if step.get("name") == "Cache SwiftPM packages"
        )
        spm_with = spm_cache_step.get("with")
        assert isinstance(spm_with, dict)
        assert spm_with.get("path") == "apps/omlx-mac/build/SourcePackages"
        xcode_step = next(
            step
            for step in build_steps
            if step.get("name") == "Build and test the macOS app"
        )
        xcode_cmd = xcode_step.get("run")
        assert isinstance(xcode_cmd, str)
        for required_flag in (
            "xcodebuild",
            "-project apps/omlx-mac/oMLX.xcodeproj",
            "-scheme oMLX",
            "-configuration Debug",
            "-destination 'platform=macOS,arch=arm64'",
            "-clonedSourcePackagesDirPath apps/omlx-mac/build/SourcePackages",
            "-onlyUsePackageVersionsFromResolvedFile",
            "-testLanguage en",
            "-testRegion US",
            "CODE_SIGNING_ALLOWED=NO",
            "test",
        ):
            assert required_flag in xcode_cmd

        gate = jobs["mac-app-build"]
        assert gate["runs-on"] == "ubuntu-latest"
        assert gate["needs"] == ["changes", "mac-app-build-run"]
        assert gate["if"] == "always()"

        for job_name in ("changes", "mac-app-build-run", "mac-app-build"):
            for step in _get_job_steps(jobs[job_name]):
                run_cmd = step.get("run", "")
                if isinstance(run_cmd, str):
                    assert "${{" not in run_cmd

    @pytest.mark.parametrize(
        ("changes_result", "mac_app_changed", "build_result", "expected_ok"),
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
    def test_mac_app_build_gate_outcomes(
        self,
        changes_result: str,
        mac_app_changed: str,
        build_result: str,
        expected_ok: bool,
    ) -> None:
        proc = _run_mac_app_gate(
            changes_result=changes_result,
            mac_app_changed=mac_app_changed,
            build_result=build_result,
        )
        if expected_ok:
            assert proc.returncode == 0, proc.stderr or proc.stdout
        else:
            assert proc.returncode != 0
            assert "::error::" in proc.stdout
