# SPDX-License-Identifier: Apache-2.0
"""Tests for .github/scripts/summarize_xcresult.py and macOS CI wiring."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / ".github" / "scripts" / "summarize_xcresult.py"
_CI_WORKFLOW_PATH = _REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("summarize_xcresult", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["summarize_xcresult"] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()


def _fake_completed(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["xcrun", "xcresulttool"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def test_parse_source_url_relativizes_and_converts_zero_based_line(
    tmp_path: Path,
) -> None:
    src = tmp_path / "apps" / "omlx-mac" / "Sources" / "App.swift"
    src.parent.mkdir(parents=True)
    src.write_text("// swift\n", encoding="utf-8")

    url = (
        f"file://{src}"
        "#EndingColumnNumber=12&EndingLineNumber=41&StartingColumnNumber=4&StartingLineNumber=41"
    )
    rel_path, line = _MOD.parse_source_url(url, repo_root=tmp_path)
    assert rel_path == "apps/omlx-mac/Sources/App.swift"
    assert line == 42


def test_summarize_passing_run_emits_no_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xcresult = tmp_path / "oMLX.xcresult"
    xcresult.mkdir()

    build_payload = {
        "status": "succeeded",
        "errorCount": 0,
        "warningCount": 1,
        "analyzerWarningCount": 0,
        "errors": [],
    }
    test_payload = {
        "result": "Passed",
        "totalTestCount": 24,
        "passedTests": 24,
        "failedTests": 0,
        "skippedTests": 0,
        "expectedFailures": 0,
        "testFailures": [],
    }

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "build-results" in cmd:
            return _fake_completed(0, stdout=json.dumps(build_payload))
        if "test-results" in cmd:
            return _fake_completed(0, stdout=json.dumps(test_payload))
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(_MOD.subprocess, "run", fake_run)

    markdown, annotations = _MOD.summarize(
        xcresult_path=xcresult,
        log_path=tmp_path / "xcodebuild.log",
        outcome="success",
        repo_root=tmp_path,
    )
    assert annotations == []
    assert "**Overall outcome:** Succeeded" in markdown
    assert "24/24 passed" in markdown
    assert "### `xcodebuild.log` Tail" not in markdown


def test_summarize_build_failure_renders_table_and_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xcresult = tmp_path / "oMLX.xcresult"
    xcresult.mkdir()

    build_payload = {
        "status": "failed",
        "errorCount": 2,
        "warningCount": 0,
        "analyzerWarningCount": 0,
        "errors": [
            {
                "issueType": "Swift Compiler Error",
                "message": "Cannot find 'missingSymbol' in scope",
                "sourceURL": (
                    "file:///Users/runner/work/GoMLX/GoMLX/"
                    "apps/omlx-mac/Sources/ServerProcess.swift"
                    "#StartingLineNumber=99&StartingColumnNumber=8"
                ),
            },
            {
                "issueType": "Swift Compiler Error",
                "message": "Value of type 'Foo' has no member 'bar' | details\nline 2",
                "sourceURL": None,
            },
        ],
    }

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "build-results" in cmd:
            return _fake_completed(0, stdout=json.dumps(build_payload))
        if "test-results" in cmd:
            return _fake_completed(1, stderr="No test results found in bundle")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(_MOD.subprocess, "run", fake_run)

    markdown, annotations = _MOD.summarize(
        xcresult_path=xcresult,
        log_path=tmp_path / "xcodebuild.log",
        outcome="failure",
        repo_root=tmp_path,
    )
    assert "### Build Errors (2)" in markdown
    assert "`apps/omlx-mac/Sources/ServerProcess.swift:100`" in markdown
    assert "\\| details<br>line 2" in markdown
    assert len(annotations) == 2
    assert annotations[0] == (
        "::error file=apps/omlx-mac/Sources/ServerProcess.swift,"
        "line=100,title=Swift Compiler Error::"
        "Cannot find 'missingSymbol' in scope"
    )
    assert "%0Aline 2" in annotations[1]


def test_summarize_test_failures_renders_table_and_caps_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xcresult = tmp_path / "oMLX.xcresult"
    xcresult.mkdir()

    build_payload = {
        "status": "succeeded",
        "errorCount": 0,
        "warningCount": 0,
        "analyzerWarningCount": 0,
        "errors": [],
    }
    test_payload = {
        "result": "Failed",
        "totalTestCount": 10,
        "passedTests": 7,
        "failedTests": 3,
        "skippedTests": 0,
        "expectedFailures": 0,
        "testFailures": [
            {
                "targetName": "oMLXTests",
                "testIdentifierString": f"oMLXTests/ThemeTests/testCase{i}()",
                "failureText": f"XCTAssertEqual failed: {i} != 0",
            }
            for i in range(1, 4)
        ],
    }

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "build-results" in cmd:
            return _fake_completed(0, stdout=json.dumps(build_payload))
        if "test-results" in cmd:
            return _fake_completed(0, stdout=json.dumps(test_payload))
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(_MOD.subprocess, "run", fake_run)

    markdown, annotations = _MOD.summarize(
        xcresult_path=xcresult,
        log_path=tmp_path / "xcodebuild.log",
        outcome="failure",
        max_annotations=2,
        repo_root=tmp_path,
    )
    assert "### Failing Tests (3)" in markdown
    assert "`oMLXTests/ThemeTests/testCase1()`" in markdown
    assert "`oMLXTests/ThemeTests/testCase3()`" in markdown
    assert len(annotations) == 2
    assert annotations[0].startswith("::error title=XCTest failure (oMLXTests)::")
    assert "oMLXTests/ThemeTests/testCase1()" in annotations[0]


def test_missing_xcresult_falls_back_to_xcodebuild_log_tail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_path = tmp_path / "xcodebuild.log"
    lines = [f"log line {i}" for i in range(1, 60)]
    lines.append(
        "apps/omlx-mac/Sources/Main.swift:12:5: error: cannot convert value of type 'Int'"
    )
    lines.append("** TEST FAILED **")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary_path = tmp_path / "summary.md"
    rc = _MOD.main(
        [
            "--xcresult",
            str(tmp_path / "missing.xcresult"),
            "--log",
            str(log_path),
            "--summary-file",
            str(summary_path),
            "--outcome",
            "failure",
        ]
    )
    assert rc == 0

    summary = summary_path.read_text(encoding="utf-8")
    assert "was not found; falling back to `xcodebuild.log`" in summary
    assert "### `xcodebuild.log` Tail" in summary
    assert "log line 1\n" not in summary
    assert "log line 59" in summary
    assert "** TEST FAILED **" in summary

    stdout = capsys.readouterr().out
    assert "::error title=xcodebuild failure::" in stdout
    assert "cannot convert value of type 'Int'" in stdout


def test_corrupt_xcresult_and_missing_log_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xcresult = tmp_path / "oMLX.xcresult"
    xcresult.mkdir()

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _fake_completed(0, stdout="not-valid-json{{{")

    monkeypatch.setattr(_MOD.subprocess, "run", fake_run)

    markdown, annotations = _MOD.summarize(
        xcresult_path=xcresult,
        log_path=tmp_path / "does-not-exist.log",
        outcome="failure",
        repo_root=tmp_path,
    )
    assert "Invalid JSON" in markdown
    assert "_No `xcodebuild.log` output was available._" in markdown
    assert len(annotations) == 1
    assert annotations[0].startswith("::error title=xcodebuild failure::")


def test_ci_workflow_mac_app_build_run_configuration() -> None:
    text = _CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "permissions:\n  contents: read\n" in text

    mac_job_match = re.search(
        r"^  mac-app-build-run:\n(?P<body>.*?)(?=^  mac-app-build:\n)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert mac_job_match is not None
    mac_job = mac_job_match.group("body")

    assert "-quiet" in mac_job
    assert '-resultBundlePath "$RUNNER_TEMP/oMLX.xcresult"' in mac_job
    assert "-onlyUsePackageVersionsFromResolvedFile" in mac_job
    assert "set -o pipefail" in mac_job
    assert 'tee "$RUNNER_TEMP/xcodebuild.log"' in mac_job
    assert ".github/scripts/summarize_xcresult.py" in mac_job
    assert "$GITHUB_STEP_SUMMARY" in mac_job
    assert "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9" in mac_job
    assert "name: mac-app-test-results" in mac_job
    assert "retention-days: 14" in mac_job
    assert "${{ runner.temp }}/oMLX.xcresult" in mac_job
    assert "${{ runner.temp }}/xcodebuild.log" in mac_job
    assert mac_job.count("if: always()") >= 2

    gate_match = re.search(
        r"^  mac-app-build:\n(?P<body>.*?)(?=^  [a-z0-9_-]+:\n|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert gate_match is not None
    gate_job = gate_match.group("body")
    assert "needs: [changes, mac-app-build-run]" in gate_job
    assert "if: always()" in gate_job
