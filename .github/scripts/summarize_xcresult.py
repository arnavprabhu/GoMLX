#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize Xcode .xcresult bundles for GitHub Actions.

Runs `xcrun xcresulttool get build-results` and
`xcrun xcresulttool get test-results summary` on an `.xcresult` bundle,
writes a concise Markdown report to `$GITHUB_STEP_SUMMARY`, and emits
GitHub Actions `::error::` annotations for top build errors or test
failures. Falls back gracefully to the tail of `xcodebuild.log` when the
`.xcresult` bundle is missing, incomplete, or yields no failure details.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

_DEFAULT_MAX_ANNOTATIONS = 10
_DEFAULT_TAIL_LINES = 40
_DEFAULT_XCRESULTTOOL_TIMEOUT_S = 60
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_XCODEBUILD_ERROR_LINE_RE = re.compile(
    r"(?:^|\s)(?:error:|fatal error:|Testing failed:|\*\* TEST FAILED \*\*|\*\* BUILD FAILED \*\*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BuildIssue:
    """Single build error extracted from `xcresulttool get build-results`."""

    issue_type: str
    message: str
    file_path: str | None = None
    line: int | None = None


@dataclass(frozen=True)
class TestFailure:
    """Single test failure extracted from `xcresulttool get test-results summary`."""

    target: str
    test_name: str
    message: str


@dataclass(frozen=True)
class BuildSummary:
    """Parsed subset of `xcresulttool get build-results`."""

    status: str
    error_count: int
    warning_count: int
    analyzer_warning_count: int
    errors: tuple[BuildIssue, ...]


@dataclass(frozen=True)
class TestSummary:
    """Parsed subset of `xcresulttool get test-results summary`."""

    result: str
    total_tests: int
    passed_tests: int
    failed_tests: int
    skipped_tests: int
    expected_failures: int
    failures: tuple[TestFailure, ...]


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _as_str(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def _escape_annotation_value(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_annotation_property(text: str) -> str:
    return _escape_annotation_value(text).replace(":", "%3A").replace(",", "%2C")


def _escape_markdown_cell(text: str) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub("", text).strip()
    cleaned = re.sub(r"\r\n|\r|\n", "<br>", cleaned)
    return cleaned.replace("|", "\\|")


def _format_annotation(
    message: str,
    *,
    file_path: str | None = None,
    line: int | None = None,
    title: str | None = None,
) -> str:
    props: list[str] = []
    if file_path:
        props.append(f"file={_escape_annotation_property(file_path)}")
    if line is not None and line > 0:
        props.append(f"line={line}")
    if title:
        props.append(f"title={_escape_annotation_property(title)}")
    header = f"::error {','.join(props)}::" if props else "::error::"
    single_line = _ANSI_ESCAPE_RE.sub("", message).strip()
    return f"{header}{_escape_annotation_value(single_line)}"


def _relativize_path(raw_path: str, repo_root: Path | None) -> str:
    if not raw_path:
        return ""
    if repo_root is not None:
        try:
            rel = Path(raw_path).resolve().relative_to(repo_root.resolve())
            return rel.as_posix()
        except (OSError, ValueError):
            pass
    # Handle GitHub Actions checkout paths like /Users/runner/work/<repo>/<repo>/...
    marker = "/apps/omlx-mac/"
    if marker in raw_path:
        return raw_path[raw_path.index(marker) + 1 :]
    return raw_path


def parse_source_url(
    source_url: str | None, repo_root: Path | None = None
) -> tuple[str | None, int | None]:
    """Parse an Xcode DocumentLocation `sourceURL` into (relative_path, 1-based line)."""
    if not source_url:
        return None, None
    parsed = urlparse(source_url)
    path_str = unquote(parsed.path) if parsed.scheme == "file" else source_url
    file_path = _relativize_path(path_str, repo_root) if path_str else None

    line: int | None = None
    if parsed.fragment:
        params = parse_qs(parsed.fragment)
        raw_line = params.get("StartingLineNumber", [None])[0]
        if raw_line is not None:
            try:
                parsed_line = int(raw_line)
                # Xcode DocumentLocation StartingLineNumber is 0-indexed.
                line = parsed_line + 1 if parsed_line >= 0 else None
            except ValueError:
                line = None
    return file_path or None, line


def run_xcresulttool(
    subcommand: Sequence[str],
    xcresult_path: Path,
    *,
    timeout_s: int = _DEFAULT_XCRESULTTOOL_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run `xcrun xcresulttool <subcommand> --path <xcresult_path>` and parse JSON."""
    cmd = ["xcrun", "xcresulttool", *subcommand, "--path", str(xcresult_path)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except FileNotFoundError:
        return None, "`xcrun` is not available on PATH."
    except subprocess.TimeoutExpired:
        return None, f"`{' '.join(cmd)}` timed out after {timeout_s}s."
    except OSError as exc:
        return None, f"Failed to execute `xcrun xcresulttool`: {exc}"

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        if len(detail) > 300:
            detail = detail[:300] + "..."
        return (
            None,
            f"`xcresulttool {' '.join(subcommand)}` exited with {proc.returncode}"
            + (f": {detail}" if detail else "."),
        )

    raw = proc.stdout.strip()
    if not raw:
        return None, f"`xcresulttool {' '.join(subcommand)}` produced empty output."

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON from `xcresulttool {' '.join(subcommand)}`: {exc}"

    if not isinstance(data, dict):
        return (
            None,
            f"Unexpected JSON root type from `xcresulttool {' '.join(subcommand)}`.",
        )
    return data, None


def parse_build_results(
    data: dict[str, Any], repo_root: Path | None = None
) -> BuildSummary:
    """Extract structured build status and errors from `build-results` JSON."""
    raw_errors = data.get("errors")
    issues: list[BuildIssue] = []
    if isinstance(raw_errors, list):
        for entry in raw_errors:
            if not isinstance(entry, dict):
                continue
            issue_type = _as_str(entry.get("issueType"), "Build Error").strip()
            message = _as_str(entry.get("message")).strip()
            if not message:
                continue
            file_path, line = parse_source_url(
                _as_str(entry.get("sourceURL")) or None, repo_root=repo_root
            )
            issues.append(
                BuildIssue(
                    issue_type=issue_type or "Build Error",
                    message=message,
                    file_path=file_path,
                    line=line,
                )
            )

    error_count = _as_int(data.get("errorCount"), len(issues))
    if error_count < len(issues):
        error_count = len(issues)

    return BuildSummary(
        status=_as_str(data.get("status"), "unknown"),
        error_count=error_count,
        warning_count=_as_int(data.get("warningCount"), 0),
        analyzer_warning_count=_as_int(data.get("analyzerWarningCount"), 0),
        errors=tuple(issues),
    )


def parse_test_summary(data: dict[str, Any]) -> TestSummary:
    """Extract structured test counts and failures from `test-results summary` JSON."""
    raw_failures = data.get("testFailures")
    failures: list[TestFailure] = []
    if isinstance(raw_failures, list):
        for entry in raw_failures:
            if not isinstance(entry, dict):
                continue
            target = _as_str(entry.get("targetName"), "UnknownTarget").strip()
            test_name = (
                _as_str(entry.get("testIdentifierString")).strip()
                or _as_str(entry.get("testName")).strip()
                or "UnknownTest"
            )
            message = _as_str(entry.get("failureText"), "Test failed").strip()
            failures.append(
                TestFailure(
                    target=target or "UnknownTarget",
                    test_name=test_name,
                    message=message or "Test failed",
                )
            )

    failed_tests = _as_int(data.get("failedTests"), len(failures))
    if failed_tests < len(failures):
        failed_tests = len(failures)

    return TestSummary(
        result=_as_str(data.get("result"), "Unknown"),
        total_tests=_as_int(data.get("totalTestCount"), 0),
        passed_tests=_as_int(data.get("passedTests"), 0),
        failed_tests=failed_tests,
        skipped_tests=_as_int(data.get("skippedTests"), 0),
        expected_failures=_as_int(data.get("expectedFailures"), 0),
        failures=tuple(failures),
    )


def read_log_tail(log_path: Path | None, tail_lines: int) -> list[str]:
    """Read the last `tail_lines` lines from `xcodebuild.log`."""
    if log_path is None or tail_lines <= 0 or not log_path.is_file():
        return []
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = [_ANSI_ESCAPE_RE.sub("", line) for line in text.splitlines()]
    return lines[-tail_lines:]


def extract_log_error_lines(log_lines: Sequence[str], limit: int) -> list[str]:
    """Pick the most informative error lines from an xcodebuild log tail."""
    if limit <= 0:
        return []
    matches: list[str] = []
    seen: set[str] = set()
    for line in log_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if _XCODEBUILD_ERROR_LINE_RE.search(stripped) and stripped not in seen:
            seen.add(stripped)
            matches.append(stripped)
            if len(matches) >= limit:
                break
    return matches


def build_annotations(
    build: BuildSummary | None,
    tests: TestSummary | None,
    *,
    outcome: str,
    log_tail: Sequence[str],
    max_annotations: int,
) -> list[str]:
    """Generate GitHub Actions `::error::` workflow commands for top failures."""
    if max_annotations <= 0:
        return []

    annotations: list[str] = []

    if build is not None:
        for issue in build.errors:
            if len(annotations) >= max_annotations:
                return annotations
            annotations.append(
                _format_annotation(
                    issue.message,
                    file_path=issue.file_path,
                    line=issue.line,
                    title=issue.issue_type,
                )
            )

    if tests is not None:
        for failure in tests.failures:
            if len(annotations) >= max_annotations:
                return annotations
            annotations.append(
                _format_annotation(
                    f"{failure.test_name}: {failure.message}",
                    title=f"XCTest failure ({failure.target})",
                )
            )

    if annotations:
        return annotations

    failed = (
        outcome == "failure"
        or (
            build is not None
            and (build.status.lower() == "failed" or build.error_count > 0)
        )
        or (
            tests is not None
            and (tests.result.lower() == "failed" or tests.failed_tests > 0)
        )
    )
    if not failed:
        return []

    log_errors = extract_log_error_lines(log_tail, max_annotations)
    if log_errors:
        return [
            _format_annotation(line, title="xcodebuild failure") for line in log_errors
        ]

    return [
        _format_annotation(
            "macOS app build/test failed without structured xcresult errors; "
            "inspect the mac-app-test-results artifact and step summary.",
            title="xcodebuild failure",
        )
    ]


def render_markdown_summary(
    build: BuildSummary | None,
    tests: TestSummary | None,
    *,
    outcome: str,
    notes: Sequence[str],
    log_tail: Sequence[str],
    include_log_tail: bool,
) -> str:
    """Render a concise Markdown summary suitable for `$GITHUB_STEP_SUMMARY`."""
    lines: list[str] = ["## macOS App Build & Test Summary", ""]

    failed = (
        outcome == "failure"
        or (
            build is not None
            and (build.status.lower() == "failed" or build.error_count > 0)
        )
        or (
            tests is not None
            and (tests.result.lower() == "failed" or tests.failed_tests > 0)
        )
    )
    status_label = (
        "Failed"
        if failed
        else ("Succeeded" if outcome == "success" else outcome.capitalize())
    )
    lines.append(f"- **Overall outcome:** {status_label}")
    if build is not None:
        lines.append(
            f"- **Build:** {build.status} "
            f"({build.error_count} errors, {build.warning_count} warnings, "
            f"{build.analyzer_warning_count} analyzer warnings)"
        )
    if tests is not None:
        lines.append(
            f"- **Tests:** {tests.result} "
            f"({tests.passed_tests}/{tests.total_tests} passed, "
            f"{tests.failed_tests} failed, {tests.skipped_tests} skipped, "
            f"{tests.expected_failures} expected failures)"
        )
    for note in notes:
        lines.append(f"- **Note:** {note}")
    lines.append("")

    if build is not None and build.errors:
        lines.append(f"### Build Errors ({len(build.errors)})")
        lines.append("")
        lines.append("| Type | Location | Message |")
        lines.append("| --- | --- | --- |")
        for issue in build.errors:
            if issue.file_path and issue.line is not None:
                location = f"`{issue.file_path}:{issue.line}`"
            elif issue.file_path:
                location = f"`{issue.file_path}`"
            else:
                location = "-"
            lines.append(
                f"| {_escape_markdown_cell(issue.issue_type)} "
                f"| {location} "
                f"| {_escape_markdown_cell(issue.message)} |"
            )
        lines.append("")

    if tests is not None and tests.failures:
        lines.append(f"### Failing Tests ({len(tests.failures)})")
        lines.append("")
        lines.append("| Target | Test | Failure |")
        lines.append("| --- | --- | --- |")
        for failure in tests.failures:
            lines.append(
                f"| {_escape_markdown_cell(failure.target)} "
                f"| `{_escape_markdown_cell(failure.test_name)}` "
                f"| {_escape_markdown_cell(failure.message)} |"
            )
        lines.append("")

    if include_log_tail:
        lines.append("### `xcodebuild.log` Tail")
        lines.append("")
        if log_tail:
            lines.append("```text")
            lines.extend(log_tail)
            lines.append("```")
        else:
            lines.append("_No `xcodebuild.log` output was available._")
        lines.append("")

    return "\n".join(lines)


def summarize(
    *,
    xcresult_path: Path | None,
    log_path: Path | None,
    outcome: str = "unknown",
    max_annotations: int = _DEFAULT_MAX_ANNOTATIONS,
    tail_lines: int = _DEFAULT_TAIL_LINES,
    repo_root: Path | None = None,
) -> tuple[str, list[str]]:
    """Inspect `.xcresult` (with log fallback) and return (markdown, annotations)."""
    notes: list[str] = []
    build: BuildSummary | None = None
    tests: TestSummary | None = None

    if xcresult_path is not None and xcresult_path.exists():
        build_data, build_err = run_xcresulttool(
            ("get", "build-results"), xcresult_path
        )
        if build_data is not None:
            build = parse_build_results(build_data, repo_root=repo_root)
        elif build_err:
            notes.append(build_err)

        test_data, test_err = run_xcresulttool(
            ("get", "test-results", "summary"), xcresult_path
        )
        if test_data is not None:
            tests = parse_test_summary(test_data)
        elif test_err and (build is None or not build.errors):
            # Build failures often exit before any test results exist; only note
            # when there are no build errors explaining the absence.
            notes.append(test_err)
    else:
        missing_label = (
            str(xcresult_path) if xcresult_path is not None else "oMLX.xcresult"
        )
        notes.append(
            f"Result bundle `{missing_label}` was not found; falling back to `xcodebuild.log`."
        )

    has_structured_failures = bool(
        (build is not None and build.errors) or (tests is not None and tests.failures)
    )
    failed = (
        outcome == "failure"
        or (
            build is not None
            and (build.status.lower() == "failed" or build.error_count > 0)
        )
        or (
            tests is not None
            and (tests.result.lower() == "failed" or tests.failed_tests > 0)
        )
    )
    include_log_tail = (build is None and tests is None) or (
        failed and not has_structured_failures
    )

    log_tail = read_log_tail(log_path, tail_lines) if include_log_tail else []
    markdown = render_markdown_summary(
        build,
        tests,
        outcome=outcome,
        notes=notes,
        log_tail=log_tail,
        include_log_tail=include_log_tail,
    )
    annotations = build_annotations(
        build,
        tests,
        outcome=outcome,
        log_tail=log_tail,
        max_annotations=max_annotations,
    )
    return markdown, annotations


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize an Xcode .xcresult bundle for GitHub Actions."
    )
    parser.add_argument(
        "--xcresult",
        type=Path,
        default=None,
        help="Path to the .xcresult bundle.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Path to xcodebuild.log for fallback tail output.",
    )
    parser.add_argument(
        "--summary-file",
        default=os.environ.get("GITHUB_STEP_SUMMARY", ""),
        help="Path to append Markdown summary (defaults to $GITHUB_STEP_SUMMARY).",
    )
    parser.add_argument(
        "--outcome",
        default="unknown",
        help="Step outcome from GitHub Actions (e.g. success, failure, cancelled).",
    )
    parser.add_argument(
        "--max-annotations",
        type=int,
        default=_DEFAULT_MAX_ANNOTATIONS,
        help=f"Maximum ::error:: annotations to emit (default: {_DEFAULT_MAX_ANNOTATIONS}).",
    )
    parser.add_argument(
        "--tail-lines",
        type=int,
        default=_DEFAULT_TAIL_LINES,
        help=f"Number of lines to include on log fallback (default: {_DEFAULT_TAIL_LINES}).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root used to relativize sourceURL paths.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    markdown, annotations = summarize(
        xcresult_path=args.xcresult,
        log_path=args.log,
        outcome=args.outcome,
        max_annotations=args.max_annotations,
        tail_lines=args.tail_lines,
        repo_root=args.repo_root,
    )

    if args.summary_file:
        summary_path = Path(args.summary_file)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("a", encoding="utf-8") as handle:
            handle.write(markdown)
            if not markdown.endswith("\n"):
                handle.write("\n")
    else:
        sys.stdout.write(markdown)
        if not markdown.endswith("\n"):
            sys.stdout.write("\n")

    for annotation in annotations:
        print(annotation)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
