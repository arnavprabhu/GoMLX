# SPDX-License-Identifier: Apache-2.0
"""Run Ruff and Mypy on added or modified Python lines in a git diff."""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_MYPY_ERR_RE = re.compile(
    r"^(?P<path>[^:]+):(?P<line>\d+)(?::\d+)?: error: (?P<msg>.*)$"
)
_VENDOR_GLOB = "omlx/patches/*/vendor/*"
_ZERO_SHA = "0" * 40


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    if not ref or ref == _ZERO_SHA:
        return False
    res = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _changed_lines_by_file(
    repo_root: Path,
    base_ref: str,
    head_ref: str,
) -> dict[str, set[int]]:
    diff_spec = f"{base_ref}...{head_ref}"
    res = subprocess.run(
        [
            "git",
            "diff",
            "--no-color",
            "--diff-filter=ACMR",
            "-U0",
            diff_spec,
            "--",
            "*.py",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise RuntimeError(f"git diff failed for {diff_spec}")

    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    for raw_line in res.stdout.splitlines():
        if raw_line.startswith("+++ b/"):
            rel_path = raw_line[6:]
            if (repo_root / rel_path).is_file() and not fnmatch.fnmatch(
                rel_path, _VENDOR_GLOB
            ):
                current_file = rel_path
                changed.setdefault(current_file, set())
            else:
                current_file = None
            continue
        if current_file is None:
            continue
        match = _HUNK_RE.match(raw_line)
        if not match:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count > 0:
            changed[current_file].update(range(start, start + count))

    return {path: lines for path, lines in changed.items() if lines}


def _normalize_path(repo_root: Path, raw_path: str) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve().relative_to(repo_root.resolve()).as_posix()
    return candidate.as_posix()


def _run_ruff(
    repo_root: Path,
    files: list[str],
    changed_lines: dict[str, set[int]] | None,
) -> list[str]:
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--force-exclude",
            "--output-format=json",
            *files,
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if res.returncode not in (0, 1):
        sys.stderr.write(res.stderr or res.stdout)
        raise RuntimeError(f"ruff exited with code {res.returncode}")

    if not res.stdout.strip():
        return []

    raw_items = json.loads(res.stdout)
    if not isinstance(raw_items, list):
        raise RuntimeError("Unexpected JSON output from ruff")

    findings: list[str] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        filename = item.get("filename")
        loc = item.get("location")
        end_loc = item.get("end_location")
        code = item.get("code")
        message = item.get("message")
        if (
            not isinstance(filename, str)
            or not isinstance(loc, dict)
            or not isinstance(end_loc, dict)
            or not isinstance(code, str)
            or not isinstance(message, str)
        ):
            continue
        start_row = loc.get("row")
        start_col = loc.get("column")
        end_row = end_loc.get("row")
        if (
            not isinstance(start_row, int)
            or not isinstance(start_col, int)
            or not isinstance(end_row, int)
        ):
            continue

        rel_path = _normalize_path(repo_root, filename)
        if changed_lines is not None:
            file_lines = changed_lines.get(rel_path)
            if not file_lines:
                continue
            if not any(line in file_lines for line in range(start_row, end_row + 1)):
                continue

        findings.append(f"{rel_path}:{start_row}:{start_col}: {code} {message}")

    return findings


def _run_mypy(
    repo_root: Path,
    files: list[str],
    changed_lines: dict[str, set[int]] | None,
) -> list[str]:
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--explicit-package-bases",
            "--follow-imports=silent",
            "--no-error-summary",
            "--show-column-numbers",
            *files,
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if res.returncode not in (0, 1):
        sys.stderr.write(res.stderr or res.stdout)
        raise RuntimeError(f"mypy exited with code {res.returncode}")

    findings: list[str] = []
    for line in res.stdout.splitlines():
        match = _MYPY_ERR_RE.match(line)
        if not match:
            continue
        rel_path = _normalize_path(repo_root, match.group("path"))
        line_no = int(match.group("line"))
        if changed_lines is not None:
            file_lines = changed_lines.get(rel_path)
            if not file_lines or line_no not in file_lines:
                continue
        findings.append(line)

    return findings


def main(argv: list[str] | None = None) -> int:
    """Entry point for diff-scoped Ruff and Mypy checks."""
    parser = argparse.ArgumentParser(
        description="Run Ruff and Mypy on changed Python lines."
    )
    parser.add_argument(
        "--base",
        default="",
        help="Base git ref/SHA for diffing (e.g. PR base SHA).",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Head git ref/SHA for diffing (default: HEAD).",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    self_rel = Path(__file__).resolve().relative_to(repo_root).as_posix()

    ruff_errors = _run_ruff(repo_root, [self_rel], changed_lines=None)
    mypy_errors = _run_mypy(repo_root, [self_rel], changed_lines=None)

    base_ref = args.base
    if not _git_ref_exists(repo_root, base_ref) and _git_ref_exists(
        repo_root, "HEAD~1"
    ):
        base_ref = "HEAD~1"

    if _git_ref_exists(repo_root, base_ref):
        changed = _changed_lines_by_file(repo_root, base_ref, args.head)
        target_files = sorted(path for path in changed if path != self_rel)
        if target_files:
            ruff_errors.extend(_run_ruff(repo_root, target_files, changed))
            mypy_errors.extend(_run_mypy(repo_root, target_files, changed))

    if ruff_errors:
        print("Ruff errors on changed lines:", file=sys.stderr)
        for err in ruff_errors:
            print(f"  {err}", file=sys.stderr)

    if mypy_errors:
        print("Mypy errors on changed lines:", file=sys.stderr)
        for err in mypy_errors:
            print(f"  {err}", file=sys.stderr)

    if ruff_errors or mypy_errors:
        return 1

    print("Ruff and Mypy checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
