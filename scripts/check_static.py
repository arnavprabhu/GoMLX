# SPDX-License-Identifier: Apache-2.0
"""Diff-scoped and targeted Ruff, Black, and Mypy runner."""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

ZERO_SHA = "0" * 40
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
MYPY_LINE_RE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+)(?::\d+)?: (?P<severity>error|note): (?P<msg>.*)$"
)
MYPY_FILE_RE = re.compile(r"^(?P<path>.+?): (?P<severity>error|note): (?P<msg>.*)$")


@dataclass
class DiffScope:
    """Changed Python files split into full-file and line-range checks."""

    full_files: list[str] = field(default_factory=list)
    modified_ranges: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    @property
    def all_files(self) -> list[str]:
        """Return sorted unique Python paths to inspect."""
        return sorted(set(self.full_files) | set(self.modified_ranges))


def load_exclude_patterns(repo_root: Path) -> list[str]:
    """Read Ruff extend-exclude patterns from pyproject.toml."""
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file():
        return ["omlx/patches/*/vendor"]
    with pyproject.open("rb") as fh:
        data = tomllib.load(fh)
    ruff_cfg = data.get("tool", {}).get("ruff", {})
    raw = ruff_cfg.get("extend-exclude", ["omlx/patches/*/vendor"])
    return [str(pattern) for pattern in raw]


def is_excluded(rel_path: str, exclude_patterns: list[str]) -> bool:
    """Return True when rel_path matches any configured exclude glob."""
    normalized = PurePosixPath(rel_path).as_posix()
    for pattern in exclude_patterns:
        trimmed = pattern.rstrip("/")
        if fnmatch.fnmatch(normalized, trimmed) or fnmatch.fnmatch(
            normalized, f"{trimmed}/*"
        ):
            return True
    return False


def parse_changed_line_ranges(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Parse unified-0 git diff output into inclusive 1-based line ranges."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    current_path: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:]
            if target == "/dev/null":
                current_path = None
            elif target.startswith("b/"):
                current_path = target[2:]
            else:
                current_path = target
            continue
        if current_path is None:
            continue
        match = HUNK_RE.match(line)
        if not match:
            continue
        start = int(match.group(1))
        count = 1 if match.group(2) is None else int(match.group(2))
        if count > 0:
            ranges.setdefault(current_path, []).append((start, start + count - 1))
    return ranges


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def _rev_parse(rev: str, cwd: Path) -> str | None:
    proc = _run_git(["rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"], cwd)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _rev_exists(rev: str, cwd: Path) -> bool:
    return _rev_parse(rev, cwd) is not None


def _parents(rev: str, cwd: Path) -> list[str]:
    proc = _run_git(["rev-list", "--parents", "-n", "1", rev], cwd)
    if proc.returncode != 0:
        return []
    parts = proc.stdout.split()
    return parts[1:] if parts else []


def _is_ancestor(ancestor: str, descendant: str, cwd: Path) -> bool:
    proc = _run_git(["merge-base", "--is-ancestor", ancestor, descendant], cwd)
    return proc.returncode == 0


def _branch_base(head: str, cwd: Path) -> str | None:
    head_sha = _rev_parse(head, cwd)
    for ref in ("origin/main", "main"):
        ref_sha = _rev_parse(ref, cwd)
        if ref_sha is None or ref_sha == head_sha:
            continue
        mb = _run_git(["merge-base", ref, head], cwd)
        if mb.returncode == 0 and mb.stdout.strip():
            return mb.stdout.strip()
    return None


def _resolve_local_base(cwd: Path) -> str:
    for ref in ("origin/main", "main"):
        if _rev_exists(ref, cwd):
            mb = _run_git(["merge-base", ref, "HEAD"], cwd)
            if mb.returncode == 0 and mb.stdout.strip():
                return mb.stdout.strip()
    return "HEAD"


def _resolve_explicit_base(base: str, head: str, cwd: Path) -> str | None:
    if base == ZERO_SHA or not _rev_exists(base, cwd):
        branch_base = _branch_base(head, cwd)
        if branch_base is not None:
            return branch_base
        return _rev_parse(f"{head}~1", cwd)

    mb = _run_git(["merge-base", base, head], cwd)
    if mb.returncode != 0 or not mb.stdout.strip():
        return base
    resolved = mb.stdout.strip()
    if len(_parents(head, cwd)) >= 2:
        advanced = _branch_base(head, cwd)
        if (
            advanced is not None
            and advanced != resolved
            and _is_ancestor(resolved, advanced, cwd)
        ):
            resolved = advanced
    return resolved


def _filter_python_path(
    repo_root: Path, rel_path: str, exclude_patterns: list[str]
) -> str | None:
    normalized = PurePosixPath(rel_path).as_posix()
    if not normalized.endswith(".py"):
        return None
    if is_excluded(normalized, exclude_patterns):
        return None
    if not (repo_root / normalized).is_file():
        return None
    return normalized


def collect_diff_scope(
    repo_root: Path,
    base: str | None,
    head: str | None,
    exclude_patterns: list[str],
    *,
    staged: bool = False,
) -> DiffScope:
    """Compute newly added Python files and modified line ranges from git diff."""
    scope = DiffScope()
    if staged:
        diff_args = ["--cached"]
        include_untracked = False
    elif base is not None:
        effective_head = head or "HEAD"
        resolved_base = _resolve_explicit_base(base, effective_head, repo_root)
        if resolved_base is None:
            tree = _run_git(
                [
                    "diff-tree",
                    "--no-commit-id",
                    "--name-only",
                    "-r",
                    "--root",
                    effective_head,
                ],
                repo_root,
            )
            if tree.returncode != 0:
                raise RuntimeError(tree.stderr.strip() or "git diff-tree failed")
            for raw_path in tree.stdout.splitlines():
                kept = _filter_python_path(repo_root, raw_path, exclude_patterns)
                if kept is not None:
                    scope.full_files.append(kept)
            scope.full_files.sort()
            return scope
        diff_args = [f"{resolved_base}...{effective_head}"]
        include_untracked = False
    else:
        resolved_base = _resolve_local_base(repo_root)
        diff_args = [resolved_base]
        include_untracked = True

    status_proc = _run_git(
        ["diff", "--name-status", "--diff-filter=ACMR", *diff_args],
        repo_root,
    )
    if status_proc.returncode != 0:
        raise RuntimeError(
            status_proc.stderr.strip() or "git diff --name-status failed"
        )

    full_set: set[str] = set()
    modified_candidates: list[str] = []
    for line in status_proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0]
        rel_path = _filter_python_path(repo_root, parts[-1], exclude_patterns)
        if rel_path is None:
            continue
        if status.startswith("A"):
            full_set.add(rel_path)
        else:
            modified_candidates.append(rel_path)

    if include_untracked:
        untracked = _run_git(
            ["ls-files", "--others", "--exclude-standard", "--", "*.py"],
            repo_root,
        )
        if untracked.returncode != 0:
            raise RuntimeError(untracked.stderr.strip() or "git ls-files failed")
        for raw_path in untracked.stdout.splitlines():
            kept = _filter_python_path(repo_root, raw_path, exclude_patterns)
            if kept is not None:
                full_set.add(kept)

    if modified_candidates:
        diff_proc = _run_git(
            [
                "diff",
                "--unified=0",
                "--diff-filter=CMR",
                *diff_args,
                "--",
                *modified_candidates,
            ],
            repo_root,
        )
        if diff_proc.returncode != 0:
            raise RuntimeError(
                diff_proc.stderr.strip() or "git diff --unified=0 failed"
            )
        parsed = parse_changed_line_ranges(diff_proc.stdout)
        for path in modified_candidates:
            file_ranges = parsed.get(path)
            if file_ranges and path not in full_set:
                scope.modified_ranges[path] = file_ranges

    scope.full_files = sorted(full_set)
    return scope


def collect_target_scope(
    repo_root: Path, paths: list[str], exclude_patterns: list[str]
) -> DiffScope:
    """Collect explicit target Python files or directories for full checking."""
    full_set: set[str] = set()
    root_resolved = repo_root.resolve()
    for raw in paths:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        resolved = candidate.resolve()
        if resolved.is_dir():
            for py_file in resolved.rglob("*.py"):
                rel = py_file.resolve().relative_to(root_resolved).as_posix()
                if not is_excluded(rel, exclude_patterns):
                    full_set.add(rel)
        elif resolved.is_file():
            rel = resolved.relative_to(root_resolved).as_posix()
            if rel.endswith(".py") and not is_excluded(rel, exclude_patterns):
                full_set.add(rel)
        else:
            raise FileNotFoundError(f"Path not found: {raw}")
    return DiffScope(full_files=sorted(full_set))


def _normalize_repo_path(repo_root: Path, raw_path: str) -> str:
    path = Path(raw_path)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()
    return PurePosixPath(raw_path.replace("\\", "/")).as_posix()


def _overlaps_any(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start <= r_end and end >= r_start for r_start, r_end in ranges)


def _line_in_ranges(line: int, ranges: list[tuple[int, int]]) -> bool:
    return any(r_start <= line <= r_end for r_start, r_end in ranges)


def run_ruff(repo_root: Path, scope: DiffScope) -> int:
    """Run Ruff on changed files and fail on violations in full or modified lines."""
    files = scope.all_files
    if not files:
        return 0
    proc = subprocess.run(
        ["ruff", "check", "--output-format=json", "--", *files],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode not in (0, 1):
        if proc.stdout:
            sys.stderr.write(proc.stdout)
        return proc.returncode or 1

    raw_items = json.loads(proc.stdout or "[]")
    if not isinstance(raw_items, list):
        sys.stderr.write("Unexpected Ruff JSON output\n")
        return 1

    full_set = set(scope.full_files)
    violations: list[str] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        filename = item.get("filename")
        location = item.get("location")
        end_location = item.get("end_location")
        if not isinstance(filename, str) or not isinstance(location, dict):
            continue
        rel_path = _normalize_repo_path(repo_root, filename)
        start_row = location.get("row")
        col = location.get("column", 1)
        if not isinstance(start_row, int):
            continue
        raw_end_row = (
            end_location.get("row") if isinstance(end_location, dict) else None
        )
        end_row = raw_end_row if isinstance(raw_end_row, int) else start_row
        in_scope = rel_path in full_set or _overlaps_any(
            start_row, end_row, scope.modified_ranges.get(rel_path, [])
        )
        if in_scope:
            code = item.get("code") or "RUFF"
            message = item.get("message") or ""
            violations.append(f"{rel_path}:{start_row}:{col}: {code} {message}")

    for line in violations:
        print(line)
    return 1 if violations else 0


def run_black(repo_root: Path, scope: DiffScope) -> int:
    """Run Black in check mode on full files and modified line ranges."""
    failed = False
    if scope.full_files:
        proc = subprocess.run(
            ["black", "--check", "--diff", "--", *scope.full_files],
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            failed = True
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)

    for rel_path, ranges in sorted(scope.modified_ranges.items()):
        if not ranges:
            continue
        range_args = [f"--line-ranges={start}-{end}" for start, end in ranges]
        proc = subprocess.run(
            ["black", "--check", "--diff", *range_args, "--", rel_path],
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            failed = True
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)

    return 1 if failed else 0


def run_mypy(repo_root: Path, scope: DiffScope) -> int:
    """Run Mypy on changed files and fail on errors in full or modified lines."""
    files = scope.all_files
    if not files:
        return 0
    proc = subprocess.run(
        [
            "mypy",
            "--explicit-package-bases",
            "--follow-imports=silent",
            "--show-column-numbers",
            "--show-error-codes",
            "--no-error-summary",
            "--",
            *files,
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode not in (0, 1):
        if proc.stdout:
            sys.stderr.write(proc.stdout)
        return proc.returncode or 1

    full_set = set(scope.full_files)
    output_lines: list[str] = []
    error_count = 0
    last_included: tuple[str, int | None] | None = None

    for raw_line in proc.stdout.splitlines():
        line_match = MYPY_LINE_RE.match(raw_line)
        file_match = None if line_match else MYPY_FILE_RE.match(raw_line)
        if line_match:
            rel_path = _normalize_repo_path(repo_root, line_match.group("path"))
            line_num: int | None = int(line_match.group("line"))
            severity = line_match.group("severity")
        elif file_match:
            rel_path = _normalize_repo_path(repo_root, file_match.group("path"))
            line_num = None
            severity = file_match.group("severity")
        else:
            last_included = None
            continue

        if severity == "error":
            in_scope = (
                rel_path in full_set
                or (line_num is None and rel_path in scope.modified_ranges)
                or (
                    line_num is not None
                    and _line_in_ranges(
                        line_num, scope.modified_ranges.get(rel_path, [])
                    )
                )
            )
            if in_scope:
                output_lines.append(raw_line)
                error_count += 1
                last_included = (rel_path, line_num)
            else:
                last_included = None
        elif severity == "note" and last_included == (rel_path, line_num):
            output_lines.append(raw_line)

    for line in output_lines:
        print(line)
    return 1 if error_count > 0 else 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for diff-scoped and targeted static checks."""
    parser = argparse.ArgumentParser(
        description="Run diff-scoped or targeted Ruff, Black, and Mypy checks."
    )
    parser.add_argument(
        "--check",
        choices=("all", "ruff", "black", "mypy"),
        default="all",
        help="Static check to run (default: all).",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Git base commit/ref for diff-scoped checks.",
    )
    parser.add_argument(
        "--head",
        default=None,
        help="Git head commit/ref for diff-scoped checks (used with --base).",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check staged changes in the git index (git diff --cached).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (default: current working directory).",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional file or directory paths to check in full instead of git diff.",
    )
    args = parser.parse_args(argv)

    if args.staged and (args.base is not None or args.head is not None or args.paths):
        parser.error("--staged cannot be combined with --base, --head, or paths")

    repo_root = args.repo_root.resolve()
    exclude_patterns = load_exclude_patterns(repo_root)
    if args.paths:
        scope = collect_target_scope(repo_root, args.paths, exclude_patterns)
    else:
        scope = collect_diff_scope(
            repo_root,
            args.base,
            args.head,
            exclude_patterns,
            staged=args.staged,
        )

    if not scope.all_files:
        print("No changed Python files to check.")
        return 0

    checks = ("ruff", "black", "mypy") if args.check == "all" else (args.check,)
    exit_code = 0
    for check in checks:
        if check == "ruff":
            rc = run_ruff(repo_root, scope)
        elif check == "black":
            rc = run_black(repo_root, scope)
        else:
            rc = run_mypy(repo_root, scope)
        if rc != 0:
            exit_code = rc
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
