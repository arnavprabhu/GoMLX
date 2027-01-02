# SPDX-License-Identifier: Apache-2.0
"""Diff-scoped and targeted Ruff, Black, and Mypy runner."""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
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
    repo_root: Path,
    rel_path: str,
    exclude_patterns: list[str],
    *,
    require_on_disk: bool = True,
) -> str | None:
    normalized = PurePosixPath(rel_path).as_posix()
    if not normalized.endswith(".py"):
        return None
    if is_excluded(normalized, exclude_patterns):
        return None
    if require_on_disk and not (repo_root / normalized).is_file():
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
        rel_path = _filter_python_path(
            repo_root, parts[-1], exclude_patterns, require_on_disk=not staged
        )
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
                "--no-color",
                "--diff-filter=CMR",
                *diff_args,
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


def _normalize_staged_text(text: str, staged_root: Path | None) -> str:
    if staged_root is None or not text:
        return text
    prefixes = {
        f"{staged_root}{os.sep}",
        f"{staged_root.as_posix()}/",
        f"{staged_root.resolve()}{os.sep}",
        f"{staged_root.resolve().as_posix()}/",
    }
    normalized = text
    for prefix in prefixes:
        normalized = normalized.replace(prefix, "")
    return normalized


@contextmanager
def _materialize_staged_files(repo_root: Path, files: list[str]) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="gomlx-staged-") as tmp_dir:
        staged_root = Path(tmp_dir).resolve()
        for rel_path in files:
            proc = subprocess.run(
                ["git", "-c", "core.quotepath=false", "show", f":{rel_path}"],
                cwd=repo_root,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                stderr = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(stderr or f"git show :{rel_path} failed")
            dest = staged_root / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(proc.stdout)
        yield staged_root


def _mypy_env_with_repo_root(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("MYPYPATH")
    env["MYPYPATH"] = (
        f"{repo_root}{os.pathsep}{existing}" if existing else str(repo_root)
    )
    return env


def run_ruff(
    repo_root: Path, scope: DiffScope, *, staged_root: Path | None = None
) -> int:
    """Run Ruff on changed files and fail on violations in full or modified lines."""
    files = scope.all_files
    if not files:
        return 0
    check_root = staged_root if staged_root is not None else repo_root
    config_args: list[str] = []
    if staged_root is not None:
        pyproject = repo_root / "pyproject.toml"
        if pyproject.is_file():
            config_args = ["--config", str(pyproject)]
    proc = subprocess.run(
        ["ruff", "check", *config_args, "--output-format=json", "--", *files],
        cwd=check_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.stderr:
        sys.stderr.write(_normalize_staged_text(proc.stderr, staged_root))
    if proc.returncode not in (0, 1):
        if proc.stdout:
            sys.stderr.write(_normalize_staged_text(proc.stdout, staged_root))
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
        rel_path = _normalize_repo_path(check_root, filename)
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


def run_black(
    repo_root: Path, scope: DiffScope, *, staged_root: Path | None = None
) -> int:
    """Run Black in check mode on full files and modified line ranges."""
    check_root = staged_root if staged_root is not None else repo_root
    config_args: list[str] = []
    if staged_root is not None:
        pyproject = repo_root / "pyproject.toml"
        if pyproject.is_file():
            config_args = ["--config", str(pyproject)]
    failed = False
    if scope.full_files:
        proc = subprocess.run(
            ["black", *config_args, "--check", "--diff", "--", *scope.full_files],
            cwd=check_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            failed = True
            if proc.stdout:
                sys.stdout.write(_normalize_staged_text(proc.stdout, staged_root))
            if proc.stderr:
                sys.stderr.write(_normalize_staged_text(proc.stderr, staged_root))

    for rel_path, ranges in sorted(scope.modified_ranges.items()):
        if not ranges:
            continue
        range_args = [f"--line-ranges={start}-{end}" for start, end in ranges]
        proc = subprocess.run(
            ["black", *config_args, "--check", "--diff", *range_args, "--", rel_path],
            cwd=check_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            if proc.returncode == 1:
                # Black's --line-ranges can emit false-positive blank-line diffs
                # at range boundaries (e.g. an added import right before two
                # blank lines preceding a top-level def/class) even when the
                # entire file is already canonically formatted.
                full_proc = subprocess.run(
                    ["black", *config_args, "--check", "--quiet", "--", rel_path],
                    cwd=check_root,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if full_proc.returncode == 0:
                    continue
            failed = True
            if proc.stdout:
                sys.stdout.write(_normalize_staged_text(proc.stdout, staged_root))
            if proc.stderr:
                sys.stderr.write(_normalize_staged_text(proc.stderr, staged_root))

    return 1 if failed else 0


def run_mypy(
    repo_root: Path, scope: DiffScope, *, staged_root: Path | None = None
) -> int:
    """Run Mypy on changed files and fail on errors in full or modified lines."""
    files = scope.all_files
    if not files:
        return 0

    base_args = [
        "mypy",
        "--explicit-package-bases",
        "--follow-imports=silent",
        "--show-column-numbers",
        "--show-error-codes",
        "--no-error-summary",
    ]
    invocations: list[tuple[list[str], Path, dict[str, str] | None, Path]] = []
    if staged_root is None:
        invocations.append(([*base_args, "--", *files], repo_root, None, repo_root))
    else:
        existing_files = [f for f in files if (repo_root / f).is_file()]
        deleted_files = [f for f in files if not (repo_root / f).is_file()]
        if existing_files:
            shadow_args: list[str] = []
            for rel_path in existing_files:
                shadow_args.extend(
                    ["--shadow-file", rel_path, str(staged_root / rel_path)]
                )
            invocations.append(
                (
                    [*base_args, *shadow_args, "--", *existing_files],
                    repo_root,
                    None,
                    repo_root,
                )
            )
        if deleted_files:
            config_args: list[str] = []
            pyproject = repo_root / "pyproject.toml"
            if pyproject.is_file():
                config_args = ["--config-file", str(pyproject)]
            invocations.append(
                (
                    [*base_args, *config_args, "--", *deleted_files],
                    staged_root,
                    _mypy_env_with_repo_root(repo_root),
                    staged_root,
                )
            )

    full_set = set(scope.full_files)
    output_lines: list[str] = []
    error_count = 0

    for cmd, cwd, env, path_root in invocations:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.stderr:
            sys.stderr.write(_normalize_staged_text(proc.stderr, staged_root))
        if proc.returncode not in (0, 1):
            if proc.stdout:
                sys.stderr.write(_normalize_staged_text(proc.stdout, staged_root))
            return proc.returncode or 1

        last_included: tuple[str, int | None] | None = None
        for raw_line in proc.stdout.splitlines():
            clean_line = _normalize_staged_text(raw_line, staged_root)
            line_match = MYPY_LINE_RE.match(clean_line)
            file_match = None if line_match else MYPY_FILE_RE.match(clean_line)
            if line_match:
                rel_path = _normalize_repo_path(path_root, line_match.group("path"))
                line_num: int | None = int(line_match.group("line"))
                severity = line_match.group("severity")
            elif file_match:
                rel_path = _normalize_repo_path(path_root, file_match.group("path"))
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
                    output_lines.append(clean_line)
                    error_count += 1
                    last_included = (rel_path, line_num)
                else:
                    last_included = None
            elif severity == "note" and last_included == (rel_path, line_num):
                output_lines.append(clean_line)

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
    staging_ctx = (
        _materialize_staged_files(repo_root, scope.all_files)
        if args.staged
        else nullcontext(None)
    )
    with staging_ctx as staged_root:
        for check in checks:
            if check == "ruff":
                rc = run_ruff(repo_root, scope, staged_root=staged_root)
            elif check == "black":
                rc = run_black(repo_root, scope, staged_root=staged_root)
            else:
                rc = run_mypy(repo_root, scope, staged_root=staged_root)
            if rc != 0:
                exit_code = rc
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
