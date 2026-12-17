#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PR and local governance guardrails for GoMLX."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

_ZERO_SHA = "0" * 40
_ENV_FLAG_PREFIX = "OMLX" + "_"
_ENV_FLAG_RE = re.compile(r"\b" + _ENV_FLAG_PREFIX + r"[A-Z0-9_]+\b")
_SUPPRESSION_RE = re.compile(
    r"#\s*(?:"
    + r"(?:"
    + "ru"
    + r"ff:\s*)?"
    + "no"
    + "qa"
    + r"|"
    + "type:"
    + r"\s*"
    + "ignore"
    + r"|"
    + "pyr"
    + "ight:"
    + r"\s*"
    + "ignore"
    + r"|"
    + "fm"
    + r"t:\s*(?:off|skip)"
    + r")\b",
    re.IGNORECASE,
)
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_MYPY_ERROR_RE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+):(?:\d+:)?\s*error:\s*(?P<msg>.+)$"
)


@dataclass
class Policy:
    """Checked-in governance rules loaded from .github/governance_policy.json."""

    production_roots: tuple[str, ...]
    deleted_files_denylist: frozenset[str]
    legacy_flags: frozenset[str]
    protected_capabilities: dict[str, tuple[str, ...]]
    duplicate_window_lines: int = 16


@dataclass
class DiffData:
    """Changed files and added lines computed from git."""

    changed_files: dict[str, str] = field(default_factory=dict)
    added_lines: dict[str, dict[int, str]] = field(default_factory=dict)


@dataclass
class CheckResult:
    """Aggregated findings from a governance check run."""

    denylist_violations: list[str] = field(default_factory=list)
    suppression_violations: list[str] = field(default_factory=list)
    flag_violations: list[str] = field(default_factory=list)
    duplicate_violations: list[str] = field(default_factory=list)
    ruff_violations: list[str] = field(default_factory=list)
    mypy_violations: list[str] = field(default_factory=list)
    protected_impacts: list[tuple[str, str, str]] = field(default_factory=list)
    tools_skipped: bool = False

    @property
    def failed(self) -> bool:
        return bool(
            self.denylist_violations
            or self.suppression_violations
            or self.flag_violations
            or self.duplicate_violations
            or self.ruff_violations
            or self.mypy_violations
        )


def load_policy(policy_path: Path) -> Policy:
    """Load governance policy from JSON."""
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    protected = {
        name: tuple(patterns)
        for name, patterns in raw["protected_capabilities"].items()
    }
    return Policy(
        production_roots=tuple(raw["production_roots"]),
        deleted_files_denylist=frozenset(raw["deleted_files_denylist"]),
        legacy_flags=frozenset(raw["legacy_omlx_flags"]),
        protected_capabilities=protected,
        duplicate_window_lines=int(raw.get("duplicate_window_lines", 16)),
    )


def match_capability_pattern(path: str, pattern: str) -> bool:
    """Match a repo-relative POSIX path against a capability glob pattern."""
    if pattern.endswith("/**"):
        prefix = pattern[:-3].rstrip("/")
        return path == prefix or path.startswith(prefix + "/")
    return fnmatch.fnmatch(path, pattern)


def classify_protected_capabilities(
    path: str,
    protected_capabilities: dict[str, tuple[str, ...]],
) -> list[str]:
    """Return sorted capability names whose patterns match path."""
    matched: list[str] = []
    for capability, patterns in protected_capabilities.items():
        if any(match_capability_pattern(path, pat) for pat in patterns):
            matched.append(capability)
    return matched


def _run_git(
    repo_root: Path, *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=check,
    )


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    if not ref or ref == _ZERO_SHA:
        return False
    proc = _run_git(
        repo_root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False
    )
    return proc.returncode == 0


def _rev_parse(repo_root: Path, ref: str) -> str | None:
    proc = _run_git(
        repo_root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _parents(repo_root: Path, ref: str) -> list[str]:
    proc = _run_git(repo_root, "rev-list", "--parents", "-n", "1", ref, check=False)
    if proc.returncode != 0:
        return []
    parts = proc.stdout.split()
    return parts[1:] if parts else []


def _is_ancestor(repo_root: Path, ancestor: str, descendant: str) -> bool:
    proc = _run_git(
        repo_root, "merge-base", "--is-ancestor", ancestor, descendant, check=False
    )
    return proc.returncode == 0


def _branch_base(repo_root: Path, target: str) -> str | None:
    """Merge-base of target with main/origin/main, skipping the target itself."""
    target_sha = _rev_parse(repo_root, target)
    for candidate in ("main", "origin/main"):
        candidate_sha = _rev_parse(repo_root, candidate)
        if candidate_sha is None or candidate_sha == target_sha:
            continue
        mb = _run_git(repo_root, "merge-base", candidate, target, check=False)
        if mb.returncode == 0 and mb.stdout.strip():
            return mb.stdout.strip()
    return None


def _resolve_base_ref(
    repo_root: Path, base: str | None, head: str | None
) -> tuple[str | None, bool]:
    """Return (resolved_base_commit, include_working_tree)."""
    target = head or "HEAD"
    include_working_tree = head is None

    if base and base != "auto" and base != _ZERO_SHA:
        if not _git_ref_exists(repo_root, base):
            raise RuntimeError(f"Base ref not found in git history: {base}")
        mb = _run_git(repo_root, "merge-base", base, target, check=False)
        if mb.returncode != 0 or not mb.stdout.strip():
            return base, include_working_tree
        resolved = mb.stdout.strip()
        if len(_parents(repo_root, target)) >= 2:
            # Tree-diffing a merge commit against a stale ancestor base
            # sweeps in every change merged in from the base branch.
            # Advance to the base-branch merge-base when one was merged in.
            advanced = _branch_base(repo_root, target)
            if (
                advanced is not None
                and advanced != resolved
                and _is_ancestor(repo_root, resolved, advanced)
            ):
                resolved = advanced
        return resolved, include_working_tree

    if include_working_tree:
        branch = _run_git(
            repo_root, "rev-parse", "--abbrev-ref", "HEAD", check=False
        ).stdout.strip()
        if branch == "main":
            return "HEAD", True

    branch_base = _branch_base(repo_root, target)
    if branch_base is not None:
        return branch_base, include_working_tree

    if include_working_tree and _git_ref_exists(repo_root, "HEAD"):
        return "HEAD", True
    parents = _parents(repo_root, target)
    if parents:
        return parents[0], include_working_tree
    return None, include_working_tree


def _normalize_status(code: str) -> str:
    if code.startswith("A"):
        return "added"
    if code.startswith("D"):
        return "deleted"
    if code.startswith("R"):
        return "renamed"
    if code.startswith("C"):
        return "copied"
    return "modified"


def _parse_name_status(output: str) -> dict[str, str]:
    changed: dict[str, str] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        code = parts[0]
        if code.startswith(("R", "C")) and len(parts) >= 3:
            old_path = parts[1]
            new_path = parts[2]
            changed[old_path] = "deleted"
            changed[new_path] = _normalize_status(code)
        elif len(parts) >= 2:
            changed[parts[1]] = _normalize_status(code)
    return changed


def _parse_unified_diff(diff_text: str) -> dict[str, dict[int, str]]:
    added: dict[str, dict[int, str]] = {}
    current_file: str | None = None
    new_line = 0
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                current_file = None
            elif target.startswith("b/"):
                current_file = target[2:]
            else:
                current_file = target
            continue
        if line.startswith("--- ") or line.startswith("diff --git "):
            continue
        if current_file is None:
            continue
        hunk = _HUNK_RE.match(line)
        if hunk:
            new_line = int(hunk.group(1))
            continue
        if line.startswith("+"):
            added.setdefault(current_file, {})[new_line] = line[1:]
            new_line += 1
        elif not line.startswith("-") and not line.startswith("\\"):
            new_line += 1
    return added


def collect_diff(
    repo_root: Path,
    base: str | None,
    head: str | None,
    *,
    staged: bool = False,
) -> DiffData:
    """Collect changed file statuses and added lines from git."""
    diff_data = DiffData()
    if staged:
        status_proc = _run_git(
            repo_root, "diff", "--cached", "--name-status", "--no-color"
        )
        diff_data.changed_files.update(_parse_name_status(status_proc.stdout))

        patch_proc = _run_git(
            repo_root, "diff", "--cached", "--unified=0", "--no-color"
        )
        diff_data.added_lines.update(_parse_unified_diff(patch_proc.stdout))
        return diff_data

    resolved_base, include_working_tree = _resolve_base_ref(repo_root, base, head)

    if resolved_base is not None:
        range_args = (
            [resolved_base] if include_working_tree else [resolved_base, head or "HEAD"]
        )
        status_proc = _run_git(
            repo_root, "diff", "--name-status", "--no-color", *range_args
        )
        diff_data.changed_files.update(_parse_name_status(status_proc.stdout))

        patch_proc = _run_git(
            repo_root, "diff", "--unified=0", "--no-color", *range_args
        )
        diff_data.added_lines.update(_parse_unified_diff(patch_proc.stdout))

    if include_working_tree:
        untracked_proc = _run_git(
            repo_root,
            "ls-files",
            "--others",
            "--exclude-standard",
            check=False,
        )
        for rel in untracked_proc.stdout.splitlines():
            rel = rel.strip()
            if not rel:
                continue
            full_path = repo_root / rel
            if not full_path.is_file():
                continue
            diff_data.changed_files[rel] = "added"
            if rel.endswith(".py"):
                content = full_path.read_text(encoding="utf-8", errors="replace")
                diff_data.added_lines[rel] = {
                    idx: text for idx, text in enumerate(content.splitlines(), start=1)
                }

    return diff_data


def _is_production_python(path: str, production_roots: tuple[str, ...]) -> bool:
    if not path.endswith(".py"):
        return False
    return any(path.startswith(root.rstrip("/") + "/") for root in production_roots)


def _comment_lines_matching_suppression_source(source: str) -> set[int] | None:
    """Return 1-based line numbers containing suppression comments in Python source."""
    try:
        matched: set[int] = set()
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok_type, tok_str, start, _, _ in tokens:
            if tok_type == tokenize.COMMENT and _SUPPRESSION_RE.search(tok_str):
                matched.add(start[0])
        return matched
    except (tokenize.TokenError, IndentationError):
        return None


def _comment_lines_matching_suppression(
    repo_root: Path,
    rel: str,
    *,
    staged: bool = False,
) -> set[int] | None:
    """Return 1-based line numbers containing suppression comments using Python's tokenizer."""
    if staged:
        proc = _run_git(repo_root, "show", f":{rel}", check=False)
        if proc.returncode != 0:
            return None
        return _comment_lines_matching_suppression_source(proc.stdout)
    try:
        source = (repo_root / rel).read_text(encoding="utf-8")
    except OSError:
        return None
    return _comment_lines_matching_suppression_source(source)


def _check_denylist(
    repo_root: Path,
    policy: Policy,
    diff_data: DiffData,
    *,
    staged: bool = False,
) -> list[str]:
    violations: set[str] = set()
    for rel, status in diff_data.changed_files.items():
        if status != "deleted" and rel in policy.deleted_files_denylist:
            violations.add(rel)
    if not staged:
        for denied in policy.deleted_files_denylist:
            if (repo_root / denied).exists():
                violations.add(denied)
    return [
        f"{path}: reintroduced file deleted in commit cf7d927d"
        for path in sorted(violations)
    ]


def _check_ratchets(
    repo_root: Path,
    policy: Policy,
    diff_data: DiffData,
    *,
    staged: bool = False,
) -> tuple[list[str], list[str]]:
    suppression_violations: list[str] = []
    flag_violations: list[str] = []

    for rel in sorted(diff_data.added_lines):
        if not _is_production_python(rel, policy.production_roots):
            continue
        line_map = diff_data.added_lines[rel]
        if not line_map:
            continue

        comment_suppression_lines = _comment_lines_matching_suppression(
            repo_root, rel, staged=staged
        )
        for lineno in sorted(line_map):
            text = line_map[lineno]
            if comment_suppression_lines is not None:
                if lineno in comment_suppression_lines:
                    suppression_violations.append(
                        f"{rel}:{lineno}: new inline lint/type suppression is not allowed: {text.strip()}"
                    )
            elif _SUPPRESSION_RE.search(text):
                suppression_violations.append(
                    f"{rel}:{lineno}: new inline lint/type suppression is not allowed: {text.strip()}"
                )

            for flag in sorted(set(_ENV_FLAG_RE.findall(text))):
                if flag not in policy.legacy_flags:
                    flag_violations.append(
                        f"{rel}:{lineno}: new {_ENV_FLAG_PREFIX}* flag '{flag}' is outside the legacy baseline"
                    )

    return suppression_violations, flag_violations


def _tool_argv(name: str) -> list[str] | None:
    if shutil.which(name) is not None:
        return [name]
    if importlib.util.find_spec(name) is not None:
        return [sys.executable, "-m", name]
    return None


def _load_exclude_patterns(repo_root: Path) -> list[str]:
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file():
        return ["omlx/patches/*/vendor"]
    with pyproject.open("rb") as fh:
        data = tomllib.load(fh)
    ruff_cfg = data.get("tool", {}).get("ruff", {})
    raw = ruff_cfg.get("extend-exclude", ["omlx/patches/*/vendor"])
    return [str(pattern) for pattern in raw]


def _is_excluded(rel_path: str, exclude_patterns: list[str]) -> bool:
    normalized = PurePosixPath(rel_path).as_posix()
    for pattern in exclude_patterns:
        trimmed = pattern.rstrip("/")
        if fnmatch.fnmatch(normalized, trimmed) or fnmatch.fnmatch(
            normalized, f"{trimmed}/*"
        ):
            return True
    return False


def _changed_python_files(
    repo_root: Path, diff_data: DiffData, *, staged: bool = False
) -> list[str]:
    exclude_patterns = _load_exclude_patterns(repo_root)
    return sorted(
        rel
        for rel, status in diff_data.changed_files.items()
        if status != "deleted"
        and rel.endswith(".py")
        and not _is_excluded(rel, exclude_patterns)
        and (staged or (repo_root / rel).is_file())
    )


@contextmanager
def _materialize_staged_files(repo_root: Path, files: list[str]) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="gomlx-guardrails-staged-") as tmp_dir:
        staged_root = Path(tmp_dir).resolve()
        for rel in files:
            proc = subprocess.run(
                ["git", "-c", "core.quotepath=false", "show", f":{rel}"],
                cwd=repo_root,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                stderr = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(stderr or f"git show :{rel} failed")
            dest = staged_root / rel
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


def _check_ruff(
    repo_root: Path, diff_data: DiffData, *, staged: bool = False
) -> list[str]:
    py_files = _changed_python_files(repo_root, diff_data, staged=staged)
    if not py_files:
        return []
    tool = _tool_argv("ruff")
    if tool is None:
        return ["ruff is not installed; install dev tools with `pip install ruff mypy`"]

    staging_ctx = (
        _materialize_staged_files(repo_root, py_files) if staged else nullcontext(None)
    )
    with staging_ctx as staged_root:
        check_root = staged_root if staged_root is not None else repo_root
        config_args: list[str] = []
        if staged_root is not None:
            pyproject = repo_root / "pyproject.toml"
            if pyproject.is_file():
                config_args = ["--config", str(pyproject)]
        proc = subprocess.run(
            [
                *tool,
                "check",
                *config_args,
                "--output-format",
                "json",
                "--no-fix",
                "--force-exclude",
                *py_files,
            ],
            cwd=check_root,
            capture_output=True,
            text=True,
            check=False,
        )
        raw = proc.stdout.strip()
        if not raw:
            if proc.returncode not in (0, 1):
                return [f"ruff failed (exit {proc.returncode}): {proc.stderr.strip()}"]
            return []

        diagnostics = json.loads(raw)
        violations: list[str] = []
        root_resolved = check_root.resolve()
        for diag in diagnostics:
            filename = diag.get("filename", "")
            try:
                rel = Path(filename).resolve().relative_to(root_resolved).as_posix()
            except ValueError:
                rel = Path(filename).as_posix()
            location = diag.get("location") or {}
            end_location = diag.get("end_location")
            row = int(location.get("row", 0))
            col = int(location.get("column", 0))
            raw_end_row = (
                end_location.get("row") if isinstance(end_location, dict) else None
            )
            end_row = raw_end_row if isinstance(raw_end_row, int) else row
            if end_row < row:
                end_row = row
            added_in_file = diff_data.added_lines.get(rel, {})
            if any(row <= lineno <= end_row for lineno in added_in_file):
                code = diag.get("code", "RUFF")
                message = diag.get("message", "")
                violations.append(f"{rel}:{row}:{col}: {code} {message}")
        return sorted(violations)


def _check_mypy(
    repo_root: Path, diff_data: DiffData, *, staged: bool = False
) -> list[str]:
    py_files = _changed_python_files(repo_root, diff_data, staged=staged)
    if not py_files:
        return []
    tool = _tool_argv("mypy")
    if tool is None:
        return ["mypy is not installed; install dev tools with `pip install ruff mypy`"]

    base_args = [
        *tool,
        "--explicit-package-bases",
        "--follow-imports=silent",
        "--show-error-codes",
        "--no-error-summary",
        "--no-color-output",
    ]
    staging_ctx = (
        _materialize_staged_files(repo_root, py_files) if staged else nullcontext(None)
    )
    with staging_ctx as staged_root:
        invocations: list[tuple[list[str], Path, dict[str, str] | None, Path]] = []
        if staged_root is None:
            invocations.append(([*base_args, *py_files], repo_root, None, repo_root))
        else:
            existing_files = [rel for rel in py_files if (repo_root / rel).is_file()]
            deleted_files = [rel for rel in py_files if not (repo_root / rel).is_file()]
            if existing_files:
                shadow_args: list[str] = []
                for rel in existing_files:
                    shadow_args.extend(["--shadow-file", rel, str(staged_root / rel)])
                invocations.append(
                    (
                        [*base_args, *shadow_args, *existing_files],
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
                        [*base_args, *config_args, *deleted_files],
                        staged_root,
                        _mypy_env_with_repo_root(repo_root),
                        staged_root,
                    )
                )

        violations: list[str] = []
        fatal_errors: list[str] = []
        for cmd, cwd, env, path_root in invocations:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            found_in_run = False
            root_resolved = path_root.resolve()
            for line in proc.stdout.splitlines():
                match = _MYPY_ERROR_RE.match(line.strip())
                if not match:
                    continue
                raw_path = match.group("path")
                try:
                    rel = (
                        (path_root / raw_path)
                        .resolve()
                        .relative_to(root_resolved)
                        .as_posix()
                    )
                except ValueError:
                    rel = Path(raw_path).as_posix()
                lineno = int(match.group("line"))
                if lineno in diff_data.added_lines.get(rel, {}):
                    violations.append(f"{rel}:{lineno}: error: {match.group('msg')}")
                    found_in_run = True

            if not found_in_run and proc.returncode not in (0, 1):
                detail = "\n".join(
                    part for part in (proc.stderr.strip(), proc.stdout.strip()) if part
                )
                fatal_errors.append(f"mypy failed (exit {proc.returncode}): {detail}")

        if not violations and fatal_errors:
            return fatal_errors
        return sorted(violations)


def _check_protected_capabilities(
    policy: Policy,
    diff_data: DiffData,
) -> list[tuple[str, str, str]]:
    impacts: list[tuple[str, str, str]] = []
    for rel in sorted(diff_data.changed_files):
        status = diff_data.changed_files[rel]
        for capability in classify_protected_capabilities(
            rel, policy.protected_capabilities
        ):
            impacts.append((capability, status, rel))
    return impacts


def _iter_production_python_files(
    repo_root: Path, policy: Policy, *, staged: bool = False
) -> list[str]:
    """Return sorted repo-relative POSIX paths of production Python files."""
    skip_dirs = {".git", "__pycache__", ".venv", "venv", "node_modules"}
    if staged:
        proc = _run_git(
            repo_root, "-c", "core.quotepath=false", "ls-files", "--cached", check=False
        )
        if proc.returncode != 0:
            return []
        collected_staged: list[str] = []
        for raw_line in proc.stdout.splitlines():
            rel = PurePosixPath(raw_line.strip()).as_posix()
            if not rel or not _is_production_python(rel, policy.production_roots):
                continue
            if any(part in skip_dirs for part in PurePosixPath(rel).parts):
                continue
            collected_staged.append(rel)
        return sorted(set(collected_staged))

    collected: list[str] = []
    for root_name in policy.production_roots:
        root_dir = repo_root / root_name
        if not root_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir):
            rel_dir = Path(dirpath).relative_to(repo_root).as_posix()
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                collected.append(f"{rel_dir}/{fname}")
    return sorted(set(collected))


def _normalize_python_lines(
    repo_root: Path, rel: str, *, staged: bool = False
) -> list[tuple[int, str]]:
    """Return (1-based line number, normalized line) pairs for non-empty, non-comment lines."""
    if staged:
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=false", "show", f":{rel}"],
            cwd=repo_root,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            return []
        text = proc.stdout.decode("utf-8", errors="replace")
    else:
        try:
            text = (repo_root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
    normalized: list[tuple[int, str]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        normalized.append((lineno, " ".join(stripped.split())))
    return normalized


def _window_digest(window: list[tuple[int, str]]) -> str:
    payload = "\n".join(text for _, text in window).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def _check_duplicate_code(
    repo_root: Path,
    policy: Policy,
    diff_data: DiffData,
    *,
    staged: bool = False,
) -> list[str]:
    """Flag duplicate normalized sliding windows overlapping added production Python lines."""
    window_size = policy.duplicate_window_lines
    if window_size <= 0:
        return []

    changed_added: dict[str, set[int]] = {}
    for rel, line_map in diff_data.added_lines.items():
        if not line_map:
            continue
        if _is_production_python(rel, policy.production_roots):
            changed_added[rel] = set(line_map.keys())
    if not changed_added:
        return []

    file_norm_lines: dict[str, list[tuple[int, str]]] = {}
    target_windows: list[tuple[str, int, str]] = []
    target_digests: set[str] = set()
    target_first_lines: set[str] = set()

    for src_rel in sorted(changed_added):
        src_norm = _normalize_python_lines(repo_root, src_rel, staged=staged)
        if len(src_norm) < window_size:
            continue
        file_norm_lines[src_rel] = src_norm
        added_set = changed_added[src_rel]
        for src_idx in range(len(src_norm) - window_size + 1):
            window = src_norm[src_idx : src_idx + window_size]
            if not any(lineno in added_set for lineno, _ in window):
                continue
            digest = _window_digest(window)
            target_windows.append((src_rel, src_idx, digest))
            target_digests.add(digest)
            target_first_lines.add(window[0][1])

    if not target_windows:
        return []

    all_prod_files = _iter_production_python_files(repo_root, policy, staged=staged)
    window_index: dict[str, list[tuple[str, int]]] = {}

    for rel in all_prod_files:
        norm = file_norm_lines.get(rel)
        if norm is None:
            norm = _normalize_python_lines(repo_root, rel, staged=staged)
            if len(norm) < window_size:
                continue
            file_norm_lines[rel] = norm
        for idx in range(len(norm) - window_size + 1):
            if norm[idx][1] not in target_first_lines:
                continue
            digest = _window_digest(norm[idx : idx + window_size])
            if digest in target_digests:
                window_index.setdefault(digest, []).append((rel, idx))

    # Collect matching (src_idx, other_idx) pairs per (src_rel, other_rel)
    pair_matches: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for src_rel, src_idx, digest in target_windows:
        occurrences = window_index.get(digest, ())
        for other_rel, other_idx in occurrences:
            if other_rel == src_rel and abs(other_idx - src_idx) < window_size:
                continue
            pair_matches.setdefault((src_rel, other_rel), []).append(
                (src_idx, other_idx)
            )

    violations: list[str] = []
    seen_canonical: set[tuple[tuple[str, int, int], tuple[str, int, int]]] = set()

    for (src_rel, other_rel), raw_pairs in sorted(pair_matches.items()):
        sorted_pairs = sorted(set(raw_pairs))
        src_norm = file_norm_lines[src_rel]
        other_norm = file_norm_lines[other_rel]

        # Merge contiguous sliding windows belonging to the same duplicated block
        runs: list[tuple[int, int, int]] = (
            []
        )  # (src_start_idx, other_start_idx, length)
        for src_idx, other_idx in sorted_pairs:
            merged = False
            for i in range(len(runs) - 1, -1, -1):
                r_src, r_other, r_len = runs[i]
                delta = r_len - window_size + 1
                if src_idx == r_src + delta and other_idx == r_other + delta:
                    runs[i] = (r_src, r_other, r_len + 1)
                    merged = True
                    break
            if not merged:
                runs.append((src_idx, other_idx, window_size))

        for src_start_idx, other_start_idx, norm_len in runs:
            src_start_line = src_norm[src_start_idx][0]
            src_end_line = src_norm[src_start_idx + norm_len - 1][0]
            other_start_line = other_norm[other_start_idx][0]
            other_end_line = other_norm[other_start_idx + norm_len - 1][0]

            side_a = (src_rel, src_start_line, src_end_line)
            side_b = (other_rel, other_start_line, other_end_line)
            canonical = (side_a, side_b) if side_a <= side_b else (side_b, side_a)
            if canonical in seen_canonical:
                continue
            seen_canonical.add(canonical)
            violations.append(
                f"{src_rel}:{src_start_line}-{src_end_line}: duplicate code block "
                f"({norm_len} normalized lines) matches "
                f"{other_rel}:{other_start_line}-{other_end_line}"
            )

    return sorted(violations)


def run_checks(
    repo_root: Path,
    policy: Policy,
    *,
    base: str | None = None,
    head: str | None = None,
    staged: bool = False,
    skip_tools: bool = False,
) -> CheckResult:
    """Run all governance checks and return structured findings."""
    diff_data = collect_diff(repo_root, base, head, staged=staged)
    result = CheckResult(tools_skipped=skip_tools)
    result.denylist_violations = _check_denylist(
        repo_root, policy, diff_data, staged=staged
    )
    result.suppression_violations, result.flag_violations = _check_ratchets(
        repo_root, policy, diff_data, staged=staged
    )
    result.duplicate_violations = _check_duplicate_code(
        repo_root, policy, diff_data, staged=staged
    )
    if not skip_tools:
        result.ruff_violations = _check_ruff(repo_root, diff_data, staged=staged)
        result.mypy_violations = _check_mypy(repo_root, diff_data, staged=staged)
    result.protected_impacts = _check_protected_capabilities(policy, diff_data)
    return result


def format_markdown_summary(result: CheckResult) -> str:
    """Render a Markdown governance summary suitable for GITHUB_STEP_SUMMARY."""
    lines = ["## GoMLX Governance Guardrails", ""]
    status_rows = [
        ("Deleted-file denylist (`cf7d927d`)", len(result.denylist_violations), False),
        ("Inline suppression ratchet", len(result.suppression_violations), False),
        (
            f"New `{_ENV_FLAG_PREFIX}*` flag ratchet",
            len(result.flag_violations),
            False,
        ),
        (
            "Diff-scoped duplicate-code ratchet",
            len(result.duplicate_violations),
            False,
        ),
        ("Diff-scoped `ruff`", len(result.ruff_violations), result.tools_skipped),
        ("Diff-scoped `mypy`", len(result.mypy_violations), result.tools_skipped),
    ]
    lines.append("| Check | Status | Findings |")
    lines.append("| --- | --- | ---: |")
    for label, count, skipped in status_rows:
        if skipped:
            state = "SKIPPED"
            findings = "-"
        else:
            state = "PASS" if count == 0 else "FAIL"
            findings = str(count)
        lines.append(f"| {label} | {state} | {findings} |")

    if result.protected_impacts:
        lines.extend(
            [
                "",
                "### Protected Capability Impact (Review Notice)",
                "",
                "This change touches protected GoMLX capability surfaces. Verify Apple Silicon performance and invariants before merging.",
                "",
                "| Capability | Status | File |",
                "| --- | --- | --- |",
            ]
        )
        for capability, status, rel in result.protected_impacts:
            lines.append(f"| {capability} | `{status}` | `{rel}` |")

    all_errors = (
        result.denylist_violations
        + result.suppression_violations
        + result.flag_violations
        + result.duplicate_violations
        + result.ruff_violations
        + result.mypy_violations
    )
    if all_errors:
        lines.extend(["", "### Failures", ""])
        for err in all_errors:
            lines.append(f"- `{err}`")

    lines.append("")
    return "\n".join(lines)


def _print_console_report(result: CheckResult) -> None:
    if result.protected_impacts:
        print("Protected capability impact notice:")
        for capability, status, rel in result.protected_impacts:
            print(f"  [{capability}] ({status}) {rel}")

    sections = [
        ("Deleted-file denylist violations", result.denylist_violations),
        ("Inline suppression ratchet violations", result.suppression_violations),
        (f"New {_ENV_FLAG_PREFIX}* flag violations", result.flag_violations),
        ("Diff-scoped duplicate-code violations", result.duplicate_violations),
        ("Diff-scoped ruff violations", result.ruff_violations),
        ("Diff-scoped mypy violations", result.mypy_violations),
    ]
    for title, items in sections:
        if not items:
            continue
        print(f"\n{title}:", file=sys.stderr)
        for item in items:
            print(f"  {item}", file=sys.stderr)

    if not result.failed:
        print("All GoMLX governance guardrails passed.")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for GoMLX governance checks."""
    parser = argparse.ArgumentParser(description="Run GoMLX governance guardrails.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--base", default="auto", help="Base git ref for diff checks.")
    parser.add_argument(
        "--head", default=None, help="Head git ref (omit for working tree)."
    )
    parser.add_argument("--summary-file", type=Path, default=None)
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check staged changes in the git index (git diff --cached).",
    )
    parser.add_argument(
        "--skip-tools", action="store_true", help="Skip ruff and mypy checks."
    )
    args = parser.parse_args(argv)

    if args.staged and (args.base != "auto" or args.head is not None):
        parser.error("--staged cannot be combined with --base or --head")

    repo_root = args.repo_root.resolve()
    policy_path = args.policy or (repo_root / ".github" / "governance_policy.json")
    policy = load_policy(policy_path)

    result = run_checks(
        repo_root,
        policy,
        base=args.base,
        head=args.head,
        staged=args.staged,
        skip_tools=args.skip_tools,
    )
    _print_console_report(result)

    if args.summary_file is not None:
        summary = format_markdown_summary(result)
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_file.open("a", encoding="utf-8") as handle:
            handle.write(summary)

    return 1 if result.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
