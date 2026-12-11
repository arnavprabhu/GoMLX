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
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

_ZERO_SHA = "0" * 40
_ENV_FLAG_PREFIX = "OMLX" + "_"
_ENV_FLAG_RE = re.compile(r"\b" + _ENV_FLAG_PREFIX + r"[A-Z0-9_]+\b")
_SUPPRESSION_RE = re.compile(
    r"#\s*(?:" + "no" + "qa" + r"|" + "type:" + r"\s*" + "ignore" + r")\b",
    re.IGNORECASE,
)
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_MYPY_ERROR_RE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+):(?:\d+:)?\s*error:\s*(?P<msg>.+)$"
)


@dataclass(frozen=True)
class LocBudget:
    """Warning and hard-cap net LOC thresholds for a code surface."""

    warn_net_loc: int | None = None
    max_net_loc: int | None = None


@dataclass(frozen=True)
class LineStats:
    """Added and deleted line counts for a file or surface."""

    added: int = 0
    deleted: int = 0

    @property
    def net(self) -> int:
        return self.added - self.deleted


@dataclass(frozen=True)
class LocSummary:
    """Aggregated net LOC metrics across budgeted surfaces."""

    production_python: LineStats = field(default_factory=LineStats)
    web_ui: LineStats = field(default_factory=LineStats)
    production_python_status: str = "PASS"
    web_ui_status: str = "PASS"

    @property
    def total(self) -> LineStats:
        return LineStats(
            added=self.production_python.added + self.web_ui.added,
            deleted=self.production_python.deleted + self.web_ui.deleted,
        )


@dataclass
class Policy:
    """Checked-in governance rules loaded from .github/governance_policy.json."""

    production_roots: tuple[str, ...]
    deleted_files_denylist: frozenset[str]
    legacy_flags: frozenset[str]
    protected_capabilities: dict[str, tuple[str, ...]]
    duplicate_window_lines: int = 12
    excluded_path_patterns: tuple[str, ...] = ()
    web_ui_roots: tuple[str, ...] = ("apps/omlx-web",)
    web_ui_extensions: tuple[str, ...] = (
        ".html",
        ".js",
        ".css",
        ".cjs",
        ".mjs",
        ".ts",
        ".tsx",
    )
    python_loc_budget: LocBudget = field(default_factory=LocBudget)
    web_ui_loc_budget: LocBudget = field(default_factory=LocBudget)
    loc_budget_exemption_markers: tuple[str, ...] = ("LOC-Budget-Exempt:",)


@dataclass
class DiffData:
    """Changed files, added lines, and per-file line stats computed from git."""

    changed_files: dict[str, str] = field(default_factory=dict)
    added_lines: dict[str, dict[int, str]] = field(default_factory=dict)
    file_stats: dict[str, LineStats] = field(default_factory=dict)
    resolved_base: str | None = None


@dataclass
class CheckResult:
    """Aggregated findings from a governance check run."""

    denylist_violations: list[str] = field(default_factory=list)
    suppression_violations: list[str] = field(default_factory=list)
    flag_violations: list[str] = field(default_factory=list)
    duplicate_violations: list[str] = field(default_factory=list)
    loc_budget_violations: list[str] = field(default_factory=list)
    loc_budget_notices: list[str] = field(default_factory=list)
    loc_summary: LocSummary = field(default_factory=LocSummary)
    ruff_violations: list[str] = field(default_factory=list)
    mypy_violations: list[str] = field(default_factory=list)
    protected_impacts: list[tuple[str, str, str]] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return bool(
            self.denylist_violations
            or self.suppression_violations
            or self.flag_violations
            or self.duplicate_violations
            or self.loc_budget_violations
            or self.ruff_violations
            or self.mypy_violations
        )


def _parse_loc_budget(raw_budget: object) -> LocBudget:
    if not isinstance(raw_budget, dict):
        return LocBudget()
    warn_val = raw_budget.get("warn_net_loc")
    max_val = raw_budget.get("max_net_loc")
    return LocBudget(
        warn_net_loc=int(warn_val) if warn_val is not None else None,
        max_net_loc=int(max_val) if max_val is not None else None,
    )


def load_policy(policy_path: Path) -> Policy:
    """Load governance policy from JSON."""
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    protected = {
        name: tuple(patterns)
        for name, patterns in raw["protected_capabilities"].items()
    }
    raw_budgets = raw.get("loc_budgets") or {}
    exemption_markers = tuple(
        raw_budgets.get("exemption_markers", ("LOC-Budget-Exempt:",))
    )
    return Policy(
        production_roots=tuple(raw["production_roots"]),
        deleted_files_denylist=frozenset(raw["deleted_files_denylist"]),
        legacy_flags=frozenset(raw["legacy_omlx_flags"]),
        protected_capabilities=protected,
        duplicate_window_lines=int(raw.get("duplicate_window_lines", 12)),
        excluded_path_patterns=tuple(raw.get("excluded_path_patterns", ())),
        web_ui_roots=tuple(raw.get("web_ui_roots", ("apps/omlx-web",))),
        web_ui_extensions=tuple(
            raw.get(
                "web_ui_extensions",
                (".html", ".js", ".css", ".cjs", ".mjs", ".ts", ".tsx"),
            )
        ),
        python_loc_budget=_parse_loc_budget(raw_budgets.get("production_python")),
        web_ui_loc_budget=_parse_loc_budget(raw_budgets.get("web_ui")),
        loc_budget_exemption_markers=exemption_markers,
    )


def match_capability_pattern(path: str, pattern: str) -> bool:
    """Match a repo-relative POSIX path against a capability glob pattern."""
    if pattern.startswith("**/") and pattern.endswith("/**"):
        segment = pattern[3:-3].strip("/")
        return (
            path == segment
            or path.startswith(segment + "/")
            or f"/{segment}/" in f"/{path}"
        )
    if pattern.endswith("/**"):
        prefix = pattern[:-3].rstrip("/")
        return path == prefix or path.startswith(prefix + "/")
    if pattern.startswith("**/"):
        sub = pattern[3:]
        return fnmatch.fnmatch(path, sub) or fnmatch.fnmatch(Path(path).name, sub)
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


def _parse_numstat_z(output: str) -> dict[str, LineStats]:
    """Parse `git diff --numstat -z` output into per-file LineStats."""
    stats: dict[str, LineStats] = {}
    tokens = output.split("\0")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if not entry:
            continue
        parts = entry.split("\t", 2)
        if len(parts) < 3:
            continue
        added_raw, deleted_raw, path = parts
        if path == "":
            # Rename or copy: followed by old_path\0new_path\0
            if idx + 1 >= len(tokens):
                break
            _old_path = tokens[idx]
            path = tokens[idx + 1]
            idx += 2
        if added_raw == "-" or deleted_raw == "-":
            continue
        added = int(added_raw)
        deleted = int(deleted_raw)
        prev = stats.get(path)
        if prev is not None:
            stats[path] = LineStats(
                added=prev.added + added,
                deleted=prev.deleted + deleted,
            )
        else:
            stats[path] = LineStats(added=added, deleted=deleted)
    return stats


def collect_diff(repo_root: Path, base: str | None, head: str | None) -> DiffData:
    """Collect changed file statuses, added lines, and numstat counts from git."""
    resolved_base, include_working_tree = _resolve_base_ref(repo_root, base, head)
    diff_data = DiffData(resolved_base=resolved_base)

    if resolved_base is not None:
        range_args = (
            [resolved_base] if include_working_tree else [resolved_base, head or "HEAD"]
        )
        status_proc = _run_git(
            repo_root, "diff", "--name-status", "--no-color", *range_args
        )
        diff_data.changed_files.update(_parse_name_status(status_proc.stdout))

        numstat_proc = _run_git(
            repo_root, "diff", "--numstat", "-z", "--no-color", *range_args
        )
        diff_data.file_stats.update(_parse_numstat_z(numstat_proc.stdout))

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
            try:
                raw_bytes = full_path.read_bytes()
            except OSError:
                continue
            if b"\x00" not in raw_bytes:
                lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
                diff_data.file_stats[rel] = LineStats(added=len(lines), deleted=0)
                if rel.endswith(".py"):
                    diff_data.added_lines[rel] = {
                        idx: text for idx, text in enumerate(lines, start=1)
                    }

    return diff_data


def _is_excluded_path(path: str, excluded_patterns: tuple[str, ...]) -> bool:
    return any(match_capability_pattern(path, pat) for pat in excluded_patterns)


def _is_production_python(
    path: str,
    production_roots: tuple[str, ...],
    excluded_patterns: tuple[str, ...] = (),
) -> bool:
    if not path.endswith(".py"):
        return False
    if excluded_patterns and _is_excluded_path(path, excluded_patterns):
        return False
    return any(path.startswith(root.rstrip("/") + "/") for root in production_roots)


def _is_budgeted_web_ui(path: str, policy: Policy) -> bool:
    if _is_excluded_path(path, policy.excluded_path_patterns):
        return False
    if not any(path.startswith(root.rstrip("/") + "/") for root in policy.web_ui_roots):
        return False
    return any(path.endswith(ext) for ext in policy.web_ui_extensions)


def _comment_lines_matching_suppression(file_path: Path) -> set[int] | None:
    """Return 1-based line numbers containing suppression comments using Python's tokenizer."""
    try:
        source = file_path.read_text(encoding="utf-8")
        matched: set[int] = set()
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok_type, tok_str, start, _, _ in tokens:
            if tok_type == tokenize.COMMENT and _SUPPRESSION_RE.search(tok_str):
                matched.add(start[0])
        return matched
    except (OSError, tokenize.TokenError, IndentationError):
        return None


def _check_denylist(repo_root: Path, policy: Policy, diff_data: DiffData) -> list[str]:
    violations: set[str] = set()
    for rel, status in diff_data.changed_files.items():
        if status != "deleted" and rel in policy.deleted_files_denylist:
            violations.add(rel)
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
) -> tuple[list[str], list[str]]:
    suppression_violations: list[str] = []
    flag_violations: list[str] = []

    for rel in sorted(diff_data.added_lines):
        if not _is_production_python(rel, policy.production_roots):
            continue
        line_map = diff_data.added_lines[rel]
        if not line_map:
            continue

        comment_suppression_lines = _comment_lines_matching_suppression(repo_root / rel)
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


def _check_ruff(repo_root: Path, diff_data: DiffData) -> list[str]:
    py_files = sorted(
        rel
        for rel, status in diff_data.changed_files.items()
        if status != "deleted" and rel.endswith(".py") and (repo_root / rel).is_file()
    )
    if not py_files:
        return []
    tool = _tool_argv("ruff")
    if tool is None:
        return ["ruff is not installed; install dev tools with `pip install ruff mypy`"]

    proc = subprocess.run(
        [
            *tool,
            "check",
            "--output-format",
            "json",
            "--no-fix",
            "--force-exclude",
            *py_files,
        ],
        cwd=repo_root,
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
    for diag in diagnostics:
        filename = diag.get("filename", "")
        try:
            rel = Path(filename).resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel = Path(filename).as_posix()
        location = diag.get("location") or {}
        row = int(location.get("row", 0))
        col = int(location.get("column", 0))
        if row in diff_data.added_lines.get(rel, {}):
            code = diag.get("code", "RUFF")
            message = diag.get("message", "")
            violations.append(f"{rel}:{row}:{col}: {code} {message}")
    return sorted(violations)


def _check_mypy(repo_root: Path, diff_data: DiffData) -> list[str]:
    py_files = sorted(
        rel
        for rel, status in diff_data.changed_files.items()
        if status != "deleted" and rel.endswith(".py") and (repo_root / rel).is_file()
    )
    if not py_files:
        return []
    tool = _tool_argv("mypy")
    if tool is None:
        return ["mypy is not installed; install dev tools with `pip install ruff mypy`"]

    proc = subprocess.run(
        [
            *tool,
            "--follow-imports=silent",
            "--show-error-codes",
            "--no-error-summary",
            "--no-color-output",
            *py_files,
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    violations: list[str] = []
    for line in proc.stdout.splitlines():
        match = _MYPY_ERROR_RE.match(line.strip())
        if not match:
            continue
        raw_path = match.group("path")
        try:
            rel = (
                (repo_root / raw_path)
                .resolve()
                .relative_to(repo_root.resolve())
                .as_posix()
            )
        except ValueError:
            rel = Path(raw_path).as_posix()
        lineno = int(match.group("line"))
        if lineno in diff_data.added_lines.get(rel, {}):
            violations.append(f"{rel}:{lineno}: error: {match.group('msg')}")

    if not violations and proc.returncode not in (0, 1):
        return [f"mypy failed (exit {proc.returncode}): {proc.stderr.strip()}"]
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


def _iter_production_python_files(repo_root: Path, policy: Policy) -> list[str]:
    """Return sorted repo-relative POSIX paths of non-excluded production Python files."""
    skip_dirs = {".git", "__pycache__", ".venv", "venv", "node_modules"}
    collected: list[str] = []
    for root_name in policy.production_roots:
        root_dir = repo_root / root_name
        if not root_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir):
            rel_dir = Path(dirpath).relative_to(repo_root).as_posix()
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in skip_dirs
                and not _is_excluded_path(
                    f"{rel_dir}/{d}/placeholder.py", policy.excluded_path_patterns
                )
            )
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                rel_path = f"{rel_dir}/{fname}"
                if not _is_excluded_path(rel_path, policy.excluded_path_patterns):
                    collected.append(rel_path)
    return sorted(set(collected))


def _normalize_python_lines(file_path: Path) -> list[tuple[int, str]]:
    """Return (1-based line number, normalized line) pairs for non-empty, non-comment lines."""
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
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
) -> list[str]:
    """Flag duplicate normalized sliding windows overlapping added production Python lines."""
    window_size = policy.duplicate_window_lines
    if window_size <= 0:
        return []

    changed_added: dict[str, set[int]] = {}
    for rel, line_map in diff_data.added_lines.items():
        if not line_map:
            continue
        if _is_production_python(
            rel, policy.production_roots, policy.excluded_path_patterns
        ):
            changed_added[rel] = set(line_map.keys())
    if not changed_added:
        return []

    file_norm_lines: dict[str, list[tuple[int, str]]] = {}
    target_windows: list[tuple[str, int, str]] = []
    target_digests: set[str] = set()
    target_first_lines: set[str] = set()

    for src_rel in sorted(changed_added):
        src_norm = _normalize_python_lines(repo_root / src_rel)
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

    all_prod_files = _iter_production_python_files(repo_root, policy)
    window_index: dict[str, list[tuple[str, int]]] = {}

    for rel in all_prod_files:
        norm = file_norm_lines.get(rel)
        if norm is None:
            norm = _normalize_python_lines(repo_root / rel)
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


def _has_loc_budget_exemption(
    repo_root: Path,
    policy: Policy,
    diff_data: DiffData,
    head: str | None,
    explicit_exempt: bool,
) -> bool:
    if explicit_exempt:
        return True
    if not policy.loc_budget_exemption_markers or diff_data.resolved_base is None:
        return False
    target = head or "HEAD"
    proc = _run_git(
        repo_root,
        "log",
        "--format=%B",
        f"{diff_data.resolved_base}..{target}",
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return False
    return any(marker in proc.stdout for marker in policy.loc_budget_exemption_markers)


def _evaluate_surface_budget(
    label: str,
    stats: LineStats,
    budget: LocBudget,
    *,
    exempt: bool,
    exemption_markers: tuple[str, ...],
) -> tuple[str, list[str], list[str]]:
    notices: list[str] = []
    violations: list[str] = []
    net_str = f"{stats.net:+d}"

    if budget.max_net_loc is not None and stats.net > budget.max_net_loc:
        if exempt:
            notices.append(
                f"{label} net LOC ({net_str}) exceeds hard cap (+{budget.max_net_loc}), "
                "exempted by policy"
            )
            return "EXEMPT", notices, violations
        marker_hint = (
            f" or include '{exemption_markers[0]} <reason>' in the commit message"
            if exemption_markers
            else ""
        )
        violations.append(
            f"{label} net LOC ({net_str}) exceeds hard cap (+{budget.max_net_loc}); "
            f"split the change{marker_hint}"
        )
        return "FAIL", notices, violations

    if budget.warn_net_loc is not None and stats.net > budget.warn_net_loc:
        notices.append(
            f"{label} net LOC ({net_str}) exceeds warning budget (+{budget.warn_net_loc}); "
            "verify scope and maintainability in review"
        )
        return "WARN", notices, violations

    return "PASS", notices, violations


def _check_loc_budgets(
    repo_root: Path,
    policy: Policy,
    diff_data: DiffData,
    *,
    head: str | None,
    loc_budget_exempt: bool,
) -> tuple[LocSummary, list[str], list[str]]:
    py_added = 0
    py_deleted = 0
    web_added = 0
    web_deleted = 0

    for rel, stats in diff_data.file_stats.items():
        if _is_production_python(
            rel, policy.production_roots, policy.excluded_path_patterns
        ):
            py_added += stats.added
            py_deleted += stats.deleted
        elif _is_budgeted_web_ui(rel, policy):
            web_added += stats.added
            web_deleted += stats.deleted

    py_stats = LineStats(added=py_added, deleted=py_deleted)
    web_stats = LineStats(added=web_added, deleted=web_deleted)
    exempt = _has_loc_budget_exemption(
        repo_root, policy, diff_data, head, loc_budget_exempt
    )

    py_status, py_notices, py_violations = _evaluate_surface_budget(
        "Production Python",
        py_stats,
        policy.python_loc_budget,
        exempt=exempt,
        exemption_markers=policy.loc_budget_exemption_markers,
    )
    web_status, web_notices, web_violations = _evaluate_surface_budget(
        "Web UI (non-vendored)",
        web_stats,
        policy.web_ui_loc_budget,
        exempt=exempt,
        exemption_markers=policy.loc_budget_exemption_markers,
    )

    summary = LocSummary(
        production_python=py_stats,
        web_ui=web_stats,
        production_python_status=py_status,
        web_ui_status=web_status,
    )
    return summary, py_notices + web_notices, py_violations + web_violations


def run_checks(
    repo_root: Path,
    policy: Policy,
    *,
    base: str | None = None,
    head: str | None = None,
    skip_tools: bool = False,
    loc_budget_exempt: bool = False,
) -> CheckResult:
    """Run all governance checks and return structured findings."""
    diff_data = collect_diff(repo_root, base, head)
    result = CheckResult()
    result.denylist_violations = _check_denylist(repo_root, policy, diff_data)
    result.suppression_violations, result.flag_violations = _check_ratchets(
        repo_root, policy, diff_data
    )
    result.duplicate_violations = _check_duplicate_code(repo_root, policy, diff_data)
    (
        result.loc_summary,
        result.loc_budget_notices,
        result.loc_budget_violations,
    ) = _check_loc_budgets(
        repo_root,
        policy,
        diff_data,
        head=head,
        loc_budget_exempt=loc_budget_exempt,
    )
    if not skip_tools:
        result.ruff_violations = _check_ruff(repo_root, diff_data)
        result.mypy_violations = _check_mypy(repo_root, diff_data)
    result.protected_impacts = _check_protected_capabilities(policy, diff_data)
    return result


def format_markdown_summary(result: CheckResult) -> str:
    """Render a Markdown governance summary suitable for GITHUB_STEP_SUMMARY."""
    lines = ["## GoMLX Governance Guardrails", ""]
    status_rows = [
        ("Deleted-file denylist (`cf7d927d`)", len(result.denylist_violations)),
        ("Inline suppression ratchet", len(result.suppression_violations)),
        (f"New `{_ENV_FLAG_PREFIX}*` flag ratchet", len(result.flag_violations)),
        ("Diff-scoped duplicate-code ratchet", len(result.duplicate_violations)),
        ("Net LOC budget", len(result.loc_budget_violations)),
        ("Diff-scoped `ruff`", len(result.ruff_violations)),
        ("Diff-scoped `mypy`", len(result.mypy_violations)),
    ]
    lines.append("| Check | Status | Findings |")
    lines.append("| --- | --- | ---: |")
    for label, count in status_rows:
        state = "PASS" if count == 0 else "FAIL"
        lines.append(f"| {label} | {state} | {count} |")

    loc = result.loc_summary
    total = loc.total
    lines.extend(
        [
            "",
            "### Net LOC Summary",
            "",
            "| Surface | Added | Deleted | Net | Status |",
            "| --- | ---: | ---: | ---: | --- |",
            f"| Production Python | +{loc.production_python.added} | -{loc.production_python.deleted} | {loc.production_python.net:+d} | {loc.production_python_status} |",
            f"| Web UI (non-vendored) | +{loc.web_ui.added} | -{loc.web_ui.deleted} | {loc.web_ui.net:+d} | {loc.web_ui_status} |",
            f"| **Total** | **+{total.added}** | **-{total.deleted}** | **{total.net:+d}** | — |",
        ]
    )

    if result.loc_budget_notices:
        lines.extend(["", "### Net LOC Budget Notice", ""])
        for notice in result.loc_budget_notices:
            lines.append(f"- {notice}")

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
        + result.loc_budget_violations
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
    loc = result.loc_summary
    total = loc.total
    print("Net LOC summary:")
    print(
        f"  Production Python: +{loc.production_python.added} / "
        f"-{loc.production_python.deleted} (net {loc.production_python.net:+d}) "
        f"[{loc.production_python_status}]"
    )
    print(
        f"  Web UI (non-vendored): +{loc.web_ui.added} / "
        f"-{loc.web_ui.deleted} (net {loc.web_ui.net:+d}) "
        f"[{loc.web_ui_status}]"
    )
    print(f"  Total: +{total.added} / -{total.deleted} (net {total.net:+d})")

    if result.loc_budget_notices:
        print("Net LOC budget notice:")
        for notice in result.loc_budget_notices:
            print(f"  {notice}")

    if result.protected_impacts:
        print("Protected capability impact notice:")
        for capability, status, rel in result.protected_impacts:
            print(f"  [{capability}] ({status}) {rel}")

    sections = [
        ("Deleted-file denylist violations", result.denylist_violations),
        ("Inline suppression ratchet violations", result.suppression_violations),
        (f"New {_ENV_FLAG_PREFIX}* flag violations", result.flag_violations),
        ("Diff-scoped duplicate-code violations", result.duplicate_violations),
        ("Net LOC budget violations", result.loc_budget_violations),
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
        "--skip-tools", action="store_true", help="Skip ruff and mypy checks."
    )
    parser.add_argument(
        "--loc-budget-exempt",
        action="store_true",
        help="Exempt this run from the hard net LOC cap (still emits a review notice).",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    policy_path = args.policy or (repo_root / ".github" / "governance_policy.json")
    policy = load_policy(policy_path)

    result = run_checks(
        repo_root,
        policy,
        base=args.base,
        head=args.head,
        skip_tools=args.skip_tools,
        loc_budget_exempt=args.loc_budget_exempt,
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
