#!/usr/bin/env python3
"""Diff-scoped Ruff lint gate and PR minimalism LOC report for GoMLX."""

from __future__ import annotations

import argparse
import ast
import base64
import fnmatch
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

STICKY_MARKER = "<!-- gomlx-minimalism-report -->"
NET_COMMENT_THRESHOLD = 500
CHANGED_COMMENT_THRESHOLD = 1000
LARGE_FILE_THRESHOLD = 1000

AREAS = ("omlx/", "apps/", "tests/")
VENDOR_PATTERNS = ("omlx/patches/*/vendor/*",)

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
BYPASS_RE = re.compile(r"#\s*(?:noqa\b|type:\s*ignore\b)", re.IGNORECASE)
JINJA_MACRO_RE = re.compile(r"\{%-?\s*macro\s+([A-Za-z_][A-Za-z0-9_]*)\b")

SHARED_MODULE_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "omlx/patches/",
        ("omlx/patches/_shared_metal.py", "omlx/patches/_shared_layers.py"),
        "`omlx/patches/_shared_metal.py` (MSL headers/Metal builders) and "
        "`omlx/patches/_shared_layers.py` (patch/adapter/MoE/sparse helpers)",
    ),
    (
        "omlx/engine/",
        ("omlx/engine/base.py",),
        "`omlx/engine/base.py` (`_BatchedEngineBase`)",
    ),
    (
        "omlx/eval/",
        ("omlx/eval/mc.py", "omlx/eval/sandbox.py"),
        "`omlx/eval/mc.py` and `omlx/eval/sandbox.py`",
    ),
    (
        "omlx/admin/",
        ("omlx/admin/_bench_shared.py",),
        "`omlx/admin/_bench_shared.py` and table-driven settings/downloader helpers in `omlx/admin/`",
    ),
    (
        "apps/omlx-cuda-helper/omlx_cuda_helper/families/",
        (
            "apps/omlx-cuda-helper/omlx_cuda_helper/families/_stage_base.py",
            "apps/omlx-cuda-helper/omlx_cuda_helper/families/_kernel_base.py",
        ),
        "`apps/omlx-cuda-helper/omlx_cuda_helper/families/{_stage_base,_kernel_base}.py`",
    ),
)

WEB_TEMPLATES_PREFIX = "apps/omlx-web/omlx_web/templates/"
WEB_SHARED_MACROS = "apps/omlx-web/omlx_web/templates/components/ui.html"


@dataclass
class AreaStats:
    """Line-count delta aggregated for one top-level area."""

    insertions: int = 0
    deletions: int = 0

    @property
    def net(self) -> int:
        return self.insertions - self.deletions

    @property
    def total(self) -> int:
        return self.insertions + self.deletions


@dataclass
class LintViolation:
    """Single Ruff or lint-bypass violation on a changed line."""

    path: str
    line: int
    column: int
    code: str
    message: str


@dataclass
class HelperAdvisory:
    """Advisory note when a new helper appears outside a shared module."""

    path: str
    helpers: list[str] = field(default_factory=list)
    shared_hint: str = ""


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )


def _is_vendored(rel_path: str) -> bool:
    return any(fnmatch.fnmatch(rel_path, pat) for pat in VENDOR_PATTERNS)


def resolve_diff_base(repo_root: Path, base_ref: str, head_ref: str | None) -> str:
    """Resolve a merge-base commit SHA for diffing against base_ref."""
    target_head = head_ref or "HEAD"
    candidates = [base_ref]
    if base_ref == "origin/main":
        candidates.append("main")

    for candidate in candidates:
        verify = _run_git(repo_root, "rev-parse", "--verify", "--quiet", candidate)
        if verify.returncode != 0:
            continue
        mb = _run_git(repo_root, "merge-base", candidate, target_head)
        if mb.returncode == 0 and mb.stdout.strip():
            return mb.stdout.strip()
        return verify.stdout.strip()

    fallback = _run_git(repo_root, "rev-parse", "--verify", "--quiet", "HEAD~1")
    if fallback.returncode == 0 and fallback.stdout.strip():
        return fallback.stdout.strip()
    raise RuntimeError(f"Could not resolve base ref '{base_ref}' in {repo_root}")


def parse_changed_lines(diff_text: str) -> dict[str, set[int]]:
    """Parse unified=0 git diff output into {rel_path: {added_line_numbers}}."""
    changed: dict[str, set[int]] = {}
    current_path: str | None = None

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current_path = line[6:]
            changed.setdefault(current_path, set())
            continue
        if line.startswith("+++ /dev/null"):
            current_path = None
            continue
        if current_path is None:
            continue
        match = HUNK_RE.match(line)
        if not match:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count <= 0:
            continue
        changed[current_path].update(range(start, start + count))

    return {path: lines for path, lines in changed.items() if lines}


def parse_numstat_z(raw: str) -> dict[str, tuple[int, int]]:
    """Parse `git diff --numstat -z` output into {rel_path: (insertions, deletions)}."""
    stats: dict[str, tuple[int, int]] = {}
    parts = raw.split("\0")
    idx = 0
    while idx < len(parts):
        entry = parts[idx]
        idx += 1
        if not entry:
            continue
        fields = entry.split("\t", 2)
        if len(fields) < 3:
            continue
        ins_raw, del_raw, path = fields
        if path == "":
            # Rename record in -z format: "<ins>\t<del>\t\0<old>\0<new>\0".
            if idx + 1 >= len(parts):
                break
            path = parts[idx + 1]
            idx += 2
        ins = int(ins_raw) if ins_raw.isdigit() else 0
        dels = int(del_raw) if del_raw.isdigit() else 0
        prev_ins, prev_del = stats.get(path, (0, 0))
        stats[path] = (prev_ins + ins, prev_del + dels)
    return stats


def collect_diff(
    repo_root: Path, base_sha: str, head_ref: str | None
) -> tuple[dict[str, set[int]], dict[str, tuple[int, int]]]:
    """Collect changed line numbers and per-file numstat against base_sha."""
    diff_range = [base_sha, head_ref] if head_ref else [base_sha]

    diff_proc = _run_git(
        repo_root, "diff", "--unified=0", "--no-color", "--no-ext-diff", *diff_range
    )
    if diff_proc.returncode != 0:
        raise RuntimeError(f"git diff failed: {diff_proc.stderr.strip()}")
    changed_lines = parse_changed_lines(diff_proc.stdout)

    numstat_proc = _run_git(repo_root, "diff", "--numstat", "-z", *diff_range)
    if numstat_proc.returncode != 0:
        raise RuntimeError(f"git diff --numstat failed: {numstat_proc.stderr.strip()}")
    file_stats = parse_numstat_z(numstat_proc.stdout)

    if head_ref is None:
        untracked = _run_git(repo_root, "ls-files", "--others", "--exclude-standard", "-z")
        if untracked.returncode == 0 and untracked.stdout:
            for rel_path in untracked.stdout.split("\0"):
                if not rel_path:
                    continue
                full_path = repo_root / rel_path
                if not full_path.is_file():
                    continue
                try:
                    line_count = len(full_path.read_text(encoding="utf-8").splitlines())
                except UnicodeDecodeError:
                    line_count = 0
                if line_count > 0:
                    changed_lines[rel_path] = set(range(1, line_count + 1))
                file_stats[rel_path] = (line_count, 0)

    return changed_lines, file_stats


def run_diff_ruff(
    repo_root: Path, changed_lines: dict[str, set[int]]
) -> list[LintViolation]:
    """Run Ruff on modified Python files and return violations on changed lines."""
    py_files = sorted(
        path
        for path, lines in changed_lines.items()
        if path.endswith(".py") and lines and (repo_root / path).is_file()
    )
    if not py_files:
        return []

    ruff_bin = shutil.which("ruff")
    if ruff_bin is None:
        raise RuntimeError(
            "ruff is not installed. Run `pip install ruff` or `make dev-no-kernels`."
        )

    proc = subprocess.run(
        [ruff_bin, "check", "--force-exclude", "--output-format=json", "--", *py_files],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"ruff check failed: {proc.stderr.strip() or proc.stdout.strip()}")

    raw_items = json.loads(proc.stdout or "[]")
    violations: list[LintViolation] = []
    resolved_root = repo_root.resolve()

    for item in raw_items:
        raw_file = Path(item["filename"])
        try:
            rel_path = raw_file.resolve().relative_to(resolved_root).as_posix()
        except ValueError:
            rel_path = raw_file.as_posix()

        touched = changed_lines.get(rel_path)
        if not touched:
            continue

        start_row = int(item["location"]["row"])
        end_row = int(item.get("end_location", item["location"])["row"])
        if not any(row in touched for row in range(start_row, end_row + 1)):
            continue

        violations.append(
            LintViolation(
                path=rel_path,
                line=start_row,
                column=int(item["location"]["column"]),
                code=str(item.get("code") or "RUFF"),
                message=str(item.get("message") or ""),
            )
        )

    return violations


def find_bypass_violations(
    repo_root: Path, changed_lines: dict[str, set[int]]
) -> list[LintViolation]:
    """Flag new `# noqa` or `# type: ignore` comments added in changed Python lines."""
    violations: list[LintViolation] = []

    for rel_path in sorted(changed_lines):
        if not rel_path.endswith(".py") or _is_vendored(rel_path):
            continue
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue
        touched = changed_lines[rel_path]
        if not touched:
            continue

        try:
            source = full_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        except (tokenize.TokenError, IndentationError):
            continue

        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            line_no, col_no = tok.start
            if line_no not in touched:
                continue
            if BYPASS_RE.search(tok.string):
                violations.append(
                    LintViolation(
                        path=rel_path,
                        line=line_no,
                        column=col_no + 1,
                        code="GOMLX-BYPASS",
                        message=(
                            "Avoid `# noqa` or `# type: ignore` on changed lines "
                            "(AGENTS.md: fix the underlying issue instead)"
                        ),
                    )
                )

    return violations


def aggregate_loc(
    file_stats: dict[str, tuple[int, int]],
) -> tuple[dict[str, AreaStats], AreaStats, list[tuple[str, int, int]]]:
    """Aggregate insertions/deletions by top-level area and find large files."""
    by_area: dict[str, AreaStats] = {area: AreaStats() for area in AREAS}
    other = AreaStats()
    total = AreaStats()
    large_files: list[tuple[str, int, int]] = []

    for path, (ins, dels) in sorted(file_stats.items()):
        total.insertions += ins
        total.deletions += dels
        if ins + dels > LARGE_FILE_THRESHOLD:
            large_files.append((path, ins, dels))

        matched = False
        for area in AREAS:
            if path.startswith(area):
                by_area[area].insertions += ins
                by_area[area].deletions += dels
                matched = True
                break
        if not matched:
            other.insertions += ins
            other.deletions += dels

    if other.total > 0:
        by_area["other"] = other

    large_files.sort(key=lambda item: item[1] + item[2], reverse=True)
    return by_area, total, large_files


def find_helper_advisories(
    repo_root: Path, changed_lines: dict[str, set[int]]
) -> list[HelperAdvisory]:
    """Find new helper functions added outside shared modules listed in AGENTS.md."""
    advisories: list[HelperAdvisory] = []

    for rel_path in sorted(changed_lines):
        if _is_vendored(rel_path):
            continue
        touched = changed_lines[rel_path]
        if not touched:
            continue
        full_path = repo_root / rel_path
        if not full_path.is_file():
            continue

        if rel_path.startswith(WEB_TEMPLATES_PREFIX) and rel_path != WEB_SHARED_MACROS:
            if not rel_path.endswith(".html"):
                continue
            try:
                lines = full_path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            macros = [
                match.group(1)
                for line_no in sorted(touched)
                if 1 <= line_no <= len(lines)
                for match in JINJA_MACRO_RE.finditer(lines[line_no - 1])
            ]
            if macros:
                advisories.append(
                    HelperAdvisory(
                        path=rel_path,
                        helpers=macros,
                        shared_hint=f"Jinja macros in `{WEB_SHARED_MACROS}`",
                    )
                )
            continue

        if not rel_path.endswith(".py"):
            continue

        shared_hint: str | None = None
        for prefix, shared_paths, hint in SHARED_MODULE_RULES:
            if rel_path.startswith(prefix) and rel_path not in shared_paths:
                shared_hint = hint
                break
        if shared_hint is None:
            continue

        try:
            tree = ast.parse(full_path.read_text(encoding="utf-8"), filename=rel_path)
        except (SyntaxError, UnicodeDecodeError):
            continue

        helpers: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.lineno in touched:
                    helpers.append(node.name)
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        is_private = item.name.startswith("_") and not (
                            item.name.startswith("__") and item.name.endswith("__")
                        )
                        if is_private and item.lineno in touched:
                            helpers.append(f"{node.name}.{item.name}")

        if helpers:
            advisories.append(
                HelperAdvisory(path=rel_path, helpers=helpers, shared_hint=shared_hint)
            )

    return advisories


def _fmt_signed(value: int) -> str:
    if value > 0:
        return f"+{value}"
    return str(value)


def render_markdown_report(
    by_area: dict[str, AreaStats],
    total: AreaStats,
    large_files: list[tuple[str, int, int]],
    advisories: list[HelperAdvisory],
    violations: list[LintViolation],
) -> str:
    """Render the GitHub job summary and sticky PR comment markdown report."""
    lines = [
        STICKY_MARKER,
        "## GoMLX Minimalism & Diff Lint Report",
        "",
        "| Area | Insertions | Deletions | Net | Changed |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for area, stats in by_area.items():
        lines.append(
            f"| `{area}` | +{stats.insertions} | -{stats.deletions} "
            f"| {_fmt_signed(stats.net)} | {stats.total} |"
        )
    lines.append(
        f"| **Total** | **+{total.insertions}** | **-{total.deletions}** "
        f"| **{_fmt_signed(total.net)}** | **{total.total}** |"
    )

    if total.net > NET_COMMENT_THRESHOLD or total.total > CHANGED_COMMENT_THRESHOLD:
        lines.extend(
            [
                "",
                f"> Large PR notice: net delta is `{_fmt_signed(total.net)}` lines "
                f"(threshold `>{NET_COMMENT_THRESHOLD}`) and total changed lines are "
                f"`{total.total}` (threshold `>{CHANGED_COMMENT_THRESHOLD}`). "
                "Consider whether logic can reuse shared modules from `AGENTS.md` or be split.",
            ]
        )

    if large_files:
        lines.extend(["", "### Files exceeding 1,000 changed lines", ""])
        for path, ins, dels in large_files:
            lines.append(
                f"- `{path}`: +{ins} / -{dels} ({ins + dels} changed lines)"
            )

    if advisories:
        lines.extend(["", "### Shared-module reuse advisories (`AGENTS.md`)", ""])
        for adv in advisories:
            names = ", ".join(f"`{name}`" for name in adv.helpers)
            lines.append(
                f"- `{adv.path}` adds {names}; check whether existing helpers in "
                f"{adv.shared_hint} can be reused."
            )

    if violations:
        lines.extend(["", f"### Diff-scoped lint violations ({len(violations)})", ""])
        for v in violations[:50]:
            lines.append(f"- `{v.path}:{v.line}:{v.column}` `{v.code}` {v.message}")
        if len(violations) > 50:
            lines.append(f"- ... and {len(violations) - 50} more violation(s).")
    else:
        lines.extend(["", "Diff-scoped Ruff and bypass checks passed with 0 violations."])

    return "\n".join(lines) + "\n"


def _write_github_output(path: str, should_comment: bool, markdown: str) -> None:
    encoded = base64.b64encode(markdown.encode("utf-8")).decode("ascii")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"should_comment={'true' if should_comment else 'false'}\n")
        handle.write(f"report_b64={encoded}\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for diff-scoped Ruff lint and LOC minimalism report."""
    parser = argparse.ArgumentParser(
        description="Run diff-scoped Ruff lint and minimalism LOC report."
    )
    parser.add_argument(
        "--base",
        default="origin/main",
        help="Base git ref or commit SHA to diff against (default: origin/main).",
    )
    parser.add_argument(
        "--head",
        default=None,
        help="Optional head git ref (default: working tree for local runs).",
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Path to the git repository root (default: current directory).",
    )
    parser.add_argument(
        "--github-summary",
        default=os.environ.get("GITHUB_STEP_SUMMARY"),
        help="Path to write GitHub Actions step summary markdown.",
    )
    parser.add_argument(
        "--github-output",
        default=os.environ.get("GITHUB_OUTPUT"),
        help="Path to write GitHub Actions step outputs.",
    )
    parser.add_argument(
        "--markdown-out",
        default=None,
        help="Optional path to write the rendered markdown report.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    base_sha = resolve_diff_base(repo_root, args.base, args.head)
    changed_lines, file_stats = collect_diff(repo_root, base_sha, args.head)

    violations = run_diff_ruff(repo_root, changed_lines)
    violations.extend(find_bypass_violations(repo_root, changed_lines))
    violations.sort(key=lambda v: (v.path, v.line, v.column, v.code))

    by_area, total, large_files = aggregate_loc(file_stats)
    advisories = find_helper_advisories(repo_root, changed_lines)
    markdown = render_markdown_report(by_area, total, large_files, advisories, violations)
    should_comment = (
        total.net > NET_COMMENT_THRESHOLD or total.total > CHANGED_COMMENT_THRESHOLD
    )

    if args.github_summary:
        with open(args.github_summary, "a", encoding="utf-8") as handle:
            handle.write(markdown)
    if args.markdown_out:
        Path(args.markdown_out).write_text(markdown, encoding="utf-8")
    if args.github_output:
        _write_github_output(args.github_output, should_comment, markdown)

    for v in violations:
        print(f"{v.path}:{v.line}:{v.column}: {v.code} {v.message}", file=sys.stderr)

    print(markdown)
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
