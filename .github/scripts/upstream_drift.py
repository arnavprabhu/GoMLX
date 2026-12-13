#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only upstream drift detector against jundot/omlx."""

from __future__ import annotations

import argparse
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from check_guardrails import Policy, classify_protected_capabilities, load_policy


@dataclass
class UpstreamCommit:
    """An unmerged upstream commit classified against GoMLX governance policy."""

    sha: str
    short_sha: str
    date: str
    subject: str
    files: list[str] = field(default_factory=list)
    denylist_hits: list[str] = field(default_factory=list)
    protected_hits: list[tuple[str, str]] = field(default_factory=list)
    added_lines: int = 0
    deleted_lines: int = 0

    @property
    def net_loc(self) -> int:
        return self.added_lines - self.deleted_lines


def _run_git(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")


def _validate_git_ref(ref: str, *, name: str) -> str:
    if (
        not ref
        or ref.startswith("-")
        or any(ch.isspace() for ch in ref)
        or ".." in ref
        or "//" in ref
        or ref.endswith("/")
        or ref.endswith(".lock")
        or not _GIT_REF_RE.fullmatch(ref)
    ):
        raise ValueError(f"Invalid {name}: {ref!r}")
    return ref


def _parse_commit_numstat(output: str) -> tuple[list[str], int, int]:
    """Parse `git diff-tree --numstat` output into (files, added_lines, deleted_lines)."""
    files: list[str] = []
    added_total = 0
    deleted_total = 0
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        added_raw, deleted_raw, path = parts
        rel = path.strip()
        if rel:
            files.append(rel)
        if added_raw != "-" and deleted_raw != "-":
            added_total += int(added_raw)
            deleted_total += int(deleted_raw)
    return files, added_total, deleted_total


def collect_upstream_drift(
    repo_root: Path,
    policy: Policy,
    *,
    local_ref: str = "HEAD",
    upstream_ref: str = "upstream/main",
) -> list[UpstreamCommit]:
    """Return unmerged commits on upstream_ref classified against policy."""
    local_ref = _validate_git_ref(local_ref, name="local_ref")
    upstream_ref = _validate_git_ref(upstream_ref, name="upstream_ref")
    log_out = _run_git(
        repo_root,
        "log",
        "--no-merges",
        "--cherry-pick",
        "--right-only",
        "--format=%H%x1f%h%x1f%cs%x1f%s",
        "--end-of-options",
        f"{local_ref}...{upstream_ref}",
        "--",
    )
    commits: list[UpstreamCommit] = []
    for line in log_out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\x1f", 3)
        if len(parts) != 4:
            continue
        sha, short_sha, commit_date, subject = parts
        numstat_out = _run_git(
            repo_root,
            "diff-tree",
            "--no-commit-id",
            "--numstat",
            "--no-renames",
            "-r",
            "--root",
            sha,
        )
        files, added_lines, deleted_lines = _parse_commit_numstat(numstat_out)
        denylist_hits = sorted(f for f in files if f in policy.deleted_files_denylist)
        protected_hits: list[tuple[str, str]] = []
        for rel in sorted(files):
            for capability in classify_protected_capabilities(
                rel, policy.protected_capabilities
            ):
                protected_hits.append((capability, rel))
        commits.append(
            UpstreamCommit(
                sha=sha,
                short_sha=short_sha,
                date=commit_date,
                subject=subject,
                files=files,
                denylist_hits=denylist_hits,
                protected_hits=protected_hits,
                added_lines=added_lines,
                deleted_lines=deleted_lines,
            )
        )
    return commits


def format_drift_report(
    commits: list[UpstreamCommit],
    *,
    upstream_repo: str = "jundot/omlx",
    upstream_branch: str = "main",
    max_listed: int = 100,
) -> str:
    """Render a read-only Markdown drift report."""
    denylist_commits = [c for c in commits if c.denylist_hits]
    protected_commits = [c for c in commits if c.protected_hits]
    total_added = sum(c.added_lines for c in commits)
    total_deleted = sum(c.deleted_lines for c in commits)
    total_net = total_added - total_deleted

    lines = [
        f"## Upstream Drift Report (`{upstream_repo}` `{upstream_branch}`)",
        "",
        "Read-only summary of unmerged upstream commits. Review and cherry-pick manually; never auto-merge.",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Unmerged commits | {len(commits)} |",
        f"| Total LOC delta (added / deleted / net) | +{total_added} / -{total_deleted} ({total_net:+d}) |",
        f"| Commits colliding with deleted vendored/denylisted paths (`cf7d927d`) | {len(denylist_commits)} |",
        f"| Commits touching protected GoMLX capability surfaces | {len(protected_commits)} |",
    ]

    if denylist_commits:
        lines.extend(
            [
                "",
                "### Deleted-File Denylist Collisions (`cf7d927d`)",
                "",
                "| Commit | Date | Subject | Colliding Paths |",
                "| --- | --- | --- | --- |",
            ]
        )
        for commit in denylist_commits:
            paths = ", ".join(f"`{p}`" for p in commit.denylist_hits)
            subject = commit.subject.replace("|", "\\|")
            lines.append(
                f"| `{commit.short_sha}` | {commit.date} | {subject} | {paths} |"
            )

    if protected_commits:
        lines.extend(
            [
                "",
                "### Protected Capability Overlaps",
                "",
                "| Commit | Date | Subject | Capabilities & Paths |",
                "| --- | --- | --- | --- |",
            ]
        )
        for commit in protected_commits:
            details = ", ".join(
                f"{cap}: `{path}`" for cap, path in commit.protected_hits
            )
            subject = commit.subject.replace("|", "\\|")
            lines.append(
                f"| `{commit.short_sha}` | {commit.date} | {subject} | {details} |"
            )

    lines.extend(["", "### Unmerged Upstream Commits", ""])
    if not commits:
        lines.append("No unmerged upstream commits found.")
    else:
        lines.append("| Commit | Date | Net LOC | Classification | Subject |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for commit in commits[:max_listed]:
            tags: list[str] = []
            if commit.denylist_hits:
                tags.append("denylist-collision")
            if commit.protected_hits:
                tags.append("protected-capability")
            classification = ", ".join(tags) if tags else "standard"
            subject = commit.subject.replace("|", "\\|")
            loc_cell = (
                f"{commit.net_loc:+d} (+{commit.added_lines}/-{commit.deleted_lines})"
            )
            lines.append(
                f"| `{commit.short_sha}` | {commit.date} | {loc_cell} | {classification} | {subject} |"
            )
        if len(commits) > max_listed:
            lines.append("")
            lines.append(
                f"_Showing first {max_listed} of {len(commits)} unmerged commits._"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for upstream drift classification."""
    parser = argparse.ArgumentParser(
        description="Report unmerged upstream commits and conflict surfaces."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--local-ref", default="HEAD")
    parser.add_argument("--upstream-ref", default="upstream/main")
    parser.add_argument("--upstream-repo", default="jundot/omlx")
    parser.add_argument("--upstream-branch", default="main")
    parser.add_argument("--summary-file", type=Path, default=None)
    parser.add_argument("--output-file", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    policy_path = args.policy or (repo_root / ".github" / "governance_policy.json")
    policy = load_policy(policy_path)

    commits = collect_upstream_drift(
        repo_root,
        policy,
        local_ref=args.local_ref,
        upstream_ref=args.upstream_ref,
    )
    report = format_drift_report(
        commits,
        upstream_repo=args.upstream_repo,
        upstream_branch=args.upstream_branch,
    )
    print(report)

    if args.summary_file is not None:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_file.open("a", encoding="utf-8") as handle:
            handle.write(report)

    if args.output_file is not None:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        args.output_file.write_text(report, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
