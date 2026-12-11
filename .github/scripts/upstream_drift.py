#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only upstream drift detector against jundot/omlx."""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from check_guardrails import (
    AdaptedCommit,
    Policy,
    classify_protected_capabilities,
    load_policy,
    match_capability_pattern,
)

_T = TypeVar("_T")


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
    category: str = "actionable"
    exclusion_reason: str | None = None
    excluded_paths: list[str] = field(default_factory=list)
    adapted: AdaptedCommit | None = None


def _run_git(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _match_sha_prefix(sha: str, mapping: Mapping[str, _T]) -> _T | None:
    sha_lower = sha.lower()
    for prefix, value in sorted(
        mapping.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if prefix and sha_lower.startswith(prefix.lower()):
            return value
    return None


def classify_upstream_commit(
    sha: str,
    short_sha: str,
    date: str,
    subject: str,
    files: list[str],
    policy: Policy,
) -> UpstreamCommit:
    """Classify a single upstream commit into adapted, excluded, or actionable."""
    adapted = _match_sha_prefix(sha, policy.adapted_upstream_commits)
    if adapted is not None:
        return UpstreamCommit(
            sha=sha,
            short_sha=short_sha,
            date=date,
            subject=subject,
            files=files,
            category="adapted",
            adapted=adapted,
        )

    exclusion_reason = _match_sha_prefix(sha, policy.excluded_upstream_commits)
    excluded_paths = sorted(
        rel
        for rel in files
        if any(
            match_capability_pattern(rel, pat) for pat in policy.excluded_upstream_paths
        )
    )
    if exclusion_reason is not None or excluded_paths:
        return UpstreamCommit(
            sha=sha,
            short_sha=short_sha,
            date=date,
            subject=subject,
            files=files,
            category="excluded",
            exclusion_reason=exclusion_reason,
            excluded_paths=excluded_paths,
        )

    denylist_hits = sorted(f for f in files if f in policy.deleted_files_denylist)
    protected_hits: list[tuple[str, str]] = []
    for rel in sorted(files):
        for capability in classify_protected_capabilities(
            rel, policy.protected_capabilities
        ):
            protected_hits.append((capability, rel))
    return UpstreamCommit(
        sha=sha,
        short_sha=short_sha,
        date=date,
        subject=subject,
        files=files,
        denylist_hits=denylist_hits,
        protected_hits=protected_hits,
        category="actionable",
    )


def collect_upstream_drift(
    repo_root: Path,
    policy: Policy,
    *,
    local_ref: str = "HEAD",
    upstream_ref: str = "upstream/main",
) -> list[UpstreamCommit]:
    """Return unmerged commits on upstream_ref classified against policy."""
    log_out = _run_git(
        repo_root,
        "log",
        "--no-merges",
        "--cherry-pick",
        "--right-only",
        "--format=%H%x1f%h%x1f%cs%x1f%s",
        f"{local_ref}...{upstream_ref}",
    )
    commits: list[UpstreamCommit] = []
    for line in log_out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\x1f", 3)
        if len(parts) != 4:
            continue
        sha, short_sha, commit_date, subject = parts
        files_out = _run_git(
            repo_root,
            "diff-tree",
            "--no-commit-id",
            "--name-only",
            "-r",
            sha,
        )
        files = [f.strip() for f in files_out.splitlines() if f.strip()]
        commits.append(
            classify_upstream_commit(
                sha=sha,
                short_sha=short_sha,
                date=commit_date,
                subject=subject,
                files=files,
                policy=policy,
            )
        )
    return commits


def _format_exclusion_reason(commit: UpstreamCommit) -> str:
    if commit.exclusion_reason:
        return commit.exclusion_reason.replace("|", "\\|")
    if commit.excluded_paths:
        paths = ", ".join(f"`{p}`" for p in commit.excluded_paths)
        return f"excluded path: {paths}"
    return "excluded"


def format_drift_report(
    commits: list[UpstreamCommit],
    *,
    upstream_repo: str = "jundot/omlx",
    upstream_branch: str = "main",
    max_listed: int = 100,
) -> str:
    """Render a read-only Markdown drift report."""
    actionable_commits = [c for c in commits if c.category == "actionable"]
    excluded_commits = [c for c in commits if c.category == "excluded"]
    adapted_commits = [c for c in commits if c.category == "adapted"]
    denylist_commits = [c for c in actionable_commits if c.denylist_hits]
    protected_commits = [c for c in actionable_commits if c.protected_hits]

    lines = [
        f"## Upstream Drift Report (`{upstream_repo}` `{upstream_branch}`)",
        "",
        "Read-only summary of unmerged upstream commits. Review and cherry-pick manually; never auto-merge.",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Unmerged commits | {len(commits)} |",
        f"| Actionable commits | {len(actionable_commits)} |",
        f"| Excluded commits | {len(excluded_commits)} |",
        f"| Adapted commits | {len(adapted_commits)} |",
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

    lines.extend(["", "### Actionable Upstream Commits", ""])
    if not actionable_commits:
        lines.append("No actionable upstream commits found.")
    else:
        lines.append("| Commit | Date | Classification | Subject |")
        lines.append("| --- | --- | --- | --- |")
        for commit in actionable_commits[:max_listed]:
            tags: list[str] = []
            if commit.denylist_hits:
                tags.append("denylist-collision")
            if commit.protected_hits:
                tags.append("protected-capability")
            classification = ", ".join(tags) if tags else "standard"
            subject = commit.subject.replace("|", "\\|")
            lines.append(
                f"| `{commit.short_sha}` | {commit.date} | {classification} | {subject} |"
            )
        if len(actionable_commits) > max_listed:
            lines.append("")
            lines.append(
                f"_Showing first {max_listed} of {len(actionable_commits)} actionable commits._"
            )

    if excluded_commits:
        lines.extend(
            [
                "",
                "### Excluded Upstream Commits",
                "",
                "| Commit | Date | Reason | Subject |",
                "| --- | --- | --- | --- |",
            ]
        )
        for commit in excluded_commits:
            reason = _format_exclusion_reason(commit)
            subject = commit.subject.replace("|", "\\|")
            lines.append(
                f"| `{commit.short_sha}` | {commit.date} | {reason} | {subject} |"
            )

    if adapted_commits:
        lines.extend(
            [
                "",
                "### Adapted Upstream Commits",
                "",
                "| Commit | Date | GoMLX Commit | PR | Subject |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for commit in adapted_commits:
            local_commit = (
                f"`{commit.adapted.local_commit}`"
                if commit.adapted is not None
                else "-"
            )
            pr_label = (
                f"#{commit.adapted.pr}"
                if commit.adapted is not None and commit.adapted.pr is not None
                else "-"
            )
            subject = commit.subject.replace("|", "\\|")
            lines.append(
                f"| `{commit.short_sha}` | {commit.date} | {local_commit} | {pr_label} | {subject} |"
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
