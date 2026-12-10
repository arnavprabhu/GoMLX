# SPDX-License-Identifier: Apache-2.0
"""Coverage verification for the historical bug-to-property-test manifest."""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import is_hypothesis_test
from hypothesis.stateful import RuleBasedStateMachine

_PROP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PROP_DIR.parents[1]
_MANIFEST_PATH = _PROP_DIR / "bug_catalog_manifest.json"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_FIX_SUBJECT_RE = re.compile(r"^fix(\([^)]*\))?!?:", re.IGNORECASE)


def _git_stdout(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return result.stdout


def _assert_not_shallow_repo() -> None:
    is_shallow = _git_stdout("rev-parse", "--is-shallow-repository").strip()
    assert is_shallow == "false", (
        "Shallow git checkout detected; bug catalog coverage requires full history. "
        "Run `git fetch --unshallow` and re-run pytest."
    )


def _require_full_git_repo() -> None:
    if not (_REPO_ROOT / ".git").exists():
        pytest.skip("Git repository metadata (.git) is not available")
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--is-shallow-repository"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        pytest.skip("git executable is not available")
    if res.returncode != 0:
        pytest.skip(f"Unable to query git repository: {res.stderr.strip()}")
    if res.stdout.strip().lower() == "true":
        pytest.skip("Skipping full-history manifest check in shallow clone")


def _fix_commits_in_head() -> list[tuple[str, str]]:
    _assert_not_shallow_repo()
    log_output = _git_stdout("log", "--format=%H %s", "HEAD")
    fix_commits: list[tuple[str, str]] = []
    for line in log_output.splitlines():
        if not line:
            continue
        sha, _, subject = line.partition(" ")
        if _FIX_SUBJECT_RE.match(subject):
            fix_commits.append((sha, subject))
    return fix_commits


def _resolve_node_target(node_id: str) -> tuple[object, object]:
    parts = node_id.split("::")
    assert 2 <= len(parts) <= 3, f"Malformed pytest node ID: {node_id}"
    rel_file = Path(parts[0])
    file_path = _REPO_ROOT / rel_file
    assert file_path.is_file(), f"Missing property test file: {file_path}"
    assert rel_file.parts[:2] == ("tests", "property"), f"Outside tests/property/: {node_id}"

    module_name = ".".join(rel_file.with_suffix("").parts)
    mod = importlib.import_module(module_name)
    obj = getattr(mod, parts[1])
    if len(parts) == 3:
        assert parts[2] == "runTest", f"Unexpected method name in {node_id}"
        return mod, getattr(obj, parts[2])
    return mod, obj


def _is_real_hypothesis_target(mod: object, obj: object, node_id: str) -> bool:
    parts = node_id.split("::")
    if len(parts) == 3:
        cls = getattr(mod, parts[1])
        sm_cls = getattr(mod, parts[1].removeprefix("Test"), None)
        return (
            is_hypothesis_test(obj)
            and isinstance(sm_cls, type)
            and issubclass(sm_cls, RuleBasedStateMachine)
            and getattr(sm_cls, "TestCase", None) is cls
        )
    return is_hypothesis_test(obj)


def test_bug_catalog_manifest_covers_all_fix_commits_and_families() -> None:
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    metadata = manifest["metadata"]
    families = manifest["families"]
    commits = manifest["commits"]

    subsystems = {entry["subsystem"] for entry in families.values()}
    assert len(commits) > 0
    assert len(families) > 0
    assert len(subsystems) > 0
    assert metadata["total_commits"] == len(commits)
    assert metadata["total_families"] == len(families)
    assert metadata["total_subsystems"] == len(subsystems)

    unmapped = [
        (sha, subject)
        for sha, subject in _fix_commits_in_head()
        if sha not in commits
    ]
    assert not unmapped, (
        f"Found {len(unmapped)} unmapped fix commit(s) in HEAD:\n"
        + "\n".join(f"  {sha} {subject}" for sha, subject in unmapped)
    )

    seen_families: set[str] = set()
    referenced_node_ids: set[str] = set()

    for sha, entry in commits.items():
        assert _SHA_RE.match(sha), f"Invalid commit SHA: {sha}"
        assert isinstance(entry, list) and len(entry) == 3, f"Bad entry for {sha}: {entry}"
        family_id, subsystem, node_idx = entry
        assert family_id in families, f"Unknown family_id {family_id} for {sha}"
        fam_spec = families[family_id]
        assert subsystem == fam_spec["subsystem"], f"Subsystem mismatch for {sha}"
        node_ids = fam_spec["node_ids"]
        assert isinstance(node_idx, int) and 0 <= node_idx < len(node_ids)
        seen_families.add(family_id)
        referenced_node_ids.add(node_ids[node_idx])

    assert seen_families == set(families.keys()), (
        f"Unrepresented families: {sorted(set(families.keys()) - seen_families)}"
    )

    for family_id, fam_spec in families.items():
        assert fam_spec["node_ids"], f"Family {family_id} has no mapped property tests"
        for node_id in fam_spec["node_ids"]:
            assert node_id in referenced_node_ids, (
                f"Property test {node_id} in family {family_id} has 0 mapped commits"
            )
            mod, target = _resolve_node_target(node_id)
            assert _is_real_hypothesis_target(mod, target, node_id), (
                f"{node_id} is not a Hypothesis test or RuleBasedStateMachine"
            )


def test_bug_catalog_manifest_covers_all_git_fix_commits() -> None:
    _require_full_git_repo()
    commits = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))["commits"]

    log_output = _git_stdout("log", "--format=%H %s")
    unmapped: list[tuple[str, str]] = []
    for line in log_output.splitlines():
        sha, _, subject = line.partition(" ")
        if _FIX_SUBJECT_RE.match(subject) and sha not in commits:
            unmapped.append((sha, subject))

    assert not unmapped, (
        f"{len(unmapped)} unmapped fix commit(s) missing from bug_catalog_manifest.json:\n"
        + "\n".join(f"  {sha} {subject}" for sha, subject in unmapped)
    )


def test_bug_catalog_manifest_has_no_phantom_shas() -> None:
    _require_full_git_repo()
    commits = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))["commits"]

    all_shas = set(_git_stdout("rev-list", "--all").splitlines())
    phantom_shas = sorted(sha for sha in commits if sha not in all_shas)

    assert not phantom_shas, (
        f"{len(phantom_shas)} phantom SHA(s) in bug_catalog_manifest.json "
        "absent from git rev-list --all:\n"
        + "\n".join(f"  {sha}" for sha in phantom_shas)
    )


def test_catalog_coverage_fails_on_shallow_checkout(monkeypatch) -> None:
    monkeypatch.setattr(
        sys.modules[__name__],
        "_git_stdout",
        lambda *args: "true\n" if args == ("rev-parse", "--is-shallow-repository") else "",
    )
    try:
        _assert_not_shallow_repo()
    except AssertionError as exc:
        assert "git fetch --unshallow" in str(exc)
    else:
        raise AssertionError("Expected shallow repository check to fail")
