# SPDX-License-Identifier: Apache-2.0
"""Coverage verification for the 2,732-commit historical bug-to-property-test manifest."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

from hypothesis import is_hypothesis_test
from hypothesis.stateful import RuleBasedStateMachine

_PROP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PROP_DIR.parents[1]
_MANIFEST_PATH = _PROP_DIR / "bug_catalog_manifest.json"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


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


def test_bug_catalog_manifest_covers_all_2732_commits_and_59_families() -> None:
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    metadata = manifest["metadata"]
    families = manifest["families"]
    commits = manifest["commits"]

    assert metadata["total_commits"] == 2732
    assert metadata["total_families"] == 59
    assert metadata["total_subsystems"] == 13
    assert len(commits) == 2732
    assert len(families) == 59

    subsystems = {entry["subsystem"] for entry in families.values()}
    assert len(subsystems) == 13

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
