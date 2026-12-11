# SPDX-License-Identifier: Apache-2.0
"""Coverage verification for the historical bug-to-property-test manifest."""

from __future__ import annotations

import ast
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

from hypothesis import is_hypothesis_test, settings
from hypothesis.stateful import RuleBasedStateMachine

from .conftest import profile_settings

_PROP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PROP_DIR.parents[1]
_MANIFEST_PATH = _PROP_DIR / "bug_catalog_manifest.json"
_FORMAL_CONFORMANCE_PATH = (
    _REPO_ROOT / "tests" / "formal" / "test_formal_live_conformance.py"
)
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_FIX_SUBJECT_RE = re.compile(r"^fix(\([^)]*\))?:")
_HARDCODED_SETTING_KWARGS = frozenset({"max_examples", "stateful_step_count"})
_NATIVE_KERNEL_MODULES = frozenset({"fast", "qmm_fast"})


def _git_stdout(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def _assert_not_shallow_repo() -> None:
    is_shallow = _git_stdout("rev-parse", "--is-shallow-repository").strip()
    assert is_shallow == "false", (
        "Shallow git checkout detected; bug catalog coverage requires full history. "
        "Run `git fetch --unshallow` and re-run pytest."
    )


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


def _find_hardcoded_hypothesis_settings(source: str, filename: str) -> list[str]:
    """Return violations for hardcoded max_examples/stateful_step_count in settings(...)."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_settings_call = (isinstance(func, ast.Name) and func.id == "settings") or (
            isinstance(func, ast.Attribute) and func.attr == "settings"
        )
        if not is_settings_call:
            continue
        for kw in node.keywords:
            if kw.arg in _HARDCODED_SETTING_KWARGS:
                violations.append(
                    f"{filename}:{node.lineno}: hardcoded {kw.arg} in settings(...); "
                    "use profile defaults or profile_settings() from tests.property.conftest"
                )
    return violations


def _node_references_sym_int_available(node: ast.AST) -> bool:
    return any(
        (isinstance(sub, ast.Attribute) and sub.attr == "sym_int_available")
        or (isinstance(sub, ast.Name) and sub.id == "sym_int_available")
        for sub in ast.walk(node)
    )


def _node_calls_skip(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        if (isinstance(func, ast.Name) and func.id == "skip") or (
            isinstance(func, ast.Attribute) and func.attr == "skip"
        ):
            return True
    return False


def _find_pure_python_sym_int_skips(source: str, filename: str) -> list[str]:
    """Return violations for tests that skip on sym_int_available() without native kernel calls."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        has_decorator_skip = any(
            isinstance(dec, ast.Call)
            and (
                (isinstance(dec.func, ast.Attribute) and dec.func.attr == "skipif")
                or (isinstance(dec.func, ast.Name) and dec.func.id == "skipif")
            )
            and _node_references_sym_int_available(dec)
            for dec in node.decorator_list
        )
        has_body_skip = any(
            isinstance(stmt, ast.If)
            and _node_references_sym_int_available(stmt.test)
            and any(_node_calls_skip(body_stmt) for body_stmt in stmt.body)
            for stmt in ast.walk(node)
        )
        if not (has_decorator_skip or has_body_skip):
            continue

        calls_native_kernel = any(
            isinstance(sub, ast.Attribute)
            and isinstance(sub.value, ast.Name)
            and sub.value.id in _NATIVE_KERNEL_MODULES
            and sub.attr != "sym_int_available"
            for sub in ast.walk(node)
        )
        if not calls_native_kernel:
            violations.append(
                f"{filename}:{node.lineno}: {node.name} skips on sym_int_available() "
                "without calling any native kernel"
            )
    return violations


def test_property_tests_have_no_hardcoded_max_examples_overrides() -> None:
    violations: list[str] = []
    for path in sorted(_PROP_DIR.glob("test_prop_*.py")):
        rel = str(path.relative_to(_REPO_ROOT))
        violations.extend(
            _find_hardcoded_hypothesis_settings(path.read_text(encoding="utf-8"), rel)
        )
    assert (
        not violations
    ), "Hardcoded Hypothesis setting overrides found:\n" + "\n".join(
        f"  {v}" for v in violations
    )


def test_formal_conformance_has_no_pure_python_sym_int_skips() -> None:
    rel = str(_FORMAL_CONFORMANCE_PATH.relative_to(_REPO_ROOT))
    violations = _find_pure_python_sym_int_skips(
        _FORMAL_CONFORMANCE_PATH.read_text(encoding="utf-8"), rel
    )
    assert not violations, "Pure-Python sym_int_available() skips found:\n" + "\n".join(
        f"  {v}" for v in violations
    )


def test_ast_guardrails_reject_hardcoded_settings_and_pure_python_skips() -> None:
    bad_prop = (
        "from hypothesis import given, settings, strategies as st\n"
        "@given(x=st.integers())\n"
        "@settings(max_examples=10)\n"
        "def test_bad(x): pass\n"
        "Machine.TestCase.settings = settings(max_examples=12, stateful_step_count=5)\n"
    )
    bad_hits = _find_hardcoded_hypothesis_settings(bad_prop, "synthetic_prop.py")
    assert len(bad_hits) == 3

    good_prop = (
        "from .conftest import profile_settings\n"
        "@profile_settings(ci_max_examples=10)\n"
        "def test_good(x): pass\n"
    )
    assert _find_hardcoded_hypothesis_settings(good_prop, "synthetic_prop.py") == []

    bad_skip = (
        "def test_pure_python_with_skip():\n"
        "    if not fast.sym_int_available():\n"
        "        pytest.skip('unavailable')\n"
        "    assert 1 + 1 == 2\n"
    )
    assert len(_find_pure_python_sym_int_skips(bad_skip, "synthetic_formal.py")) == 1

    good_skip = (
        "def test_native_kernel_with_skip():\n"
        "    if not fast.sym_int_available():\n"
        "        pytest.skip('unavailable')\n"
        "    fast.sym_dequant(pw, sc, 4)\n"
    )
    assert _find_pure_python_sym_int_skips(good_skip, "synthetic_formal.py") == []


def test_profile_settings_scales_with_deep_profile() -> None:
    prev_profile = settings._current_profile
    try:
        settings.load_profile("ci")
        ci_cfg = profile_settings(ci_max_examples=12, ci_stateful_step_count=5)
        assert ci_cfg.max_examples == 12
        assert ci_cfg.stateful_step_count == 5

        settings.load_profile("deep")
        deep_cfg = profile_settings(ci_max_examples=12, ci_stateful_step_count=5)
        assert deep_cfg.max_examples > ci_cfg.max_examples
        assert deep_cfg.stateful_step_count > ci_cfg.stateful_step_count
        assert (
            settings.default.stateful_step_count
            > settings.get_profile("ci").stateful_step_count
        )
    finally:
        settings.load_profile(prev_profile)
