# SPDX-License-Identifier: Apache-2.0
"""Coverage verification for the historical bug-to-property-test manifest."""

from __future__ import annotations

import ast
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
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
_PR_NUMBER_RE = re.compile(r"^[1-9][0-9]*$")
_PR_SUFFIX_RE = re.compile(r"\(#([1-9][0-9]*)\)\s*$")
_GITHUB_PR_REF_RE = re.compile(r"^refs/pull/([1-9][0-9]*)/merge$")
_FIX_SUBJECT_RE = re.compile(r"^fix(\([^)]*\))?[:\s]", re.IGNORECASE)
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


def _git_ref_exists(ref: str) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", ref],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def _assert_not_shallow_repo() -> None:
    is_shallow = _git_stdout("rev-parse", "--is-shallow-repository").strip()
    assert is_shallow == "false", (
        "Shallow git checkout detected; bug catalog coverage requires full history. "
        "Run `git fetch --unshallow` and re-run pytest."
    )


def _extract_pr_number(subject: str) -> str | None:
    match = _PR_SUFFIX_RE.search(subject)
    return match.group(1) if match is not None else None


def _active_pr_number() -> str | None:
    match = _GITHUB_PR_REF_RE.match(os.environ.get("GITHUB_REF", ""))
    return match.group(1) if match is not None else None


def _pr_commit_shas() -> set[str]:
    parents = _git_stdout("rev-list", "--parents", "-n", "1", "HEAD").split()
    if len(parents) >= 3:
        base_ref = parents[1]
        return set(_git_stdout("rev-list", f"{base_ref}..HEAD").splitlines())

    base_branch = os.environ.get("GITHUB_BASE_REF", "").strip()
    if not base_branch:
        return set()
    for candidate in (f"origin/{base_branch}", base_branch):
        if _git_ref_exists(candidate):
            return set(_git_stdout("rev-list", f"{candidate}..HEAD").splitlines())
    return set()


def _is_commit_mapped(
    sha: str,
    subject: str,
    commits: dict[str, object],
    pull_requests: dict[str, object],
    active_pr: str | None,
    pr_shas: set[str],
) -> bool:
    if sha in commits:
        return True
    pr_number = _extract_pr_number(subject)
    if pr_number is not None and pr_number in pull_requests:
        return True
    return active_pr is not None and active_pr in pull_requests and sha in pr_shas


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


def _validate_manifest_entry(
    label: str,
    entry: object,
    families: dict[str, dict[str, object]],
    seen_families: set[str],
    referenced_node_ids: set[str],
) -> None:
    assert (
        isinstance(entry, list) and len(entry) == 3
    ), f"Bad entry for {label}: {entry}"
    family_id, subsystem, node_idx = entry
    assert (
        isinstance(family_id, str) and family_id in families
    ), f"Unknown family_id {family_id} for {label}"
    fam_spec = families[family_id]
    assert subsystem == fam_spec["subsystem"], f"Subsystem mismatch for {label}"
    node_ids = fam_spec["node_ids"]
    assert isinstance(node_ids, list), f"Invalid node_ids for family {family_id}"
    assert (
        isinstance(node_idx, int)
        and not isinstance(node_idx, bool)
        and 0 <= node_idx < len(node_ids)
    ), f"Invalid node_id_index {node_idx} for {label}"
    node_id = node_ids[node_idx]
    assert isinstance(
        node_id, str
    ), f"Invalid node_id {node_id!r} for family {family_id}"
    seen_families.add(family_id)
    referenced_node_ids.add(node_id)


def _validate_pull_requests(
    pull_requests: object,
    families: dict[str, dict[str, object]],
    seen_families: set[str],
    referenced_node_ids: set[str],
) -> None:
    assert isinstance(pull_requests, dict), "pull_requests must be a JSON object"
    for pr_number, entry in pull_requests.items():
        assert isinstance(pr_number, str) and _PR_NUMBER_RE.match(
            pr_number
        ), f"Invalid pull request number: {pr_number!r}"
        _validate_manifest_entry(
            f"PR #{pr_number}", entry, families, seen_families, referenced_node_ids
        )


def test_bug_catalog_manifest_covers_all_fix_commits_and_families() -> None:
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    metadata = manifest["metadata"]
    families = manifest["families"]
    commits = manifest["commits"]
    pull_requests = manifest.get("pull_requests", {})
    assert isinstance(pull_requests, dict), "pull_requests must be a JSON object"

    subsystems = {entry["subsystem"] for entry in families.values()}
    assert len(commits) > 0
    assert len(families) > 0
    assert len(subsystems) > 0
    assert metadata["total_commits"] == len(commits)
    if "pull_requests" in manifest or "total_pull_requests" in metadata:
        assert metadata.get("total_pull_requests") == len(pull_requests)
    assert metadata["total_families"] == len(families)
    assert metadata["total_subsystems"] == len(subsystems)

    seen_families: set[str] = set()
    referenced_node_ids: set[str] = set()

    for sha, entry in commits.items():
        assert _SHA_RE.match(sha), f"Invalid commit SHA: {sha}"
        _validate_manifest_entry(
            sha, entry, families, seen_families, referenced_node_ids
        )

    _validate_pull_requests(pull_requests, families, seen_families, referenced_node_ids)

    active_pr = _active_pr_number()
    pr_shas = _pr_commit_shas() if active_pr is not None else set()
    unmapped = [
        (sha, subject)
        for sha, subject in _fix_commits_in_head()
        if not _is_commit_mapped(
            sha, subject, commits, pull_requests, active_pr, pr_shas
        )
    ]
    assert not unmapped, (
        f"Found {len(unmapped)} unmapped fix commit(s) in HEAD:\n"
        + "\n".join(f"  {sha} {subject}" for sha, subject in unmapped)
    )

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


def _is_unconditional_skip_decorator(decorator: ast.expr) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    return (isinstance(target, ast.Attribute) and target.attr == "skip") or (
        isinstance(target, ast.Name) and target.id == "skip"
    )


def test_property_suite_has_zero_xfails_or_unconditional_skips() -> None:
    """No test file in tests/property/ may use xfail or unconditional skip decorators."""
    for test_file in sorted(_PROP_DIR.glob("test_*.py")):
        tree = ast.parse(test_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "xfail":
                raise AssertionError(
                    f"Forbidden xfail reference in {test_file.name}:{node.lineno}"
                )
            if isinstance(node, ast.Name) and node.id == "xfail":
                raise AssertionError(
                    f"Forbidden xfail reference in {test_file.name}:{node.lineno}"
                )
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for dec in node.decorator_list:
                    if _is_unconditional_skip_decorator(dec):
                        raise AssertionError(
                            f"Forbidden unconditional skip decorator in "
                            f"{test_file.name}:{dec.lineno}"
                        )
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                is_pytestmark = any(
                    isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets
                )
                if is_pytestmark and node.value is not None:
                    marks = (
                        node.value.elts
                        if isinstance(node.value, (ast.List, ast.Tuple))
                        else [node.value]
                    )
                    for mark in marks:
                        if _is_unconditional_skip_decorator(mark):
                            raise AssertionError(
                                f"Forbidden unconditional skip pytestmark in "
                                f"{test_file.name}:{mark.lineno}"
                            )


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


def test_fix_subject_regex_matches_conventional_and_capitalized_prefixes() -> None:
    matching = [
        "fix: handle empty prompt",
        "fix(sym_block_int): harden v2 packer (#55)",
        "Fix streaming quantizer bugs (#56)",
        "FIX: uppercase conventional prefix",
        "Fix(api): capitalized scoped prefix",
    ]
    non_matching = [
        "feat: add PR-number keys",
        "fixture: add test fixture",
        "fixed-point helper cleanup",
        "refactor: fix formatting",
    ]
    for subject in matching:
        assert _FIX_SUBJECT_RE.match(subject), f"Expected match for {subject!r}"
    for subject in non_matching:
        assert not _FIX_SUBJECT_RE.match(subject), f"Unexpected match for {subject!r}"


def test_pr_number_matching_before_and_after_squash_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commits: dict[str, object] = {}
    pull_requests: dict[str, object] = {
        "123": ["8.1", "Quantization & Custom Kernels", 0]
    }
    pr_commit_sha = "a" * 40
    main_commit_sha = "b" * 40

    assert _extract_pr_number("fix(api): guard empty payload (#123)") == "123"
    assert _extract_pr_number("Fix streaming bug (#123)  ") == "123"
    assert _extract_pr_number("fix(api): unmerged commit without suffix") is None

    assert _is_commit_mapped(
        pr_commit_sha,
        "fix(api): guard empty payload (#123)",
        commits,
        pull_requests,
        None,
        set(),
    )
    assert _is_commit_mapped(
        pr_commit_sha,
        "Fix streaming bug (#123)",
        commits,
        pull_requests,
        None,
        set(),
    )
    assert not _is_commit_mapped(
        pr_commit_sha,
        "fix(api): guard empty payload (#999)",
        commits,
        pull_requests,
        None,
        set(),
    )

    monkeypatch.setenv("GITHUB_REF", "refs/pull/123/merge")
    active_pr = _active_pr_number()
    assert active_pr == "123"
    pr_shas = {pr_commit_sha}
    assert _is_commit_mapped(
        pr_commit_sha,
        "fix(api): unmerged PR fix",
        commits,
        pull_requests,
        active_pr,
        pr_shas,
    )
    assert _is_commit_mapped(
        pr_commit_sha,
        "Fix unmerged capitalized PR fix",
        commits,
        pull_requests,
        active_pr,
        pr_shas,
    )
    assert not _is_commit_mapped(
        main_commit_sha,
        "fix(api): unmapped commit already on main",
        commits,
        pull_requests,
        active_pr,
        pr_shas,
    )

    monkeypatch.setenv("GITHUB_REF", "refs/pull/456/merge")
    assert not _is_commit_mapped(
        pr_commit_sha,
        "fix(api): unmapped PR number",
        commits,
        pull_requests,
        _active_pr_number(),
        pr_shas,
    )


def test_pr_commit_shas_reads_merge_commit_and_base_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head_sha = "c" * 40
    base_sha = "d" * 40
    pr_sha = "e" * 40

    def fake_merge_git(*args: str) -> str:
        if args == ("rev-list", "--parents", "-n", "1", "HEAD"):
            return f"{head_sha} {base_sha} {pr_sha}\n"
        if args == ("rev-list", f"{base_sha}..HEAD"):
            return f"{head_sha}\n{pr_sha}\n"
        raise AssertionError(f"Unexpected git args: {args}")

    monkeypatch.setattr(sys.modules[__name__], "_git_stdout", fake_merge_git)
    assert _pr_commit_shas() == {head_sha, pr_sha}

    def fake_linear_git(*args: str) -> str:
        if args == ("rev-list", "--parents", "-n", "1", "HEAD"):
            return f"{pr_sha} {base_sha}\n"
        if args == ("rev-list", "origin/main..HEAD"):
            return f"{pr_sha}\n"
        raise AssertionError(f"Unexpected git args: {args}")

    monkeypatch.setattr(sys.modules[__name__], "_git_stdout", fake_linear_git)
    monkeypatch.setattr(
        sys.modules[__name__],
        "_git_ref_exists",
        lambda ref: ref == "origin/main",
    )
    monkeypatch.setenv("GITHUB_BASE_REF", "main")
    assert _pr_commit_shas() == {pr_sha}


def test_validate_pull_requests_rejects_invalid_keys_and_entries() -> None:
    families: dict[str, dict[str, object]] = {
        "8.1": {
            "subsystem": "Quantization & Custom Kernels",
            "node_ids": [
                "tests/property/test_prop_quantization_and_kernels.py::test_oqh_quantize_dequantize_and_pack_sym_weights_invariants",
            ],
        }
    }
    valid_entry = ["8.1", "Quantization & Custom Kernels", 0]

    for bad_key in ("", "0", "055", "#55", "pr55", "55 "):
        with pytest.raises(AssertionError, match="Invalid pull request number"):
            _validate_pull_requests({bad_key: valid_entry}, families, set(), set())

    with pytest.raises(AssertionError, match="Unknown family_id"):
        _validate_pull_requests(
            {"55": ["99.9", "Quantization & Custom Kernels", 0]}, families, set(), set()
        )

    with pytest.raises(AssertionError, match="Subsystem mismatch"):
        _validate_pull_requests(
            {"55": ["8.1", "Wrong Subsystem", 0]}, families, set(), set()
        )

    with pytest.raises(AssertionError, match="Invalid node_id_index"):
        _validate_pull_requests(
            {"55": ["8.1", "Quantization & Custom Kernels", 1]}, families, set(), set()
        )

    with pytest.raises(AssertionError, match="Invalid node_id_index"):
        _validate_pull_requests(
            {"55": ["8.1", "Quantization & Custom Kernels", True]},
            families,
            set(),
            set(),
        )

    seen_families: set[str] = set()
    referenced_node_ids: set[str] = set()
    _validate_pull_requests(
        {"55": valid_entry}, families, seen_families, referenced_node_ids
    )
    assert seen_families == {"8.1"}
    assert referenced_node_ids == {
        "tests/property/test_prop_quantization_and_kernels.py::test_oqh_quantize_dequantize_and_pack_sym_weights_invariants"
    }
