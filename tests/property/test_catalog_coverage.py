# SPDX-License-Identifier: Apache-2.0
"""Coverage verification for the historical bug-to-property-test manifest."""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_HYPOTHESIS_AVAILABLE = True
try:
    from hypothesis import is_hypothesis_test
    from hypothesis.stateful import RuleBasedStateMachine
except ImportError:
    _HYPOTHESIS_AVAILABLE = False

_PROP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PROP_DIR.parents[1]
_MANIFEST_PATH = _PROP_DIR / "bug_catalog_manifest.json"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_PR_NUMBER_RE = re.compile(r"^[1-9][0-9]*$")
_PR_SUFFIX_RE = re.compile(r"\(#([1-9][0-9]*)\)\s*$")
_GITHUB_PR_REF_RE = re.compile(r"^refs/pull/([1-9][0-9]*)/merge$")
_FIX_SUBJECT_RE = re.compile(r"^fix(\([^)]*\))?[:\s]", re.IGNORECASE)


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


def _parse_node_id(
    node_id: str, repo_root: Path = _REPO_ROOT
) -> tuple[Path, list[str]]:
    parts = node_id.split("::")
    assert 2 <= len(parts) <= 3, f"Malformed pytest node ID: {node_id}"
    rel_file = Path(parts[0])
    file_path = repo_root / rel_file
    assert file_path.is_file(), f"Missing property test file: {file_path}"
    assert rel_file.parts[:2] == (
        "tests",
        "property",
    ), f"Outside tests/property/: {node_id}"
    if len(parts) == 3:
        assert parts[2] == "runTest", f"Unexpected method name in {node_id}"
    return rel_file, parts


def _resolve_node_target(node_id: str) -> tuple[object, object]:
    rel_file, parts = _parse_node_id(node_id)
    module_name = ".".join(rel_file.with_suffix("").parts)
    mod = importlib.import_module(module_name)
    obj = getattr(mod, parts[1])
    if len(parts) == 3:
        return mod, getattr(obj, parts[2])
    return mod, obj


def _is_real_hypothesis_target(mod: object, obj: object, node_id: str) -> bool:
    assert _HYPOTHESIS_AVAILABLE, (
        "hypothesis is required for importlib-based catalog verification; "
        "pass --ast for pure-Python AST verification."
    )
    parts = node_id.split("::")
    if len(parts) == 3:
        cls = getattr(mod, parts[1])
        sm_cls = getattr(mod, parts[1].removeprefix("Test"), None)
        return (
            bool(is_hypothesis_test(obj))
            and isinstance(sm_cls, type)
            and issubclass(sm_cls, RuleBasedStateMachine)
            and getattr(sm_cls, "TestCase", None) is cls
        )
    return bool(is_hypothesis_test(obj))


def _collect_hypothesis_ast_aliases(
    tree: ast.Module,
) -> tuple[set[str], set[str], set[str], set[str]]:
    given_names: set[str] = set()
    hypothesis_modules: set[str] = set()
    state_machine_names: set[str] = set()
    stateful_modules: set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "hypothesis":
                    hypothesis_modules.add(local)
                elif alias.name == "hypothesis.stateful":
                    stateful_modules.add(local)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                local = alias.asname or alias.name
                if node.module == "hypothesis" and alias.name == "given":
                    given_names.add(local)
                elif node.module == "hypothesis" and alias.name == "stateful":
                    stateful_modules.add(local)
                elif (
                    node.module == "hypothesis.stateful"
                    and alias.name == "RuleBasedStateMachine"
                ):
                    state_machine_names.add(local)

    return given_names, hypothesis_modules, state_machine_names, stateful_modules


def _decorator_is_given(
    decorator: ast.expr,
    given_names: set[str],
    hypothesis_modules: set[str],
) -> bool:
    if not isinstance(decorator, ast.Call):
        return False
    func = decorator.func
    if isinstance(func, ast.Name):
        return func.id in given_names
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.attr == "given" and func.value.id in hypothesis_modules
    return False


def _base_is_state_machine(
    base: ast.expr,
    state_machine_names: set[str],
    stateful_modules: set[str],
    hypothesis_modules: set[str],
) -> bool:
    if isinstance(base, ast.Name):
        return base.id in state_machine_names
    if isinstance(base, ast.Attribute) and base.attr == "RuleBasedStateMachine":
        if isinstance(base.value, ast.Name):
            return base.value.id in stateful_modules
        if (
            isinstance(base.value, ast.Attribute)
            and base.value.attr == "stateful"
            and isinstance(base.value.value, ast.Name)
        ):
            return base.value.value.id in hypothesis_modules
    return False


def _class_inherits_state_machine(
    class_name: str,
    classes: dict[str, ast.ClassDef],
    state_machine_names: set[str],
    stateful_modules: set[str],
    hypothesis_modules: set[str],
    seen: set[str] | None = None,
) -> bool:
    visited = set() if seen is None else seen
    if class_name in visited or class_name not in classes:
        return False
    visited.add(class_name)
    for base in classes[class_name].bases:
        if _base_is_state_machine(
            base, state_machine_names, stateful_modules, hypothesis_modules
        ):
            return True
        if isinstance(base, ast.Name) and _class_inherits_state_machine(
            base.id,
            classes,
            state_machine_names,
            stateful_modules,
            hypothesis_modules,
            visited,
        ):
            return True
    return False


def _is_real_hypothesis_target_ast(
    node_id: str,
    *,
    repo_root: Path = _REPO_ROOT,
    ast_cache: dict[Path, ast.Module] | None = None,
) -> bool:
    rel_file, parts = _parse_node_id(node_id, repo_root=repo_root)
    file_path = repo_root / rel_file
    if ast_cache is not None and file_path in ast_cache:
        tree = ast_cache[file_path]
    else:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        if ast_cache is not None:
            ast_cache[file_path] = tree

    (
        given_names,
        hypothesis_modules,
        state_machine_names,
        stateful_modules,
    ) = _collect_hypothesis_ast_aliases(tree)

    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    classes: dict[str, ast.ClassDef] = {}
    assignments: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[node.name] = node
        elif isinstance(node, ast.ClassDef):
            classes[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            assignments[node.target.id] = node.value

    if len(parts) == 2:
        fn = functions.get(parts[1])
        if fn is None:
            return False
        return any(
            _decorator_is_given(dec, given_names, hypothesis_modules)
            for dec in fn.decorator_list
        )

    cls_name = parts[1]
    sm_name = cls_name.removeprefix("Test")
    if sm_name == cls_name:
        return False
    assigned = assignments.get(cls_name)
    if not (
        isinstance(assigned, ast.Attribute)
        and isinstance(assigned.value, ast.Name)
        and assigned.value.id == sm_name
        and assigned.attr == "TestCase"
    ):
        return False
    return _class_inherits_state_machine(
        sm_name,
        classes,
        state_machine_names,
        stateful_modules,
        hypothesis_modules,
    )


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


def verify_bug_catalog_manifest(*, ast_only: bool = False) -> None:
    """Verify git fix-commit coverage, manifest counts, and property test targets."""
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
    assert (
        not unmapped
    ), f"Found {len(unmapped)} unmapped fix commit(s) in HEAD:\n" + "\n".join(
        f"  {sha} {subject}" for sha, subject in unmapped
    )

    assert seen_families == set(
        families.keys()
    ), f"Unrepresented families: {sorted(set(families.keys()) - seen_families)}"

    ast_cache: dict[Path, ast.Module] = {}
    for family_id, fam_spec in families.items():
        assert fam_spec["node_ids"], f"Family {family_id} has no mapped property tests"
        for node_id in fam_spec["node_ids"]:
            assert (
                node_id in referenced_node_ids
            ), f"Property test {node_id} in family {family_id} has 0 mapped commits"
            if ast_only:
                assert _is_real_hypothesis_target_ast(
                    node_id, ast_cache=ast_cache
                ), f"{node_id} is not a Hypothesis @given test or RuleBasedStateMachine"
            else:
                mod, target = _resolve_node_target(node_id)
                assert _is_real_hypothesis_target(
                    mod, target, node_id
                ), f"{node_id} is not a Hypothesis test or RuleBasedStateMachine"


def test_bug_catalog_manifest_covers_all_fix_commits_and_families() -> None:
    verify_bug_catalog_manifest(ast_only=False)


def test_ast_target_verification_accepts_all_manifest_targets() -> None:
    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    ast_cache: dict[Path, ast.Module] = {}
    for fam_spec in manifest["families"].values():
        for node_id in fam_spec["node_ids"]:
            assert _is_real_hypothesis_target_ast(
                node_id, ast_cache=ast_cache
            ), f"{node_id} failed AST verification"


def test_ast_target_verification_rejects_non_hypothesis_targets(tmp_path: Path) -> None:
    prop_dir = tmp_path / "tests" / "property"
    prop_dir.mkdir(parents=True)
    sample = prop_dir / "test_prop_sample.py"
    sample.write_text(
        "from hypothesis import given, strategies as st\n"
        "from hypothesis.stateful import RuleBasedStateMachine\n\n"
        "@given(st.integers())\n"
        "def test_valid_prop(x: int) -> None:\n"
        "    assert x == x\n\n"
        "def test_plain_unit() -> None:\n"
        "    assert True\n\n"
        "class ValidSM(RuleBasedStateMachine):\n"
        "    pass\n\n"
        "TestValidSM = ValidSM.TestCase\n\n"
        "class PlainClass:\n"
        "    TestCase = object\n\n"
        "TestPlainClass = PlainClass.TestCase\n",
        encoding="utf-8",
    )

    assert _is_real_hypothesis_target_ast(
        "tests/property/test_prop_sample.py::test_valid_prop", repo_root=tmp_path
    )
    assert not _is_real_hypothesis_target_ast(
        "tests/property/test_prop_sample.py::test_plain_unit", repo_root=tmp_path
    )
    assert _is_real_hypothesis_target_ast(
        "tests/property/test_prop_sample.py::TestValidSM::runTest", repo_root=tmp_path
    )
    assert not _is_real_hypothesis_target_ast(
        "tests/property/test_prop_sample.py::TestPlainClass::runTest",
        repo_root=tmp_path,
    )


def test_catalog_coverage_fails_on_shallow_checkout(monkeypatch) -> None:
    monkeypatch.setattr(
        sys.modules[__name__],
        "_git_stdout",
        lambda *args: (
            "true\n" if args == ("rev-parse", "--is-shallow-repository") else ""
        ),
    )
    try:
        _assert_not_shallow_repo()
    except AssertionError as exc:
        assert "git fetch --unshallow" in str(exc)
    else:
        raise AssertionError("Expected shallow repository check to fail")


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


def main(argv: list[str] | None = None) -> int:
    """Run bug catalog coverage verification from the command line."""
    parser = argparse.ArgumentParser(
        description="Verify property bug catalog manifest coverage."
    )
    parser.add_argument(
        "--ast",
        action="store_true",
        help="Verify property test targets via Python AST without importing mlx or hypothesis.",
    )
    args = parser.parse_args(argv)
    try:
        verify_bug_catalog_manifest(ast_only=args.ast)
    except AssertionError as exc:
        print(f"Bug catalog coverage check failed: {exc}", file=sys.stderr)
        return 1
    mode = "AST" if args.ast else "importlib"
    print(f"Bug catalog coverage verified ({mode} mode).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
