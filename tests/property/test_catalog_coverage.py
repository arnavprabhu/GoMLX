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
    from hypothesis import is_hypothesis_test, settings
    from hypothesis.stateful import RuleBasedStateMachine
except ImportError:
    _HYPOTHESIS_AVAILABLE = False

_PROP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PROP_DIR.parents[1]
_MANIFEST_PATH = _PROP_DIR / "bug_catalog_manifest.json"
_FORMAL_CONFORMANCE_PATH = (
    _REPO_ROOT / "tests" / "formal" / "test_formal_live_conformance.py"
)
_FORMAL_REGISTRY_PATH = (
    _REPO_ROOT / "tests" / "formal" / "formal_invariant_registry.json"
)
_SYM_BLOCK_INT_NATIVE_ALLOWLIST = frozenset({"INV-Q25"})
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_PR_NUMBER_RE = re.compile(r"^[1-9][0-9]*$")
_PR_SUFFIX_RE = re.compile(r"\(#([1-9][0-9]*)\)\s*$")
_PR_MERGE_RE = re.compile(r"^Merge pull request #([1-9][0-9]*)\b")
_GITHUB_PR_REF_RE = re.compile(r"^refs/pull/([1-9][0-9]*)/merge$")
_FIX_SUBJECT_RE = re.compile(r"^fix(\([^)]*\))?[:\s]", re.IGNORECASE)
_HARDCODED_SETTING_KWARGS = frozenset({"max_examples", "stateful_step_count"})
_NATIVE_KERNEL_MODULES = frozenset({"fast", "qmm_fast"})
_REPO_ROOT_NAMES = frozenset({"_REPO_ROOT", "REPO_ROOT", "PROJECT_ROOT", "__file__"})
_SOURCE_FILE_SUFFIXES = (
    ".py",
    ".swift",
    ".rb",
    ".toml",
    ".js",
    ".ts",
    ".html",
    ".css",
    ".yml",
    ".yaml",
    ".metal",
    ".cpp",
    ".h",
    ".mm",
    ".c",
    ".sh",
)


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


def _extract_merge_pr_number(subject: str) -> str | None:
    match = _PR_MERGE_RE.match(subject)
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


def _merged_pr_commit_shas(
    pull_requests: dict[str, object],
) -> tuple[set[str], set[str]]:
    """Resolve first-parent merge commits matching mapped PR numbers.

    Returns ``(matched_pr_numbers, merged_commit_shas)`` where
    ``merged_commit_shas`` contains every commit in ``merge^1..merge^2`` for
    each first-parent merge commit on ``HEAD`` whose subject matches
    ``Merge pull request #<N>`` and whose ``<N>`` is in ``pull_requests``.
    """
    if not pull_requests:
        return set(), set()

    log_output = _git_stdout(
        "log", "--first-parent", "--merges", "--format=%H %s", "HEAD"
    )
    matched_prs: set[str] = set()
    merged_shas: set[str] = set()
    for line in log_output.splitlines():
        if not line:
            continue
        merge_sha, _, subject = line.partition(" ")
        pr_number = _extract_merge_pr_number(subject)
        if pr_number is not None and pr_number in pull_requests:
            matched_prs.add(pr_number)
            branch_shas = _git_stdout(
                "rev-list", f"{merge_sha}^1..{merge_sha}^2"
            ).splitlines()
            merged_shas.update(sha for sha in branch_shas if sha)
    return matched_prs, merged_shas


def _find_unmatched_pull_requests(
    pull_requests: dict[str, object],
    suffix_pr_numbers: set[str],
    merged_pr_numbers: set[str],
    active_pr: str | None,
) -> list[str]:
    """Return sorted PR keys with no matching suffix, first-parent merge, or active PR."""
    resolved = suffix_pr_numbers | merged_pr_numbers
    if active_pr is not None:
        resolved.add(active_pr)
    return sorted((pr for pr in pull_requests if pr not in resolved), key=int)


def _is_commit_mapped(
    sha: str,
    subject: str,
    commits: dict[str, object],
    pull_requests: dict[str, object],
    active_pr: str | None,
    pr_shas: set[str],
    merged_pr_shas: set[str] | None = None,
) -> bool:
    if sha in commits:
        return True
    if merged_pr_shas and sha in merged_pr_shas:
        return True
    pr_number = _extract_pr_number(subject)
    if pr_number is not None and pr_number in pull_requests:
        return True
    return active_pr is not None and active_pr in pull_requests and sha in pr_shas


def _head_commits() -> list[tuple[str, str]]:
    _assert_not_shallow_repo()
    log_output = _git_stdout("log", "--format=%H %s", "HEAD")
    head_commits: list[tuple[str, str]] = []
    for line in log_output.splitlines():
        if not line:
            continue
        sha, _, subject = line.partition(" ")
        head_commits.append((sha, subject))
    return head_commits


def _fix_commits_in_head() -> list[tuple[str, str]]:
    return [
        (sha, subject)
        for sha, subject in _head_commits()
        if _FIX_SUBJECT_RE.match(subject)
    ]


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


def _decorator_name(dec: ast.expr) -> str | None:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return None


def _find_given_decorator(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ast.Call | None:
    for dec in func.decorator_list:
        if isinstance(dec, ast.Call) and _decorator_name(dec) == "given":
            return dec
    return None


def _given_bound_parameters(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    given_call: ast.Call,
) -> list[str]:
    kw_names = [kw.arg for kw in given_call.keywords if kw.arg is not None]
    kw_set = set(kw_names)
    pos_args = [
        arg.arg
        for arg in (*func.args.posonlyargs, *func.args.args)
        if arg.arg != "self" and arg.arg not in kw_set
    ]
    n_pos = len(given_call.args)
    bound_pos = pos_args[-n_pos:] if n_pos > 0 else []
    return [*bound_pos, *kw_names]


def _is_throwaway_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assign):
        return all(isinstance(t, ast.Name) and t.id == "_" for t in stmt.targets)
    if isinstance(stmt, ast.AnnAssign):
        return isinstance(stmt.target, ast.Name) and stmt.target.id == "_"
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Name)


def _collect_non_throwaway_loads(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[str]:
    throwaway_ids: set[int] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.stmt) and _is_throwaway_stmt(node):
            for child in ast.walk(node):
                throwaway_ids.add(id(child))

    loaded: set[str] = set()
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and id(node) not in throwaway_ids
        ):
            loaded.add(node.id)
    return loaded


def _is_repo_source_read_text(call: ast.Call) -> bool:
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "read_text"):
        return False
    receiver = call.func.value
    for node in ast.walk(receiver):
        if isinstance(node, ast.Name) and node.id in _REPO_ROOT_NAMES:
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lower = node.value.lower()
            if lower.endswith(_SOURCE_FILE_SUFFIXES):
                return True
    return False


def _is_state_machine_class(cls: ast.ClassDef) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id == "RuleBasedStateMachine":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "RuleBasedStateMachine":
            return True
    return False


def _is_state_machine_runner(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        if isinstance(callee, ast.Name) and callee.id == "run_state_machine_as_test":
            return True
        if (
            isinstance(callee, ast.Attribute)
            and callee.attr == "run_state_machine_as_test"
        ):
            return True
    return False


def _validate_hypothesis_function_ast(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    label: str,
) -> list[str]:
    violations: list[str] = []
    given_call = _find_given_decorator(func)
    if given_call is None and not _is_state_machine_runner(func):
        violations.append(
            f"{label}:{func.lineno} {func.name} is missing @given decorator"
        )
    elif given_call is not None:
        bound_params = _given_bound_parameters(func, given_call)
        real_loads = _collect_non_throwaway_loads(func)
        for param in bound_params:
            if param not in real_loads:
                violations.append(
                    f"{label}:{func.lineno} {func.name} has unused or discarded "
                    f"@given parameter '{param}'"
                )

    for node in ast.walk(func):
        if isinstance(node, ast.Call) and _is_repo_source_read_text(node):
            violations.append(
                f"{label}:{node.lineno} {func.name} calls .read_text() on a "
                f"repository source file: {ast.unparse(node)}"
            )
    return violations


def _validate_property_source_ast(source: str, filename: str) -> list[str]:
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []
    for node in tree.body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.name.startswith("test_"):
            violations.extend(_validate_hypothesis_function_ast(node, filename))
        elif isinstance(node, ast.ClassDef) and _is_state_machine_class(node):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Call) and _is_repo_source_read_text(sub):
                            violations.append(
                                f"{filename}:{sub.lineno} {node.name}.{item.name} "
                                f"calls .read_text() on a repository source file: "
                                f"{ast.unparse(sub)}"
                            )
    return violations


def _validate_mapped_node_ast(
    node_id: str,
    ast_cache: dict[Path, ast.Module],
) -> list[str]:
    parts = node_id.split("::")
    rel_file = Path(parts[0])
    file_path = _REPO_ROOT / rel_file
    tree = ast_cache.get(file_path)
    if tree is None:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(rel_file))
        ast_cache[file_path] = tree

    target_name = parts[1]
    if len(parts) == 3:
        sm_name = target_name.removeprefix("Test")
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == sm_name:
                if not _is_state_machine_class(node):
                    return [
                        f"{node_id} class {sm_name} is not a RuleBasedStateMachine subclass"
                    ]
                violations: list[str] = []
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.Call) and _is_repo_source_read_text(
                                sub
                            ):
                                violations.append(
                                    f"{rel_file}:{sub.lineno} {sm_name}.{item.name} "
                                    f"calls .read_text() on a repository source file"
                                )
                return violations
        return [f"{node_id} state machine class {sm_name} not found in AST"]

    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == target_name
        ):
            return _validate_hypothesis_function_ast(node, str(rel_file))
    return [f"{node_id} function {target_name} not found in AST"]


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

    head_commits = _head_commits()
    suffix_pr_numbers = {
        pr_num
        for _, subject in head_commits
        if (pr_num := _extract_pr_number(subject)) is not None
    }
    merged_pr_numbers, merged_pr_shas = _merged_pr_commit_shas(pull_requests)
    active_pr = _active_pr_number()
    pr_shas = _pr_commit_shas() if active_pr is not None else set()

    unmatched_prs = _find_unmatched_pull_requests(
        pull_requests, suffix_pr_numbers, merged_pr_numbers, active_pr
    )
    assert not unmatched_prs, (
        f"Found {len(unmatched_prs)} unmatched pull_requests key(s) in manifest "
        "(no matching (#N) suffix, first-parent merge commit, or active PR ref): "
        + ", ".join(f"#{pr}" for pr in unmatched_prs)
    )

    unmapped = [
        (sha, subject)
        for sha, subject in head_commits
        if _FIX_SUBJECT_RE.match(subject)
        and not _is_commit_mapped(
            sha, subject, commits, pull_requests, active_pr, pr_shas, merged_pr_shas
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
    ast_violations: list[str] = []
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
            ast_violations.extend(_validate_mapped_node_ast(node_id, ast_cache))

    assert (
        not ast_violations
    ), "AST quality violations in mapped property tests:\n" + "\n".join(
        f"  {v}" for v in ast_violations
    )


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


def test_property_suite_ast_quality_checks() -> None:
    violations: list[str] = []
    for prop_file in sorted(_PROP_DIR.glob("test_prop_*.py")):
        rel = str(prop_file.relative_to(_REPO_ROOT))
        violations.extend(
            _validate_property_source_ast(prop_file.read_text(encoding="utf-8"), rel)
        )
    assert (
        not violations
    ), "AST quality violations in tests/property/test_prop_*.py:\n" + "\n".join(
        f"  {v}" for v in violations
    )


def test_ast_gate_rejects_unused_given_parameter() -> None:
    source = """
from hypothesis import given, strategies as st

@given(x=st.integers(), unused_flag=st.booleans())
def test_sample(x: int, unused_flag: bool) -> None:
    assert x == x
"""
    violations = _validate_property_source_ast(source, "test_prop_fake.py")
    assert any("unused_flag" in v for v in violations)


def test_ast_gate_rejects_throwaway_discard_assignment() -> None:
    source = """
from hypothesis import given, strategies as st

@given(dep_idx=st.integers(0, 10))
def test_sample(dep_idx: int) -> None:
    deps = ["a", "b"]
    _ = deps[dep_idx % len(deps)]
    assert len(deps) == 2
"""
    violations = _validate_property_source_ast(source, "test_prop_fake.py")
    assert any("dep_idx" in v for v in violations)


def test_ast_gate_rejects_top_level_test_without_given() -> None:
    source = """
def test_plain_unit_test() -> None:
    assert 1 + 1 == 2
"""
    violations = _validate_property_source_ast(source, "test_prop_fake.py")
    assert any("missing @given" in v for v in violations)


def test_ast_gate_rejects_repo_source_read_text_grep() -> None:
    source = """
from hypothesis import given, strategies as st

@given(x=st.integers())
def test_source_grep(x: int) -> None:
    src = (_REPO_ROOT / "apps/omlx-mac/Sources/Updater/AppUpdater.swift").read_text(encoding="utf-8")
    assert "diskutil" in src
    assert isinstance(x, int)
"""
    violations = _validate_property_source_ast(source, "test_prop_fake.py")
    assert any(".read_text()" in v for v in violations)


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


def _collect_ast_symbol_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


def _find_pure_python_sym_int_skips(
    source: str,
    filename: str,
    registry: dict[str, dict[str, object]] | None = None,
) -> list[str]:
    """Return violations for pure-Python tests or silent branches gated on sym_int_available()."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    sym_block_invariants_by_fn: dict[str, list[tuple[str, set[str]]]] = {}
    if registry is not None:
        for inv_id, spec in registry.items():
            if (
                spec.get("production_target") == "omlx/sym_block_int.py"
                and inv_id not in _SYM_BLOCK_INT_NATIVE_ALLOWLIST
            ):
                live_node = spec.get("live_test_node")
                prod_syms = spec.get("production_symbols")
                if (
                    isinstance(live_node, str)
                    and "::" in live_node
                    and isinstance(prod_syms, list)
                ):
                    fn_name = live_node.split("::", 1)[1]
                    sym_block_invariants_by_fn.setdefault(fn_name, []).append(
                        (inv_id, {s for s in prod_syms if isinstance(s, str)})
                    )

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

        for stmt in ast.walk(node):
            if (
                isinstance(stmt, ast.If)
                and _node_references_sym_int_available(stmt.test)
                and not stmt.orelse
                and not any(_node_calls_skip(body_stmt) for body_stmt in stmt.body)
            ):
                violations.append(
                    f"{filename}:{stmt.lineno}: {node.name} has silent "
                    "sym_int_available() if-block without an else branch"
                )

        if node.name in sym_block_invariants_by_fn:
            for inv_id, prod_syms in sym_block_invariants_by_fn[node.name]:
                if has_decorator_skip or has_body_skip:
                    violations.append(
                        f"{filename}:{node.lineno}: {node.name} ({inv_id}) targets "
                        "omlx/sym_block_int.py but skips on sym_int_available()"
                    )
                    continue
                for stmt in ast.walk(node):
                    if (
                        isinstance(stmt, ast.If)
                        and _node_references_sym_int_available(stmt.test)
                        and not any(
                            _node_calls_skip(body_stmt) for body_stmt in stmt.body
                        )
                    ):
                        body_syms = _collect_ast_symbol_names(
                            ast.Module(body=stmt.body, type_ignores=[])
                        )
                        gated = sorted(body_syms & prod_syms)
                        if gated:
                            violations.append(
                                f"{filename}:{stmt.lineno}: {node.name} ({inv_id}) "
                                f"gates omlx/sym_block_int.py symbol(s) {gated} on "
                                "sym_int_available()"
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
    registry_raw = json.loads(_FORMAL_REGISTRY_PATH.read_text(encoding="utf-8"))
    invariants = registry_raw["invariants"]
    violations = _find_pure_python_sym_int_skips(
        _FORMAL_CONFORMANCE_PATH.read_text(encoding="utf-8"),
        rel,
        registry=invariants,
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

    silent_if = (
        "def test_silent_sym_int_if():\n"
        "    if fast.sym_int_available():\n"
        "        fast.sym_fwht_128(x)\n"
    )
    silent_hits = _find_pure_python_sym_int_skips(silent_if, "synthetic_formal.py")
    assert len(silent_hits) == 1 and "without an else branch" in silent_hits[0]

    bundled_skip = (
        "def test_live_bundled_sym_block():\n"
        "    if not fast.sym_int_available():\n"
        "        pytest.skip('unavailable')\n"
        "    fast.sym_gather_qmv(x, W, S, idx, 6)\n"
        "    compute_block_hessian(x)\n"
    )
    synthetic_registry: dict[str, dict[str, object]] = {
        "INV-Q20": {
            "production_target": "omlx/sym_block_int.py",
            "live_test_node": "tests/formal/test_formal_live_conformance.py::test_live_bundled_sym_block",
            "production_symbols": ["compute_block_hessian", "pack_sym_weights"],
        },
        "INV-Q25": {
            "production_target": "omlx/sym_block_int.py",
            "live_test_node": "tests/formal/test_formal_live_conformance.py::test_live_allowlisted_q25",
            "production_symbols": ["pack_sym_weights"],
        },
    }
    bundled_hits = _find_pure_python_sym_int_skips(
        bundled_skip, "synthetic_formal.py", registry=synthetic_registry
    )
    assert len(bundled_hits) == 1 and "INV-Q20" in bundled_hits[0]

    allowlisted_q25 = (
        "def test_live_allowlisted_q25():\n"
        "    if not fast.sym_int_available():\n"
        "        pytest.skip('unavailable')\n"
        "    fast.sym_dequant(pw, sc, 2)\n"
        "    pack_sym_weights(w, 2)\n"
    )
    assert (
        _find_pure_python_sym_int_skips(
            allowlisted_q25, "synthetic_formal.py", registry=synthetic_registry
        )
        == []
    )


def test_profile_settings_scales_with_deep_profile() -> None:
    from .conftest import profile_settings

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


def test_extract_merge_pr_number_matches_github_merge_subjects() -> None:
    assert (
        _extract_merge_pr_number(
            "Merge pull request #408 from arnavprabhu/stitch/fix-models"
        )
        == "408"
    )
    assert _extract_merge_pr_number("Merge pull request #12") == "12"
    assert _extract_merge_pr_number("Merge pull request #0 from foo/bar") is None
    assert _extract_merge_pr_number("Merge branch 'main' into feature") is None
    assert _extract_merge_pr_number("fix: handle error (#408)") is None


def test_merge_commit_ancestry_maps_multi_commit_pr_and_rejects_direct_or_spoofed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test Author",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test Author",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }

    def run_git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    run_git("init", "-b", "main")
    (tmp_path / "app.txt").write_text("base\n", encoding="utf-8")
    run_git("add", "app.txt")
    run_git("commit", "-m", "chore: initial commit")

    # Multi-commit PR #408 merged via standard GitHub merge commit (no (#408) suffix).
    run_git("checkout", "-b", "pr-408")
    (tmp_path / "app.txt").write_text("fix 1\n", encoding="utf-8")
    run_git("commit", "-am", "fix: first branch fix without suffix")
    pr408_fix1 = run_git("rev-parse", "HEAD")
    (tmp_path / "app.txt").write_text("fix 2\n", encoding="utf-8")
    run_git("commit", "-am", "fix(ui): second branch fix without suffix")
    pr408_fix2 = run_git("rev-parse", "HEAD")
    run_git("checkout", "main")
    run_git(
        "merge",
        "--no-ff",
        "pr-408",
        "-m",
        "Merge pull request #408 from arnavprabhu/pr-408",
    )

    # Direct unmapped fix commit pushed straight to main.
    (tmp_path / "direct.txt").write_text("direct\n", encoding="utf-8")
    run_git("add", "direct.txt")
    run_git("commit", "-m", "fix: unmapped direct commit on main")
    direct_fix = run_git("rev-parse", "HEAD")

    # Side branch containing a spoofed "Merge pull request #999" merge commit
    # merged into main under an unmapped PR #777.
    run_git("checkout", "-b", "spoof-outer")
    run_git("checkout", "-b", "spoof-inner")
    (tmp_path / "spoof.txt").write_text("spoof\n", encoding="utf-8")
    run_git("add", "spoof.txt")
    run_git("commit", "-m", "fix: spoofed side-branch fix")
    spoof_fix = run_git("rev-parse", "HEAD")
    run_git("checkout", "spoof-outer")
    run_git(
        "merge",
        "--no-ff",
        "spoof-inner",
        "-m",
        "Merge pull request #999 from evil/spoof",
    )
    run_git("checkout", "main")
    run_git(
        "merge",
        "--no-ff",
        "spoof-outer",
        "-m",
        "Merge pull request #777 from evil/outer",
    )

    monkeypatch.setattr(sys.modules[__name__], "_REPO_ROOT", tmp_path)
    pull_requests: dict[str, object] = {
        "408": ["13.1", "UI, Apps & Packaging", 0],
        "999": ["13.1", "UI, Apps & Packaging", 0],
    }

    matched_prs, merged_shas = _merged_pr_commit_shas(pull_requests)
    assert matched_prs == {"408"}
    assert pr408_fix1 in merged_shas
    assert pr408_fix2 in merged_shas
    assert direct_fix not in merged_shas
    assert spoof_fix not in merged_shas

    assert _is_commit_mapped(
        pr408_fix1,
        "fix: first branch fix without suffix",
        {},
        pull_requests,
        None,
        set(),
        merged_shas,
    )
    assert _is_commit_mapped(
        pr408_fix2,
        "fix(ui): second branch fix without suffix",
        {},
        pull_requests,
        None,
        set(),
        merged_shas,
    )
    assert not _is_commit_mapped(
        direct_fix,
        "fix: unmapped direct commit on main",
        {},
        pull_requests,
        None,
        set(),
        merged_shas,
    )
    assert not _is_commit_mapped(
        spoof_fix,
        "fix: spoofed side-branch fix",
        {},
        pull_requests,
        None,
        set(),
        merged_shas,
    )


def test_find_unmatched_pull_requests_flags_orphan_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_requests: dict[str, object] = {
        "55": ["8.1", "Quantization & Custom Kernels", 0],
        "408": ["13.1", "UI, Apps & Packaging", 0],
        "500": ["13.1", "UI, Apps & Packaging", 0],
        "6015": ["2.4", "Prefix & Paged SSD Cache", 3],
        "6527": ["11.3", "Model Patches & Runtime Compat", 4],
    }
    assert _find_unmatched_pull_requests(
        pull_requests,
        suffix_pr_numbers={"55"},
        merged_pr_numbers={"408"},
        active_pr="500",
    ) == ["6015", "6527"]

    # End-to-end check: verify_bug_catalog_manifest fails naming orphan keys.
    manifest_path = tmp_path / "bug_catalog_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "total_commits": 1,
                    "total_pull_requests": 2,
                    "total_families": 1,
                    "total_subsystems": 1,
                },
                "families": {
                    "13.1": {
                        "subsystem": "UI, Apps & Packaging",
                        "node_ids": ["tests/property/test_prop_sample.py::test_ok"],
                    }
                },
                "commits": {
                    "a" * 40: ["13.1", "UI, Apps & Packaging", 0],
                },
                "pull_requests": {
                    "408": ["13.1", "UI, Apps & Packaging", 0],
                    "6015": ["13.1", "UI, Apps & Packaging", 0],
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(sys.modules[__name__], "_head_commits", lambda: [])
    monkeypatch.setattr(
        sys.modules[__name__],
        "_merged_pr_commit_shas",
        lambda _prs: ({"408"}, set()),
    )
    monkeypatch.delenv("GITHUB_REF", raising=False)

    with pytest.raises(AssertionError, match=r"unmatched pull_requests.*#6015"):
        verify_bug_catalog_manifest(ast_only=True)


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
