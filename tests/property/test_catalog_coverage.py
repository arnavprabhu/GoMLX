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

from hypothesis import is_hypothesis_test
from hypothesis.stateful import RuleBasedStateMachine

_PROP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PROP_DIR.parents[1]
_MANIFEST_PATH = _PROP_DIR / "bug_catalog_manifest.json"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_FIX_SUBJECT_RE = re.compile(r"^fix(\([^)]*\))?:")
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


def _validate_hypothesis_function_ast(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    label: str,
) -> list[str]:
    violations: list[str] = []
    given_call = _find_given_decorator(func)
    if given_call is None:
        violations.append(
            f"{label}:{func.lineno} {func.name} is missing @given decorator"
        )
    else:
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

    ast_cache: dict[Path, ast.Module] = {}
    ast_violations: list[str] = []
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
            ast_violations.extend(_validate_mapped_node_ast(node_id, ast_cache))

    assert (
        not ast_violations
    ), "AST quality violations in mapped property tests:\n" + "\n".join(
        f"  {v}" for v in ast_violations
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
        lambda *args: "true\n" if args == ("rev-parse", "--is-shallow-repository") else "",
    )
    try:
        _assert_not_shallow_repo()
    except AssertionError as exc:
        assert "git fetch --unshallow" in str(exc)
    else:
        raise AssertionError("Expected shallow repository check to fail")
