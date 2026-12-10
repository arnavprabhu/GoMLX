# SPDX-License-Identifier: Apache-2.0
"""Coverage and mutation-gate verification for tests/formal/ invariants.

Modeled on tests/property/test_catalog_coverage.py, this gate enforces:
1. 100% 1:1 registry mapping between formal_invariant_registry.json and every
   proof test in test_formal_runtime_invariants.py (39) and
   test_formal_math_api_invariants.py (46).
2. Every proof_node, non-null live_test_node, and production_target resolves
   to an existing Python test function / source file.
3. 100% live conformance pairing for every runtime (39/39) and quantization
   (29/29) invariant.
4. Non-vacuity and mutation discipline: every proof test calls
   assert_proven_invariant and zero proof tests call bare assert_unsat.
5. Zero xfail markers or pytest.xfail calls anywhere in tests/formal/.
"""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

_FORMAL_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _FORMAL_DIR.parents[1]
_REGISTRY_PATH = _FORMAL_DIR / "formal_invariant_registry.json"
_PROOF_FILES = (
    _FORMAL_DIR / "test_formal_runtime_invariants.py",
    _FORMAL_DIR / "test_formal_math_api_invariants.py",
)
_LIVE_FILE = _FORMAL_DIR / "test_formal_live_conformance.py"


def _resolve_node_target(node_id: str) -> object:
    parts = node_id.split("::")
    assert len(parts) == 2, f"Malformed pytest node ID: {node_id}"
    rel_file = Path(parts[0])
    file_path = _REPO_ROOT / rel_file
    assert file_path.is_file(), f"Missing formal test file: {file_path}"
    assert rel_file.parts[:2] == (
        "tests",
        "formal",
    ), f"Outside tests/formal/: {node_id}"

    module_name = ".".join(rel_file.with_suffix("").parts)
    mod = importlib.import_module(module_name)
    target = getattr(mod, parts[1], None)
    assert callable(target), f"Missing or non-callable test target: {node_id}"
    return target


def _collect_top_level_test_nodes(file_path: Path) -> set[str]:
    rel = file_path.relative_to(_REPO_ROOT).as_posix()
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    return {
        f"{rel}::{node.name}"
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    }


def _collect_top_level_functions(
    file_path: Path,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _collect_defined_symbols(file_path: Path) -> set[str]:
    """Collect symbol names statically defined or exported in a Python module."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    symbols: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.ClassDef):
            symbols.add(node.name)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not (item.name.startswith("__") and item.name.endswith("__")):
                        symbols.add(item.name)
                elif isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name):
                            symbols.add(target.id)
                elif isinstance(item, ast.AnnAssign) and isinstance(
                    item.target, ast.Name
                ):
                    symbols.add(item.target.id)
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Assign):
                            for target in sub.targets:
                                if (
                                    isinstance(target, ast.Attribute)
                                    and isinstance(target.value, ast.Name)
                                    and target.value.id == "self"
                                ):
                                    symbols.add(target.attr)
                        elif (
                            isinstance(sub, ast.AnnAssign)
                            and isinstance(sub.target, ast.Attribute)
                            and isinstance(sub.target.value, ast.Name)
                            and sub.target.value.id == "self"
                        ):
                            symbols.add(sub.target.attr)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
                    if target.id == "__all__" and isinstance(
                        node.value, (ast.List, ast.Tuple)
                    ):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(
                                elt.value, str
                            ):
                                symbols.add(elt.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
    return symbols


def _collect_referenced_symbols(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[str]:
    """Collect function/class calls and attribute references inside a test function."""
    referenced: set[str] = set()
    for node in ast.walk(func_node):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                referenced.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                referenced.add(node.func.attr)
        elif isinstance(node, ast.Attribute):
            referenced.add(node.attr)
    return referenced


def _validate_live_test_production_symbols(
    inv_id: str,
    prod_target: Path,
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    production_symbols: object,
    defined_cache: dict[Path, set[str]] | None = None,
) -> None:
    """Assert every declared production symbol exists in target and is referenced in live test."""
    assert (
        isinstance(production_symbols, list) and len(production_symbols) > 0
    ), f"{inv_id} must declare a non-empty production_symbols list"
    if defined_cache is None:
        defined_cache = {}
    if prod_target not in defined_cache:
        defined_cache[prod_target] = _collect_defined_symbols(prod_target)
    defined = defined_cache[prod_target]
    referenced = _collect_referenced_symbols(func_node)

    for sym in production_symbols:
        assert (
            isinstance(sym, str) and sym.strip()
        ), f"{inv_id} has invalid production_symbols entry: {sym!r}"
        assert sym in defined, (
            f"{inv_id} declares production symbol {sym!r} not found in "
            f"{prod_target.relative_to(_REPO_ROOT).as_posix()}"
        )
        assert sym in referenced, (
            f"{inv_id} live test {func_node.name} does not call or reference "
            f"declared production symbol {sym!r}"
        )


def _call_name(call_node: ast.Call) -> str | None:
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def test_formal_invariant_registry_complete_and_paired() -> None:
    """Every runtime and math/API invariant is registered, resolvable, paired, and symbol-bound."""
    registry = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    metadata = registry["metadata"]
    invariants = registry["invariants"]

    assert metadata["schema_version"] == 2
    assert metadata["total_runtime_invariants"] == 39
    assert metadata["total_math_api_invariants"] == 46
    assert metadata["total_quantization_invariants"] == 29
    assert metadata["total_api_invariants"] == 17
    assert metadata["total_invariants"] == 85
    assert len(invariants) == 85

    runtime_ids = [k for k, v in invariants.items() if v["category"] == "runtime"]
    quant_ids = [k for k, v in invariants.items() if v["category"] == "quantization"]
    api_ids = [k for k, v in invariants.items() if v["category"] == "api"]
    assert len(runtime_ids) == 39
    assert len(quant_ids) == 29
    assert len(api_ids) == 17

    discovered_proof_nodes: set[str] = set()
    for pf in _PROOF_FILES:
        discovered_proof_nodes |= _collect_top_level_test_nodes(pf)
    assert len(discovered_proof_nodes) == 85

    live_functions = _collect_top_level_functions(_LIVE_FILE)
    discovered_live_nodes = {
        n
        for n in _collect_top_level_test_nodes(_LIVE_FILE)
        if n.split("::")[1].startswith("test_live_")
    }
    defined_symbols_cache: dict[Path, set[str]] = {}
    registered_proof_nodes: set[str] = set()
    registered_live_nodes: set[str] = set()

    for inv_id, spec in invariants.items():
        assert set(spec.keys()) == {
            "category",
            "subsystem",
            "proof_node",
            "live_test_node",
            "production_target",
            "production_symbols",
        }, f"Unexpected schema keys for {inv_id}: {sorted(spec.keys())}"

        proof_node = spec["proof_node"]
        assert (
            proof_node not in registered_proof_nodes
        ), f"Duplicate proof_node mapping for {inv_id}: {proof_node}"
        registered_proof_nodes.add(proof_node)
        _resolve_node_target(proof_node)

        prod_target = _REPO_ROOT / spec["production_target"]
        assert (
            prod_target.is_file()
        ), f"Missing production_target for {inv_id}: {spec['production_target']}"

        live_node = spec["live_test_node"]
        if spec["category"] in ("runtime", "quantization"):
            assert (
                live_node is not None
            ), f"{spec['category']} invariant {inv_id} is missing a live_test_node"
        if live_node is not None:
            assert live_node.startswith(
                "tests/formal/test_formal_live_conformance.py::test_live_"
            ), f"Unexpected live_test_node location for {inv_id}: {live_node}"
            _resolve_node_target(live_node)
            registered_live_nodes.add(live_node)
            live_fn_name = live_node.split("::")[1]
            assert (
                live_fn_name in live_functions
            ), f"Missing AST definition for live_test_node {live_node}"
            _validate_live_test_production_symbols(
                inv_id,
                prod_target,
                live_functions[live_fn_name],
                spec["production_symbols"],
                defined_cache=defined_symbols_cache,
            )
        else:
            assert (
                spec["production_symbols"] == []
            ), f"Unpaired invariant {inv_id} should have empty production_symbols"

    unmapped_proofs = discovered_proof_nodes - registered_proof_nodes
    assert not unmapped_proofs, f"Unmapped proof tests: {sorted(unmapped_proofs)}"
    orphan_entries = registered_proof_nodes - discovered_proof_nodes
    assert (
        not orphan_entries
    ), f"Registry entries without proof tests: {sorted(orphan_entries)}"

    unregistered_live = discovered_live_nodes - registered_live_nodes
    assert (
        not unregistered_live
    ), f"Unregistered test_live_* functions in {_LIVE_FILE.name}: {sorted(unregistered_live)}"


def test_registry_gate_rejects_missing_production_symbol_call() -> None:
    """Negative gate check: removing a production call from a live test fails validation."""
    import pytest

    hollow_tree = ast.parse(
        "def test_live_hollow_example():\n"
        "    from omlx.scheduler import Scheduler\n"
        "    cap = 4\n"
        "    assert cap >= 1\n"
    )
    hollow_fn = hollow_tree.body[0]
    assert isinstance(hollow_fn, ast.FunctionDef)

    scheduler_path = _REPO_ROOT / "omlx" / "scheduler.py"
    with pytest.raises(AssertionError, match="does not call or reference"):
        _validate_live_test_production_symbols(
            "INV-SCH-08",
            scheduler_path,
            hollow_fn,
            ["adjust_store_cache_cap"],
        )

    with pytest.raises(AssertionError, match="not found in"):
        _validate_live_test_production_symbols(
            "INV-SCH-08",
            scheduler_path,
            hollow_fn,
            ["nonexistent_production_symbol_xyz"],
        )


def test_formal_proofs_use_nonvacuity_and_mutation_gate() -> None:
    """Every Z3 proof test must use assert_proven_invariant and never call bare assert_unsat."""
    for pf in _PROOF_FILES:
        tree = ast.parse(pf.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue

            calls = [_call_name(n) for n in ast.walk(node) if isinstance(n, ast.Call)]
            assert "assert_unsat" not in calls, (
                f"{pf.name}::{node.name} calls bare assert_unsat; "
                "must use assert_proven_invariant for non-vacuity and mutation checks"
            )
            assert (
                "assert_proven_invariant" in calls
            ), f"{pf.name}::{node.name} does not invoke assert_proven_invariant"


def test_formal_suite_has_zero_xfails() -> None:
    """No test file in tests/formal/ may use xfail markers or pytest.xfail calls."""
    for test_file in sorted(_FORMAL_DIR.glob("test_*.py")):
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
