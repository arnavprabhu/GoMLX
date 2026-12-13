# SPDX-License-Identifier: Apache-2.0
"""Coverage and mutation-gate verification for tests/formal/ invariants.

Modeled on tests/property/test_catalog_coverage.py, this gate enforces:
1. 100% 1:1 registry mapping between formal_invariant_registry.json and every
   proof test (top-level or class-scoped) across all proof files in tests/formal/.
2. Every proof_node, live_test_node, extra_live_test_nodes entry, and
   production_target resolves via AST / filesystem without importing mlx.
3. 100% live conformance pairing for every runtime (39/39), quantization
   (32/32), and api (18/18) invariant, plus zero unregistered live tests.
4. Non-vacuity and mutation discipline: every proof test (top-level or
   class-scoped) calls assert_proven_invariant and zero proof tests call bare
   assert_unsat.
5. Zero xfail markers or pytest.xfail calls anywhere in tests/formal/.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

_FORMAL_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _FORMAL_DIR.parents[1]
_REGISTRY_PATH = _FORMAL_DIR / "formal_invariant_registry.json"
_LIVE_FILE = _FORMAL_DIR / "test_formal_live_conformance.py"
_EXCLUDED_PROOF_FILES = frozenset(
    {
        "test_formal_registry_coverage.py",
        "test_formal_live_conformance.py",
    }
)
_REQUIRED_SPEC_KEYS = frozenset(
    {
        "category",
        "subsystem",
        "proof_node",
        "live_test_node",
        "production_target",
    }
)
_ALLOWED_SPEC_KEYS = _REQUIRED_SPEC_KEYS | {"extra_live_test_nodes"}
_LIVE_NODE_PREFIX = "tests/formal/test_formal_live_conformance.py::test_live_"


def _discover_proof_files() -> tuple[Path, ...]:
    return tuple(
        p
        for p in sorted(_FORMAL_DIR.glob("test_*.py"))
        if p.name not in _EXCLUDED_PROOF_FILES
    )


def _iter_test_function_nodes(
    file_path: Path,
) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    found: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.name.startswith("test_"):
            found.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and item.name.startswith("test_"):
                    found.append((f"{node.name}::{item.name}", item))
    return found


def _collect_test_nodes(file_path: Path) -> set[str]:
    rel = file_path.relative_to(_REPO_ROOT).as_posix()
    return {
        f"{rel}::{qual_name}" for qual_name, _ in _iter_test_function_nodes(file_path)
    }


def _collect_defined_symbols(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    symbols: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.add(f"{node.name}::{item.name}")
    return symbols


def _resolve_node_target(
    node_id: str,
    symbol_cache: dict[Path, set[str]] | None = None,
) -> None:
    parts = node_id.split("::")
    assert 2 <= len(parts) <= 3, f"Malformed pytest node ID: {node_id}"
    rel_file = Path(parts[0])
    file_path = _REPO_ROOT / rel_file
    assert file_path.is_file(), f"Missing formal test file: {file_path}"
    assert rel_file.parts[:2] == (
        "tests",
        "formal",
    ), f"Outside tests/formal/: {node_id}"

    if symbol_cache is not None and file_path in symbol_cache:
        symbols = symbol_cache[file_path]
    else:
        symbols = _collect_defined_symbols(file_path)
        if symbol_cache is not None:
            symbol_cache[file_path] = symbols

    target_symbol = "::".join(parts[1:])
    assert target_symbol in symbols, f"Missing test target in AST: {node_id}"


def _call_name(call_node: ast.Call) -> str | None:
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def test_formal_invariant_registry_complete_and_paired() -> None:
    """Every runtime, quantization, and API invariant is registered, resolvable, and paired."""
    registry = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    metadata = registry["metadata"]
    invariants = registry["invariants"]

    assert metadata["total_runtime_invariants"] == 39
    assert metadata["total_math_api_invariants"] == 50
    assert metadata["total_quantization_invariants"] == 32
    assert metadata["total_api_invariants"] == 18
    assert metadata["total_invariants"] == 89
    assert len(invariants) == 89

    runtime_ids = [k for k, v in invariants.items() if v["category"] == "runtime"]
    quant_ids = [k for k, v in invariants.items() if v["category"] == "quantization"]
    api_ids = [k for k, v in invariants.items() if v["category"] == "api"]
    assert len(runtime_ids) == 39
    assert len(quant_ids) == 32
    assert len(api_ids) == 18

    discovered_proof_nodes: set[str] = set()
    for pf in _discover_proof_files():
        discovered_proof_nodes |= _collect_test_nodes(pf)
    assert len(discovered_proof_nodes) == 89

    symbol_cache: dict[Path, set[str]] = {}
    registered_proof_nodes: set[str] = set()
    registered_live_nodes: set[str] = set()
    for inv_id, spec in invariants.items():
        spec_keys = set(spec.keys())
        assert (
            _REQUIRED_SPEC_KEYS <= spec_keys <= _ALLOWED_SPEC_KEYS
        ), f"Unexpected schema keys for {inv_id}: {sorted(spec_keys)}"

        proof_node = spec["proof_node"]
        assert (
            proof_node not in registered_proof_nodes
        ), f"Duplicate proof_node mapping for {inv_id}: {proof_node}"
        registered_proof_nodes.add(proof_node)
        _resolve_node_target(proof_node, symbol_cache)

        prod_target = _REPO_ROOT / spec["production_target"]
        assert (
            prod_target.is_file()
        ), f"Missing production_target for {inv_id}: {spec['production_target']}"

        live_node = spec["live_test_node"]
        if spec["category"] in ("runtime", "quantization", "api"):
            assert (
                live_node is not None
            ), f"{spec['category']} invariant {inv_id} is missing a live_test_node"
        if live_node is not None:
            assert live_node.startswith(
                _LIVE_NODE_PREFIX
            ), f"Unexpected live_test_node location for {inv_id}: {live_node}"
            _resolve_node_target(live_node, symbol_cache)
            registered_live_nodes.add(live_node)

        if "extra_live_test_nodes" in spec:
            extra_nodes = spec["extra_live_test_nodes"]
            assert (
                isinstance(extra_nodes, list) and extra_nodes
            ), f"extra_live_test_nodes for {inv_id} must be a non-empty list"
            assert len(set(extra_nodes)) == len(
                extra_nodes
            ), f"Duplicate entries in extra_live_test_nodes for {inv_id}"
            for extra_node in extra_nodes:
                assert isinstance(
                    extra_node, str
                ), f"Non-string entry in extra_live_test_nodes for {inv_id}: {extra_node!r}"
                assert (
                    extra_node != live_node
                ), f"extra_live_test_nodes duplicates live_test_node for {inv_id}: {extra_node}"
                assert extra_node.startswith(
                    _LIVE_NODE_PREFIX
                ), f"Unexpected extra_live_test_nodes location for {inv_id}: {extra_node}"
                _resolve_node_target(extra_node, symbol_cache)
                registered_live_nodes.add(extra_node)

    unmapped_proofs = discovered_proof_nodes - registered_proof_nodes
    assert not unmapped_proofs, f"Unmapped proof tests: {sorted(unmapped_proofs)}"
    orphan_entries = registered_proof_nodes - discovered_proof_nodes
    assert (
        not orphan_entries
    ), f"Registry entries without proof tests: {sorted(orphan_entries)}"
    assert len(discovered_proof_nodes) == 89

    discovered_live_nodes = _collect_test_nodes(_LIVE_FILE)
    unregistered_live = discovered_live_nodes - registered_live_nodes
    assert (
        not unregistered_live
    ), f"Unregistered live conformance tests: {sorted(unregistered_live)}"


def test_formal_proofs_use_nonvacuity_and_mutation_gate() -> None:
    """Every Z3 proof test must use assert_proven_invariant and never call bare assert_unsat."""
    for pf in _discover_proof_files():
        for qual_name, node in _iter_test_function_nodes(pf):
            calls = [_call_name(n) for n in ast.walk(node) if isinstance(n, ast.Call)]
            assert "assert_unsat" not in calls, (
                f"{pf.name}::{qual_name} calls bare assert_unsat; "
                "must use assert_proven_invariant for non-vacuity and mutation checks"
            )
            assert (
                "assert_proven_invariant" in calls
            ), f"{pf.name}::{qual_name} does not invoke assert_proven_invariant"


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
