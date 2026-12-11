# SPDX-License-Identifier: Apache-2.0
"""Coverage and mutation-gate verification for tests/formal/ invariants.

Modeled on tests/property/test_catalog_coverage.py, this gate enforces:
1. 100% 1:1 registry mapping between formal_invariant_registry.json and every
   proof test in test_formal_runtime_invariants.py,
   test_formal_math_api_invariants.py, and test_formal_speculative_invariants.py.
2. Every proof_node, non-null live_test_node, and production_target resolves
   to an existing Python test function / source file.
3. 100% live conformance pairing for every runtime, quantization, and
   speculative invariant.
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
    _FORMAL_DIR / "test_formal_speculative_invariants.py",
)
_LIVE_FILE = _FORMAL_DIR / "test_formal_live_conformance.py"


def _resolve_node_target(node_id: str) -> object:
    parts = node_id.split("::")
    assert len(parts) == 2, f"Malformed pytest node ID: {node_id}"
    rel_file = Path(parts[0])
    file_path = _REPO_ROOT / rel_file
    assert file_path.is_file(), f"Missing formal test file: {file_path}"
    assert rel_file.parts[:2] == ("tests", "formal"), f"Outside tests/formal/: {node_id}"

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


def _call_name(call_node: ast.Call) -> str | None:
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def test_formal_invariant_registry_complete_and_paired() -> None:
    """Every runtime, math/API, and speculative invariant is registered, resolvable, and paired."""
    registry = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    metadata = registry["metadata"]
    invariants = registry["invariants"]

    discovered_proof_nodes: set[str] = set()
    for pf in _PROOF_FILES:
        discovered_proof_nodes |= _collect_top_level_test_nodes(pf)
    assert discovered_proof_nodes, "No formal proof tests discovered"

    runtime_ids = [k for k, v in invariants.items() if v["category"] == "runtime"]
    quant_ids = [k for k, v in invariants.items() if v["category"] == "quantization"]
    api_ids = [k for k, v in invariants.items() if v["category"] == "api"]
    spec_ids = [k for k, v in invariants.items() if v["category"] == "speculative"]

    assert len(runtime_ids) > 0
    assert len(quant_ids) > 0
    assert len(api_ids) > 0
    assert len(spec_ids) > 0
    assert len(runtime_ids) + len(quant_ids) + len(api_ids) + len(spec_ids) == len(
        invariants
    ), "Registry contains entries with unrecognized category"

    assert metadata["total_runtime_invariants"] == len(runtime_ids)
    assert metadata["total_quantization_invariants"] == len(quant_ids)
    assert metadata["total_api_invariants"] == len(api_ids)
    assert metadata["total_math_api_invariants"] == len(quant_ids) + len(api_ids)
    assert metadata["total_speculative_invariants"] == len(spec_ids)
    assert (
        metadata["total_invariants"] == len(invariants) == len(discovered_proof_nodes)
    )

    registered_proof_nodes: set[str] = set()
    for inv_id, spec in invariants.items():
        assert set(spec.keys()) == {
            "category",
            "subsystem",
            "proof_node",
            "live_test_node",
            "production_target",
        }, f"Unexpected schema keys for {inv_id}: {sorted(spec.keys())}"

        proof_node = spec["proof_node"]
        assert (
            proof_node not in registered_proof_nodes
        ), f"Duplicate proof_node mapping for {inv_id}: {proof_node}"
        registered_proof_nodes.add(proof_node)
        _resolve_node_target(proof_node)

        prod_target = _REPO_ROOT / spec["production_target"]
        assert prod_target.is_file(), (
            f"Missing production_target for {inv_id}: {spec['production_target']}"
        )

        live_node = spec["live_test_node"]
        if spec["category"] in ("runtime", "quantization", "speculative"):
            assert live_node is not None, (
                f"{spec['category']} invariant {inv_id} is missing a live_test_node"
            )
        if live_node is not None:
            assert live_node.startswith(
                "tests/formal/test_formal_live_conformance.py::test_live_"
            ), f"Unexpected live_test_node location for {inv_id}: {live_node}"
            _resolve_node_target(live_node)

    unmapped_proofs = discovered_proof_nodes - registered_proof_nodes
    assert not unmapped_proofs, f"Unmapped proof tests: {sorted(unmapped_proofs)}"
    orphan_entries = registered_proof_nodes - discovered_proof_nodes
    assert not orphan_entries, f"Registry entries without proof tests: {sorted(orphan_entries)}"


def test_formal_proofs_use_nonvacuity_and_mutation_gate() -> None:
    """Every Z3 proof test must use assert_proven_invariant and never call bare assert_unsat."""
    for pf in _PROOF_FILES:
        tree = ast.parse(pf.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue

            calls = [
                _call_name(n)
                for n in ast.walk(node)
                if isinstance(n, ast.Call)
            ]
            assert "assert_unsat" not in calls, (
                f"{pf.name}::{node.name} calls bare assert_unsat; "
                "must use assert_proven_invariant for non-vacuity and mutation checks"
            )
            assert "assert_proven_invariant" in calls, (
                f"{pf.name}::{node.name} does not invoke assert_proven_invariant"
            )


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
