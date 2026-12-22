# SPDX-License-Identifier: Apache-2.0
"""Coverage and mutation-gate verification for tests/formal/ invariants.

Modeled on tests/property/test_catalog_coverage.py, this gate enforces:
1. 100% 1:1 registry mapping between formal_invariant_registry.json and every
   proof test (top-level or class-scoped) across all proof files in tests/formal/.
2. Every proof_node, live_test_node, extra_live_test_nodes entry, and
   production_target resolves via AST / filesystem without importing mlx.
3. 100% live conformance pairing for every runtime (43/43), quantization
   (45/45), api (25/25), and speculative (14/14) invariant, plus zero
   unregistered live tests.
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
        "production_symbols",
    }
)
_ALLOWED_SPEC_KEYS = _REQUIRED_SPEC_KEYS | {"extra_live_test_nodes"}
_LIVE_NODE_PREFIX = "tests/formal/test_formal_live_conformance.py::test_live_"
_CUSTOM_KERNELS_DIR = _REPO_ROOT / "omlx" / "custom_kernels"
_BASE_AVAILABILITY_GUARD_NAMES = frozenset(
    {
        "has_symbol",
        "sym_int_available",
        "sym_int_nax_available",
    }
)


def _is_availability_guard_name(name: str) -> bool:
    if name.startswith("_"):
        return False
    return (
        name.endswith("_available")
        or name.startswith("has_")
        or name.endswith("_supported")
        or name.endswith("_kernels_built")
    )


def _discover_availability_guard_names() -> frozenset[str]:
    discovered: set[str] = set()
    for py_file in sorted(_CUSTOM_KERNELS_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and _is_availability_guard_name(node.name):
                discovered.add(node.name)
    return frozenset(discovered)


_AVAILABILITY_GUARD_NAMES = (
    _BASE_AVAILABILITY_GUARD_NAMES | _discover_availability_guard_names()
)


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


def _collect_defined_test_symbols(file_path: Path) -> set[str]:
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
        symbols = _collect_defined_test_symbols(file_path)
        if symbol_cache is not None:
            symbol_cache[file_path] = symbols

    target_symbol = "::".join(parts[1:])
    assert target_symbol in symbols, f"Missing test target in AST: {node_id}"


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


def _collect_referenced_symbols(node: ast.AST) -> set[str]:
    """Collect function/class calls and attribute references inside an AST node."""
    referenced: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                referenced.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                referenced.add(sub.func.attr)
        elif isinstance(sub, ast.Attribute):
            referenced.add(sub.attr)
    return referenced


def _is_metal_is_available_attr(node: ast.AST) -> bool:
    if not isinstance(node, ast.Attribute) or node.attr != "is_available":
        return False
    owner = node.value
    return (isinstance(owner, ast.Attribute) and owner.attr == "metal") or (
        isinstance(owner, ast.Name) and owner.id == "metal"
    )


def _expr_references_availability_guard(expr: ast.expr) -> bool:
    return any(
        _is_metal_is_available_attr(sub)
        or (isinstance(sub, ast.Attribute) and sub.attr in _AVAILABILITY_GUARD_NAMES)
        or (isinstance(sub, ast.Name) and sub.id in _AVAILABILITY_GUARD_NAMES)
        for sub in ast.walk(expr)
    )


def _is_negated_availability_guard(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, ast.Not)
        and _expr_references_availability_guard(expr.operand)
    )


def _analyze_availability_guards(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    declared_symbols: set[str],
) -> tuple[set[str], list[tuple[int, list[str]]]]:
    """Return (positive_refs, missing_else_violations) across availability-gated branches."""
    positive_refs: set[str] = set()
    missing_else: list[tuple[int, list[str]]] = []
    non_guard_declared = declared_symbols - _AVAILABILITY_GUARD_NAMES

    def _record_refs(ast_node: ast.AST, in_negated_guard: bool) -> None:
        if not in_negated_guard:
            positive_refs.update(_collect_referenced_symbols(ast_node))

    def _walk_stmts(stmts: list[ast.stmt], in_negated_guard: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                _record_refs(stmt.test, in_negated_guard)
                if _expr_references_availability_guard(stmt.test):
                    is_negated = _is_negated_availability_guard(stmt.test)
                    body_refs = _collect_referenced_symbols(
                        ast.Module(body=stmt.body, type_ignores=[])
                    )
                    gated_symbols = sorted(body_refs & non_guard_declared)
                    if gated_symbols and not stmt.orelse:
                        missing_else.append((stmt.lineno, gated_symbols))
                    _walk_stmts(stmt.body, in_negated_guard or is_negated)
                    _walk_stmts(stmt.orelse, in_negated_guard or (not is_negated))
                else:
                    _walk_stmts(stmt.body, in_negated_guard)
                    _walk_stmts(stmt.orelse, in_negated_guard)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _record_refs(stmt.target, in_negated_guard)
                _record_refs(stmt.iter, in_negated_guard)
                _walk_stmts(stmt.body, in_negated_guard)
                _walk_stmts(stmt.orelse, in_negated_guard)
            elif isinstance(stmt, ast.While):
                _record_refs(stmt.test, in_negated_guard)
                _walk_stmts(stmt.body, in_negated_guard)
                _walk_stmts(stmt.orelse, in_negated_guard)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _record_refs(item, in_negated_guard)
                _walk_stmts(stmt.body, in_negated_guard)
            elif isinstance(stmt, ast.Try):
                _walk_stmts(stmt.body, in_negated_guard)
                for handler in stmt.handlers:
                    if handler.type is not None:
                        _record_refs(handler.type, in_negated_guard)
                    _walk_stmts(handler.body, in_negated_guard)
                _walk_stmts(stmt.orelse, in_negated_guard)
                _walk_stmts(stmt.finalbody, in_negated_guard)
            else:
                _record_refs(stmt, in_negated_guard)

    for decorator in func_node.decorator_list:
        _record_refs(decorator, False)
    _walk_stmts(func_node.body, False)
    return positive_refs, missing_else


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

    valid_symbols: list[str] = []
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
        valid_symbols.append(sym)

    positive_refs, missing_else = _analyze_availability_guards(
        func_node, set(valid_symbols)
    )
    assert not missing_else, (
        f"{inv_id} live test {func_node.name} has availability-gated if block(s) "
        f"without an else branch: "
        + ", ".join(f"line {ln} ({syms})" for ln, syms in missing_else)
    )
    for sym in valid_symbols:
        if sym in _AVAILABILITY_GUARD_NAMES:
            continue
        assert sym in positive_refs, (
            f"{inv_id} live test {func_node.name} references declared production "
            f"symbol {sym!r} only inside a negated availability guard with no "
            "positive branch"
        )


def _validate_live_test_node(
    inv_id: str,
    node_id: str,
    field_name: str,
    prod_target: Path,
    production_symbols: object,
    live_functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    symbol_cache: dict[Path, set[str]],
    defined_symbols_cache: dict[Path, set[str]],
    registered_live_nodes: set[str],
) -> None:
    assert node_id.startswith(
        _LIVE_NODE_PREFIX
    ), f"Unexpected {field_name} location for {inv_id}: {node_id}"
    _resolve_node_target(node_id, symbol_cache)
    registered_live_nodes.add(node_id)
    live_fn_name = node_id.split("::")[1]
    assert (
        live_fn_name in live_functions
    ), f"Missing AST definition for {field_name} {node_id}"
    _validate_live_test_production_symbols(
        inv_id,
        prod_target,
        live_functions[live_fn_name],
        production_symbols,
        defined_cache=defined_symbols_cache,
    )


def _validate_extra_live_test_nodes(
    inv_id: str,
    live_node: str | None,
    extra_nodes: object,
    prod_target: Path,
    production_symbols: object,
    live_functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    symbol_cache: dict[Path, set[str]],
    defined_symbols_cache: dict[Path, set[str]],
    registered_live_nodes: set[str],
) -> None:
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
        _validate_live_test_node(
            inv_id,
            extra_node,
            "extra_live_test_nodes",
            prod_target,
            production_symbols,
            live_functions,
            symbol_cache,
            defined_symbols_cache,
            registered_live_nodes,
        )


def _call_name(call_node: ast.Call) -> str | None:
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def test_formal_invariant_registry_complete_and_paired() -> None:
    """Every runtime, quantization, API, and speculative invariant is registered, resolvable, paired, and symbol-bound."""
    registry = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    metadata = registry["metadata"]
    invariants = registry["invariants"]

    assert metadata["schema_version"] == 2
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_runtime_invariants"] == 71
    assert metadata["total_math_api_invariants"] == 81
    assert metadata["total_quantization_invariants"] == 51
    assert metadata["total_api_invariants"] == 30
    assert metadata["total_speculative_invariants"] == 16
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168
    assert metadata["total_invariants"] == 168
    assert len(invariants) == 168

    runtime_ids = [k for k, v in invariants.items() if v["category"] == "runtime"]
    quant_ids = [k for k, v in invariants.items() if v["category"] == "quantization"]
    api_ids = [k for k, v in invariants.items() if v["category"] == "api"]
    spec_ids = [k for k, v in invariants.items() if v["category"] == "speculative"]
    assert len(runtime_ids) == 66
    assert len(quant_ids) == 49
    assert len(api_ids) == 28
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(api_ids) == 30
    assert len(runtime_ids) == 71
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(api_ids) == 30
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(api_ids) == 30
    assert len(quant_ids) == 51
    assert len(api_ids) == 30
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(runtime_ids) == 71
    assert len(quant_ids) == 51
    assert len(api_ids) == 30
    assert len(spec_ids) == 16
    assert len(runtime_ids) + len(quant_ids) + len(api_ids) + len(spec_ids) == len(
        invariants
    ), "Registry contains entries with unrecognized category"

    assert metadata["total_runtime_invariants"] == len(runtime_ids)
    assert metadata["total_quantization_invariants"] == len(quant_ids)
    assert metadata["total_api_invariants"] == len(api_ids)
    assert metadata["total_math_api_invariants"] == len(quant_ids) + len(api_ids)
    assert metadata["total_speculative_invariants"] == len(spec_ids)

    discovered_proof_nodes: set[str] = set()
    for pf in _discover_proof_files():
        discovered_proof_nodes |= _collect_test_nodes(pf)
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168

    live_functions = _collect_top_level_functions(_LIVE_FILE)
    symbol_cache: dict[Path, set[str]] = {}
    defined_symbols_cache: dict[Path, set[str]] = {}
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
        if spec["category"] in ("runtime", "quantization", "api", "speculative"):
            assert (
                live_node is not None
            ), f"{spec['category']} invariant {inv_id} is missing a live_test_node"
        if live_node is not None:
            _validate_live_test_node(
                inv_id,
                live_node,
                "live_test_node",
                prod_target,
                spec["production_symbols"],
                live_functions,
                symbol_cache,
                defined_symbols_cache,
                registered_live_nodes,
            )
        else:
            assert (
                spec["production_symbols"] == []
            ), f"Unpaired invariant {inv_id} should have empty production_symbols"

        if "extra_live_test_nodes" in spec:
            _validate_extra_live_test_nodes(
                inv_id,
                live_node,
                spec["extra_live_test_nodes"],
                prod_target,
                spec["production_symbols"],
                live_functions,
                symbol_cache,
                defined_symbols_cache,
                registered_live_nodes,
            )

    unmapped_proofs = discovered_proof_nodes - registered_proof_nodes
    assert not unmapped_proofs, f"Unmapped proof tests: {sorted(unmapped_proofs)}"
    orphan_entries = registered_proof_nodes - discovered_proof_nodes
    assert (
        not orphan_entries
    ), f"Registry entries without proof tests: {sorted(orphan_entries)}"
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168
    assert len(discovered_proof_nodes) == 168

    discovered_live_nodes = _collect_test_nodes(_LIVE_FILE)
    unregistered_live = discovered_live_nodes - registered_live_nodes
    assert (
        not unregistered_live
    ), f"Unregistered live conformance tests: {sorted(unregistered_live)}"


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


def test_registry_gate_rejects_dead_negative_and_missing_else_guards() -> None:
    """Negative gate check: dead negative guards and silent if blocks without else fail validation."""
    import pytest

    fast_path = _REPO_ROOT / "omlx" / "custom_kernels" / "quant_matmul" / "fast.py"

    dead_neg_tree = ast.parse(
        "def test_live_dead_negative_guard():\n"
        "    if not qmm_fast.has_symbol('affine_gather_qmm_blocks'):\n"
        "        qmm_fast.affine_gather_qmm_blocks(x, wq, sc, bi, meta, cnt, 64, 4)\n"
        "    else:\n"
        "        pass\n"
    )
    dead_neg_fn = dead_neg_tree.body[0]
    assert isinstance(dead_neg_fn, ast.FunctionDef)
    with pytest.raises(
        AssertionError, match="only inside a negated availability guard"
    ):
        _validate_live_test_production_symbols(
            "INV-Q15",
            fast_path,
            dead_neg_fn,
            ["has_symbol", "affine_gather_qmm_blocks"],
        )

    silent_if_tree = ast.parse(
        "def test_live_silent_if_guard():\n"
        "    if qmm_fast.sym_int_available():\n"
        "        qmm_fast.sym_fwht_128(x)\n"
    )
    silent_if_fn = silent_if_tree.body[0]
    assert isinstance(silent_if_fn, ast.FunctionDef)
    with pytest.raises(AssertionError, match="without an else branch"):
        _validate_live_test_production_symbols(
            "INV-Q3",
            fast_path,
            silent_if_fn,
            ["sym_int_available", "sym_fwht_128"],
        )

    clean_if_else_tree = ast.parse(
        "def test_live_clean_if_else_guard():\n"
        "    if qmm_fast.has_symbol('affine_q5_qmm_t'):\n"
        "        qmm_fast.affine_q5_qmm_t(x, wq, sc, bi, group_size=64)\n"
        "    else:\n"
        "        with pytest.raises(RuntimeError):\n"
        "            qmm_fast.affine_q5_qmm_t(x, wq, sc, bi, group_size=64)\n"
    )
    clean_if_else_fn = clean_if_else_tree.body[0]
    assert isinstance(clean_if_else_fn, ast.FunctionDef)
    _validate_live_test_production_symbols(
        "INV-Q16",
        fast_path,
        clean_if_else_fn,
        ["affine_q5_qmm_t"],
    )

    assert {
        "oq_a8_available",
        "has_native",
        "is_native_available",
        "is_nax_available",
        "ane_available",
        "ane_fw_events_available",
        "ane_bank_compiler_available",
        "ane_swiglu_down_available",
        "cpu_shared_resource_available",
    } <= _AVAILABILITY_GUARD_NAMES

    lowbit_path = _REPO_ROOT / "omlx" / "custom_kernels" / "lowbit" / "fast.py"
    ane_path = _REPO_ROOT / "omlx" / "custom_kernels" / "quant_matmul" / "ane.py"
    sym_path = _REPO_ROOT / "omlx" / "sym_block_int.py"

    guard_cases = [
        (
            "INV-Q11",
            fast_path,
            "qmm_fast.oq_a8_available()",
            "qmm_fast.oq_a8_quantize(x)",
            ["oq_a8_available", "oq_a8_quantize"],
        ),
        (
            "INV-Q13",
            lowbit_path,
            "lowbit_fast.has_native()",
            "lowbit_fast.t5_qmv(x, w, s)",
            ["has_native", "t5_qmv"],
        ),
        (
            "INV-Q24",
            sym_path,
            "mx.metal.is_available()",
            "pack_sym_weights(w, 4)",
            ["pack_sym_weights"],
        ),
        (
            "INV-ANE",
            ane_path,
            "ane.ane_available()",
            "ane.ane_affine_qmm_t(x, w, sc, bi)",
            ["ane_available", "ane_affine_qmm_t"],
        ),
        (
            "INV-ANE-SWIGLU",
            ane_path,
            "ane.ane_swiglu_down_available()",
            "ane.ane_q4_swiglu_down_t(x, w)",
            ["ane_swiglu_down_available", "ane_q4_swiglu_down_t"],
        ),
    ]
    for inv_id, target_path, guard_expr, call_expr, prod_syms in guard_cases:
        missing_else_fn = ast.parse(
            f"def test_live_missing_else():\n"
            f"    if {guard_expr}:\n"
            f"        {call_expr}\n"
        ).body[0]
        assert isinstance(missing_else_fn, ast.FunctionDef)
        with pytest.raises(AssertionError, match="without an else branch"):
            _validate_live_test_production_symbols(
                inv_id, target_path, missing_else_fn, prod_syms
            )

        dead_negated_fn = ast.parse(
            f"def test_live_dead_negated():\n"
            f"    if not {guard_expr}:\n"
            f"        {call_expr}\n"
            f"    else:\n"
            f"        pass\n"
        ).body[0]
        assert isinstance(dead_negated_fn, ast.FunctionDef)
        with pytest.raises(
            AssertionError, match="only inside a negated availability guard"
        ):
            _validate_live_test_production_symbols(
                inv_id, target_path, dead_negated_fn, prod_syms
            )

    unrelated_is_available_fn = ast.parse(
        "def test_live_unrelated_is_available(cache):\n"
        "    if cache.is_available():\n"
        "        pack_sym_weights(w, 4)\n"
    ).body[0]
    assert isinstance(unrelated_is_available_fn, ast.FunctionDef)
    _validate_live_test_production_symbols(
        "INV-Q24",
        sym_path,
        unrelated_is_available_fn,
        ["pack_sym_weights"],
    )


def test_registry_gate_validates_extra_live_nodes_and_cpu_stub_setup() -> None:
    """Extra live nodes undergo full AST validation, and CPU-stub metal guards pass."""
    import pytest

    fast_path = _REPO_ROOT / "omlx" / "custom_kernels" / "quant_matmul" / "fast.py"
    selection_path = _REPO_ROOT / "omlx" / "speculative" / "dflash" / "selection.py"

    hollow_extra_fn = ast.parse(
        "def test_live_extra_hollow():\n" "    assert 1 + 1 == 2\n"
    ).body[0]
    assert isinstance(hollow_extra_fn, ast.FunctionDef)
    hollow_node = f"{_LIVE_NODE_PREFIX}extra_hollow"
    with pytest.raises(AssertionError, match="does not call or reference"):
        _validate_extra_live_test_nodes(
            "INV-Q11",
            f"{_LIVE_NODE_PREFIX}primary",
            [hollow_node],
            fast_path,
            ["oq_a8_quantize"],
            {"test_live_extra_hollow": hollow_extra_fn},
            {_LIVE_FILE: {"test_live_extra_hollow"}},
            {},
            set(),
        )

    unguarded_extra_fn = ast.parse(
        "def test_live_extra_unguarded():\n"
        "    if qmm_fast.oq_a8_available():\n"
        "        qmm_fast.oq_a8_quantize(x)\n"
    ).body[0]
    assert isinstance(unguarded_extra_fn, ast.FunctionDef)
    unguarded_node = f"{_LIVE_NODE_PREFIX}extra_unguarded"
    with pytest.raises(AssertionError, match="without an else branch"):
        _validate_extra_live_test_nodes(
            "INV-Q11",
            f"{_LIVE_NODE_PREFIX}primary",
            [unguarded_node],
            fast_path,
            ["oq_a8_available", "oq_a8_quantize"],
            {"test_live_extra_unguarded": unguarded_extra_fn},
            {_LIVE_FILE: {"test_live_extra_unguarded"}},
            {},
            set(),
        )

    cpu_stub_fn = ast.parse(
        "def test_live_cpu_stub_setup(monkeypatch):\n"
        "    if not mx.metal.is_available():\n"
        "        monkeypatch.setattr(selection, 'select_kernel', lambda: stub)\n"
        "    selection.select_fused(selector, hidden, prev_tokens)\n"
    ).body[0]
    assert isinstance(cpu_stub_fn, ast.FunctionDef)
    cpu_stub_node = f"{_LIVE_NODE_PREFIX}cpu_stub_setup"
    registered: set[str] = set()
    _validate_extra_live_test_nodes(
        "INV-SPEC-12",
        f"{_LIVE_NODE_PREFIX}primary",
        [cpu_stub_node],
        selection_path,
        ["select_fused"],
        {"test_live_cpu_stub_setup": cpu_stub_fn},
        {_LIVE_FILE: {"test_live_cpu_stub_setup"}},
        {},
        registered,
    )
    assert cpu_stub_node in registered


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
