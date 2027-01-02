# SPDX-License-Identifier: Apache-2.0
"""Shared Z3 SMT proof and counterexample synthesis helpers."""

from __future__ import annotations

import os
from collections.abc import Sequence

import z3

DEFAULT_Z3_RANDOM_SEED = 0
DEFAULT_Z3_TIMEOUT_MS = 30_000
DEFAULT_Z3_RLIMIT = 50_000_000

_ENV_TIMEOUT_MS = "Z3_SOLVER_TIMEOUT_MS"
_ENV_RLIMIT = "Z3_SOLVER_RLIMIT"
_ENV_RANDOM_SEED = "Z3_SOLVER_RANDOM_SEED"


def _parse_int_env(name: str, default: int, *, minimum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _resolve_solver_bounds(
    *,
    timeout_ms: int | None = None,
    rlimit: int | None = None,
    random_seed: int | None = None,
) -> tuple[int, int, int]:
    """Resolve effective (timeout_ms, rlimit, random_seed) with env and per-call overrides.

    Environment overrides:
    - ``Z3_SOLVER_TIMEOUT_MS``: positive integer wall-clock timeout per ``check()`` in ms.
    - ``Z3_SOLVER_RLIMIT``: positive integer deterministic Z3 resource limit per ``check()``.
    - ``Z3_SOLVER_RANDOM_SEED``: non-negative integer seed for ``smt.random_seed``.
    """
    eff_timeout_ms = (
        _parse_int_env(_ENV_TIMEOUT_MS, DEFAULT_Z3_TIMEOUT_MS, minimum=1)
        if timeout_ms is None
        else timeout_ms
    )
    eff_rlimit = (
        _parse_int_env(_ENV_RLIMIT, DEFAULT_Z3_RLIMIT, minimum=1)
        if rlimit is None
        else rlimit
    )
    eff_seed = (
        _parse_int_env(_ENV_RANDOM_SEED, DEFAULT_Z3_RANDOM_SEED, minimum=0)
        if random_seed is None
        else random_seed
    )
    if eff_timeout_ms < 1:
        raise ValueError(f"timeout_ms must be >= 1, got {eff_timeout_ms}")
    if eff_rlimit < 1:
        raise ValueError(f"rlimit must be >= 1, got {eff_rlimit}")
    if eff_seed < 0:
        raise ValueError(f"random_seed must be >= 0, got {eff_seed}")
    return eff_timeout_ms, eff_rlimit, eff_seed


def configure_z3_defaults(
    *,
    timeout_ms: int | None = None,
    rlimit: int | None = None,
    random_seed: int | None = None,
) -> tuple[int, int, int]:
    """Apply deterministic seed, wall-clock timeout, and rlimit globally via z3.set_param."""
    eff_timeout_ms, eff_rlimit, eff_seed = _resolve_solver_bounds(
        timeout_ms=timeout_ms,
        rlimit=rlimit,
        random_seed=random_seed,
    )
    z3.set_param("smt.random_seed", eff_seed)
    z3.set_param("timeout", eff_timeout_ms)
    z3.set_param("rlimit", eff_rlimit)
    return eff_timeout_ms, eff_rlimit, eff_seed


def create_solver(
    *,
    timeout_ms: int | None = None,
    rlimit: int | None = None,
    random_seed: int | None = None,
) -> z3.Solver:
    """Create a Z3 solver with deterministic seed, wall-clock timeout, and rlimit bounds."""
    eff_timeout_ms, eff_rlimit, eff_seed = _resolve_solver_bounds(
        timeout_ms=timeout_ms,
        rlimit=rlimit,
        random_seed=random_seed,
    )
    solver = z3.Solver()
    solver.set(timeout=eff_timeout_ms, rlimit=eff_rlimit, random_seed=eff_seed)
    return solver


configure_z3_defaults()


def assert_unsat(solver: z3.Solver, name: str) -> None:
    """Assert that a negation/violation query has no satisfying assignment."""
    result = solver.check()
    if result == z3.sat:
        raise AssertionError(
            f"[{name}] expected unsat, got sat counterexample: {solver.model()}"
        )
    if result != z3.unsat:
        raise AssertionError(
            f"[{name}] expected unsat, got {result}: {solver.reason_unknown()}"
        )


def assert_sat_counterexample(solver: z3.Solver, name: str) -> z3.ModelRef:
    """Assert that a violation query is satisfiable and return the concrete model."""
    result = solver.check()
    if result != z3.sat:
        raise AssertionError(
            f"[{name}] expected sat counterexample, got {result}: "
            f"{solver.reason_unknown()}"
        )
    return solver.model()


def assert_proven_invariant(
    *,
    name: str,
    premises: Sequence[z3.BoolRef],
    violation: z3.BoolRef,
    mutated_premises: Sequence[z3.BoolRef] | None = None,
    mutated_violation: z3.BoolRef | None = None,
    mutated_solver: z3.Solver | None = None,
    timeout_ms: int | None = None,
    rlimit: int | None = None,
) -> z3.ModelRef:
    """Prove an invariant non-vacuously and verify a mutated guard yields a sat counterexample.

    Checks three properties in order:
    1. Premise satisfiability: ``premises`` alone is satisfiable (prevents vacuous unsat).
    2. Soundness: ``premises + [violation]`` is ``unsat``.
    3. Mutation sensitivity: weakening/removing a guard or using the pre-fix model
       produces a ``sat`` counterexample (prevents propositional tautologies).

    Optional ``timeout_ms`` and ``rlimit`` override the default per-solver bounds for
    heavier proofs without removing global protection.
    """
    if mutated_solver is None and mutated_premises is None and mutated_violation is None:
        raise ValueError(
            f"[{name}] mutation check required: pass mutated_premises, "
            "mutated_violation, or mutated_solver"
        )

    premise_solver = create_solver(timeout_ms=timeout_ms, rlimit=rlimit)
    for p in premises:
        premise_solver.add(p)
    premise_result = premise_solver.check()
    if premise_result != z3.sat:
        raise AssertionError(
            f"[{name}] vacuous proof: premises alone returned {premise_result} "
            f"({premise_solver.reason_unknown()})"
        )

    proof_solver = create_solver(timeout_ms=timeout_ms, rlimit=rlimit)
    for p in premises:
        proof_solver.add(p)
    proof_solver.add(violation)
    assert_unsat(proof_solver, name)

    if mutated_solver is not None:
        return assert_sat_counterexample(mutated_solver, f"{name}-mutation")

    mut_solver = create_solver(timeout_ms=timeout_ms, rlimit=rlimit)
    for p in (premises if mutated_premises is None else mutated_premises):
        mut_solver.add(p)
    mut_solver.add(violation if mutated_violation is None else mutated_violation)
    return assert_sat_counterexample(mut_solver, f"{name}-mutation")


def z3_max(a, b):
    """Return Z3 symbolic maximum of two arithmetic expressions."""
    return z3.If(a >= b, a, b)


def z3_min(a, b):
    """Return Z3 symbolic minimum of two arithmetic expressions."""
    return z3.If(a <= b, a, b)


def z3_abs(x):
    """Return Z3 symbolic absolute value."""
    return z3.If(x >= 0, x, -x)


def z3_clamp(x, lo, hi):
    """Clamp Z3 arithmetic expression x into [lo, hi]."""
    return z3_min(z3_max(x, lo), hi)


def z3_ceil_div(numerator, denominator):
    """Return Z3 integer ceiling division for non-negative numerator and denominator > 0."""
    return (numerator + denominator - 1) / denominator


def eval_int(model: z3.ModelRef, expr) -> int:
    """Evaluate a Z3 integer expression inside a concrete model."""
    return model.eval(expr, model_completion=True).as_long()


def eval_bool(model: z3.ModelRef, expr) -> bool:
    """Evaluate a Z3 boolean expression inside a concrete model."""
    return z3.is_true(model.eval(expr, model_completion=True))
