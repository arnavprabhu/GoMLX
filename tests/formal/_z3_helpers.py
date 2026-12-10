# SPDX-License-Identifier: Apache-2.0
"""Shared Z3 SMT proof and counterexample synthesis helpers."""

from __future__ import annotations

from collections.abc import Sequence

import z3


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
) -> z3.ModelRef:
    """Prove an invariant non-vacuously and verify a mutated guard yields a sat counterexample.

    Checks three properties in order:
    1. Premise satisfiability: ``premises`` alone is satisfiable (prevents vacuous unsat).
    2. Soundness: ``premises + [violation]`` is ``unsat``.
    3. Mutation sensitivity: weakening/removing a guard or using the pre-fix model
       produces a ``sat`` counterexample (prevents propositional tautologies).
    """
    if mutated_solver is None and mutated_premises is None and mutated_violation is None:
        raise ValueError(
            f"[{name}] mutation check required: pass mutated_premises, "
            "mutated_violation, or mutated_solver"
        )

    premise_solver = z3.Solver()
    for p in premises:
        premise_solver.add(p)
    premise_result = premise_solver.check()
    if premise_result != z3.sat:
        raise AssertionError(
            f"[{name}] vacuous proof: premises alone returned {premise_result} "
            f"({premise_solver.reason_unknown()})"
        )

    proof_solver = z3.Solver()
    for p in premises:
        proof_solver.add(p)
    proof_solver.add(violation)
    assert_unsat(proof_solver, name)

    if mutated_solver is not None:
        return assert_sat_counterexample(mutated_solver, f"{name}-mutation")

    mut_solver = z3.Solver()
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
