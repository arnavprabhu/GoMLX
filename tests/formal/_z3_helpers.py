# SPDX-License-Identifier: Apache-2.0
"""Shared Z3 SMT proof and counterexample synthesis helpers."""

from __future__ import annotations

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
