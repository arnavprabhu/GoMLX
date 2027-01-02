# SPDX-License-Identifier: Apache-2.0
"""Unit tests for deterministic Z3 solver bounds in tests/formal/_z3_helpers.py."""

from __future__ import annotations

import pytest
import z3

from tests.formal import _z3_helpers as zh


def test_global_z3_defaults_are_bounded_and_deterministic() -> None:
    """Importing _z3_helpers configures non-zero timeout, non-zero rlimit, and fixed seed."""
    assert int(z3.get_param("timeout")) == zh.DEFAULT_Z3_TIMEOUT_MS
    assert int(z3.get_param("rlimit")) == zh.DEFAULT_Z3_RLIMIT
    assert int(z3.get_param("smt.random_seed")) == zh.DEFAULT_Z3_RANDOM_SEED
    assert zh.DEFAULT_Z3_TIMEOUT_MS > 0
    assert zh.DEFAULT_Z3_RLIMIT > 0


def test_create_solver_respects_env_and_call_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Env and per-call overrides adjust bounds without allowing unbounded zero limits."""
    monkeypatch.setenv("Z3_SOLVER_TIMEOUT_MS", "45000")
    monkeypatch.setenv("Z3_SOLVER_RLIMIT", "75000000")
    monkeypatch.setenv("Z3_SOLVER_RANDOM_SEED", "7")

    assert zh._resolve_solver_bounds() == (45000, 75000000, 7)
    assert zh._resolve_solver_bounds(timeout_ms=12000, rlimit=9000000) == (
        12000,
        9000000,
        7,
    )

    solver = zh.create_solver(timeout_ms=12000, rlimit=9000000)
    x = z3.Int("x_override")
    solver.add(x == 1)
    assert solver.check() == z3.sat


@pytest.mark.parametrize(
    ("kwargs", "env"),
    [
        ({"timeout_ms": 0}, {}),
        ({"timeout_ms": -5}, {}),
        ({"rlimit": 0}, {}),
        ({"rlimit": -1}, {}),
        ({"random_seed": -1}, {}),
        ({}, {"Z3_SOLVER_TIMEOUT_MS": "0"}),
        ({}, {"Z3_SOLVER_RLIMIT": "not-an-int"}),
        ({}, {"Z3_SOLVER_RANDOM_SEED": "-2"}),
    ],
)
def test_invalid_solver_bounds_raise_value_error(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, int],
    env: dict[str, str],
) -> None:
    """Zero, negative, or malformed timeout/rlimit overrides are rejected."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        zh.create_solver(**kwargs)


def test_assert_proven_invariant_fails_fast_when_rlimit_exhausted() -> None:
    """A tight rlimit override stops a hard query and reports the invariant name and reason."""
    xs = [z3.Int(f"rlimit_x_{i}") for i in range(6)]
    premises = [z3.And(x >= 1, x <= 50) for x in xs]
    # Hard nonlinear integer query that exceeds rlimit=1 immediately.
    violation = sum(x * x * x for x in xs) == 100_000_007

    with pytest.raises(AssertionError, match=r"INV-TEST-RLIMIT.*unknown"):
        zh.assert_proven_invariant(
            name="INV-TEST-RLIMIT",
            premises=premises,
            violation=violation,
            mutated_violation=xs[0] == 1,
            rlimit=1,
        )
