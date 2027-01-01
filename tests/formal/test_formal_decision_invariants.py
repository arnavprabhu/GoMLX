# SPDX-License-Identifier: Apache-2.0
"""Formal Z3 SMT verification suite for SystemOne decision models & PrefixCache."""

from __future__ import annotations

import z3

from tests.formal._z3_helpers import assert_proven_invariant, z3_min


def test_inv_dec_01_prefix_cache_byte_budget_bounds():
    """INV-DEC-01: PrefixCache.put preserves 0 <= nbytes <= max_bytes after overwrite and eviction."""
    max_bytes = z3.Int("max_bytes")
    nbytes_before = z3.Int("nbytes_before")
    old_nbytes = z3.Int("old_nbytes")
    has_old = z3.Bool("has_old")
    new_nbytes = z3.Int("new_nbytes")
    evicted_bytes = z3.Int("evicted_bytes")

    base_premises = [
        max_bytes >= 0,
        nbytes_before >= 0,
        nbytes_before <= max_bytes,
        old_nbytes >= 0,
        z3.Implies(has_old, old_nbytes <= nbytes_before),
        z3.Implies(z3.Not(has_old), old_nbytes == 0),
        new_nbytes >= 0,
        new_nbytes <= max_bytes,
        evicted_bytes >= 0,
    ]
    after_insert = nbytes_before - old_nbytes + new_nbytes
    # Eviction pops existing non-target entries (at most nbytes_before - old_nbytes)
    # until total size <= max_bytes.
    evict_guard = z3.And(
        evicted_bytes <= nbytes_before - old_nbytes,
        after_insert - evicted_bytes <= max_bytes,
    )
    mutated_guard = evicted_bytes == 0

    nbytes_after = after_insert - evicted_bytes
    violation = z3.Or(nbytes_after < 0, nbytes_after > max_bytes)
    assert_proven_invariant(
        name="INV-DEC-01",
        premises=[*base_premises, evict_guard],
        violation=violation,
        mutated_premises=[*base_premises, mutated_guard],
    )


def test_inv_dec_02_prefix_cache_oversize_entry_rejection():
    """INV-DEC-02: PrefixCache.put rejects entries with entry.nbytes > max_bytes without mutating state."""
    max_bytes = z3.Int("max_bytes")
    nbytes_before = z3.Int("nbytes_before")
    entry_nbytes = z3.Int("entry_nbytes")
    count_before = z3.Int("count_before")

    base_premises = [
        max_bytes >= 0,
        nbytes_before >= 0,
        nbytes_before <= max_bytes,
        count_before >= 0,
        entry_nbytes > max_bytes,
    ]

    def build_violation(enforce_oversize_guard: bool) -> z3.BoolRef:
        stored = z3.BoolVal(False) if enforce_oversize_guard else z3.BoolVal(True)
        nbytes_after = z3.If(stored, nbytes_before + entry_nbytes, nbytes_before)
        count_after = z3.If(stored, count_before + 1, count_before)
        return z3.Or(
            nbytes_after != nbytes_before,
            count_after != count_before,
            nbytes_after > max_bytes,
        )

    assert_proven_invariant(
        name="INV-DEC-02",
        premises=base_premises,
        violation=build_violation(enforce_oversize_guard=True),
        mutated_violation=build_violation(enforce_oversize_guard=False),
    )


def test_inv_dec_03_prefix_cache_lru_eviction_monotonicity():
    """INV-DEC-03: LRU eviction strictly decreases nbytes and evicts oldest untouched entry first."""
    max_bytes = z3.Int("max_bytes")
    size_a = z3.Int("size_a")
    size_b = z3.Int("size_b")
    size_c = z3.Int("size_c")
    rank_a = z3.Int("rank_a")
    rank_b = z3.Int("rank_b")

    # Initial order: a (older) then b (newer); then get("a") promotes a above b.
    base_premises = [
        max_bytes > 0,
        size_a > 0,
        size_b > 0,
        size_c > 0,
        size_a + size_b <= max_bytes,
        size_a + size_b + size_c > max_bytes,
        size_a + size_c <= max_bytes,
        rank_a == 2,
        rank_b == 1,
    ]

    def build_violation(evict_lowest_rank: bool) -> z3.BoolRef:
        evict_b = rank_b < rank_a if evict_lowest_rank else z3.BoolVal(False)
        nbytes_before_evict = size_a + size_b + size_c
        evicted = z3.If(evict_b, size_b, size_a)
        nbytes_after = nbytes_before_evict - evicted
        return z3.Or(
            nbytes_after >= nbytes_before_evict,
            nbytes_after > max_bytes,
            z3.Not(evict_b),
        )

    assert_proven_invariant(
        name="INV-DEC-03",
        premises=base_premises,
        violation=build_violation(evict_lowest_rank=True),
        mutated_violation=build_violation(evict_lowest_rank=False),
    )


def test_inv_dec_04_nemotron_max_input_tokens_context_capping():
    """INV-DEC-04: Nemotron context length is min(declared or max_input, max_input) <= max_input."""
    declared = z3.Int("declared")
    max_input = z3.Int("max_input")

    base_premises = [
        declared >= 0,
        max_input > 0,
    ]
    declared_or_cap = z3.If(declared > 0, declared, max_input)
    effective = z3_min(declared_or_cap, max_input)
    mutated_effective = declared_or_cap

    violation = z3.Or(
        effective <= 0,
        effective > max_input,
        z3.And(declared > 0, effective > declared),
    )
    mutated_violation = z3.Or(
        mutated_effective <= 0,
        mutated_effective > max_input,
        z3.And(declared > 0, mutated_effective > declared),
    )
    assert_proven_invariant(
        name="INV-DEC-04",
        premises=base_premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_dec_05_nemotron_readout_separator_distinctness():
    """INV-DEC-05: Nemotron config validation forbids state_end_token_id == readout_token_id."""
    readout_id = z3.Int("readout_id")
    has_sep = z3.Bool("has_sep")
    sep_id = z3.Int("sep_id")

    base_premises = [
        readout_id >= 0,
        z3.Implies(has_sep, sep_id >= 0),
    ]
    guard = z3.Implies(has_sep, sep_id != readout_id)
    mutated_guard = z3.BoolVal(True)

    violation = z3.And(has_sep, sep_id == readout_id)
    assert_proven_invariant(
        name="INV-DEC-05",
        premises=[*base_premises, guard],
        violation=violation,
        mutated_premises=[*base_premises, mutated_guard],
    )


def test_inv_dec_06_hindsight_softmax_probability_bounds():
    """INV-DEC-06: Max-shifted softmax weights lie in (0, 1] and normalized probabilities sum to 1."""
    # Model 3-option max-shifted exp weights w_i = exp(s_i - max(s)):
    # at least one option achieves the max (w_k == 1), and all w_i in (0, 1].
    w0, w1, w2 = z3.Reals("w0 w1 w2")
    base_premises = [
        w0 > 0,
        w0 <= 1,
        w1 > 0,
        w1 <= 1,
        w2 > 0,
        w2 <= 1,
    ]
    max_shift_guard = z3.Or(w0 == 1, w1 == 1, w2 == 1)
    mutated_guard = z3.BoolVal(True)

    denom = w0 + w1 + w2
    p0, p1, p2 = w0 / denom, w1 / denom, w2 / denom
    violation = z3.Or(
        denom < 1,
        p0 <= 0,
        p0 > 1,
        p1 <= 0,
        p1 > 1,
        p2 <= 0,
        p2 > 1,
        p0 + p1 + p2 != 1,
    )
    assert_proven_invariant(
        name="INV-DEC-06",
        premises=[*base_premises, max_shift_guard],
        violation=violation,
        mutated_premises=[*base_premises, mutated_guard],
    )
