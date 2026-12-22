# SPDX-License-Identifier: Apache-2.0
"""Formal Z3 SMT verification suite for speculative decoding invariants (MTP, DFlash, SpecPrefill)."""

from __future__ import annotations

import z3

from tests.formal._z3_helpers import (
    assert_proven_invariant,
    z3_ceil_div,
    z3_max,
    z3_min,
)

# ---------------------------------------------------------------------------
# 1. MTP Rotating KV Cache Rollback (INV-SPEC-01 .. INV-SPEC-02)
# ---------------------------------------------------------------------------


def test_inv_spec_01_rotating_kv_undo_chaining_and_cleanup():
    """INV-SPEC-01: RotatingKVCache undo log chains only when armed + decode-consistent, else resets/clears; pre-full grow_in_place keeps _mtp_undo None and grows in step increments capped at max_size."""
    step = 256
    steps = z3.Int("steps")
    old_steps = z3.Int("old_steps")
    snap_old = z3.Int("snap_old")
    snap_cur = z3.Int("snap_cur")
    offset = z3.Int("offset")
    cap = z3.Int("cap")
    max_size = z3.Int("max_size")
    armed = z3.Bool("armed")
    dc_armed = z3.Bool("dc_armed")
    existing_present = z3.Bool("existing_present")
    existing_dc = z3.Bool("existing_dc")
    grow_in_place = z3.Bool("grow_in_place")
    keys_present = z3.Bool("keys_present")

    base_premises = [
        steps >= 0,
        old_steps >= 0,
        snap_old >= 0,
        snap_cur >= snap_old,
        max_size >= 1,
        offset >= 0,
        cap >= offset,
        cap <= max_size,
        z3.Implies(existing_present, old_steps >= 1),
        z3.Implies(
            z3.Not(existing_present), z3.And(old_steps == 0, z3.Not(existing_dc))
        ),
    ]

    decode_consistent = z3.Or(steps == 1, dc_armed)

    def build_violation(
        require_armed_in_chain: bool,
        clear_when_disarmed: bool,
        cap_in_place_growth: bool,
    ):
        in_place = z3.And(
            grow_in_place,
            armed,
            z3.Not(decode_consistent),
            keys_present,
            offset + steps < max_size,
        )
        needed = offset + steps
        n_steps = z3_ceil_div(needed - cap, step)
        add = (
            z3_min(n_steps * step, max_size - cap)
            if cap_in_place_growth
            else n_steps * step
        )
        cap_next = z3.If(z3.And(in_place, needed > cap), cap + add, cap)

        chained = z3.And(
            z3.Not(in_place),
            decode_consistent,
            armed if require_armed_in_chain else z3.BoolVal(True),
            existing_present,
            existing_dc,
        )
        fresh = z3.And(z3.Not(in_place), z3.Not(chained), armed, steps >= 1)

        undo_next = z3.If(
            in_place,
            z3.BoolVal(False),
            z3.If(
                chained,
                z3.BoolVal(True),
                z3.If(
                    fresh,
                    z3.BoolVal(True),
                    z3.BoolVal(False) if clear_when_disarmed else existing_present,
                ),
            ),
        )
        buf_steps_next = z3.If(
            in_place,
            0,
            z3.If(
                chained,
                old_steps + steps,
                z3.If(
                    fresh,
                    steps,
                    0 if clear_when_disarmed else old_steps,
                ),
            ),
        )
        snap_next = z3.If(
            in_place, -1, z3.If(chained, snap_old, z3.If(fresh, snap_cur, -1))
        )
        dc_next = z3.If(
            in_place,
            z3.BoolVal(False),
            z3.If(
                chained,
                z3.BoolVal(True),
                z3.If(fresh, decode_consistent, z3.BoolVal(False)),
            ),
        )

        return z3.Or(
            # Disarmed update must never retain or create _mtp_undo.
            z3.And(z3.Not(armed), undo_next),
            # Pre-full grow_in_place branch leaves _mtp_undo None and grows in step increments capped at max_size.
            z3.And(in_place, undo_next),
            z3.And(in_place, cap_next < needed),
            z3.And(in_place, cap_next > max_size),
            z3.And(in_place, needed <= cap, cap_next != cap),
            z3.And(
                in_place,
                needed > cap,
                cap_next != max_size,
                (cap_next - cap) % step != 0,
            ),
            # Chained update must preserve original snapshot and accumulate steps.
            z3.And(
                chained,
                z3.Or(
                    snap_next != snap_old,
                    buf_steps_next != old_steps + steps,
                    z3.Not(dc_next),
                ),
            ),
            # Fresh armed update with steps >= 1 records current snapshot and steps.
            z3.And(
                fresh,
                z3.Or(
                    snap_next != snap_cur,
                    buf_steps_next != steps,
                    z3.Not(undo_next),
                ),
            ),
            # Zero-step update without chaining must clear _mtp_undo.
            z3.And(z3.Not(chained), steps == 0, undo_next),
        )

    assert_proven_invariant(
        name="INV-SPEC-01",
        premises=base_premises,
        violation=build_violation(
            require_armed_in_chain=True,
            clear_when_disarmed=True,
            cap_in_place_growth=True,
        ),
        mutated_violation=build_violation(
            require_armed_in_chain=False,
            clear_when_disarmed=True,
            cap_in_place_growth=False,
        ),
    )


def test_inv_spec_02_rotating_kv_trim_replay_conservation():
    """INV-SPEC-02: RotatingKVCache.trim(n) replays the accepted prefix from the undo snapshot (or trims pre-full grow_in_place directly) and conserves offset.

    Design model of cache_rollback._wrap_rotating.trim; the live test drives
    the real wrapped cache and is the conformance layer.
    """
    max_steps = 4
    snap_offset = z3.Int("snap_offset")
    snap_idx = z3.Int("snap_idx")
    window = z3.Int("window")
    keys_len = z3.Int("keys_len")
    offset_before = z3.Int("offset_before")
    n = z3.Int("n")
    decode_consistent = z3.Bool("decode_consistent")
    grow_in_place_branch = z3.Bool("grow_in_place_branch")

    base_premises = [
        snap_offset >= 0,
        window >= max_steps,
        snap_idx >= 0,
        snap_idx < window,
        keys_len >= 1,
        keys_len <= max_steps,
        # The staged verify update appended keys_len positions to the snapshot.
        offset_before == snap_offset + keys_len,
        z3.Implies(
            grow_in_place_branch,
            z3.And(offset_before < window, snap_idx == snap_offset),
        ),
        n >= 0,
    ]

    def build_violation(guard_negative_k: bool):
        k = keys_len - n
        over_trim = z3.And(z3.Not(grow_in_place_branch), guard_negative_k, k < 0)
        # Pre-full grow_in_place stays natively trimmable (stock trim decrements
        # offset and _idx by min(offset_before, n)); rotated undo replays k steps.
        stock_ret = z3_min(offset_before, n)
        replayed = z3.If(
            decode_consistent,
            z3.Sum([z3.If(i < k, 1, 0) for i in range(max_steps)]),
            k,
        )
        offset_after = z3.If(
            grow_in_place_branch,
            offset_before - stock_ret,
            z3.If(over_trim, offset_before, snap_offset + replayed),
        )
        ret = z3.If(grow_in_place_branch, stock_ret, z3.If(over_trim, 0, n))
        idx_replayed = (snap_idx + replayed) % window
        idx_concat = (snap_idx + k) % window

        return z3.Or(
            # Over-trim must leave the cache untouched and report no trim.
            z3.And(over_trim, offset_after != offset_before),
            z3.And(over_trim, ret != 0),
            # A successful trim conserves the offset: before - returned.
            z3.And(z3.Not(over_trim), offset_after != offset_before - ret),
            # Pre-full grow_in_place trims directly to snap_offset + k for n <= keys_len.
            z3.And(
                grow_in_place_branch, n <= keys_len, offset_after != snap_offset + k
            ),
            z3.And(grow_in_place_branch, offset_after < 0),
            # Replay never moves behind the snapshot and returns a bounded count.
            z3.And(z3.Not(grow_in_place_branch), offset_after < snap_offset),
            ret < 0,
            ret > n,
            # Replay covers exactly the accepted prefix.
            z3.And(
                z3.Not(grow_in_place_branch),
                z3.Not(over_trim),
                offset_after != snap_offset + k,
            ),
            # Single-step and concat replay must land on the same ring index.
            z3.And(
                z3.Not(grow_in_place_branch),
                z3.Not(over_trim),
                idx_replayed != idx_concat,
            ),
        )

    assert_proven_invariant(
        name="INV-SPEC-02",
        premises=base_premises,
        violation=build_violation(guard_negative_k=True),
        mutated_violation=build_violation(guard_negative_k=False),
    )


# ---------------------------------------------------------------------------
# 2. MTP BatchPolicy & ParkMemory (INV-SPEC-03 .. INV-SPEC-04)
# ---------------------------------------------------------------------------


def test_inv_spec_03_batch_policy_cooldown_backoff_and_parking_gates():
    """INV-SPEC-03: BatchPolicy cooldown backoff caps at 4096, parking and held_up gates respect thresholds & fixed."""
    cooldown = z3.Int("cooldown")
    losing = z3.Int("losing")
    clear_losing = z3.Int("clear_losing")
    decisions = z3.Int("decisions")
    fixed = z3.Bool("fixed")

    base_premises = [
        cooldown >= 1,
        cooldown <= 4096,
        losing >= 0,
        clear_losing >= 0,
        decisions >= 0,
    ]

    def build_violation(cap_cooldown: bool, respect_fixed: bool):
        should_park = z3.And(
            z3.Not(fixed) if respect_fixed else z3.BoolVal(True),
            z3.Or(losing >= 16, clear_losing >= 4),
        )
        held_up = z3.And(
            z3.Not(fixed) if respect_fixed else z3.BoolVal(True),
            decisions >= 32,
        )
        # park() -> start_parked(self.cooldown) + resets losing/clear_losing/decisions/warmup
        remaining_next = cooldown
        cooldown_next = z3_min(4096, cooldown * 2) if cap_cooldown else cooldown * 2
        decisions_next = 0
        losing_next = 0
        clear_losing_next = 0
        should_park_next = z3.And(
            z3.Not(fixed),
            z3.Or(losing_next >= 16, clear_losing_next >= 4),
        )
        held_up_next = z3.And(z3.Not(fixed), decisions_next >= 32)

        return z3.Or(
            # Fixed policies never park and never report held_up.
            z3.And(fixed, should_park),
            z3.And(fixed, held_up),
            # Thresholds are exact for non-fixed policies.
            z3.And(z3.Not(fixed), losing < 16, clear_losing < 4, should_park),
            z3.And(z3.Not(fixed), decisions < 32, held_up),
            # Cooldown backoff is monotonic and capped at 4096.
            cooldown_next < cooldown,
            cooldown_next > 4096,
            remaining_next != cooldown,
            # Immediately after park(), neither should_park nor held_up holds.
            should_park_next,
            held_up_next,
        )

    assert_proven_invariant(
        name="INV-SPEC-03",
        premises=base_premises,
        violation=build_violation(cap_cooldown=True, respect_fixed=True),
        mutated_violation=build_violation(cap_cooldown=False, respect_fixed=True),
    )


def test_inv_spec_04_park_memory_cohort_monotonicity_and_retirement():
    """INV-SPEC-04: ParkMemory applies and retires verdicts monotonically for cohorts with k <= rows."""
    clock = z3.Int("clock")
    rows = z3.Int("rows")
    k1 = z3.Int("k1")
    k2 = z3.Int("k2")
    until1 = z3.Int("until1")
    until2 = z3.Int("until2")
    cd1 = z3.Int("cd1")
    cd2 = z3.Int("cd2")
    decisions = z3.Int("decisions")
    fixed = z3.Bool("fixed")

    base_premises = [
        clock >= 0,
        rows >= 1,
        k1 >= 1,
        k2 >= 1,
        k1 < k2,
        until1 >= 0,
        until2 >= 0,
        cd1 >= 128,
        cd1 <= 4096,
        cd2 >= 128,
        cd2 <= 4096,
        decisions >= 0,
    ]

    def build_violation(monotonic_le: bool):
        match1 = (k1 <= rows) if monotonic_le else (k1 >= rows)
        match2 = (k2 <= rows) if monotonic_le else (k2 >= rows)
        any_match = z3.Or(match1, match2)

        max_until = z3.If(
            z3.And(match1, match2),
            z3_max(until1, until2),
            z3.If(match1, until1, until2),
        )
        max_cd = z3.If(
            z3.And(match1, match2),
            z3_max(cd1, cd2),
            z3.If(match1, cd1, cd2),
        )

        # seed(policy)
        seeded_active = z3.And(z3.Not(fixed), any_match, max_until > clock)
        remaining_after_seed = z3.If(seeded_active, max_until - clock, 0)
        cooldown_after_seed = z3.If(z3.And(z3.Not(fixed), any_match), max_cd, 128)

        # retired(policy)
        held_up = z3.And(z3.Not(fixed), decisions >= 32)
        v1_deleted = z3.And(held_up, match1)
        v2_deleted = z3.And(held_up, match2)

        return z3.Or(
            # Smaller cohort (rows < k1 < k2) must never be parked by larger-cohort verdicts.
            z3.And(rows < k1, remaining_after_seed > 0),
            # Larger/equal cohort with an active verdict at k1 <= rows must start parked with positive remaining.
            z3.And(
                z3.Not(fixed),
                k1 <= rows,
                until1 > clock,
                z3.Or(remaining_after_seed <= 0, remaining_after_seed < until1 - clock),
            ),
            # Cooldown stays within [128, 4096].
            cooldown_after_seed < 128,
            cooldown_after_seed > 4096,
            # Retirement clears k <= rows when held_up, never clears k > rows.
            z3.And(held_up, k1 <= rows, z3.Not(v1_deleted)),
            z3.And(k2 > rows, v2_deleted),
            z3.And(z3.Not(held_up), z3.Or(v1_deleted, v2_deleted)),
        )

    assert_proven_invariant(
        name="INV-SPEC-04",
        premises=base_premises,
        violation=build_violation(monotonic_le=True),
        mutated_violation=build_violation(monotonic_le=False),
    )


# ---------------------------------------------------------------------------
# 3. DFlash Vocabulary Tile Partitioning (INV-SPEC-05 .. INV-SPEC-06)
# ---------------------------------------------------------------------------


def test_inv_spec_05_dflash_vocab_tile_alignment_and_disjoint_ranges():
    """INV-SPEC-05: DFlash plan_segments aligns ranges and tail to 64-row tiles with disjoint intervals."""
    tile = 64
    vocab = z3.Int("vocab")
    first_added = z3.Int("first_added")
    raw_s0 = z3.Int("raw_s0")
    raw_e0 = z3.Int("raw_e0")
    raw_s1 = z3.Int("raw_s1")
    raw_e1 = z3.Int("raw_e1")

    tail_start = (z3_min(vocab, first_added) / tile) * tile

    base_premises = [
        vocab >= tile,
        first_added >= 0,
        raw_s0 >= 0,
        raw_s0 <= raw_e0,
        raw_e0 <= raw_s1,
        raw_s1 <= raw_e1,
        raw_e1 <= tail_start,
    ]

    def tile_ceil(val):
        return z3_ceil_div(val, tile) * tile

    def build_violation(use_tile_ceil: bool):
        s0 = z3_max(0, tile_ceil(raw_s0) if use_tile_ceil else raw_s0)
        e0 = z3_min(tail_start, tile_ceil(raw_e0) if use_tile_ceil else raw_e0)
        low1 = e0
        s1 = z3_max(low1, tile_ceil(raw_s1) if use_tile_ceil else raw_s1)
        e1 = z3_min(tail_start, tile_ceil(raw_e1) if use_tile_ceil else raw_e1)

        return z3.Or(
            # _tile_ceil alignment & bounds
            s0 % tile != 0,
            e0 % tile != 0,
            s1 % tile != 0,
            e1 % tile != 0,
            tail_start % tile != 0,
            # tail_start bounds
            tail_start < 0,
            tail_start > vocab,
            tail_start > first_added,
            # Non-overlapping ranges and disjointness from tail [tail_start, vocab)
            s0 < 0,
            e0 < s0,
            s1 < e0,
            e1 < s1,
            e1 > tail_start,
        )

    assert_proven_invariant(
        name="INV-SPEC-05",
        premises=base_premises,
        violation=build_violation(use_tile_ceil=True),
        mutated_violation=build_violation(use_tile_ceil=False),
    )


def test_inv_spec_06_dflash_vocab_group_bounds_and_zero_start_guard():
    """INV-SPEC-06: DFlash plan_segments enforces segments[0].start == 0 guard, _GROUP_MAX_ROWS, and tail always."""
    group_max_rows = 32768
    vocab = z3.Int("vocab")
    tail_start = z3.Int("tail_start")
    num_ranges = z3.Int("num_ranges")
    first_start = z3.Int("first_start")
    group_len = z3.Int("group_len")
    scattered_tok = z3.Int("scattered_tok")

    base_premises = [
        vocab >= 1,
        tail_start >= 0,
        tail_start <= vocab,
        num_ranges >= 0,
        first_start >= 0,
        first_start <= tail_start,
        group_len >= 1,
        scattered_tok >= 0,
        scattered_tok < tail_start,
    ]

    def build_violation(check_zero_start: bool, check_group_cap: bool):
        valid = z3.And(
            num_ranges >= 1,
            (first_start == 0) if check_zero_start else z3.BoolVal(True),
        )
        emitted_group = z3.And(
            valid,
            (group_len <= group_max_rows) if check_group_cap else z3.BoolVal(True),
        )
        emitted_group_rows = z3.If(emitted_group, group_len, 0)
        has_tail = z3.And(valid, tail_start < vocab)
        always_count = z3.If(valid, z3.If(has_tail, 2, 1), 0)
        total_segments = z3.If(
            valid,
            num_ranges + z3.If(emitted_group, 1, 0) + z3.If(has_tail, 1, 0),
            0,
        )

        return z3.Or(
            # Guard: empty or non-zero first_start must return no segments and empty always.
            z3.And(z3.Or(num_ranges == 0, first_start != 0), total_segments > 0),
            z3.And(z3.Or(num_ranges == 0, first_start != 0), always_count > 0),
            # Emitted scattered group must respect _GROUP_MAX_ROWS and stay before tail_start.
            emitted_group_rows > group_max_rows,
            z3.And(emitted_group, scattered_tok >= tail_start),
            # Valid plan always scores range 0 (and tail when tail_start < vocab).
            z3.And(valid, always_count < 1),
            z3.And(valid, tail_start < vocab, always_count != 2),
        )

    assert_proven_invariant(
        name="INV-SPEC-06",
        premises=base_premises,
        violation=build_violation(check_zero_start=True, check_group_cap=True),
        mutated_violation=build_violation(check_zero_start=False, check_group_cap=True),
    )


# ---------------------------------------------------------------------------
# 4. DFlash CostTable, DepthStats & DraftDepthController (INV-SPEC-07 .. INV-SPEC-08)
# ---------------------------------------------------------------------------


def test_inv_spec_07_dflash_cost_table_rollback_and_context_bucketing():
    """INV-SPEC-07: CostTable.costs clamps rollback subtraction >= 0 and DepthStats.table buckets 4x monotonically."""
    clean_ms = z3.Real("clean_ms")
    after_reject_ms = z3.Real("after_reject_ms")
    raw_rollback = z3.Real("raw_rollback")
    n_clean = z3.Int("n_clean")
    n_rej = z3.Int("n_rej")
    ctx1 = z3.Int("ctx1")
    ctx2 = z3.Int("ctx2")

    rollback = z3_max(z3.RealVal(0), raw_rollback)

    def bucket(ctx):
        # CONTEXT_STEP = 4096, CONTEXT_RANGES = 4 -> thresholds 4096, 16384, 65536
        return z3.If(
            ctx < 4096,
            0,
            z3.If(ctx < 16384, 1, z3.If(ctx < 65536, 2, 3)),
        )

    base_premises = [
        clean_ms >= 0,
        after_reject_ms >= 0,
        n_clean >= 0,
        n_rej >= 0,
        ctx1 >= 0,
        ctx2 >= ctx1,
    ]

    def build_violation(clamp_rollback_sub: bool):
        adj_rej = (
            z3_max(z3.RealVal(0), after_reject_ms - rollback)
            if clamp_rollback_sub
            else after_reject_ms - rollback
        )
        total = n_clean + n_rej
        # Both zero-count fallback (only after_reject) and weighted average must be >= 0.
        fallback_cost = adj_rej
        weighted_cost = z3.If(
            total > 0,
            (z3.ToReal(n_clean) * clean_ms + z3.ToReal(n_rej) * adj_rej)
            / z3.ToReal(total),
            fallback_cost,
        )
        b1 = bucket(ctx1)
        b2 = bucket(ctx2)

        return z3.Or(
            fallback_cost < 0,
            weighted_cost < 0,
            weighted_cost > z3_max(clean_ms, after_reject_ms),
            b1 < 0,
            b1 > 3,
            b2 < 0,
            b2 > 3,
            b1 > b2,
        )

    assert_proven_invariant(
        name="INV-SPEC-07",
        premises=base_premises,
        violation=build_violation(clamp_rollback_sub=True),
        mutated_violation=build_violation(clamp_rollback_sub=False),
    )


def test_inv_spec_08_dflash_depth_controller_bounds_and_exit_gating():
    """INV-SPEC-08: DraftDepthController clamps depth bounds and requires both exit_streak and _streak_spec."""
    exit_streak_req = 16
    exit_confirm_req = 16

    positions = z3.Int("positions")
    raw_max_depth = z3.Int("raw_max_depth")
    raw_used = z3.Int("raw_used")
    exit_streak = z3.Int("exit_streak")
    streak_spec = z3.Int("streak_spec")
    losing = z3.Bool("losing")
    time_sample = z3.Bool("time_sample")
    warmup_nonempty = z3.Bool("warmup_nonempty")

    max_depth = z3_max(1, z3_min(raw_max_depth, positions))
    used = z3_max(0, z3_min(raw_used, max_depth))

    exit_streak_next = z3.If(losing, exit_streak + 1, 0)
    streak_spec_next = z3.If(
        losing,
        z3.If(z3.And(used > 0, time_sample), streak_spec + 1, streak_spec),
        0,
    )

    base_premises = [
        positions >= 1,
        exit_streak >= 0,
        streak_spec >= 0,
        streak_spec <= exit_streak,
    ]

    def build_violation(require_confirm: bool):
        should_exit_next = z3.And(
            z3.Not(warmup_nonempty),
            exit_streak_next >= exit_streak_req,
            (
                (streak_spec_next >= exit_confirm_req)
                if require_confirm
                else z3.BoolVal(True)
            ),
        )
        return z3.Or(
            # Depth bounds
            max_depth < 1,
            max_depth > positions,
            used < 0,
            used > max_depth,
            # Streak invariant: speculative confirmations never exceed total losing streak.
            streak_spec_next > exit_streak_next,
            # Exit gating invariants
            z3.And(warmup_nonempty, should_exit_next),
            z3.And(z3.Not(losing), should_exit_next),
            z3.And(streak_spec_next < exit_confirm_req, should_exit_next),
            z3.And(exit_streak_next < exit_streak_req, should_exit_next),
        )

    assert_proven_invariant(
        name="INV-SPEC-08",
        premises=base_premises,
        violation=build_violation(require_confirm=True),
        mutated_violation=build_violation(require_confirm=False),
    )


# ---------------------------------------------------------------------------
# 5. SpecPrefill Policy & Target Planning (INV-SPEC-09 .. INV-SPEC-10)
# ---------------------------------------------------------------------------


def test_inv_spec_09_specprefill_two_stage_admission_and_zero_threshold():
    """INV-SPEC-09: plan_specprefill_scoring enforces two-stage threshold checks and honors explicit threshold=0."""
    rem_len = z3.Int("rem_len")
    sys_end = z3.Int("sys_end")
    cached = z3.Int("cached")
    req_thresh_is_none = z3.Bool("req_thresh_is_none")
    req_thresh = z3.Int("req_thresh")
    default_thresh = z3.Int("default_thresh")

    base_premises = [
        rem_len >= 0,
        sys_end >= 0,
        cached >= 0,
        req_thresh >= 0,
        default_thresh >= 1,
    ]

    def build_violation(explicit_none_check: bool):
        threshold = (
            z3.If(req_thresh_is_none, default_thresh, req_thresh)
            if explicit_none_check
            else z3.If(
                z3.Or(req_thresh_is_none, req_thresh == 0), default_thresh, req_thresh
            )
        )
        eff_sys = z3_max(0, sys_end - cached)
        n_to_score = z3_max(0, rem_len - eff_sys)
        admitted = z3.And(rem_len > threshold, n_to_score > threshold)

        return z3.Or(
            # Two-stage admission soundness
            z3.And(admitted, rem_len <= threshold),
            z3.And(admitted, n_to_score <= threshold),
            z3.And(admitted, eff_sys < 0),
            z3.And(admitted, n_to_score != rem_len - eff_sys),
            # Explicit zero threshold must admit any prompt with positive scorable tokens.
            z3.And(
                z3.Not(req_thresh_is_none),
                req_thresh == 0,
                rem_len > 0,
                rem_len - eff_sys > 0,
                z3.Not(admitted),
            ),
        )

    assert_proven_invariant(
        name="INV-SPEC-09",
        premises=base_premises,
        violation=build_violation(explicit_none_check=True),
        mutated_violation=build_violation(explicit_none_check=False),
    )


def test_inv_spec_10_specprefill_target_kickoff_and_tracker_conservation():
    """INV-SPEC-10: plan_specprefill_target removes kickoff index once and conserves total_tracker_prefill_count."""
    all_len = z3.Int("all_len")
    sys_count = z3.Int("sys_count")
    sel_len = z3.Int("sel_len")
    has_kickoff = z3.Bool("has_kickoff")

    conv_count = all_len - sys_count
    kickoff_idx = conv_count - 1

    base_premises = [
        all_len >= 1,
        sys_count >= 0,
        sys_count < all_len,
        sel_len >= 0,
        sel_len <= conv_count,
        z3.Implies(has_kickoff, sel_len >= 1),
    ]

    def build_violation(subtract_kickoff: bool):
        sparse_count = (
            sel_len - z3.If(has_kickoff, 1, 0) if subtract_kickoff else sel_len
        )
        total_tracker = sys_count + sparse_count

        return z3.Or(
            kickoff_idx < 0,
            kickoff_idx >= conv_count,
            sparse_count < 0,
            sparse_count > sel_len,
            # Kickoff removal must decrement sparse_selected_token_count by exactly 1.
            z3.And(has_kickoff, sparse_count != sel_len - 1),
            z3.And(z3.Not(has_kickoff), sparse_count != sel_len),
            # Conservation: total_tracker == system_token_count + sparse_selected_token_count.
            total_tracker != sys_count + sel_len - z3.If(has_kickoff, 1, 0),
            # When kickoff is selected, sparse prefill excludes it so it is not double-prefilled.
            z3.And(has_kickoff, sparse_count > conv_count - 1),
        )

    assert_proven_invariant(
        name="INV-SPEC-10",
        premises=base_premises,
        violation=build_violation(subtract_kickoff=True),
        mutated_violation=build_violation(subtract_kickoff=False),
    )


# ---------------------------------------------------------------------------
# 6. DFlash Sentinel Padding, Pruned Masking, Sparse Verify & _bound_pending
#    (INV-SPEC-11 .. INV-SPEC-14)
# ---------------------------------------------------------------------------


def test_inv_spec_11_dflash_padded_selection_uniqueness():
    """INV-SPEC-11: DraftVocabulary._make pads to _LOGIT_WIDTH_STEP with -1 sentinels without aliasing token 0."""
    step = 16384
    rows = z3.Int("rows")
    vocab = z3.Int("vocab")
    valid_id = z3.Int("valid_id")

    pad = (step - (rows % step)) % step
    total = rows + pad

    base_premises = [
        rows >= 1,
        vocab >= rows,
        valid_id >= 0,
        valid_id < vocab,
    ]

    def build_violation(use_negative_sentinel: bool):
        pad_id = z3.IntVal(-1) if use_negative_sentinel else z3.IntVal(0)
        return z3.Or(
            pad < 0,
            pad >= step,
            total % step != 0,
            total < rows,
            # Padded slots must never alias real token 0 or any valid non-negative token ID.
            z3.And(pad > 0, pad_id == 0),
            z3.And(pad > 0, pad_id == valid_id),
            z3.And(pad > 0, pad_id >= 0),
        )

    assert_proven_invariant(
        name="INV-SPEC-11",
        premises=base_premises,
        violation=build_violation(use_negative_sentinel=True),
        mutated_violation=build_violation(use_negative_sentinel=False),
    )


def test_inv_spec_12_dflash_select_fused_valid_vocab_masking():
    """INV-SPEC-12: select_fused masks pruned logits in token-ID space so invalid IDs never leak and valid columns are never dropped."""
    vocab = z3.Int("vocab")
    width = z3.Int("width")
    col = z3.Int("col")
    tok_id = z3.Int("tok_id")
    valid_vocab_size = z3.Int("valid_vocab_size")

    base_premises = [
        vocab >= 2,
        width >= 1,
        col >= 0,
        col < width,
        tok_id >= -1,
        tok_id < vocab,
        valid_vocab_size >= 1,
        valid_vocab_size <= vocab,
    ]

    def build_violation(mask_by_token_id: bool):
        eligible = (
            z3.And(tok_id >= 0, tok_id < valid_vocab_size)
            if mask_by_token_id
            else (col < valid_vocab_size)
        )
        return z3.Or(
            # Eligible columns must never carry negative sentinels or token IDs >= valid_vocab_size.
            z3.And(eligible, tok_id < 0),
            z3.And(eligible, tok_id >= valid_vocab_size),
            # Valid pruned columns with 0 <= tok_id < valid_vocab_size must never be dropped.
            z3.And(tok_id >= 0, tok_id < valid_vocab_size, z3.Not(eligible)),
        )

    assert_proven_invariant(
        name="INV-SPEC-12",
        premises=base_premises,
        violation=build_violation(mask_by_token_id=True),
        mutated_violation=build_violation(mask_by_token_id=False),
    )


def test_inv_spec_13_sparse_verify_detailed_balance():
    """INV-SPEC-13: _verify_on_support ignores negative sentinels and aggregates duplicate IDs so exp(q_at) == q_sup."""
    d = z3.Int("d")
    id0 = z3.Int("id0")
    id1 = z3.Int("id1")
    p = z3.Real("p")
    q0 = z3.Real("q0")
    q1 = z3.Real("q1")

    base_premises = [
        d >= 0,
        id0 >= -1,
        id1 >= -1,
        p > 0,
        p <= 1,
        q0 >= 0,
        q1 >= 0,
        q0 + q1 <= 1,
    ]

    def build_violation(use_logsumexp: bool):
        hit0 = z3.And(id0 >= 0, id0 == d)
        hit1 = z3.And(id1 >= 0, id1 == d)
        q_sup = z3.If(hit0, q0, z3.RealVal(0)) + z3.If(hit1, q1, z3.RealVal(0))
        if use_logsumexp:
            # logsumexp in log-space equals sum in probability space.
            q_at_prob = q_sup
        else:
            # Summing log-probabilities multiplies probabilities (e.g. q0 * 0 == 0 when a duplicate slot has -inf).
            q_at_prob = z3.If(
                z3.And(hit0, hit1),
                q0 * q1,
                z3.If(hit0, q0, z3.If(hit1, q1, z3.RealVal(0))),
            )

        # Detailed balance: accepted mass min(q_at_prob, p) + residual max(p - q_sup, 0) == p.
        accepted_mass = z3_min(q_at_prob, p)
        residual_mass = z3_max(z3.RealVal(0), p - q_sup)

        return z3.Or(
            q_at_prob != q_sup,
            q_at_prob < 0,
            q_sup < 0,
            z3.And(q_sup > 0, accepted_mass + residual_mass != p),
        )

    assert_proven_invariant(
        name="INV-SPEC-13",
        premises=base_premises,
        violation=build_violation(use_logsumexp=True),
        mutated_violation=build_violation(use_logsumexp=False),
    )


def test_inv_spec_14_dflash_bound_pending_conservation():
    """INV-SPEC-14: DFlashDrafter._bound_pending enforces restored + pending <= ring_slots and conserves total fed tokens."""
    ring_slots = z3.Int("ring_slots")
    fed = z3.Int("fed")
    restored_len = z3.Int("restored_len")
    pending_len = z3.Int("pending_len")

    base_premises = [
        ring_slots >= 1,
        fed >= 0,
        restored_len >= 0,
        pending_len >= 0,
    ]

    def build_violation(include_restored_in_drop: bool):
        drop0 = (
            pending_len + restored_len - ring_slots
            if include_restored_in_drop
            else pending_len - ring_slots
        )
        older = z3_max(0, z3_min(drop0, restored_len))
        restored_next = restored_len - older
        drop1 = z3_max(0, drop0 - older)
        pending_next = pending_len - drop1
        fed_next = fed + older + drop1

        total_before = fed + restored_len + pending_len
        total_after = fed_next + restored_next + pending_next

        return z3.Or(
            restored_next < 0,
            pending_next < 0,
            fed_next < fed,
            restored_next + pending_next > ring_slots,
            total_after != total_before,
            # No over-dropping when total buffered <= ring_slots.
            z3.And(
                restored_len + pending_len <= ring_slots,
                z3.Or(
                    restored_next != restored_len,
                    pending_next != pending_len,
                    fed_next != fed,
                ),
            ),
            # Exact trim to ring_slots when overflowing, dropping restored before pending.
            z3.And(
                restored_len + pending_len > ring_slots,
                restored_next + pending_next != ring_slots,
            ),
            z3.And(drop1 > 0, restored_next > 0),
        )

    assert_proven_invariant(
        name="INV-SPEC-14",
        premises=base_premises,
        violation=build_violation(include_restored_in_drop=True),
        mutated_violation=build_violation(include_restored_in_drop=False),
    )


# ---------------------------------------------------------------------------
# 5. Deferred Ragged Rollbacks & Mixed-Batch Tail Alignment (INV-SPEC-15 .. 12)
# ---------------------------------------------------------------------------


def test_inv_spec_15_batch_qsa_kv_cache_trim_right_tail_and_width_invariants():
    """INV-SPEC-15: BatchQSAKVCache.trim_right accumulates tails, subtracts common tail, gates realignment at _MAX_TAIL, and preserves index_offset == kv._idx."""
    max_tail = 8
    kv_idx = z3.Int("kv_idx")
    index_offset = z3.Int("index_offset")
    prior = [z3.Int(f"prior_{i}") for i in range(3)]
    rp = [z3.Int(f"rp_{i}") for i in range(3)]
    pad = [z3.Int(f"pad_{i}") for i in range(3)]

    base_premises = [
        kv_idx >= 0,
        index_offset == kv_idx,
        z3.Or(rp[0] > 0, rp[1] > 0, rp[2] > 0),
        *[p >= 0 for p in prior],
        *[r >= 0 for r in rp],
        *[lp >= 0 for lp in pad],
        *[pad[i] + prior[i] + rp[i] <= kv_idx for i in range(3)],
    ]

    def build_violation(subtract_common: bool, gate_max_tail: bool):
        raw = [prior[i] + rp[i] for i in range(3)]
        common = (
            z3_min(raw[0], z3_min(raw[1], raw[2])) if subtract_common else z3.IntVal(0)
        )
        kv_idx_next = kv_idx - common
        index_offset_next = index_offset - common
        tails = [raw[i] - common for i in range(3)]
        realign = (
            z3_max(tails[0], z3_max(tails[1], tails[2])) > max_tail
            if gate_max_tail
            else z3.BoolVal(False)
        )
        pad_next = [z3.If(realign, pad[i] + tails[i], pad[i]) for i in range(3)]
        tails_next = [z3.If(realign, 0, tails[i]) for i in range(3)]

        return z3.Or(
            # KV and indexer bank widths must remain equal.
            index_offset_next != kv_idx_next,
            # Common tail must be stripped so at least one row has tail 0.
            z3_min(tails_next[0], z3_min(tails_next[1], tails_next[2])) != 0,
            # Tails never exceed _MAX_TAIL after trim_right.
            z3_max(tails_next[0], z3_max(tails_next[1], tails_next[2])) > max_tail,
            # Every row's live token count drops by exactly right_padding[i].
            *[
                (kv_idx_next - pad_next[i] - tails_next[i])
                != (kv_idx - pad[i] - prior[i]) - rp[i]
                for i in range(3)
            ],
        )

    assert_proven_invariant(
        name="INV-SPEC-15",
        premises=base_premises,
        violation=build_violation(subtract_common=True, gate_max_tail=True),
        mutated_violation=build_violation(subtract_common=False, gate_max_tail=False),
    )


def test_inv_spec_16_unbounded_tail_mixed_batch_row_end_agreement():
    """INV-SPEC-16: UNBOUNDED_TAIL preserves mixed-batch row-end agreement between ragged-trim and plain BatchKVCache layers past _MAX_TAIL."""
    max_tail = 8
    plain_idx = z3.Int("plain_idx")
    plain_t0, plain_t1 = z3.Ints("plain_t0 plain_t1")
    aff_end0, aff_end1 = z3.Ints("aff_end0 aff_end1")
    depth = z3.Int("depth")
    acc0, acc1 = z3.Ints("acc0 acc1")

    base_premises = [
        plain_idx >= 0,
        plain_t0 >= 0,
        plain_t1 >= 0,
        plain_t0 <= plain_idx,
        plain_t1 <= plain_idx,
        aff_end0 == plain_idx - plain_t0,
        aff_end1 == plain_idx - plain_t1,
        depth >= 1,
        acc0 >= 0,
        acc0 <= depth,
        acc1 >= 0,
        acc1 <= depth,
    ]

    def build_violation(unbounded_tail: bool):
        # Verify block appends (depth + 1) tokens to both layers, then rolls back.
        aff_end0_next = aff_end0 + acc0 + 1
        aff_end1_next = aff_end1 + acc1 + 1

        max_acc = z3_max(acc0, acc1)
        trim = depth - max_acc
        rp0 = max_acc - acc0
        rp1 = max_acc - acc1

        plain_idx_after_trim = plain_idx + (depth + 1) - trim
        raw_t0 = plain_t0 + rp0
        raw_t1 = plain_t1 + rp1
        eager_realign = z3.And(
            z3_max(raw_t0, raw_t1) > max_tail,
            z3.BoolVal(False) if unbounded_tail else z3.BoolVal(True),
        )
        common = z3_min(raw_t0, raw_t1)
        plain_end0_next = z3.If(
            eager_realign,
            plain_idx_after_trim,
            (plain_idx_after_trim - common) - (raw_t0 - common),
        )
        plain_end1_next = z3.If(
            eager_realign,
            plain_idx_after_trim,
            (plain_idx_after_trim - common) - (raw_t1 - common),
        )
        return z3.Or(
            plain_end0_next != aff_end0_next,
            plain_end1_next != aff_end1_next,
        )

    assert_proven_invariant(
        name="INV-SPEC-16",
        premises=base_premises,
        violation=build_violation(unbounded_tail=True),
        mutated_violation=build_violation(unbounded_tail=False),
    )


def test_inv_spec_17_mistral_large5_gdp_state_history_rollback():
    """INV-SPEC-17: Depth-d GDP state_history rollback selects keep = len(history) - 1 - trim == accepted in bounds and stays in lockstep with KV cache offsets."""
    depth = z3.Int("depth")
    accepted = z3.Int("accepted")
    offset_before = z3.Int("offset_before")

    block_size = depth + 1
    trim = depth - accepted

    base_premises = [
        depth >= 1,
        depth <= 8,
        accepted >= 0,
        accepted < depth,
        offset_before >= 0,
    ]

    def build_violation(subtract_one: bool):
        history_len = block_size
        keep = (history_len - 1 - trim) if subtract_one else (history_len - trim)
        kv_offset_after = (offset_before + block_size) - trim
        gdp_pos_after = offset_before + keep + 1
        return z3.Or(
            keep < 0,
            keep >= history_len,
            keep != accepted,
            gdp_pos_after != kv_offset_after,
        )

    assert_proven_invariant(
        name="INV-SPEC-17",
        premises=base_premises,
        violation=build_violation(subtract_one=True),
        mutated_violation=build_violation(subtract_one=False),
    )
