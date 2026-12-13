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
    """INV-SPEC-01: RotatingKVCache undo log chains only when armed + decode-consistent, else resets/clears."""
    steps = z3.Int("steps")
    old_steps = z3.Int("old_steps")
    snap_old = z3.Int("snap_old")
    snap_cur = z3.Int("snap_cur")
    armed = z3.Bool("armed")
    dc_armed = z3.Bool("dc_armed")
    existing_present = z3.Bool("existing_present")
    existing_dc = z3.Bool("existing_dc")

    base_premises = [
        steps >= 0,
        old_steps >= 0,
        snap_old >= 0,
        snap_cur >= snap_old,
        z3.Implies(existing_present, old_steps >= 1),
        z3.Implies(
            z3.Not(existing_present), z3.And(old_steps == 0, z3.Not(existing_dc))
        ),
    ]

    decode_consistent = z3.Or(steps == 1, dc_armed)

    def build_violation(require_armed_in_chain: bool, clear_when_disarmed: bool):
        chained = z3.And(
            decode_consistent,
            armed if require_armed_in_chain else z3.BoolVal(True),
            existing_present,
            existing_dc,
        )
        fresh = z3.And(z3.Not(chained), armed, steps >= 1)

        undo_next = z3.If(
            chained,
            z3.BoolVal(True),
            z3.If(
                fresh,
                z3.BoolVal(True),
                z3.BoolVal(False) if clear_when_disarmed else existing_present,
            ),
        )
        buf_steps_next = z3.If(
            chained,
            old_steps + steps,
            z3.If(
                fresh,
                steps,
                0 if clear_when_disarmed else old_steps,
            ),
        )
        snap_next = z3.If(chained, snap_old, z3.If(fresh, snap_cur, -1))
        dc_next = z3.If(
            chained,
            z3.BoolVal(True),
            z3.If(fresh, decode_consistent, z3.BoolVal(False)),
        )

        return z3.Or(
            # Disarmed update must never retain or create _mtp_undo.
            z3.And(z3.Not(armed), undo_next),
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
            require_armed_in_chain=True, clear_when_disarmed=True
        ),
        mutated_violation=build_violation(
            require_armed_in_chain=False, clear_when_disarmed=True
        ),
    )


def test_inv_spec_02_rotating_kv_trim_replay_conservation():
    """INV-SPEC-02: RotatingKVCache.trim(n) replays the accepted prefix from the undo snapshot and conserves offset.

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

    base_premises = [
        snap_offset >= 0,
        window >= max_steps,
        snap_idx >= 0,
        snap_idx < window,
        keys_len >= 1,
        keys_len <= max_steps,
        # The staged verify update appended keys_len positions to the snapshot.
        offset_before == snap_offset + keys_len,
        n >= 0,
    ]

    def build_violation(guard_negative_k: bool):
        k = keys_len - n
        over_trim = z3.And(guard_negative_k, k < 0)
        # A decode-consistent verify replays k single-token updates; otherwise
        # one k-token concat update. Both must advance the offset by k.
        replayed = z3.If(
            decode_consistent,
            z3.Sum([z3.If(i < k, 1, 0) for i in range(max_steps)]),
            k,
        )
        offset_after = z3.If(over_trim, offset_before, snap_offset + replayed)
        ret = z3.If(over_trim, 0, n)
        idx_replayed = (snap_idx + replayed) % window
        idx_concat = (snap_idx + k) % window

        return z3.Or(
            # Over-trim must leave the cache untouched and report no trim.
            z3.And(over_trim, offset_after != offset_before),
            z3.And(over_trim, ret != 0),
            # A successful trim conserves the offset: before - returned.
            z3.And(z3.Not(over_trim), offset_after != offset_before - ret),
            # Replay never moves behind the snapshot and returns a bounded count.
            offset_after < snap_offset,
            ret < 0,
            ret > n,
            # Replay covers exactly the accepted prefix.
            z3.And(z3.Not(over_trim), offset_after != snap_offset + k),
            # Single-step and concat replay must land on the same ring index.
            z3.And(z3.Not(over_trim), idx_replayed != idx_concat),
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
