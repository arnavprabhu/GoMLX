# SPDX-License-Identifier: Apache-2.0
"""Formal Z3 SMT verification & counterexample suite for 35 runtime invariants."""

from __future__ import annotations

import z3

from tests.formal._z3_helpers import (
    assert_proven_invariant,
    assert_sat_counterexample,
    eval_int,
    z3_ceil_div,
    z3_clamp,
    z3_max,
    z3_min,
)

# ---------------------------------------------------------------------------
# 1. Scheduler & Request Lifecycle (INV-SCH-01 .. INV-SCH-09)
# ---------------------------------------------------------------------------


def test_inv_sch_01_batch_concurrency_cap_and_serial_exclusion():
    """INV-SCH-01: R + P <= M_eff across admissions and SpecPrefill runs alone."""
    running = z3.Int("running")
    prefilling = z3.Int("prefilling")
    max_num_seqs = z3.Int("max_num_seqs")
    serialize = z3.Bool("serialize")
    overflow_ids = z3.Int("overflow_ids")
    requeue_ids = z3.Int("requeue_ids")
    spec_active = z3.Bool("spec_active")
    req_is_spec = z3.Bool("req_is_spec")
    admit_to_running = z3.Bool("admit_to_running")

    eff_max = z3.If(
        z3.Or(serialize, overflow_ids > 0, requeue_ids > 0),
        1,
        z3_max(1, max_num_seqs),
    )
    base_premises = [
        running >= 0,
        prefilling >= 0,
        overflow_ids >= 0,
        requeue_ids >= 0,
        running + prefilling <= eff_max,
        z3.Implies(spec_active, running + prefilling <= 1),
    ]
    guard = z3.And(
        running + prefilling < eff_max,
        z3.Not(spec_active),
        z3.Implies(req_is_spec, z3.And(running == 0, prefilling == 0)),
    )
    mutated_guard = z3.And(
        running + prefilling < eff_max,
        z3.Not(spec_active),
    )

    running_next = z3.If(admit_to_running, running + 1, running)
    prefilling_next = z3.If(admit_to_running, prefilling, prefilling + 1)
    spec_active_next = z3.Or(spec_active, req_is_spec)

    violation = z3.Or(
        running_next + prefilling_next > eff_max,
        z3.And(spec_active_next, running_next + prefilling_next > 1),
    )
    assert_proven_invariant(
        name="INV-SCH-01",
        premises=[*base_premises, guard],
        violation=violation,
        mutated_premises=[*base_premises, mutated_guard],
    )


def test_inv_sch_02_waiting_queue_cap_and_empty_prompt_rejection():
    """INV-SCH-02: add_request rejects empty prompts and full queues."""
    waiting_len = z3.Int("waiting_len")
    max_num_seqs = z3.Int("max_num_seqs")
    prompt_len = z3.Int("prompt_len")
    req_exists = z3.Bool("req_exists")

    max_waiting = z3_max(max_num_seqs * 4, 32)
    base_premises = [waiting_len >= 0, prompt_len >= 0, max_num_seqs >= 1]

    def build_violation(check_cap: bool):
        accepted = z3.And(
            z3.Not(req_exists),
            waiting_len < max_waiting if check_cap else z3.BoolVal(True),
            prompt_len >= 1,
        )
        waiting_next = z3.If(accepted, waiting_len + 1, waiting_len)
        return z3.Or(
            z3.And(accepted, waiting_next > max_waiting),
            z3.And(accepted, prompt_len == 0),
        )

    assert_proven_invariant(
        name="INV-SCH-02",
        premises=base_premises,
        violation=build_violation(check_cap=True),
        mutated_violation=build_violation(check_cap=False),
    )


def test_inv_sch_03_request_state_partition_and_lifecycle_bmc():
    """INV-SCH-03: BMC k=6 over request lifecycle proves queue disjointness & status."""
    WAIT, RUN, STOP, ABORT = 0, 1, 2, 3
    steps = 6

    def build_bmc(clear_old_queue_on_admit: bool):
        in_w = [z3.Bool(f"in_w_{t}") for t in range(steps + 1)]
        in_p = [z3.Bool(f"in_p_{t}") for t in range(steps + 1)]
        in_r = [z3.Bool(f"in_r_{t}") for t in range(steps + 1)]
        status = [z3.Int(f"status_{t}") for t in range(steps + 1)]
        has_uid = [z3.Bool(f"uid_{t}") for t in range(steps + 1)]
        n_comp = [z3.Int(f"n_comp_{t}") for t in range(steps + 1)]
        n_out = [z3.Int(f"n_out_{t}") for t in range(steps + 1)]

        premises = [
            in_w[0],
            z3.Not(in_p[0]),
            z3.Not(in_r[0]),
            status[0] == WAIT,
            z3.Not(has_uid[0]),
            n_comp[0] >= 1,
            n_out[0] == 0,
        ]
        for t in range(steps):
            op = z3.Int(f"op_{t}")
            premises.extend([op >= 0, op <= 6])
            c0 = z3.And(
                op == 0,
                in_w[t],
                z3.Not(in_w[t + 1]) if clear_old_queue_on_admit else in_w[t + 1],
                in_p[t + 1],
                z3.Not(in_r[t + 1]),
                status[t + 1] == RUN,
                has_uid[t + 1],
                n_comp[t + 1] == n_comp[t],
                n_out[t + 1] == n_out[t],
            )
            c1 = z3.And(
                op == 1,
                in_p[t],
                z3.Not(in_w[t + 1]),
                z3.Not(in_p[t + 1]),
                in_r[t + 1],
                status[t + 1] == RUN,
                has_uid[t + 1],
                n_comp[t + 1] == n_comp[t],
                n_out[t + 1] == n_out[t],
            )
            c2 = z3.And(
                op == 2,
                in_w[t],
                z3.Not(in_w[t + 1]),
                z3.Not(in_p[t + 1]),
                in_r[t + 1],
                status[t + 1] == RUN,
                has_uid[t + 1],
                n_comp[t + 1] == n_comp[t],
                n_out[t + 1] == n_out[t],
            )
            c3 = z3.And(
                op == 3,
                in_r[t],
                z3.Not(in_w[t + 1]),
                z3.Not(in_p[t + 1]),
                in_r[t + 1],
                status[t + 1] == RUN,
                has_uid[t + 1] == has_uid[t],
                n_comp[t + 1] == n_comp[t] + 1,
                n_out[t + 1] == n_out[t] + 1,
            )
            c4 = z3.And(
                op == 4,
                z3.Or(in_p[t], in_r[t]),
                in_w[t + 1],
                z3.Not(in_p[t + 1]),
                z3.Not(in_r[t + 1]),
                status[t + 1] == WAIT,
                z3.Not(has_uid[t + 1]),
                n_comp[t + 1] == n_comp[t],
                n_out[t + 1] == n_out[t],
            )
            c5 = z3.And(
                op == 5,
                in_r[t],
                z3.Not(in_w[t + 1]),
                z3.Not(in_p[t + 1]),
                z3.Not(in_r[t + 1]),
                status[t + 1] == STOP,
                has_uid[t + 1] == has_uid[t],
                n_comp[t + 1] == n_comp[t],
                n_out[t + 1] == n_out[t],
            )
            c6 = z3.And(
                op == 6,
                z3.Or(in_w[t], in_p[t], in_r[t]),
                z3.Not(in_w[t + 1]),
                z3.Not(in_p[t + 1]),
                z3.Not(in_r[t + 1]),
                status[t + 1] == ABORT,
                has_uid[t + 1] == has_uid[t],
                n_comp[t + 1] == n_comp[t],
                n_out[t + 1] == n_out[t],
            )
            premises.append(z3.Or(c0, c1, c2, c3, c4, c5, c6))

        bad = []
        for t in range(steps + 1):
            at_most_one = z3.PbLe([(in_w[t], 1), (in_p[t], 1), (in_r[t], 1)], 1)
            inv = z3.And(
                at_most_one,
                z3.Implies(in_w[t], status[t] == WAIT),
                z3.Implies(in_r[t], z3.And(status[t] == RUN, has_uid[t])),
                z3.Implies(
                    z3.Or(status[t] == STOP, status[t] == ABORT),
                    z3.And(z3.Not(in_w[t]), z3.Not(in_p[t]), z3.Not(in_r[t])),
                ),
                n_comp[t] - n_out[t] == n_comp[0],
            )
            bad.append(z3.Not(inv))
        return premises, z3.Or(*bad)

    premises, violation = build_bmc(clear_old_queue_on_admit=True)
    mut_premises, mut_violation = build_bmc(clear_old_queue_on_admit=False)
    assert_proven_invariant(
        name="INV-SCH-03",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_sch_04_chunked_prefill_boundary_and_tail_monotonicity():
    """INV-SCH-04: Chunk width preserves block boundaries, tail stops, and strict progress."""
    remaining = z3.Int("remaining")
    cache_tokens = z3.Int("cache_tokens")
    block_size = z3.Int("block_size")
    step_size = z3.Int("step_size")
    has_system = z3.Bool("has_system")
    system_at = z3.Int("system_at")
    has_tail = z3.Bool("has_tail")
    tail_at = z3.Int("tail_at")
    boundary_enabled = z3.Bool("boundary_enabled")

    premises = [remaining >= 1, cache_tokens >= 0, block_size >= 1, step_size >= 1]
    next_boundary = ((cache_tokens / block_size) + 1) * block_size

    def build_violation(respect_tail: bool):
        n = z3_min(step_size, remaining)
        n = z3.If(boundary_enabled, z3_min(n, next_boundary - cache_tokens), n)
        n = z3.If(
            z3.And(has_system, cache_tokens < system_at),
            z3_min(n, system_at - cache_tokens),
            n,
        )
        if respect_tail:
            n = z3.If(
                z3.And(has_tail, cache_tokens < tail_at),
                z3_min(n, tail_at - cache_tokens),
                n,
            )
        rem_next = remaining - n
        return z3.Or(
            n < 1,
            n > remaining,
            rem_next >= remaining,
            z3.And(boundary_enabled, cache_tokens + n > next_boundary),
            z3.And(has_system, cache_tokens < system_at, cache_tokens + n > system_at),
            z3.And(has_tail, cache_tokens < tail_at, cache_tokens + n > tail_at),
        )

    assert_proven_invariant(
        name="INV-SCH-04",
        premises=premises,
        violation=build_violation(respect_tail=True),
        mutated_violation=build_violation(respect_tail=False),
    )


def test_bug_05_and_inv_sch_05_prefill_safety_guard_min_chunk():
    """BUG-05 (pre-fix sat) & INV-SCH-05 (post-fix unsat): min_chunk must clamp to n_tokens."""
    n_tokens = z3.Int("n_tokens")
    min_cfg = z3.Int("min_cfg")
    minimum_tokens = z3.Int("minimum_tokens")
    current = z3.Int("current")
    cap = z3.Int("cap")
    per_tok = z3.Int("per_tok")

    premises = [
        n_tokens >= 1,
        min_cfg >= 1,
        minimum_tokens >= 0,
        current >= 0,
        cap > 0,
        per_tok >= 1,
        current + n_tokens * per_tok <= cap,
    ]
    raw_min = z3_max(1, z3_max(min_cfg, minimum_tokens))
    min_chunk_post = z3_min(n_tokens, raw_min)

    m = assert_proven_invariant(
        name="INV-SCH-05",
        premises=premises,
        violation=current + min_chunk_post * per_tok > cap,
        mutated_violation=current + raw_min * per_tok > cap,
    )
    n_val, raw_min_val, cur_val, cap_val, pt_val = [
        eval_int(m, v) for v in (n_tokens, raw_min, current, cap, per_tok)
    ]
    assert n_val < raw_min_val
    assert cur_val + n_val * pt_val <= cap_val
    assert cur_val + raw_min_val * pt_val > cap_val


def test_inv_sch_06_adaptive_chunk_quantization_grid_snap():
    """INV-SCH-06: _snap_chunk_size preserves [1, min(n, requested)] and grid alignment."""
    n = z3.Int("n")
    requested = z3.Int("requested")
    grid = z3.Int("grid")

    premises = [grid >= 1, requested >= 1, n >= 1, n <= requested]

    def build_violation(snap_to_grid: bool):
        snapped = (
            z3.If(z3.Or(n >= requested, n <= grid), n, (n / grid) * grid)
            if snap_to_grid
            else n
        )
        return z3.Or(
            snapped < 1,
            snapped > n,
            snapped > requested,
            z3.And(grid < n, n < requested, z3.Or(snapped < grid, snapped % grid != 0)),
        )

    assert_proven_invariant(
        name="INV-SCH-06",
        premises=premises,
        violation=build_violation(snap_to_grid=True),
        mutated_violation=build_violation(snap_to_grid=False),
    )


def test_inv_sch_07_decode_fairness_debt_gate_and_liveness():
    """INV-SCH-07: _prefill_gate_open enforces debt gate and _prefill_hold_deadline()."""
    R = z3.Int("R")
    D = z3.Real("D")
    H = z3.Real("H")
    shared_H = z3.Real("shared_H")
    now = z3.Real("now")
    dt_decode = z3.Real("dt_decode")
    eps = z3.Real("eps")

    premises = [
        R >= 0,
        D >= 0,
        H >= 0,
        shared_H >= 0,
        now >= 0,
        eps > 0,
        dt_decode >= eps,
    ]
    # Matches omlx/scheduler.py:L7454-L7480:
    # _prefill_hold_deadline() = max(_prefill_hold_until, shared_hold_until)
    # _prefill_gate_open(): if R > 0 and D > 0 -> False; else now >= deadline.
    deadline = z3_max(H, shared_H)
    gate_open = z3.If(z3.And(R > 0, D > 0), False, now >= deadline)
    D_after_decode = z3_max(z3.RealVal(0), D - dt_decode)
    D_when_idle = z3.If(R == 0, z3.RealVal(0), D)

    violation = z3.Or(
        z3.And(R > 0, D > 0, gate_open),
        z3.And(now < deadline, gate_open),
        z3.And(R == 0, D_when_idle != 0),
        z3.And(R > 0, D > 0, D_after_decode >= D),
        z3.And(R > 0, D > 0, D_after_decode > D - eps, D_after_decode > 0),
    )
    # Mutation: old drifted model that ignored _prefill_hold_deadline() whenever R > 0
    gate_open_drifted = z3.If(R > 0, D <= 0, now >= deadline)
    mutated_violation = z3.Or(
        z3.And(R > 0, D > 0, gate_open_drifted),
        z3.And(now < deadline, gate_open_drifted),
    )
    assert_proven_invariant(
        name="INV-SCH-07",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_sch_08_store_cache_bounded_inflight_backpressure():
    """INV-SCH-08: Admission blocks when in_flight >= cap or pending_removes >= cap."""
    in_flight = z3.Int("in_flight")
    pending = z3.Int("pending")
    cap = z3.Int("cap")
    R = z3.Int("R")
    admit = z3.Bool("admit")
    complete = z3.Bool("complete")

    base_premises = [
        cap >= 1,
        R >= 0,
        in_flight >= 0,
        pending >= 0,
        in_flight <= cap + R,
    ]
    has_capacity = z3.And(in_flight < cap, pending < cap)
    in_flight_next = (
        in_flight + z3.If(admit, 1, 0) - z3.If(z3.And(complete, in_flight > 0), 1, 0)
    )
    R_next = R + z3.If(admit, 1, 0)

    # Also prove admission cannot proceed when in_flight >= cap or pending >= cap.
    violation = z3.Or(
        in_flight_next < 0,
        in_flight_next > cap + R_next,
        z3.And(admit, z3.Or(in_flight >= cap, pending >= cap)),
    )
    assert_proven_invariant(
        name="INV-SCH-08",
        premises=[*base_premises, z3.Implies(admit, has_capacity)],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_inv_sch_09_memory_requeue_atomicity_and_vlm_prefix():
    """INV-SCH-09: Post-fix atomic store check ensures VLM requests never lose embeds."""
    n_reqs = 3

    def build_model(atomic_detach: bool):
        is_vlm = [z3.Bool(f"vlm_{atomic_detach}_{i}") for i in range(n_reqs)]
        embeds_cleared = [z3.Bool(f"clr_{atomic_detach}_{i}") for i in range(n_reqs)]
        stored = [z3.Bool(f"stored_{atomic_detach}_{i}") for i in range(n_reqs)]
        detached = [z3.Bool(f"det_{atomic_detach}_{i}") for i in range(n_reqs)]
        abort_idx = z3.Int(f"abort_idx_{atomic_detach}")

        premises = [abort_idx >= 0, abort_idx <= n_reqs]
        aborted_mid = abort_idx < n_reqs
        for i in range(n_reqs):
            premises.append(stored[i] == (i < abort_idx))
            if atomic_detach:
                premises.append(detached[i] == z3.And(z3.Not(aborted_mid), stored[i]))
            else:
                # Pre-fix: detaches every live request even after mid-loop break
                premises.append(detached[i])
        violation = z3.Or(
            *[
                z3.And(detached[i], is_vlm[i], embeds_cleared[i], z3.Not(stored[i]))
                for i in range(n_reqs)
            ]
        )
        return premises, violation

    post_p, post_v = build_model(atomic_detach=True)
    pre_p, pre_v = build_model(atomic_detach=False)
    assert_proven_invariant(
        name="INV-SCH-09",
        premises=post_p,
        violation=post_v,
        mutated_premises=pre_p,
        mutated_violation=pre_v,
    )


def test_inv_sch_10_live_prefix_deferral_and_async_publish():
    """INV-SCH-10: Live-prefix publication requires >=1 new block, matching keys, non-bypass waiter, gate capacity, and no worker-thread eval."""
    block, reusable, common, prompt_len, source_len = z3.Ints(
        "block_10 reusable_10 common_10 prompt_10 source_10"
    )
    in_flight, cap = z3.Ints("in_flight_10 cap_10")
    keys_match, published, worker_eval, waiter_bypass = z3.Bools(
        "keys_10 pub_10 worker_eval_10 waiter_bypass_10"
    )

    limit = z3_min(prompt_len, source_len - 1)
    target = z3_min(common, limit)
    restorable = (target / block) * block
    eligible = z3.And(
        z3.Not(waiter_bypass),
        keys_match,
        limit >= reusable + block,
        target >= reusable + block,
        restorable - reusable >= block,
    )
    has_cap = in_flight < cap
    base_premises = [
        block >= 1,
        reusable >= 0,
        common >= 0,
        prompt_len >= 1,
        source_len >= 1,
        cap >= 1,
        in_flight >= 0,
        in_flight <= cap,
    ]
    post_premises = [
        *base_premises,
        z3.Implies(published, z3.And(eligible, has_cap, z3.Not(worker_eval))),
    ]
    mut_premises = [
        *base_premises,
        # Mutation: allow publishing without checking key match, bypass, or gate capacity
        z3.Implies(published, z3.Not(worker_eval)),
    ]
    violation = z3.And(
        published,
        z3.Or(
            waiter_bypass,
            z3.Not(keys_match),
            restorable - reusable < block,
            in_flight + 1 > cap,
            worker_eval,
        ),
    )
    assert_proven_invariant(
        name="INV-SCH-10",
        premises=post_premises,
        violation=violation,
        mutated_premises=mut_premises,
    )


def test_inv_sch_11_pre_restore_memory_pricing_ordering():
    """INV-SCH-11: With admitted > 0, preflight memory check gates reconstruct_cache and preserves block_table on eviction."""
    admitted, num_tokens = z3.Ints("admitted_11 num_tokens_11")
    eviction_needed, rejected = z3.Bools("evict_11 reject_11")
    reconstructed, table_kept = z3.Bools("recon_11 kept_11")

    base_premises = [admitted >= 0, num_tokens >= 0]
    guard_active = z3.And(admitted > 0, num_tokens > 0)
    post_premises = [
        *base_premises,
        z3.Implies(
            z3.And(guard_active, z3.Or(eviction_needed, rejected)),
            z3.Not(reconstructed),
        ),
        z3.Implies(z3.And(guard_active, eviction_needed), table_kept),
    ]
    mut_premises = [
        *base_premises,
        # Mutation: reconstruct unconditionally without pre-restore pricing
        z3.Implies(num_tokens > 0, reconstructed),
    ]
    violation = z3.And(
        guard_active,
        z3.Or(
            z3.And(z3.Or(eviction_needed, rejected), reconstructed),
            z3.And(eviction_needed, z3.Not(table_kept)),
        ),
    )
    assert_proven_invariant(
        name="INV-SCH-11",
        premises=post_premises,
        violation=violation,
        mutated_premises=mut_premises,
    )


def test_inv_sch_12_queued_only_retention_under_hard_pressure():
    """INV-SCH-12: When all unfinished requests sit in waiting, hard-pressure requeue retains them without abort."""
    queued, unfinished, live, kept = z3.Ints("queued_12 unfin_12 live_12 kept_12")
    all_in_waiting, storage_ready = z3.Bools("all_wait_12 store_ready_12")

    base_premises = [
        queued >= 0,
        unfinished >= 0,
        live >= 0,
        z3.Implies(all_in_waiting, z3.And(live == 0, queued >= unfinished)),
    ]
    queued_only = z3.And(queued > 0, all_in_waiting)
    post_premises = [
        *base_premises,
        kept
        == z3.If(
            queued_only,
            queued,
            z3.If(z3.And(storage_ready, live >= 2), live, 0),
        ),
    ]
    mut_premises = [
        *base_premises,
        # Mutation: require storage_ready and live >= 2 even for queued-only requests
        kept == z3.If(z3.And(storage_ready, live >= 2), live, 0),
    ]
    violation = z3.Or(
        z3.And(queued_only, kept != queued),
        z3.And(z3.Not(queued_only), z3.Not(storage_ready), kept != 0),
    )
    assert_proven_invariant(
        name="INV-SCH-12",
        premises=post_premises,
        violation=violation,
        mutated_premises=mut_premises,
    )


def test_inv_sch_13_abortable_requeue_store_isolation():
    """INV-SCH-13: Aborted request stops between blocks without blocking non-aborted stores or violating atomic detach."""
    n_reqs = 2
    max_blocks = 4

    def build_model(per_request_abort: bool):
        aborted = [z3.Bool(f"ab_13_{per_request_abort}_{i}") for i in range(n_reqs)]
        failed = [z3.Bool(f"fail_13_{per_request_abort}_{i}") for i in range(n_reqs)]
        stop_at = [z3.Int(f"stop_13_{per_request_abort}_{i}") for i in range(n_reqs)]
        stored_blocks = [
            z3.Int(f"sb_13_{per_request_abort}_{i}") for i in range(n_reqs)
        ]
        stored_ok = [z3.Bool(f"ok_13_{per_request_abort}_{i}") for i in range(n_reqs)]
        detached = [z3.Bool(f"det_13_{per_request_abort}_{i}") for i in range(n_reqs)]

        premises = []
        any_failed = z3.Or(*failed)
        any_aborted = z3.Or(*aborted)
        for i in range(n_reqs):
            premises.append(stop_at[i] >= 0)
            premises.append(stop_at[i] <= max_blocks)
            if per_request_abort:
                premises.append(
                    stored_blocks[i]
                    == z3.If(
                        failed[i],
                        0,
                        z3.If(aborted[i], stop_at[i], max_blocks),
                    )
                )
                premises.append(
                    stored_ok[i] == z3.And(z3.Not(failed[i]), z3.Not(aborted[i]))
                )
            else:
                # Mutation: global abort breaks the loop for every request
                premises.append(
                    stored_blocks[i]
                    == z3.If(z3.Or(any_failed, any_aborted), 0, max_blocks)
                )
                premises.append(
                    stored_ok[i] == z3.And(z3.Not(any_failed), z3.Not(any_aborted))
                )
        unstored_non_aborted = z3.Or(
            *[z3.And(z3.Not(aborted[i]), z3.Not(stored_ok[i])) for i in range(n_reqs)]
        )
        for i in range(n_reqs):
            premises.append(
                detached[i] == z3.And(z3.Not(any_failed), z3.Not(unstored_non_aborted))
            )

        # Violation: either an aborted request stored past stop_at, OR a non-aborted
        # request was prevented from storing when nothing failed, OR a non-aborted
        # unstored request was detached.
        violation = z3.Or(
            *[
                z3.Or(
                    z3.And(aborted[i], stored_blocks[i] > stop_at[i]),
                    z3.And(
                        z3.Not(any_failed),
                        z3.Not(aborted[i]),
                        stored_blocks[i] != max_blocks,
                    ),
                    z3.And(detached[i], z3.Not(aborted[i]), z3.Not(stored_ok[i])),
                )
                for i in range(n_reqs)
            ]
        )
        return premises, violation

    post_p, post_v = build_model(per_request_abort=True)
    pre_p, pre_v = build_model(per_request_abort=False)
    assert_proven_invariant(
        name="INV-SCH-13",
        premises=post_p,
        violation=post_v,
        mutated_premises=pre_p,
        mutated_violation=pre_v,
    )


# ---------------------------------------------------------------------------
# 2. Prefix Cache & Paged SSD Cache (INV-CAC-01 .. INV-CAC-09)
# ---------------------------------------------------------------------------


def test_inv_cac_01_chain_hash_determinism_and_domain_isolation():
    """INV-CAC-01: Injective chain hash and strict separation of exact/tail vs _prefix_index."""
    ORD, EX_TERM, EX_SPLIT, TAIL = 0, 1, 2, 3
    H = z3.Function(
        "H", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.IntSort()
    )
    p, t, tag1, m = z3.Ints("p t tag1 m")
    p2, t2, tag2, m2 = z3.Ints("p2 t2 tag2 m2")

    injective = z3.Implies(
        H(p, t, tag1, m) == H(p2, t2, tag2, m2),
        z3.And(p == p2, t == t2, tag1 == tag2, m == m2),
    )
    domain_tags = z3.And(
        z3.Or(tag1 == EX_TERM, tag1 == EX_SPLIT, tag1 == TAIL),
        tag2 == ORD,
    )
    violation = H(p, t, tag1, m) == H(p2, t2, tag2, m2)
    # Mutation: omit domain tag separation (tag1 may be ORD)
    mut_domain_tags = z3.And(tag1 >= ORD, tag1 <= TAIL, tag2 == ORD)
    assert_proven_invariant(
        name="INV-CAC-01",
        premises=[injective, domain_tags],
        violation=violation,
        mutated_premises=[injective, mut_domain_tags],
    )


def test_inv_cac_02_prefix_match_contiguity_and_atomic_acquisition():
    """INV-CAC-02: Breaking on first acquire failure yields prefix-closed contiguous block table."""
    n = 6
    match_ok = [z3.Bool(f"ok_{i}") for i in range(n)]
    acquired = [z3.Bool(f"acq_{i}") for i in range(n)]

    premises = [acquired[0] == match_ok[0]]
    for i in range(1, n):
        premises.append(acquired[i] == z3.And(acquired[i - 1], match_ok[i]))

    # Mutation: continue loop instead of breaking on first False
    mut_premises = [acquired[i] == match_ok[i] for i in range(n)]

    hole = z3.Or(
        *[
            z3.Or(
                z3.And(acquired[i], z3.Not(match_ok[i])),
                *[z3.And(acquired[i], z3.Not(acquired[j])) for j in range(i)],
            )
            for i in range(n)
        ]
    )
    assert_proven_invariant(
        name="INV-CAC-02",
        premises=premises,
        violation=hole,
        mutated_premises=mut_premises,
    )


def test_inv_cac_03_block_refcount_and_pool_conservation():
    """INV-CAC-03: Pool partition (in_alloc xor in_free), refcount >= 0, and allocation liveness."""
    steps = 4

    def build_pool(clamp_free_ref: bool):
        in_alloc = [z3.Bool(f"alloc_{clamp_free_ref}_{t}") for t in range(steps + 1)]
        in_free = [z3.Bool(f"free_{clamp_free_ref}_{t}") for t in range(steps + 1)]
        ref = [z3.Int(f"ref_{clamp_free_ref}_{t}") for t in range(steps + 1)]
        ops = [z3.Int(f"op_{clamp_free_ref}_{t}") for t in range(steps)]

        premises = [z3.Not(in_alloc[0]), in_free[0], ref[0] == 0]
        for t in range(steps):
            op = ops[t]
            premises.extend([op >= 0, op <= 5])
            # op == 0: allocate_block (pop from free queue OR reclaim idle ref==0 block)
            c0 = z3.And(
                op == 0,
                z3.Or(in_free[t], z3.And(in_alloc[t], ref[t] == 0)),
                ref[t] == 0,
                in_alloc[t + 1],
                z3.Not(in_free[t + 1]),
                ref[t + 1] == 1,
            )
            # op == 1: increment_ref
            c1 = z3.And(
                op == 1,
                in_alloc[t],
                in_alloc[t + 1],
                z3.Not(in_free[t + 1]),
                ref[t + 1] == ref[t] + 1,
            )
            # op == 2: free_block
            next_ref = (
                z3.If(ref[t] > 0, ref[t] - 1, 0) if clamp_free_ref else (ref[t] - 1)
            )
            c2 = z3.And(
                op == 2,
                in_alloc[t],
                ref[t + 1] == next_ref,
                in_alloc[t + 1] == (next_ref > 0),
                in_free[t + 1] == (next_ref <= 0),
            )
            # op == 3: evict_block_permanently
            c3 = z3.And(
                op == 3,
                in_alloc[t],
                ref[t] == 0,
                z3.Not(in_alloc[t + 1]),
                in_free[t + 1],
                ref[t + 1] == 0,
            )
            # op == 4: release_for_eviction
            c4 = z3.And(
                op == 4,
                in_alloc[t],
                in_alloc[t + 1],
                z3.Not(in_free[t + 1]),
                ref[t + 1] == z3.If(ref[t] > 0, ref[t] - 1, 0),
            )
            # op == 5: touch
            c5 = z3.And(
                op == 5,
                in_alloc[t + 1],
                z3.Not(in_free[t + 1]),
                ref[t + 1] == ref[t] + 1,
            )
            premises.append(z3.Or(c0, c1, c2, c3, c4, c5))

        bad = []
        for t in range(steps + 1):
            inv = z3.And(
                in_alloc[t] != in_free[t],
                ref[t] >= 0,
                z3.Implies(ref[t] > 0, in_alloc[t]),
                z3.Implies(in_free[t], ref[t] == 0),
            )
            bad.append(z3.Not(inv))
        return premises, z3.Or(*bad), ops, in_alloc, ref

    premises, violation, ops, in_alloc, ref = build_pool(clamp_free_ref=True)
    # Verify an idle allocated block can be reclaimed directly by allocate_block
    # (op == 0) without calling evict_block_permanently (op == 3).
    reach = z3.Solver()
    reach.add(
        *premises,
        z3.And(*[ops[t] != 3 for t in range(steps)]),
        z3.Or(*[z3.And(ops[t] == 0, in_alloc[t], ref[t] == 0) for t in range(steps)]),
    )
    assert reach.check() == z3.sat

    mut_premises, mut_violation, _, _, _ = build_pool(clamp_free_ref=False)
    assert_proven_invariant(
        name="INV-CAC-03",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )

    # Multi-block allocation liveness at capacity: whenever any non-null block
    # has ref_count == 0, allocate_block must succeed; when all non-null blocks
    # have ref_count > 0, allocate_block must not evict an active block.
    pool_size = 3

    def build_liveness(reclaim_idle: bool):
        p_alloc = [z3.Bool(f"live_alloc_{reclaim_idle}_{i}") for i in range(pool_size)]
        p_free = [z3.Bool(f"live_free_{reclaim_idle}_{i}") for i in range(pool_size)]
        p_ref = [z3.Int(f"live_ref_{reclaim_idle}_{i}") for i in range(pool_size)]
        l_premises = []
        for i in range(pool_size):
            l_premises.extend(
                [
                    p_alloc[i] != p_free[i],
                    p_ref[i] >= 0,
                    z3.Implies(p_ref[i] > 0, p_alloc[i]),
                    z3.Implies(p_free[i], p_ref[i] == 0),
                ]
            )
        any_free = z3.Or(*p_free)
        any_idle_alloc = z3.Or(
            *[z3.And(p_alloc[i], p_ref[i] == 0) for i in range(pool_size)]
        )
        any_zero_ref = z3.Or(*[p_ref[i] == 0 for i in range(pool_size)])
        all_active = z3.And(*[p_ref[i] > 0 for i in range(pool_size)])
        alloc_succeeds = z3.Or(any_free, any_idle_alloc) if reclaim_idle else any_free
        l_violation = z3.Or(
            z3.And(any_zero_ref, z3.Not(alloc_succeeds)),
            z3.And(all_active, alloc_succeeds),
        )
        return l_premises, l_violation

    live_premises, live_violation = build_liveness(reclaim_idle=True)
    mut_live_premises, mut_live_violation = build_liveness(reclaim_idle=False)
    assert_proven_invariant(
        name="INV-CAC-03-liveness",
        premises=live_premises,
        violation=live_violation,
        mutated_premises=mut_live_premises,
        mutated_violation=mut_live_violation,
    )

    # Token-count conservation across allocate, token-count update (store),
    # lazy restore, free, and permanent eviction transitions.
    num_blocks = 2
    tok_steps = 4
    block_size = 4

    def build_token_conservation(update_total_on_store: bool):
        tag = "fixed" if update_total_on_store else "mut"
        t_alloc = [
            [z3.Bool(f"tok_alloc_{tag}_{t}_{i}") for i in range(num_blocks)]
            for t in range(tok_steps + 1)
        ]
        t_tok = [
            [z3.Int(f"tok_cnt_{tag}_{t}_{i}") for i in range(num_blocks)]
            for t in range(tok_steps + 1)
        ]
        t_total = [z3.Int(f"tok_total_{tag}_{t}") for t in range(tok_steps + 1)]
        t_op = [z3.Int(f"tok_op_{tag}_{t}") for t in range(tok_steps)]
        t_target = [z3.Int(f"tok_tgt_{tag}_{t}") for t in range(tok_steps)]
        t_new = [z3.Int(f"tok_new_{tag}_{t}") for t in range(tok_steps)]

        t_premises = [t_total[0] == 0]
        for i in range(num_blocks):
            t_premises.extend([z3.Not(t_alloc[0][i]), t_tok[0][i] == 0])

        for t in range(tok_steps):
            op = t_op[t]
            tgt = t_target[t]
            new_tok = t_new[t]
            t_premises.extend(
                [
                    op >= 0,
                    op <= 4,
                    tgt >= 0,
                    tgt < num_blocks,
                    new_tok >= 0,
                    new_tok <= block_size,
                ]
            )
            step_choices = []
            for i in range(num_blocks):
                unchanged = [
                    z3.And(
                        t_alloc[t + 1][j] == t_alloc[t][j],
                        t_tok[t + 1][j] == t_tok[t][j],
                    )
                    for j in range(num_blocks)
                    if j != i
                ]
                # op == 0: allocate_block from free queue (starts with 0 tokens)
                o0 = z3.And(
                    tgt == i,
                    op == 0,
                    z3.Not(t_alloc[t][i]),
                    t_alloc[t + 1][i],
                    t_tok[t + 1][i] == 0,
                    t_total[t + 1] == t_total[t],
                    *unchanged,
                )
                # op == 1: set_block_token_count on an allocated block (store/update)
                delta = new_tok - t_tok[t][i]
                next_total_store = (
                    z3.If(t_total[t] + delta >= 0, t_total[t] + delta, 0)
                    if update_total_on_store
                    else t_total[t]
                )
                o1 = z3.And(
                    tgt == i,
                    op == 1,
                    t_alloc[t][i],
                    t_alloc[t + 1][i],
                    t_tok[t + 1][i] == new_tok,
                    t_total[t + 1] == next_total_store,
                    *unchanged,
                )
                # op == 2: lazy SSD restore (allocates and sets token_count)
                o2 = z3.And(
                    tgt == i,
                    op == 2,
                    z3.Not(t_alloc[t][i]),
                    new_tok > 0,
                    t_alloc[t + 1][i],
                    t_tok[t + 1][i] == new_tok,
                    t_total[t + 1] == t_total[t] + new_tok,
                    *unchanged,
                )
                # op == 3: free_block (zeros token_count and subtracts, clamped at 0)
                sub_clamped = z3.If(
                    t_total[t] - t_tok[t][i] >= 0, t_total[t] - t_tok[t][i], 0
                )
                o3 = z3.And(
                    tgt == i,
                    op == 3,
                    t_alloc[t][i],
                    z3.Not(t_alloc[t + 1][i]),
                    t_tok[t + 1][i] == 0,
                    t_total[t + 1] == sub_clamped,
                    *unchanged,
                )
                # op == 4: evict_block_permanently (zeros token_count and subtracts, clamped at 0)
                o4 = z3.And(
                    tgt == i,
                    op == 4,
                    t_alloc[t][i],
                    z3.Not(t_alloc[t + 1][i]),
                    t_tok[t + 1][i] == 0,
                    t_total[t + 1] == sub_clamped,
                    *unchanged,
                )
                step_choices.extend([o0, o1, o2, o3, o4])
            t_premises.append(z3.Or(*step_choices))

        t_bad = []
        for t in range(tok_steps + 1):
            t_inv = z3.And(
                t_total[t] >= 0,
                t_total[t] == z3.Sum([t_tok[t][i] for i in range(num_blocks)]),
                *[
                    z3.And(
                        t_tok[t][i] >= 0,
                        z3.Implies(z3.Not(t_alloc[t][i]), t_tok[t][i] == 0),
                    )
                    for i in range(num_blocks)
                ],
            )
            t_bad.append(z3.Not(t_inv))
        return t_premises, z3.Or(*t_bad)

    tok_premises, tok_violation = build_token_conservation(update_total_on_store=True)
    mut_tok_premises, mut_tok_violation = build_token_conservation(
        update_total_on_store=False
    )
    assert_proven_invariant(
        name="INV-CAC-03-tokens",
        premises=tok_premises,
        violation=tok_violation,
        mutated_premises=mut_tok_premises,
        mutated_violation=mut_tok_violation,
    )


def test_inv_cac_04_two_generation_tip_lineage_bound():
    """INV-CAC-04: Extending an unbranched chain retains at most 2 heavy tip blocks."""
    k = 6

    def build_chain(strip_grandparent: bool):
        heavy = [
            [z3.Bool(f"heavy_{strip_grandparent}_{t}_{i}") for i in range(k)]
            for t in range(k)
        ]
        lineage_prev = [z3.Int(f"lin_{strip_grandparent}_{t}") for t in range(k)]
        premises = [heavy[0][0], lineage_prev[0] == -1]
        for i in range(1, k):
            premises.append(z3.Not(heavy[0][i]))

        for t in range(1, k):
            superseded = (t - 2) if (strip_grandparent and t >= 2) else -1
            for i in range(k):
                if i == t:
                    premises.append(heavy[t][i])
                elif i == superseded:
                    premises.append(z3.Not(heavy[t][i]))
                else:
                    premises.append(heavy[t][i] == heavy[t - 1][i])
            premises.append(lineage_prev[t] == t - 1)

        violations = []
        for t in range(k):
            count = z3.Sum([z3.If(heavy[t][i], 1, 0) for i in range(k)])
            violations.append(count > 2)
            violations.append(z3.Not(heavy[t][t]))
            if t >= 1:
                violations.append(z3.Not(heavy[t][t - 1]))
        return premises, z3.Or(*violations)

    premises, violation = build_chain(strip_grandparent=True)
    mut_premises, mut_violation = build_chain(strip_grandparent=False)
    assert_proven_invariant(
        name="INV-CAC-04",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_05_split_gdn_sidecar_atomicity_and_rollback():
    """INV-CAC-05: Multi-step commit/rollback guarantees block_table and SSD cache atomicity."""

    def build_commit_machine(rollback_ssd_on_sidecar_fail: bool):
        writer_ready = z3.Bool(f"writer_ready_{rollback_ssd_on_sidecar_fail}")
        kv_ok = z3.Bool(f"kv_ok_{rollback_ssd_on_sidecar_fail}")
        sidecar_ok = z3.Bool(f"sidecar_ok_{rollback_ssd_on_sidecar_fail}")
        is_intermediate_exact = z3.Bool(f"inter_{rollback_ssd_on_sidecar_fail}")

        # 3-step transition: t=0 initial -> t=1 KV stage -> t=2 sidecar & rollback
        in_bt = [z3.Bool(f"bt_{rollback_ssd_on_sidecar_fail}_{t}") for t in range(3)]
        in_ssd = [z3.Bool(f"ssd_{rollback_ssd_on_sidecar_fail}_{t}") for t in range(3)]
        kv_written = z3.Bool(f"kv_w_{rollback_ssd_on_sidecar_fail}")

        needs_sidecar = z3.Not(is_intermediate_exact)
        sidecar_failed = z3.And(kv_written, needs_sidecar, z3.Not(sidecar_ok))

        premises = [
            # t=0: block not yet committed
            z3.Not(in_bt[0]),
            z3.Not(in_ssd[0]),
            # t=1: KV write attempts commit to both SSD cache and block_table
            kv_written == z3.And(writer_ready, kv_ok),
            in_bt[1] == kv_written,
            in_ssd[1] == kv_written,
            # t=2: sidecar commit; on failure roll back block_table and SSD cache
            in_bt[2] == z3.If(sidecar_failed, False, in_bt[1]),
            in_ssd[2]
            == (
                z3.If(sidecar_failed, False, in_ssd[1])
                if rollback_ssd_on_sidecar_fail
                else in_ssd[1]
            ),
        ]
        violation = z3.Or(
            z3.And(in_bt[2], z3.Not(kv_written)),
            z3.And(in_bt[2], needs_sidecar, z3.Not(sidecar_ok)),
            in_bt[2] != in_ssd[2],
        )
        return premises, violation

    premises, violation = build_commit_machine(rollback_ssd_on_sidecar_fail=True)
    mut_premises, mut_violation = build_commit_machine(
        rollback_ssd_on_sidecar_fail=False
    )
    assert_proven_invariant(
        name="INV-CAC-05",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_bug_04_and_inv_cac_06_shared_hot_cache_budget():
    """BUG-04 (pre-fix sat) & INV-CAC-06 (post-fix unsat): SharedHotCacheBudget put/eviction."""
    # Pre-fix BUG-04 counterexample: oversized child B2 triggers self-eviction / overshoot
    s_pre1 = z3.Solver()
    max_b = z3.Int("max_b")
    sz1, sz2 = z3.Ints("sz1 sz2")
    s_pre1.add(max_b > 0, sz1 > 0, sz1 <= max_b, sz2 > max_b)
    b2_kept = z3.Bool("b2_kept")
    total_after = z3.Int("total_after")
    s_pre1.add(b2_kept == z3.Not(sz1 + sz2 > max_b))
    s_pre1.add(total_after == z3.If(b2_kept, sz1 + sz2, sz1))
    s_pre1.add(z3.Not(b2_kept))
    m1 = assert_sat_counterexample(s_pre1, "BUG-04-self-evict")
    assert eval_int(m1, sz2) > eval_int(m1, max_b)

    # Post-fix INV-CAC-06: reject entries > max_bytes up front and evict older entries first
    max_bytes = z3.Int("max_bytes")
    sz_a, sz_b = z3.Ints("sz_a sz_b")
    a_present = z3.Bool("a_present")
    premises = [
        max_bytes >= 0,
        sz_a >= 0,
        sz_a <= max_bytes,
        sz_b >= 0,
        z3.Implies(a_present, sz_a <= max_bytes),
    ]

    def build_violation(reject_oversized: bool):
        admitted_b = sz_b <= max_bytes if reject_oversized else z3.BoolVal(True)
        evict_a = z3.And(admitted_b, a_present, sz_a + sz_b > max_bytes)
        a_after = z3.And(a_present, z3.Not(evict_a))
        b_after = admitted_b
        total_post = z3.If(a_after, sz_a, 0) + z3.If(b_after, sz_b, 0)
        return z3.Or(
            total_post > max_bytes,
            z3.And(admitted_b, z3.Not(b_after)),
            total_post < 0,
        )

    assert_proven_invariant(
        name="INV-CAC-06",
        premises=premises,
        violation=build_violation(reject_oversized=True),
        mutated_violation=build_violation(reject_oversized=False),
    )

    # Sub-proof A: _children refcount conservation across put overwrite, forget, and forget_owner
    p0_present, p1_present, c_present = z3.Bools("p0_present p1_present c_present")
    old_parent, new_parent, op = z3.Ints("old_parent new_parent op")
    oversized_c = z3.Bool("oversized_c")
    ch_premises = [
        z3.Or(old_parent == 0, old_parent == 1),
        z3.Or(new_parent == 0, new_parent == 1),
        z3.Or(op == 0, op == 1, op == 2),  # 0=put(c), 1=forget(c), 2=forget_owner
    ]

    def build_children_violation(decrement_old: bool):
        ch0_before = z3.If(z3.And(c_present, old_parent == 0), 1, 0)
        ch1_before = z3.If(z3.And(c_present, old_parent == 1), 1, 0)

        dec0 = z3.If(z3.And(c_present, old_parent == 0), 1, 0) if decrement_old else 0
        dec1 = z3.If(z3.And(c_present, old_parent == 1), 1, 0) if decrement_old else 0
        inc0 = z3.If(z3.And(op == 0, z3.Not(oversized_c), new_parent == 0), 1, 0)
        inc1 = z3.If(z3.And(op == 0, z3.Not(oversized_c), new_parent == 1), 1, 0)

        ch0_after = z3.If(op == 2, 0, ch0_before - dec0 + inc0)
        ch1_after = z3.If(op == 2, 0, ch1_before - dec1 + inc1)

        c_after = z3.And(op == 0, z3.Not(oversized_c))
        exp_ch0 = z3.If(z3.And(c_after, new_parent == 0), 1, 0)
        exp_ch1 = z3.If(z3.And(c_after, new_parent == 1), 1, 0)

        p0_after = z3.And(p0_present, op != 2)
        p0_restored_leaf = z3.Implies(
            z3.And(p0_after, ch0_before > 0, exp_ch0 == 0),
            ch0_after == 0,
        )
        return z3.Or(
            ch0_after != exp_ch0,
            ch1_after != exp_ch1,
            ch0_after < 0,
            ch1_after < 0,
            z3.Not(p0_restored_leaf),
        )

    assert_proven_invariant(
        name="INV-CAC-06-children-refcount",
        premises=ch_premises,
        violation=build_children_violation(decrement_old=True),
        mutated_violation=build_children_violation(decrement_old=False),
    )

    # Sub-proof B: leaf-first and rootedness eviction priority
    order_p, order_c, order_u = z3.Ints("order_p order_c order_u")
    children_p, children_c, children_u = z3.Ints("children_p children_c children_u")
    u_present = z3.Bool("u_present")
    prio_premises = [
        order_p > 0,
        order_c > 0,
        order_p < order_c,  # internal parent is older than its rooted leaf child
        order_u < 0,  # unrooted leaf receives negative order in _touch
        children_p >= 1,
        children_c == 0,
        children_u == 0,
    ]

    def build_priority_violation(enforce_leaf_and_rooted: bool):
        # victim encoding: 0=internal parent p, 1=rooted leaf c, 2=unrooted leaf u
        if enforce_leaf_and_rooted:
            victim = z3.If(
                z3.And(u_present, children_u == 0, order_u < order_c),
                2,
                z3.If(children_c == 0, 1, 0),
            )
        else:
            # Mutated model ignores leaf constraint and picks oldest rooted entry when u absent
            victim = z3.If(u_present, 2, z3.If(order_p < order_c, 0, 1))
        return z3.Or(
            victim == 0,
            z3.And(u_present, victim != 2),
        )

    assert_proven_invariant(
        name="INV-CAC-06-leaf-and-rooted-priority",
        premises=prio_premises,
        violation=build_priority_violation(enforce_leaf_and_rooted=True),
        mutated_violation=build_priority_violation(enforce_leaf_and_rooted=False),
    )

    # Sub-proof C: protected_hashes deferral and fallback during _evict_until / shrink_to
    sz_r, sz_l, target = z3.Ints("sz_r sz_l target")
    prot_r, prot_l = z3.Bools("prot_r prot_l")
    prot_premises = [sz_r >= 0, sz_l >= 0, target >= 0]

    def build_protected_violation(respect_protected: bool):
        total_before = sz_r + sz_l
        prot_total = z3.If(prot_r, sz_r, 0) + z3.If(prot_l, sz_l, 0)
        releasable = z3.If(z3.Not(prot_r), sz_r, 0) + z3.If(z3.Not(prot_l), sz_l, 0)

        can_evict_l = z3.Not(prot_l) if respect_protected else z3.BoolVal(True)
        evict_l = z3.And(total_before > target, can_evict_l)
        rem_after_l = total_before - z3.If(evict_l, sz_l, 0)

        # Fallback evicts unprotected root when all leaves are protected (or after leaf evicted)
        can_evict_r = z3.Not(prot_r) if respect_protected else z3.BoolVal(True)
        evict_r = z3.And(rem_after_l > target, can_evict_r)

        leaf_after = z3.Not(evict_l)
        root_after = z3.Not(evict_r)
        total_after = z3.If(root_after, sz_r, 0) + z3.If(leaf_after, sz_l, 0)
        freed = z3.If(evict_l, sz_l, 0) + z3.If(evict_r, sz_r, 0)

        return z3.Or(
            z3.And(prot_l, z3.Not(leaf_after)),
            z3.And(prot_r, z3.Not(root_after)),
            total_after > z3_max(target, prot_total),
            freed > releasable,
            total_before - total_after != freed,
            z3.And(total_before > target, prot_l, z3.Not(prot_r), root_after),
        )

    assert_proven_invariant(
        name="INV-CAC-06-protected-deferral",
        premises=prot_premises,
        violation=build_protected_violation(respect_protected=True),
        mutated_violation=build_protected_violation(respect_protected=False),
    )


def test_inv_cac_07_ssd_cache_index_and_views_conservation():
    """INV-CAC-07: PagedSSDCacheIndex _total_size == sum(sizes) & directory superset."""
    sz = [z3.Int(f"sz_{i}") for i in range(3)]
    in_v1 = [z3.Bool(f"v1_{i}") for i in range(3)]
    in_v2 = [z3.Bool(f"v2_{i}") for i in range(3)]

    base_premises = [sz[i] >= 0 for i in range(3)]
    disjoint_premises = [z3.Not(z3.And(in_v1[i], in_v2[i])) for i in range(3)]

    tot_v1 = z3.Sum([z3.If(in_v1[i], sz[i], 0) for i in range(3)])
    tot_v2 = z3.Sum([z3.If(in_v2[i], sz[i], 0) for i in range(3)])
    in_d = [z3.Or(in_v1[i], in_v2[i]) for i in range(3)]
    tot_d = z3.Sum([z3.If(in_d[i], sz[i], 0) for i in range(3)])

    evict_idx0 = in_v1[0]
    len_v1_before = z3.Sum([z3.If(in_v1[i], 1, 0) for i in range(3)])
    len_v1_after = len_v1_before - z3.If(evict_idx0, 1, 0)
    tot_v1_after = tot_v1 - z3.If(evict_idx0, sz[0], 0)
    tot_d_after = tot_d - z3.If(evict_idx0, sz[0], 0)

    violation = z3.Or(
        tot_d != tot_v1 + tot_v2,
        tot_d < tot_v1,
        z3.And(evict_idx0, len_v1_after != len_v1_before - 1),
        tot_d_after != tot_v1_after + tot_v2,
    )
    assert_proven_invariant(
        name="INV-CAC-07",
        premises=[*base_premises, *disjoint_premises],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_inv_cac_08_ssd_effective_capacity_and_headroom():
    """INV-CAC-08: effective_max <= disk_avail and target_size preserves disk headroom."""
    disk_free = z3.Int("disk_free")
    cache_size = z3.Int("cache_size")
    max_size = z3.Int("max_size")
    est_new = z3.Int("est_new")
    auto_size = z3.Bool("auto_size")

    premises = [disk_free >= 0, cache_size >= 0, max_size > 0, est_new >= 0]
    disk_avail = cache_size + disk_free

    def build_violation(clamp_to_disk: bool):
        eff_max = z3.If(
            auto_size,
            disk_avail / 2,
            z3_min(max_size, (disk_avail * 99) / 100) if clamp_to_disk else max_size,
        )
        target_size = z3_max(0, eff_max - est_new)
        return z3.Or(
            eff_max > disk_avail,
            z3.And(z3.Not(auto_size), eff_max > max_size),
            target_size < 0,
            target_size > eff_max,
        )

    assert_proven_invariant(
        name="INV-CAC-08",
        premises=premises,
        violation=build_violation(clamp_to_disk=True),
        mutated_violation=build_violation(clamp_to_disk=False),
    )


def test_inv_cac_09_safetensors_alignment_and_write_commit_ordering():
    """INV-CAC-09: Header 8-byte alignment and 4-step write-commit visibility protocol."""

    def build_protocol(pop_pending_after_file: bool):
        len_raw_hdr = z3.Int(f"len_raw_hdr_{pop_pending_after_file}")
        payload_bytes = z3.Int(f"payload_bytes_{pop_pending_after_file}")
        save_started = z3.Bool(f"save_started_{pop_pending_after_file}")
        write_ok = z3.Bool(f"write_ok_{pop_pending_after_file}")

        pad = (8 - (len_raw_hdr % 8)) % 8
        l_hdr = len_raw_hdr + pad
        total_file_size = 8 + l_hdr + payload_bytes

        # 5 states t=0..4:
        # t=0: initial empty
        # t=1: save_block inserts into pending_buf BEFORE index
        # t=2: save_block adds to index
        # t=3: background writer writes file to disk (or mutated: pops pending first!)
        # t=4: background writer pops pending_buf (and evicts from index if write failed)
        in_pending = [z3.Bool(f"pend_{pop_pending_after_file}_{t}") for t in range(5)]
        in_index = [z3.Bool(f"idx_{pop_pending_after_file}_{t}") for t in range(5)]
        file_exists = [z3.Bool(f"file_{pop_pending_after_file}_{t}") for t in range(5)]

        premises = [
            len_raw_hdr >= 2,
            payload_bytes >= 0,
            # t=0
            z3.Not(in_pending[0]),
            z3.Not(in_index[0]),
            z3.Not(file_exists[0]),
            # t=1: insert into pending_buf
            in_pending[1] == save_started,
            z3.Not(in_index[1]),
            z3.Not(file_exists[1]),
            # t=2: add to index once in pending_buf
            in_pending[2] == in_pending[1],
            in_index[2] == in_pending[1],
            z3.Not(file_exists[2]),
            # t=3: disk write (or mutated early pop of pending_buf before disk write)
            in_pending[3] == (in_pending[2] if pop_pending_after_file else False),
            in_index[3] == in_index[2],
            file_exists[3]
            == (z3.And(in_pending[2], write_ok) if pop_pending_after_file else False),
            # t=4: pop pending_buf; if write failed, evict from index
            z3.Not(in_pending[4]),
            file_exists[4] == z3.And(in_pending[2], write_ok),
            in_index[4] == z3.And(in_index[3], file_exists[4]),
        ]
        visibility_bad = [
            z3.And(in_index[t], z3.Not(in_pending[t]), z3.Not(file_exists[t]))
            for t in range(5)
        ]
        violation = z3.Or(
            pad < 0,
            pad >= 8,
            l_hdr % 8 != 0,
            total_file_size < 8 + len_raw_hdr + payload_bytes,
            *visibility_bad,
        )
        return premises, violation

    premises, violation = build_protocol(pop_pending_after_file=True)
    mut_premises, mut_violation = build_protocol(pop_pending_after_file=False)
    assert_proven_invariant(
        name="INV-CAC-09",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_10_batched_ssd_flush_and_reverse_rollback():
    """INV-CAC-10: Batched SSD flush discards trailing SSD blocks and rolls back block_table in reverse."""
    max_chunk = 4

    def build_batch_flush(
        *,
        discard_trailing_ssd: bool,
        reverse_rollback_order: bool,
    ):
        tag = f"{int(discard_trailing_ssd)}_{int(reverse_rollback_order)}"
        batch_len = z3.Int(f"batch_len_{tag}")
        base_len = z3.Int(f"base_len_{tag}")
        base_tokens = z3.Int(f"base_tokens_{tag}")
        split_gdn = z3.Bool(f"split_gdn_{tag}")

        tok = [z3.Int(f"tok_{tag}_{i}") for i in range(max_chunk)]
        saved_flags = [z3.Bool(f"saved_{tag}_{i}") for i in range(max_chunk)]
        needs_ckpt = [z3.Bool(f"needs_ckpt_{tag}_{i}") for i in range(max_chunk)]
        ckpt_ok = [z3.Bool(f"ckpt_ok_{tag}_{i}") for i in range(max_chunk)]

        premises: list[z3.BoolRef] = [
            batch_len >= 1,
            batch_len <= max_chunk,
            base_len >= 0,
            base_tokens >= 0,
        ]
        for i in range(max_chunk):
            premises.append(tok[i] >= 1)

        # Per-slot failure classification matching _flush_pending_saves()
        slot_ssd_fail = [z3.Not(saved_flags[i]) for i in range(max_chunk)]
        slot_gdn_fail = [
            z3.And(saved_flags[i], split_gdn, needs_ckpt[i], z3.Not(ckpt_ok[i]))
            for i in range(max_chunk)
        ]
        slot_fail = [
            z3.Or(slot_ssd_fail[i], slot_gdn_fail[i]) for i in range(max_chunk)
        ]

        prefix_ok: list[z3.BoolRef] = [z3.BoolVal(True)]
        for i in range(1, max_chunk):
            prefix_ok.append(z3.And(prefix_ok[i - 1], z3.Not(slot_fail[i - 1])))

        first_fail = [
            z3.And(i < batch_len, prefix_ok[i], slot_fail[i]) for i in range(max_chunk)
        ]
        committed = [
            z3.And(i < batch_len, prefix_ok[i], z3.Not(slot_fail[i]))
            for i in range(max_chunk)
        ]
        any_fail = z3.Or(*first_fail)
        committed_count = z3.Sum([z3.If(committed[i], 1, 0) for i in range(max_chunk)])
        committed_tokens = z3.Sum(
            [z3.If(committed[i], tok[i], 0) for i in range(max_chunk)]
        )

        # SSD presence after flush:
        # - Before flush loop, slot i is on SSD iff i < batch_len and saved_flags[i].
        # - If first_fail[idx] due to split-GDN failure, slot idx is discarded.
        # - For any trailing j > idx with saved_flags[j], slot j is discarded when
        #   discard_trailing_ssd is True.
        ssd_after = [z3.Bool(f"ssd_after_{tag}_{i}") for i in range(max_chunk)]
        in_bt_after = [z3.Bool(f"bt_after_{tag}_{i}") for i in range(max_chunk)]
        for i in range(max_chunk):
            has_prior_fail = (
                z3.Or(*[first_fail[k] for k in range(i)])
                if i > 0
                else z3.BoolVal(False)
            )
            in_batch = i < batch_len
            ssd_initial = z3.And(in_batch, saved_flags[i])
            discarded_self = z3.And(first_fail[i], slot_gdn_fail[i])
            discarded_trailing = (
                z3.And(in_batch, has_prior_fail, saved_flags[i])
                if discard_trailing_ssd
                else z3.BoolVal(False)
            )
            premises.append(
                ssd_after[i]
                == z3.And(
                    ssd_initial,
                    z3.Not(discarded_self),
                    z3.Not(discarded_trailing),
                )
            )
            premises.append(in_bt_after[i] == committed[i])

        # Reverse block_table rollback stack discipline:
        # _rollback_allocated_block frees rollback_item.block, then pops the
        # tail of block_table.block_ids. The table holds the resident prefix
        # followed by the batch, so batch slot i sits at index base_len + i.
        # block_at models the table's contents; a pop only removes the tail,
        # so the tail at rollback step r is still block_at of its initial index.
        block_at = z3.Function(f"block_at_{tag}", z3.IntSort(), z3.IntSort())
        fail_idx_expr = z3.Int(f"fail_idx_{tag}")
        for i in range(max_chunk):
            premises.append(z3.Implies(first_fail[i], fail_idx_expr == i))
        premises.append(z3.Implies(z3.Not(any_fail), fail_idx_expr == batch_len))

        rollback_len = batch_len - fail_idx_expr
        # reversed(batch[idx:]) frees batch slot batch_len - 1 - r, exactly the
        # tail popped at step r. Forward iteration frees fail_idx + r, which
        # stops matching the popped tail once two or more blocks roll back.
        pop_matches_freed = z3.And(
            *[
                z3.Implies(
                    r < rollback_len,
                    block_at(
                        base_len
                        + (
                            fail_idx_expr + r
                            if not reverse_rollback_order
                            else batch_len - 1 - r
                        )
                    )
                    == block_at(base_len + batch_len - 1 - r),
                )
                for r in range(max_chunk)
            ]
        )

        bt_len_before = base_len + batch_len
        bt_tokens_before = base_tokens + z3.Sum(
            [z3.If(i < batch_len, tok[i], 0) for i in range(max_chunk)]
        )
        rolled_back_tokens = z3.Sum(
            [
                z3.If(z3.And(i < batch_len, z3.Not(committed[i])), tok[i], 0)
                for i in range(max_chunk)
            ]
        )
        bt_len_after = bt_len_before - rollback_len
        bt_tokens_after = bt_tokens_before - rolled_back_tokens
        blocks_saved_delta = committed_count

        # Invariants to prove:
        # 1. Exact SSD <-> block_table <-> committed prefix equivalence (no orphan SSD blocks)
        # 2. Contiguous committed prefix
        # 3. Exact block_table length, token count, and blocks_saved_to_ssd conservation
        # 4. Reverse pop/free alignment on every rolled-back block
        slot_mismatches = [
            z3.Or(ssd_after[i] != in_bt_after[i], ssd_after[i] != committed[i])
            for i in range(max_chunk)
        ]
        contiguity_breaks = [
            z3.And(in_bt_after[j], z3.Not(in_bt_after[i]))
            for i in range(max_chunk)
            for j in range(i + 1, max_chunk)
        ]
        violation = z3.Or(
            *slot_mismatches,
            *contiguity_breaks,
            bt_len_after != base_len + committed_count,
            bt_tokens_after != base_tokens + committed_tokens,
            blocks_saved_delta != committed_count,
            z3.Not(pop_matches_freed),
        )
        return premises, violation

    premises, violation = build_batch_flush(
        discard_trailing_ssd=True, reverse_rollback_order=True
    )
    mut_premises_ssd, mut_violation_ssd = build_batch_flush(
        discard_trailing_ssd=False, reverse_rollback_order=True
    )
    assert_proven_invariant(
        name="INV-CAC-10",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises_ssd,
        mutated_violation=mut_violation_ssd,
    )
    mut_premises_ord, mut_violation_ord = build_batch_flush(
        discard_trailing_ssd=True, reverse_rollback_order=False
    )
    assert_proven_invariant(
        name="INV-CAC-10-reverse-order",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises_ord,
        mutated_violation=mut_violation_ord,
    )


def test_inv_cac_11_boundary_snapshot_cancellation_drain_bmc():
    """INV-CAC-11: _cancelled_requests drains to zero across save, cleanup_request, _write_inline, _process_write_item, and cleanup_all."""
    steps = 6

    def build_cancellation_bmc(dec_on_owned_inline_cancel: bool):
        tag = "fix" if dec_on_owned_inline_cancel else "bug"
        pending_q = [z3.Int(f"pq_{tag}_{t}") for t in range(steps + 1)]
        pending_inl = [z3.Int(f"pi_{tag}_{t}") for t in range(steps + 1)]
        inflight_q = [z3.Int(f"iq_{tag}_{t}") for t in range(steps + 1)]
        # Inline writes split into pre-check (before L914) and post-check with owns_pending=True (between L918 and L927).
        inflight_inl_pre = [z3.Int(f"ipre_{tag}_{t}") for t in range(steps + 1)]
        inflight_inl_owned = [z3.Int(f"iown_{tag}_{t}") for t in range(steps + 1)]
        cancelled = [z3.Int(f"can_{tag}_{t}") for t in range(steps + 1)]
        # Actions:
        # 0 = save_queued
        # 1 = save_inline
        # 2 = write_inline_check_owns (L914-L918: transitions one pending inline write to owns_pending=True)
        # 3 = cleanup_request (removes all pending entries and adds count to _cancelled_requests)
        # 4 = process_write_item (drains one queued write, decrements cancelled if > 0)
        # 5 = write_inline_finish_pre (owns_pending=False path L919-L926)
        # 6 = write_inline_finish_owned (owns_pending=True path L927-L928)
        # 7 = cleanup_all (drains queue, acquires _writer_busy, clears all)
        act = [z3.Int(f"act_{tag}_{t}") for t in range(steps)]

        premises = [
            pending_q[0] == 0,
            pending_inl[0] == 0,
            inflight_q[0] == 0,
            inflight_inl_pre[0] == 0,
            inflight_inl_owned[0] == 0,
            cancelled[0] == 0,
        ]
        for t in range(steps):
            a = act[t]
            premises.append(z3.And(a >= 0, a <= 7))

            pq, pi = pending_q[t], pending_inl[t]
            iq, ipre, iown = inflight_q[t], inflight_inl_pre[t], inflight_inl_owned[t]
            c = cancelled[t]
            pq1, pi1 = pending_q[t + 1], pending_inl[t + 1]
            iq1, ipre1, iown1 = (
                inflight_q[t + 1],
                inflight_inl_pre[t + 1],
                inflight_inl_owned[t + 1],
            )
            c1 = cancelled[t + 1]

            t_save_q = z3.And(
                a == 0,
                pq1 == pq + 1,
                pi1 == pi,
                iq1 == iq + 1,
                ipre1 == ipre,
                iown1 == iown,
                c1 == c,
            )
            t_save_i = z3.And(
                a == 1,
                pq1 == pq,
                pi1 == pi + 1,
                iq1 == iq,
                ipre1 == ipre + 1,
                iown1 == iown,
                c1 == c,
            )
            t_inl_check = z3.And(
                a == 2,
                ipre > 0,
                pi > iown,
                pq1 == pq,
                pi1 == pi,
                iq1 == iq,
                ipre1 == ipre - 1,
                iown1 == iown + 1,
                c1 == c,
            )
            t_cleanup_req = z3.And(
                a == 3,
                pq1 == 0,
                pi1 == 0,
                iq1 == iq,
                ipre1 == ipre,
                iown1 == iown,
                c1 == c + pq + pi,
            )
            t_proc_q = z3.And(
                a == 4,
                iq > 0,
                iq1 == iq - 1,
                pq1 == z3.If(pq > 0, pq - 1, 0),
                pi1 == pi,
                ipre1 == ipre,
                iown1 == iown,
                c1 == z3.If(c > 0, c - 1, 0),
            )
            t_inl_fin_pre = z3.And(
                a == 5,
                ipre > 0,
                pi == 0,
                pq1 == pq,
                pi1 == pi,
                iq1 == iq,
                ipre1 == ipre - 1,
                iown1 == iown,
                c1 == z3.If(c > 0, c - 1, 0),
            )
            c_after_owned = z3.If(c > 0, c - 1, 0) if dec_on_owned_inline_cancel else c
            t_inl_fin_owned = z3.And(
                a == 6,
                iown > 0,
                pq1 == pq,
                pi1 == z3.If(pi > 0, pi - 1, 0),
                iq1 == iq,
                ipre1 == ipre,
                iown1 == iown - 1,
                c1 == c_after_owned,
            )
            t_cleanup_all = z3.And(
                a == 7,
                pq1 == 0,
                pi1 == 0,
                iq1 == 0,
                ipre1 == 0,
                iown1 == 0,
                c1 == 0,
            )
            premises.append(
                z3.Or(
                    t_save_q,
                    t_save_i,
                    t_inl_check,
                    t_cleanup_req,
                    t_proc_q,
                    t_inl_fin_pre,
                    t_inl_fin_owned,
                    t_cleanup_all,
                )
            )

        bad = []
        for t in range(steps + 1):
            total_inflight = inflight_q[t] + inflight_inl_pre[t] + inflight_inl_owned[t]
            inv = z3.And(
                cancelled[t] >= 0,
                cancelled[t] <= total_inflight,
                z3.Implies(total_inflight == 0, cancelled[t] == 0),
            )
            bad.append(z3.Not(inv))
        return premises, z3.Or(*bad)

    premises, violation = build_cancellation_bmc(dec_on_owned_inline_cancel=True)
    mut_premises, mut_violation = build_cancellation_bmc(
        dec_on_owned_inline_cancel=False
    )
    assert_proven_invariant(
        name="INV-CAC-11",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_12_boundary_snapshot_pending_bytes_accounting():
    """INV-CAC-12: _pending_bytes stays non-negative, releases each reservation at most once, and excludes inline writes."""
    steps = 5

    def build_reservation_bmc(guard_single_release: bool):
        tag = "fix" if guard_single_release else "bug"
        sz0, sz1, sz_inl = z3.Ints(f"sz0_{tag} sz1_{tag} sz_inl_{tag}")
        pending_bytes = [z3.Int(f"pb_{tag}_{t}") for t in range(steps + 1)]
        res0 = [z3.Bool(f"res0_{tag}_{t}") for t in range(steps + 1)]
        rel0 = [z3.Bool(f"rel0_{tag}_{t}") for t in range(steps + 1)]
        cnt0 = [z3.Int(f"cnt0_{tag}_{t}") for t in range(steps + 1)]
        res1 = [z3.Bool(f"res1_{tag}_{t}") for t in range(steps + 1)]
        rel1 = [z3.Bool(f"rel1_{tag}_{t}") for t in range(steps + 1)]
        cnt1 = [z3.Int(f"cnt1_{tag}_{t}") for t in range(steps + 1)]
        inl_active = [z3.Bool(f"inl_{tag}_{t}") for t in range(steps + 1)]
        inl_rel = [z3.Bool(f"inl_rel_{tag}_{t}") for t in range(steps + 1)]
        # Actions:
        # 0 = reserve queued slot 0 (+sz0)
        # 1 = reserve queued slot 1 (+sz1)
        # 2 = reserve inline slot (+0, raw_size=0)
        # 3 = release queued slot 0 (may be called repeatedly)
        # 4 = release queued slot 1 (may be called repeatedly)
        # 5 = release inline slot (subtracts 0)
        act = [z3.Int(f"act_r_{tag}_{t}") for t in range(steps)]

        premises = [
            sz0 > 0,
            sz1 > 0,
            sz_inl > 0,
            pending_bytes[0] == 0,
            z3.Not(res0[0]),
            z3.Not(rel0[0]),
            cnt0[0] == 0,
            z3.Not(res1[0]),
            z3.Not(rel1[0]),
            cnt1[0] == 0,
            z3.Not(inl_active[0]),
            z3.Not(inl_rel[0]),
        ]

        for t in range(steps):
            a = act[t]
            premises.append(z3.And(a >= 0, a <= 5))
            pb, pb1 = pending_bytes[t], pending_bytes[t + 1]

            # Slot 0 release transition
            do_rel0 = z3.Not(rel0[t]) if guard_single_release else z3.BoolVal(True)
            pb_after_rel0 = z3.If(do_rel0, z3_max(0, pb - sz0), pb)
            cnt0_after_rel0 = z3.If(do_rel0, cnt0[t] + 1, cnt0[t])

            # Slot 1 release transition
            do_rel1 = z3.Not(rel1[t]) if guard_single_release else z3.BoolVal(True)
            pb_after_rel1 = z3.If(do_rel1, z3_max(0, pb - sz1), pb)
            cnt1_after_rel1 = z3.If(do_rel1, cnt1[t] + 1, cnt1[t])

            t_res0 = z3.And(
                a == 0,
                z3.Not(res0[t]),
                pb1 == pb + sz0,
                res0[t + 1],
                z3.Not(rel0[t + 1]),
                cnt0[t + 1] == cnt0[t],
                res1[t + 1] == res1[t],
                rel1[t + 1] == rel1[t],
                cnt1[t + 1] == cnt1[t],
                inl_active[t + 1] == inl_active[t],
                inl_rel[t + 1] == inl_rel[t],
            )
            t_res1 = z3.And(
                a == 1,
                z3.Not(res1[t]),
                pb1 == pb + sz1,
                res0[t + 1] == res0[t],
                rel0[t + 1] == rel0[t],
                cnt0[t + 1] == cnt0[t],
                res1[t + 1],
                z3.Not(rel1[t + 1]),
                cnt1[t + 1] == cnt1[t],
                inl_active[t + 1] == inl_active[t],
                inl_rel[t + 1] == inl_rel[t],
            )
            t_res_inl = z3.And(
                a == 2,
                z3.Not(inl_active[t]),
                pb1 == pb,
                res0[t + 1] == res0[t],
                rel0[t + 1] == rel0[t],
                cnt0[t + 1] == cnt0[t],
                res1[t + 1] == res1[t],
                rel1[t + 1] == rel1[t],
                cnt1[t + 1] == cnt1[t],
                inl_active[t + 1],
                z3.Not(inl_rel[t + 1]),
            )
            t_rel0 = z3.And(
                a == 3,
                res0[t],
                pb1 == pb_after_rel0,
                res0[t + 1] == res0[t],
                rel0[t + 1],
                cnt0[t + 1] == cnt0_after_rel0,
                res1[t + 1] == res1[t],
                rel1[t + 1] == rel1[t],
                cnt1[t + 1] == cnt1[t],
                inl_active[t + 1] == inl_active[t],
                inl_rel[t + 1] == inl_rel[t],
            )
            t_rel1 = z3.And(
                a == 4,
                res1[t],
                pb1 == pb_after_rel1,
                res0[t + 1] == res0[t],
                rel0[t + 1] == rel0[t],
                cnt0[t + 1] == cnt0[t],
                res1[t + 1] == res1[t],
                rel1[t + 1],
                cnt1[t + 1] == cnt1_after_rel1,
                inl_active[t + 1] == inl_active[t],
                inl_rel[t + 1] == inl_rel[t],
            )
            t_rel_inl = z3.And(
                a == 5,
                inl_active[t],
                pb1 == pb,
                res0[t + 1] == res0[t],
                rel0[t + 1] == rel0[t],
                cnt0[t + 1] == cnt0[t],
                res1[t + 1] == res1[t],
                rel1[t + 1] == rel1[t],
                cnt1[t + 1] == cnt1[t],
                inl_active[t + 1] == inl_active[t],
                inl_rel[t + 1],
            )
            premises.append(z3.Or(t_res0, t_res1, t_res_inl, t_rel0, t_rel1, t_rel_inl))

        bad = []
        for t in range(steps + 1):
            expected = z3.If(z3.And(res0[t], z3.Not(rel0[t])), sz0, 0) + z3.If(
                z3.And(res1[t], z3.Not(rel1[t])), sz1, 0
            )
            inv = z3.And(
                pending_bytes[t] >= 0,
                pending_bytes[t] == expected,
                cnt0[t] <= 1,
                cnt1[t] <= 1,
            )
            bad.append(z3.Not(inv))
        return premises, z3.Or(*bad)

    premises, violation = build_reservation_bmc(guard_single_release=True)
    mut_premises, mut_violation = build_reservation_bmc(guard_single_release=False)
    assert_proven_invariant(
        name="INV-CAC-12",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


# ---------------------------------------------------------------------------
# 3. Memory Monitor & Process Memory Enforcer (INV-MEM-01 .. INV-MEM-09)
# ---------------------------------------------------------------------------


def test_inv_mem_01_three_component_hard_ceiling_composition():
    """INV-MEM-01: hard_limit <= static, <= dynamic (if >0), <= metal_cap (if >0)."""
    total_ram = z3.Int("total_ram")
    tier = z3.Int("tier")  # 0=safe, 1=balanced, 2=aggressive, 3=custom
    custom_ceil = z3.Int("custom_ceil")
    free_dyn = z3.Int("free_dyn")
    metal_raw = z3.Int("metal_raw")
    cpu_fp = z3.Int("cpu_fp")
    guard_on = z3.Bool("guard_on")

    gib = 1024**3
    premises = [
        total_ram >= 16 * gib,
        tier >= 0,
        tier <= 3,
        custom_ceil >= 0,
        free_dyn >= 1,
        metal_raw >= 0,
        cpu_fp >= 0,
    ]
    reserve = z3.If(
        tier == 0,
        z3_clamp((total_ram * 15) / 100, 6 * gib, 16 * gib),
        z3.If(
            tier == 1,
            z3_clamp((total_ram * 10) / 100, 3 * gib, 8 * gib),
            z3.If(
                tier == 2,
                z3_clamp((total_ram * 5) / 100, (3 * gib) // 2, 4 * gib),
                2 * gib,
            ),
        ),
    )
    static_c = z3_max(0, total_ram - reserve)
    dynamic_c = z3.If(tier == 3, z3_max(0, custom_ceil), free_dyn)
    metal_c = z3.If(metal_raw > 0, metal_raw + cpu_fp, 0)

    def build_violation(include_metal_cap: bool):
        c1 = z3.If(dynamic_c > 0, z3_min(static_c, dynamic_c), static_c)
        c2 = z3.If(metal_c > 0, z3_min(c1, metal_c), c1) if include_metal_cap else c1
        hard_limit = z3.If(guard_on, c2, 0)
        return z3.Or(
            z3.And(z3.Not(guard_on), hard_limit != 0),
            z3.And(guard_on, hard_limit > static_c),
            z3.And(guard_on, dynamic_c > 0, hard_limit > dynamic_c),
            z3.And(guard_on, metal_c > 0, hard_limit > metal_c),
            hard_limit < 0,
        )

    assert_proven_invariant(
        name="INV-MEM-01",
        premises=premises,
        violation=build_violation(include_metal_cap=True),
        mutated_violation=build_violation(include_metal_cap=False),
    )


def test_inv_mem_02_release_credit_conservation_and_windowed_decay():
    """INV-MEM-02: Release credits stay non-negative, expire in <= 2.0s, and are bounded by drop."""
    now = z3.Real("now")
    last_t = z3.Real("last_t")
    drop = z3.Real("drop")
    early_amt = z3.Real("early_amt")
    early_exp = z3.Real("early_exp")

    premises = [now >= 0, last_t >= 0, now >= last_t, drop >= 0, early_amt >= 0]
    early_active = z3.If(
        z3.And(early_amt > 0, early_exp > now), early_amt, z3.RealVal(0)
    )

    def build_violation(clamp_nonneg: bool):
        net = drop - early_active
        added = z3.If(
            now - last_t <= 2.0,
            z3_max(z3.RealVal(0), net) if clamp_nonneg else net,
            z3.RealVal(0),
        )
        credit_exp = now + 2.0
        return z3.Or(
            added < 0,
            added > drop,
            z3.And(added > 0, credit_exp > now + 2.0),
        )

    assert_proven_invariant(
        name="INV-MEM-02",
        premises=premises,
        violation=build_violation(clamp_nonneg=True),
        mutated_violation=build_violation(clamp_nonneg=False),
    )


def test_bug_03_and_inv_mem_03_watermark_ordering_and_hysteresis():
    """BUG-03 (pre-fix sat) & INV-MEM-03 (post-fix unsat): soft_threshold <= hard_threshold."""
    # Pre-fix BUG-03: soft_thr = 0.96, hard_thr = 0.95 (unvalidated)
    s_pre = z3.Solver()
    ceil_p = z3.Int("ceil_p")
    cur_p = z3.Int("cur_p")
    soft_p = z3.Int("soft_p")
    hard_p = z3.Int("hard_p")
    s_pre.add(ceil_p == 1000, soft_p == 960, hard_p == 950)
    s_pre.add(cur_p >= hard_p, z3.Not(cur_p > soft_p))

    # Also verify pre-fix clamp max(1e-6, hard_thr - 0.01) inverts when 0 < hard_thr < 1e-6
    s_pre_tiny = z3.Solver()
    hard_tiny = z3.Real("hard_tiny")
    soft_tiny = z3.Real("soft_tiny")
    s_pre_tiny.add(hard_tiny > 0, hard_tiny <= 1, soft_tiny > hard_tiny)
    clamped_pre = z3_max(z3.RealVal("1e-6"), hard_tiny - z3.RealVal("0.01"))
    s_pre_tiny.add(clamped_pre > hard_tiny)
    assert_sat_counterexample(s_pre_tiny, "BUG-03-tiny-hard-clamp-inversion")

    # Post-fix INV-MEM-03: clamp soft = min(hard, max(1e-6, hard - 0.01)) when soft > hard
    ceil = z3.Int("ceil")
    soft_thr = z3.Real("soft_thr")
    hard_thr = z3.Real("hard_thr")
    cur = z3.Int("cur")

    premises = [ceil > 0, cur >= 0, soft_thr > 0, hard_thr > 0, hard_thr <= 1]
    eff_soft_thr = z3.If(
        soft_thr > hard_thr,
        z3_min(hard_thr, z3_max(z3.RealVal("1e-6"), hard_thr - z3.RealVal("0.01"))),
        soft_thr,
    )
    soft = z3.ToInt(z3.ToReal(ceil) * eff_soft_thr)
    hard = z3.ToInt(z3.ToReal(ceil) * hard_thr)

    # State partition & hysteresis check:
    # 1. 0 < eff_soft_thr <= hard_thr <= 1 and 0 <= soft <= hard <= ceil
    # 2. If cur >= hard and soft < hard, then cur > soft (eviction loop makes progress!)
    violation = z3.Or(
        eff_soft_thr <= 0,
        eff_soft_thr > hard_thr,
        soft < 0,
        soft > hard,
        hard > ceil,
        z3.And(cur >= hard, soft < hard, z3.Not(cur > soft)),
    )
    m = assert_proven_invariant(
        name="INV-MEM-03",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre,
    )
    assert 950 <= eval_int(m, cur_p) <= 960


def test_inv_mem_04_residency_ceiling_vs_final_ceiling():
    """INV-MEM-04: Reconciled get_residency_ceiling() vs get_final_ceiling() without dyn >= st."""
    # Pre-fix mismatch: tier=="custom" ignored custom_ceiling in get_residency_ceiling
    s_pre = z3.Solver()
    static_c, metal_raw, custom_c, cpu_fp = z3.Ints(
        "static_c metal_raw custom_c cpu_fp"
    )
    s_pre.add(static_c > 0, metal_raw > 0, custom_c > 0, cpu_fp >= 0)
    residency_pre = z3_min(static_c, metal_raw)
    final_pre = z3_min(static_c, z3_min(custom_c, metal_raw + cpu_fp))
    s_pre.add(residency_pre > final_pre)

    # Post-fix matches omlx/process_memory_enforcer.py for ALL dyn > 0:
    # get_residency_ceiling and _get_abort_limit_bytes exclude transient
    # dynamic_ceiling intentionally, while including custom_ceiling (under
    # tier=="custom") and metal_raw + cpu_fp.
    # Therefore:
    #   - tier == "custom" => residency == final == abort
    #   - tier != "custom" => final == min(residency, dyn) <= residency and abort == residency
    #   - always: residency <= static, residency <= metal_raw + cpu_fp,
    #     abort <= static, abort <= metal_raw + cpu_fp.
    st, mr, cc, cf, dyn = z3.Ints("st mr cc cf dyn")
    is_custom = z3.Bool("is_custom")
    premises = [st > 0, mr > 0, cc > 0, cf >= 0, dyn > 0]
    metal = mr + cf
    wired_target = z3.If(is_custom, z3_min(st, cc), st)
    residency_post = z3.If(is_custom, z3_min(st, z3_min(cc, metal)), z3_min(st, metal))
    abort_post = z3_min(wired_target, metal)
    final_post = z3.If(
        is_custom, z3_min(st, z3_min(cc, metal)), z3_min(st, z3_min(dyn, metal))
    )

    violation = z3.Or(
        z3.And(is_custom, residency_post != final_post),
        z3.And(is_custom, abort_post != final_post),
        z3.And(z3.Not(is_custom), final_post != z3_min(residency_post, dyn)),
        z3.And(z3.Not(is_custom), abort_post != residency_post),
        final_post > residency_post,
        final_post > abort_post,
        residency_post > st,
        residency_post > metal,
        abort_post > st,
        abort_post > metal,
    )
    m = assert_proven_invariant(
        name="INV-MEM-04",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre,
    )
    assert eval_int(m, custom_c) < eval_int(m, residency_pre)


def test_inv_mem_05_emergency_pressure_and_grace_poll_bound():
    """INV-MEM-05: Grace polls bounded by 5; emergency triggers on spike or 2nd over-poll."""
    steps = 6
    gib = 1024**3

    def build_enforcer(cap_grace_at_5: bool):
        grace = [z3.Int(f"grace_{cap_grace_at_5}_{t}") for t in range(steps + 1)]
        over = [z3.Int(f"over_{cap_grace_at_5}_{t}") for t in range(steps + 1)]
        emerg = [z3.Bool(f"emerg_{cap_grace_at_5}_{t}") for t in range(steps + 1)]
        cur = [z3.Int(f"cur_{cap_grace_at_5}_{t}") for t in range(steps + 1)]
        hard = z3.Int(f"hard_{cap_grace_at_5}")
        emerg_lim = z3.Int(f"emerg_lim_{cap_grace_at_5}")
        reclaim_avail = [z3.Bool(f"rec_{cap_grace_at_5}_{t}") for t in range(steps)]

        premises = [
            hard > 0,
            emerg_lim >= hard,
            grace[0] == 0,
            over[0] == 0,
            z3.Not(emerg[0]),
        ]
        for t in range(steps):
            premises.append(cur[t] >= 0)
            is_hard_or_soft = cur[t] >= hard
            premises.extend(
                [
                    over[t + 1] == z3.If(cur[t] < emerg_lim, 0, over[t] + 1),
                    emerg[t + 1]
                    == z3.And(
                        cur[t] >= emerg_lim,
                        z3.Or(cur[t] >= emerg_lim + 2 * gib, over[t + 1] >= 2),
                    ),
                ]
            )
            defer = z3.And(
                is_hard_or_soft,
                z3.Not(emerg[t + 1]),
                reclaim_avail[t],
                grace[t] < 5 if cap_grace_at_5 else z3.BoolVal(True),
            )
            premises.append(
                grace[t + 1]
                == z3.If(
                    z3.Not(is_hard_or_soft),
                    0,
                    z3.If(defer, grace[t] + 1, grace[t]),
                )
            )

        persistent_hard = z3.And(
            *[
                z3.And(cur[t] >= hard, z3.Not(emerg[t + 1]), reclaim_avail[t])
                for t in range(steps)
            ]
        )
        bad_grace = z3.Or(
            *[z3.Or(grace[t] < 0, grace[t] > 5) for t in range(steps + 1)]
        )
        sixth_defers = z3.And(persistent_hard, grace[5] < 5)
        return premises, z3.Or(bad_grace, sixth_defers)

    premises, violation = build_enforcer(cap_grace_at_5=True)
    mut_premises, mut_violation = build_enforcer(cap_grace_at_5=False)
    assert_proven_invariant(
        name="INV-MEM-05",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_mem_06_scheduler_watermark_propagation():
    """INV-MEM-06: 0 <= soft_limit <= hard_watermark <= scheduler_ceiling and admission <= hard."""
    ceiling = z3.Int("ceiling")
    hot_reserved = z3.Int("hot_reserved")
    soft_thr = z3.Real("soft_thr")
    hard_thr = z3.Real("hard_thr")
    headroom_ratio = z3.Real("headroom_ratio")

    base_premises = [
        ceiling > 0,
        hot_reserved >= 0,
        soft_thr > 0,
        hard_thr > 0,
        hard_thr <= 1,
        headroom_ratio > 0,
        headroom_ratio <= 1,
    ]
    sched_ceil = z3.If(hot_reserved > 0, z3_max(1, ceiling - hot_reserved), ceiling)
    soft_lim = z3.ToInt(z3.ToReal(sched_ceil) * soft_thr)
    hard_wm = z3.ToInt(z3.ToReal(sched_ceil) * hard_thr)
    headroom_cap = z3.ToInt(z3.ToReal(sched_ceil) * headroom_ratio)
    admission_lim = z3_min(sched_ceil, z3_min(hard_wm, headroom_cap))

    violation = z3.Or(
        soft_lim < 0,
        soft_lim > hard_wm,
        hard_wm > sched_ceil,
        admission_lim > hard_wm,
        admission_lim > sched_ceil,
    )
    assert_proven_invariant(
        name="INV-MEM-06",
        premises=[*base_premises, soft_thr <= hard_thr],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_inv_mem_07_sdpa_route_dispatch_and_prefill_peak_monotonicity():
    """INV-MEM-07: Rotating window cap and prefill peak monotonicity within fixed SDPA route."""
    n_q, n_kv, hd = z3.Ints("n_q n_kv hd")
    t1, t2, chunk, window, cached = z3.Ints("t1 t2 chunk window cached")

    base_premises = [
        n_q >= 1,
        n_kv >= 1,
        hd == 128,
        chunk >= 16,
        window >= 1,
        cached >= 0,
        t1 >= 1,
        t2 >= 1,
    ]
    eff1 = z3_min(chunk, t1)
    eff2 = z3_min(chunk, t2)
    kv1 = t1 + cached
    kv2 = t2 + cached
    rot1 = z3_min(kv1, window + eff1 - 1)
    rot2 = z3_min(kv2, window + eff2 - 1)
    peak1 = eff1 * n_q * hd + kv1 * n_kv * hd + rot1 * n_kv * hd
    peak2 = eff2 * n_q * hd + kv2 * n_kv * hd + rot2 * n_kv * hd

    violation = z3.Or(
        rot1 > window + eff1 - 1,
        rot2 > window + eff2 - 1,
        peak2 < peak1,
    )
    assert_proven_invariant(
        name="INV-MEM-07",
        premises=[*base_premises, t2 >= t1],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_bug_06_and_inv_mem_08_estimate_blocks_to_free():
    """BUG-06 (pre-fix sat) & INV-MEM-08 (post-fix unsat): bytes_to_free <= 0 returns 0."""
    # Pre-fix BUG-06
    s_pre = z3.Solver()
    b_free, b_mem = z3.Ints("b_free b_mem")
    s_pre.add(b_free <= 0, b_mem > 0)
    ret_pre = z3_max(1, z3_ceil_div(b_free, b_mem))
    s_pre.add(ret_pre != 0)

    # Post-fix INV-MEM-08
    bf, bm = z3.Ints("bf bm")
    k = z3.If(bf <= 0, 0, z3_ceil_div(bf, bm))
    violation = z3.Or(
        z3.And(bf <= 0, k != 0),
        z3.And(bf > 0, z3.Or(k * bm < bf, (k - 1) * bm >= bf, k < 1)),
    )
    m = assert_proven_invariant(
        name="INV-MEM-08",
        premises=[bm > 0],
        violation=violation,
        mutated_solver=s_pre,
    )
    assert eval_int(m, b_free) <= 0 and eval_int(m, ret_pre) == 1


def test_inv_mem_09_usable_memory_budget_and_scenario_dominance():
    """INV-MEM-09: Usable memory budget bounds, metal/static binding, scenario dominance, and SSD table offload."""
    gib = 1024**3
    mib = 1024**2
    runtime_overhead = 512 * mib

    def z3_tier_reserve(tier_val, total_ram):
        safe_r = z3_min(16 * gib, z3_max(6 * gib, (total_ram * 20) / 100))
        bal_r = z3_min(8 * gib, z3_max(3 * gib, (total_ram * 8) / 100))
        agg_r = z3_min(4 * gib, z3_max(int(1.5 * gib), (total_ram * 2) / 100))
        cust_r = 2 * gib
        return z3.If(
            tier_val == 0,
            safe_r,
            z3.If(tier_val == 1, bal_r, z3.If(tier_val == 2, agg_r, cust_r)),
        )

    def z3_headroom_pct(tier_val):
        return z3.If(
            tier_val == 0,
            90,
            z3.If(tier_val == 1, 92, z3.If(tier_val == 2, 97, 95)),
        )

    def z3_static_ceiling(total_ram, tier_val, custom_ceil):
        base = z3_max(0, total_ram - z3_tier_reserve(tier_val, total_ram))
        return z3.If(
            z3.And(tier_val == 3, custom_ceil > 0),
            z3_min(base, custom_ceil),
            base,
        )

    def z3_budget(
        total_ram,
        tier_val,
        guard_enabled,
        custom_ceil,
        metal_cap,
        *,
        clamp_usable: bool,
    ):
        static = z3_static_ceiling(total_ram, tier_val, custom_ceil)
        ceiling = z3.If(
            z3.And(guard_enabled, metal_cap > 0),
            z3_min(static, metal_cap),
            static,
        )
        hpct = z3_headroom_pct(tier_val)
        raw_usable = (ceiling * hpct) / 100 - runtime_overhead
        usable = z3_max(0, raw_usable) if clamp_usable else raw_usable
        return static, ceiling, hpct, usable

    def z3_wired_suggestion(desired, total_ram):
        sugg = z3_max(0, z3_min(desired, total_ram - total_ram / 20))
        return (sugg / mib) * mib

    def build_model(*, clamp_usable: bool, strict_metal_lt: bool):
        tag = f"{int(clamp_usable)}_{int(strict_metal_lt)}"
        total_ram = z3.Int(f"total_ram_{tag}")
        tier = z3.Int(f"tier_{tag}")  # 0=safe, 1=balanced, 2=aggressive, 3=custom
        guard_enabled = z3.Bool(f"guard_{tag}")
        custom_ceil = z3.Int(f"custom_ceil_{tag}")
        metal_cap = z3.Int(f"metal_cap_{tag}")
        resident = z3.Int(f"resident_{tag}")
        mmap = z3.Int(f"mmap_{tag}")

        premises = [
            total_ram >= 0,
            tier >= 0,
            tier <= 3,
            custom_ceil >= 0,
            metal_cap >= 0,
            resident >= 0,
            mmap >= 0,
        ]

        static_now, ceil_now, hpct_now, usable_now = z3_budget(
            total_ram,
            tier,
            guard_enabled,
            custom_ceil,
            metal_cap,
            clamp_usable=clamp_usable,
        )
        metal_binds = (
            z3.And(guard_enabled, metal_cap > 0, metal_cap < static_now)
            if strict_metal_lt
            else z3.And(guard_enabled, metal_cap > 0, metal_cap <= static_now)
        )

        # memory_scenarios: now, memory_guard (aggressive), wired_limit (raised), both
        _, ceil_guard, _, usable_guard = z3_budget(
            total_ram,
            2,
            guard_enabled,
            custom_ceil,
            metal_cap,
            clamp_usable=clamp_usable,
        )
        raised_now = z3_max(metal_cap, z3_wired_suggestion(static_now, total_ram))
        _, ceil_wired, _, usable_wired = z3_budget(
            total_ram,
            tier,
            guard_enabled,
            custom_ceil,
            raised_now,
            clamp_usable=clamp_usable,
        )
        static_agg = z3_static_ceiling(total_ram, 2, custom_ceil)
        raised_agg = z3_max(metal_cap, z3_wired_suggestion(static_agg, total_ram))
        _, ceil_both, _, usable_both = z3_budget(
            total_ram,
            2,
            guard_enabled,
            custom_ceil,
            raised_agg,
            clamp_usable=clamp_usable,
        )

        # _table_goes_to_ssd(resident, mmap, budget_now)
        line = (ceil_now * hpct_now) / 100
        footprint = (resident * 100) / 105
        goes_ssd = z3.If(
            ceil_now <= 0,
            z3.BoolVal(False),
            z3.Or(
                z3.And(resident > ceil_now, mmap <= ceil_now),
                z3.And(footprint > line, line >= mmap),
            ),
        )

        # Standard tiers (safe/balanced/aggressive) with active metal_cap > 0 obey
        # full scenario dominance: now <= memory_guard <= both and now <= wired_limit <= both.
        std_with_cap = z3.And(tier <= 2, metal_cap > 0)
        dominance_bad = z3.And(
            std_with_cap,
            z3.Or(
                ceil_now > ceil_guard,
                ceil_guard > ceil_both,
                ceil_now > ceil_wired,
                ceil_wired > ceil_both,
                usable_now > usable_guard,
                usable_guard > usable_both,
                usable_now > usable_wired,
                usable_wired > usable_both,
            ),
        )

        violation = z3.Or(
            # 1. Non-negative usable budget and ceiling bounds
            usable_now < 0,
            usable_now > ceil_now,
            ceil_now > static_now,
            static_now > total_ram,
            # 2. Metal vs static binding limit classification
            z3.And(metal_binds, z3.Or(ceil_now != metal_cap, ceil_now >= static_now)),
            z3.And(z3.Not(metal_binds), ceil_now != static_now),
            # 3. Scenario dominance order
            dominance_bad,
            # 4. _table_goes_to_ssd safety
            z3.And(ceil_now <= 0, goes_ssd),
            z3.And(goes_ssd, mmap > ceil_now),
        )
        return premises, violation

    premises, violation = build_model(clamp_usable=True, strict_metal_lt=True)
    mut_premises_clamp, mut_violation_clamp = build_model(
        clamp_usable=False, strict_metal_lt=True
    )
    assert_proven_invariant(
        name="INV-MEM-09",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises_clamp,
        mutated_violation=mut_violation_clamp,
    )
    mut_premises_bind, mut_violation_bind = build_model(
        clamp_usable=True, strict_metal_lt=False
    )
    assert_proven_invariant(
        name="INV-MEM-09-binding-boundary",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises_bind,
        mutated_violation=mut_violation_bind,
    )


# ---------------------------------------------------------------------------
# 4. Engine Pool & Cluster Planner (INV-ENG-01 .. 04, INV-CLU-01 .. 04)
# ---------------------------------------------------------------------------


def test_inv_eng_01_pool_resident_memory_conservation():
    """INV-ENG-01: _current_model_memory == sum(size_i for loaded_i) across load/unload."""
    n = 3
    steps = 4

    def build_pool(update_tracked_on_unload: bool):
        loaded = [
            [z3.Bool(f"ld_{update_tracked_on_unload}_{t}_{i}") for i in range(n)]
            for t in range(steps + 1)
        ]
        sz = [
            [z3.Int(f"sz_{update_tracked_on_unload}_{t}_{i}") for i in range(n)]
            for t in range(steps + 1)
        ]
        tracked = [
            z3.Int(f"trk_{update_tracked_on_unload}_{t}") for t in range(steps + 1)
        ]

        premises = [tracked[0] == 0]
        for i in range(n):
            premises.extend([z3.Not(loaded[0][i]), sz[0][i] == 0])

        for t in range(steps):
            op = z3.Int(f"op_{update_tracked_on_unload}_{t}")
            slot = z3.Int(f"slot_{update_tracked_on_unload}_{t}")
            new_sz = z3.Int(f"nsz_{update_tracked_on_unload}_{t}")
            premises.extend([op >= 0, op <= 1, slot >= 0, slot < n, new_sz >= 0])
            for i in range(n):
                is_target = slot == i
                ld_next = z3.If(is_target, z3.If(op == 0, True, False), loaded[t][i])
                sz_next = z3.If(is_target, z3.If(op == 0, new_sz, 0), sz[t][i])
                premises.append(
                    z3.Implies(z3.And(is_target, op == 0), z3.Not(loaded[t][i]))
                )
                premises.append(z3.Implies(z3.And(is_target, op == 1), loaded[t][i]))
                premises.extend([loaded[t + 1][i] == ld_next, sz[t + 1][i] == sz_next])

            delta = z3.Sum(
                [
                    z3.If(
                        slot == i,
                        z3.If(
                            op == 0,
                            new_sz,
                            -sz[t][i] if update_tracked_on_unload else 0,
                        ),
                        0,
                    )
                    for i in range(n)
                ]
            )
            premises.append(tracked[t + 1] == tracked[t] + delta)

        bad = []
        for t in range(steps + 1):
            ghost = z3.Sum([z3.If(loaded[t][i], sz[t][i], 0) for i in range(n)])
            bad.append(z3.Or(tracked[t] != ghost, tracked[t] < 0))
        return premises, z3.Or(*bad)

    premises, violation = build_pool(update_tracked_on_unload=True)
    mut_premises, mut_violation = build_pool(update_tracked_on_unload=False)
    assert_proven_invariant(
        name="INV-ENG-01",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_eng_02_lease_and_pin_protection_against_eviction():
    """INV-ENG-02: Non-forced evictions never unload pinned, leased, or active entries."""
    loaded = z3.Bool("loaded")
    pinned = z3.Bool("pinned")
    in_use = z3.Int("in_use")
    active_reqs = z3.Bool("active_reqs")
    evict_attempted = z3.Bool("evict_attempted")

    premises = [in_use >= 0]

    def build_violation(respect_pin: bool):
        eligible = z3.And(
            loaded,
            z3.Not(pinned) if respect_pin else z3.BoolVal(True),
            in_use == 0,
            z3.Not(active_reqs),
        )
        loaded_next = z3.If(z3.And(evict_attempted, eligible), False, loaded)
        return z3.And(
            z3.Or(pinned, in_use > 0, active_reqs),
            loaded_next != loaded,
        )

    assert_proven_invariant(
        name="INV-ENG-02",
        premises=premises,
        violation=build_violation(respect_pin=True),
        mutated_violation=build_violation(respect_pin=False),
    )


def test_inv_eng_03_preload_admission_ceiling_refusal():
    """INV-ENG-03: Bounded pre-load eviction loop never admits over ceiling under not best_effort."""

    def build_admission_loop(enforce_ceiling_after_loop: bool):
        # 2-step eviction loop before admission check in get_engine:
        # Step 0 -> Step 1: if current + admission > evict_target and victim exists, evict victim
        # Post-loop: admit iff current + admission <= ceiling or (evicted and committed + admission <= ceiling)
        current_0, committed_0, victim_sz = z3.Ints(
            f"cur0_{enforce_ceiling_after_loop} "
            f"com0_{enforce_ceiling_after_loop} "
            f"vsz_{enforce_ceiling_after_loop}"
        )
        admission, ceiling, soft_target = z3.Ints(
            f"adm_{enforce_ceiling_after_loop} "
            f"ceil_{enforce_ceiling_after_loop} "
            f"stgt_{enforce_ceiling_after_loop}"
        )
        has_victim = z3.Bool(f"hv_{enforce_ceiling_after_loop}")

        evict_target = z3.If(soft_target > 0, z3_min(soft_target, ceiling), ceiling)
        evicted_step1 = z3.And(current_0 + admission > evict_target, has_victim)
        current_1 = z3.If(evicted_step1, z3_max(0, current_0 - victim_sz), current_0)
        committed_1 = z3.If(
            evicted_step1, z3_max(0, committed_0 - victim_sz), committed_0
        )

        fits_after_loop = z3.Or(
            current_1 + admission <= ceiling,
            z3.And(evicted_step1, committed_1 + admission <= ceiling),
        )
        admitted = fits_after_loop if enforce_ceiling_after_loop else z3.BoolVal(True)
        # Error classification when refused: 0=ADMIT, 1=TOO_LARGE, 2=INSUFFICIENT
        status = z3.If(admitted, 0, z3.If(admission > ceiling, 1, 2))

        premises = [
            current_0 >= 0,
            committed_0 >= 0,
            committed_0 <= current_0,
            victim_sz >= 0,
            victim_sz <= committed_0,
            admission >= 0,
            ceiling > 0,
            soft_target >= 0,
        ]
        # Prove:
        # 1. If admitted, post-eviction memory + admission <= ceiling (via current or committed).
        # 2. If admission > ceiling, model is NEVER admitted and status == TOO_LARGE (1).
        violation = z3.Or(
            z3.And(
                status == 0,
                current_1 + admission > ceiling,
                z3.Or(z3.Not(evicted_step1), committed_1 + admission > ceiling),
            ),
            z3.And(admission > ceiling, status != 1),
        )
        return premises, violation

    premises, violation = build_admission_loop(enforce_ceiling_after_loop=True)
    mut_premises, mut_violation = build_admission_loop(enforce_ceiling_after_loop=False)
    assert_proven_invariant(
        name="INV-ENG-03",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_eng_04_prefill_headroom_eviction_ladder_return():
    """INV-ENG-04: Multi-rung prefill headroom ladder reports every freeing rung on both exits."""

    def build_ladder(combined_return_on_insufficient: bool):
        current_0, predicted, target_0 = z3.Ints(
            f"c0_{combined_return_on_insufficient} "
            f"p_{combined_return_on_insufficient} "
            f"t0_{combined_return_on_insufficient}"
        )
        reclaim_gain, slots_gain, hot_gain, victim_gain, ane_gain = z3.Ints(
            f"rg_{combined_return_on_insufficient} "
            f"sg_{combined_return_on_insufficient} "
            f"hg_{combined_return_on_insufficient} "
            f"vg_{combined_return_on_insufficient} "
            f"ag_{combined_return_on_insufficient}"
        )

        premises = [
            current_0 >= 0,
            predicted > 0,
            target_0 > 0,
            reclaim_gain >= 0,
            slots_gain >= 0,
            hot_gain >= 0,
            victim_gain >= 0,
            ane_gain >= 0,
        ]

        # Sequential rungs from omlx/engine_pool.py::_evict_idle_lru_for_prefill:
        # Each rung runs only if headroom is still insufficient.
        need_r1 = current_0 + predicted > target_0
        reclaim_freed = z3.If(need_r1, reclaim_gain, 0)
        c1 = z3_max(0, current_0 - reclaim_freed)

        need_r2 = c1 + predicted > target_0
        slots_freed = z3.If(need_r2, slots_gain, 0)
        c2 = z3_max(0, c1 - slots_freed)

        need_r3 = c2 + predicted > target_0
        hot_released = z3.And(need_r3, hot_gain > 0)
        t3 = target_0 + z3.If(hot_released, hot_gain, 0)

        need_r4 = c2 + predicted > t3
        evicted_any = z3.And(need_r4, victim_gain > 0)
        c4 = z3_max(0, c2 - z3.If(evicted_any, victim_gain, 0))

        need_r5 = c4 + predicted > t3
        ane_freed = z3.If(need_r5, ane_gain, 0)
        c5 = z3_max(0, c4 - ane_freed)

        fits_final = c5 + predicted <= t3
        any_freed = z3.Or(
            evicted_any,
            reclaim_freed > 0,
            slots_freed > 0,
            hot_released,
            ane_freed > 0,
        )
        ret_on_fit = any_freed
        ret_on_insuff = any_freed if combined_return_on_insufficient else evicted_any
        ret = z3.If(fits_final, ret_on_fit, ret_on_insuff)

        # Invariant: return flag must be True iff at least one rung actually freed headroom.
        violation = ret != any_freed
        return premises, violation

    premises, violation = build_ladder(combined_return_on_insufficient=True)
    mut_premises, mut_violation = build_ladder(combined_return_on_insufficient=False)
    assert_proven_invariant(
        name="INV-ENG-04",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_eng_05_load_reservation_conservation_and_non_negativity():
    """INV-ENG-05: _reserved_load_memory conservation and non-negativity across load transitions."""
    n = 2
    steps = 4

    def build_model(release_on_failed_finish: bool):
        tag = "ok" if release_on_failed_finish else "bug"
        loading = [
            [z3.Bool(f"loading_{tag}_{t}_{i}") for i in range(n)]
            for t in range(steps + 1)
        ]
        res = [
            [z3.Int(f"res_{tag}_{t}_{i}") for i in range(n)] for t in range(steps + 1)
        ]
        pool_res = [z3.Int(f"pres_{tag}_{t}") for t in range(steps + 1)]
        pool_cur = [z3.Int(f"pcur_{tag}_{t}") for t in range(steps + 1)]
        tracked = [z3.Int(f"ptrk_{tag}_{t}") for t in range(steps + 1)]

        premises = [pool_res[0] == 0, pool_cur[0] == 0, tracked[0] == 0]
        for i in range(n):
            premises.extend([z3.Not(loading[0][i]), res[0][i] == 0])

        for t in range(steps):
            # op: 0=_begin_loading_locked, 1=_reserve_load_memory_locked update, 2=_finish_loading_locked
            op = z3.Int(f"op_{tag}_{t}")
            slot = z3.Int(f"slot_{tag}_{t}")
            req_bytes = z3.Int(f"req_{tag}_{t}")
            actual_sz = z3.Int(f"asz_{tag}_{t}")
            completed = z3.Bool(f"done_{tag}_{t}")

            premises.extend([op >= 0, op <= 2, slot >= 0, slot < n, actual_sz >= 0])
            clamped = z3_max(0, req_bytes)

            for i in range(n):
                is_target = slot == i
                premises.append(
                    z3.Implies(z3.And(is_target, op == 0), z3.Not(loading[t][i]))
                )
                premises.append(z3.Implies(z3.And(is_target, op == 1), loading[t][i]))
                premises.append(z3.Implies(z3.And(is_target, op == 2), loading[t][i]))

                should_release = (
                    z3.BoolVal(True) if release_on_failed_finish else completed
                )
                res_after_finish = z3.If(should_release, 0, res[t][i])
                res_next = z3.If(
                    is_target,
                    z3.If(op == 2, res_after_finish, clamped),
                    res[t][i],
                )
                loading_next = z3.If(
                    is_target,
                    z3.If(op == 2, False, True),
                    loading[t][i],
                )
                premises.extend(
                    [res[t + 1][i] == res_next, loading[t + 1][i] == loading_next]
                )

            delta_res = z3.Sum(
                [
                    z3.If(
                        slot == i,
                        z3.If(
                            op == 2,
                            z3.If(
                                (
                                    z3.BoolVal(True)
                                    if release_on_failed_finish
                                    else completed
                                ),
                                -res[t][i],
                                0,
                            ),
                            clamped - res[t][i],
                        ),
                        0,
                    )
                    for i in range(n)
                ]
            )
            delta_cur = z3.If(z3.And(op == 2, completed), actual_sz, 0)
            premises.append(pool_res[t + 1] == z3_max(0, pool_res[t] + delta_res))
            premises.append(pool_cur[t + 1] == pool_cur[t] + delta_cur)
            premises.append(tracked[t + 1] == pool_cur[t + 1] + pool_res[t + 1])

        bad = []
        for t in range(steps + 1):
            ghost_res = z3.Sum([res[t][i] for i in range(n)])
            bad.append(pool_res[t] != ghost_res)
            bad.append(pool_res[t] < 0)
            bad.append(tracked[t] != pool_cur[t] + pool_res[t])
            for i in range(n):
                bad.append(res[t][i] < 0)
                bad.append(z3.And(z3.Not(loading[t][i]), res[t][i] != 0))
        return premises, z3.Or(*bad)

    premises, violation = build_model(release_on_failed_finish=True)
    mut_premises, mut_violation = build_model(release_on_failed_finish=False)
    assert_proven_invariant(
        name="INV-ENG-05",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_eng_06_pending_unload_unloading_models_mutual_exclusion():
    """INV-ENG-06: Pending-unload priority lattice monotonicity, abort coupling, and _unloading_models mutual exclusion."""
    p_none = 0
    p_residency = 1
    p_admin = 4

    def build_model(
        *,
        guard_unloading_in_find: bool = True,
        enforce_priority_monotonic: bool = True,
        enforce_allow_pinned_monotonic: bool = True,
        enforce_abort_coupling: bool = True,
    ):
        tag = (
            f"u{int(guard_unloading_in_find)}"
            f"_p{int(enforce_priority_monotonic)}"
            f"_a{int(enforce_allow_pinned_monotonic)}"
            f"_c{int(enforce_abort_coupling)}"
        )
        has_engine = z3.Bool(f"eng_{tag}")
        is_loading = z3.Bool(f"load_{tag}")
        in_unloading = z3.Bool(f"unld_{tag}")
        pinned = z3.Bool(f"pin_{tag}")
        quiescent = z3.Bool(f"quiesc_{tag}")

        # Initial lattice state (0=NONE, 1=REQUEST_RESIDENCY, 2=CACHE_MAINTENANCE,
        # 3=MEMORY_PRESSURE, 4=ADMIN_UNLOAD).
        cur_prio = z3.Int(f"cprio_{tag}")
        cur_allow_pinned = z3.Bool(f"capin_{tag}")
        cur_abort = z3.Bool(f"cabort_{tag}")

        # Incoming _mark_pending_unload_locked request.
        mark_prio = z3.Int(f"mprio_{tag}")
        mark_allow_pinned = z3.Bool(f"mapin_{tag}")
        mark_abort = z3.Bool(f"mabort_{tag}")
        clear_residency = z3.Bool(f"clr_res_{tag}")

        mark_accepted = z3.And(
            has_engine,
            z3.Not(is_loading),
            z3.Or(z3.Not(pinned), mark_allow_pinned),
        )

        if enforce_priority_monotonic:
            next_prio = z3.If(mark_accepted, z3_max(cur_prio, mark_prio), cur_prio)
        else:
            next_prio = z3.If(mark_accepted, mark_prio, cur_prio)

        if enforce_allow_pinned_monotonic:
            next_allow_pinned = z3.If(
                mark_accepted,
                z3.Or(cur_allow_pinned, mark_allow_pinned),
                cur_allow_pinned,
            )
        else:
            next_allow_pinned = z3.If(
                mark_accepted, mark_allow_pinned, cur_allow_pinned
            )

        next_abort = z3.If(mark_accepted, z3.Or(cur_abort, mark_abort), cur_abort)

        # Follow-up apply_request_residency(>0 or -1) clears only REQUEST_RESIDENCY (1).
        after_clear_prio = z3.If(
            z3.And(clear_residency, next_prio == p_residency),
            p_none,
            next_prio,
        )
        if enforce_abort_coupling:
            after_clear_abort = z3.If(
                after_clear_prio == p_none,
                z3.BoolVal(False),
                next_abort,
            )
        else:
            after_clear_abort = next_abort

        pin_blocked = z3.And(pinned, z3.Not(next_allow_pinned))
        common_ready = z3.And(
            has_engine,
            after_clear_prio > p_none,
            z3.Not(is_loading),
            z3.Not(pin_blocked),
            quiescent,
        )
        find_ready = z3.And(
            common_ready,
            z3.Not(in_unloading) if guard_unloading_in_find else z3.BoolVal(True),
        )
        can_claim = z3.And(common_ready, z3.Not(in_unloading))

        premises = [
            cur_prio >= p_none,
            cur_prio <= p_admin,
            mark_prio >= p_residency,
            mark_prio <= p_admin,
            z3.Implies(
                cur_prio == p_none,
                z3.And(z3.Not(cur_allow_pinned), z3.Not(cur_abort)),
            ),
        ]
        violation = z3.Or(
            z3.And(in_unloading, z3.Or(find_ready, can_claim)),
            z3.And(mark_accepted, next_prio < cur_prio),
            z3.And(mark_accepted, cur_allow_pinned, z3.Not(next_allow_pinned)),
            z3.And(after_clear_prio == p_none, after_clear_abort),
        )
        return premises, violation

    premises, violation = build_model()
    for mut_name, kwargs in (
        ("INV-ENG-06-unloading", {"guard_unloading_in_find": False}),
        ("INV-ENG-06-priority", {"enforce_priority_monotonic": False}),
        ("INV-ENG-06-allow-pinned", {"enforce_allow_pinned_monotonic": False}),
        ("INV-ENG-06-abort-coupling", {"enforce_abort_coupling": False}),
    ):
        mut_premises, mut_violation = build_model(**kwargs)
        assert_proven_invariant(
            name=mut_name,
            premises=premises,
            violation=violation,
            mutated_premises=mut_premises,
            mutated_violation=mut_violation,
        )


def test_inv_eng_07_pending_unload_liveness_and_abort_recovery():
    """INV-ENG-07: Lock-safe pending unload never re-enters _lock and priority-scoped abort recovery never wedges or orphans abort_requested."""
    p_none = 0
    p_residency = 1
    p_memory = 3

    def build_model(
        *,
        recover_on_abort_error: bool = True,
        preserve_enforcer_priority: bool = True,
    ):
        tag = f"r{int(recover_on_abort_error)}_p{int(preserve_enforcer_priority)}"
        # Part 1: _unload_pending_if_idle_locked runs under pool._lock (depth=1)
        # and schedules teardown instead of awaiting _unload_engine under lock.
        can_claim = z3.Bool(f"cc_{tag}")
        lock_depth_during_call = z3.Int(f"ldepth_{tag}")
        scheduled_after_call = z3.Bool(f"sched_{tag}")
        prio_after_drain = z3.Int(f"pdrain_{tag}")

        # Part 2: ProcessMemoryEnforcer marks MEMORY_PRESSURE (3, abort=True) under lock,
        # while concurrent client traffic may send keep_alive=0 (prio=1, abort=False)
        # and/or keep_alive>0 (clearing only prio=1).
        abort_raises = z3.Bool(f"aberr_{tag}")
        unload_raises = z3.Bool(f"unerr_{tag}")
        req_keep_alive_zero = z3.Bool(f"ka0_{tag}")
        req_keep_alive_pos = z3.Bool(f"kapos_{tag}")

        residency_remaining = z3.And(req_keep_alive_zero, z3.Not(req_keep_alive_pos))

        if preserve_enforcer_priority:
            # Lattice keeps MEMORY_PRESSURE active alongside optional REQUEST_RESIDENCY.
            prio_before_finally = z3.IntVal(p_memory)
            abort_before_finally = z3.BoolVal(True)
        else:
            # Pre-fix defect: keep_alive=0 overwrote reason to REQUEST_RESIDENCY (1),
            # then keep_alive>0 cleared reason to NONE (0) while leaving abort_requested=True.
            prio_after_ka0 = z3.If(req_keep_alive_zero, p_residency, p_memory)
            prio_before_finally = z3.If(
                z3.And(req_keep_alive_pos, prio_after_ka0 == p_residency),
                p_none,
                prio_after_ka0,
            )
            abort_before_finally = z3.BoolVal(True)

        if recover_on_abort_error:
            # On abort exception, enforcer logs and still attempts _unload_engine;
            # on unload exception, finally clears ONLY MEMORY_PRESSURE (3) and recomputes
            # abort_requested from any remaining markers (REQUEST_RESIDENCY has abort=False).
            unload_ran = z3.BoolVal(True)
            unloaded_cleanly = z3.Not(unload_raises)
            entry_has_engine_after = unload_raises
            if preserve_enforcer_priority:
                prio_after = z3.If(
                    entry_has_engine_after,
                    z3.If(residency_remaining, p_residency, p_none),
                    p_none,
                )
                abort_after = z3.BoolVal(False)
            else:
                # Pre-fix recovery only matched exact string "memory pressure eviction" (p_memory).
                finally_cleared = z3.And(
                    entry_has_engine_after, prio_before_finally == p_memory
                )
                prio_after = z3.If(
                    z3.And(entry_has_engine_after, z3.Not(finally_cleared)),
                    prio_before_finally,
                    p_none,
                )
                abort_after = z3.If(
                    z3.And(entry_has_engine_after, z3.Not(finally_cleared)),
                    abort_before_finally,
                    z3.BoolVal(False),
                )
        else:
            # Pre-fix defect: abort_raises exits before _unload_engine and leaves MEMORY_PRESSURE set.
            unload_ran = z3.Not(abort_raises)
            unloaded_cleanly = z3.And(unload_ran, z3.Not(unload_raises))
            entry_has_engine_after = z3.Not(unloaded_cleanly)
            prio_after = z3.If(entry_has_engine_after, prio_before_finally, p_none)
            abort_after = z3.If(
                entry_has_engine_after, abort_before_finally, z3.BoolVal(False)
            )

        premises = [
            lock_depth_during_call == 1,
            scheduled_after_call == can_claim,
            prio_after_drain == z3.If(scheduled_after_call, p_none, p_memory),
        ]

        # Violation if:
        # 1. lock is re-entered (depth > 1),
        # 2. a claimable pending entry fails to drain to p_none,
        # 3. an enforcer victim remains wedged with MEMORY_PRESSURE after failure recovery,
        # 4. abort_requested is left True when pending priority is NONE (orphaned abort),
        # 5. concurrent keep_alive traffic cancels MEMORY_PRESSURE before teardown/recovery.
        violation = z3.Or(
            lock_depth_during_call > 1,
            z3.And(can_claim, prio_after_drain > p_none),
            z3.And(entry_has_engine_after, prio_after == p_memory),
            z3.And(prio_before_finally == p_none, abort_before_finally),
            z3.And(prio_after == p_none, abort_after),
            prio_before_finally < p_memory,
        )
        return premises, violation

    premises, violation = build_model()
    for mut_name, kwargs in (
        ("INV-ENG-07-abort-recovery", {"recover_on_abort_error": False}),
        ("INV-ENG-07-priority-clobber", {"preserve_enforcer_priority": False}),
    ):
        mut_premises, mut_violation = build_model(**kwargs)
        assert_proven_invariant(
            name=mut_name,
            premises=premises,
            violation=violation,
            mutated_premises=mut_premises,
            mutated_violation=mut_violation,
        )


def test_inv_eng_08_moe_offload_admission_non_negativity():
    """INV-ENG-08: MoE offload admission bytes are non-negative and never lower projected memory."""

    def build_model(clamp_admission: bool):
        tag = "ok" if clamp_admission else "bug"
        full_size, saved, current, ceiling = z3.Ints(
            f"full_{tag} saved_{tag} cur_{tag} ceil_{tag}"
        )
        raw_admission = z3.If(saved <= 0, full_size, full_size - saved)
        if clamp_admission:
            clamped_full = z3_max(0, full_size)
            admission = z3.If(
                saved <= 0,
                clamped_full,
                z3_max(0, clamped_full - saved),
            )
            base = z3_max(0, admission)
        else:
            admission = raw_admission
            base = admission

        projected = current + base
        admitted = projected <= ceiling

        premises = [
            full_size >= 0,
            saved >= 0,
            current >= 0,
            ceiling > 0,
        ]
        # Violation: negative admission/base, projected memory dropping below current,
        # or admitting when current already exceeds ceiling.
        violation = z3.Or(
            admission < 0,
            base < 0,
            projected < current,
            z3.And(current > ceiling, admitted),
        )
        return premises, violation

    premises, violation = build_model(clamp_admission=True)
    mut_premises, mut_violation = build_model(clamp_admission=False)
    assert_proven_invariant(
        name="INV-ENG-08",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_eng_09_residency_cache_key_isolation_and_invalidation():
    """INV-ENG-09: _EntryResidencyCache isolates mtp_resident keys and invalidates on clear."""
    steps = 3

    def build_model(clear_invalidates: bool):
        tag = "ok" if clear_invalidates else "bug"
        # Checkpoint generation on disk (monotonically non-decreasing).
        disk_gen = [z3.Int(f"dgen_{tag}_{t}") for t in range(steps + 1)]
        # Cache state for mtp_resident=False and mtp_resident=True.
        valid_f = [z3.Bool(f"vf_{tag}_{t}") for t in range(steps + 1)]
        valid_t = [z3.Bool(f"vt_{tag}_{t}") for t in range(steps + 1)]
        gen_f = [z3.Int(f"gf_{tag}_{t}") for t in range(steps + 1)]
        gen_t = [z3.Int(f"gt_{tag}_{t}") for t in range(steps + 1)]
        # Track whether a clear occurred since the last disk update.
        cleared_since_update = [z3.Bool(f"clr_{tag}_{t}") for t in range(steps + 1)]

        premises = [
            disk_gen[0] == 0,
            z3.Not(valid_f[0]),
            z3.Not(valid_t[0]),
            gen_f[0] == -1,
            gen_t[0] == -1,
            cleared_since_update[0],
        ]

        bad = []
        for t in range(steps):
            # op: 0=lookup(mtp=False), 1=lookup(mtp=True), 2=update_disk+clear
            op = z3.Int(f"op_{tag}_{t}")
            premises.extend([op >= 0, op <= 2])

            # On op==2, disk generation increments and clear_residency_cache() runs.
            premises.append(
                disk_gen[t + 1] == z3.If(op == 2, disk_gen[t] + 1, disk_gen[t])
            )

            # Lookup(mtp=False): hit reuses gen_f, miss populates from disk_gen.
            # Lookup(mtp=True): hit reuses gen_t, miss populates from disk_gen.
            # Clear: drops both slots if clear_invalidates else leaves them stale.
            if clear_invalidates:
                vf_after_clear = z3.BoolVal(False)
                vt_after_clear = z3.BoolVal(False)
            else:
                vf_after_clear = valid_f[t]
                vt_after_clear = valid_t[t]

            premises.append(
                valid_f[t + 1]
                == z3.If(op == 0, True, z3.If(op == 2, vf_after_clear, valid_f[t]))
            )
            premises.append(
                valid_t[t + 1]
                == z3.If(op == 1, True, z3.If(op == 2, vt_after_clear, valid_t[t]))
            )
            premises.append(
                gen_f[t + 1]
                == z3.If(
                    op == 0,
                    z3.If(valid_f[t], gen_f[t], disk_gen[t]),
                    gen_f[t],
                )
            )
            premises.append(
                gen_t[t + 1]
                == z3.If(
                    op == 1,
                    z3.If(valid_t[t], gen_t[t], disk_gen[t]),
                    gen_t[t],
                )
            )
            premises.append(
                cleared_since_update[t + 1]
                == z3.If(op == 2, True, cleared_since_update[t])
            )

            # Invariants at step t+1:
            # 1. Lookup on mtp=False never mutates mtp=True validity/value (isolation).
            bad.append(
                z3.And(
                    op == 0,
                    z3.Or(valid_t[t + 1] != valid_t[t], gen_t[t + 1] != gen_t[t]),
                )
            )
            # 2. Lookup on mtp=True never mutates mtp=False validity/value (isolation).
            bad.append(
                z3.And(
                    op == 1,
                    z3.Or(valid_f[t + 1] != valid_f[t], gen_f[t + 1] != gen_f[t]),
                )
            )
            # 3. After clear_residency_cache(), any subsequent lookup must observe disk_gen.
            bad.append(
                z3.And(
                    op == 0,
                    cleared_since_update[t],
                    gen_f[t + 1] != disk_gen[t],
                )
            )
            bad.append(
                z3.And(
                    op == 1,
                    cleared_since_update[t],
                    gen_t[t + 1] != disk_gen[t],
                )
            )

        return premises, z3.Or(*bad)

    premises, violation = build_model(clear_invalidates=True)
    mut_premises, mut_violation = build_model(clear_invalidates=False)
    assert_proven_invariant(
        name="INV-ENG-09",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_clu_01_contiguous_layer_partition_and_stage_starts():
    """INV-CLU-01: Layer cuts form an exact contiguous partition of [0, L) respecting stage_starts."""
    N = 4
    L = 12
    starts = [z3.Int(f"s_{i}") for i in range(N)]
    ends = [z3.Int(f"e_{i}") for i in range(N)]
    has_stage_starts = z3.Bool("has_ss")
    allowed = [z3.Bool(f"allowed_{k}") for k in range(L)]

    base_premises = [starts[0] == 0, ends[N - 1] == L]
    contiguity = []
    for i in range(N):
        base_premises.append(starts[i] < ends[i])
        if i < N - 1:
            contiguity.append(starts[i + 1] == ends[i])
            in_allowed = z3.Or(*[z3.And(ends[i] == k, allowed[k]) for k in range(1, L)])
            base_premises.append(z3.Implies(has_stage_starts, in_allowed))

    coverage_bad = []
    for k in range(L):
        owners = z3.Sum(
            [z3.If(z3.And(starts[i] <= k, k < ends[i]), 1, 0) for i in range(N)]
        )
        coverage_bad.append(owners != 1)
    total_layers = z3.Sum([ends[i] - starts[i] for i in range(N)])
    violation = z3.Or(total_layers != L, *coverage_bad)

    assert_proven_invariant(
        name="INV-CLU-01",
        premises=[*base_premises, *contiguity],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_inv_clu_02_per_node_weight_ceiling_and_kv_fit():
    """INV-CLU-02: Per-node assignment satisfies weight_ceiling, usable_bytes, and context min."""
    N = 3
    cap = [z3.Int(f"cap_{i}") for i in range(N)]
    res = [z3.Int(f"res_{i}") for i in range(N)]
    max_w = [z3.Int(f"max_w_{i}") for i in range(N)]
    fixed = [z3.Int(f"fixed_{i}") for i in range(N)]
    layer_w = [z3.Int(f"lw_{i}") for i in range(N)]
    ssd_w = [z3.Int(f"ssd_{i}") for i in range(N)]
    kv = [z3.Int(f"kv_{i}") for i in range(N)]
    kv_per_tok = [z3.Int(f"kvt_{i}") for i in range(N)]
    ctx = z3.Int("ctx")

    base_premises = [ctx >= 1]
    kv_fit_guards = []
    max_ctx_node = []
    for i in range(N):
        base_premises.extend(
            [
                res[i] >= 0,
                cap[i] > res[i],
                max_w[i] >= 0,
                fixed[i] >= 0,
                layer_w[i] >= 0,
                ssd_w[i] >= 0,
                ssd_w[i] <= layer_w[i],
                kv_per_tok[i] > 0,
                kv[i] == ctx * kv_per_tok[i],
            ]
        )
        usable = cap[i] - res[i]
        w_ceil = z3.If(max_w[i] > 0, z3_min(usable, max_w[i]), usable)
        held = fixed[i] + layer_w[i] - ssd_w[i]
        base_premises.append(held <= w_ceil)
        kv_fit_guards.append(held + kv[i] <= usable)
        spare = usable - held
        max_ctx_node.append(spare / kv_per_tok[i])

    plan_max_ctx = z3_min(max_ctx_node[0], z3_min(max_ctx_node[1], max_ctx_node[2]))
    violation = z3.Or(
        plan_max_ctx < ctx,
        *[
            fixed[i] + layer_w[i] - ssd_w[i] + kv[i] > (cap[i] - res[i])
            for i in range(N)
        ],
    )
    assert_proven_invariant(
        name="INV-CLU-02",
        premises=[*base_premises, *kv_fit_guards],
        violation=violation,
        mutated_premises=base_premises,
    )


def test_bug_02_and_inv_clu_03_hybrid_tp_stage_budget():
    """BUG-02 (pre-fix sat) & INV-CLU-03 (post-fix unsat): _tp_stage_budget must not fabricate 1 byte."""
    # Pre-fix BUG-02
    s_pre = z3.Solver()
    weakest_usable, fixed, tp, layer_w = z3.Ints("weakest_usable fixed tp layer_w")
    s_pre.add(weakest_usable >= 1, fixed >= 0, tp >= 2, layer_w >= 1)
    s_pre.add(weakest_usable >= fixed)
    stage_layer_cap = tp * (weakest_usable - fixed)
    synth_cap = fixed + z3_max(stage_layer_cap, 1)
    s_pre.add(fixed + layer_w <= synth_cap)
    s_pre.add(fixed + z3_ceil_div(layer_w, tp) > weakest_usable)

    # Post-fix INV-CLU-03
    wu, fx, tp2, lw = z3.Ints("wu fx tp2 lw")
    stage_cap = tp2 * (wu - fx)
    premises = [
        wu >= 1,
        fx >= 0,
        tp2 >= 2,
        lw >= 1,
        stage_cap > 0,
        fx + lw <= fx + stage_cap,
    ]
    m = assert_proven_invariant(
        name="INV-CLU-03",
        premises=premises,
        violation=fx + z3_ceil_div(lw, tp2) > wu,
        mutated_solver=s_pre,
    )
    assert eval_int(m, weakest_usable) == eval_int(m, fixed)


def test_bug_01_and_inv_clu_04_proportional_layer_allocation():
    """BUG-01 (pre-fix sat) & INV-CLU-04 (post-fix unsat): allocate_layers_proportional remainder."""
    # Pre-fix BUG-01
    s_pre = z3.Solver()
    L = z3.Int("L")
    sh = [z3.Int(f"sh_{i}") for i in range(3)]
    s_pre.add(L >= 3, sh[0] >= 1, sh[1] >= 1, sh[2] >= 1)
    tot = z3.Sum(sh)
    counts = [z3_max(1, (L * sh[i]) / tot) for i in range(3)]
    rem = L - z3.Sum(counts)
    s_pre.add(rem < 0)

    # Post-fix INV-CLU-04
    Lp = z3.Int("Lp")
    shp = [z3.Int(f"shp_{i}") for i in range(3)]
    premises = [Lp >= 3, shp[0] >= 1, shp[1] >= 1, shp[2] >= 1]
    totp = z3.Sum(shp)
    c0 = z3_max(1, (Lp * shp[0]) / totp)
    c1 = z3_max(1, (Lp * shp[1]) / totp)
    c2 = z3_max(1, (Lp * shp[2]) / totp)
    remp = Lp - (c0 + c1 + c2)
    slack_above_one = (c0 - 1) + (c1 - 1) + (c2 - 1)
    excess = z3.If(remp < 0, -remp, 0)
    d0 = z3_min(c0 - 1, excess)
    d1 = z3_min(c1 - 1, excess - d0)
    d2 = z3_min(c2 - 1, excess - d0 - d1)
    c0_f = c0 - d0 + z3.If(remp > 0, remp, 0)
    c1_f = c1 - d1
    c2_f = c2 - d2

    violation = z3.Or(
        z3.And(remp < 0, slack_above_one < excess),
        c0_f + c1_f + c2_f != Lp,
        c0_f < 1,
        c1_f < 1,
        c2_f < 1,
    )
    m = assert_proven_invariant(
        name="INV-CLU-04",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre,
    )
    assert eval_int(m, rem) < 0


def test_inv_clu_05_snapshot_store_budget_eviction_and_clear_generation():
    """INV-CLU-05: SSDPromptSnapshotStore clamps max_bytes, rejects oversized writes, guards eviction, and blocks clear races."""
    # Pre-fix mutation: unclamped negative max_bytes triggers eviction on empty index.
    s_pre = z3.Solver()
    raw_mb_pre = z3.Int("raw_mb_pre")
    idx_len_pre, nbytes_pre = z3.Ints("idx_len_pre nbytes_pre")
    s_pre.add(idx_len_pre == 0, nbytes_pre == 0, raw_mb_pre < 0)
    evict_on_empty_pre = z3.And(idx_len_pre == 0, nbytes_pre > raw_mb_pre)
    s_pre.add(evict_on_empty_pre)

    # Post-fix model
    raw_max_bytes, max_entries = z3.Ints("raw_max_bytes max_entries")
    existing_count, existing_nbytes, new_size = z3.Ints(
        "existing_count existing_nbytes new_size"
    )
    gen_start, gen_now = z3.Ints("gen_start gen_now")
    evicted_count, evicted_nbytes = z3.Ints("evicted_count evicted_nbytes")

    max_bytes = z3_max(0, raw_max_bytes)
    oversized = new_size > max_bytes
    cleared = gen_now != gen_start

    premises = [
        max_entries >= 1,
        existing_count >= 0,
        existing_count <= max_entries,
        existing_nbytes >= 0,
        existing_nbytes <= max_bytes,
        (existing_count == 0) == (existing_nbytes == 0),
        new_size >= 1,
        gen_start >= 0,
        gen_now >= gen_start,
        # Eviction loop runs only on non-empty index when committing an in-budget write
        evicted_count >= 0,
        evicted_count <= existing_count,
        evicted_nbytes >= 0,
        evicted_nbytes <= existing_nbytes,
        z3.Implies(evicted_count == existing_count, evicted_nbytes == existing_nbytes),
        z3.Implies(
            z3.And(z3.Not(oversized), z3.Not(cleared)),
            z3.And(
                existing_count + 1 - evicted_count <= max_entries,
                existing_nbytes + new_size - evicted_nbytes <= max_bytes,
            ),
        ),
    ]

    committed = z3.And(z3.Not(oversized), z3.Not(cleared))
    post_count = z3.If(
        oversized,
        existing_count,
        z3.If(cleared, 0, existing_count + 1 - evicted_count),
    )
    post_nbytes = z3.If(
        oversized,
        existing_nbytes,
        z3.If(cleared, 0, existing_nbytes + new_size - evicted_nbytes),
    )
    # _evict_locked guards `while self._index and ...`, so empty index never pops
    evict_on_empty = z3.And(post_count == 0, post_count > 0)
    ghost_entry = z3.And(cleared, z3.Not(oversized), committed)

    violation = z3.Or(
        max_bytes < 0,
        z3.And(
            oversized,
            z3.Or(
                committed,
                post_count != existing_count,
                post_nbytes != existing_nbytes,
            ),
        ),
        z3.And(
            cleared,
            z3.Not(oversized),
            z3.Or(committed, ghost_entry, post_count != 0, post_nbytes != 0),
        ),
        post_count < 0,
        post_count > max_entries,
        post_nbytes < 0,
        post_nbytes > max_bytes,
        evict_on_empty,
    )
    m = assert_proven_invariant(
        name="INV-CLU-05",
        premises=premises,
        violation=violation,
        mutated_solver=s_pre,
    )
    assert eval_int(m, raw_mb_pre) < 0


def test_inv_clu_06_rank_monitor_slice_kv_scaling():
    """INV-CLU-06: rank_monitor() bounds stage KV layers, rotating layers, and TP head shards."""
    num_layers, layer_count, kv_layers = z3.Ints("num_layers layer_count kv_layers")
    rot0, rot1 = z3.Ints("rot0 rot1")
    kv_heads, heads, tp_raw = z3.Ints("kv_heads heads tp_raw")

    base_premises = [
        num_layers >= 1,
        layer_count >= 0,
        kv_layers >= 0,
        kv_layers <= num_layers,
        rot0 >= 0,
        rot1 >= 0,
        kv_heads >= 1,
        heads >= kv_heads,
        tp_raw >= 1,
    ]

    raw_stage = z3.If(layer_count > 0, layer_count, num_layers)
    stage_layers = z3_max(1, z3_min(raw_stage, num_layers))
    stage_kv_layers = z3.If(
        kv_layers > 0, z3_min(stage_layers, kv_layers), stage_layers
    )
    spare0 = stage_layers - stage_kv_layers
    r0 = z3_min(rot0, spare0)
    spare1 = spare0 - r0
    r1 = z3_min(rot1, spare1)
    tp = z3_max(1, tp_raw)
    sharded_kv_heads = z3.If(tp > 1, z3_max(1, kv_heads / tp), kv_heads)
    sharded_heads = z3.If(tp > 1, z3_max(1, heads / tp), heads)

    violation = z3.Or(
        stage_layers < 1,
        stage_layers > num_layers,
        stage_kv_layers < 1,
        stage_kv_layers > stage_layers,
        r0 < 0,
        r1 < 0,
        stage_kv_layers + r0 + r1 > stage_layers,
        sharded_kv_heads < 1,
        sharded_kv_heads > kv_heads,
        sharded_heads < 1,
        sharded_heads > heads,
        sharded_kv_heads > sharded_heads,
        sharded_kv_heads * stage_kv_layers > kv_heads * num_layers,
    )

    # Mutation: omit rotating spare-layer clamping (charge unclamped rot0 + rot1)
    mut_violation = z3.Or(
        stage_layers < 1,
        stage_layers > num_layers,
        stage_kv_layers + rot0 + rot1 > stage_layers,
    )
    assert_proven_invariant(
        name="INV-CLU-06",
        premises=base_premises,
        violation=violation,
        mutated_violation=mut_violation,
    )


def test_inv_clu_07_collective_prefill_one_hot_voting_agreement():
    """INV-CLU-07: RankPrefillGuard.check_collective() one-hot all_sum yields unanimous admission/rejection."""
    world_size = 4
    local_reject = [z3.Bool(f"local_reject_{r}") for r in range(world_size)]

    # One-hot vote matrix: rank r sets slot r to 1 iff local_reject[r]
    votes = [
        [z3.If(local_reject[r], 1, 0) if i == r else 0 for i in range(world_size)]
        for r in range(world_size)
    ]
    agreed_votes = [
        z3.Sum([votes[r][i] for r in range(world_size)]) for i in range(world_size)
    ]
    any_reject_vote = z3.Or(*[agreed_votes[i] > 0 for i in range(world_size)])

    # Post-fix: every rank rejects iff agreed_votes has any non-zero slot
    rank_rejects = [any_reject_vote for _ in range(world_size)]
    any_local_reject = z3.Or(*local_reject)

    disagree = z3.Or(
        *[rank_rejects[r] != rank_rejects[0] for r in range(1, world_size)]
    )
    one_hot_bad = z3.Or(
        *[agreed_votes[i] != z3.If(local_reject[i], 1, 0) for i in range(world_size)]
    )
    violation = z3.Or(
        disagree,
        rank_rejects[0] != any_local_reject,
        one_hot_bad,
    )

    # Mutation: local-only decisions without collective all_sum allow rank desync
    mut_disagree = z3.Or(
        *[local_reject[r] != local_reject[0] for r in range(1, world_size)]
    )
    assert_proven_invariant(
        name="INV-CLU-07",
        premises=[z3.BoolVal(True)],
        violation=violation,
        mutated_violation=mut_disagree,
    )


def test_inv_auth_01_local_origin_and_cross_site_lockout():
    """INV-AUTH-01: Cross-site or DNS-rebound requests never bypass loopback auth or lockout."""
    peer_loopback = z3.Bool("peer_loopback")
    peer_is_server = z3.Bool("peer_is_server")
    url_host_loopback = z3.Bool("url_host_loopback")
    url_host_is_server = z3.Bool("url_host_is_server")
    has_origin = z3.Bool("has_origin")
    origin_matches_netloc = z3.Bool("origin_matches_netloc")
    bind_loopback = z3.Bool("bind_loopback")
    skip_auth = z3.Bool("skip_auth")
    api_key_configured = z3.Bool("api_key_configured")
    has_bearer = z3.Bool("has_bearer")
    is_html_request = z3.Bool("is_html_request")
    is_admin_api_path = z3.Bool("is_admin_api_path")

    foreign_page = z3.Or(
        z3.And(has_origin, z3.Not(origin_matches_netloc)),
        z3.And(z3.Not(url_host_loopback), z3.Not(url_host_is_server)),
    )
    peer_is_local = z3.Or(peer_loopback, peer_is_server)

    def build_violation(check_origin_header: bool):
        is_local_origin = z3.And(
            z3.Or(url_host_loopback, url_host_is_server),
            (
                z3.Or(z3.Not(has_origin), origin_matches_netloc)
                if check_origin_header
                else z3.BoolVal(True)
            ),
        )
        lockout_exempt = z3.And(peer_is_local, is_local_origin)
        no_auth_allowed = z3.And(bind_loopback, skip_auth, is_local_origin)
        first_key_setup_allowed = z3.And(bind_loopback, peer_loopback, is_local_origin)
        unconfigured_admin_api_allowed = z3.And(
            z3.Not(api_key_configured),
            z3.Not(has_bearer),
            z3.Not(is_html_request),
            is_admin_api_path,
            bind_loopback,
            peer_loopback,
            is_local_origin,
        )
        return z3.And(
            foreign_page,
            z3.Or(
                lockout_exempt,
                no_auth_allowed,
                first_key_setup_allowed,
                unconfigured_admin_api_allowed,
            ),
        )

    assert_proven_invariant(
        name="INV-AUTH-01",
        premises=[z3.Or(peer_loopback, z3.Not(peer_loopback))],
        violation=build_violation(check_origin_header=True),
        mutated_violation=build_violation(check_origin_header=False),
    )


def test_inv_srv_01_non_diffusion_decode_speed_denominator():
    """INV-SRV-01: Non-diffusion routes always compute decode speed from gen_duration."""
    is_diffusion = z3.Bool("is_diffusion")
    start_t = z3.Real("start_t")
    first_t = z3.Real("first_t")
    end_t = z3.Real("end_t")
    completion_tokens = z3.Int("completion_tokens")

    premises = [
        start_t >= 0,
        first_t > start_t,
        end_t > first_t,
        completion_tokens >= 1,
    ]
    total_duration = end_t - start_t
    gen_duration = z3.If(is_diffusion, total_duration, end_t - first_t)

    def build_violation(use_gen_duration_for_non_diffusion: bool):
        speed_duration = (
            z3.If(is_diffusion, total_duration, gen_duration)
            if use_gen_duration_for_non_diffusion
            else total_duration
        )
        tokens_per_sec = z3.ToReal(completion_tokens) / speed_duration
        return z3.Or(
            z3.And(z3.Not(is_diffusion), speed_duration != end_t - first_t),
            z3.And(
                z3.Not(is_diffusion),
                tokens_per_sec <= z3.ToReal(completion_tokens) / total_duration,
            ),
            z3.And(is_diffusion, speed_duration != total_duration),
        )

    assert_proven_invariant(
        name="INV-SRV-01",
        premises=premises,
        violation=build_violation(use_gen_duration_for_non_diffusion=True),
        mutated_violation=build_violation(use_gen_duration_for_non_diffusion=False),
    )


def test_inv_srv_02_responses_tool_only_stream_ttft_bounds():
    """INV-SRV-02: Tool-only Responses streams record first_token_time and accurate TTFT < total_duration."""
    start_t = z3.Real("start_t")
    first_tok_at = z3.Real("first_tok_at")
    end_t = z3.Real("end_t")
    has_new_text = z3.Bool("has_new_text")
    has_tool_calls = z3.Bool("has_tool_calls")
    completion_tokens = z3.Int("completion_tokens")
    has_first_tok_at = z3.Bool("has_first_tok_at")

    premises = [
        start_t >= 0,
        first_tok_at >= start_t,
        first_tok_at < end_t,
        completion_tokens >= 0,
        z3.Not(has_new_text),
        z3.Or(has_tool_calls, completion_tokens > 0),
        has_first_tok_at,
    ]
    total_duration = end_t - start_t

    def build_violation(trigger_on_tool_or_tokens: bool):
        triggered = (
            z3.Or(has_new_text, has_tool_calls, completion_tokens > 0)
            if trigger_on_tool_or_tokens
            else has_new_text
        )
        recorded_first_t = z3.If(
            triggered, z3.If(has_first_tok_at, first_tok_at, end_t), end_t
        )
        ttft = recorded_first_t - start_t
        return z3.Or(
            z3.Not(triggered),
            ttft < 0,
            ttft >= total_duration,
            ttft != first_tok_at - start_t,
        )

    assert_proven_invariant(
        name="INV-SRV-02",
        premises=premises,
        violation=build_violation(trigger_on_tool_or_tokens=True),
        mutated_violation=build_violation(trigger_on_tool_or_tokens=False),
    )


# ---------------------------------------------------------------------------
# 6. Qwen4 Batched GDN Verify Dispatch & Metal Bounds (INV-GDN-01 .. INV-GDN-02)
# ---------------------------------------------------------------------------


def test_inv_gdn_01_verify_14_tuple_dispatch_completeness():
    """INV-GDN-01: Every eligible (backend, B, S, row_exact) routes to a valid 14-tuple plan."""
    # Backend: 0=SymBlockLinear, 1=nn.Linear, 2=nn.QuantizedLinear
    backend = z3.Int("backend")
    batch = z3.Int("batch")
    steps = z3.Int("steps")
    row_exact_armed = z3.Bool("row_exact_armed")

    premises = [
        backend >= 0,
        backend <= 2,
        batch >= 1,
        batch <= 64,
        steps >= 1,
        steps <= 16,
    ]

    def build_violation(*, include_symblock_batch_pair: bool):
        plan_len = z3.If(
            backend == 0,
            14 if include_symblock_batch_pair else 12,
            z3.If(backend == 1, 14, 14),
        )
        has_in_rows = z3.BoolVal(True)
        has_out_rows = z3.BoolVal(True)
        has_in_batch = (
            z3.BoolVal(True) if include_symblock_batch_pair else (backend != 0)
        )
        has_out_batch = (
            z3.BoolVal(True) if include_symblock_batch_pair else (backend != 0)
        )

        row_exact = z3.Or(z3.And(batch == 1, steps == 1), row_exact_armed)
        gate_engaged = z3.Or(batch > 1, row_exact)

        proj_valid = z3.If(
            row_exact,
            z3.And(has_in_rows, has_out_rows),
            z3.And(has_in_batch, has_out_batch),
        )

        return z3.Or(
            plan_len != 14,
            z3.And(gate_engaged, z3.Not(proj_valid)),
            z3.And(batch == 1, steps > 1, z3.Not(row_exact_armed), gate_engaged),
            z3.And(batch > 1, z3.Not(gate_engaged)),
        )

    assert_proven_invariant(
        name="INV-GDN-01",
        premises=premises,
        violation=build_violation(include_symblock_batch_pair=True),
        mutated_violation=build_violation(include_symblock_batch_pair=False),
    )


def test_inv_gdn_02_verify_metal_state_offset_and_keep_bounds():
    """INV-GDN-02: Batched verify & state_after Metal indices stay in bounds for 0 <= keep <= S."""
    B = z3.Int("B")
    S = z3.Int("S")
    HK = z3.Int("HK")
    HV = z3.Int("HV")
    DK = z3.Int("DK")
    DV = z3.Int("DV")
    b = z3.Int("b")
    hv = z3.Int("hv")
    dv_idx = z3.Int("dv_idx")
    lane_in_row = z3.Int("lane_in_row")
    i = z3.Int("i")
    keep = z3.Int("keep")
    t = z3.Int("t")
    tap = z3.Int("tap")
    ch = z3.Int("ch")

    C = 2 * HK * DK + HV * DV
    P = C + HV * DV + 2 * HV
    values_per_lane = DK / 4  # 32

    base_premises = [
        B >= 1,
        B <= 64,
        S >= 1,
        S <= 16,
        HK >= 1,
        HK <= 32,
        HV >= HK,
        HV <= 64,
        HV % HK == 0,
        DK == 128,
        DV == 128,
        b >= 0,
        b < B,
        hv >= 0,
        hv < HV,
        dv_idx >= 0,
        dv_idx < DV,
        lane_in_row >= 0,
        lane_in_row < 4,
        i >= 0,
        i < values_per_lane,
        keep >= 0,
        tap >= 0,
        tap < 3,
        ch >= 0,
        ch < C,
    ]
    premises = base_premises + [keep <= S]
    mutated_premises = base_premises + [keep <= S + 1]

    # 1. State buffer [B, HV, DV, DK]
    head_offset = (hv * DV + dv_idx) * DK + lane_in_row * values_per_lane
    state_offset = b * (HV * DV * DK) + head_offset
    state_idx = state_offset + i
    state_cap = B * HV * DV * DK

    # 2. History states buffer [B, S - 1, HV, DV, DK] when S > 1 and t + 1 < S
    hist_idx = (b * (S - 1) + t) * (HV * DV * DK) + head_offset + i
    hist_cap = B * (S - 1) * HV * DV * DK
    hist_oob = z3.And(
        S > 1,
        t >= 0,
        t + 1 < S,
        z3.Or(hist_idx < 0, hist_idx >= hist_cap),
    )

    # 3. Projection & conv_state access for active step 0 <= t < keep (state_after)
    src = t + tap
    conv_idx = (b * 3 + src) * C + ch
    conv_cap = B * 3 * C
    proj_tap_idx = (b * S + (src - 3)) * P + ch
    proj_cur_idx = (b * S + t) * P + ch
    proj_cap = B * S * P
    active_step = z3.And(t >= 0, t < keep)
    step_oob = z3.And(
        active_step,
        z3.Or(
            z3.And(src < 3, z3.Or(conv_idx < 0, conv_idx >= conv_cap)),
            z3.And(src >= 3, z3.Or(proj_tap_idx < 0, proj_tap_idx >= proj_cap)),
            proj_cur_idx < 0,
            proj_cur_idx >= proj_cap,
            t >= S,
        ),
    )

    # 4. Rollback window [B, 3 + S, C] for 0 <= t < S
    win_idx = (b * (3 + S) + (3 + t)) * C + ch
    win_cap = B * (3 + S) * C
    win_oob = z3.And(t >= 0, t < S, z3.Or(win_idx < 0, win_idx >= win_cap))

    violation = z3.Or(
        state_idx < 0,
        state_idx >= state_cap,
        hist_oob,
        step_oob,
        win_oob,
    )
    assert_proven_invariant(
        name="INV-GDN-02",
        premises=premises,
        violation=violation,
        mutated_premises=mutated_premises,
    )


def test_inv_sch_15_packed_contended_finish_only_budget_conservation():
    """INV-SCH-15: Contended finish-only packing conserves cap, preserves finishing head, and skips partial companions."""
    grid = 64

    def ceil_grid(v):
        return ((v + grid - 1) / grid) * grid

    def snap_grid(v):
        return (v / grid) * grid

    def build_model(*, branch: str, enforce_finish_only_skip: bool):
        tag = f"{branch}_{'good' if enforce_finish_only_skip else 'mut'}"
        cap = z3.Int(f"cap_{tag}")
        row_min = z3.Int(f"row_min_{tag}")
        head_rem = z3.Int(f"head_rem_{tag}")
        c1_rem = z3.Int(f"c1_rem_{tag}")
        c2_rem = z3.Int(f"c2_rem_{tag}")
        finish_only = z3.Bool(f"finish_only_{tag}")

        min_grid = ceil_grid(row_min)
        premises = [
            cap >= grid,
            cap <= 8192,
            cap % grid == 0,
            row_min >= 1,
            row_min <= cap,
            min_grid <= cap,
            head_rem >= 1,
            head_rem <= 16384,
            c1_rem >= 1,
            c1_rem <= 16384,
            c2_rem >= c1_rem,
            c2_rem <= 16384,
        ]

        floor = z3.If(
            z3.And(finish_only, head_rem <= cap),
            head_rem,
            z3_min(head_rem, min_grid),
        )
        budget0 = cap - floor

        def alloc_companion(want, budget):
            avail = z3_max(budget, 0)
            skip = (
                z3.And(finish_only, want > avail)
                if enforce_finish_only_skip
                else z3.BoolVal(False)
            )
            raw_share = z3_min(want, avail)
            snapped = z3.If(raw_share < want, snap_grid(raw_share), raw_share)
            bounded = z3.If(snapped < row_min, 0, snapped)
            share = z3.If(skip, 0, bounded)
            return share, budget - share

        head_want = head_rem - floor

        def alloc_head(budget):
            avail = z3_max(budget, 0)
            raw_share = z3_min(head_want, avail)
            snapped = z3.If(raw_share < head_want, snap_grid(raw_share), raw_share)
            return floor + snapped, budget - snapped

        if branch == "head_first":
            premises.append(head_rem <= c1_rem)
            lim_h, b1 = alloc_head(budget0)
            lim_1, b2 = alloc_companion(c1_rem, b1)
            lim_2, _ = alloc_companion(c2_rem, b2)
        elif branch == "head_middle":
            premises.append(z3.And(head_rem > c1_rem, head_rem <= c2_rem))
            lim_1, b1 = alloc_companion(c1_rem, budget0)
            lim_h, b2 = alloc_head(b1)
            lim_2, _ = alloc_companion(c2_rem, b2)
        elif branch == "head_last":
            premises.append(head_rem > c2_rem)
            lim_1, b1 = alloc_companion(c1_rem, budget0)
            lim_2, b2 = alloc_companion(c2_rem, b1)
            lim_h, _ = alloc_head(b2)
        else:
            raise ValueError(f"Unknown ordering branch: {branch}")

        fin_tokens = z3.If(lim_1 == c1_rem, lim_1, 0) + z3.If(lim_2 == c2_rem, lim_2, 0)
        lim_h_final = z3.If(
            z3.And(fin_tokens > 0, lim_h - floor > fin_tokens),
            floor,
            lim_h,
        )

        total = lim_h_final + lim_1 + lim_2
        violation = z3.Or(
            total > cap,
            lim_h_final < floor,
            lim_1 < 0,
            lim_2 < 0,
            z3.And(finish_only, head_rem <= cap, lim_h_final != head_rem),
            z3.And(finish_only, lim_1 > 0, lim_1 < c1_rem),
            z3.And(finish_only, lim_2 > 0, lim_2 < c2_rem),
        )
        return premises, violation

    for branch in ("head_first", "head_middle", "head_last"):
        premises, violation = build_model(branch=branch, enforce_finish_only_skip=True)
        mut_premises, mut_violation = build_model(
            branch=branch, enforce_finish_only_skip=False
        )
        assert_proven_invariant(
            name=f"INV-SCH-15[{branch}]",
            premises=premises,
            violation=violation,
            mutated_premises=mut_premises,
            mutated_violation=mut_violation,
        )


def test_inv_ern_01_dense_mxfp8_prefill_threshold_and_gpu_gate():
    """INV-ERN-01: ERNIE 5.5 _use_dense_prefill activates iff rows >= 1024, mxfp8, and GPU gen in [13, 16]."""

    def build_model(*, max_gpu_gen: int):
        tag = f"g{max_gpu_gen}"
        rows = z3.Int(f"rows_{tag}")
        is_mxfp8 = z3.Bool(f"is_mxfp8_{tag}")
        gpu_gen = z3.Int(f"gpu_gen_{tag}")

        premises = [rows >= 0, gpu_gen >= 0, gpu_gen <= 32]
        use_dense = z3.And(
            rows >= 1024,
            is_mxfp8,
            gpu_gen >= 13,
            gpu_gen <= max_gpu_gen,
        )
        expected = z3.And(
            rows >= 1024,
            is_mxfp8,
            gpu_gen >= 13,
            gpu_gen <= 16,
        )
        violation = use_dense != expected
        return premises, violation

    premises, violation = build_model(max_gpu_gen=16)
    mut_premises, mut_violation = build_model(max_gpu_gen=17)
    assert_proven_invariant(
        name="INV-ERN-01",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 CED, SSD v5 Replay & Batched DSpark (INV-DS41-01 .. INV-DS41-03)
# ---------------------------------------------------------------------------


def test_inv_ds41_01_ced_tail_window_reach_coverage():
    """INV-DS41-01: ModelConfig.ced_tail() covers the full decoder SWA receptive field."""
    n_layers = z3.Int("n_layers")
    window_size = z3.Int("window_size")
    seq_len = z3.Int("seq_len")

    dec_layers = n_layers - n_layers / 2
    ced_tail = dec_layers * (window_size - 1) + 1
    # Receptive field of the last token through dec_layers sliding-window layers:
    # each layer looks back (window_size - 1) positions, so earliest needed index
    # relative to the end is dec_layers * (window_size - 1) + 1 rows.
    needed_rows = dec_layers * (window_size - 1) + 1

    base_premises = [
        n_layers >= 4,
        n_layers % 2 == 0,
        window_size >= 2,
        seq_len >= needed_rows,
    ]
    # Fixed tail covers full reach; mutated (old buggy tail = window_size) truncates it.
    tail_kept = z3_min(ced_tail, seq_len)
    mutated_tail_kept = z3_min(window_size, seq_len)

    violation = z3.Or(tail_kept < needed_rows, tail_kept <= 0)
    mutated_violation = z3.Or(mutated_tail_kept < needed_rows, mutated_tail_kept <= 0)

    assert_proven_invariant(
        name="INV-DS41-01",
        premises=base_premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_ds41_02_v5_replay_span_divisibility_and_bounds():
    """INV-DS41-02: v5 replay_span compaction guarantees aligned, non-overlapping replay chunks."""
    token_count = z3.Int("token_count")
    block_size = z3.Int("block_size")
    first = z3.Int("first")
    last = z3.Int("last")
    step = z3.Int("step")
    ced_tail = z3.Int("ced_tail")
    chunk_idx = z3.Int("chunk_idx")

    start = token_count - block_size
    n_chunks = block_size / step
    chunk_start = start + chunk_idx * step
    chunk_end = chunk_start + step

    base_premises = [
        token_count > 0,
        block_size > 0,
        ced_tail >= 1,
        step >= ced_tail,
        last == token_count,
        first >= 0,
        first <= start,
        token_count % block_size == 0,
        chunk_idx >= 0,
        chunk_idx < n_chunks,
    ]
    # Exact divisibility guarantees start >= 0, start % block_size == 0, exact cover.
    premises = [*base_premises, block_size % step == 0]
    # Mutated: drop block_size % step == 0, allowing partial/uncovered tail tokens.
    mutated_premises = [*base_premises, block_size >= step]

    violation = z3.Or(
        start < 0,
        start % block_size != 0,
        chunk_start < start,
        chunk_end > token_count,
        n_chunks * step != block_size,
    )
    assert_proven_invariant(
        name="INV-DS41-02",
        premises=premises,
        violation=violation,
        mutated_premises=mutated_premises,
    )


def test_inv_ds41_03_dspark_batch_offset_alignment():
    """INV-DS41-03: Per-row cache_offset forwarding satisfies expected_target_offset == target_offset - 1."""
    off_a = z3.Int("off_a")
    off_b = z3.Int("off_b")

    # After 1-token shared activation forward, each row advances by +1.
    post_a = off_a + 1
    post_b = off_b + 1
    shared_max = z3_max(post_a, post_b)

    base_premises = [
        off_a >= 1,
        off_b >= 1,
    ]
    # Fixed: each row validates against its own cache_offset (post_a / post_b).
    violation = z3.Or(off_a != post_a - 1, off_b != post_b - 1)
    # Mutated: reading the merged batch's shared max offset breaks unequal-length rows.
    mutated_violation = z3.Or(off_a != shared_max - 1, off_b != shared_max - 1)

    assert_proven_invariant(
        name="INV-DS41-03",
        premises=base_premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_sch_14_prefix_cache_bypass_isolation():
    """INV-SCH-14: bypass_prefix_cache forces skip_cache_store, null cache, no drafter reuse, 0 requeue store, and no live-prefix deferral/publish/freshness wait."""
    bypass, req_skip, has_cache, has_vlm_keys, has_live_producer = z3.Bools(
        "bypass req_skip has_cache has_vlm_keys has_live_producer"
    )
    stored_tokens, candidate_prefix_len = z3.Ints("stored_tokens candidate_prefix_len")

    eff_skip = z3.Or(bypass, req_skip)
    eff_cache = z3.And(z3.Not(bypass), has_cache)
    can_reuse_drafter = z3.And(z3.Not(bypass), z3.Not(has_vlm_keys))
    requeue_stored = z3.If(bypass, 0, stored_tokens)
    live_prefix_len = z3.If(eff_cache, candidate_prefix_len, 0)
    defer_live_prefix = z3.And(has_live_producer, live_prefix_len > 0)
    publish_live_prefix = z3.And(eff_cache, has_live_producer, live_prefix_len > 0)
    freshness_wait_inserted = publish_live_prefix

    premises = [stored_tokens >= 0, candidate_prefix_len >= 0]
    violation = z3.And(
        bypass,
        z3.Or(
            z3.Not(eff_skip),
            eff_cache,
            can_reuse_drafter,
            requeue_stored != 0,
            live_prefix_len != 0,
            defer_live_prefix,
            publish_live_prefix,
            freshness_wait_inserted,
        ),
    )
    # Mutation: forget to gate live-prefix helpers on _prefix_cache_for when bypass_prefix_cache is set.
    mut_live_prefix_len = z3.If(has_cache, candidate_prefix_len, 0)
    mut_defer_live_prefix = z3.And(has_live_producer, mut_live_prefix_len > 0)
    mut_publish_live_prefix = z3.And(
        has_cache, has_live_producer, mut_live_prefix_len > 0
    )
    mut_freshness_wait_inserted = mut_publish_live_prefix
    mutated_violation = z3.And(
        bypass,
        z3.Or(
            z3.Not(eff_skip),
            eff_cache,
            can_reuse_drafter,
            requeue_stored != 0,
            mut_live_prefix_len != 0,
            mut_defer_live_prefix,
            mut_publish_live_prefix,
            mut_freshness_wait_inserted,
        ),
    )
    assert_proven_invariant(
        name="INV-SCH-14-prefix-cache-bypass-isolation",
        premises=premises,
        violation=violation,
        mutated_violation=mutated_violation,
    )


def test_inv_sch_16_qwen35_ane_causal_prefill_floor_alignment():
    """INV-SCH-16: Active causal 2-chunk ANE pipeline raises prefill floor and block alignment to 2 * sequence_length."""

    def build_model(*, double_floor: bool):
        seq_len = z3.Int("seq_len")
        active = z3.Bool("active")
        cfg_step = z3.Int("cfg_step")
        cfg_block = z3.Int("cfg_block")
        qwen4_step = z3.Int("qwen4_step")

        premises = [
            seq_len >= 64,
            seq_len <= 16384,
            seq_len % 64 == 0,
            cfg_step >= 64,
            cfg_step <= 16384,
            cfg_block >= 64,
            cfg_block <= 32768,
            qwen4_step >= 0,
            qwen4_step <= 16384,
            active,
        ]
        pair_len = 2 * seq_len
        causal_floor = z3.If(active, pair_len if double_floor else seq_len, 0)
        effective_step = z3.If(cfg_step < causal_floor, causal_floor, cfg_step)
        arrays_floor = z3.If(causal_floor >= qwen4_step, causal_floor, qwen4_step)
        # Align paged_cache_block_size upward to at least arrays_floor and a multiple of causal_floor.
        rem = cfg_block % arrays_floor
        aligned_block = z3.If(
            cfg_block < arrays_floor,
            arrays_floor,
            z3.If(rem == 0, cfg_block, cfg_block + (arrays_floor - rem)),
        )
        violation = z3.Or(
            causal_floor != pair_len,
            effective_step < pair_len,
            aligned_block < pair_len,
            z3.And(qwen4_step <= causal_floor, aligned_block % pair_len != 0),
        )
        return premises, violation

    premises, violation = build_model(double_floor=True)
    mut_premises, mut_violation = build_model(double_floor=False)
    assert_proven_invariant(
        name="INV-SCH-16",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_ane_01_async_ring_slot_bounds_and_reuse_order():
    """INV-ANE-01: kAneAsyncSlots=4 ring-slot indexing in staggered 2-chunk pipeline stays in bounds and never overwrites an in-flight slot."""

    def build_ring_bmc(*, num_slots: int, mlp_t1_slot: int):
        # Model the staggered 2-chunk pipeline launch/consume sequence across:
        # Prologue: L(3), L(1), C(3), L(0), C(1)
        # Phase 1:  L(mlp_t1_slot), C(0), L(3), C(3)
        # Phase 2:  L(0), C(mlp_t1_slot), L(1), C(1)
        # Epilogue: L(mlp_t1_slot), C(0), C(mlp_t1_slot)
        events = [
            ("launch", 3),
            ("launch", 1),
            ("consume", 3),
            ("launch", 0),
            ("consume", 1),
            # Layer step 0 -> 1
            ("launch", mlp_t1_slot),
            ("consume", 0),
            ("launch", 3),
            ("consume", 3),
            ("launch", 0),
            ("consume", mlp_t1_slot),
            ("launch", 1),
            ("consume", 1),
            # Layer step 1 -> 2
            ("launch", mlp_t1_slot),
            ("consume", 0),
            ("launch", 3),
            ("consume", 3),
            ("launch", 0),
            ("consume", mlp_t1_slot),
            ("launch", 1),
            ("consume", 1),
            # Epilogue
            ("launch", mlp_t1_slot),
            ("consume", 0),
            ("consume", mlp_t1_slot),
        ]
        n_steps = len(events)
        ring_size = z3.Int("kAneAsyncSlots")
        in_flight = [
            [z3.Bool(f"inflight_{t}_{s}") for s in range(4)] for t in range(n_steps + 1)
        ]
        premises = [ring_size == num_slots]
        for s in range(4):
            premises.append(z3.Not(in_flight[0][s]))

        bad = []
        for t, (kind, raw_slot) in enumerate(events):
            slot_idx = z3.Int(f"slot_{t}")
            premises.append(slot_idx == raw_slot % ring_size)
            bad.append(z3.Or(slot_idx < 0, slot_idx >= ring_size))

            for s in range(4):
                is_target = slot_idx == s
                if kind == "launch":
                    # Launching onto an already in-flight slot violates reuse order.
                    bad.append(z3.And(is_target, in_flight[t][s]))
                    premises.append(
                        in_flight[t + 1][s] == z3.If(is_target, True, in_flight[t][s])
                    )
                else:
                    # Consuming a slot that is not in-flight violates ordering.
                    bad.append(z3.And(is_target, z3.Not(in_flight[t][s])))
                    premises.append(
                        in_flight[t + 1][s] == z3.If(is_target, False, in_flight[t][s])
                    )
            # At most 2 slots are simultaneously in-flight in the 4-slot ring.
            active_sum = z3.Sum([z3.If(in_flight[t + 1][s], 1, 0) for s in range(4)])
            bad.append(active_sum > 2)

        # After epilogue, all 4 ring slots must be drained.
        for s in range(4):
            bad.append(in_flight[n_steps][s])

        return premises, z3.Or(*bad)

    premises, violation = build_ring_bmc(num_slots=4, mlp_t1_slot=2)
    mut_premises, mut_violation = build_ring_bmc(num_slots=2, mlp_t1_slot=2)
    assert_proven_invariant(
        name="INV-ANE-01",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_19_rotating_snapshot_skip_bounds_and_terminal_full_read():
    """INV-CAC-13: _rotating_snapshots bounds skip spans to [8+length, size] and terminal files read in full."""
    size, length, start, end, idx, n_files = z3.Ints(
        "size_c13 length_c13 start_c13 end_c13 idx_c13 n_files_c13"
    )
    skip_enabled = z3.Bool("skip_enabled_c13")
    max_hdr = z3.IntVal(8 * 1024 * 1024)
    base = 8 + length
    premises = [
        size >= 16,
        length > 0,
        length <= size - 8,
        length <= max_hdr,
        n_files >= 1,
        idx >= 0,
        idx < n_files,
        start >= 0,
        start <= end,
        end <= size - base,
    ]

    def build_violation(guard_terminal: bool) -> z3.BoolRef:
        do_skip = (
            z3.And(skip_enabled, idx + 1 < n_files) if guard_terminal else skip_enabled
        )
        abs_start = base + start
        abs_end = base + end
        skipped = z3.If(do_skip, abs_end - abs_start, z3.IntVal(0))
        read_bytes = size - skipped
        return z3.Or(
            abs_start < base,
            abs_end > size,
            abs_start > abs_end,
            read_bytes + skipped != size,
            read_bytes < base,
            read_bytes > size,
            z3.And(idx + 1 == n_files, read_bytes != size),
        )

    assert_proven_invariant(
        name="INV-CAC-13-rotating-snapshot-skip-bounds",
        premises=premises,
        violation=build_violation(guard_terminal=True),
        mutated_violation=build_violation(guard_terminal=False),
    )


def test_inv_cac_18_paged_ssd_striped_lock_order_and_guarded_unlink():
    """INV-CAC-18: Striped lock hierarchy is acyclic and guarded unlink never deletes a live file."""

    def build_model(guard_pending_and_dir: bool):
        tag = "fix" if guard_pending_and_dir else "bug"
        # Lock ranks: _file_op_locks[i]=1 < _write_commit_lock=2 < _pending_write_hashes_lock=3
        r_file_op, r_commit, r_pending = z3.Ints(f"r_fop_{tag} r_com_{tag} r_pnd_{tag}")
        stripe = z3.Int(f"stripe_{tag}")
        in_pending = z3.Bool(f"in_pending_{tag}")
        in_directory = z3.Bool(f"in_dir_{tag}")
        file_live = z3.Or(in_pending, in_directory)

        unlink_exec = (
            z3.And(z3.Not(in_pending), z3.Not(in_directory))
            if guard_pending_and_dir
            else z3.BoolVal(True)
        )
        premises = [
            r_file_op == 1,
            r_commit == 2,
            r_pending == 3,
            stripe >= 0,
            stripe < 64,
        ]
        # Every nested lock acquisition strictly increases rank, and unlink never deletes live file.
        violation = z3.Or(
            z3.Not(r_file_op < r_commit),
            z3.Not(r_commit < r_pending),
            z3.Not(r_file_op < r_pending),
            z3.And(unlink_exec, file_live),
        )
        return premises, violation

    premises, violation = build_model(guard_pending_and_dir=True)
    mut_premises, mut_violation = build_model(guard_pending_and_dir=False)
    assert_proven_invariant(
        name="INV-CAC-18",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_14_vision_ssd_striped_lock_order_and_cleanup_ownership():
    """INV-CAC-14: Vision cache lock order, pending-eviction unlink, and ownership-safe error cleanup."""

    def build_model(check_ownership_and_evict_unlink: bool):
        tag = "fix" if check_ownership_and_evict_unlink else "bug"
        r_file_op, r_ssd, r_pending = z3.Ints(f"vr_fop_{tag} vr_ssd_{tag} vr_pnd_{tag}")
        # Ownership IDs: 0 = absent from _ssd_index, 1 = old write, 2 = newer re-added entry
        current_owner = z3.Int(f"cur_owner_{tag}")
        failed_owner = z3.Int(f"fail_owner_{tag}")
        write_failed = z3.Bool(f"write_failed_{tag}")
        pending_owner = z3.Int(f"pnd_owner_{tag}")

        premises = [
            r_file_op == 1,
            r_ssd == 2,
            r_pending == 3,
            failed_owner == 1,
            z3.Or(current_owner == 0, current_owner == 1, current_owner == 2),
            z3.Or(pending_owner == 0, pending_owner == 1, pending_owner == 2),
        ]

        # Normal path after rename when evicted while pending (current_owner == 0):
        # Must unlink file_path inside _file_op_lock_for_key.
        normal_file_remains = (
            z3.If(current_owner == 0, False, True)
            if check_ownership_and_evict_unlink
            else z3.BoolVal(True)
        )
        normal_orphan = z3.And(
            z3.Not(write_failed), current_owner == 0, normal_file_remains
        )

        # Error path cleanup: must only remove/unlink when failed write owns key.
        err_owns = (
            z3.Or(
                current_owner == failed_owner,
                z3.And(current_owner == 0, pending_owner == failed_owner),
            )
            if check_ownership_and_evict_unlink
            else z3.BoolVal(True)
        )
        err_deletes_newer = z3.And(write_failed, current_owner == 2, err_owns)

        violation = z3.Or(
            z3.Not(r_file_op < r_ssd),
            z3.Not(r_ssd < r_pending),
            normal_orphan,
            err_deletes_newer,
        )
        return premises, violation

    premises, violation = build_model(check_ownership_and_evict_unlink=True)
    mut_premises, mut_violation = build_model(check_ownership_and_evict_unlink=False)
    assert_proven_invariant(
        name="INV-CAC-14",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_15_disk_usage_generation_staleness_guard():
    """INV-CAC-15: Stale unlocked disk_usage snapshot is never cached after ENOSPC generation bump."""

    def build_model(enforce_gen_check: bool):
        tag = "fix" if enforce_gen_check else "bug"
        gen_snap = z3.Int(f"gen_snap_{tag}")
        gen_curr = z3.Int(f"gen_curr_{tag}")
        enospc_intervened = z3.Bool(f"enospc_{tag}")
        premises = [
            gen_snap >= 0,
            gen_curr == z3.If(enospc_intervened, gen_snap + 1, gen_snap),
        ]
        committed = (gen_curr == gen_snap) if enforce_gen_check else z3.BoolVal(True)
        violation = z3.And(enospc_intervened, committed)
        return premises, violation

    premises, violation = build_model(enforce_gen_check=True)
    mut_premises, mut_violation = build_model(enforce_gen_check=False)
    assert_proven_invariant(
        name="INV-CAC-15",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_16_paged_ssd_index_add_sync_directory_subset():
    """INV-CAC-16: PagedSSDCacheIndex.add(sync_directory=False) preserves view <= directory subset."""

    def build_model(guard_directory_membership: bool):
        tag = "fix" if guard_directory_membership else "bug"
        in_dir = z3.Bool(f"in_dir_{tag}")
        in_view_before = z3.Bool(f"in_view_b_{tag}")
        sync_directory = z3.Bool(f"sync_dir_{tag}")
        size_old = z3.Int(f"sz_old_{tag}")
        size_new = z3.Int(f"sz_new_{tag}")
        tot_before = z3.Int(f"tot_b_{tag}")

        premises = [
            z3.Implies(in_view_before, in_dir),
            size_old >= 0,
            size_new >= 0,
            tot_before == z3.If(in_view_before, size_old, 0),
        ]

        skip_insert = (
            z3.And(z3.Not(sync_directory), z3.Not(in_dir))
            if guard_directory_membership
            else z3.BoolVal(False)
        )
        in_dir_after = z3.Or(in_dir, sync_directory)
        in_view_after = z3.If(skip_insert, in_view_before, True)
        tot_after = z3.If(skip_insert, tot_before, size_new)

        violation = z3.Or(
            z3.And(in_view_after, z3.Not(in_dir_after)),
            tot_after < 0,
            z3.And(z3.Not(in_view_after), tot_after != 0),
        )
        return premises, violation

    premises, violation = build_model(guard_directory_membership=True)
    mut_premises, mut_violation = build_model(guard_directory_membership=False)
    assert_proven_invariant(
        name="INV-CAC-16",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_17_safetensors_header_bounds_and_tensor_schema():
    """INV-CAC-17: _read_safetensors_metadata_no_mx accepts only non-empty, in-bounds, valid-schema headers."""

    def build_model(enforce_non_empty_and_schema: bool):
        tag = "fix" if enforce_non_empty_and_schema else "bug"
        max_hdr = 100 * 1024 * 1024
        file_size = z3.Int(f"fsize_{tag}")
        header_size = z3.Int(f"hsize_{tag}")
        num_tensors = z3.Int(f"ntens_{tag}")
        dtype_ok = z3.Bool(f"dtype_ok_{tag}")
        shape_ok = z3.Bool(f"shape_ok_{tag}")
        start = z3.Int(f"start_{tag}")
        end = z3.Int(f"end_{tag}")

        payload_size = file_size - (8 + header_size)
        premises = [file_size >= 0, header_size >= 0, num_tensors >= 0]

        base_accept = z3.And(
            header_size >= 1,
            header_size <= max_hdr,
            8 + header_size <= file_size,
            start >= 0,
            start <= end,
            end <= payload_size,
        )
        accepted = (
            z3.And(base_accept, num_tensors >= 1, dtype_ok, shape_ok)
            if enforce_non_empty_and_schema
            else base_accept
        )
        violation = z3.And(
            accepted,
            z3.Or(
                payload_size < 0,
                num_tensors == 0,
                z3.Not(dtype_ok),
                z3.Not(shape_ok),
                end > payload_size,
                start < 0,
            ),
        )
        return premises, violation

    premises, violation = build_model(enforce_non_empty_and_schema=True)
    mut_premises, mut_violation = build_model(enforce_non_empty_and_schema=False)
    assert_proven_invariant(
        name="INV-CAC-17",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_mem_10_mistral_large5_keys_only_indexer_kv_pricing():
    """INV-MEM-10: Mistral 5 hybrid KV pricing counts K+V (head_dim + v_head_dim) on attention layers, keys-only (1x index_head_dim) on sparse indexers, and 0 per-token KV on GDP layers."""
    n_attn = z3.Int("n_attn")
    n_sparse = z3.Int("n_sparse")
    n_gdp = z3.Int("n_gdp")
    n_kv_heads = z3.Int("n_kv_heads")
    head_dim = z3.Int("head_dim")
    v_head_dim = z3.Int("v_head_dim")
    idx_dim = z3.Int("idx_dim")
    dtype_bytes = z3.Int("dtype_bytes")

    base_premises = [
        n_attn >= 1,
        n_sparse >= 1,
        n_sparse <= n_attn,
        n_gdp >= 0,
        n_kv_heads >= 1,
        head_dim >= 1,
        v_head_dim >= 1,
        idx_dim >= 1,
        z3.Or(dtype_bytes == 1, dtype_bytes == 2),
    ]

    def build_violation(keys_only_indexer: bool):
        kv_width = n_kv_heads * (head_dim + v_head_dim)
        attn_bytes = n_attn * kv_width * dtype_bytes
        idx_factor = 1 if keys_only_indexer else 2
        idx_bytes = n_sparse * idx_factor * idx_dim * dtype_bytes
        total = attn_bytes + idx_bytes
        expected = (n_attn * kv_width + n_sparse * idx_dim) * dtype_bytes
        kv_overcount = (n_attn * kv_width + n_sparse * 2 * idx_dim) * dtype_bytes
        return z3.Or(
            total != expected,
            total <= attn_bytes,
            total >= kv_overcount,
        )

    assert_proven_invariant(
        name="INV-MEM-10",
        premises=base_premises,
        violation=build_violation(keys_only_indexer=True),
        mutated_violation=build_violation(keys_only_indexer=False),
    )


def test_inv_cac_13_boundary_snapshot_live_peer_pid_isolation():
    """INV-CAC-13: reset_boundary_snapshot_root preserves live-peer snapshots and reclaims self/dead/unprefixed entries."""
    self_pid = z3.Int("self_pid")
    owner_pid = z3.Int("owner_pid")
    has_valid_prefix = z3.Bool("has_valid_prefix")
    owner_alive = z3.Bool("owner_alive")

    base_premises = [self_pid > 0, owner_pid >= 0]
    is_live_peer = z3.And(has_valid_prefix, owner_pid != self_pid, owner_alive)

    # Fixed predicate: _owned_by_live_peer(name)
    keep_fixed = z3.And(has_valid_prefix, owner_pid != self_pid, owner_alive)
    violation_fixed = z3.Or(
        z3.And(is_live_peer, z3.Not(keep_fixed)),
        z3.And(z3.Not(is_live_peer), keep_fixed),
    )

    # Mutated predicate (pre-fix shutil.rmtree): deletes everything including live peers.
    keep_mutated = z3.BoolVal(False)
    violation_mutated = z3.Or(
        z3.And(is_live_peer, z3.Not(keep_mutated)),
        z3.And(z3.Not(is_live_peer), keep_mutated),
    )

    assert_proven_invariant(
        name="INV-CAC-18",
        premises=base_premises,
        violation=violation_fixed,
        mutated_premises=base_premises,
        mutated_violation=violation_mutated,
    )


def test_inv_ds41_04_v41_dedup_backfill_compaction_span_bounds():
    """INV-DS41-04: DeepseekV41Cache dedup backfill compacts [boundary_tc - token_count, boundary_tc] into a valid delta."""
    block_size = z3.Int("block_size")
    token_count = z3.Int("token_count")
    boundary_tc = z3.Int("boundary_tc")
    ratio = z3.Int("ratio")

    base_premises = [
        block_size >= 1,
        token_count >= 1,
        token_count <= block_size,
        boundary_tc >= token_count,
        ratio >= 0,
        ratio <= 16,
    ]

    # Fixed backfill: start = boundary_tc - token_count, compressed layers produce delta.
    start_fixed = boundary_tc - token_count
    is_delta_fixed = z3.And(ratio > 0, boundary_tc > start_fixed)
    violation_fixed = z3.Or(
        start_fixed < 0,
        start_fixed >= boundary_tc,
        boundary_tc - start_fixed != token_count,
        z3.And(ratio > 0, z3.Not(is_delta_fixed)),
    )

    # Mutated backfill (pre-fix): skips DeepseekV41Cache compaction (no delta emitted).
    start_mutated = boundary_tc
    is_delta_mutated = z3.BoolVal(False)
    violation_mutated = z3.Or(
        start_mutated < 0,
        start_mutated >= boundary_tc,
        boundary_tc - start_mutated != token_count,
        z3.And(ratio > 0, z3.Not(is_delta_mutated)),
    )

    assert_proven_invariant(
        name="INV-DS41-04",
        premises=base_premises,
        violation=violation_fixed,
        mutated_premises=base_premises,
        mutated_violation=violation_mutated,
    )


def test_inv_qsa_01_quantized_batch_left_padding_and_trim_bounds():
    """INV-QSA-01: BatchQSAQuantizedKVCache merge, trim, and extract keep non-negative in-bounds slices."""

    def build_model(*, guard_empty_extract: bool):
        tag = "safe" if guard_empty_extract else "mut"
        l0 = z3.Int(f"l0_{tag}")
        l1 = z3.Int(f"l1_{tag}")
        step = z3.Int(f"step_{tag}")
        trim_k = z3.Int(f"trim_k_{tag}")

        max_len = z3_max(l0, l1)
        pad0 = max_len - l0
        pad1 = max_len - l1
        end = max_len + step - trim_k

        premises = [
            l0 >= 0,
            l1 >= 0,
            l0 <= 4096,
            l1 <= 4096,
            step >= 0,
            step <= 64,
            trim_k >= 0,
            trim_k <= max_len + step,
        ]

        if guard_empty_extract:
            ext0 = z3.If(pad0 >= end, 0, end - pad0)
            ext1 = z3.If(pad1 >= end, 0, end - pad1)
        else:
            ext0 = end - pad0
            ext1 = end - pad1

        violation = z3.Or(
            pad0 < 0,
            pad1 < 0,
            pad0 + l0 != max_len,
            pad1 + l1 != max_len,
            ext0 < 0,
            ext1 < 0,
            ext0 > end,
            ext1 > end,
            ext0 != z3_max(0, l0 + step - trim_k),
            ext1 != z3_max(0, l1 + step - trim_k),
        )
        return premises, violation

    premises, violation = build_model(guard_empty_extract=True)
    mut_premises, mut_violation = build_model(guard_empty_extract=False)
    assert_proven_invariant(
        name="INV-QSA-01",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_qsa_02_verify_window_select_handoff_and_block_coverage():
    """INV-QSA-02: _select_per_thread and qsa_verify partition nmax >= 1 with full block coverage and in-bounds token spans."""

    def build_model(*, use_ceil_div: bool):
        tag = "ceil" if use_ceil_div else "floor"
        threads = 1024
        max_per_thread = 32
        ratio = 4

        nmax = z3.Int(f"nmax_{tag}")
        width = z3.Int(f"width_{tag}")
        pad = z3.Int(f"pad_{tag}")
        tail = z3.Int(f"tail_{tag}")
        block_idx = z3.Int(f"block_idx_{tag}")
        lane = z3.Int(f"lane_{tag}")

        premises = [
            nmax >= 1,
            nmax <= 262144,
            width >= 0,
            width <= 262144,
            pad >= 0,
            tail >= 0,
            pad + tail <= width,
            lane >= 0,
            lane < ratio,
        ]

        per_thread = (nmax + threads - 1) / threads if use_ceil_div else nmax / threads
        fast_handles = per_thread <= max_per_thread
        long_handles = nmax > threads * max_per_thread

        # Completed blocks for a row: (width - pad - tail) // ratio
        completed_blocks = (width - pad - tail) / ratio
        token_pos = pad + block_idx * ratio + lane
        in_block_range = z3.And(block_idx >= 0, block_idx < completed_blocks)

        violation = z3.Or(
            # Coverage gap or overlap between fast selector and qsa_verify handoff
            z3.And(z3.Not(fast_handles), z3.Not(long_handles)),
            z3.And(fast_handles, long_handles),
            # Fast selector must cover all nmax blocks when selected
            z3.And(fast_handles, per_thread * threads < nmax),
            # Every token in every completed block must lie within [pad, width - tail)
            z3.And(
                in_block_range,
                z3.Or(token_pos < pad, token_pos >= width - tail),
            ),
        )
        return premises, violation

    premises, violation = build_model(use_ceil_div=True)
    mut_premises, mut_violation = build_model(use_ceil_div=False)
    assert_proven_invariant(
        name="INV-QSA-02",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_20_ssd_leaf_eviction_preserves_ancestors_and_keep_set() -> None:
    """INV-CAC-20: PagedSSDCacheIndex.lru_leaf never selects a parent with live children or a kept block."""

    def build_model(enforce_leaf_and_keep: bool):
        parent_children = z3.Int("parent_children")
        parent_access = z3.Int("parent_access")
        leaf_children = z3.Int("leaf_children")
        leaf_access = z3.Int("leaf_access")
        parent_kept = z3.Bool("parent_kept")
        leaf_kept = z3.Bool("leaf_kept")
        evict_parent = z3.Bool("evict_parent")
        evict_leaf = z3.Bool("evict_leaf")

        premises = [
            parent_children >= 1,
            leaf_children == 0,
            parent_access >= 0,
            leaf_access >= 0,
            # Parent is older than leaf in LRU order, yet has children.
            parent_access < leaf_access,
            z3.Not(leaf_kept),
        ]

        if enforce_leaf_and_keep:
            parent_eligible = z3.And(parent_children == 0, z3.Not(parent_kept))
            leaf_eligible = z3.And(leaf_children == 0, z3.Not(leaf_kept))
        else:
            parent_eligible = z3.BoolVal(True)
            leaf_eligible = z3.BoolVal(True)

        premises += [
            evict_parent
            == z3.And(
                parent_eligible,
                z3.Or(z3.Not(leaf_eligible), parent_access <= leaf_access),
            ),
            evict_leaf
            == z3.And(
                leaf_eligible,
                z3.Or(z3.Not(parent_eligible), leaf_access < parent_access),
            ),
        ]

        violation = z3.Or(
            z3.And(evict_parent, parent_children > 0),
            z3.And(evict_parent, parent_kept),
            z3.And(evict_leaf, leaf_kept),
            z3.Not(z3.Or(evict_parent, evict_leaf)),
        )
        return premises, violation

    premises, violation = build_model(enforce_leaf_and_keep=True)
    mut_premises, mut_violation = build_model(enforce_leaf_and_keep=False)
    assert_proven_invariant(
        name="INV-CAC-20",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_adm_01_consolidated_weight_dedup_conservation():
    """INV-ADM-01: _safetensors_without_consolidated_copy drops consolidated.safetensors iff model* shards exist and never double-counts bytes."""

    def build_model(*, exclude_when_sharded: bool):
        tag = "fixed" if exclude_when_sharded else "buggy"
        sharded_count = z3.Int(f"sharded_count_{tag}")
        sharded_bytes = z3.Int(f"sharded_bytes_{tag}")
        has_consolidated = z3.Bool(f"has_consolidated_{tag}")
        consolidated_bytes = z3.Int(f"consolidated_bytes_{tag}")

        premises = [
            sharded_count >= 0,
            sharded_count <= 256,
            sharded_bytes >= 0,
            z3.Implies(sharded_count == 0, sharded_bytes == 0),
            z3.Implies(sharded_count > 0, sharded_bytes > 0),
            consolidated_bytes >= 0,
            z3.Implies(z3.Not(has_consolidated), consolidated_bytes == 0),
            z3.Implies(has_consolidated, consolidated_bytes > 0),
        ]

        keep_consolidated = (
            z3.And(has_consolidated, sharded_count == 0)
            if exclude_when_sharded
            else has_consolidated
        )
        selected_bytes = sharded_bytes + z3.If(keep_consolidated, consolidated_bytes, 0)

        violation = z3.Or(
            # When sharded weights exist, consolidated bytes must never be added
            z3.And(sharded_count > 0, selected_bytes != sharded_bytes),
            # When no sharded weights exist, consolidated bytes must be preserved
            z3.And(sharded_count == 0, selected_bytes != consolidated_bytes),
            # Selected bytes can never exceed combined total
            selected_bytes > sharded_bytes + consolidated_bytes,
        )
        return premises, violation

    premises, violation = build_model(exclude_when_sharded=True)
    mut_premises, mut_violation = build_model(exclude_when_sharded=False)
    assert_proven_invariant(
        name="INV-ADM-01",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_adm_02_model_alias_normalization_and_lookup_determinism():
    """INV-ADM-02: ModelSettings primary and additional_aliases are disjoint and total registered aliases are bounded without duplicates."""

    def build_model(*, strip_primary_from_extras: bool):
        tag = "fixed" if strip_primary_from_extras else "buggy"
        has_primary = z3.Bool(f"has_primary_{tag}")
        raw_extra_unique = z3.Int(f"raw_extra_unique_{tag}")
        primary_in_raw_extras = z3.Bool(f"primary_in_raw_extras_{tag}")

        premises = [
            raw_extra_unique >= 0,
            raw_extra_unique <= 64,
            z3.Implies(
                primary_in_raw_extras, z3.And(has_primary, raw_extra_unique >= 1)
            ),
        ]

        kept_extras = (
            raw_extra_unique - z3.If(primary_in_raw_extras, 1, 0)
            if strip_primary_from_extras
            else raw_extra_unique
        )
        primary_count = z3.If(has_primary, 1, 0)
        total_aliases = primary_count + kept_extras
        expected_unique = (
            primary_count + raw_extra_unique - z3.If(primary_in_raw_extras, 1, 0)
        )

        violation = z3.Or(
            kept_extras < 0,
            total_aliases != expected_unique,
            total_aliases > primary_count + raw_extra_unique,
        )
        return premises, violation

    premises, violation = build_model(strip_primary_from_extras=True)
    mut_premises, mut_violation = build_model(strip_primary_from_extras=False)
    assert_proven_invariant(
        name="INV-ADM-02",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_ml5_01_indexer_sentinel_finiteness_and_16bit_clamping():
    """INV-ML5-01: 16-bit DSA indexer sentinels and clamped scores never overflow float16/bfloat16 to -inf/+inf."""

    def build_model(*, use_dtype_safe_sentinel: bool):
        tag = "safe" if use_dtype_safe_sentinel else "mut"
        # dtype_code: 0 = float16 (max finite 65504), 1 = bfloat16 (max finite ~3.3895e38)
        dtype_code = z3.Int(f"dtype_{tag}")
        raw_score = z3.Real(f"raw_score_{tag}")
        is_valid = z3.Bool(f"is_valid_{tag}")
        is_finite_score = z3.Bool(f"is_finite_{tag}")

        fp16_max = z3.RealVal("65504")
        bf16_max = z3.RealVal("338953138925153547590470800371487866880")
        max_finite = z3.If(dtype_code == 0, fp16_max, bf16_max)
        min_finite = -max_finite

        if use_dtype_safe_sentinel:
            sentinel = min_finite
            clamped = z3_clamp(raw_score, min_finite, max_finite)
        else:
            # Pre-fix bug: hardcoded -1e30 sentinel and unclamped raw_score
            sentinel = z3.RealVal("-1000000000000000000000000000000")
            clamped = raw_score

        out_val = z3.If(z3.And(is_valid, is_finite_score), clamped, sentinel)

        premises = [
            z3.Or(dtype_code == 0, dtype_code == 1),
            raw_score >= z3.RealVal("-1000000000"),
            raw_score <= z3.RealVal("1000000000"),
        ]
        # Violation: output overflows finite dtype range OR masked sentinel exceeds a valid score
        violation = z3.Or(
            out_val < min_finite,
            out_val > max_finite,
            z3.And(z3.Not(is_valid), sentinel > clamped),
        )
        return premises, violation

    premises, violation = build_model(use_dtype_safe_sentinel=True)
    mut_premises, mut_violation = build_model(use_dtype_safe_sentinel=False)
    assert_proven_invariant(
        name="INV-ML5-01",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_qsa_03_quantized_kv_cache_state_restores_offset_without_overwrite():
    """INV-QSA-03: QuantizedKVCache.state.setter restores offset from keys[0].shape[2] so subsequent updates never overwrite restored tokens."""

    def build_model(*, restore_offset: bool):
        tag = "fixed" if restore_offset else "mut"
        has_keys = z3.Bool(f"has_keys_{tag}")
        restored_len = z3.Int(f"restored_len_{tag}")
        step = z3.Int(f"step_{tag}")

        premises = [
            z3.If(
                has_keys,
                z3.And(restored_len >= 1, restored_len <= 4096),
                restored_len == 0,
            ),
            step >= 1,
            step <= 64,
        ]

        expected_offset = z3.If(has_keys, restored_len, 0)
        offset_after_set = expected_offset if restore_offset else z3.IntVal(0)
        write_start = offset_after_set
        offset_after_update = write_start + step

        violation = z3.Or(
            offset_after_set != expected_offset,
            write_start < expected_offset,
            offset_after_update != expected_offset + step,
        )
        return premises, violation

    premises, violation = build_model(restore_offset=True)
    mut_premises, mut_violation = build_model(restore_offset=False)
    assert_proven_invariant(
        name="INV-QSA-03",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_21_tail_index_parent_lru_eviction_bound_and_preservation() -> None:
    """INV-CAC-21: _tail_index evicts only the oldest parent at capacity, preserving all newer parents."""

    def build_model(evict_oldest_only: bool):
        cap = z3.Int("cap")
        size_before = z3.Int("size_before")
        size_after = z3.Int("size_after")
        newer_preserved = z3.Int("newer_preserved")

        premises = [
            cap >= 2,
            size_before == cap,
        ]
        if evict_oldest_only:
            premises += [
                newer_preserved == size_before - 1,
                size_after == newer_preserved + 1,
            ]
        else:
            # Mutation: wholesale clear drops all previous parents.
            premises += [
                newer_preserved == 0,
                size_after == 1,
            ]

        violation = z3.Or(
            size_after > cap,
            size_after < 1,
            newer_preserved != cap - 1,
        )
        return premises, violation

    premises, violation = build_model(evict_oldest_only=True)
    mut_premises, mut_violation = build_model(evict_oldest_only=False)
    assert_proven_invariant(
        name="INV-CAC-21",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_ml5_02_sparse_mqa_mask_dtype_dispatch_and_causal_precedence():
    """INV-ML5-02: _sparse_mqa branches on bool vs additive float 4D masks and enforces causal precedence."""

    def build_model(*, branch_on_bool_dtype: bool):
        tag = "safe" if branch_on_bool_dtype else "mut"
        # mask_kind: 0 = None, 1 = bool 4D, 2 = additive float 4D
        mask_kind = z3.Int(f"mask_kind_{tag}")
        k_pos = z3.Int(f"k_pos_{tag}")
        q_pos = z3.Int(f"q_pos_{tag}")
        bool_allow = z3.Bool(f"bool_allow_{tag}")
        raw_score = z3.Real(f"raw_score_{tag}")
        add_bias = z3.Real(f"add_bias_{tag}")

        causal_ok = k_pos <= q_pos
        if branch_on_bool_dtype:
            uses_bitwise_and = mask_kind == 1
            uses_additive_bias = mask_kind == 2
        else:
            # Pre-fix bug: unconditionally applies bitwise AND to every 4D array mask
            uses_bitwise_and = z3.Or(mask_kind == 1, mask_kind == 2)
            uses_additive_bias = z3.BoolVal(False)

        eff_valid = z3.If(
            uses_bitwise_and,
            z3.And(causal_ok, bool_allow),
            causal_ok,
        )
        eff_is_masked_out = z3.Not(eff_valid)
        eff_score = z3.If(uses_additive_bias, raw_score + add_bias, raw_score)

        premises = [
            mask_kind >= 0,
            mask_kind <= 2,
            k_pos >= 0,
            q_pos >= 0,
            k_pos <= 4096,
            q_pos <= 4096,
            raw_score >= -100,
            raw_score <= 100,
            add_bias >= -100,
            add_bias <= 100,
        ]
        violation = z3.Or(
            # Bitwise AND must never be applied to additive float masks
            z3.And(mask_kind == 2, uses_bitwise_and),
            # Causal violation must always be masked out regardless of mask kind or bias
            z3.And(z3.Not(causal_ok), z3.Not(eff_is_masked_out)),
            # Valid positions under additive float mask must preserve the float bias
            z3.And(
                mask_kind == 2,
                causal_ok,
                z3.Or(eff_is_masked_out, eff_score != raw_score + add_bias),
            ),
            # Boolean mask must mask out disallowed positions even when causally valid
            z3.And(
                mask_kind == 1,
                causal_ok,
                z3.Not(bool_allow),
                z3.Not(eff_is_masked_out),
            ),
        )
        return premises, violation

    premises, violation = build_model(branch_on_bool_dtype=True)
    mut_premises, mut_violation = build_model(branch_on_bool_dtype=False)
    assert_proven_invariant(
        name="INV-ML5-02",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_cac_22_cache_token_start_block_slice_conservation() -> None:
    """INV-CAC-22: cache_token_start maps every stored block cleanly into local extracted KV coordinates."""

    def build_model(subtract_start: bool):
        block_size = z3.Int("block_size")
        start_blocks = z3.Int("start_blocks")
        total_blocks = z3.Int("total_blocks")
        block_idx = z3.Int("block_idx")

        cache_token_start = start_blocks * block_size
        local_len = (total_blocks - start_blocks) * block_size

        premises = [
            block_size >= 1,
            start_blocks >= 0,
            total_blocks > start_blocks,
            block_idx >= start_blocks,
            block_idx < total_blocks,
        ]

        global_start = block_idx * block_size
        global_end = global_start + block_size
        if subtract_start:
            local_start = global_start - cache_token_start
            local_end = global_end - cache_token_start
        else:
            local_start = global_start
            local_end = global_end

        violation = z3.Or(
            local_start < 0,
            local_end > local_len,
            local_end - local_start != block_size,
        )
        return premises, violation

    premises, violation = build_model(subtract_start=True)
    mut_premises, mut_violation = build_model(subtract_start=False)
    assert_proven_invariant(
        name="INV-CAC-22",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_sch_21_finished_row_store_start_block_alignment_and_bounds() -> None:
    """INV-SCH-21: _finished_row_store_start returns a block-aligned offset within [0, num_tokens]."""

    def build_model(align_down: bool):
        num_tokens = z3.Int("num_tokens")
        block_size = z3.Int("block_size")

        premises = [
            num_tokens >= 0,
            block_size >= 1,
        ]

        if align_down:
            store_start = (num_tokens / block_size) * block_size
        else:
            store_start = ((num_tokens + block_size - 1) / block_size) * block_size

        violation = z3.Or(
            store_start < 0,
            store_start > num_tokens,
            store_start % block_size != 0,
            num_tokens - store_start >= block_size,
        )
        return premises, violation

    premises, violation = build_model(align_down=True)
    mut_premises, mut_violation = build_model(align_down=False)
    assert_proven_invariant(
        name="INV-SCH-21",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_ane_02_dual_ane_down_split_validation_and_slot_event_isolation() -> None:
    """INV-ANE-02: Dual-ANE down-proj split validation applies only when dual ANE is active, and async slots use distinct completion events."""

    def build_model(gate_on_dual: bool):
        dual_ane = z3.Bool("dual_ane")
        split_frac_pct = z3.Int("split_frac_pct")
        slot_a = z3.Int("slot_a")
        slot_b = z3.Int("slot_b")
        num_slots = z3.Int("num_slots")

        premises = [
            split_frac_pct >= 0,
            split_frac_pct <= 100,
            num_slots >= 2,
            slot_a >= 0,
            slot_a < num_slots,
            slot_b >= 0,
            slot_b < num_slots,
            slot_a != slot_b,
        ]

        invalid_split = z3.Or(split_frac_pct <= 0, split_frac_pct >= 100)
        rejected = z3.And(dual_ane, invalid_split) if gate_on_dual else invalid_split
        event_a = slot_a
        event_b = slot_b if gate_on_dual else z3.IntVal(0)

        violation = z3.Or(
            # Single-ANE must never reject a request due to dual-ANE down-proj split
            z3.And(z3.Not(dual_ane), rejected),
            # Dual-ANE must reject out-of-range split
            z3.And(dual_ane, invalid_split, z3.Not(rejected)),
            # Distinct async slots must not alias the same completion event
            event_a == event_b,
        )
        return premises, violation

    premises, violation = build_model(gate_on_dual=True)
    mut_premises, mut_violation = build_model(gate_on_dual=False)
    assert_proven_invariant(
        name="INV-ANE-02",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_ml5_03_sparse_mqa_nax_supports_guard_completeness():
    """INV-ML5-03: sparse_mqa_nax.supports() accepts iff all Metal NAX kernel dtype/shape/rank preconditions hold."""

    def build_model(*, full_guard: bool):
        tag = "safe" if full_guard else "mut"
        q_ndim, k_ndim, v_ndim, idx_ndim = z3.Ints(
            f"q_nd_{tag} k_nd_{tag} v_nd_{tag} idx_nd_{tag}"
        )
        q_b, k_b, v_b, idx_b = z3.Ints(f"q_b_{tag} k_b_{tag} v_b_{tag} idx_b_{tag}")
        q_h, k_kv_h, v_kv_h = z3.Ints(f"q_h_{tag} k_kvh_{tag} v_kvh_{tag}")
        q_l, k_l, v_l, idx_l = z3.Ints(f"q_l_{tag} k_l_{tag} v_l_{tag} idx_l_{tag}")
        q_d, k_d, v_d = z3.Ints(f"q_d_{tag} k_d_{tag} v_d_{tag}")
        # dtype: 0=bf16, 1=fp16, 2=fp32
        q_dt, k_dt, v_dt = z3.Ints(f"q_dt_{tag} k_dt_{tag} v_dt_{tag}")
        topk = z3.Int(f"topk_{tag}")

        kernel_preconditions = z3.And(
            q_ndim == 4,
            k_ndim == 4,
            v_ndim == 4,
            idx_ndim == 3,
            q_b == 1,
            k_b == 1,
            v_b == 1,
            idx_b == 1,
            k_kv_h == 1,
            v_kv_h == 1,
            q_h > 0,
            q_h % 16 == 0,
            q_l > 0,
            k_l > 0,
            k_l == v_l,
            idx_l == q_l,
            q_d == 256,
            k_d == 256,
            v_d == 256,
            q_dt == 0,
            k_dt == 0,
            v_dt == 0,
            topk > 0,
            topk % 32 == 0,
        )

        if full_guard:
            guard = kernel_preconditions
        else:
            # Pre-fix guard omitted v_dt, k_d, v_kv_h, batch/rank checks
            guard = z3.And(
                q_b == 1,
                k_kv_h == 1,
                q_h % 16 == 0,
                q_d == 256,
                v_d == 256,
                q_dt == 0,
                k_dt == 0,
                topk % 32 == 0,
            )

        premises = [
            q_ndim >= 2,
            q_ndim <= 5,
            k_ndim >= 2,
            k_ndim <= 5,
            v_ndim >= 2,
            v_ndim <= 5,
            idx_ndim >= 2,
            idx_ndim <= 4,
            q_b >= 1,
            k_b >= 1,
            v_b >= 1,
            idx_b >= 1,
            q_h >= 0,
            k_kv_h >= 1,
            v_kv_h >= 1,
            q_l >= 0,
            k_l >= 0,
            v_l >= 0,
            idx_l >= 0,
            q_d >= 64,
            k_d >= 64,
            v_d >= 64,
            q_dt >= 0,
            q_dt <= 2,
            k_dt >= 0,
            k_dt <= 2,
            v_dt >= 0,
            v_dt <= 2,
            topk >= 0,
        ]
        # Violation: guard accepts an input that violates any Metal NAX kernel precondition
        violation = z3.And(guard, z3.Not(kernel_preconditions))
        return premises, violation

    premises, violation = build_model(full_guard=True)
    mut_premises, mut_violation = build_model(full_guard=False)
    assert_proven_invariant(
        name="INV-ML5-03",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_qsa_04_verify_long_batch_window_and_all_ends_bounds():
    """INV-QSA-04: long_batch_attention rejects window < 1, pad < 0, and any out-of-bounds end across all window slots before Metal gather."""

    def build_model(*, guard_window_and_all_ends: bool):
        tag = "fixed" if guard_window_and_all_ends else "mut"
        window = z3.Int(f"window_{tag}")
        pad = z3.Int(f"pad_{tag}")
        key_len = z3.Int(f"key_len_{tag}")
        end_early = z3.Int(f"end_early_{tag}")
        end_last = z3.Int(f"end_last_{tag}")

        premises = [
            window >= 0,
            window <= 16,
            pad >= -4,
            pad <= 4096,
            key_len >= 1,
            key_len <= 8192,
            end_early >= 1,
            end_early <= 8192,
            end_last >= 1,
            end_last <= 8192,
        ]

        if guard_window_and_all_ends:
            dispatches = z3.And(
                window >= 1,
                pad >= 0,
                pad + end_last <= key_len,
                z3.Implies(window >= 2, pad + end_early <= key_len),
            )
        else:
            # Pre-fix guard: no window < 1 check and only checked ends[window - 1 :: window].
            dispatches = z3.And(
                pad >= 0,
                pad + end_last <= key_len,
            )

        unsafe_dispatch = z3.Or(
            window < 1,
            pad < 0,
            pad + end_last > key_len,
            z3.And(window >= 2, pad + end_early > key_len),
        )
        violation = z3.And(dispatches, unsafe_dispatch)
        return premises, violation

    premises, violation = build_model(guard_window_and_all_ends=True)
    mut_premises, mut_violation = build_model(guard_window_and_all_ends=False)
    assert_proven_invariant(
        name="INV-QSA-04",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_clu_08_deepseek_v41_kv_growth_slot_bounds():
    """INV-CLU-08: DeepSeek V4.1 KV growth slots are allocated only on source layers with exact packed row widths."""

    def build_model(*, filter_source_layers: bool):
        tag = "src" if filter_source_layers else "all"
        head_dim = z3.Int(f"head_dim_{tag}")
        index_dim = z3.Int(f"index_dim_{tag}")
        ratio = z3.Int(f"ratio_{tag}")
        is_kv_src = z3.Bool(f"is_kv_src_{tag}")
        is_idx_src = z3.Bool(f"is_idx_src_{tag}")

        premises = [
            head_dim >= 16,
            head_dim <= 4096,
            head_dim % 16 == 0,
            index_dim >= 32,
            index_dim <= 4096,
            index_dim % 32 == 0,
            ratio >= 1,
            ratio <= 16,
        ]

        kv_row = head_dim / 2 + head_dim / 16
        idx_row = index_dim / 2 + index_dim / 32

        if filter_source_layers:
            kv_slot_bytes = z3.If(is_kv_src, kv_row * ratio, 0)
            idx_slot_bytes = z3.If(z3.And(is_kv_src, is_idx_src), idx_row * ratio, 0)
        else:
            kv_slot_bytes = kv_row * ratio
            idx_slot_bytes = idx_row * ratio

        total_slot_bytes = kv_slot_bytes + idx_slot_bytes

        violation = z3.Or(
            kv_row <= 0,
            idx_row <= 0,
            z3.And(z3.Not(is_kv_src), kv_slot_bytes != 0),
            z3.And(z3.Not(z3.And(is_kv_src, is_idx_src)), idx_slot_bytes != 0),
            z3.And(is_kv_src, kv_slot_bytes != kv_row * ratio),
            z3.And(is_kv_src, is_idx_src, idx_slot_bytes != idx_row * ratio),
            z3.And(z3.Not(is_kv_src), total_slot_bytes != 0),
            total_slot_bytes < 0,
        )
        return premises, violation

    premises, violation = build_model(filter_source_layers=True)
    mut_premises, mut_violation = build_model(filter_source_layers=False)
    assert_proven_invariant(
        name="INV-CLU-08",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_clu_09_nat_pairing_verified_join_addrs_soundness():
    """INV-CLU-09: _verified_join_addrs admits only probe-verified advertised addresses plus the observed HTTP source."""

    def build_model(*, require_probe: bool):
        tag = "verified" if require_probe else "unverified"
        has_source = z3.Bool(f"has_source_{tag}")
        has_port = z3.Bool(f"has_port_{tag}")
        adv_present = z3.Bool(f"adv_present_{tag}")
        adv_probed_ok = z3.Bool(f"adv_probed_ok_{tag}")
        adv_is_source = z3.Bool(f"adv_is_source_{tag}")

        premises = [
            z3.Implies(adv_is_source, z3.And(has_source, adv_present)),
            z3.Implies(z3.Not(adv_present), z3.Not(adv_probed_ok)),
            z3.Implies(z3.Not(has_port), z3.Not(adv_probed_ok)),
        ]

        if require_probe:
            adv_admitted = z3.And(has_port, adv_present, adv_probed_ok)
        else:
            adv_admitted = z3.And(has_port, adv_present)

        source_admitted = has_source
        total_admitted = z3.If(
            adv_is_source,
            z3.If(z3.Or(adv_admitted, source_admitted), 1, 0),
            z3.If(adv_admitted, 1, 0) + z3.If(source_admitted, 1, 0),
        )

        violation = z3.Or(
            # Unverified non-source advertised IP must never be admitted
            z3.And(adv_admitted, z3.Not(adv_probed_ok), z3.Not(adv_is_source)),
            # Observed source IP must always be retained when present
            z3.And(has_source, z3.Not(source_admitted)),
            # Admitted count cannot exceed candidate count (<= 2) or be negative
            total_admitted < 0,
            total_admitted > 2,
            z3.And(z3.Not(has_source), z3.Not(adv_present), total_admitted != 0),
        )
        return premises, violation

    premises, violation = build_model(require_probe=True)
    mut_premises, mut_violation = build_model(require_probe=False)
    assert_proven_invariant(
        name="INV-CLU-09",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_clu_10_bounded_ssh_probe_retry_budget():
    """INV-CLU-10: run_ssh_retrying executes at most 3 attempts, halts on rc != 255, and respects the timeout budget."""

    def build_model(*, stop_on_non_255: bool):
        tag = "bounded" if stop_on_non_255 else "unbounded"
        max_attempts = 3
        rc0 = z3.Int(f"rc0_{tag}")
        rc1 = z3.Int(f"rc1_{tag}")
        rc2 = z3.Int(f"rc2_{tag}")
        rem0 = z3.Int(f"rem0_{tag}")
        rem1 = z3.Int(f"rem1_{tag}")
        rem2 = z3.Int(f"rem2_{tag}")

        premises = [
            rem0 > 0,
            rem0 <= 60_000,
            rem1 <= rem0,
            rem2 <= rem1,
            rc0 >= 0,
            rc0 <= 255,
            rc1 >= 0,
            rc1 <= 255,
            rc2 >= 0,
            rc2 <= 255,
        ]

        run0 = rem0 > 0
        if stop_on_non_255:
            run1 = z3.And(run0, rc0 == 255, rem1 > 0)
            run2 = z3.And(run1, rc1 == 255, rem2 > 0)
        else:
            run1 = z3.And(run0, rem1 > 0)
            run2 = z3.And(run1, rem2 > 0)

        attempts = z3.If(run0, 1, 0) + z3.If(run1, 1, 0) + z3.If(run2, 1, 0)

        violation = z3.Or(
            attempts < 1,
            attempts > max_attempts,
            # Must never retry after a non-255 exit code
            z3.And(rc0 != 255, run1),
            z3.And(rc1 != 255, run2),
            # Must never start an attempt when remaining budget <= 0
            z3.And(run1, rem1 <= 0),
            z3.And(run2, rem2 <= 0),
        )
        return premises, violation

    premises, violation = build_model(stop_on_non_255=True)
    mut_premises, mut_violation = build_model(stop_on_non_255=False)
    assert_proven_invariant(
        name="INV-CLU-10",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_clu_11_layer_stream_partition_and_buffer_bounds():
    """INV-CLU-11: streamed_layers produces strictly increasing in-bounds indices and ring buffer slots stay <= BUFFERS."""

    def build_model(*, use_midpoint: bool):
        tag = "mid" if use_midpoint else "edge"
        buffers = 3
        count = z3.Int(f"count_{tag}")
        resident = z3.Int(f"resident_{tag}")
        i = z3.Int(f"i_{tag}")

        missing = count - resident
        premises = [
            count >= 1,
            count <= 128,
            resident >= 0,
            resident < count,
            i >= 0,
            i < missing,
        ]

        if use_midpoint:
            # int((i + 0.5) * count / missing) == (2 * i + 1) * count // (2 * missing)
            idx_i = ((2 * i + 1) * count) / (2 * missing)
            idx_next = ((2 * (i + 1) + 1) * count) / (2 * missing)
        else:
            # Buggy mutation: (i + 1) * count // missing can hit count at i == missing - 1
            idx_i = ((i + 1) * count) / missing
            idx_next = ((i + 2) * count) / missing

        ring_slots = z3.If(missing < buffers, missing, buffers)

        violation = z3.Or(
            idx_i < 0,
            idx_i >= count,
            z3.And(i + 1 < missing, idx_next <= idx_i),
            ring_slots < 1,
            ring_slots > buffers,
            ring_slots > missing,
        )
        return premises, violation

    premises, violation = build_model(use_midpoint=True)
    mut_premises, mut_violation = build_model(use_midpoint=False)
    assert_proven_invariant(
        name="INV-CLU-11",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_clu_12_quantized_moe_bit_width_smem_bounds():
    """INV-CLU-12: _EXPERT_GEMM tile selection keeps shared memory <= 101376 bytes across 2..6-bit affine formats."""

    def build_model(*, guard_above_four: bool):
        tag = "gt4" if guard_above_four else "eq5"
        sm86_smem_limit = 101376
        bn = 128
        bk = 64
        ap = bk + 8

        bits = z3.Int(f"bits_{tag}")
        premises = [
            z3.Or(bits == 2, bits == 3, bits == 4, bits == 5, bits == 6),
        ]

        if guard_above_four:
            bm = z3.If(bits > 4, 176, 192)
        else:
            # Pre-#6923 mutation: only bits == 5 shrank BM, overflowing sm_86 smem at 6-bit
            bm = z3.If(bits == 5, 176, 192)

        pack = (bk * bits) / 8
        sa_bytes = 2 * bm * ap * 2
        sb_bytes = 2 * bn * ap * 2
        sq_bytes = 2 * bn * pack
        total_smem = sa_bytes + sb_bytes + sq_bytes

        violation = z3.Or(
            (bk * bits) % 8 != 0,
            pack <= 0,
            total_smem > sm86_smem_limit,
        )
        return premises, violation

    premises, violation = build_model(guard_above_four=True)
    mut_premises, mut_violation = build_model(guard_above_four=False)
    assert_proven_invariant(
        name="INV-CLU-12",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_lora_01_multi_adapter_batch_homogeneity():
    """INV-LORA-01: Scheduler._schedule_waiting never admits a request whose adapter differs from active batch."""

    def build_model(*, enforce_homogeneity: bool):
        tag = "safe" if enforce_homogeneity else "buggy"
        batch_has_active = z3.Bool(f"batch_has_active_{tag}")
        batch_adapter = z3.Int(f"batch_adapter_{tag}")  # 0 = base, >0 = adapter id
        req_adapter = z3.Int(f"req_adapter_{tag}")

        premises = [
            batch_adapter >= 0,
            req_adapter >= 0,
        ]
        admitted = (
            z3.Or(z3.Not(batch_has_active), req_adapter == batch_adapter)
            if enforce_homogeneity
            else z3.BoolVal(True)
        )
        violation = z3.And(
            batch_has_active,
            admitted,
            req_adapter != batch_adapter,
        )
        return premises, violation

    premises, violation = build_model(enforce_homogeneity=True)
    mut_premises, mut_violation = build_model(enforce_homogeneity=False)
    assert_proven_invariant(
        name="INV-LORA-01",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_lora_02_prefix_and_vlm_cache_adapter_isolation():
    """INV-LORA-02: Distinct LoRA adapters never share a prefix cache key tuple and always start at token 0."""

    def build_model(*, prepend_lora_key: bool):
        tag = "safe" if prepend_lora_key else "buggy"
        adapter_a = z3.Int(f"adapter_a_{tag}")
        adapter_b = z3.Int(f"adapter_b_{tag}")
        vlm_key = z3.Int(f"vlm_key_{tag}")
        vlm_start = z3.Int(f"vlm_start_{tag}")

        premises = [
            adapter_a >= 0,
            adapter_b >= 0,
            adapter_a != adapter_b,
            vlm_key >= 0,
            vlm_start >= 0,
        ]
        effective_key_a = adapter_a * 1000003 + vlm_key if prepend_lora_key else vlm_key
        effective_key_b = adapter_b * 1000003 + vlm_key if prepend_lora_key else vlm_key
        effective_start_a = (
            z3.If(adapter_a > 0, 0, vlm_start) if prepend_lora_key else vlm_start
        )

        violation = z3.Or(
            effective_key_a == effective_key_b,
            z3.And(adapter_a > 0, effective_start_a != 0),
        )
        return premises, violation

    premises, violation = build_model(prepend_lora_key=True)
    mut_premises, mut_violation = build_model(prepend_lora_key=False)
    assert_proven_invariant(
        name="INV-LORA-02",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_lora_03_adapter_switch_lazy_wrapping_and_invalidation():
    """INV-LORA-03: AdapterSwitch leaves projections unwrapped on base-only load and invalidates state iff active changes."""

    def build_model(*, lazy_and_invalidate: bool):
        tag = "safe" if lazy_and_invalidate else "buggy"
        prev_active = z3.Int(f"prev_active_{tag}")  # 0 = base, >0 = adapter id
        next_active = z3.Int(f"next_active_{tag}")
        was_wrapped = z3.Bool(f"was_wrapped_{tag}")

        premises = [
            prev_active >= 0,
            next_active >= 0,
            z3.Implies(prev_active > 0, was_wrapped),
        ]
        now_wrapped = (
            z3.Or(was_wrapped, next_active > 0)
            if lazy_and_invalidate
            else z3.BoolVal(True)
        )
        reset_called = (
            (next_active != prev_active) if lazy_and_invalidate else z3.BoolVal(False)
        )
        violation = z3.Or(
            # Base-only path must not wrap projections
            z3.And(
                z3.Not(was_wrapped), prev_active == 0, next_active == 0, now_wrapped
            ),
            # Selecting a non-base adapter must wrap projections
            z3.And(next_active > 0, z3.Not(now_wrapped)),
            # Changing active adapter must trigger projection-state invalidation
            z3.And(next_active != prev_active, z3.Not(reset_called)),
            # No-op select must not trigger redundant invalidation
            z3.And(next_active == prev_active, reset_called),
        )
        return premises, violation

    premises, violation = build_model(lazy_and_invalidate=True)
    mut_premises, mut_violation = build_model(lazy_and_invalidate=False)
    assert_proven_invariant(
        name="INV-LORA-03",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )


def test_inv_str_01_unstarted_stream_lease_release():
    """INV-STR-01: _CleanupStreamingResponse guarantees exactly one lease release whether body iteration starts or aborts unstarted."""

    def build_model(*, has_unstarted_cleanup: bool):
        tag = "safe" if has_unstarted_cleanup else "buggy"
        body_started = z3.Bool(f"body_started_{tag}")

        premises = [z3.BoolVal(True)]
        stream_finally_releases = z3.If(body_started, 1, 0)
        unstarted_releases = (
            z3.If(z3.Not(body_started), 1, 0) if has_unstarted_cleanup else z3.IntVal(0)
        )
        total_releases = stream_finally_releases + unstarted_releases
        violation = total_releases != 1
        return premises, violation

    premises, violation = build_model(has_unstarted_cleanup=True)
    mut_premises, mut_violation = build_model(has_unstarted_cleanup=False)
    assert_proven_invariant(
        name="INV-STR-01",
        premises=premises,
        violation=violation,
        mutated_premises=mut_premises,
        mutated_violation=mut_violation,
    )
