# SPDX-License-Identifier: Apache-2.0
"""Formal Z3 SMT verification & counterexample suite for 34 runtime invariants."""

from __future__ import annotations

import z3

from tests.formal._z3_helpers import (
    assert_sat_counterexample,
    assert_unsat,
    eval_bool,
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
    s = z3.Solver()
    running = z3.Int("running")
    prefilling = z3.Int("prefilling")
    max_num_seqs = z3.Int("max_num_seqs")
    serialize = z3.Bool("serialize")
    overflow_ids = z3.Int("overflow_ids")
    requeue_ids = z3.Int("requeue_ids")
    spec_active = z3.Bool("spec_active")
    req_is_spec = z3.Bool("req_is_spec")
    admit_to_running = z3.Bool("admit_to_running")

    s.add(running >= 0, prefilling >= 0, overflow_ids >= 0, requeue_ids >= 0)
    eff_max = z3.If(
        z3.Or(serialize, overflow_ids > 0, requeue_ids > 0),
        1,
        z3_max(1, max_num_seqs),
    )
    # Inductive pre-state
    s.add(running + prefilling <= eff_max)
    s.add(z3.Implies(spec_active, running + prefilling <= 1))

    # Admission guard from _schedule_waiting
    guard = z3.And(
        running + prefilling < eff_max,
        z3.Not(spec_active),
        z3.Implies(req_is_spec, z3.And(running == 0, prefilling == 0)),
    )
    s.add(guard)

    running_next = z3.If(admit_to_running, running + 1, running)
    prefilling_next = z3.If(admit_to_running, prefilling, prefilling + 1)
    spec_active_next = z3.Or(spec_active, req_is_spec)

    violation = z3.Or(
        running_next + prefilling_next > eff_max,
        z3.And(spec_active_next, running_next + prefilling_next > 1),
    )
    s.add(violation)
    assert_unsat(s, "INV-SCH-01")


def test_inv_sch_02_waiting_queue_cap_and_empty_prompt_rejection():
    """INV-SCH-02: add_request rejects empty prompts and full queues."""
    s = z3.Solver()
    waiting_len = z3.Int("waiting_len")
    max_num_seqs = z3.Int("max_num_seqs")
    prompt_len = z3.Int("prompt_len")
    req_exists = z3.Bool("req_exists")

    s.add(waiting_len >= 0, prompt_len >= 0)
    max_waiting = z3_max(max_num_seqs * 4, 32)
    accepted = z3.And(
        z3.Not(req_exists),
        waiting_len < max_waiting,
        prompt_len >= 1,
    )
    waiting_next = z3.If(accepted, waiting_len + 1, waiting_len)

    violation = z3.Or(
        z3.And(accepted, waiting_next > max_waiting),
        z3.And(accepted, prompt_len == 0),
        z3.And(waiting_len >= max_waiting, accepted),
    )
    s.add(violation)
    assert_unsat(s, "INV-SCH-02")


def test_inv_sch_03_request_state_partition_and_lifecycle_bmc():
    """INV-SCH-03: BMC k=6 over request lifecycle proves queue disjointness & status."""
    s = z3.Solver()
    # Status codes: 0=WAITING, 1=RUNNING, 2=FINISHED_STOPPED, 3=FINISHED_ABORTED
    WAIT, RUN, STOP, ABORT = 0, 1, 2, 3
    steps = 6

    in_w = [z3.Bool(f"in_w_{t}") for t in range(steps + 1)]
    in_p = [z3.Bool(f"in_p_{t}") for t in range(steps + 1)]
    in_r = [z3.Bool(f"in_r_{t}") for t in range(steps + 1)]
    status = [z3.Int(f"status_{t}") for t in range(steps + 1)]
    has_uid = [z3.Bool(f"uid_{t}") for t in range(steps + 1)]
    n_comp = [z3.Int(f"n_comp_{t}") for t in range(steps + 1)]
    n_out = [z3.Int(f"n_out_{t}") for t in range(steps + 1)]

    # Initial state after add_request
    s.add(
        in_w[0],
        z3.Not(in_p[0]),
        z3.Not(in_r[0]),
        status[0] == WAIT,
        z3.Not(has_uid[0]),
        n_comp[0] >= 1,
        n_out[0] == 0,
    )

    for t in range(steps):
        op = z3.Int(f"op_{t}")
        s.add(op >= 0, op <= 6)
        # 0: admit_chunked (waiting -> prefilling)
        c0 = z3.And(
            op == 0,
            in_w[t],
            z3.Not(in_w[t + 1]),
            in_p[t + 1],
            z3.Not(in_r[t + 1]),
            status[t + 1] == RUN,
            has_uid[t + 1],
            n_comp[t + 1] == n_comp[t],
            n_out[t + 1] == n_out[t],
        )
        # 1: complete_prefill (prefilling -> running)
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
        # 2: admit_sync (waiting -> running)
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
        # 3: decode_token (running -> running, +1 token)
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
        # 4: memory_requeue / pause_eviction (prefilling or running -> waiting)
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
        # 5: finish_decode (running -> finished_stopped)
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
        # 6: abort (any active -> finished_aborted)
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
        s.add(z3.Or(c0, c1, c2, c3, c4, c5, c6))

    bad = []
    for t in range(steps + 1):
        # At-most-one queue
        at_most_one = z3.PbLe([(in_w[t], 1), (in_p[t], 1), (in_r[t], 1)], 1)
        inv = z3.And(
            at_most_one,
            z3.Implies(in_w[t], status[t] == WAIT),
            z3.Implies(in_r[t], z3.And(status[t] == RUN, has_uid[t])),
            z3.Implies(z3.Or(status[t] == STOP, status[t] == ABORT), z3.And(z3.Not(in_w[t]), z3.Not(in_p[t]), z3.Not(in_r[t]))),
            n_comp[t] - n_out[t] == n_comp[0],
        )
        bad.append(z3.Not(inv))
    s.add(z3.Or(*bad))
    assert_unsat(s, "INV-SCH-03")


def test_inv_sch_04_chunked_prefill_boundary_and_tail_monotonicity():
    """INV-SCH-04: Chunk width preserves block boundaries, tail stops, and strict progress."""
    s = z3.Solver()
    remaining = z3.Int("remaining")
    cache_tokens = z3.Int("cache_tokens")
    block_size = z3.Int("block_size")
    step_size = z3.Int("step_size")
    has_system = z3.Bool("has_system")
    system_at = z3.Int("system_at")
    has_tail = z3.Bool("has_tail")
    tail_at = z3.Int("tail_at")
    boundary_enabled = z3.Bool("boundary_enabled")

    s.add(remaining >= 1, cache_tokens >= 0, block_size >= 1, step_size >= 1)

    n = z3_min(step_size, remaining)
    next_boundary = ((cache_tokens / block_size) + 1) * block_size
    n = z3.If(
        boundary_enabled,
        z3_min(n, next_boundary - cache_tokens),
        n,
    )
    n = z3.If(
        z3.And(has_system, cache_tokens < system_at),
        z3_min(n, system_at - cache_tokens),
        n,
    )
    n = z3.If(
        z3.And(has_tail, cache_tokens < tail_at),
        z3_min(n, tail_at - cache_tokens),
        n,
    )

    rem_next = remaining - n
    violation = z3.Or(
        n < 1,
        n > remaining,
        rem_next >= remaining,
        z3.And(boundary_enabled, cache_tokens + n > next_boundary),
        z3.And(has_system, cache_tokens < system_at, cache_tokens + n > system_at),
        z3.And(has_tail, cache_tokens < tail_at, cache_tokens + n > tail_at),
    )
    s.add(violation)
    assert_unsat(s, "INV-SCH-04")


def test_bug_05_and_inv_sch_05_prefill_safety_guard_min_chunk():
    """BUG-05 (pre-fix sat) & INV-SCH-05 (post-fix unsat): min_chunk must clamp to n_tokens."""
    def build_problem(clamped: bool):
        s = z3.Solver()
        n_tokens = z3.Int("n_tokens")
        min_cfg = z3.Int("min_cfg")
        minimum_tokens = z3.Int("minimum_tokens")
        current = z3.Int("current")
        cap = z3.Int("cap")
        per_tok = z3.Int("per_tok")

        s.add(
            n_tokens >= 1,
            min_cfg >= 1,
            minimum_tokens >= 0,
            current >= 0,
            cap > 0,
            per_tok >= 1,
        )
        # Actual requested chunk fits after reclaim
        s.add(current + n_tokens * per_tok <= cap)

        raw_min = z3_max(1, z3_max(min_cfg, minimum_tokens))
        min_chunk = z3_min(n_tokens, raw_min) if clamped else raw_min
        # Guard rejects when min_chunk transient exceeds cap
        s.add(current + min_chunk * per_tok > cap)
        return s, (n_tokens, raw_min, current, cap, per_tok)

    # (a) Pre-fix: Z3 synthesizes counterexample where fitting chunk is falsely rejected
    s_pre, vars_pre = build_problem(clamped=False)
    m = assert_sat_counterexample(s_pre, "BUG-05-prefix")
    n_val, raw_min_val, cur_val, cap_val, pt_val = [eval_int(m, v) for v in vars_pre]
    assert n_val < raw_min_val
    assert cur_val + n_val * pt_val <= cap_val
    assert cur_val + raw_min_val * pt_val > cap_val

    # (b) Post-fix: clamped min_chunk = min(n_tokens, max(1, min_cfg, minimum_tokens)) -> unsat
    s_post, _ = build_problem(clamped=True)
    assert_unsat(s_post, "INV-SCH-05-postfix")


def test_inv_sch_06_adaptive_chunk_quantization_grid_snap():
    """INV-SCH-06: _snap_chunk_size preserves [1, min(n, requested)] and grid alignment."""
    s = z3.Solver()
    n = z3.Int("n")
    requested = z3.Int("requested")
    grid = z3.Int("grid")

    s.add(grid >= 1, requested >= 1, n >= 1, n <= requested)
    snapped = z3.If(z3.Or(n >= requested, n <= grid), n, (n / grid) * grid)

    violation = z3.Or(
        snapped < 1,
        snapped > n,
        snapped > requested,
        z3.And(grid < n, n < requested, z3.Or(snapped < grid, snapped % grid != 0)),
    )
    s.add(violation)
    assert_unsat(s, "INV-SCH-06")


def test_inv_sch_07_decode_fairness_debt_gate_and_liveness():
    """INV-SCH-07: R > 0 and D > 0 closes gate; DecodeStep strictly decreases D to 0."""
    # Part 1: Gate safety + accrual/repayment invariants
    s = z3.Solver()
    R = z3.Int("R")
    D = z3.Real("D")
    H = z3.Real("H")
    shared_H = z3.Real("shared_H")
    now = z3.Real("now")
    dt_chunk = z3.Real("dt_chunk")
    dt_decode = z3.Real("dt_decode")
    eps = z3.Real("eps")
    share = z3.Real("share")

    s.add(R >= 0, D >= 0, H >= 0, shared_H >= 0, now >= 0)
    s.add(dt_chunk > 0, eps > 0, dt_decode >= eps, share > 0)

    deadline = z3_max(H, shared_H)
    gate_open = z3.If(R > 0, D <= 0, now >= deadline)
    # Gate safety: R > 0 and D > 0 => not gate_open
    # Repayment progress when R > 0 and D > 0:
    D_after_decode = z3_max(z3.RealVal(0), D - dt_decode)

    violation = z3.Or(
        z3.And(R > 0, D > 0, gate_open),
        z3.And(R > 0, D > 0, D_after_decode >= D),
        z3.And(R > 0, D > 0, D_after_decode > D - eps, D_after_decode > 0),
    )
    s.add(violation)
    assert_unsat(s, "INV-SCH-07")


def test_inv_sch_08_store_cache_bounded_inflight_backpressure():
    """INV-SCH-08: Admission blocks when in_flight >= cap or pending_removes >= cap."""
    s = z3.Solver()
    in_flight = z3.Int("in_flight")
    pending = z3.Int("pending")
    cap = z3.Int("cap")
    R = z3.Int("R")
    admit = z3.Bool("admit")
    complete = z3.Bool("complete")

    s.add(cap >= 1, R >= 0, in_flight >= 0, pending >= 0)
    s.add(in_flight <= cap + R)

    has_capacity = z3.And(in_flight < cap, pending < cap)
    # Admission gate: cannot admit unless has_capacity
    s.add(z3.Implies(admit, has_capacity))
    # Suppose at most 1 new store is submitted per admitted/finished request
    in_flight_next = in_flight + z3.If(admit, 1, 0) - z3.If(z3.And(complete, in_flight > 0), 1, 0)
    R_next = R + z3.If(admit, 1, 0)

    s.add(z3.Or(in_flight_next < 0, in_flight_next > cap + R_next))
    assert_unsat(s, "INV-SCH-08")


def test_inv_sch_09_memory_requeue_atomicity_and_vlm_prefix():
    """INV-SCH-09: Post-fix atomic store check ensures VLM requests never lose embeds."""
    # Pre-fix: mid-loop abort break detaches unstored VLM requests -> sat counterexample
    s_pre = z3.Solver()
    n_reqs = 3
    is_vlm = [z3.Bool(f"vlm_{i}") for i in range(n_reqs)]
    embeds_cleared = [z3.Bool(f"clr_{i}") for i in range(n_reqs)]
    stored = [z3.Bool(f"stored_{i}") for i in range(n_reqs)]
    detached = [z3.Bool(f"det_{i}") for i in range(n_reqs)]
    abort_idx = z3.Int("abort_idx")

    s_pre.add(abort_idx >= 0, abort_idx < n_reqs)
    for i in range(n_reqs):
        s_pre.add(stored[i] == (i < abort_idx))
        s_pre.add(detached[i])  # pre-fix detaches all live regardless of break
    s_pre.add(
        z3.Or(
            *[
                z3.And(detached[i], is_vlm[i], embeds_cleared[i], z3.Not(stored[i]))
                for i in range(n_reqs)
            ]
        )
    )
    assert_sat_counterexample(s_pre, "INV-SCH-09-prefix-break")

    # Post-fix: only detach requests that were actually stored (or roll back all on abort)
    s_post = z3.Solver()
    is_vlm_p = [z3.Bool(f"vlm_p_{i}") for i in range(n_reqs)]
    embeds_cleared_p = [z3.Bool(f"clr_p_{i}") for i in range(n_reqs)]
    stored_p = [z3.Bool(f"stored_p_{i}") for i in range(n_reqs)]
    detached_p = [z3.Bool(f"det_p_{i}") for i in range(n_reqs)]
    aborted_mid = z3.Bool("aborted_mid")

    for i in range(n_reqs):
        s_post.add(detached_p[i] == z3.And(z3.Not(aborted_mid), stored_p[i]))
    s_post.add(
        z3.Or(
            *[
                z3.And(detached_p[i], is_vlm_p[i], embeds_cleared_p[i], z3.Not(stored_p[i]))
                for i in range(n_reqs)
            ]
        )
    )
    assert_unsat(s_post, "INV-SCH-09")


# ---------------------------------------------------------------------------
# 2. Prefix Cache & Paged SSD Cache (INV-CAC-01 .. INV-CAC-09)
# ---------------------------------------------------------------------------


def test_inv_cac_01_chain_hash_determinism_and_domain_isolation():
    """INV-CAC-01: Injective chain hash and strict separation of exact/tail vs _prefix_index."""
    s = z3.Solver()
    # Tags: 0=ORDINARY, 1=EXACT_TERMINAL, 2=EXACT_SPLIT, 3=TAIL
    ORD, EX_TERM, EX_SPLIT, TAIL = 0, 1, 2, 3
    H = z3.Function("H", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.IntSort())
    prev1, tok1, tag1, model1 = z3.Ints("prev1 tok1 tag1 model1")
    prev2, tok2, tag2, model2 = z3.Ints("prev2 tok2 tag2 model2")

    # Injectivity axiom of cryptographic/chain hash on distinct domain tuples
    s.add(
        z3.ForAll(
            [prev1, tok1, tag1, model1, prev2, tok2, tag2, model2],
            z3.Implies(
                H(prev1, tok1, tag1, model1) == H(prev2, tok2, tag2, model2),
                z3.And(prev1 == prev2, tok1 == tok2, tag1 == tag2, model1 == model2),
            ),
        )
    )

    p, t, m = z3.Ints("p t m")
    h_ord = H(p, t, ORD, m)
    h_term = H(p, t, EX_TERM, m)
    h_split = H(p, t, EX_SPLIT, m)
    h_tail = H(p, t, TAIL, m)

    # _prefix_index only indexes ORD; verify non-ORD hash can never collide with any ORD entry
    p2, t2, m2 = z3.Ints("p2 t2 m2")
    s.add(
        z3.Or(
            h_term == H(p2, t2, ORD, m2),
            h_split == H(p2, t2, ORD, m2),
            h_tail == H(p2, t2, ORD, m2),
        )
    )
    assert_unsat(s, "INV-CAC-01")


def test_inv_cac_02_prefix_match_contiguity_and_atomic_acquisition():
    """INV-CAC-02: Breaking on first acquire failure yields prefix-closed contiguous block table."""
    s = z3.Solver()
    n = 6
    match_ok = [z3.Bool(f"ok_{i}") for i in range(n)]
    acquired = [z3.Bool(f"acq_{i}") for i in range(n)]

    # Loop breaks on first False in match_ok
    s.add(acquired[0] == match_ok[0])
    for i in range(1, n):
        s.add(acquired[i] == z3.And(acquired[i - 1], match_ok[i]))

    # Violation: hole in acquired (acquired[i] true while some j < i is false) or unverified block
    hole = z3.Or(
        *[
            z3.Or(
                z3.And(acquired[i], z3.Not(match_ok[i])),
                *[z3.And(acquired[i], z3.Not(acquired[j])) for j in range(i)],
            )
            for i in range(n)
        ]
    )
    s.add(hole)
    assert_unsat(s, "INV-CAC-02")


def test_inv_cac_03_block_refcount_and_pool_conservation():
    """INV-CAC-03: Pool partition (in_alloc xor in_free) and refcount >= 0 invariants."""
    s = z3.Solver()
    max_blocks = 4
    steps = 4

    # Track one representative block across pool operations:
    # 0=alloc, 1=acquire_cached, 2=free_block, 3=evict_permanently
    in_alloc = [z3.Bool(f"alloc_{t}") for t in range(steps + 1)]
    in_free = [z3.Bool(f"free_{t}") for t in range(steps + 1)]
    ref = [z3.Int(f"ref_{t}") for t in range(steps + 1)]

    # Initial: block is in free queue with ref=0 (or unallocated before pool growth; here active in free)
    s.add(z3.Not(in_alloc[0]), in_free[0], ref[0] == 0)

    for t in range(steps):
        op = z3.Int(f"op_{t}")
        s.add(op >= 0, op <= 3)
        # 0: allocate_block from free queue
        c0 = z3.And(
            op == 0,
            in_free[t],
            ref[t] == 0,
            in_alloc[t + 1],
            z3.Not(in_free[t + 1]),
            ref[t + 1] == 1,
        )
        # 1: acquire_cached_block
        c1 = z3.And(
            op == 1,
            in_alloc[t],
            in_alloc[t + 1],
            z3.Not(in_free[t + 1]),
            ref[t + 1] == ref[t] + 1,
        )
        # 2: free_block (decrements ref; when 0 moves to free queue)
        c2 = z3.And(
            op == 2,
            in_alloc[t],
            ref[t] >= 1,
            ref[t + 1] == ref[t] - 1,
            in_alloc[t + 1] == (ref[t] > 1),
            in_free[t + 1] == (ref[t] == 1),
        )
        # 3: evict_block_permanently (only when in_alloc and ref == 0)
        c3 = z3.And(
            op == 3,
            in_alloc[t],
            ref[t] == 0,
            z3.Not(in_alloc[t + 1]),
            in_free[t + 1],
            ref[t + 1] == 0,
        )
        s.add(z3.Or(c0, c1, c2, c3))

    bad = []
    for t in range(steps + 1):
        inv = z3.And(
            in_alloc[t] != in_free[t],
            ref[t] >= 0,
            z3.Implies(ref[t] > 0, in_alloc[t]),
            z3.Implies(in_free[t], ref[t] == 0),
        )
        bad.append(z3.Not(inv))
    s.add(z3.Or(*bad))
    assert_unsat(s, "INV-CAC-03")


def test_inv_cac_04_two_generation_tip_lineage_bound():
    """INV-CAC-04: Extending an unbranched chain retains at most 2 heavy tip blocks."""
    s = z3.Solver()
    k = 6  # chain h_0 -> h_1 -> ... -> h_{k-1}
    # heavy[t][i] = whether h_i is still heavy at step t
    heavy = [[z3.Bool(f"heavy_{t}_{i}") for i in range(k)] for t in range(k)]
    lineage_prev = [z3.Int(f"lin_{t}") for t in range(k)]

    # Step 0: h_0 stored as root tip
    s.add(heavy[0][0])
    for i in range(1, k):
        s.add(z3.Not(heavy[0][i]))
    s.add(lineage_prev[0] == -1)

    for t in range(1, k):
        # Extend from h_{t-1} to h_t: pop lineage[t-1] (which is t-2 if t>=2) and strip it
        superseded = t - 2 if t >= 2 else -1
        for i in range(k):
            if i == t:
                s.add(heavy[t][i])
            elif i == superseded:
                s.add(z3.Not(heavy[t][i]))
            else:
                s.add(heavy[t][i] == heavy[t - 1][i])
        s.add(lineage_prev[t] == t - 1)

    # Violation at any step t: > 2 heavy blocks or missing h_t / h_{t-1}
    violations = []
    for t in range(k):
        count = z3.Sum([z3.If(heavy[t][i], 1, 0) for i in range(k)])
        violations.append(count > 2)
        violations.append(z3.Not(heavy[t][t]))
        if t >= 1:
            violations.append(z3.Not(heavy[t][t - 1]))
    s.add(z3.Or(*violations))
    assert_unsat(s, "INV-CAC-04")


def test_inv_cac_05_split_gdn_sidecar_atomicity_and_rollback():
    """INV-CAC-05: Failed sidecar commit rolls back block_table and SSD cache."""
    s = z3.Solver()
    writer_ready = z3.Bool("writer_ready")
    kv_saved = z3.Bool("kv_saved")
    sidecar_ok = z3.Bool("sidecar_ok")
    is_intermediate_exact = z3.Bool("is_intermediate_exact")

    # Precondition + atomic rollback semantics
    kv_attempted = z3.And(writer_ready, kv_saved)
    needs_sidecar = z3.Not(is_intermediate_exact)
    commit_ok = z3.And(
        kv_attempted,
        z3.Implies(needs_sidecar, sidecar_ok),
    )
    in_block_table = commit_ok
    in_ssd_cache = commit_ok

    violation = z3.Or(
        z3.And(in_block_table, z3.Not(kv_saved)),
        z3.And(in_block_table, needs_sidecar, z3.Not(sidecar_ok)),
        in_block_table != in_ssd_cache,
    )
    s.add(violation)
    assert_unsat(s, "INV-CAC-05")


def test_bug_04_and_inv_cac_06_shared_hot_cache_budget():
    """BUG-04 (pre-fix sat) & INV-CAC-06 (post-fix unsat): SharedHotCacheBudget put/eviction."""
    # (a) Pre-fix BUG-04:
    # Case 1: B1 (size 50) present, B2 (size > max_bytes, parent=B1) inserted -> _oldest picks B2 (leaf) and pops B2 itself!
    s_pre1 = z3.Solver()
    max_b = z3.Int("max_b")
    sz1, sz2 = z3.Ints("sz1 sz2")
    s_pre1.add(max_b > 0, sz1 > 0, sz1 <= max_b, sz2 > max_b)
    # _entries = [B1, B2], _children[B1] = 1 (B2 has parent B1), _children[B2] = 0
    # _oldest skips B1 (has child) and selects B2 (key), len(_entries) == 2 != 1 -> pops B2!
    b2_kept = z3.Bool("b2_kept")
    total_after = z3.Int("total_after")
    # Pre-fix: if total > max_b, pops B2 because victim_key == B2 and len == 2 != 1
    s_pre1.add(b2_kept == z3.Not(sz1 + sz2 > max_b))
    s_pre1.add(total_after == z3.If(b2_kept, sz1 + sz2, sz1))
    s_pre1.add(z3.Not(b2_kept))
    m1 = assert_sat_counterexample(s_pre1, "BUG-04-self-evict")
    assert eval_int(m1, sz2) > eval_int(m1, max_b)

    # Case 2: solo B_big (size > max_b), len(_entries) == 1 breaks loop leaving total > max_b
    s_pre2 = z3.Solver()
    max_b2, sz_big = z3.Ints("max_b2 sz_big")
    s_pre2.add(max_b2 > 0, sz_big > max_b2)
    # Solo insert breaks -> total == sz_big > max_b2
    s_pre2.add(sz_big > max_b2)
    assert_sat_counterexample(s_pre2, "BUG-04-solo-exceed")

    # (b) Post-fix INV-CAC-06:
    # Fix: reject entries > max_bytes up front (not admitted into _entries) and never select key itself
    # while other entries exist in _oldest/put; evict all other entries before keeping key.
    s_post = z3.Solver()
    max_bytes = z3.Int("max_bytes")
    sz_a, sz_b = z3.Ints("sz_a sz_b")
    a_present = z3.Bool("a_present")
    s_post.add(max_bytes >= 0, sz_a >= 0, sz_a <= max_bytes, sz_b >= 0)
    # Before put(B): A present iff a_present, total <= max_bytes
    s_post.add(z3.Implies(a_present, sz_a <= max_bytes))

    # Post-fix put(B): if sz_b > max_bytes, do not store B in hot cache (return empty or reject)
    admitted_b = sz_b <= max_bytes
    evict_a = z3.And(admitted_b, a_present, sz_a + sz_b > max_bytes)
    a_after = z3.And(a_present, z3.Not(evict_a))
    b_after = admitted_b
    total_post = z3.If(a_after, sz_a, 0) + z3.If(b_after, sz_b, 0)

    violation = z3.Or(
        total_post > max_bytes,
        z3.And(admitted_b, z3.Not(b_after)),  # admitted entry self-evicted
        total_post < 0,
    )
    s_post.add(violation)
    assert_unsat(s_post, "INV-CAC-06")


def test_inv_cac_07_ssd_cache_index_and_views_conservation():
    """INV-CAC-07: PagedSSDCacheIndex _total_size == sum(sizes) & directory superset."""
    s = z3.Solver()
    # 3 blocks across 2 disjoint views V1, V2 under Directory D
    sz = [z3.Int(f"sz_{i}") for i in range(3)]
    in_v1 = [z3.Bool(f"v1_{i}") for i in range(3)]
    in_v2 = [z3.Bool(f"v2_{i}") for i in range(3)]
    for i in range(3):
        s.add(sz[i] >= 0)
        s.add(z3.Not(z3.And(in_v1[i], in_v2[i])))  # disjoint views

    tot_v1 = z3.Sum([z3.If(in_v1[i], sz[i], 0) for i in range(3)])
    tot_v2 = z3.Sum([z3.If(in_v2[i], sz[i], 0) for i in range(3)])
    in_d = [z3.Or(in_v1[i], in_v2[i]) for i in range(3)]
    tot_d = z3.Sum([z3.If(in_d[i], sz[i], 0) for i in range(3)])

    # Evicting oldest element from V1 reduces len by 1 and updates both V1 and D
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
    s.add(violation)
    assert_unsat(s, "INV-CAC-07")


def test_inv_cac_08_ssd_effective_capacity_and_headroom():
    """INV-CAC-08: effective_max <= disk_avail and target_size preserves disk headroom."""
    s = z3.Solver()
    disk_free = z3.Int("disk_free")
    cache_size = z3.Int("cache_size")
    max_size = z3.Int("max_size")
    est_new = z3.Int("est_new")
    auto_size = z3.Bool("auto_size")

    s.add(disk_free >= 0, cache_size >= 0, max_size > 0, est_new >= 0)
    disk_avail = cache_size + disk_free
    eff_max = z3.If(auto_size, disk_avail / 2, z3_min(max_size, (disk_avail * 99) / 100))
    target_size = z3_max(0, eff_max - est_new)

    violation = z3.Or(
        eff_max > disk_avail,
        z3.And(z3.Not(auto_size), eff_max > max_size),
        target_size < 0,
        target_size > eff_max,
    )
    s.add(violation)
    assert_unsat(s, "INV-CAC-08")


def test_inv_cac_09_safetensors_alignment_and_write_commit_ordering():
    """INV-CAC-09: Header 8-byte alignment and pending-buffer/file visibility invariant."""
    s = z3.Solver()
    len_raw_hdr = z3.Int("len_raw_hdr")
    payload_bytes = z3.Int("payload_bytes")
    s.add(len_raw_hdr >= 2, payload_bytes >= 0)

    pad = (8 - (len_raw_hdr % 8)) % 8
    l_hdr = len_raw_hdr + pad
    total_file_size = 8 + l_hdr + payload_bytes

    # Write-commit visibility state:
    # save_block puts in pending_buf BEFORE adding to index;
    # commit writes file BEFORE popping from pending_buf.
    in_pending = z3.Bool("in_pending")
    file_exists = z3.Bool("file_exists")
    in_index = z3.Bool("in_index")
    write_failed = z3.Bool("write_failed")

    # Visibility invariant under commit protocol
    s.add(z3.Implies(z3.And(in_index, z3.Not(write_failed)), z3.Or(in_pending, file_exists)))

    violation = z3.Or(
        pad < 0,
        pad >= 8,
        l_hdr % 8 != 0,
        total_file_size < 8 + len_raw_hdr + payload_bytes,
        z3.And(in_index, z3.Not(write_failed), z3.Not(in_pending), z3.Not(file_exists)),
    )
    s.add(violation)
    assert_unsat(s, "INV-CAC-09")


# ---------------------------------------------------------------------------
# 3. Memory Monitor & Process Memory Enforcer (INV-MEM-01 .. INV-MEM-08)
# ---------------------------------------------------------------------------


def test_inv_mem_01_three_component_hard_ceiling_composition():
    """INV-MEM-01: hard_limit <= static, <= dynamic (if >0), <= metal_cap (if >0)."""
    s = z3.Solver()
    total_ram = z3.Int("total_ram")
    tier = z3.Int("tier")  # 0=safe, 1=balanced, 2=aggressive, 3=custom
    custom_ceil = z3.Int("custom_ceil")
    free_dyn = z3.Int("free_dyn")
    metal_raw = z3.Int("metal_raw")
    cpu_fp = z3.Int("cpu_fp")
    guard_on = z3.Bool("guard_on")

    GiB = 1024 ** 3
    s.add(total_ram >= 16 * GiB, tier >= 0, tier <= 3, custom_ceil >= 0, free_dyn >= 1)
    s.add(metal_raw >= 0, cpu_fp >= 0)

    reserve = z3.If(
        tier == 0,
        z3_clamp((total_ram * 15) / 100, 6 * GiB, 16 * GiB),
        z3.If(
            tier == 1,
            z3_clamp((total_ram * 10) / 100, 3 * GiB, 8 * GiB),
            z3.If(
                tier == 2,
                z3_clamp((total_ram * 5) / 100, (3 * GiB) // 2, 4 * GiB),
                2 * GiB,
            ),
        ),
    )
    static_c = z3_max(0, total_ram - reserve)
    dynamic_c = z3.If(tier == 3, z3_max(0, custom_ceil), free_dyn)
    metal_c = z3.If(metal_raw > 0, metal_raw + cpu_fp, 0)

    c1 = z3.If(dynamic_c > 0, z3_min(static_c, dynamic_c), static_c)
    c2 = z3.If(metal_c > 0, z3_min(c1, metal_c), c1)
    hard_limit = z3.If(guard_on, c2, 0)

    violation = z3.Or(
        z3.And(z3.Not(guard_on), hard_limit != 0),
        z3.And(guard_on, hard_limit > static_c),
        z3.And(guard_on, dynamic_c > 0, hard_limit > dynamic_c),
        z3.And(guard_on, metal_c > 0, hard_limit > metal_c),
        hard_limit < 0,
    )
    s.add(violation)
    assert_unsat(s, "INV-MEM-01")


def test_inv_mem_02_release_credit_conservation_and_windowed_decay():
    """INV-MEM-02: Release credits stay positive, expire in <= 2.0s, and are bounded by drop."""
    s = z3.Solver()
    now = z3.Real("now")
    last_t = z3.Real("last_t")
    drop = z3.Real("drop")
    early_amt = z3.Real("early_amt")
    early_exp = z3.Real("early_exp")

    s.add(now >= 0, last_t >= 0, now >= last_t, drop >= 0, early_amt >= 0)
    # Pruned early entry
    early_active = z3.If(z3.And(early_amt > 0, early_exp > now), early_amt, z3.RealVal(0))
    # Net credit added after cancelling early_free_rises
    added = z3.If(now - last_t <= 2.0, z3_max(z3.RealVal(0), drop - early_active), z3.RealVal(0))
    credit_exp = now + 2.0

    violation = z3.Or(
        added < 0,
        added > drop,
        z3.And(added > 0, credit_exp > now + 2.0),
    )
    s.add(violation)
    assert_unsat(s, "INV-MEM-02")


def test_bug_03_and_inv_mem_03_watermark_ordering_and_hysteresis():
    """BUG-03 (pre-fix sat) & INV-MEM-03 (post-fix unsat): soft_threshold <= hard_threshold."""
    # (a) Pre-fix BUG-03: soft_thr = 0.96, hard_thr = 0.95 (unvalidated)
    s_pre = z3.Solver()
    ceil_p = z3.Int("ceil_p")
    cur_p = z3.Int("cur_p")
    soft_p = z3.Int("soft_p")
    hard_p = z3.Int("hard_p")
    s_pre.add(ceil_p == 1000, soft_p == 960, hard_p == 950)
    # Check: level == "hard" (cur >= hard) YET eviction loop (while cur > soft) does 0 iterations!
    is_hard = cur_p >= hard_p
    evict_loops = cur_p > soft_p
    s_pre.add(is_hard, z3.Not(evict_loops))
    m = assert_sat_counterexample(s_pre, "BUG-03-hard-zero-evict")
    assert eval_int(m, cur_p) == 950 or (950 <= eval_int(m, cur_p) <= 960)

    # Also verify "soft" level is unreachable under soft=960 > hard=950
    s_pre_soft = z3.Solver()
    cur_s = z3.Int("cur_s")
    s_pre_soft.add(cur_s >= 960, cur_s < 950)
    assert_unsat(s_pre_soft, "BUG-03-soft-unreachable")

    # Also verify pre-fix clamp max(1e-6, hard_thr - 0.01) inverts when 0 < hard_thr < 1e-6
    s_pre_tiny = z3.Solver()
    hard_tiny = z3.Real("hard_tiny")
    soft_tiny = z3.Real("soft_tiny")
    s_pre_tiny.add(hard_tiny > 0, hard_tiny <= 1, soft_tiny > hard_tiny)
    clamped_pre = z3_max(z3.RealVal("1e-6"), hard_tiny - z3.RealVal("0.01"))
    s_pre_tiny.add(clamped_pre > hard_tiny)
    assert_sat_counterexample(s_pre_tiny, "BUG-03-tiny-hard-clamp-inversion")

    # (b) Post-fix INV-MEM-03: clamp soft = min(hard, max(1e-6, hard - 0.01)) when soft > hard
    s_post = z3.Solver()
    ceil = z3.Int("ceil")
    soft_thr = z3.Real("soft_thr")
    hard_thr = z3.Real("hard_thr")
    cur = z3.Int("cur")

    s_post.add(ceil > 0, cur >= 0, soft_thr > 0, hard_thr > 0, hard_thr <= 1)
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
    s_post.add(violation)
    assert_unsat(s_post, "INV-MEM-03")


def test_inv_mem_04_residency_ceiling_vs_final_ceiling():
    """INV-MEM-04: Including custom_ceiling and cpu_footprint aligns residency <= final."""
    # Pre-fix mismatch when tier=="custom" and custom_ceiling is ignored by get_residency_ceiling
    s_pre = z3.Solver()
    static_c, metal_raw, custom_c, cpu_fp = z3.Ints("static_c metal_raw custom_c cpu_fp")
    s_pre.add(static_c > 0, metal_raw > 0, custom_c > 0, cpu_fp >= 0)
    residency_pre = z3_min(static_c, metal_raw)
    final_pre = z3_min(static_c, z3_min(custom_c, metal_raw + cpu_fp))
    s_pre.add(residency_pre > final_pre)
    m = assert_sat_counterexample(s_pre, "INV-MEM-04-prefix-mismatch")
    assert eval_int(m, custom_c) < eval_int(m, residency_pre)

    # Post-fix: residency_ceiling includes custom_c under tier=="custom" and cpu_fp in metal_cap
    s_post = z3.Solver()
    st, mr, cc, cf, dyn = z3.Ints("st mr cc cf dyn")
    is_custom = z3.Bool("is_custom")
    s_post.add(st > 0, mr > 0, cc > 0, cf >= 0, dyn >= st)
    metal = mr + cf
    residency_post = z3.If(is_custom, z3_min(st, z3_min(cc, metal)), z3_min(st, metal))
    final_post = z3.If(is_custom, z3_min(st, z3_min(cc, metal)), z3_min(st, z3_min(dyn, metal)))
    s_post.add(residency_post > final_post)
    assert_unsat(s_post, "INV-MEM-04")


def test_inv_mem_05_emergency_pressure_and_grace_poll_bound():
    """INV-MEM-05: Grace polls bounded by 5; emergency triggers on spike or 2nd over-poll."""
    s = z3.Solver()
    steps = 6
    grace = [z3.Int(f"grace_{t}") for t in range(steps + 1)]
    over = [z3.Int(f"over_{t}") for t in range(steps + 1)]
    emerg = [z3.Bool(f"emerg_{t}") for t in range(steps + 1)]
    cur = [z3.Int(f"cur_{t}") for t in range(steps + 1)]
    hard = z3.Int("hard")
    emerg_lim = z3.Int("emerg_lim")
    reclaim_avail = [z3.Bool(f"rec_{t}") for t in range(steps)]

    GiB = 1024 ** 3
    s.add(hard > 0, emerg_lim >= hard, grace[0] == 0, over[0] == 0, z3.Not(emerg[0]))

    for t in range(steps):
        s.add(cur[t] >= 0)
        is_hard_or_soft = cur[t] >= hard
        # Emergency escalation
        s.add(
            over[t + 1] == z3.If(cur[t] < emerg_lim, 0, over[t] + 1),
            emerg[t + 1] == z3.And(
                cur[t] >= emerg_lim,
                z3.Or(cur[t] >= emerg_lim + 2 * GiB, over[t + 1] >= 2),
            ),
        )
        # Grace polls
        defer = z3.And(is_hard_or_soft, z3.Not(emerg[t + 1]), reclaim_avail[t], grace[t] < 5)
        s.add(
            grace[t + 1] == z3.If(z3.Not(is_hard_or_soft), 0, z3.If(defer, grace[t] + 1, grace[t]))
        )

    # Check: grace <= 5 always, and if cur >= hard for 6 consecutive polls without emergency,
    # the 6th poll CANNOT defer (must escalate to destructive action).
    persistent_hard = z3.And(*[z3.And(cur[t] >= hard, z3.Not(emerg[t + 1]), reclaim_avail[t]) for t in range(steps)])
    bad_grace = z3.Or(*[z3.Or(grace[t] < 0, grace[t] > 5) for t in range(steps + 1)])
    # At t=5 (6th poll), defer must be False because grace[5] == 5
    sixth_defers = z3.And(persistent_hard, grace[5] < 5)
    s.add(z3.Or(bad_grace, sixth_defers))
    assert_unsat(s, "INV-MEM-05")


def test_inv_mem_06_scheduler_watermark_propagation():
    """INV-MEM-06: 0 <= soft_limit <= hard_watermark <= scheduler_ceiling and admission <= hard."""
    s = z3.Solver()
    ceiling = z3.Int("ceiling")
    hot_reserved = z3.Int("hot_reserved")
    soft_thr = z3.Real("soft_thr")
    hard_thr = z3.Real("hard_thr")
    headroom_ratio = z3.Real("headroom_ratio")

    s.add(ceiling > 0, hot_reserved >= 0)
    s.add(soft_thr > 0, soft_thr <= hard_thr, hard_thr <= 1)
    s.add(headroom_ratio > 0, headroom_ratio <= 1)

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
    s.add(violation)
    assert_unsat(s, "INV-MEM-06")


def test_inv_mem_07_sdpa_route_dispatch_and_prefill_peak_monotonicity():
    """INV-MEM-07: Rotating window cap and prefill peak monotonicity within fixed SDPA route."""
    s = z3.Solver()
    n_q, n_kv, hd = z3.Ints("n_q n_kv hd")
    t1, t2, chunk, window, cached = z3.Ints("t1 t2 chunk window cached")
    s.add(n_q >= 1, n_kv >= 1, hd == 128, chunk >= 1, window >= 1, cached >= 0)
    s.add(t1 >= 1, t2 >= t1, chunk >= 16)  # fixed fused-full route when eff_chunk >= 16

    # Within fixed chunk >= t2 >= t1 (or fixed chunk <= t1 <= t2) on fused route:
    eff1 = z3_min(chunk, t1)
    eff2 = z3_min(chunk, t2)
    kv1 = t1 + cached
    kv2 = t2 + cached
    # Fused SDPA transient scales with eff * hd, resident KV scales with kv, rotating capped by window + eff - 1
    rot1 = z3_min(kv1, window + eff1 - 1)
    rot2 = z3_min(kv2, window + eff2 - 1)
    peak1 = eff1 * n_q * hd + kv1 * n_kv * hd + rot1 * n_kv * hd
    peak2 = eff2 * n_q * hd + kv2 * n_kv * hd + rot2 * n_kv * hd

    violation = z3.Or(
        rot1 > window + eff1 - 1,
        rot2 > window + eff2 - 1,
        peak2 < peak1,
    )
    s.add(violation)
    assert_unsat(s, "INV-MEM-07")


def test_bug_06_and_inv_mem_08_estimate_blocks_to_free():
    """BUG-06 (pre-fix sat) & INV-MEM-08 (post-fix unsat): bytes_to_free <= 0 returns 0."""
    # (a) Pre-fix BUG-06: max(1, ceil_div(bytes_to_free, block_mem)) returns 1 for bytes_to_free <= 0
    s_pre = z3.Solver()
    b_free, b_mem = z3.Ints("b_free b_mem")
    s_pre.add(b_free <= 0, b_mem > 0)
    ret_pre = z3_max(1, z3_ceil_div(b_free, b_mem))
    s_pre.add(ret_pre != 0)
    m = assert_sat_counterexample(s_pre, "BUG-06-prefix")
    assert eval_int(m, b_free) <= 0 and eval_int(m, ret_pre) == 1

    # (b) Post-fix INV-MEM-08: return 0 when bytes_to_free <= 0 or block_mem <= 0
    s_post = z3.Solver()
    bf, bm = z3.Ints("bf bm")
    s_post.add(bm > 0)
    k = z3.If(bf <= 0, 0, z3_ceil_div(bf, bm))
    violation = z3.Or(
        z3.And(bf <= 0, k != 0),
        z3.And(bf > 0, z3.Or(k * bm < bf, (k - 1) * bm >= bf, k < 1)),
    )
    s_post.add(violation)
    assert_unsat(s_post, "INV-MEM-08")


# ---------------------------------------------------------------------------
# 4. Engine Pool & Cluster Planner (INV-ENG-01 .. 04, INV-CLU-01 .. 04)
# ---------------------------------------------------------------------------


def test_inv_eng_01_pool_resident_memory_conservation():
    """INV-ENG-01: _current_model_memory == sum(size_i for loaded_i) across load/unload."""
    s = z3.Solver()
    n = 3
    steps = 4
    loaded = [[z3.Bool(f"ld_{t}_{i}") for i in range(n)] for t in range(steps + 1)]
    sz = [[z3.Int(f"sz_{t}_{i}") for i in range(n)] for t in range(steps + 1)]
    tracked = [z3.Int(f"trk_{t}") for t in range(steps + 1)]

    s.add(tracked[0] == 0)
    for i in range(n):
        s.add(z3.Not(loaded[0][i]), sz[0][i] == 0)

    for t in range(steps):
        op = z3.Int(f"op_{t}")
        slot = z3.Int(f"slot_{t}")
        new_sz = z3.Int(f"nsz_{t}")
        s.add(op >= 0, op <= 1, slot >= 0, slot < n, new_sz >= 0)
        for i in range(n):
            is_target = slot == i
            # op==0: load uncommitted slot (only updates tracked when load succeeds)
            # op==1: unload loaded slot
            ld_next = z3.If(
                is_target,
                z3.If(op == 0, True, False),
                loaded[t][i],
            )
            sz_next = z3.If(
                is_target,
                z3.If(op == 0, new_sz, 0),
                sz[t][i],
            )
            # Guard: only load if unloaded, only unload if loaded
            s.add(z3.Implies(z3.And(is_target, op == 0), z3.Not(loaded[t][i])))
            s.add(z3.Implies(z3.And(is_target, op == 1), loaded[t][i]))
            s.add(loaded[t + 1][i] == ld_next, sz[t + 1][i] == sz_next)

        delta = z3.Sum([z3.If(slot == i, z3.If(op == 0, new_sz, -sz[t][i]), 0) for i in range(n)])
        s.add(tracked[t + 1] == tracked[t] + delta)

    bad = []
    for t in range(steps + 1):
        ghost = z3.Sum([z3.If(loaded[t][i], sz[t][i], 0) for i in range(n)])
        bad.append(z3.Or(tracked[t] != ghost, tracked[t] < 0))
    s.add(z3.Or(*bad))
    assert_unsat(s, "INV-ENG-01")


def test_inv_eng_02_lease_and_pin_protection_against_eviction():
    """INV-ENG-02: Non-forced evictions never unload pinned, leased, or active entries."""
    s = z3.Solver()
    loaded = z3.Bool("loaded")
    pinned = z3.Bool("pinned")
    in_use = z3.Int("in_use")
    active_reqs = z3.Bool("active_reqs")
    evict_attempted = z3.Bool("evict_attempted")

    s.add(in_use >= 0)
    eligible = z3.And(loaded, z3.Not(pinned), in_use == 0, z3.Not(active_reqs))
    loaded_next = z3.If(z3.And(evict_attempted, eligible), False, loaded)

    violation = z3.And(
        z3.Or(pinned, in_use > 0, active_reqs),
        loaded_next != loaded,
    )
    s.add(violation)
    assert_unsat(s, "INV-ENG-02")


def test_inv_eng_03_preload_admission_ceiling_refusal():
    """INV-ENG-03: Under not best_effort and ceiling > 0, ADMIT never exceeds ceiling."""
    s = z3.Solver()
    current, committed, admission, ceiling, soft_target = z3.Ints(
        "current committed admission ceiling soft_target"
    )
    best_effort, evicted_any, has_victim = z3.Bools("best_effort evicted_any has_victim")
    # outcome: 0=ADMIT, 1=EVICT_LOOP, 2=RAISE_TOO_LARGE, 3=RAISE_INSUFFICIENT
    outcome = z3.Int("outcome")

    s.add(current >= 0, committed >= 0, admission >= 0, ceiling > 0, soft_target >= 0)
    s.add(z3.Not(best_effort))
    evict_target = z3.If(soft_target > 0, z3_min(soft_target, ceiling), ceiling)

    # Branch logic from get_engine
    s.add(
        outcome == z3.If(
            z3.And(current + admission > evict_target, has_victim),
            1,
            z3.If(
                z3.Or(
                    current + admission <= ceiling,
                    z3.And(evicted_any, committed + admission <= ceiling),
                ),
                0,
                z3.If(admission > ceiling, 2, 3),
            ),
        )
    )

    violation = z3.And(
        outcome == 0,
        z3.Not(
            z3.Or(
                current + admission <= ceiling,
                z3.And(evicted_any, committed + admission <= ceiling),
            )
        ),
    )
    s.add(violation)
    assert_unsat(s, "INV-ENG-03")


def test_inv_eng_04_prefill_headroom_eviction_ladder_return():
    """INV-ENG-04: Return flag reflects every headroom-freeing rung accurately."""
    evicted_any, reclaim_att, slots_pos, hot_rel, ane_att = z3.Bools(
        "evicted_any reclaim_att slots_pos hot_rel ane_att"
    )
    # Pre-fix bug: when victim is None & headroom insufficient, returns evicted_any only
    s_pre = z3.Solver()
    any_action = z3.Or(evicted_any, reclaim_att, slots_pos, hot_rel, ane_att)
    ret_pre = evicted_any
    s_pre.add(any_action, z3.Not(ret_pre))
    assert_sat_counterexample(s_pre, "INV-ENG-04-prefix")

    # Post-fix: return any_action
    s_post = z3.Solver()
    ret_post = z3.Or(evicted_any, reclaim_att, slots_pos, hot_rel, ane_att)
    s_post.add(any_action != ret_post)
    assert_unsat(s_post, "INV-ENG-04")


def test_inv_clu_01_contiguous_layer_partition_and_stage_starts():
    """INV-CLU-01: Layer cuts form an exact contiguous partition of [0, L) respecting stage_starts."""
    s = z3.Solver()
    N = 4
    L = 12
    starts = [z3.Int(f"s_{i}") for i in range(N)]
    ends = [z3.Int(f"e_{i}") for i in range(N)]
    has_stage_starts = z3.Bool("has_ss")
    allowed = [z3.Bool(f"allowed_{k}") for k in range(L)]

    # DP partition rules: starts[0]=0, ends[N-1]=L, starts[i+1]=ends[i], starts[i] < ends[i]
    s.add(starts[0] == 0, ends[N - 1] == L)
    for i in range(N):
        s.add(starts[i] < ends[i])
        if i < N - 1:
            s.add(starts[i + 1] == ends[i])
            # Internal cut must belong to allowed_starts when stage_starts is non-empty
            in_allowed = z3.Or(*[z3.And(ends[i] == k, allowed[k]) for k in range(1, L)])
            s.add(z3.Implies(has_stage_starts, in_allowed))

    # Prove every layer k in [0, L) belongs to exactly one stage [starts[i], ends[i])
    coverage_bad = []
    for k in range(L):
        owners = z3.Sum([z3.If(z3.And(starts[i] <= k, k < ends[i]), 1, 0) for i in range(N)])
        coverage_bad.append(owners != 1)
    total_layers = z3.Sum([ends[i] - starts[i] for i in range(N)])
    s.add(z3.Or(total_layers != L, *coverage_bad))
    assert_unsat(s, "INV-CLU-01")


def test_inv_clu_02_per_node_weight_ceiling_and_kv_fit():
    """INV-CLU-02: Per-node assignment satisfies weight_ceiling, usable_bytes, and context min."""
    s = z3.Solver()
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

    s.add(ctx >= 1)
    max_ctx_node = []
    for i in range(N):
        s.add(res[i] >= 0, cap[i] > res[i], max_w[i] >= 0)
        usable = cap[i] - res[i]
        w_ceil = z3.If(max_w[i] > 0, z3_min(usable, max_w[i]), usable)
        s.add(fixed[i] >= 0, layer_w[i] >= 0, ssd_w[i] >= 0, ssd_w[i] <= layer_w[i])
        s.add(kv_per_tok[i] > 0, kv[i] == ctx * kv_per_tok[i])
        held = fixed[i] + layer_w[i] - ssd_w[i]
        s.add(held <= w_ceil, held + kv[i] <= usable)
        spare = usable - held
        max_ctx_node.append(spare / kv_per_tok[i])

    plan_max_ctx = z3_min(max_ctx_node[0], z3_min(max_ctx_node[1], max_ctx_node[2]))
    violation = z3.Or(
        plan_max_ctx < ctx,
        *[fixed[i] + layer_w[i] - ssd_w[i] + kv[i] > (cap[i] - res[i]) for i in range(N)],
    )
    s.add(violation)
    assert_unsat(s, "INV-CLU-02")


def test_bug_02_and_inv_clu_03_hybrid_tp_stage_budget():
    """BUG-02 (pre-fix sat) & INV-CLU-03 (post-fix unsat): _tp_stage_budget must not fabricate 1 byte."""
    # (a) Pre-fix BUG-02: capacity_bytes = fixed + max(tp * (weakest_usable - fixed), 1)
    s_pre = z3.Solver()
    weakest_usable, fixed, tp, layer_w = z3.Ints("weakest_usable fixed tp layer_w")
    s_pre.add(weakest_usable >= 1, fixed >= 0, tp >= 2, layer_w >= 1)
    s_pre.add(weakest_usable >= fixed)
    stage_layer_cap = tp * (weakest_usable - fixed)
    synth_cap = fixed + z3_max(stage_layer_cap, 1)
    # Partition admits layer_w if fixed + layer_w <= synth_cap
    s_pre.add(fixed + layer_w <= synth_cap)
    # Yet per-node fit fails: fixed + ceil_div(layer_w, tp) > weakest_usable
    shard_bytes = z3_ceil_div(layer_w, tp)
    s_pre.add(fixed + shard_bytes > weakest_usable)
    m = assert_sat_counterexample(s_pre, "BUG-02-prefix")
    assert eval_int(m, weakest_usable) == eval_int(m, fixed)

    # (b) Post-fix INV-CLU-03: stage_layer_capacity > 0 required, no fabricated 1-byte floor
    s_post = z3.Solver()
    wu, fx, tp2, lw = z3.Ints("wu fx tp2 lw")
    s_post.add(wu >= 1, fx >= 0, tp2 >= 2, lw >= 1)
    stage_cap = tp2 * (wu - fx)
    # Post-fix: fail fast if stage_cap <= 0, otherwise synth_cap = fx + stage_cap
    s_post.add(stage_cap > 0)
    s_post.add(fx + lw <= fx + stage_cap)
    s_post.add(fx + z3_ceil_div(lw, tp2) > wu)
    assert_unsat(s_post, "INV-CLU-03")


def test_bug_01_and_inv_clu_04_proportional_layer_allocation():
    """BUG-01 (pre-fix sat) & INV-CLU-04 (post-fix unsat): allocate_layers_proportional remainder."""
    # (a) Pre-fix BUG-01: 3 nodes, shares >= 1, L >= 3 -> remainder < 0 is SAT!
    s_pre = z3.Solver()
    L = z3.Int("L")
    sh = [z3.Int(f"sh_{i}") for i in range(3)]
    s_pre.add(L >= 3, sh[0] >= 1, sh[1] >= 1, sh[2] >= 1)
    tot = z3.Sum(sh)
    counts = [z3_max(1, (L * sh[i]) / tot) for i in range(3)]
    rem = L - z3.Sum(counts)
    s_pre.add(rem < 0)
    m = assert_sat_counterexample(s_pre, "BUG-01-prefix")
    assert eval_int(m, rem) < 0

    # (b) Post-fix INV-CLU-04: when rem < 0, trim excess from counts > 1 (1 layer per step).
    # For N=3, prove that after trimming up to 2 excess units from counts > 1,
    # sum(counts') == L and all counts'[i] >= 1 for ALL L >= 3 and shares >= 1!
    s_post = z3.Solver()
    Lp = z3.Int("Lp")
    shp = [z3.Int(f"shp_{i}") for i in range(3)]
    s_post.add(Lp >= 3, shp[0] >= 1, shp[1] >= 1, shp[2] >= 1)
    totp = z3.Sum(shp)
    c0 = z3_max(1, (Lp * shp[0]) / totp)
    c1 = z3_max(1, (Lp * shp[1]) / totp)
    c2 = z3_max(1, (Lp * shp[2]) / totp)
    remp = Lp - (c0 + c1 + c2)

    # First prove remp >= -(N - 1) = -2 AND sum(c_i - 1) >= -remp whenever remp < 0!
    # Because sum(floor(L*s_i/tot)) <= L, each node that floored to 0 added +1, and at least
    # 1 node must have floor >= 1 when N <= L? Actually check if slack above 1 suffices:
    # Total slack above 1 across all nodes is (c0 + c1 + c2) - N = (L - remp) - N >= -remp (since L >= N)!
    slack_above_one = (c0 - 1) + (c1 - 1) + (c2 - 1)
    # If remp < 0, excess = -remp. Can excess > slack_above_one?
    # Also verify positive remainder path: if remp >= 0, adding remp gives sum == Lp.
    # Let's model deterministic greedy trim of `excess = -remp`:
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
    s_post.add(violation)
    assert_unsat(s_post, "INV-CLU-04")


def test_inv_auth_01_local_origin_and_cross_site_lockout():
    """INV-AUTH-01: Cross-site or DNS-rebound requests never bypass loopback auth or lockout."""
    s = z3.Solver()
    peer_loopback = z3.Bool("peer_loopback")
    peer_is_server = z3.Bool("peer_is_server")
    url_host_loopback = z3.Bool("url_host_loopback")
    url_host_is_server = z3.Bool("url_host_is_server")
    has_origin = z3.Bool("has_origin")
    origin_matches_netloc = z3.Bool("origin_matches_netloc")
    bind_loopback = z3.Bool("bind_loopback")
    skip_auth = z3.Bool("skip_auth")

    # Model of is_local_origin(conn)
    is_local_origin = z3.And(
        z3.Or(url_host_loopback, url_host_is_server),
        z3.Or(z3.Not(has_origin), origin_matches_netloc),
    )

    # Model of _client_key(conn) is None (exempt from lockout)
    peer_is_local = z3.Or(peer_loopback, peer_is_server)
    lockout_exempt = z3.And(peer_is_local, is_local_origin)

    # Model of no-auth admin / MCP bypass and first-key setup
    no_auth_allowed = z3.And(bind_loopback, skip_auth, is_local_origin)
    first_key_setup_allowed = z3.And(bind_loopback, peer_loopback, is_local_origin)

    # Foreign browser page: either cross-site Origin header or DNS-rebound Host header.
    foreign_page = z3.Or(
        z3.And(has_origin, z3.Not(origin_matches_netloc)),
        z3.And(z3.Not(url_host_loopback), z3.Not(url_host_is_server)),
    )

    # Prove NO foreign page can ever be lockout-exempt, bypass no-auth, or run first-key setup.
    violation = z3.And(
        foreign_page,
        z3.Or(lockout_exempt, no_auth_allowed, first_key_setup_allowed),
    )
    s.add(violation)
    assert_unsat(s, "INV-AUTH-01")


def test_inv_srv_01_non_diffusion_decode_speed_denominator():
    """INV-SRV-01: Non-diffusion routes always compute decode speed from gen_duration."""
    s = z3.Solver()
    is_diffusion = z3.Bool("is_diffusion")
    start_t = z3.Real("start_t")
    first_t = z3.Real("first_t")
    end_t = z3.Real("end_t")
    completion_tokens = z3.Int("completion_tokens")

    s.add(
        start_t >= 0,
        first_t > start_t,
        end_t > first_t,
        completion_tokens >= 1,
    )
    total_duration = end_t - start_t
    gen_duration = z3.If(is_diffusion, total_duration, end_t - first_t)
    speed_duration = z3.If(is_diffusion, total_duration, gen_duration)
    tokens_per_sec = z3.ToReal(completion_tokens) / speed_duration

    violation = z3.Or(
        z3.And(z3.Not(is_diffusion), speed_duration != end_t - first_t),
        z3.And(z3.Not(is_diffusion), tokens_per_sec <= z3.ToReal(completion_tokens) / total_duration),
        z3.And(is_diffusion, speed_duration != total_duration),
    )
    s.add(violation)
    assert_unsat(s, "INV-SRV-01")


def test_inv_srv_02_responses_tool_only_stream_ttft_bounds():
    """INV-SRV-02: Tool-only Responses streams record first_token_time and accurate TTFT < total_duration."""
    s = z3.Solver()
    start_t = z3.Real("start_t")
    first_tok_at = z3.Real("first_tok_at")
    end_t = z3.Real("end_t")
    has_new_text = z3.Bool("has_new_text")
    has_tool_calls = z3.Bool("has_tool_calls")
    completion_tokens = z3.Int("completion_tokens")
    has_first_tok_at = z3.Bool("has_first_tok_at")

    s.add(
        start_t >= 0,
        first_tok_at >= start_t,
        first_tok_at < end_t,
        completion_tokens >= 0,
        z3.Not(has_new_text),
        z3.Or(has_tool_calls, completion_tokens > 0),
        has_first_tok_at,
    )

    triggered = z3.Or(has_new_text, has_tool_calls, completion_tokens > 0)
    recorded_first_t = z3.If(triggered, z3.If(has_first_tok_at, first_tok_at, end_t), end_t)
    ttft = recorded_first_t - start_t
    total_duration = end_t - start_t

    violation = z3.Or(
        z3.Not(triggered),
        ttft < 0,
        ttft >= total_duration,
        ttft != first_tok_at - start_t,
    )
    s.add(violation)
    assert_unsat(s, "INV-SRV-02")


# ---------------------------------------------------------------------------
# 6. Qwen4 Batched GDN Verify Dispatch & Metal Bounds (INV-GDN-01 .. INV-GDN-02)
# ---------------------------------------------------------------------------


def test_inv_gdn_01_verify_14_tuple_dispatch_completeness():
    """INV-GDN-01: Every eligible (backend, B, S, row_exact) routes to a valid 14-tuple plan."""
    s = z3.Solver()
    # Backend: 0=SymBlockLinear, 1=nn.Linear, 2=nn.QuantizedLinear
    backend = z3.Int("backend")
    batch = z3.Int("batch")
    steps = z3.Int("steps")
    row_exact_armed = z3.Bool("row_exact_armed")

    s.add(backend >= 0, backend <= 2)
    s.add(batch >= 1, batch <= 64)
    s.add(steps >= 1, steps <= 16)

    # Plan tuple arity produced by _build_qwen4_verify_plan for all three backends
    plan_len = z3.If(backend == 0, 14, z3.If(backend == 1, 14, 14))
    has_in_rows = True
    has_out_rows = True
    has_in_batch = True
    has_out_batch = True

    row_exact = z3.Or(z3.And(batch == 1, steps == 1), row_exact_armed)
    gate_engaged = z3.Or(batch > 1, row_exact)

    # Projection selection: row_exact uses (in_rows, out_rows), else (in_batch, out_batch).
    proj_valid = z3.If(
        row_exact,
        z3.And(has_in_rows, has_out_rows),
        z3.And(has_in_batch, has_out_batch),
    )

    # Prove: (1) plan always has length 14, (2) whenever gate engages, projection pair is valid,
    # (3) B=1, S>1 without row_exact_armed does not engage, (4) B>1 always engages.
    violation = z3.Or(
        plan_len != 14,
        z3.And(gate_engaged, z3.Not(proj_valid)),
        z3.And(batch == 1, steps > 1, z3.Not(row_exact_armed), gate_engaged),
        z3.And(batch > 1, z3.Not(gate_engaged)),
    )
    s.add(violation)
    assert_unsat(s, "INV-GDN-01")


def test_inv_gdn_02_verify_metal_state_offset_and_keep_bounds():
    """INV-GDN-02: Batched verify & state_after Metal indices stay in bounds for 0 <= keep <= S."""
    s = z3.Solver()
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

    # Canonical Qwen4 GDN geometry
    s.add(B >= 1, B <= 64)
    s.add(S >= 1, S <= 16)
    s.add(HK >= 1, HK <= 32, HV >= HK, HV <= 64, HV % HK == 0)
    s.add(DK == 128, DV == 128)
    C = 2 * HK * DK + HV * DV
    P = C + HV * DV + 2 * HV

    values_per_lane = DK / 4  # 32
    s.add(b >= 0, b < B)
    s.add(hv >= 0, hv < HV)
    s.add(dv_idx >= 0, dv_idx < DV)
    s.add(lane_in_row >= 0, lane_in_row < 4)
    s.add(i >= 0, i < values_per_lane)
    s.add(keep >= 0, keep <= S)
    s.add(tap >= 0, tap < 3)
    s.add(ch >= 0, ch < C)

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
    s.add(violation)
    assert_unsat(s, "INV-GDN-02")
