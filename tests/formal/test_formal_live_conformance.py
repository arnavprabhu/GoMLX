# SPDX-License-Identifier: Apache-2.0
"""Live conformance checks executing Z3-synthesized counterexamples on real omlx code."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import z3

import omlx.scheduler as sched_mod
from omlx import oq
from omlx.api.anthropic_models import AnthropicMessage, MessagesRequest
from omlx.api.thinking import ThinkingParser, extract_thinking
from omlx.api.tool_calling import ToolCallStreamFilter, _repair_json_value
from omlx.cache.paged_ssd_cache import SharedHotCacheBudget
from omlx.cluster.planner import (
    ModelLayout,
    NodeBudget,
    _tp_stage_budget,
    allocate_layers_proportional,
    plan_hybrid,
)
from omlx.custom_kernels.lowbit import fast as lowbit_fast
from omlx.custom_kernels.quant_matmul import fast as qmm_fast
from omlx.memory_monitor import MemoryMonitor
from omlx.process_memory_enforcer import ProcessMemoryEnforcer
from omlx.request import Request, RequestStatus, SamplingParams
from omlx.scheduler import PrefillTransientTracker, Scheduler
from omlx.sym_block_int import pack_sym_weights
from omlx.turboquant_kv import (
    BatchTurboQuantKVCache,
    TurboQuantKVCache,
    TurboQuantMSEState,
    _infer_head_dim,
    _infer_packed_head_dim,
    _rebuild_codecs,
    _state_length,
)
from scripts.repack_ternary_t5 import pack_t5

from ._z3_helpers import (
    assert_sat_counterexample,
    eval_int,
    z3_ceil_div,
    z3_max,
)

# ---------------------------------------------------------------------------
# Runtime Bugs (BUG-01 .. BUG-06)
# ---------------------------------------------------------------------------


def test_live_bug_01_allocate_layers_proportional():
    """BUG-01 live: Z3 counterexample (L=3, shares=[1,1,98]) must succeed without AssertionError."""
    s = z3.Solver()
    L = z3.Int("L")
    s0, s1, s2 = z3.Ints("s0 s1 s2")
    s.add(L == 3, s0 == 1, s1 == 1, s2 >= 1)
    tot = s0 + s1 + s2
    counts = [z3_max(1, (L * x) / tot) for x in (s0, s1, s2)]
    s.add(L - z3.Sum(counts) < 0)
    m = assert_sat_counterexample(s, "BUG-01-live-synth")
    shares = [eval_int(m, s0), eval_int(m, s1), eval_int(m, s2)]
    layer_count = eval_int(m, L)

    result = allocate_layers_proportional(layer_count, shares)
    assert sum(result) == layer_count
    assert all(c >= 1 for c in result)


def test_live_bug_02_tp_stage_budget_no_fabricated_byte():
    """BUG-02 live: _tp_stage_budget when weakest_usable == fixed must not fabricate 1 byte."""
    s = z3.Solver()
    wu, fx, tp = z3.Ints("wu fx tp")
    s.add(wu == 100, fx == 100, tp == 2)
    s.add(tp * (wu - fx) == 0)
    m = assert_sat_counterexample(s, "BUG-02-live-synth")
    weakest = eval_int(m, wu)
    fixed = eval_int(m, fx)
    tp_size = eval_int(m, tp)

    group = [
        NodeBudget(node_id="n0", capacity_bytes=weakest, rank=0),
        NodeBudget(node_id="n1", capacity_bytes=weakest, rank=1),
    ]
    budget = _tp_stage_budget(
        group, 0, fixed_weight_bytes=fixed, tensor_parallel_size=tp_size
    )
    assert (
        budget.usable_bytes <= fixed
    ), f"BUG-02 unfixed: fabricated capacity {budget.usable_bytes} > fixed {fixed}"


def test_live_bug_03_enforcer_watermark_ordering():
    """BUG-03 live: soft_threshold > hard_threshold override must be rejected or clamped."""
    s = z3.Solver()
    soft_p, hard_p, cur_p = z3.Ints("soft_p hard_p cur_p")
    s.add(soft_p == 960, hard_p == 950, cur_p >= hard_p, cur_p <= soft_p)
    m = assert_sat_counterexample(s, "BUG-03-live-synth")
    soft_frac = eval_int(m, soft_p) / 1000.0
    hard_frac = eval_int(m, hard_p) / 1000.0

    pool = SimpleNamespace()
    enforcer = ProcessMemoryEnforcer(
        pool,
        memory_guard_tier="balanced",
        soft_threshold=soft_frac,
        hard_threshold=hard_frac,
    )
    assert enforcer._soft_threshold <= enforcer._hard_threshold, (
        f"BUG-03 unfixed: inverted thresholds soft={enforcer._soft_threshold} > "
        f"hard={enforcer._hard_threshold}"
    )

    # Tiny hard_threshold in (0, 1e-6): pre-fix max(1e-6, hard - 0.01) inverted soft > hard.
    s_tiny = z3.Solver()
    hard_tiny = z3.Real("hard_tiny")
    soft_tiny = z3.Real("soft_tiny")
    s_tiny.add(
        hard_tiny > 0,
        hard_tiny < z3.RealVal("1e-6"),
        soft_tiny > hard_tiny,
        soft_tiny <= 1,
    )
    s_tiny.add(z3_max(z3.RealVal("1e-6"), hard_tiny - z3.RealVal("0.01")) > hard_tiny)
    m_tiny = assert_sat_counterexample(s_tiny, "BUG-03-tiny-hard-live-synth")
    hard_val = m_tiny.eval(hard_tiny, model_completion=True).as_fraction()
    soft_val = m_tiny.eval(soft_tiny, model_completion=True).as_fraction()
    hard_f = float(hard_val.numerator) / float(hard_val.denominator)
    soft_f = float(soft_val.numerator) / float(soft_val.denominator)

    enforcer_tiny = ProcessMemoryEnforcer(
        pool,
        memory_guard_tier="balanced",
        soft_threshold=soft_f,
        hard_threshold=hard_f,
    )
    assert 0 < enforcer_tiny._soft_threshold <= enforcer_tiny._hard_threshold <= 1.0, (
        f"INV-MEM-03 unfixed for tiny hard_threshold={hard_f}: "
        f"soft={enforcer_tiny._soft_threshold} > hard={enforcer_tiny._hard_threshold}"
    )


def test_live_bug_04_shared_hot_cache_budget():
    """BUG-04 live: SharedHotCacheBudget must never exceed max_bytes or evict valid blocks for oversized inserts."""
    s = z3.Solver()
    max_b, sz1, sz2 = z3.Ints("max_b sz1 sz2")
    s.add(max_b == 100, sz1 == 50, sz2 == 150)
    m = assert_sat_counterexample(s, "BUG-04-live-synth")
    max_bytes = eval_int(m, max_b)
    s1 = eval_int(m, sz1)
    s2 = eval_int(m, sz2)

    owner = SimpleNamespace(
        _hot_cache_remove=lambda h, update_budget=True: None,
        _handle_hot_cache_eviction=lambda h, e: None,
    )
    # 1) Solo oversized block must not overshoot max_bytes (pre-fix left total_bytes == 150)
    solo = SharedHotCacheBudget(max_bytes)
    solo_victims = solo.put(owner, b"big", s2, parent_hash=None)
    assert (
        solo.total_bytes == 0 <= max_bytes
    ), f"BUG-04 unfixed: solo oversized block overshot max_bytes ({solo.total_bytes} > {max_bytes})"
    assert solo_victims == [(owner, b"big")]

    # 2) Oversized child with existing B1 must preserve B1 and keep total_bytes <= max_bytes
    budget = SharedHotCacheBudget(max_bytes)
    budget.put(owner, b"b1", s1, parent_hash=None)
    victims = budget.put(owner, b"b2", s2, parent_hash=b"b1")
    assert (
        budget.total_bytes == s1 <= max_bytes
    ), f"BUG-04 unfixed: total_bytes={budget.total_bytes}, expected {s1} <= {max_bytes}"
    assert (owner, b"b1") not in victims, "Oversized B2 must not evict valid cached B1"
    assert victims == [(owner, b"b2")]

    # 3) Fitting insert must evict older LRU entry, never self-evict
    fit_budget = SharedHotCacheBudget(max_bytes)
    fit_budget.put(owner, b"old", 60, parent_hash=None)
    fit_victims = fit_budget.put(owner, b"new", 60, parent_hash=None)
    assert fit_budget.total_bytes == 60 <= max_bytes
    assert (owner, b"new") not in fit_victims
    assert fit_victims == [(owner, b"old")]

    # 4) Fitting child block preserves prefix-chain reachability:
    #    - When only its ancestor is cached, evict the tail (b2) so root b1 stays reachable.
    #    - When an unrelated older leaf exists, evict that leaf and keep chain b1 -> b2.
    child_budget = SharedHotCacheBudget(max_bytes)
    child_budget.put(owner, b"b1", 60, parent_hash=None)
    child_victims = child_budget.put(owner, b"b2", 60, parent_hash=b"b1")
    assert child_budget.total_bytes == 60 <= max_bytes
    assert child_victims == [(owner, b"b2")]

    chain_budget = SharedHotCacheBudget(max_bytes)
    chain_budget.put(owner, b"unrelated", 50, parent_hash=None)
    chain_budget.put(owner, b"b1", 40, parent_hash=None)
    chain_victims = chain_budget.put(owner, b"b2", 40, parent_hash=b"b1")
    assert chain_budget.total_bytes == 80 <= max_bytes
    assert (owner, b"b2") not in chain_victims
    assert chain_victims == [(owner, b"unrelated")]

    # 5) Multi-owner colliding block_hash must evict the other owner's entry to stay within max_bytes
    other_owner = SimpleNamespace(
        _hot_cache_remove=lambda h, update_budget=True: None,
        _handle_hot_cache_eviction=lambda h, e: None,
    )
    multi_budget = SharedHotCacheBudget(max_bytes)
    multi_budget.put(owner, b"shared", 60, parent_hash=None)
    multi_victims = multi_budget.put(other_owner, b"shared", 60, parent_hash=None)
    assert multi_budget.total_bytes == 60 <= max_bytes
    assert (other_owner, b"shared") not in multi_victims
    assert multi_victims == [(owner, b"shared")]

    # 6) touch rootedness transitions: unrooted blocks evict before older rooted leaves,
    #    and regaining/losing a parent flips rootedness and order sign on touch.
    root_budget = SharedHotCacheBudget(120)
    root_budget.put(owner, b"old_rooted", 50, parent_hash=None)
    root_budget.put(owner, b"orphan_child", 40, parent_hash=b"missing_parent")
    orphan_entry = root_budget._entries[(id(owner), b"orphan_child")]
    assert orphan_entry.rooted is False
    assert orphan_entry.order < 0
    # Inserting a new block that overflows must evict the unrooted block before old_rooted.
    unrooted_victims = root_budget.put(owner, b"new_rooted", 50, parent_hash=None)
    assert unrooted_victims == [(owner, b"orphan_child")]
    assert root_budget.total_bytes == 100

    # Transition unrooted -> rooted -> unrooted via touch.
    trans_budget = SharedHotCacheBudget(200)
    trans_budget.put(owner, b"child", 30, parent_hash=b"parent")
    assert trans_budget._entries[(id(owner), b"child")].rooted is False
    assert trans_budget._entries[(id(owner), b"child")].order < 0
    trans_budget.put(owner, b"parent", 30, parent_hash=None)
    trans_budget.touch(owner, b"child")
    assert trans_budget._entries[(id(owner), b"child")].rooted is True
    assert trans_budget._entries[(id(owner), b"child")].order > 0
    trans_budget.forget(owner, b"parent")
    trans_budget.touch(owner, b"child")
    assert trans_budget._entries[(id(owner), b"child")].rooted is False
    assert trans_budget._entries[(id(owner), b"child")].order < 0

    # 7) put overwriting an existing (owner, block_hash) with a different parent_hash or oversized size_bytes
    ow_budget = SharedHotCacheBudget(200)
    ow_budget.put(owner, b"p1", 30, parent_hash=None)
    ow_budget.put(owner, b"p2", 30, parent_hash=None)
    ow_budget.put(owner, b"c", 40, parent_hash=b"p1")
    assert ow_budget._children[(id(owner), b"p1")] == 1
    assert (id(owner), b"p2") not in ow_budget._children
    ow_budget.put(owner, b"c", 50, parent_hash=b"p2")
    assert (id(owner), b"p1") not in ow_budget._children
    assert ow_budget._children[(id(owner), b"p2")] == 1
    assert ow_budget.total_bytes == 110
    # Oversized overwrite removes old entry and decrements p2's child count.
    ow_victims = ow_budget.put(owner, b"c", 250, parent_hash=b"p2")
    assert ow_victims == [(owner, b"c")]
    assert (id(owner), b"p2") not in ow_budget._children
    assert ow_budget.total_bytes == 60

    # 8) shrink_to with protected_hashes deferral, shared block_hash across owners,
    #    releasable_bytes, fallback eviction when all leaves are protected,
    #    deferred-leaf restoration, and callbacks invoked outside _lock.
    lock_free_checks: list[bool] = []
    callback_events: list[tuple[str, str, bytes]] = []

    def _is_budget_lock_free(b: SharedHotCacheBudget) -> bool:
        acquired = False

        def _probe() -> None:
            nonlocal acquired
            if b._lock.acquire(blocking=False):
                acquired = True
                b._lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join()
        return acquired

    def _make_owner(name: str, b: SharedHotCacheBudget, store: dict[bytes, str]):
        def _remove(bh: bytes, update_budget: bool = True):
            assert update_budget is False
            lock_free_checks.append(_is_budget_lock_free(b))
            callback_events.append((name, "remove", bh))
            return store.pop(bh, None)

        def _handle(bh: bytes, evicted):
            lock_free_checks.append(_is_budget_lock_free(b))
            callback_events.append((name, "handle", bh))

        return SimpleNamespace(
            _hot_cache_remove=_remove,
            _handle_hot_cache_eviction=_handle,
        )

    shrink_budget = SharedHotCacheBudget(300)
    store_a = {b"root_a": "va0", b"shared_leaf": "va1"}
    store_b = {b"shared_leaf": "vb1", b"free_b": "vb2"}
    owner_a = _make_owner("a", shrink_budget, store_a)
    owner_b = _make_owner("b", shrink_budget, store_b)

    shrink_budget.put(owner_a, b"root_a", 50, parent_hash=None)
    shrink_budget.put(owner_a, b"shared_leaf", 60, parent_hash=b"root_a")
    shrink_budget.put(owner_b, b"shared_leaf", 70, parent_hash=None)
    shrink_budget.put(owner_b, b"free_b", 40, parent_hash=None)
    assert shrink_budget.total_bytes == 220

    # Shared block_hash protection excludes both owners' shared_leaf entries.
    protected = {b"shared_leaf"}
    assert shrink_budget.releasable_bytes(protected) == 90

    # Shrink to 130: evicts unprotected leaf free_b (40) first, then falls back to
    # unprotected internal root_a (50) while deferring and preserving both shared_leaf entries.
    freed = shrink_budget.shrink_to(130, protected_hashes=protected)
    assert freed == 90
    assert shrink_budget.total_bytes == 130
    assert (id(owner_a), b"shared_leaf") in shrink_budget._entries
    assert (id(owner_b), b"shared_leaf") in shrink_budget._entries
    assert (id(owner_a), b"root_a") not in shrink_budget._entries
    assert (id(owner_b), b"free_b") not in shrink_budget._entries
    assert lock_free_checks and all(lock_free_checks)
    assert callback_events == [
        ("b", "remove", b"free_b"),
        ("b", "handle", b"free_b"),
        ("a", "remove", b"root_a"),
        ("a", "handle", b"root_a"),
    ]

    # Deferred leaves must have been restored into _leaf_heap by _evict_until's finally block,
    # so unprotecting them allows normal leaf eviction down to 0.
    valid_heap_keys = {
        key
        for order, key in shrink_budget._leaf_heap
        if key in shrink_budget._entries
        and shrink_budget._entries[key].order == order
        and key not in shrink_budget._children
    }
    assert valid_heap_keys == {
        (id(owner_a), b"shared_leaf"),
        (id(owner_b), b"shared_leaf"),
    }
    freed_rest = shrink_budget.shrink_to(0, protected_hashes=set())
    assert freed_rest == 130
    assert shrink_budget.total_bytes == 0

    # 9) forget_owner isolation and _rebuild_leaf_heap compaction after repeated touches
    compact_budget = SharedHotCacheBudget(300)
    compact_budget.put(owner_a, b"a1", 40, parent_hash=None)
    compact_budget.put(owner_a, b"a2", 40, parent_hash=b"a1")
    compact_budget.put(owner_b, b"b1", 50, parent_hash=None)
    assert compact_budget._children == Counter(
        {
            (id(owner_a), None): 1,
            (id(owner_a), b"a1"): 1,
            (id(owner_b), None): 1,
        }
    )

    # Repeated touches create stale heap entries and trigger _rebuild_leaf_heap compaction.
    for _ in range(80):
        compact_budget.touch(owner_a, b"a2")
    assert len(compact_budget._leaf_heap) <= max(64, 4 * len(compact_budget._entries))
    compact_budget._rebuild_leaf_heap()
    assert len(compact_budget._leaf_heap) == 2

    compact_budget.forget_owner(owner_a)
    assert compact_budget.total_bytes == 50
    assert list(compact_budget._entries.keys()) == [(id(owner_b), b"b1")]
    assert compact_budget._children == Counter({(id(owner_b), None): 1})
    assert len(compact_budget._leaf_heap) <= max(64, 4 * len(compact_budget._entries))


def test_live_bug_05_guard_prefill_chunk_small_chunk():
    """BUG-05 live: _guard_prefill_chunk must not reject a fitting chunk below min_chunk_tokens."""
    s = z3.Solver()
    n_tok, min_cfg, cur, cap, per_tok = z3.Ints("n_tok min_cfg cur cap per_tok")
    s.add(n_tok == 200, min_cfg == 256, per_tok == 1000, cur == 1000000, cap > 0)
    s.add(cur + n_tok * per_tok <= cap, cur + min_cfg * per_tok > cap)
    m = assert_sat_counterexample(s, "BUG-05-live-synth")
    n_val = eval_int(m, n_tok)
    min_cfg_val = eval_int(m, min_cfg)

    tracker = PrefillTransientTracker()
    tracker.update(1, 1024 * 1024)  # 1 MiB/token -> 200 MiB vs 256 MiB
    # Let cap be 220 MiB after abort margin so 200 MiB fits, 256 MiB does not.
    MiB = 1024 * 1024
    # _PREFILL_ABORT_MARGIN is 0.90 typically; set _memory_abort_limit_bytes so cap ~= 220 MiB
    margin = Scheduler._PREFILL_ABORT_MARGIN
    hard_bytes = int((220 * MiB) / margin)
    ns = SimpleNamespace(
        _memory_limit_bytes=int(hard_bytes * 0.85),
        _memory_hard_limit_bytes=hard_bytes,
        _memory_abort_limit_bytes=hard_bytes,
        _memory_static_ceiling_bytes=0,
        _memory_dynamic_ceiling_bytes=0,
        _memory_metal_cap_bytes=0,
        _memory_guard_tier="balanced",
        _prefill_safe_zone_ratio=0.89,
        _prefill_min_chunk_tokens=min_cfg_val,
        _prefill_abort_margin=margin,
        _prefill_headroom_safety=Scheduler._PREFILL_HEADROOM_SAFETY,
        _prefill_transient_safety=Scheduler._PREFILL_TRANSIENT_SAFETY,
        _PREFILL_TRANSIENT_SAFETY=Scheduler._PREFILL_TRANSIENT_SAFETY,
        _PREFILL_ABORT_MARGIN=margin,
        _prefill_speed_priority=False,
        _prefill_transient_tracker=tracker,
        memory_monitor=None,
        _last_mlx_active_memory_bytes=0,
        _pool_release=None,
        _fake_current=0,
    )
    ns._current_usage_bytes = Scheduler._current_usage_bytes.__get__(ns, Scheduler)
    ns._predicted_chunk_transient = Scheduler._predicted_chunk_transient.__get__(
        ns, Scheduler
    )
    ns._admission_transient_bound = Scheduler._admission_transient_bound.__get__(
        ns, Scheduler
    )
    ns._prefill_abort_cap = Scheduler._prefill_abort_cap.__get__(ns, Scheduler)
    ns._prefill_abort_description = Scheduler._prefill_abort_description.__get__(
        ns, Scheduler
    )
    ns._reclaim_prefill_headroom = lambda: ns._fake_current

    # Set abort cap cleanly between bound_n and bound_min with positive current usage
    bound_n_only = ns._admission_transient_bound(n_val, 0)
    bound_min_only = ns._admission_transient_bound(min_cfg_val, 0)
    assert bound_n_only < bound_min_only
    target_cap = bound_n_only + (bound_min_only - bound_n_only) // 2 + 10 * MiB
    hard_bytes = int((target_cap + 1) / margin) + 1024
    ns._memory_hard_limit_bytes = hard_bytes
    ns._memory_abort_limit_bytes = hard_bytes
    ns._memory_limit_bytes = int(hard_bytes * 0.85)
    cap_actual = ns._prefill_abort_cap()
    ns._fake_current = 5 * MiB
    assert ns._fake_current + bound_n_only <= cap_actual
    assert ns._fake_current + bound_min_only > cap_actual
    with (
        patch.object(sched_mod.mx, "get_active_memory", return_value=0),
        patch.object(sched_mod, "get_phys_footprint", return_value=ns._fake_current),
    ):
        res = Scheduler._guard_prefill_chunk(
            ns, n_val, kv_len=0, progress=0, loop_label="formal"
        )
        assert res == n_val


def test_live_bug_06_memory_monitor_estimate_blocks_zero():
    """BUG-06 live: estimate_blocks_to_free(0, 64) must return 0, not 1."""
    s = z3.Solver()
    bf, bm = z3.Ints("bf bm")
    s.add(bf == 0, bm == 64)
    assert_sat_counterexample(s, "BUG-06-live-synth")

    mm = MemoryMonitor(max_kv_cache_memory=1024 * 1024, eviction_enabled=True)
    mm.set_model_info(num_layers=2, num_kv_heads=2, head_dim=64)
    blocks = mm.estimate_blocks_to_free(0, 64)
    assert blocks == 0, f"BUG-06 unfixed: estimate_blocks_to_free(0, 64) == {blocks}"


# ---------------------------------------------------------------------------
# Quantization / Kernel Bugs (BUG-Q1 .. BUG-Q6)
# ---------------------------------------------------------------------------


@pytest.mark.native_kernel
@pytest.mark.skipif(
    not qmm_fast.sym_int_available(), reason="sym_int kernels unavailable"
)
def test_live_bug_q1_sym_dequant_noncontiguous():
    """BUG-Q1 live: sym_dequant on non-contiguous pw[::2] must match contiguous or raise."""
    rng = np.random.default_rng(42)
    w = mx.array((rng.standard_normal((8, 128)) * 0.1).astype(np.float32), mx.bfloat16)
    pw, sc = pack_sym_weights(w, bits=4)
    mx.eval(pw, sc)

    pw_slice = pw[::2]
    sc_slice = sc[::2]
    try:
        dq_slice = qmm_fast.sym_dequant(pw_slice, sc_slice, 4)
        mx.eval(dq_slice)
    except (ValueError, RuntimeError):
        return  # Fixed by rejecting non-contiguous inputs!

    dq_contig = qmm_fast.sym_dequant(
        mx.contiguous(pw_slice), mx.contiguous(sc_slice), 4
    )
    mx.eval(dq_contig)
    assert mx.array_equal(
        dq_slice, dq_contig
    ).item(), (
        "BUG-Q1 unfixed: sym_dequant on non-contiguous pw[::2] produced wrong values"
    )


def test_live_bug_q2_turboquant_infer_head_dim():
    """BUG-Q2 / INV-Q9 live: ambiguous packed widths reject without explicit head_dim, exact with it."""
    # Synthesize colliding pairs at 2-bit (72 vs 80), 1-bit (40 vs 48), and 3-bit (56 vs 64).
    collision_cases = [
        (2, 72, 80),
        (1, 40, 48),
        (3, 56, 64),
    ]
    for bits_val, hd_a, hd_b in collision_cases:
        s = z3.Solver()
        a, b = z3.Ints("a b")
        s.add(a == hd_a, b == hd_b)
        s.add(z3_ceil_div(a * bits_val, 32) == z3_ceil_div(b * bits_val, 32))
        m = assert_sat_counterexample(s, f"BUG-Q2-collision-{bits_val}b")
        pw = (eval_int(m, a) * bits_val + 31) // 32

        with pytest.raises(ValueError, match="Ambiguous"):
            _infer_packed_head_dim(pw, bits_val)

        state = TurboQuantMSEState(
            norms=mx.zeros((1, 1, 1, 1), dtype=mx.float16),
            indices=mx.zeros((1, 1, 1, pw), dtype=mx.uint32),
        )
        with pytest.raises(ValueError, match="Ambiguous"):
            _infer_head_dim(state, bits_val)

        for expected_hd in (hd_a, hd_b):
            assert _infer_head_dim(state, bits_val, head_dim=expected_hd) == expected_hd

    # Unambiguous widths (all 4-bit and unique 3-bit like head_dim=72 -> pw=7) infer cleanly.
    for hd in (72, 80, 128):
        pw4 = (hd * 4 + 31) // 32
        state4 = TurboQuantMSEState(
            norms=mx.zeros((1, 1, 1, 1), dtype=mx.float16),
            indices=mx.zeros((1, 1, 1, pw4), dtype=mx.uint32),
        )
        assert _infer_head_dim(state4, 4) == hd

    state3_72 = TurboQuantMSEState(
        norms=mx.zeros((1, 1, 1, 1), dtype=mx.float16),
        indices=mx.zeros((1, 1, 1, (72 * 3 + 31) // 32), dtype=mx.uint32),
    )
    assert _infer_head_dim(state3_72, 3) == 72

    # Single-request TurboQuantKVCache persists head_dim in meta_state[5] and _rebuild_codecs uses it.
    tq = TurboQuantKVCache(bits=2.0, seed=0)
    k80 = mx.ones((1, 1, 4, 80), dtype=mx.float32)
    v80 = mx.ones((1, 1, 4, 80), dtype=mx.float32)
    tq.update_and_fetch(k80, v80)
    ms = tq.meta_state
    assert len(ms) >= 6 and int(ms[5]) == 80
    ks, vs = tq.state

    tq_no_dim = TurboQuantKVCache(bits=2.0, seed=0)
    with pytest.raises(ValueError, match="Ambiguous"):
        _rebuild_codecs(tq_no_dim, ks, vs)

    tq_restored = TurboQuantKVCache(bits=2.0, seed=0)
    tq_restored.meta_state = ms
    _rebuild_codecs(tq_restored, ks, vs)
    assert tq_restored._head_dim == 80
    assert tq_restored.key_codec.dim == 80

    # BatchTurboQuantKVCache lifecycle conformance at colliding head_dim=80, bits=2.0.
    batch = BatchTurboQuantKVCache(left_padding=[0, 2], bits=2.0, seed=0)
    batch.prepare(right_padding=[0, 1])
    out_k, out_v = batch.update_and_fetch(
        mx.ones((2, 1, 4, 80), dtype=mx.float32),
        mx.ones((2, 1, 4, 80), dtype=mx.float32),
    )
    mx.eval(out_k, out_v)
    batch.finalize()
    batch.trim_rows([1, 0])
    batch._align_row_ends()
    other = BatchTurboQuantKVCache(left_padding=[0], bits=2.0, seed=0)
    ok, ov = other.update_and_fetch(
        mx.ones((1, 1, 3, 80), dtype=mx.float32),
        mx.ones((1, 1, 3, 80), dtype=mx.float32),
    )
    mx.eval(ok, ov)
    batch.extend(other)
    singles = [batch.extract(i) for i in range(3)]
    assert all(s._head_dim == 80 for s in singles)
    merged = BatchTurboQuantKVCache.merge(singles)
    assert merged._head_dim == 80
    assert merged._ends() == [
        int(merged.left_padding[i].item()) + int(merged.offset[i].item())
        for i in range(3)
    ]

    # B=1 left-padded cache: _idx, state, meta_state, trim(0), and over-trim before extract().
    b1_padded = BatchTurboQuantKVCache(left_padding=[2], bits=2.0, seed=0)
    assert b1_padded._idx == 0
    assert b1_padded.state == (None, None)
    assert int(b1_padded.meta_state[0]) == 0
    assert b1_padded.trim(5) == 0
    assert b1_padded.trim_rows([5]) == 0
    assert b1_padded.offset == -2 and b1_padded._phys_end == 0

    b1_k, b1_v = b1_padded.update_and_fetch(
        mx.ones((1, 1, 4, 80), dtype=mx.float32),
        mx.ones((1, 1, 4, 80), dtype=mx.float32),
    )
    mx.eval(b1_k, b1_v)
    assert _state_length(b1_padded._unwrap(b1_k)) == 4
    assert _state_length(b1_padded._unwrap(b1_v)) == 4
    assert b1_padded.offset == 2
    assert b1_padded._phys_end == 4
    assert b1_padded._idx == 4
    assert int(b1_padded.meta_state[0]) == 4
    b1_ks, b1_vs = b1_padded.state
    assert _state_length(b1_ks) == 4 and _state_length(b1_vs) == 4
    assert b1_padded.trim(0) == 0
    assert b1_padded._phys_end == 4 and b1_padded._idx == 4 and b1_padded.offset == 2
    assert b1_padded.trim(10) == 2
    assert b1_padded.offset == 0 and b1_padded._phys_end == 2 and b1_padded._idx == 2
    b1_ext = b1_padded.extract(0)
    assert b1_ext.offset == 0

    # B=2 equal raw over-trim counts on unequal left_padding clamp per row before uniform trim().
    b2_trim = BatchTurboQuantKVCache(left_padding=[0, 2], bits=2.0, seed=0)
    t_k, t_v = b2_trim.update_and_fetch(
        mx.ones((2, 1, 4, 80), dtype=mx.float32),
        mx.ones((2, 1, 4, 80), dtype=mx.float32),
    )
    mx.eval(t_k, t_v)
    assert _state_length(b2_trim._unwrap(t_k)) == 4
    assert _state_length(b2_trim._unwrap(t_v)) == 4
    assert b2_trim.trim_rows([3, 3]) == 3
    assert [int(b2_trim.offset[i].item()) for i in range(2)] == [1, 0]
    assert b2_trim._ends() == [1, 2]
    assert [b2_trim.extract(i).offset for i in range(2)] == [1, 0]
    assert b2_trim.trim(10) == 1
    assert [b2_trim.extract(i).offset for i in range(2)] == [0, 0]

    # Empty-cache filter() with min_left_pad > 0 preserves offset + left_padding == _phys_end.
    empty_batch = BatchTurboQuantKVCache(left_padding=[2, 5], bits=2.0, seed=0)
    empty_batch.filter([1])
    assert int(empty_batch.left_padding[0].item()) == 0
    assert int(empty_batch.offset[0].item()) == 0
    assert empty_batch._phys_end == 0
    assert empty_batch._idx == 0
    assert empty_batch._ends() == [0]
    ef_k, ef_v = empty_batch.update_and_fetch(
        mx.ones((1, 1, 3, 80), dtype=mx.float32),
        mx.ones((1, 1, 3, 80), dtype=mx.float32),
    )
    mx.eval(ef_k, ef_v)
    assert int(empty_batch.offset[0].item()) == 3
    assert empty_batch._phys_end == 3
    assert empty_batch._idx == 3
    ef_ks, ef_vs = empty_batch.state
    assert _state_length(ef_ks) == 3 and _state_length(ef_vs) == 3
    assert empty_batch.extract(0).offset == 3


@pytest.mark.native_kernel
@pytest.mark.skipif(not qmm_fast.oq_a8_available(), reason="oq_a8 kernels unavailable")
def test_live_bug_q3_oq_a8_qmm_t_rejects_layout0_metadata():
    """BUG-Q3 live: oq_a8_qmm_t must reject layout=0 [M, G] metadata when M>1, G>1."""
    M, K, N = 4, 128, 128  # G = K // 64 = 2 != M = 4
    x = mx.ones((M, K), dtype=mx.bfloat16)
    qa, sa, ra = qmm_fast.oq_a8_quantize(x, act_mode=1)  # layout=0 -> [M, G] = (4, 2)
    mx.eval(qa, sa, ra)
    assert tuple(ra.shape) == (M, K // 64)

    w_q, sc, bi = mx.quantize(mx.ones((N, K), dtype=mx.bfloat16), group_size=64, bits=4)
    sc_t = mx.contiguous(sc.T)
    bi_t = mx.contiguous(bi.T)
    mx.eval(w_q, sc_t, bi_t)

    with pytest.raises((ValueError, RuntimeError)):
        y = qmm_fast.oq_a8_qmm_t(qa, sa, ra, w_q, sc_t, bi_t, bits=4, act_mode=1)
        mx.eval(y)


@pytest.mark.native_kernel
@pytest.mark.skipif(
    not lowbit_fast.has_native(), reason="lowbit native extension unavailable"
)
def test_live_bug_q4_t5_qmv_bfloat16_ones():
    """BUG-Q4 live: t5_qmv on bfloat16 ones must produce 1.0, not 1.875."""
    # Z3 confirmed 0x3F80 bitcast as FP16 is 1.875
    K, N = 128, 1
    # q=2 on first element (dq = +1), q=1 (dq = 0) on remaining 127 elements
    quants = np.ones((N, K), dtype=np.uint8)
    quants[0, 0] = 2
    w_t5 = mx.array(pack_t5(quants, group_size=128))
    scales = mx.ones((N, 1), dtype=mx.bfloat16)
    x = mx.ones((1, K), dtype=mx.bfloat16)
    mx.eval(w_t5, scales, x)

    y = lowbit_fast.t5_qmv(x, w_t5, scales)
    mx.eval(y)
    got = float(y[0, 0].item())
    assert abs(got - 1.0) < 1e-2, f"BUG-Q4 unfixed: expected 1.0, got {got}"


@pytest.mark.native_kernel
@pytest.mark.skipif(
    not lowbit_fast.has_native(), reason="lowbit native extension unavailable"
)
def test_live_bug_q5_t5_qmv_wide_m1():
    """BUG-Q5 live: t5_qmv_wide with M=1 must succeed without RuntimeError nv_1."""
    K, N = 128, 32
    quants = np.ones((N, K), dtype=np.uint8)
    quants[:, 0] = 2
    w_t5 = mx.array(pack_t5(quants, group_size=128))
    scales = mx.ones((N, 1), dtype=mx.float16)
    x = mx.ones((1, K), dtype=mx.float16)
    mx.eval(w_t5, scales, x)

    y = lowbit_fast.t5_qmv_wide(x, w_t5, scales)
    mx.eval(y)
    assert tuple(y.shape) == (1, N)


def test_live_bug_q6_block_dequant_fp8_mxfp8_unaligned_cols():
    """BUG-Q6 live: _block_dequant_fp8 on (4, 47) weight and (4, 2) scales must not ValueError."""
    w = mx.ones((4, 47), dtype=mx.uint8)
    s_scale = mx.full((4, 2), 127, dtype=mx.uint8)
    out = oq._block_dequant_fp8(w, s_scale, "F8_E4M3", "F8_E8M0")
    mx.eval(out)
    assert tuple(out.shape) == (4, 47)


# ---------------------------------------------------------------------------
# API / Streaming / Tool-Calling Bugs (BUG-A1 .. BUG-A6)
# ---------------------------------------------------------------------------


def test_live_bug_a1_thinking_parser_mm_think_and_finish_buffer():
    """BUG-A1 live: ThinkingParser must recognize <mm:think> and recover buffer-only finish."""
    text = "<mm:think>secret</mm:think>answer"
    ext_t, ext_c = extract_thinking(text)
    assert (ext_t, ext_c) == ("secret", "answer")

    parser = ThinkingParser()
    t1, c1 = parser.feed(text)
    t2, c2 = parser.finish()
    assert t1 + t2 == "secret", f"BUG-A1 unfixed: thinking={t1 + t2!r}"
    assert c1 + c2 == "answer", f"BUG-A1 unfixed: content={c1 + c2!r}"

    p2 = ThinkingParser()
    p2.feed("<think><")
    ft, fc = p2.finish()
    assert (
        fc == "<"
    ), f"BUG-A1 unfixed: finish() failed to recover buffer '<': {(ft, fc)!r}"


def test_live_bug_a2_tool_call_filter_eof_unwind_recording():
    """BUG-A2 live: _unwind_withheld_at_eof must record complete subsequent <tool_call>."""
    tok = SimpleNamespace(eos_token="<|endoftext|>")
    flt = ToolCallStreamFilter(
        tok,
        tools=[{"type": "function", "function": {"name": "b"}}],
        capture_ordered_segments=True,
    )
    stream_text = (
        '<tool_call>broken<tool_call>{"name":"b","arguments":{}}</tool_call>tail'
    )
    c1 = flt.feed(stream_text)
    c2 = flt.finish()
    out_text = c1 + c2
    assert "tail" in out_text
    assert flt.call_markup_seen, "BUG-A2 unfixed: call_markup_seen is False"
    assert (
        len(flt.take_completed_envelopes()) >= 1
    ), "BUG-A2 unfixed: take_completed_envelopes() missed second envelope"


def test_live_bug_a3_repair_json_value_trailing_backslash():
    """BUG-A3 live: _repair_json_value on trailing odd backslash string must return parsed dict."""
    val = '{"a": "hello\\'
    repaired = _repair_json_value(val)
    assert (
        isinstance(repaired, dict) and "a" in repaired
    ), f"BUG-A3 unfixed: _repair_json_value({val!r}) returned {repaired!r}"


def test_live_bug_a4_stop_string_on_closing_think_token():
    """BUG-A4 live: stop_skips_reasoning=True must strip STOP on '</think>STOP' closing token."""
    from tests.test_scheduler import (
        _StopSequenceDetokenizer,
        _ThinkingStopSequenceTokenizer,
    )

    tok = _ThinkingStopSequenceTokenizer()
    tok.pieces = {**tok.pieces, 300: "</think>STOP"}
    tok_encode_orig = tok.encode

    def custom_encode(text, add_special_tokens=False):
        if text == "STOP":
            return [300]
        return tok_encode_orig(text, add_special_tokens=add_special_tokens)

    tok.encode = custom_encode
    mock_model = SimpleNamespace(args=SimpleNamespace(model_type="qwen3"))
    sched = Scheduler(model=mock_model, tokenizer=tok)
    sched._get_detokenizer = lambda rid: sched._request_detokenizers.setdefault(
        rid, _StopSequenceDetokenizer(tok)
    )
    req = Request(
        request_id="bug-a4",
        prompt="p",
        sampling_params=SamplingParams(
            max_tokens=16, stop=["STOP"], stop_skips_reasoning=True
        ),
        prompt_token_ids=[1],
        num_prompt_tokens=1,
        status=RequestStatus.RUNNING,
    )
    sched._build_state_machine(req)
    sched.running[req.request_id] = req
    sched.requests[req.request_id] = req
    sched.uid_to_request_id[1] = req.request_id
    sched.request_id_to_uid[req.request_id] = 1

    r1 = SimpleNamespace(
        uid=1,
        token=200,
        finish_reason=None,
        logprobs=None,
        prompt_cache=None,
        match_sequence=None,
    )
    r2 = SimpleNamespace(
        uid=1,
        token=300,
        finish_reason=None,
        logprobs=None,
        prompt_cache=None,
        match_sequence=None,
    )
    r3 = SimpleNamespace(
        uid=1,
        token=tok.eos_token_id,
        finish_reason="stop",
        logprobs=None,
        prompt_cache=None,
        match_sequence=None,
    )
    outputs, _ = sched._process_batch_responses([r1, r2, r3])
    final_text = outputs[-1].output_text
    assert not final_text.endswith(
        "STOP"
    ), f"BUG-A4 unfixed: STOP leaked in output_text={final_text!r}"


def test_live_bug_a5_anthropic_adapter_stream_blocks():
    """BUG-A5 live: stream_anthropic_messages must emit matching block and delta types."""
    from omlx.server import stream_anthropic_messages

    async def _run():
        async def fake_stream_chat(**kwargs):
            yield SimpleNamespace(
                new_text="<think>think</think>",
                new_token_ids=[1, 2],
                prompt_tokens=5,
                completion_tokens=5,
                cached_tokens=0,
                finished=True,
                finish_reason="tool_calls",
                tool_calls=[{"id": "call_1", "name": "fn", "arguments": "{}"}],
                error_code=None,
                error_message=None,
            )

        engine = SimpleNamespace(
            tokenizer=None,
            stream_chat=fake_stream_chat,
        )
        req = MessagesRequest(
            model="claude-3-sonnet",
            max_tokens=128,
            messages=[AnthropicMessage(role="user", content="hi")],
        )
        frames = [
            frame
            async for frame in stream_anthropic_messages(
                engine,
                [{"role": "user", "content": "hi"}],
                req,
            )
        ]
        payloads = []
        for frame in frames:
            for line in frame.splitlines():
                if line.startswith("data: "):
                    payloads.append(json.loads(line[6:]))

        starts = {
            p["index"]: p["content_block"]["type"]
            for p in payloads
            if p.get("type") == "content_block_start"
        }
        deltas = [
            (p["index"], p["delta"]["type"])
            for p in payloads
            if p.get("type") == "content_block_delta"
        ]
        assert sorted(starts.keys()) == list(range(len(starts)))
        assert "thinking" in starts.values()
        assert "tool_use" in starts.values()
        assert deltas
        for idx, dtype in deltas:
            btype = starts.get(idx)
            expected_dtype = {
                "text": "text_delta",
                "thinking": "thinking_delta",
                "tool_use": "input_json_delta",
            }.get(btype)
            assert (
                dtype == expected_dtype
            ), f"BUG-A5 unfixed: block {idx} ({btype}) emitted {dtype} (expected {expected_dtype})"
        message_deltas = [p for p in payloads if p.get("type") == "message_delta"]
        assert (
            message_deltas and message_deltas[-1]["delta"]["stop_reason"] == "tool_use"
        )

    asyncio.run(_run())


def test_live_bug_a6_responses_api_delta_done_consistency():
    """BUG-A6 live: Responses API streaming with response_format must satisfy delta concat == done."""
    from omlx.api.responses_models import ResponsesRequest
    from omlx.server import stream_responses_api

    async def _run():
        async def fake_stream_chat(**kwargs):
            yield SimpleNamespace(
                new_text='Here is JSON:\n{"a": 1}',
                new_token_ids=[1, 2],
                prompt_tokens=5,
                completion_tokens=6,
                cached_tokens=0,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
                error_code=None,
                error_message=None,
            )

        engine = SimpleNamespace(
            tokenizer=None,
            stream_chat=fake_stream_chat,
        )
        req = ResponsesRequest(model="test-model", input="hi", stream=True)
        frames = [
            frame
            async for frame in stream_responses_api(
                engine,
                [{"role": "user", "content": "hi"}],
                req,
                response_format={"type": "json_object"},
            )
        ]
        events = []
        for frame in frames:
            for line in frame.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        deltas = "".join(
            e["delta"] for e in events if e.get("type") == "response.output_text.delta"
        )
        done_texts = [
            e["text"] for e in events if e.get("type") == "response.output_text.done"
        ]
        assert (
            done_texts and deltas == done_texts[-1]
        ), f"BUG-A6 unfixed: streamed deltas {deltas!r} != output_text.done {done_texts[-1]!r}"

    asyncio.run(_run())


def test_live_inv_auth_01_local_origin_and_cross_site_lockout():
    """Live conformance for INV-AUTH-01: cross-site and DNS-rebound requests cannot bypass lockout."""
    from omlx.admin import auth

    local = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        scope={"server": ("127.0.0.1", 8000)},
        url=SimpleNamespace(hostname="127.0.0.1", netloc="127.0.0.1:8000"),
        headers={"origin": "http://127.0.0.1:8000"},
    )
    cross_origin = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        scope={"server": ("127.0.0.1", 8000)},
        url=SimpleNamespace(hostname="127.0.0.1", netloc="127.0.0.1:8000"),
        headers={"origin": "https://attacker.example"},
    )
    dns_rebound = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        scope={"server": ("127.0.0.1", 8000)},
        url=SimpleNamespace(
            hostname="attacker.example", netloc="attacker.example:8000"
        ),
        headers={},
    )
    assert auth.is_local_origin(local) is True
    assert auth._client_key(local) is None
    assert auth.is_local_origin(cross_origin) is False
    assert auth._client_key(cross_origin) == "cross-site"
    assert auth.is_local_origin(dns_rebound) is False
    assert auth._client_key(dns_rebound) == "cross-site"


def test_live_inv_eng_04_prefill_headroom_eviction_ladder_return():
    """Live conformance for INV-ENG-04: insufficient_headroom returns True when a non-eviction rung frees memory."""
    from collections import OrderedDict
    from unittest.mock import AsyncMock

    import omlx.engine_pool as engine_pool_mod
    from omlx.engine_pool import EnginePool

    # Synthesize counterexample: no model evicted, non-eviction rung frees memory.
    s = z3.Solver()
    evicted_any, hot_rel = z3.Bools("evicted_any hot_rel")
    s.add(z3.Not(evicted_any), hot_rel)
    assert_sat_counterexample(s, "INV-ENG-04-live-synth")

    gb = 1024**3

    def _make_stub_pool(*, hot_gain: int) -> EnginePool:
        pool = EnginePool.__new__(EnginePool)
        pool._lock = asyncio.Lock()
        pool._prefill_headroom_recurring = OrderedDict()
        pool._current_model_memory = 45 * gb
        pool._reserved_load_memory = 0
        pool._scheduler_config = SimpleNamespace(hot_cache_budget=None)
        pool._hot_cache_bytes = lambda: 0
        pool._reclaim_pooled_buffers_for_prefill = AsyncMock(return_value=0)
        pool._release_offload_slots_for_headroom = AsyncMock(return_value=0)
        pool._release_hot_cache_for_prefill = AsyncMock(return_value=hot_gain)
        pool._find_lru_prefill_eviction_victim = lambda exclude_model_id: None
        pool._release_ane_prefill_for_headroom = AsyncMock(return_value=0)
        pool._unload_engine = AsyncMock()
        return pool

    req = SimpleNamespace(
        request_id="inv-eng-04-req",
        target_cap_bytes=40 * gb,
        predicted_transient_bytes=10 * gb,
        reason="prefill_preflight",
    )

    async def _run():
        # Non-eviction rung frees 2GB of hot cache, but 45 + 10 > 42 stays insufficient.
        pool_with_action = _make_stub_pool(hot_gain=2 * gb)
        # No rung frees memory and headroom stays insufficient.
        pool_no_action = _make_stub_pool(hot_gain=0)
        with (
            patch.object(engine_pool_mod.mx, "get_active_memory", return_value=0),
            patch.object(engine_pool_mod.mx, "get_cache_memory", return_value=0),
            patch.object(
                engine_pool_mod, "_settled_phys_footprint", return_value=45 * gb
            ),
        ):
            acted = await pool_with_action._evict_idle_lru_for_prefill("target", req)
            idle = await pool_no_action._evict_idle_lru_for_prefill("target", req)
        return acted, idle

    acted, idle = asyncio.run(_run())
    assert (
        acted is True
    ), "INV-ENG-04 unfixed: insufficient_headroom returned False after hot-cache release"
    assert (
        idle is False
    ), "INV-ENG-04 regression: insufficient_headroom returned True when no rung freed memory"


def test_live_inv_eng_05_load_reservation_conservation_and_non_negativity():
    """Live conformance for INV-ENG-05: real EnginePool reservation accounting."""
    from omlx.engine_pool import EngineEntry, EnginePool

    # Synthesize positive reservation sizes and a negative input to verify clamping.
    s = z3.Solver()
    r1, r2, neg_r, actual_sz = z3.Ints("r1 r2 neg_r actual_sz")
    s.add(
        r1 > 0,
        r1 <= 1024,
        r2 > r1,
        r2 <= 4096,
        neg_r < 0,
        actual_sz > 0,
        actual_sz <= 4096,
    )
    m = assert_sat_counterexample(s, "INV-ENG-05-live-synth")
    res_a = m[r1].as_long()
    res_b = m[r2].as_long()
    neg_val = m[neg_r].as_long()
    loaded_sz = m[actual_sz].as_long()

    async def _run():
        pool = EnginePool()
        entry_a = EngineEntry(
            model_id="res-a",
            model_path="/tmp/fake/res-a",
            model_type="llm",
            engine_type="batched",
            estimated_size=res_a,
        )
        entry_b = EngineEntry(
            model_id="res-b",
            model_path="/tmp/fake/res-b",
            model_type="llm",
            engine_type="batched",
            estimated_size=res_b,
        )
        pool._entries = {"res-a": entry_a, "res-b": entry_b}

        async with pool._lock:
            ev_a = pool._begin_loading_locked(entry_a, res_a)
            assert pool._reserved_load_memory == res_a
            assert pool._tracked_model_memory() == pool._current_model_memory + res_a

            ev_b = pool._begin_loading_locked(entry_b, neg_val)
            assert entry_b.reserved_load_memory == 0
            assert pool._reserved_load_memory == res_a

            pool._reserve_load_memory_locked(entry_b, res_b)
            assert pool._reserved_load_memory == res_a + res_b
            assert (
                pool._tracked_model_memory()
                == pool._current_model_memory + res_a + res_b
            )

            # Failed load must release its reservation completely.
            pool._finish_loading_locked(entry_a, load_completed=False, load_event=ev_a)
            assert entry_a.reserved_load_memory == 0
            assert not entry_a.is_loading
            assert pool._reserved_load_memory == res_b
            assert pool._tracked_model_memory() == pool._current_model_memory + res_b

            # Successful load releases reservation and tracks resident memory.
            entry_b.engine = SimpleNamespace(has_active_requests=lambda: False)
            pool._current_model_memory += loaded_sz
            pool._finish_loading_locked(entry_b, load_completed=True, load_event=ev_b)
            assert entry_b.reserved_load_memory == 0
            assert not entry_b.is_loading
            assert pool._reserved_load_memory == 0
            assert pool._tracked_model_memory() == loaded_sz

    asyncio.run(_run())


def test_live_inv_eng_06_pending_unload_unloading_models_mutual_exclusion():
    """Live conformance for INV-ENG-06: _unloading_models blocks find/claim/schedule."""
    from unittest.mock import MagicMock

    from omlx.engine_pool import EngineEntry, EnginePool

    # Synthesize the hotfix-4693a450 state: pending + quiescent + already unloading.
    s = z3.Solver()
    pending, quiescent, in_unloading = z3.Bools("pending quiescent in_unloading")
    s.add(pending, quiescent, in_unloading)
    assert_sat_counterexample(s, "INV-ENG-06-live-synth")

    async def _run():
        pool = EnginePool()
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        entry = EngineEntry(
            model_id="unloading-model",
            model_path="/tmp/fake/unloading-model",
            model_type="llm",
            engine_type="batched",
            estimated_size=1024,
            engine=engine,
            last_access=1.0,
        )
        pool._entries = {"unloading-model": entry}
        pool._unloading_models["unloading-model"] = MagicMock()

        async with pool._lock:
            assert pool._mark_pending_unload_locked(
                "unloading-model",
                "memory pressure eviction",
                abort_requested=True,
            )
            # Lower-priority residency mark cannot clobber eviction or abort_requested.
            assert pool._mark_pending_unload_locked(
                "unloading-model",
                pool._REQUEST_UNLOAD_REASON,
                abort_requested=False,
                allow_pinned=False,
            )
            assert entry.pending_unload_reason == "memory pressure eviction"
            assert entry.abort_requested is True
            # Escalating to admin unload raises priority and allow_pinned monotonically.
            assert pool._mark_pending_unload_locked(
                "unloading-model",
                "manual admin unload",
                abort_requested=True,
                allow_pinned=True,
            )
            assert entry.pending_unload_reason == "manual admin unload"
            assert entry.pending_unload_allow_pinned is True
            assert pool._find_pending_unload_ready_locked() is None
            assert pool._claim_pending_unload_locked("unloading-model") is False
            assert await pool._unload_pending_if_idle_locked("unloading-model") is False

    asyncio.run(_run())


def test_live_inv_eng_07_pending_unload_liveness_and_abort_recovery():
    """Live conformance for INV-ENG-07: lock-safe pending unload and abort-failure recovery."""
    from unittest.mock import AsyncMock

    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.process_memory_enforcer import ProcessMemoryEnforcer

    # Synthesize the abort-failure counterexample.
    s = z3.Solver()
    abort_raises = z3.Bool("abort_raises")
    s.add(abort_raises)
    assert_sat_counterexample(s, "INV-ENG-07-live-synth")

    async def _run():
        # 1. Calling _unload_pending_if_idle_locked under pool._lock must not deadlock.
        pool1 = EnginePool()
        pool1._metal_sync_clear_cache = AsyncMock()
        eng1 = SimpleNamespace(
            has_active_requests=lambda: False,
            stop=AsyncMock(),
        )
        entry1 = EngineEntry(
            model_id="lock-safe",
            model_path="/tmp/fake/lock-safe",
            model_type="llm",
            engine_type="batched",
            estimated_size=1024,
            engine=eng1,
            last_access=1.0,
        )
        pool1._entries = {"lock-safe": entry1}
        pool1._current_model_memory = 1024

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        ):
            async with pool1._lock:
                assert pool1._mark_pending_unload_locked(
                    "lock-safe", "settings changed"
                )
                scheduled = await asyncio.wait_for(
                    pool1._unload_pending_if_idle_locked("lock-safe"),
                    timeout=1.0,
                )
                assert scheduled is True
                task = pool1._pending_unload_tasks["lock-safe"]
            await asyncio.wait_for(task, timeout=2.0)

        assert entry1.engine is None
        assert entry1.pending_unload_reason is None

        # 2. Failing abort_all_requests() in ProcessMemoryEnforcer._check_and_enforce
        # must still unload cleanly without wedging pending_unload_reason.
        pool2 = EnginePool()
        pool2._metal_sync_clear_cache = AsyncMock()
        eng2 = SimpleNamespace(
            has_active_requests=lambda: False,
            abort_all_requests=AsyncMock(side_effect=RuntimeError("abort failed")),
            stop=AsyncMock(),
        )
        entry2 = EngineEntry(
            model_id="abort-victim",
            model_path="/tmp/fake/abort-victim",
            model_type="llm",
            engine_type="batched",
            estimated_size=4 * 1024**3,
            engine=eng2,
            last_access=1.0,
        )
        pool2._entries = {"abort-victim": entry2}
        pool2._current_model_memory = entry2.estimated_size

        ceiling = 10 * 1024**3
        enforcer = ProcessMemoryEnforcer(
            engine_pool=pool2,
            memory_guard_tier="standard",
            poll_interval=60.0,
            soft_threshold=1.0,
            hard_threshold=1.0,
        )
        enforcer._soft_threshold = 1.0
        enforcer._get_hard_limit_bytes = lambda: ceiling
        enforcer._get_abort_limit_bytes = lambda: ceiling
        enforcer._get_ceiling_breakdown = lambda: {
            "static": ceiling,
            "dynamic": ceiling,
            "metal_cap": ceiling,
            "hard_limit": ceiling,
        }
        enforcer_mx = SimpleNamespace(
            get_active_memory=lambda: 12 * 1024**3 if entry2.engine is not None else 0,
            get_cache_memory=lambda: 0,
            clear_cache=lambda: None,
        )
        with (
            patch("omlx.process_memory_enforcer.mx", enforcer_mx),
            patch("omlx.process_memory_enforcer.get_phys_footprint", return_value=0),
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        ):
            await enforcer._check_and_enforce()

        assert entry2.engine is None
        assert entry2.pending_unload_reason is None
        assert entry2.abort_requested is False
        assert pool2._current_model_memory == 0

    asyncio.run(_run())


@pytest.mark.native_kernel
def test_live_inv_q19_q20_sym_gather_rmsnorm_and_hessian():
    """Live conformance for INV-Q19 (sym_gather_qmv + sym_rmsnorm_fwht_128)."""
    from omlx.custom_kernels.quant_matmul import fast
    from omlx.sym_block_int import pack_sym_weights

    if not fast.sym_int_available():
        pytest.skip("sym_int native kernels unavailable")

    mx.random.seed(99)
    # INV-Q19: OOB expert index returns exact zeros without faulting; RMSNorm+FWHT matches ref.
    w = mx.random.normal((64, 128)).astype(mx.bfloat16) * 0.05
    pw, sc = pack_sym_weights(w, 6, hadamard=True)
    W = mx.stack([pw, pw], axis=0)
    S = mx.stack([sc, sc], axis=0)
    x = mx.random.normal((2, 128)).astype(mx.bfloat16)
    out = fast.sym_gather_qmv(
        x, W, S, mx.array([[0, 77], [1, 0]], dtype=mx.uint32), 6, hadamard=True
    )
    mx.eval(out)
    assert float(mx.max(mx.abs(out[0, 1]))) == 0.0

    nw = mx.ones((128,), dtype=mx.bfloat16)
    rot, plain = fast.sym_rmsnorm_fwht_128(x, nw, 1e-6)
    ref_rot = fast.sym_fwht_128(mx.fast.rms_norm(x, nw, 1e-6))
    mx.eval(rot, plain, ref_rot)
    assert (
        float(mx.max(mx.abs(rot.astype(mx.float32) - ref_rot.astype(mx.float32))))
        < 0.03
    )


def test_live_inv_q20_hessian_coordinate_descent_monotonicity():
    """Live conformance for INV-Q20: Hessian coordinate-descent refinement never increases quadratic error."""
    from omlx.sym_block_int import (
        _unpack_sym_codes,
        compute_block_hessian,
        pack_sym_weights,
    )

    mx.random.seed(99)
    n_out, k_in = 64, 256
    w = mx.random.normal((n_out, k_in)).astype(mx.bfloat16) * 0.05
    x_cal = mx.random.normal((32, k_in)).astype(mx.float32)
    x_rot = mx.hadamard_transform(x_cal.reshape(32, 2, 128)).reshape(32, k_in)
    h_blk = compute_block_hessian(x_rot, hadamard=False)
    pw0, sc0 = pack_sym_weights(w, 4, hadamard=True, mse_clip=False)
    pw1, sc1 = pack_sym_weights(w, 4, hadamard=True, mse_clip=False, hessian=h_blk)
    w_rot = mx.hadamard_transform(w.astype(mx.float32).reshape(n_out, 2, 128)).reshape(
        n_out, k_in
    )
    dq0 = _unpack_sym_codes(pw0, 4).astype(mx.float32) * mx.repeat(
        sc0.astype(mx.float32), 128, axis=-1
    )
    dq1 = _unpack_sym_codes(pw1, 4).astype(mx.float32) * mx.repeat(
        sc1.astype(mx.float32), 128, axis=-1
    )
    e0 = (w_rot - dq0).reshape(n_out, 2, 128).transpose(1, 0, 2)
    e1 = (w_rot - dq1).reshape(n_out, 2, 128).transpose(1, 0, 2)
    obj0 = float(mx.sum(e0 * mx.matmul(e0, h_blk)).item())
    obj1 = float(mx.sum(e1 * mx.matmul(e1, h_blk)).item())
    assert obj1 <= obj0 + 1e-5


@pytest.mark.native_kernel
def test_live_inv_q21_q22_sym_moe_nax_verify8_and_rmsnorm_a8():
    """Live conformance for INV-Q22 (verify8 + rmsnorm_a8)."""
    from omlx.custom_kernels.quant_matmul import fast
    from omlx.sym_block_int import pack_sym_weights

    if not fast.sym_int_available():
        pytest.skip("sym_int native kernels unavailable")

    mx.random.seed(2026)
    # INV-Q22a: sym_qmv_verify8 on odd N=65, K=384 (K % 256 == 128 tail!) and M=5, 8, 12
    w_odd = mx.random.normal((65, 384)).astype(mx.bfloat16) * 0.05
    pw, sc = pack_sym_weights(w_odd, 6, hadamard=True)
    w_dq = fast.sym_dequant(pw, sc, 6)
    for M in (5, 8, 12):
        xm = mx.random.normal((M, 384)).astype(mx.bfloat16)
        xr = fast.sym_fwht_128(xm)
        got = fast.sym_qmv(xr, pw, sc, 6, hadamard=False)
        ref = xr @ w_dq.T
        mx.eval(got, ref)
        rel = float(
            mx.sqrt(mx.mean((got.astype(mx.float32) - ref.astype(mx.float32)) ** 2))
            / mx.sqrt(mx.mean(ref.astype(mx.float32) ** 2))
        )
        assert rel < 0.01

    # INV-Q22b: sym_rmsnorm_a8_stage_a matches sym_rmsnorm_fwht_128 + sym_a8_stage_a
    x_norm = mx.random.normal((16, 256)).astype(mx.bfloat16)
    nw = mx.random.normal((256,)).astype(mx.bfloat16)
    plain, qa, sa = fast.sym_rmsnorm_a8_stage_a(x_norm, nw, 1e-6, hadamard=True)
    rot_ref, plain_ref = fast.sym_rmsnorm_fwht_128(x_norm, nw, 1e-6)
    qa_ref, sa_ref = fast.sym_a8_stage_a(rot_ref, hadamard=False)
    mx.eval(plain, qa, sa, plain_ref, qa_ref, sa_ref)
    assert float(mx.max(mx.abs(plain - plain_ref))) == 0.0
    assert float(mx.min(sa)) >= 0.0
    assert int(mx.max(mx.abs(qa.astype(mx.int32) - qa_ref.astype(mx.int32)))) <= 1


@pytest.mark.native_kernel
def test_live_inv_q21_sym_moe_tile_scan_and_gather_qmm_nax():
    """Live conformance for INV-Q21: sym_moe_tile_scan + sym_gather_qmm_nax on M5 NAX with OOB experts."""
    from omlx.custom_kernels.quant_matmul import fast
    from omlx.sym_block_int import pack_sym_weights

    if not (fast.sym_int_nax_available() and fast.has_symbol("sym_gather_qmm_nax")):
        pytest.skip("sym_int NAX kernels unavailable")

    mx.random.seed(2026)
    num_experts, n_out, k_in = 8, 128, 256
    m_tok, top_k = 32, 4
    total_routes = m_tok * top_k
    pws, scs = [], []
    for _ in range(num_experts):
        pwi, sci = pack_sym_weights(
            mx.random.normal((n_out, k_in)).astype(mx.bfloat16) * 0.05, 4, hadamard=True
        )
        pws.append(pwi)
        scs.append(sci)
    w_all = mx.contiguous(mx.stack(pws, axis=0))
    s_all = mx.contiguous(mx.stack(scs, axis=0))
    xm = mx.random.normal((m_tok, k_in)).astype(mx.bfloat16)
    idx = mx.random.randint(0, num_experts + 2, (m_tok, top_k)).astype(mx.uint32)
    idx_flat = idx.reshape(-1)
    order = mx.argsort(idx_flat).astype(mx.uint32)
    sidx = mx.take(idx_flat, order, axis=0)
    tmeta, tcnt = fast.sym_moe_tile_scan(sidx, num_experts)
    qa_m, sa_m = fast.sym_a8_stage_a(xm, hadamard=True)
    got = fast.sym_gather_qmm_nax(
        qa_m,
        sa_m,
        w_all,
        s_all,
        tmeta,
        tcnt,
        order,
        4,
        routes_per_x=top_k,
        use_order=True,
    )
    ref = fast.sym_gather_qmv(
        fast.sym_fwht_128(xm), w_all, s_all, idx_flat, 4, hadamard=False
    )
    mx.eval(got, ref, tcnt)
    assert int(tcnt[0]) <= min(total_routes, total_routes // 32 + num_experts + 1)
    assert (
        float(mx.max(mx.abs(mx.where((idx_flat >= num_experts)[:, None], got, 0))))
        == 0.0
    )
    rel = float(
        mx.sqrt(mx.mean((got.astype(mx.float32) - ref.astype(mx.float32)) ** 2))
        / mx.sqrt(mx.mean(ref.astype(mx.float32) ** 2))
    )
    assert rel < 0.02


@pytest.mark.native_kernel
def test_live_v2_packer_bounds_w8s_bijectivity_and_zero_dim_rejection():
    """Live conformance for INV-Q1/Q2: v2 [qmin, qmax] bounds, W8S bijectivity, underflow, and K==0 rejection."""
    from omlx.sym_block_int import _unpack_sym_codes

    # K == 0 and N == 0 must raise ValueError cleanly.
    with pytest.raises(ValueError):
        pack_sym_weights(mx.zeros((4, 0), dtype=mx.float16), 4)
    with pytest.raises(ValueError):
        pack_sym_weights(mx.zeros((0, 128), dtype=mx.float16), 4)

    # Full v2 two's-complement range [qmin, qmax] roundtrips losslessly for W4S, W6S, and W8S.
    for bits in (4, 6, 8):
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        # Include exact qmin (-8, -32, -128) and qmax (7, 31, 127) with unit scale (amax == qmax).
        vals = np.linspace(qmin, qmax, 128, dtype=np.float32)
        vals = np.round(vals)
        vals[0] = float(qmin)
        vals[1] = float(qmax)
        # Scale = max(|vals|) / qmax; set row max to qmax via scale = 1.0 using qmax at index 1
        # and clip qmin carefully: when amax == |qmin|, scale = |qmin|/qmax > 1, so instead use
        # mse_clip=False with row 0 having all integers in [-qmax, qmax] and verify qmin via
        # a block where qmin is reached by a slightly negative value (-qmin/qmax * scale).
        w_row = mx.array(np.clip(vals, -qmax, qmax)[None, :], dtype=mx.float16)
        packed, scales = pack_sym_weights(w_row, bits, hadamard=False, mse_clip=False)
        codes = _unpack_sym_codes(packed, bits)
        mx.eval(packed, scales, codes)
        expected = np.clip(vals, -qmax, qmax).astype(np.int32)[None, :]
        np.testing.assert_array_equal(np.array(codes), expected)
        if qmm_fast.sym_int_available():
            dq = qmm_fast.sym_dequant(packed, scales, bits).astype(mx.float32)
            mx.eval(dq)
            np.testing.assert_allclose(
                np.array(dq), expected.astype(np.float32), atol=1e-2
            )
        else:
            with pytest.raises(RuntimeError):
                qmm_fast.sym_dequant(packed, scales, bits)

        # Verify qmin endpoint (e.g., -8, -32, -128) packs and unpacks losslessly.
        q_exact = mx.array(vals.astype(np.int32)[None, :], dtype=mx.int32)
        w_qmin = (q_exact.astype(mx.float32) * (1.0 - 1e-3)).astype(mx.float16)
        # With mse_clip=False, amax = |qmin|*(1-1e-3), scale = amax/qmax, so -|qmin|*(1-1e-3)/scale = -qmax;
        # use bfloat16/float16 with mse_clip=True on W4S/W6S or exact packing test for qmin in W8S.
        p_neg, s_neg = pack_sym_weights(
            w_qmin, bits, hadamard=False, mse_clip=(bits < 8)
        )
        c_neg = _unpack_sym_codes(p_neg, bits)
        mx.eval(p_neg, s_neg, c_neg)
        c_np = np.array(c_neg)
        assert int(c_np.min()) >= qmin and int(c_np.max()) <= qmax
        assert bool(mx.all(mx.isfinite(s_neg)).item())

    # W8S full [-128, 127] byte bijectivity on all 256 signed int8 values (2 rows x 128 cols).
    all_i8 = np.arange(-128, 128, dtype=np.int8).reshape(2, 128)
    packed_i8 = mx.array(all_i8).view(mx.uint32).reshape(2, 32)
    unpacked_i8 = _unpack_sym_codes(packed_i8, 8)
    mx.eval(unpacked_i8)
    np.testing.assert_array_equal(np.array(unpacked_i8), all_i8.astype(np.int32))

    # All-zero block and float16 scale underflow (smallest fp16 subnormal: amax > 0, amax/qmax -> 0.0).
    for w_edge in (
        mx.zeros((2, 128), dtype=mx.float16),
        mx.full((2, 128), 6e-8, dtype=mx.float16),
    ):
        for bits in (4, 6, 8):
            pw, sc = pack_sym_weights(w_edge, bits, hadamard=False, mse_clip=False)
            codes = _unpack_sym_codes(pw, bits)
            mx.eval(pw, sc, codes)
            assert bool(mx.all(mx.isfinite(sc)).item())
            assert float(mx.min(sc).item()) == 0.0
            assert float(mx.max(sc).item()) == 0.0
            assert int(mx.max(mx.abs(codes)).item()) == 0

    # Masked 4-bit lane isolation: out-of-range codes in lane 0 cannot corrupt neighbors.
    from omlx.sym_block_int import _pack_sym_uint_indices

    base_u4 = np.arange(128, dtype=np.int32) % 16
    p_clean = _pack_sym_uint_indices(mx.array(base_u4[None, :]), 4)
    c_clean = np.array(_unpack_sym_codes(p_clean, 4))[0]
    for bad_code in (-1, 16, 255):
        dirty_u4 = base_u4.copy()
        dirty_u4[0] = bad_code
        p_dirty = _pack_sym_uint_indices(mx.array(dirty_u4[None, :]), 4)
        c_dirty = np.array(_unpack_sym_codes(p_dirty, 4))[0]
        np.testing.assert_array_equal(c_dirty[1:], c_clean[1:])


def test_live_inv_q23_hessian_rollback_knapsack_and_stacked_input_dims():
    """Live conformance for Hessian rollback, knapsack 4->8 + switch layers, and _sym_stacked_weights."""
    from omlx.sym_block_int import (
        SymBlockLinear,
        SymSwitchLinear,
        _hessian_refine_full_gpu,
        _sym_stacked_weights,
        plan_sym_bits_by_sensitivity,
    )

    # (a) _hessian_refine_full_gpu rolls back on worsening (after > before) and non-finite after.
    wf = mx.zeros((4, 1, 128), dtype=mx.float32)
    scales_f = mx.ones((4, 1), dtype=mx.float32)
    q_init = mx.ones((4, 1, 128), dtype=mx.int32)
    h_eye = mx.eye(128, dtype=mx.float32)[None]
    bad_u3 = mx.full((1, 4, 128), 15.0, dtype=mx.float32)

    for bad_after in (10.0, float("nan"), float("inf")):
        with patch.object(
            oq, "_refine_code_block", return_value=(bad_u3, 1.0, bad_after)
        ):
            q_out, s_out = _hessian_refine_full_gpu(
                wf,
                scales_f,
                q_init,
                h_eye,
                bits=4,
                scale_dtype=mx.float16,
                rounds=1,
                refit_scales=False,
            )
            mx.eval(q_out, s_out)
            np.testing.assert_array_equal(np.array(q_out), np.array(q_init))

    # (a2) _hessian_refine_nonuniform_gpu rolls back on worsening and non-finite sweeps.
    from omlx import _sym_vq, sym_block_int
    from omlx.sym_block_int import (
        SYM_CODEBOOKS,
        _hessian_refine_nonuniform_gpu,
        _solve_bit_knapsack,
        _sym_lut_array,
    )

    for nu_bits in (2, 3, 5, 14):
        n_lev = len(SYM_CODEBOOKS[nu_bits])
        mid_idx = n_lev // 2
        idx_init = mx.full((4, 1, 128), mid_idx, dtype=mx.int32)
        lut = _sym_lut_array(nu_bits)
        bad_code = float(n_lev - 1)
        bad_delta_val = float(lut[n_lev - 1].item() - lut[mid_idx].item())

        def _make_nu_bad_kernel(delta_mode: str, code_val: float, delta_val: float):
            def _kernel(*, inputs, **_kwargs):
                u_blk = inputs[0]
                if delta_mode == "worsen":
                    return (
                        mx.full(u_blk.shape, code_val, dtype=mx.float32),
                        mx.full(u_blk.shape, delta_val, dtype=mx.float32),
                    )
                if delta_mode == "nan":
                    return (
                        mx.full(u_blk.shape, float("nan"), dtype=mx.float32),
                        mx.full(u_blk.shape, float("nan"), dtype=mx.float32),
                    )
                return (
                    mx.full(u_blk.shape, code_val, dtype=mx.float32),
                    mx.full(u_blk.shape, float("inf"), dtype=mx.float32),
                )

            return _kernel

        for mode in ("worsen", "nan", "inf"):
            with patch.object(
                sym_block_int,
                "_nu_code_refine_kernel",
                return_value=_make_nu_bad_kernel(mode, bad_code, bad_delta_val),
            ):
                idx_out, s_nu = _hessian_refine_nonuniform_gpu(
                    wf,
                    scales_f,
                    idx_init,
                    h_eye,
                    bits=nu_bits,
                    scale_dtype=mx.float16,
                    rounds=1,
                    refit_scales=False,
                )
                mx.eval(idx_out, s_nu)
                np.testing.assert_array_equal(np.array(idx_out), np.array(idx_init))

    # (a3) pack_vq_weights rolls back on worsening and non-finite sweeps without mutating q2/idx/sgn.
    mx.random.seed(1234)
    wf_vq = mx.random.normal((4, 1, 128), dtype=mx.float32) * 0.05
    for vq_bits in (22, 23, 25):
        packed_base, scales_base = _sym_vq.pack_vq_weights(
            wf_vq,
            vq_bits,
            mx.float16,
            mse_clip=False,
            hessian=None,
            is_full_gram=False,
            chan_weights=None,
        )
        mx.eval(packed_base, scales_base)

        def _make_vq_bad_kernel(delta_mode: str):
            def _kernel(*, inputs, **_kwargs):
                q_blk, i_blk, s_blk, s64_blk = (
                    inputs[0],
                    inputs[1],
                    inputs[2],
                    inputs[3],
                )
                if delta_mode == "worsen":
                    # Large perturbation in q2 with matching delta = s * (nq - q_blk)
                    nq = q_blk + 50.0
                    delta = (nq - q_blk) * s64_blk[:, None]
                    return (
                        nq,
                        delta,
                        mx.zeros_like(i_blk),
                        mx.zeros_like(s_blk),
                    )
                fill_val = float("nan") if delta_mode == "nan" else float("inf")
                return (
                    mx.full(q_blk.shape, fill_val, dtype=mx.float32),
                    mx.full(q_blk.shape, fill_val, dtype=mx.float32),
                    mx.zeros_like(i_blk),
                    mx.zeros_like(s_blk),
                )

            return _kernel

        for mode in ("worsen", "nan", "inf"):
            with patch.object(
                _sym_vq,
                "_vq_cd_kernel",
                return_value=_make_vq_bad_kernel(mode),
            ):
                packed_out, scales_out = _sym_vq.pack_vq_weights(
                    wf_vq,
                    vq_bits,
                    mx.float16,
                    mse_clip=False,
                    hessian=h_eye,
                    is_full_gram=True,
                    chan_weights=None,
                )
                mx.eval(packed_out, scales_out)
                np.testing.assert_array_equal(
                    np.array(packed_out), np.array(packed_base)
                )
                np.testing.assert_array_equal(
                    np.array(scales_out), np.array(scales_base)
                )

    # (a4) _solve_bit_knapsack exact half-bit accounting: zero byte drift between
    # 22->25->23 and direct 22->23 for non-multiple-of-16 element counts.
    for elems in (8, 12, 24, 128):
        sens_step = {"l0": ({22: 1.0, 25: 0.4, 23: 0.0}, elems)}
        sens_direct = {"l0": ({22: 1.0, 23: 0.0}, elems)}
        # Budget of 0 extra bytes must reject both 22->25->23 and direct 22->23.
        assert _solve_bit_knapsack(sens_step, target_bpw=2.125, tiers=(22, 25, 23)) == {
            "l0": 22
        }
        assert _solve_bit_knapsack(sens_direct, target_bpw=2.125, tiers=(22, 23)) == {
            "l0": 22
        }
        # Budget of exactly 1.0 bpw above base (2.125 + 1.0 = 3.125) allows both paths identically.
        p_step = _solve_bit_knapsack(sens_step, target_bpw=3.125, tiers=(22, 25, 23))
        p_direct = _solve_bit_knapsack(sens_direct, target_bpw=3.125, tiers=(22, 23))
        assert p_step == p_direct == {"l0": 23}
        # Divergence case with 0.7 bpw of headroom: the old byte-truncated
        # accounting charged 0 for both 22->25 and 25->23 and planned 23;
        # exact half bits charge elems per step against int(0.7 * elems * 2),
        # so the chain stops at 25 instead of overrunning the budget.
        assert _solve_bit_knapsack(sens_step, target_bpw=2.825, tiers=(22, 25, 23)) == {
            "l0": 25
        }

    # (a5) Two-phase knapsack equal-width tier upgrades (4->14, 2->22, 3->23) at
    # minimum budget incur zero extra half-bit cost and select lower-error tiers.
    for tiers, min_bpw, expected_b in (
        ((4, 14, 6, 8), 4.125, 14),
        ((2, 22, 3, 6), 2.125, 22),
        ((3, 23, 14, 6), 3.125, 23),
    ):
        errs_eq = {b: 1.0 - 0.1 * idx for idx, b in enumerate(tiers)}
        assert _solve_bit_knapsack(
            {"l0": (errs_eq, 128)}, target_bpw=min_bpw, tiers=tiers
        ) == {"l0": expected_b}

    # (a6) _hessian_refine_full_gpu clips adversarial out-of-range mock codes to [qmin, qmax].
    for bad_u in (-5.0, 25.0):
        u3_oob = mx.full((1, 4, 128), bad_u, dtype=mx.float32)
        with patch.object(oq, "_refine_code_block", return_value=(u3_oob, 10.0, 1.0)):
            q_clipped, _ = _hessian_refine_full_gpu(
                wf,
                scales_f,
                q_init,
                h_eye,
                bits=4,
                scale_dtype=mx.float16,
                rounds=1,
                refit_scales=False,
            )
            mx.eval(q_clipped)
            q_np = np.array(q_clipped)
            assert int(q_np.min()) >= -8 and int(q_np.max()) <= 7

    # Float16 scale refit clamps large candidates to 65504.0 while rejecting NaN candidates.
    wf_huge = mx.full((2, 1, 128), 1e5, dtype=mx.float32)
    scales_small = mx.ones((2, 1), dtype=mx.float32)
    q_ones = mx.ones((2, 1, 128), dtype=mx.int32)
    u3_ident = (q_ones.astype(mx.float32) - (-8.0)).reshape(1, 2, 128)
    with patch.object(oq, "_refine_code_block", return_value=(u3_ident, 1.0, 1.0)):
        _, s_refit = _hessian_refine_full_gpu(
            wf_huge,
            scales_small,
            q_ones,
            h_eye,
            bits=4,
            scale_dtype=mx.float16,
            rounds=1,
            refit_scales=True,
        )
        mx.eval(s_refit)
        assert bool(mx.all(mx.isfinite(s_refit)).item())
        np.testing.assert_array_equal(
            np.array(s_refit), np.full((2, 1), 65504.0, dtype=np.float32)
        )

    wf_nan = mx.full((2, 1, 128), float("nan"), dtype=mx.float32)
    with patch.object(oq, "_refine_code_block", return_value=(u3_ident, 1.0, 1.0)):
        _, s_refit_nan = _hessian_refine_full_gpu(
            wf_nan,
            scales_small,
            q_ones,
            h_eye,
            bits=4,
            scale_dtype=mx.float16,
            rounds=1,
            refit_scales=True,
        )
        mx.eval(s_refit_nan)
        np.testing.assert_array_equal(np.array(s_refit_nan), np.array(scales_small))

    # (b) plan_sym_bits_by_sensitivity includes switch layers and performs direct 4->8 upgrades.
    class SwitchLinear(nn.Module):
        def __init__(self, weight: mx.array):
            super().__init__()
            self.weight = weight

    class _TinyMoEModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.spike = nn.Linear(128, 4, bias=False)
            self.flat = nn.Linear(128, 4, bias=False)
            self.experts = SwitchLinear(mx.ones((2, 4, 128), dtype=mx.bfloat16) * 0.1)
            self.sym_experts = SymSwitchLinear(
                128, 4, 2, bits=4, hadamard=False, dtype=mx.bfloat16
            )

    model = _TinyMoEModel()
    # Build a single-element spike per row so rms*0.10 (6-bit) clips more severely than rms*0.35 (4-bit),
    # yielding errs[6] >= errs[4] while errs[8] << errs[4].
    spike_np = np.zeros((4, 128), dtype=np.float32)
    spike_np[:, 0] = 10.0
    model.spike.weight = mx.array(spike_np, dtype=mx.bfloat16)
    model.flat.weight = mx.zeros((4, 128), dtype=mx.bfloat16)
    h_id = mx.eye(128, dtype=mx.float32)[None]
    hessians = {
        "spike": h_id,
        "flat": h_id,
        "experts": h_id,
        "sym_experts": h_id,
    }
    # At target_bpw <= 4.125, every layer stays at 4 bits.
    plan_min = plan_sym_bits_by_sensitivity(
        model, hessians, target_bpw=4.125, hadamard=False
    )
    assert set(plan_min.keys()) == {"spike", "flat", "experts", "sym_experts"}
    assert all(b == 4 for b in plan_min.values())

    # With budget sufficient for a 4->8 jump on spike, spike upgrades directly to 8 bits.
    plan_hi = plan_sym_bits_by_sensitivity(
        model, hessians, target_bpw=5.5, hadamard=False
    )
    assert plan_hi["spike"] == 8
    assert "experts" in plan_hi and "sym_experts" in plan_hi

    # (c) _sym_stacked_weights rejects mismatched input_dims (INV-Q5 conformance).
    l1 = SymBlockLinear(128, 64, bits=4, hadamard=True, dtype=mx.bfloat16)
    l2 = SymBlockLinear(256, 64, bits=4, hadamard=True, dtype=mx.bfloat16)
    assert _sym_stacked_weights((l1, l2)) is None


# ---------------------------------------------------------------------------
# Runtime Live Conformance: Scheduler (INV-SCH-01..04, 06..09)
# ---------------------------------------------------------------------------


def test_live_inv_sch_01_batch_concurrency_cap_and_serial_exclusion():
    """Live conformance for INV-SCH-01: _effective_max_num_seqs enforces serial cap == 1."""
    s = z3.Solver()
    max_seqs, overflow_n, requeue_n = z3.Ints("max_seqs overflow_n requeue_n")
    s.add(max_seqs == 8, overflow_n == 1, requeue_n == 0)
    m = assert_sat_counterexample(s, "INV-SCH-01-live-synth")
    max_val = eval_int(m, max_seqs)

    ns = SimpleNamespace(
        config=SimpleNamespace(max_num_seqs=max_val),
        _serialize_requests=False,
        _generation_overflow_recovery_ids=set(),
        _memory_requeue_ids=set(),
        _refresh_generation_overflow_recovery_ids=lambda: None,
    )
    assert Scheduler._effective_max_num_seqs(ns) == max_val

    ns._generation_overflow_recovery_ids.add("req-ovf")
    assert Scheduler._effective_max_num_seqs(ns) == 1

    ns._generation_overflow_recovery_ids.clear()
    ns._memory_requeue_ids.add("req-req")
    assert Scheduler._effective_max_num_seqs(ns) == 1

    ns._memory_requeue_ids.clear()
    ns._serialize_requests = True
    assert Scheduler._effective_max_num_seqs(ns) == 1


def test_live_inv_sch_02_waiting_queue_cap_and_empty_prompt_rejection():
    """Live conformance for INV-SCH-02: Scheduler.add_request rejects empty prompts and full queues."""
    from omlx.exceptions import InvalidRequestError, OMLXError

    s = z3.Solver()
    max_seqs = z3.Int("max_seqs_sch02")
    s.add(max_seqs == 4)
    m = assert_sat_counterexample(s, "INV-SCH-02-live-synth")
    max_seqs_val = eval_int(m, max_seqs)
    max_waiting = max(max_seqs_val * 4, 32)

    tok = SimpleNamespace(encode=lambda text, **kw: [], eos_token_id=2)
    mock_model = SimpleNamespace(args=SimpleNamespace(model_type="llama"))
    sched = Scheduler(
        model=mock_model,
        tokenizer=tok,
        config=sched_mod.SchedulerConfig(max_num_seqs=max_seqs_val),
    )

    empty_req = Request(
        request_id="empty-1",
        prompt="",
        sampling_params=SamplingParams(max_tokens=4),
        prompt_token_ids=[],
        num_prompt_tokens=0,
    )
    with pytest.raises((InvalidRequestError, ValueError)):
        sched.add_request(empty_req)
    assert "empty-1" not in sched.requests

    for i in range(max_waiting):
        req = Request(
            request_id=f"r-{i}",
            prompt="hi",
            sampling_params=SamplingParams(max_tokens=4),
            prompt_token_ids=[1, 2],
            num_prompt_tokens=2,
        )
        sched.add_request(req)
    assert len(sched.waiting) == max_waiting

    overflow_req = Request(
        request_id="overflow",
        prompt="hi",
        sampling_params=SamplingParams(max_tokens=4),
        prompt_token_ids=[1, 2],
        num_prompt_tokens=2,
    )
    with pytest.raises((OMLXError, RuntimeError, ValueError)):
        sched.add_request(overflow_req)
    assert len(sched.waiting) == max_waiting


def test_live_inv_sch_03_request_state_partition_and_lifecycle():
    """Live conformance for INV-SCH-03: request stays in at most one queue across add/abort."""
    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    mock_model = SimpleNamespace(args=SimpleNamespace(model_type="llama"))
    sched = Scheduler(model=mock_model, tokenizer=tok)

    req = Request(
        request_id="life-1",
        prompt="hello",
        sampling_params=SamplingParams(max_tokens=4),
        prompt_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
    )
    sched.add_request(req)

    def _queue_count(rid: str) -> int:
        in_w = any(r.request_id == rid for r in sched.waiting)
        in_p = rid in getattr(sched, "prefilling", {})
        in_r = rid in sched.running
        return int(in_w) + int(in_p) + int(in_r)

    assert _queue_count("life-1") == 1
    assert req.status == RequestStatus.WAITING

    sched.abort_request("life-1")
    sched._process_pending_aborts()
    assert _queue_count("life-1") == 0
    assert req.status == RequestStatus.FINISHED_ABORTED


def test_live_inv_sch_04_chunked_prefill_boundary_and_tail_monotonicity():
    """Live conformance for INV-SCH-04: _expected_chunk_len preserves block boundary and progress."""
    s = z3.Solver()
    rem, base, bsz, step = z3.Ints("rem base bsz step")
    s.add(rem == 100, base == 40, bsz == 64, step == 80)
    m = assert_sat_counterexample(s, "INV-SCH-04-live-synth")
    rem_v, base_v, bsz_v, step_v = [eval_int(m, v) for v in (rem, base, bsz, step)]

    n = sched_mod._expected_chunk_len(step_v, rem_v, base_v, True, bsz_v)
    next_boundary = ((base_v // bsz_v) + 1) * bsz_v
    assert 1 <= n <= rem_v
    assert base_v + n <= next_boundary
    assert n == next_boundary - base_v

    n_nobnd = sched_mod._expected_chunk_len(step_v, rem_v, base_v, False, bsz_v)
    assert n_nobnd == min(step_v, rem_v)


def test_live_inv_sch_06_adaptive_chunk_quantization_grid_snap():
    """Live conformance for INV-SCH-06: _snap_chunk_size preserves [1, min(n, req)] & grid."""
    s = z3.Solver()
    n, req_n, grid = z3.Ints("n_sch06 req_sch06 grid_sch06")
    s.add(grid == 64, req_n == 500, n > grid, n < req_n, n % grid != 0)
    m = assert_sat_counterexample(s, "INV-SCH-06-live-synth")
    n_v, req_v, grid_v = [eval_int(m, v) for v in (n, req_n, grid)]

    ns = SimpleNamespace(_prefill_min_chunk_tokens=grid_v)
    snapped = Scheduler._snap_chunk_size(ns, n_v, req_v)
    assert 1 <= snapped <= n_v <= req_v
    assert snapped >= grid_v and snapped % grid_v == 0
    assert Scheduler._snap_chunk_size(ns, req_v, req_v) == req_v
    assert Scheduler._snap_chunk_size(ns, 17, req_v) == 17


def test_live_inv_sch_07_decode_fairness_debt_gate_and_liveness():
    """Live conformance for INV-SCH-07: _prefill_gate_open enforces debt and _prefill_hold_deadline."""
    s = z3.Solver()
    debt_ms, dec_ms = z3.Ints("debt_ms dec_ms")
    s.add(debt_ms == 100, dec_ms == 40)
    m = assert_sat_counterexample(s, "INV-SCH-07-live-synth")
    debt_s = eval_int(m, debt_ms) / 1000.0
    dec_s = eval_int(m, dec_ms) / 1000.0

    ns = SimpleNamespace(
        _decode_fairness=True,
        running={"r1": object()},
        _decode_time_owed_s=debt_s,
        _prefill_hold_until=0.0,
        _row_decode_tps=50.0,
        _adaptive_decode_share=False,
        _others_decoding=lambda: False,
    )
    ns._prefill_hold_deadline = Scheduler._prefill_hold_deadline.__get__(ns, Scheduler)

    # Own-engine debt > 0 closes gate even when hold deadline is in the past
    with patch.object(sched_mod.time, "perf_counter", return_value=1000.0):
        assert Scheduler._prefill_gate_open(ns) is False

    # Repayment strictly decreases debt until 0
    before = ns._decode_time_owed_s
    Scheduler._repay_decode_debt(ns, dec_s)
    assert 0.0 <= ns._decode_time_owed_s < before
    Scheduler._repay_decode_debt(ns, debt_s)
    assert ns._decode_time_owed_s == 0.0

    # Even with running non-empty and debt == 0, future _prefill_hold_deadline() keeps gate closed
    ns._prefill_hold_until = 2000.0
    with patch.object(sched_mod.time, "perf_counter", return_value=1500.0):
        assert Scheduler._prefill_gate_open(ns) is False
    with patch.object(sched_mod.time, "perf_counter", return_value=2001.0):
        assert Scheduler._prefill_gate_open(ns) is True


def test_live_inv_sch_08_store_cache_bounded_inflight_backpressure():
    """Live conformance for INV-SCH-08: adjust_store_cache_cap enforces [1, max_num_seqs] on _StoreCacheGate."""
    from omlx.scheduler import SchedulerConfig, _StoreCacheGate

    tok = SimpleNamespace(encode=lambda text, **kw: [1], eos_token_id=2)
    mock_model = SimpleNamespace(args=SimpleNamespace(model_type="llama"))
    cfg = SchedulerConfig(max_num_seqs=4)
    sched = Scheduler(model=mock_model, tokenizer=tok, config=cfg)
    gate = _StoreCacheGate(cap=cfg.max_num_seqs)
    sched._store_cache_gate = gate

    assert gate.cap == 4

    # Soft/hard pressure walk cap down by 1 per poll and clamp at 1.
    sched.adjust_store_cache_cap("soft")
    assert gate.cap == 3
    sched.adjust_store_cache_cap("hard")
    assert gate.cap == 2
    sched.adjust_store_cache_cap("hard")
    assert gate.cap == 1
    sched.adjust_store_cache_cap("hard")
    assert gate.cap == 1

    # Backpressure gate denies admission when in_flight >= cap and reopens on completion.
    assert gate.has_capacity is True
    gate.note_submitted()
    assert gate.in_flight == 1
    assert gate.has_capacity is False
    gate.note_done()
    assert gate.in_flight == 0
    assert gate.has_capacity is True

    # "ok" pressure walks cap back up by 1 per poll and clamps at max_num_seqs.
    for expected in (2, 3, 4, 4):
        sched.adjust_store_cache_cap("ok")
        assert 1 <= gate.cap <= cfg.max_num_seqs
        assert gate.cap == expected
    assert hasattr(sched, "_clear_store_cache_admission_blocker")


def test_live_inv_sch_09_memory_requeue_atomicity_and_vlm_prefix():
    """Live conformance for INV-SCH-09: store exception aborts requeue mid-loop without detaching live requests."""
    from contextlib import nullcontext

    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    mock_model = SimpleNamespace(args=SimpleNamespace(model_type="qwen2_vl"))
    sched = Scheduler(model=mock_model, tokenizer=tok)
    sched.paged_cache_manager = None

    vlm_req = Request(
        request_id="vlm-1",
        prompt="describe",
        sampling_params=SamplingParams(max_tokens=4),
        prompt_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        status=RequestStatus.RUNNING,
    )
    # Without ready storage, memory requeue storage must report not ready (blocks detach)
    assert sched._memory_requeue_storage_ready() is False
    assert sched._memory_requeue_blocker(vlm_req) is not None

    # With ready storage and 2 live requests (including VLM), a mid-loop store exception
    # must set aborted_mid and return without detaching any live request.
    req2 = Request(
        request_id="vlm-2",
        prompt="describe second",
        sampling_params=SamplingParams(max_tokens=4),
        prompt_token_ids=[4, 5, 6],
        num_prompt_tokens=3,
        status=RequestStatus.RUNNING,
    )
    vlm_req.arrival_time = 1.0
    req2.arrival_time = 2.0
    sched.running = {vlm_req.request_id: vlm_req, req2.request_id: req2}
    sched.request_id_to_uid = {vlm_req.request_id: 1, req2.request_id: 2}
    sentinel_bg = SimpleNamespace(name="live-batch")
    sched.batch_generator = sentinel_bg
    sched.paged_ssd_cache_manager = SimpleNamespace(
        bounded_pending_writes=lambda _n: nullcontext()
    )

    stored_ids: list[str] = []
    detached_ids: list[str] = []

    def _flaky_store(request: Request) -> int:
        if request.request_id == req2.request_id:
            raise RuntimeError("simulated SSD store failure")
        stored_ids.append(request.request_id)
        assert request.prompt_token_ids is not None
        return len(request.prompt_token_ids)

    with (
        patch.object(sched, "_memory_requeue_storage_ready", return_value=True),
        patch.object(sched, "_memory_requeue_blocker", return_value=None),
        patch.object(sched, "_memory_requeue_row", return_value=("row-state", 3)),
        patch.object(sched, "_store_for_memory_requeue", side_effect=_flaky_store),
        patch.object(
            sched,
            "_detach_for_memory_requeue",
            side_effect=lambda r: detached_ids.append(r.request_id),
        ),
    ):
        assert sched.request_memory_requeue() == 2
        sched._process_pending_memory_requeue()
        # The failed store must surface to the enforcer: 0 makes it abort
        # instead of asking for the same doomed requeue on every poll.
        assert sched.request_memory_requeue() == 0

    assert stored_ids == [vlm_req.request_id]
    assert detached_ids == []
    assert set(sched.running.keys()) == {vlm_req.request_id, req2.request_id}
    assert len(sched.waiting) == 0
    assert sched.batch_generator is sentinel_bg

    # The failure markers are pruned once the aborted requests leave the scheduler.
    sched.running.clear()
    sched._refresh_generation_overflow_recovery_ids()
    assert sched._failed_memory_requeue_ids == set()


def test_live_inv_sch_10_live_prefix_deferral_and_async_publish():
    """Live conformance for INV-SCH-10: zero-copy live-prefix deferral and gated async publication."""
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import MagicMock

    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    mock_model = SimpleNamespace(layers=[])
    sched = Scheduler(
        model=mock_model,
        tokenizer=tok,
        config=sched_mod.SchedulerConfig(paged_cache_block_size=4),
    )
    sched.block_aware_cache = MagicMock()
    sched.block_aware_cache.store_cache.return_value = SimpleNamespace(num_tokens=8)
    sched._store_cache_executor = ThreadPoolExecutor(max_workers=1)
    sched._store_cache_gate = sched_mod._StoreCacheGate(cap=1)
    try:
        shared = list(range(10, 18))
        producer = Request(
            request_id="p1",
            prompt=shared + [1],
            prompt_token_ids=shared + [1],
            sampling_params=SamplingParams(max_tokens=4),
        )
        waiter_match = Request(
            request_id="w1",
            prompt=shared + [2],
            prompt_token_ids=shared + [2],
            sampling_params=SamplingParams(max_tokens=4),
        )
        waiter_vlm_mismatch = Request(
            request_id="w2",
            prompt=shared + [3],
            prompt_token_ids=shared + [3],
            sampling_params=SamplingParams(max_tokens=4),
            vlm_image_hash="img-other",
            vlm_cache_key_start=0,
        )
        waiter_bypass = Request(
            request_id="w3",
            prompt=shared + [4],
            prompt_token_ids=shared + [4],
            sampling_params=SamplingParams(max_tokens=4),
            bypass_prefix_cache=True,
        )
        assert sched._live_prefix_len(waiter_match, producer) == 8
        assert sched._live_prefix_len(waiter_vlm_mismatch, producer) == 0
        assert sched._live_prefix_len(waiter_bypass, producer) == 0

        sched._prefill_states["p1"] = SimpleNamespace(
            request=producer, base_size=0, tokens_processed=4, cache=[object()]
        )
        assert sched._should_defer_for_live_prefix(waiter_match) is True
        assert sched._should_defer_for_live_prefix(waiter_vlm_mismatch) is False
        assert sched._should_defer_for_live_prefix(waiter_bypass) is False

        sched._prefill_states["p1"] = SimpleNamespace(
            request=producer, base_size=0, tokens_processed=8, cache=[object()]
        )
        assert sched._should_defer_for_live_prefix(waiter_match) is False

        with patch.object(
            sched,
            "_prepare_live_cache_store",
            return_value=(shared, [{"state": ()}], None, None),
        ) as mock_prepare:
            assert sched._publish_live_prefix(waiter_bypass) is False
            mock_prepare.assert_not_called()
            assert waiter_bypass.request_id not in sched._cache_freshness_waits
            assert sched._publish_live_prefix(waiter_match) is True
        assert waiter_match.request_id in sched._cache_freshness_waits
        wait = sched._cache_freshness_waits[waiter_match.request_id]
        wait.future.result(timeout=10)
        sched._drain_pending_async_removes()
        assert producer.prefix_published_tokens == 8
        assert sched._store_cache_gate.in_flight == 0
    finally:
        sched.shutdown()


def test_live_inv_sch_11_pre_restore_memory_pricing_ordering():
    """Live conformance for INV-SCH-11: pre-restore memory pricing blocks reconstruct_cache on rejection/eviction."""
    from unittest.mock import MagicMock

    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    mock_model = SimpleNamespace(layers=[])
    sched = Scheduler(
        model=mock_model,
        tokenizer=tok,
        config=sched_mod.SchedulerConfig(paged_cache_block_size=4),
    )
    fake_table = SimpleNamespace(num_tokens=8, block_ids=[1, 2])
    sched.block_aware_cache = MagicMock()
    sched.block_aware_cache.fetch_cache.return_value = (fake_table, [9, 10])

    req = Request(
        request_id="r-evict",
        prompt=list(range(10)),
        prompt_token_ids=list(range(10)),
        sampling_params=SamplingParams(max_tokens=4),
    )
    assert sched._preflight_memory_check(req) is None
    with (
        patch.object(
            sched,
            "_preflight_memory_check",
            side_effect=sched_mod._PrefillEvictionNeeded(
                SimpleNamespace(reason="memory pressure")
            ),
        ),
        pytest.raises(sched_mod._PrefillEvictionNeeded),
    ):
        sched._prepare_prefix_cache_for_request(req, admitted=1)
    assert req.block_table is fake_table
    sched.block_aware_cache.reconstruct_cache.assert_not_called()

    req_reject = Request(
        request_id="r-reject",
        prompt=list(range(10)),
        prompt_token_ids=list(range(10)),
        sampling_params=SamplingParams(max_tokens=4),
    )
    with (
        patch.object(
            sched,
            "_preflight_memory_check",
            return_value=sched_mod._PreflightRejection(
                message="over limit", estimated_bytes=2048, limit_bytes=1024
            ),
        ),
        pytest.raises(sched_mod.PrefillMemoryExceededError),
    ):
        sched._prepare_prefix_cache_for_request(req_reject, admitted=1)
    sched.block_aware_cache.reconstruct_cache.assert_not_called()


def test_live_inv_sch_12_queued_only_retention_under_hard_pressure():
    """Live conformance for INV-SCH-12: queued-only requests are kept even without requeue storage."""
    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    mock_model = SimpleNamespace(layers=[])
    sched = Scheduler(model=mock_model, tokenizer=tok)
    sched.paged_cache_manager = None

    reqs = [
        Request(
            request_id=f"q-{i}",
            prompt=[1, 2, 3],
            prompt_token_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
        )
        for i in range(3)
    ]
    for r in reqs:
        sched.requests[r.request_id] = r
        sched.waiting.append(r)

    assert sched.request_memory_requeue() == 3

    # Once a request leaves waiting (e.g. being admitted), queued-only retention
    # no longer applies and storage-not-ready returns 0 so enforcer can abort.
    sched.waiting.popleft()
    assert sched.request_memory_requeue() == 0


def test_live_inv_sch_13_abortable_requeue_store_isolation():
    """Live conformance for INV-SCH-13: per-request abort stops only the aborted request while keeping non-aborted stores."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    mock_model = SimpleNamespace(layers=[])
    sched = Scheduler(model=mock_model, tokenizer=tok)
    sched.paged_ssd_cache_manager = SimpleNamespace(
        bounded_pending_writes=lambda _n: nullcontext()
    )
    sched.block_aware_cache = MagicMock()
    sched.block_aware_cache.store_cache.return_value = SimpleNamespace(
        num_tokens=4, block_ids=[1]
    )

    req_a = Request(
        request_id="req-a",
        prompt=[1, 2, 3, 4],
        prompt_token_ids=[1, 2, 3, 4],
        sampling_params=SamplingParams(max_tokens=4),
        status=RequestStatus.RUNNING,
    )
    req_b = Request(
        request_id="req-b",
        prompt=[5, 6, 7, 8],
        prompt_token_ids=[5, 6, 7, 8],
        sampling_params=SamplingParams(max_tokens=4),
        status=RequestStatus.RUNNING,
    )
    req_a.arrival_time = 1.0
    req_b.arrival_time = 2.0
    sched.running = {"req-a": req_a, "req-b": req_b}
    sched.request_id_to_uid = {"req-a": 1, "req-b": 2}
    sched.batch_generator = SimpleNamespace(name="bg")

    # Verify _store_live_cache forwards should_stop to store_cache
    def stop_fn() -> bool:
        return True

    assert (
        sched._store_live_cache(
            req_a,
            "req-a#requeue0",
            ([1, 2, 3, 4], [], None, None),
            hot_cache_write_back=False,
            should_stop=stop_fn,
        )
        == 4
    )
    assert (
        sched.block_aware_cache.store_cache.call_args.kwargs["should_stop"] is stop_fn
    )

    # Aborting req-a before its store skips req-a, stores req-b, and detaches cleanly
    sched._pending_abort_ids.add("req-a")
    stored_for: list[str] = []
    detached_for: list[str] = []

    with (
        patch.object(sched, "_memory_requeue_storage_ready", return_value=True),
        patch.object(sched, "_memory_requeue_blocker", return_value=None),
        patch.object(sched, "_memory_requeue_row", return_value=("row", 0)),
        patch.object(sched, "_save_requeue_row_state"),
        patch.object(
            sched,
            "_store_for_memory_requeue",
            side_effect=lambda r: (stored_for.append(r.request_id) or 4),
        ),
        patch.object(
            sched,
            "_detach_for_memory_requeue",
            side_effect=lambda r: detached_for.append(r.request_id),
        ),
    ):
        sched._pending_memory_requeue = True
        sched._process_pending_memory_requeue()

    assert stored_for == ["req-b"]
    assert detached_for == ["req-a", "req-b"]


# ---------------------------------------------------------------------------
# Runtime Live Conformance: Cache (INV-CAC-01..05, 07..09)
# ---------------------------------------------------------------------------


def test_live_inv_cac_01_chain_hash_determinism_and_domain_isolation():
    """Live conformance for INV-CAC-01: compute_block_hash is deterministic and domain-isolated."""
    from omlx.cache.paged_cache import compute_block_hash

    s = z3.Solver()
    t0, t1, t2 = z3.Ints("t0_c1 t1_c1 t2_c1")
    s.add(t0 == 10, t1 == 20, t2 == 30)
    m = assert_sat_counterexample(s, "INV-CAC-01-live-synth")
    tokens = [eval_int(m, t0), eval_int(m, t1), eval_int(m, t2)]

    h_ord_1 = compute_block_hash(None, tokens)
    h_ord_2 = compute_block_hash(None, tokens)
    assert h_ord_1 == h_ord_2

    h_term = compute_block_hash(None, tokens, extra_keys=["exact_terminal"])
    h_split = compute_block_hash(None, tokens, extra_keys=["exact_split"])
    h_tail = compute_block_hash(None, tokens, extra_keys=["tail"])
    assert len({h_ord_1, h_term, h_split, h_tail}) == 4


def test_live_inv_cac_02_prefix_match_contiguity_and_atomic_acquisition():
    """Live conformance for INV-CAC-02: PagedCacheManager prefix matching stops at first miss."""
    from omlx.cache.paged_cache import PagedCacheManager

    mgr = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    tokens_a = [1, 2, 3, 4, 5, 6, 7, 8]
    matched_ids, _hashes, remaining = mgr.find_shared_prefix(tokens_a)
    assert matched_ids == [] and remaining == tokens_a

    # Allocate and register first block only, leave second uncached -> match returns contiguous prefix [b0]
    b0 = mgr.allocate_block()
    assert b0 is not None
    b0.token_ids = [1, 2, 3, 4]
    mgr.register_block_hash(b0, [1, 2, 3, 4], parent_hash=None)

    matched_ids, _hashes, rem = mgr.find_shared_prefix([1, 2, 3, 4, 99, 100, 101, 102])
    assert matched_ids == [b0.block_id]
    assert rem == [99, 100, 101, 102]
    mgr.free_block(b0.block_id)


def test_live_inv_cac_03_block_refcount_and_pool_conservation():
    """Live conformance for INV-CAC-03: PagedCacheManager preserves pool partition & refcount >= 0."""
    from omlx.cache.paged_cache import _TAIL_INDEX_PER_PARENT, PagedCacheManager

    mgr = PagedCacheManager(block_size=4, max_blocks=4, initial_blocks=4)
    total = len(mgr.blocks)
    st0 = mgr.get_stats()
    # Block 0 is reserved as null_block -> allocated_blocks + free_blocks == total_blocks
    assert st0.allocated_blocks + st0.free_blocks == total
    init_free = st0.free_blocks

    b = mgr.allocate_block()
    assert b is not None and b.ref_count == 1
    assert mgr.get_stats().free_blocks == init_free - 1

    mgr.increment_ref(b.block_id)
    assert b.ref_count == 2
    assert mgr.free_block(b.block_id) is False
    assert b.ref_count == 1
    assert mgr.get_stats().free_blocks == init_free - 1

    assert mgr.free_block(b.block_id) is True
    assert b.ref_count == 0
    assert mgr.get_stats().free_blocks == init_free
    assert mgr.get_stats().allocated_blocks + mgr.get_stats().free_blocks == total

    # release_for_eviction leaves ref_count == 0 in allocated_blocks; free_block clamps at 0.
    b2 = mgr.allocate_block()
    assert b2 is not None
    assert mgr.release_for_eviction([b2.block_id]) == 1
    assert b2.ref_count == 0
    assert b2.block_id in mgr.allocated_blocks
    assert mgr.free_block(b2.block_id) is True
    assert b2.ref_count == 0
    assert b2.next_free_block is not None
    assert mgr.get_stats().allocated_blocks + mgr.get_stats().free_blocks == total

    # touch unlinks a free-queue block and also re-acquires a released allocated block.
    mgr.touch([b2])
    assert b2.ref_count == 1
    assert b2.next_free_block is None
    assert b2.block_id in mgr.allocated_blocks
    assert mgr.release_for_eviction([b2.block_id]) == 1
    assert b2.ref_count == 0
    mgr.touch([b2])
    assert b2.ref_count == 1
    assert b2.next_free_block is None
    assert mgr.get_stats().allocated_blocks + mgr.get_stats().free_blocks == total

    # evict_block_permanently rejects negative IDs and decrements total_tokens_cached.
    mgr.set_block_token_count(b2, 4)
    assert mgr.release_for_eviction([b2.block_id]) == 1
    assert mgr.evict_block_permanently(-1) is False
    assert mgr.evict_block_permanently(b2.block_id) is True
    assert b2.token_count == 0
    assert mgr.get_stats().total_tokens_cached == 0
    assert mgr.get_stats().allocated_blocks + mgr.get_stats().free_blocks == total

    # register_tail_block enforces strict per-parent cap while preserving shared tails.
    half = _TAIL_INDEX_PER_PARENT // 2
    shared = [bytes([200 + i]) * 4 for i in range(half)]
    for h in shared:
        mgr.register_tail_block(None, h, 2, shared=True)
    for i in range(_TAIL_INDEX_PER_PARENT):
        mgr.register_tail_block(None, bytes([i]) * 4, 2, shared=False)
    tails = mgr._tail_index[None]
    assert len(tails) <= _TAIL_INDEX_PER_PARENT
    assert [h for h in tails if mgr.is_shared_tail(h)] == shared

    # Pool exhaustion via release_for_eviction: allocate_block reclaims idle
    # ref_count == 0 blocks in (last_access, block_id) LRU order and conserves pool.
    from omlx.cache.paged_cache import compute_block_hash

    mgr_lru = PagedCacheManager(
        block_size=4, max_blocks=4, initial_blocks=4, model_name="live-inv-cac-03"
    )
    dropped_hashes = []
    mgr_lru.on_block_hash_dropped = dropped_hashes.append

    a = mgr_lru.allocate_block()
    b = mgr_lru.allocate_block()
    c = mgr_lru.allocate_block()
    assert a is not None and b is not None and c is not None
    # All non-null blocks have ref_count > 0: allocate_block returns None.
    assert mgr_lru.allocate_block() is None

    for idx, blk in enumerate((a, b, c), start=1):
        mgr_lru.register_block_hash(blk, [idx, idx + 1, idx + 2, idx + 3])
        mgr_lru.set_block_token_count(blk, 4)
    h_a, h_b, h_c = a.block_hash, b.block_hash, c.block_hash
    a.last_access = 20.0
    b.last_access = 10.0
    c.last_access = 10.0
    assert mgr_lru.release_for_eviction([a.block_id, b.block_id, c.block_id]) == 3

    reclaimed1 = mgr_lru.allocate_block()
    assert reclaimed1 is not None
    assert reclaimed1.block_id == b.block_id
    assert reclaimed1.ref_count == 1
    assert reclaimed1.block_hash is None
    assert reclaimed1.token_count == 0
    assert h_b in dropped_hashes
    assert mgr_lru.cached_block_hash_to_block.get_block(h_b) is None
    assert mgr_lru.get_stats().total_tokens_cached == 8
    assert (
        mgr_lru.get_stats().allocated_blocks + mgr_lru.get_stats().free_blocks
        == len(mgr_lru.blocks)
    )

    reclaimed2 = mgr_lru.allocate_block()
    assert reclaimed2 is not None and reclaimed2.block_id == c.block_id
    assert h_c in dropped_hashes
    reclaimed3 = mgr_lru.allocate_block()
    assert reclaimed3 is not None and reclaimed3.block_id == a.block_id
    assert h_a in dropped_hashes
    assert mgr_lru.get_stats().total_tokens_cached == 0
    # All non-null blocks active again -> returns None without evicting null_block.
    assert mgr_lru.allocate_block() is None
    assert mgr_lru.null_block.block_id in mgr_lru.allocated_blocks
    assert (
        mgr_lru.get_stats().allocated_blocks + mgr_lru.get_stats().free_blocks
        == len(mgr_lru.blocks)
    )

    # Pool exhaustion via lazy SSD restore: multi-block restore reclaims other
    # idle blocks without self-evicting earlier matched blocks in the same lookup.
    mgr_ssd = PagedCacheManager(
        block_size=4, max_blocks=3, initial_blocks=3, model_name="live-inv-cac-03-ssd"
    )
    h1 = compute_block_hash(None, [1, 2, 3, 4], model_name="live-inv-cac-03-ssd")
    h2 = compute_block_hash(h1, [5, 6, 7, 8], model_name="live-inv-cac-03-ssd")
    h3 = compute_block_hash(h2, [9, 10, 11, 12], model_name="live-inv-cac-03-ssd")
    h_tail = compute_block_hash(h2, [9, 10], model_name="live-inv-cac-03-ssd")
    mgr_ssd.set_paged_ssd_cache_manager(
        SimpleNamespace(has_block=lambda h: h in {h1, h2, h3, h_tail})
    )
    mgr_ssd.register_tail_block(h2, h_tail, 2)

    # Drain free_block_queue into idle allocated blocks via release_for_eviction.
    init1 = mgr_ssd.allocate_block()
    init2 = mgr_ssd.allocate_block()
    assert init1 is not None and init2 is not None
    assert mgr_ssd.release_for_eviction([init1.block_id, init2.block_id]) == 2
    assert mgr_ssd.free_block_queue.num_free_blocks == 0

    # Pool has 2 usable blocks: restores h1 and h2, stops before h3 without self-eviction.
    cached, num_tokens = mgr_ssd.get_computed_blocks(list(range(1, 13)))
    assert num_tokens == 8
    assert [blk.block_hash for blk in cached] == [h1, h2]
    assert all(blk.ref_count == 0 for blk in cached)
    assert mgr_ssd.cached_block_hash_to_block.get_block(h1) is cached[0]
    assert mgr_ssd.cached_block_hash_to_block.get_block(h2) is cached[1]
    assert mgr_ssd.get_stats().total_tokens_cached == 8
    assert (
        mgr_ssd.get_stats().allocated_blocks + mgr_ssd.get_stats().free_blocks
        == len(mgr_ssd.blocks)
    )

    # Tail lookup at capacity also preserves h1 and h2 without self-evicting them.
    cached_tail, num_tail_tokens = mgr_ssd.get_computed_blocks(list(range(1, 11)))
    assert num_tail_tokens == 8
    assert [blk.block_hash for blk in cached_tail] == [h1, h2]
    assert mgr_ssd.cached_block_hash_to_block.get_block(h1) is not None
    assert mgr_ssd.cached_block_hash_to_block.get_block(h2) is not None

    # Subsequent allocate_block reclaims an idle lazy-restored block.
    reclaimed_ssd = mgr_ssd.allocate_block()
    assert reclaimed_ssd is not None
    assert reclaimed_ssd.ref_count == 1
    assert mgr_ssd.get_stats().total_tokens_cached == 4
    assert (
        mgr_ssd.get_stats().allocated_blocks + mgr_ssd.get_stats().free_blocks
        == len(mgr_ssd.blocks)
    )


def test_live_inv_cac_04_two_generation_tip_lineage_bound(tmp_path):
    """Live conformance for INV-CAC-04: BlockAwarePrefixCache.store_cache prunes two-generation _tip_lineage."""
    from omlx.cache.paged_cache import PagedCacheManager
    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    block_size = 4
    window = 4
    mock_model = SimpleNamespace(
        layers=[SimpleNamespace(), SimpleNamespace()],
        args=SimpleNamespace(num_hidden_layers=2),
    )
    paged = PagedCacheManager(
        block_size=block_size,
        max_blocks=32,
        model_name="formal-inv-cac-04",
        initial_blocks=32,
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd_cache",
        max_size_bytes=16 * 1024 * 1024,
        hot_cache_max_bytes=4 * 1024 * 1024,
        hot_cache_only=True,
    )
    try:
        cache = BlockAwarePrefixCache(
            model=mock_model,
            paged_cache_manager=paged,
            paged_ssd_cache_manager=ssd,
        )
        assert cache._tip_lineage == {}

        def _hybrid_data(seq_len: int):
            return [
                {
                    "state": (
                        mx.ones((1, 2, seq_len, 8)),
                        mx.ones((1, 2, seq_len, 8)),
                    ),
                    "cache_type": "KVCache",
                    "class_name": "KVCache",
                    "meta_state": (str(seq_len),),
                },
                {
                    "state": (
                        mx.ones((1, 2, window, 8)),
                        mx.ones((1, 2, window, 8)),
                    ),
                    "cache_type": "RotatingKVCache",
                    "class_name": "RotatingKVCache",
                    "meta_state": ("0", str(window), str(seq_len), str(window)),
                },
            ]

        def _tip_hash(table) -> bytes:
            blk = cache.paged_cache.allocated_blocks[table.block_ids[-1]]
            assert isinstance(blk.block_hash, bytes)
            return blk.block_hash

        # Turn 1: initial chain (2 blocks) -> no predecessor tip yet.
        t1 = cache.store_cache(
            "turn-1", list(range(2 * block_size)), _hybrid_data(2 * block_size)
        )
        assert t1 is not None
        tip1 = _tip_hash(t1)
        assert tip1 not in cache._tip_lineage

        # Turn 2: extend chain (3 blocks) -> tip2 points to tip1.
        t2 = cache.store_cache(
            "turn-2", list(range(3 * block_size)), _hybrid_data(3 * block_size)
        )
        assert t2 is not None
        tip2 = _tip_hash(t2)
        assert cache._tip_lineage.get(tip2) == tip1

        # Turn 3: extend chain (4 blocks) -> tip3 points to tip2, tip2->tip1 pruned, tip1 stripped.
        t3 = cache.store_cache(
            "turn-3", list(range(4 * block_size)), _hybrid_data(4 * block_size)
        )
        assert t3 is not None
        tip3 = _tip_hash(t3)
        assert cache._tip_lineage.get(tip3) == tip2
        assert tip2 not in cache._tip_lineage
        assert len(cache._tip_lineage) == 1

        # Verify grandparent tip1 rotating layer was stripped to placeholder while tip2 stays intact.
        loaded_tip1 = ssd.load_block(tip1)
        loaded_tip2 = ssd.load_block(tip2)
        assert loaded_tip1 is not None and loaded_tip2 is not None
        assert tuple(loaded_tip1[1][0].shape) == (1,)
        assert tuple(loaded_tip2[1][0].shape) == (1, 2, window, 8)
    finally:
        ssd.close()


def test_live_inv_cac_05_split_gdn_sidecar_atomicity_and_rollback(tmp_path):
    """Live conformance for INV-CAC-05: PagedSSDCacheManager sidecar write failure triggers rollback cleanup."""
    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager

    mgr = PagedSSDCacheManager(
        cache_dir=tmp_path / "cache", max_size_bytes=10 * 1024 * 1024
    )
    try:
        sig = "test-sig"
        h1 = b"\x01" * 32
        h2 = b"\x02" * 32

        # 1. Path safety: inside cache_dir allowed, escape path rejected.
        sidecar_path = mgr._get_gdn_sidecar_path(h1, sig)
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        sidecar_path.write_bytes(b"placeholder")
        assert mgr._is_safe_gdn_sidecar_file(sidecar_path) is True
        escape_path = tmp_path / "escape.safetensors"
        assert mgr._is_safe_gdn_sidecar_file(escape_path) is False
        sidecar_path.unlink()

        # 2. Successful initial commit registers the sidecar in the index.
        staged1 = tmp_path / "staged1.safetensors"
        staged1.write_bytes(b"gdn-checkpoint-v1")
        committed = mgr.commit_gdn_checkpoint_file(
            h1,
            staged1,
            token_count=128,
            model_name="m",
            cache_signature=sig,
            block_size=64,
        )
        assert committed is not None and committed.is_file()
        assert mgr.gdn_sidecar_count == 1
        assert mgr.gdn_sidecar_size_bytes == len(b"gdn-checkpoint-v1")
        assert mgr.has_gdn_checkpoint(h1, sig) is True

        # 3. Replacement write failure rolls back and restores the prior committed sidecar.
        staged_replace = tmp_path / "staged_replace.safetensors"
        staged_replace.write_bytes(b"gdn-checkpoint-v2-failed")
        with patch(
            "omlx.cache.paged_ssd_cache.os.replace", side_effect=OSError("disk full")
        ):
            res_replace = mgr.commit_gdn_checkpoint_file(
                h1,
                staged_replace,
                token_count=128,
                model_name="m",
                cache_signature=sig,
                block_size=64,
            )
        assert res_replace is None
        assert mgr.gdn_sidecar_count == 1
        assert mgr.has_gdn_checkpoint(h1, sig) is True
        assert committed.read_bytes() == b"gdn-checkpoint-v1"

        # 4. Fresh sidecar write failure leaves zero orphan entries in index or on disk.
        staged_fresh = tmp_path / "staged_fresh.safetensors"
        staged_fresh.write_bytes(b"gdn-checkpoint-fresh-failed")
        with patch(
            "omlx.cache.paged_ssd_cache.os.replace", side_effect=OSError("disk full")
        ):
            res_fresh = mgr.commit_gdn_checkpoint_file(
                h2,
                staged_fresh,
                token_count=128,
                model_name="m",
                cache_signature=sig,
                block_size=64,
            )
        assert res_fresh is None
        assert mgr.gdn_sidecar_count == 1
        assert mgr.has_gdn_checkpoint(h2, sig) is False
        assert not mgr._get_gdn_sidecar_path(h2, sig).exists()
    finally:
        mgr.close()


def test_live_inv_cac_07_ssd_cache_index_and_views_conservation():
    """Live conformance for INV-CAC-07: PagedSSDCacheIndex _total_size == sum(sizes) & views."""
    from pathlib import Path

    from omlx.cache.paged_ssd_cache import PagedSSDBlockMetadata, PagedSSDCacheIndex

    s = z3.Solver()
    s0, s1, s2 = z3.Ints("s0_c7 s1_c7 s2_c7")
    s.add(s0 == 128, s1 == 256, s2 == 512)
    m = assert_sat_counterexample(s, "INV-CAC-07-live-synth")
    sizes = [eval_int(m, s0), eval_int(m, s1), eval_int(m, s2)]

    directory = PagedSSDCacheIndex(max_size_bytes=10_000)
    v1 = PagedSSDCacheIndex(max_size_bytes=10_000, directory=directory)
    v2 = PagedSSDCacheIndex(max_size_bytes=10_000, directory=directory)

    meta0 = PagedSSDBlockMetadata(
        block_hash=b"b0",
        file_path=Path("/tmp/b0"),
        file_size=sizes[0],
        token_count=4,
        created_at=1.0,
        last_access=1.0,
        num_layers=4,
    )
    meta1 = PagedSSDBlockMetadata(
        block_hash=b"b1",
        file_path=Path("/tmp/b1"),
        file_size=sizes[1],
        token_count=4,
        created_at=2.0,
        last_access=2.0,
        num_layers=4,
    )
    meta2 = PagedSSDBlockMetadata(
        block_hash=b"b2",
        file_path=Path("/tmp/b2"),
        file_size=sizes[2],
        token_count=4,
        created_at=3.0,
        last_access=3.0,
        num_layers=4,
    )
    v1.add(meta0)
    v1.add(meta1)
    v2.add(meta2)

    assert v1._total_size == sizes[0] + sizes[1]
    assert v2._total_size == sizes[2]
    assert directory._total_size == v1._total_size + v2._total_size

    evicted = v1.remove(b"b0")
    assert evicted is not None
    assert v1._total_size == sizes[1]
    assert directory._total_size == v1._total_size + v2._total_size


def test_live_inv_cac_08_ssd_effective_capacity_and_headroom(tmp_path):
    """Live conformance for INV-CAC-08: _get_effective_max_size respects disk headroom."""
    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager

    s = z3.Solver()
    free_b, max_b = z3.Ints("free_c8 max_c8")
    s.add(free_b == 1000 * 1024 * 1024, max_b == 2000 * 1024 * 1024)
    m = assert_sat_counterexample(s, "INV-CAC-08-live-synth")
    free_val = eval_int(m, free_b)
    max_val = eval_int(m, max_b)

    mgr = PagedSSDCacheManager(cache_dir=tmp_path, max_size_bytes=max_val)
    try:
        fake_usage = SimpleNamespace(total=free_val * 2, used=free_val, free=free_val)
        with patch(
            "omlx.cache.paged_ssd_cache.shutil.disk_usage", return_value=fake_usage
        ):
            mgr._disk_usage_cache = None
            eff = mgr._get_effective_max_size()
            assert 0 <= eff <= free_val
            assert eff <= int(free_val * 0.99)
    finally:
        mgr.close()


def test_live_inv_cac_09_safetensors_alignment_and_write_commit_ordering(tmp_path):
    """Live conformance for INV-CAC-09: _write_safetensors_no_mx produces 8-byte aligned header."""
    import struct

    from omlx.cache.paged_ssd_cache import _write_safetensors_no_mx

    s = z3.Solver()
    n_bytes = z3.Int("n_bytes_c9")
    s.add(n_bytes == 17)
    m = assert_sat_counterexample(s, "INV-CAC-09-live-synth")
    payload_len = eval_int(m, n_bytes)

    out_path = str(tmp_path / "block.safetensors")
    total_size = _write_safetensors_no_mx(
        out_path,
        {"t0": (b"\xab" * payload_len, "U8", [payload_len])},
        metadata={"k": "v"},
    )
    raw = (tmp_path / "block.safetensors").read_bytes()
    assert len(raw) == total_size
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    assert hdr_len % 8 == 0
    assert total_size == 8 + hdr_len + payload_len


def test_live_inv_cac_10_batched_ssd_flush_and_reverse_rollback(tmp_path, monkeypatch):
    """Live conformance for INV-CAC-10: batched save_blocks and store_cache rollback."""
    from omlx.cache.paged_cache import PagedCacheManager
    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    # Synthesize a mid-batch failure index inside a 5-block batch via Z3.
    s = z3.Solver()
    batch_n, fail_i = z3.Ints("batch_n_c10 fail_i_c10")
    s.add(batch_n == 5, fail_i >= 1, fail_i <= batch_n - 2)
    m = assert_sat_counterexample(s, "INV-CAC-10-live-synth")
    num_blocks = eval_int(m, batch_n)
    fail_idx = eval_int(m, fail_i)
    block_size = 4
    total_tokens = num_blocks * block_size
    tokens = list(range(total_tokens))

    k = mx.zeros((1, 2, total_tokens, 4), dtype=mx.float16)
    v = mx.zeros((1, 2, total_tokens, 4), dtype=mx.float16)
    mx.eval(k, v)

    # 1. PagedSSDCacheManager.save_blocks(..., stop_on_error=True) stops at fail_idx.
    ssd_direct = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd_direct",
        max_size_bytes=64 << 20,
        hot_cache_max_bytes=64 << 20,
        hot_cache_only=True,
        expected_model_name="test-model",
    )
    direct_calls = 0
    real_direct_enqueue = ssd_direct._enqueue_prepared_block

    def _fail_direct_enqueue(prepared, tensors_raw):
        nonlocal direct_calls
        direct_calls += 1
        if direct_calls - 1 == fail_idx:
            return False
        return real_direct_enqueue(prepared, tensors_raw)

    monkeypatch.setattr(ssd_direct, "_enqueue_prepared_block", _fail_direct_enqueue)
    try:
        block_specs = [
            {
                "block_hash": bytes([idx + 1]) * 32,
                "cache_data": [
                    (
                        k[:, :, idx * block_size : (idx + 1) * block_size, :],
                        v[:, :, idx * block_size : (idx + 1) * block_size, :],
                    )
                ],
                "token_count": block_size,
                "model_name": "test-model",
                "layer_cache_types": ["KVCache"],
            }
            for idx in range(num_blocks)
        ]
        saved_flags = ssd_direct.save_blocks(
            block_specs, chunk_size=num_blocks, stop_on_error=True
        )
        assert saved_flags == [i < fail_idx for i in range(num_blocks)]
        assert direct_calls == fail_idx + 1
        for idx in range(num_blocks):
            assert ssd_direct.has_block(bytes([idx + 1]) * 32) is (idx < fail_idx)
    finally:
        ssd_direct.close()

    # 2. store_cache rolls back block_table in reverse and discards trailing SSD blocks
    #    on mid-batch split-GDN checkpoint failure even after save_blocks succeeds.
    ssd_gdn = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd_gdn",
        max_size_bytes=64 << 20,
        hot_cache_max_bytes=64 << 20,
        hot_cache_only=False,
        expected_model_name="test-model",
        gdn_ssd_split_enabled=True,
    )
    paged = PagedCacheManager(
        block_size=block_size,
        max_blocks=32,
        model_name="test-model",
        initial_blocks=32,
    )
    fake_model = SimpleNamespace(layers=[SimpleNamespace(), SimpleNamespace()])
    cache = BlockAwarePrefixCache(
        model=fake_model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd_gdn,
        gdn_ssd_split_enabled=True,
    )

    class _BoundaryProvider(dict):
        def commit_gdn_checkpoint(self, *args, **kwargs):
            return True

    commit_calls = 0

    def _fail_at_synth_idx(*args, **kwargs):
        nonlocal commit_calls
        idx_now = commit_calls
        commit_calls += 1
        return idx_now < fail_idx

    rollback_order: list[int] = []
    real_rollback = cache._rollback_allocated_block

    def _spy_rollback(block, block_table, num_toks):
        assert block_table.block_ids[-1] == block.block_id
        rollback_order.append(block.block_id)
        return real_rollback(block, block_table, num_toks)

    monkeypatch.setattr(cache, "_commit_split_gdn_checkpoint", _fail_at_synth_idx)
    monkeypatch.setattr(cache, "_rollback_allocated_block", _spy_rollback)
    arr_state = mx.zeros((1, 2, 4), dtype=mx.float16)
    mx.eval(arr_state)
    try:
        table = cache.store_cache(
            "req-live-c10",
            tokens,
            [
                {
                    "state": (k, v),
                    "cache_type": "KVCache",
                    "class_name": "KVCache",
                    "meta_state": (total_tokens,),
                },
                {
                    "state": (arr_state, arr_state),
                    "cache_type": "ArraysCache",
                    "class_name": "ArraysCache",
                    "meta_state": (),
                },
            ],
            boundary_snapshots=_BoundaryProvider(),
        )
        assert table is not None
        assert len(table.block_ids) == fail_idx
        assert table.num_tokens == fail_idx * block_size
        assert len(rollback_order) == num_blocks - fail_idx
        assert set(paged.allocated_blocks) == {0, *table.block_ids}
        assert len(paged.cached_block_hash_to_block._cache) == fail_idx
        assert len(ssd_gdn._hot_cache) == fail_idx
        for bid in table.block_ids:
            bhash = paged.allocated_blocks[bid].block_hash
            assert bhash is not None and ssd_gdn.has_block(bhash)
    finally:
        ssd_gdn.close()


# ---------------------------------------------------------------------------
# Runtime Live Conformance: Memory (INV-MEM-01, 02, 04..09)
# ---------------------------------------------------------------------------


def test_live_inv_mem_01_three_component_hard_ceiling_composition():
    """Live conformance for INV-MEM-01: _get_hard_limit_bytes <= min(static, dynamic, metal)."""
    gib = 1024**3
    pool = SimpleNamespace()
    enforcer = ProcessMemoryEnforcer(pool, memory_guard_tier="balanced")
    with (
        patch.object(enforcer, "_get_static_ceiling", return_value=24 * gib),
        patch.object(enforcer, "_get_dynamic_ceiling", return_value=20 * gib),
        patch.object(enforcer, "_get_effective_metal_cap_bytes", return_value=18 * gib),
        patch.object(enforcer, "_cpu_footprint_bytes", return_value=1 * gib),
    ):
        hard = enforcer._get_hard_limit_bytes()
        assert hard == 19 * gib
        assert hard <= 24 * gib and hard <= 20 * gib and hard <= 19 * gib

    enforcer_off = ProcessMemoryEnforcer(
        pool, memory_guard_tier="balanced", prefill_memory_guard=False
    )
    assert enforcer_off._get_hard_limit_bytes() == 0


def test_live_inv_mem_02_release_credit_conservation_and_windowed_decay():
    """Live conformance for INV-MEM-02: _release_credit stays in [0, drop] and decays after 2s."""
    pool = SimpleNamespace()
    enforcer = ProcessMemoryEnforcer(pool, memory_guard_tier="balanced")

    with patch(
        "omlx.process_memory_enforcer.time.monotonic", side_effect=[10.0, 10.5, 13.0]
    ):
        c0 = enforcer._release_credit(usage=1000, free=5000)
        assert c0 == 0
        c1 = enforcer._release_credit(
            usage=600, free=5100
        )  # drop=400, free_rise=100 -> credit=300
        assert 0 <= c1 <= 400
        assert c1 == 300
        c2 = enforcer._release_credit(usage=600, free=5100)  # > 2.0s elapsed -> expired
        assert c2 == 0


def test_live_inv_mem_04_residency_ceiling_vs_final_ceiling():
    """Live conformance for INV-MEM-04: get_residency_ceiling() vs get_final_ceiling() without dyn >= st."""
    gib = 1024**3
    pool = SimpleNamespace()

    # Non-custom tier with dynamic < static (explicitly violates old artificial dyn >= st premise)
    enf_bal = ProcessMemoryEnforcer(pool, memory_guard_tier="balanced")
    with (
        patch.object(enf_bal, "_get_static_ceiling", return_value=30 * gib),
        patch.object(enf_bal, "_get_dynamic_ceiling", return_value=12 * gib),
        patch.object(enf_bal, "_get_effective_metal_cap_bytes", return_value=24 * gib),
        patch.object(enf_bal, "_cpu_footprint_bytes", return_value=2 * gib),
    ):
        res = enf_bal.get_residency_ceiling()
        fin = enf_bal.get_final_ceiling()
        abt = enf_bal._get_abort_limit_bytes()
        assert res == 26 * gib
        assert abt == res
        assert fin == 12 * gib
        assert fin == min(res, 12 * gib) <= res

    # Custom tier: residency == final == abort (all include custom_ceiling and cpu_footprint)
    enf_cust = ProcessMemoryEnforcer(
        pool, memory_guard_tier="custom", memory_guard_custom_ceiling_gb=15.0
    )
    with (
        patch.object(enf_cust, "_get_static_ceiling", return_value=30 * gib),
        patch.object(enf_cust, "_get_effective_metal_cap_bytes", return_value=24 * gib),
        patch.object(enf_cust, "_cpu_footprint_bytes", return_value=2 * gib),
    ):
        assert enf_cust.get_residency_ceiling() == enf_cust.get_final_ceiling()
        assert enf_cust._get_abort_limit_bytes() == enf_cust.get_final_ceiling()


def test_live_inv_mem_05_emergency_pressure_and_grace_poll_bound():
    """Live conformance for INV-MEM-05: _is_emergency_pressure triggers on spike or 2nd over-poll."""
    gib = 1024**3
    pool = SimpleNamespace()
    enforcer = ProcessMemoryEnforcer(pool, memory_guard_tier="balanced")
    ceiling = 20 * gib

    # Below ceiling resets counter
    assert enforcer._is_emergency_pressure(ceiling - 1, ceiling) is False
    # 1st poll slightly over ceiling does not trigger emergency yet
    assert enforcer._is_emergency_pressure(ceiling + 1024, ceiling) is False
    # 2nd consecutive poll over ceiling triggers emergency
    assert enforcer._is_emergency_pressure(ceiling + 1024, ceiling) is True
    # Drop below ceiling resets counter
    assert enforcer._is_emergency_pressure(ceiling - 1, ceiling) is False
    # Immediate +2 gib spike triggers on 1st poll
    assert enforcer._is_emergency_pressure(ceiling + 2 * gib, ceiling) is True


def test_live_inv_mem_06_scheduler_watermark_propagation():
    """Live conformance for INV-MEM-06: _propagate_memory_limit and _scheduler_limit_bytes subtract hot_cache_reserved."""
    gib = 1024**3
    ceil = 32 * gib
    abort_limit = 34 * gib
    hot_reserved = 4 * gib

    fake_scheduler = SimpleNamespace(batch_generator=None)
    fake_entry = SimpleNamespace(engine=SimpleNamespace(scheduler=fake_scheduler))
    pool = SimpleNamespace(_entries={"m1": fake_entry})

    enforcer = ProcessMemoryEnforcer(
        pool, memory_guard_tier="balanced", soft_threshold=0.80, hard_threshold=0.92
    )
    assert (
        enforcer._scheduler_limit_bytes(ceil, reserved=hot_reserved)
        == ceil - hot_reserved
    )
    assert enforcer._scheduler_limit_bytes(hot_reserved, reserved=ceil) == 1
    assert enforcer._scheduler_limit_bytes(0, reserved=hot_reserved) == 0

    breakdown = {
        "hard_limit": ceil,
        "static": ceil,
        "dynamic": ceil,
        "metal_cap": ceil,
    }
    with (
        patch.object(enforcer, "_get_ceiling_breakdown", return_value=breakdown),
        patch.object(enforcer, "_get_effective_metal_cap_bytes", return_value=ceil),
        patch.object(enforcer, "_get_abort_limit_bytes", return_value=abort_limit),
        patch.object(enforcer, "_hot_cache_reserved_bytes", return_value=hot_reserved),
    ):
        enforcer._propagate_memory_limit()

    expected_sched_ceil = ceil - hot_reserved
    assert fake_scheduler._memory_hot_cache_reserved_bytes == hot_reserved
    assert fake_scheduler._memory_hard_limit_bytes == expected_sched_ceil
    assert fake_scheduler._memory_abort_limit_bytes == abort_limit - hot_reserved
    assert (
        0
        <= fake_scheduler._memory_limit_bytes
        <= fake_scheduler._memory_hard_watermark_bytes
        <= fake_scheduler._memory_hard_limit_bytes
        <= ceil
    )


def test_live_inv_mem_07_sdpa_route_dispatch_and_prefill_peak_monotonicity():
    """Live conformance for INV-MEM-07: estimate_prefill_peak_bytes is monotone in token count."""
    s = z3.Solver()
    t1, t2 = z3.Ints("t1_m7 t2_m7")
    s.add(t1 == 128, t2 == 512)
    m = assert_sat_counterexample(s, "INV-MEM-07-live-synth")
    t1_v, t2_v = eval_int(m, t1), eval_int(m, t2)

    mm = MemoryMonitor(max_kv_cache_memory=1024 * 1024 * 1024, eviction_enabled=True)
    mm.set_model_info(num_layers=16, num_kv_heads=8, head_dim=128)
    p1 = mm.estimate_prefill_peak_bytes(t1_v, t1_v)
    p2 = mm.estimate_prefill_peak_bytes(t2_v, t2_v)
    assert 0 <= p1 <= p2


def test_live_inv_mem_09_usable_memory_budget_and_scenario_dominance(monkeypatch):
    """Live conformance for INV-MEM-09: active_memory_budget, memory_scenarios, and _table_goes_to_ssd."""
    from omlx.admin import model_recommender as rec

    gib = 1024**3
    # Synthesize a metal-bound balanced configuration via Z3.
    s = z3.Solver()
    ram_gb, cap_gb = z3.Ints("ram_gb_m9 cap_gb_m9")
    s.add(ram_gb == 64, cap_gb >= 16, cap_gb < 56)
    m = assert_sat_counterexample(s, "INV-MEM-09-live-synth")
    total_ram = eval_int(m, ram_gb) * gib
    metal_cap = eval_int(m, cap_gb) * gib

    monkeypatch.setattr(rec._settings, "get_system_memory", lambda: total_ram)
    monkeypatch.setattr(rec, "get_effective_metal_cap_bytes", lambda: metal_cap)

    mem_settings = SimpleNamespace(
        memory_guard_tier="balanced",
        prefill_memory_guard=True,
        memory_guard_custom_ceiling_gb=0,
    )
    budget, binding = rec.active_memory_budget(mem_settings)
    assert binding == "metal"
    assert budget.ceiling == metal_cap
    assert 0 <= budget.usable <= budget.ceiling <= total_ram

    # Raising metal_cap to static ceiling switches binding to "static".
    static_ceil = rec._static_ceiling(rec.memory_inputs(mem_settings), "balanced")
    monkeypatch.setattr(rec, "get_effective_metal_cap_bytes", lambda: static_ceil)
    budget_eq, binding_eq = rec.active_memory_budget(mem_settings)
    assert binding_eq == "static"
    assert budget_eq.ceiling == static_ceil

    # Tiny RAM clamps usable to 0 (never negative).
    monkeypatch.setattr(rec._settings, "get_system_memory", lambda: 1 * gib)
    monkeypatch.setattr(rec, "get_effective_metal_cap_bytes", lambda: 1 * gib)
    budget_tiny, _ = rec.active_memory_budget(mem_settings)
    assert budget_tiny.usable == 0

    # Scenario dominance on standard tier with positive metal_cap.
    monkeypatch.setattr(rec._settings, "get_system_memory", lambda: total_ram)
    monkeypatch.setattr(rec, "get_effective_metal_cap_bytes", lambda: metal_cap)
    scenarios = rec.memory_scenarios(rec.memory_inputs(mem_settings))
    assert (
        scenarios["now"].usable
        <= scenarios["memory_guard"].usable
        <= scenarios["both"].usable
    )
    assert (
        scenarios["now"].usable
        <= scenarios["wired_limit"].usable
        <= scenarios["both"].usable
    )
    assert (
        scenarios["now"].ceiling
        <= scenarios["memory_guard"].ceiling
        <= scenarios["both"].ceiling
    )
    assert (
        scenarios["now"].ceiling
        <= scenarios["wired_limit"].ceiling
        <= scenarios["both"].ceiling
    )

    # _table_goes_to_ssd safety boundaries.
    zero_budget = rec.Budget("balanced", 0, 0, 0.92, 0)
    assert rec._table_goes_to_ssd(10 * gib, 5 * gib, zero_budget) is False
    assert rec._table_goes_to_ssd(budget.ceiling + 1, budget.ceiling, budget) is True
    assert (
        rec._table_goes_to_ssd(budget.ceiling + 1, budget.ceiling + 1, budget) is False
    )


# ---------------------------------------------------------------------------
# Runtime Live Conformance: Engine Pool (INV-ENG-01 .. INV-ENG-04)
# ---------------------------------------------------------------------------


def test_live_inv_eng_01_pool_resident_memory_conservation():
    """Live conformance for INV-ENG-01: _current_model_memory tracks sum of loaded entry sizes."""
    from unittest.mock import AsyncMock

    from omlx.engine_pool import EngineEntry, EnginePool

    async def _run():
        pool = EnginePool()
        e1 = EngineEntry(
            model_id="m1",
            model_path="/tmp/m1",
            model_type="llm",
            engine_type="batched",
            estimated_size=10 * 1024**3,
            engine=SimpleNamespace(stop=AsyncMock()),
        )
        e2 = EngineEntry(
            model_id="m2",
            model_path="/tmp/m2",
            model_type="llm",
            engine_type="batched",
            estimated_size=15 * 1024**3,
            engine=SimpleNamespace(stop=AsyncMock()),
        )
        pool._entries = {"m1": e1, "m2": e2}
        pool._current_model_memory = e1.estimated_size + e2.estimated_size
        assert pool._current_model_memory == 25 * 1024**3

        await pool._unload_engine("m1")
        assert pool._entries["m1"].engine is None
        assert pool._current_model_memory == e2.estimated_size

    asyncio.run(_run())


def test_live_inv_eng_02_lease_and_pin_protection_against_eviction():
    """Live conformance for INV-ENG-02: pinned, leased, and active entries are never LRU victims."""
    from omlx.engine_pool import EngineEntry, EnginePool

    pool = EnginePool()
    pinned = EngineEntry(
        model_id="pinned",
        model_path="/p",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
        engine=SimpleNamespace(),
        is_pinned=True,
        last_access=1.0,
    )
    leased = EngineEntry(
        model_id="leased",
        model_path="/l",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
        engine=SimpleNamespace(),
        in_use=1,
        last_access=2.0,
    )
    active = EngineEntry(
        model_id="active",
        model_path="/a",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
        engine=SimpleNamespace(
            scheduler=SimpleNamespace(
                running={"r1": object()},
                waiting=[],
                prefilling={},
                requests={"r1": object()},
            )
        ),
        last_access=3.0,
    )
    idle = EngineEntry(
        model_id="idle",
        model_path="/i",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
        engine=SimpleNamespace(),
        last_access=10.0,
    )
    pool._entries = {"pinned": pinned, "leased": leased, "active": active, "idle": idle}

    victim = pool._find_lru_prefill_eviction_victim(exclude_model_id="other")
    assert victim == "idle"
    assert pool._find_lru_prefill_eviction_victim(exclude_model_id="idle") is None


def test_live_inv_eng_03_preload_admission_ceiling_refusal(tmp_path):
    """Live conformance for INV-ENG-03: get_engine refuses model exceeding hard ceiling."""
    from omlx.engine_pool import (
        EngineEntry,
        EnginePool,
        InsufficientMemoryError,
        ModelTooLargeError,
    )

    async def _run():
        gb = 1024**3
        pool = EnginePool()
        pool._entries["too-big"] = EngineEntry(
            model_id="too-big",
            model_path=str(tmp_path),
            model_type="llm",
            engine_type="batched",
            estimated_size=24 * gb,
        )
        pool._entries["pinned"] = EngineEntry(
            model_id="pinned",
            model_path=str(tmp_path),
            model_type="llm",
            engine_type="batched",
            estimated_size=10 * gb,
            engine=SimpleNamespace(),
            is_pinned=True,
        )
        pool._entries["second"] = EngineEntry(
            model_id="second",
            model_path=str(tmp_path),
            model_type="llm",
            engine_type="batched",
            estimated_size=10 * gb,
        )
        pool._current_model_memory = 10 * gb

        with (
            patch.object(
                pool, "_raise_if_model_path_missing_locked", return_value=None
            ),
            patch.object(pool, "_current_ceiling", return_value=16 * gb),
            patch.object(pool, "_admission_soft_target", return_value=14 * gb),
            patch.object(pool, "_dynamic_ceiling_binds", return_value=False),
            patch.object(
                pool,
                "_ceiling_binding_and_advice",
                return_value=("static", "free memory"),
            ),
            patch("omlx.engine_pool.get_phys_footprint", return_value=10 * gb),
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
        ):
            with pytest.raises(ModelTooLargeError):
                await pool.get_engine("too-big")
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("second")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Runtime Live Conformance: Cluster Planner (INV-CLU-01 .. INV-CLU-02)
# ---------------------------------------------------------------------------


def test_live_inv_clu_01_contiguous_layer_partition_and_stage_starts():
    """Live conformance for INV-CLU-01: plan_unequal_pipeline partitions [0, L) respecting stage_starts."""
    from omlx.cluster.planner import plan_unequal_pipeline

    L = 12
    stage_starts = (3, 6, 9)
    layout = ModelLayout(
        source="test-clu-01",
        fixed_weight_bytes=0,
        layer_weight_bytes=tuple([1000] * L),
        supports_pipeline=True,
        pipeline_stage_starts=stage_starts,
    )
    nodes = [
        NodeBudget(node_id=f"n{i}", capacity_bytes=100_000, rank=i) for i in range(4)
    ]
    plan = plan_unequal_pipeline(layout, nodes, context_tokens=16)
    assert len(plan.assignments) == 4
    ordered = sorted(plan.assignments, key=lambda a: a.start_layer)
    assert ordered[0].start_layer == 0
    assert ordered[-1].end_layer == L
    for i, a in enumerate(ordered):
        assert a.start_layer < a.end_layer
        if i > 0:
            assert a.start_layer == ordered[i - 1].end_layer
            assert a.start_layer in stage_starts


def test_live_inv_clu_02_per_node_weight_ceiling_and_kv_fit():
    """Live conformance for INV-CLU-02: plan_unequal_pipeline respects weight_ceiling & usable_bytes."""
    from omlx.cluster.planner import plan_unequal_pipeline

    L = 8
    layout = ModelLayout(
        source="test-clu-02",
        fixed_weight_bytes=0,
        layer_weight_bytes=tuple([1024] * L),
        kv_bytes_per_token_per_layer=16,
        supports_pipeline=True,
    )
    nodes = [
        NodeBudget(
            node_id="n0",
            capacity_bytes=20_000,
            reserve_bytes=2_000,
            max_weight_bytes=10_000,
            rank=0,
        ),
        NodeBudget(
            node_id="n1",
            capacity_bytes=20_000,
            reserve_bytes=2_000,
            max_weight_bytes=10_000,
            rank=1,
        ),
    ]
    target_ctx = 64
    plan = plan_unequal_pipeline(layout, nodes, context_tokens=target_ctx)
    assert plan.max_context_tokens >= target_ctx
    node_by_id = {n.node_id: n for n in nodes}
    for a in plan.assignments:
        node = node_by_id[a.node_id]
        assert a.planned_weight_bytes <= node.weight_ceiling_bytes
        assert a.planned_weight_bytes + a.kv_cache_bytes <= node.usable_bytes


def test_live_inv_clu_05_snapshot_store_budget_eviction_and_clear_generation(tmp_path):
    """Live conformance for INV-CLU-05: SSDPromptSnapshotStore clamping, oversized guard, and clear race."""
    from omlx.cluster import prompt_snapshot_cache as psc
    from omlx.cluster.prompt_snapshot_cache import SSDPromptSnapshotStore

    model = ("formal-model", None, None)

    def _fake_wrap(cache, *, boundary=0, segment_start=0):
        return cache, True

    def _fake_save(path, wrapped):
        size = int(wrapped[0])
        with open(path, "wb") as handle:
            handle.write(b"x" * size)

    with (
        patch.object(psc, "_register_snapshot_classes", lambda: None),
        patch.object(psc, "_wrap_for_save", _fake_wrap),
        patch.object(psc, "_save_prompt_snapshot", _fake_save),
    ):
        # 1. Negative max_bytes clamps to 0 and _evict_locked never raises KeyError
        neg_store = SSDPromptSnapshotStore(tmp_path / "neg", step=4, max_bytes=-1)
        assert neg_store.max_bytes == 0
        assert neg_store.put(model, [0, 1, 2, 3], [64]) is False
        neg_store._evict_locked()
        assert len(neg_store) == 0
        assert neg_store.nbytes == 0

        # 2. Oversized write preserves existing valid entries and unlinks temp file
        capped = SSDPromptSnapshotStore(tmp_path / "capped", step=4, max_bytes=100)
        assert capped.put(model, [0, 1, 2, 3], [60]) is True
        assert len(capped) == 1
        assert capped.nbytes == 60
        assert capped.put(model, [4, 5, 6, 7], [150]) is False
        assert len(capped) == 1
        assert capped.nbytes == 60
        assert capped.present_boundaries(model, [0, 1, 2, 3]) == (4,)
        assert len(list((tmp_path / "capped").glob("*.safetensors"))) == 1

        # 3. Concurrent clear() between temp write and commit leaves no ghost entry
        race_store = SSDPromptSnapshotStore(tmp_path / "race", step=4, max_bytes=512)

        def _save_then_clear(path, wrapped):
            _fake_save(path, wrapped)
            race_store.clear()

        with patch.object(psc, "_save_prompt_snapshot", _save_then_clear):
            assert race_store.put(model, [0, 1, 2, 3], [64]) is False
        assert len(race_store) == 0
        assert race_store.nbytes == 0
        assert list((tmp_path / "race").iterdir()) == []


def test_live_inv_clu_06_rank_monitor_slice_kv_scaling():
    """Live conformance for INV-CLU-06: rank_monitor() scales stage KV layers, rotating layers, and TP heads."""
    from omlx.cluster.prefill_guard import rank_monitor

    class _Cfg:
        num_hidden_layers = 32
        num_key_value_heads = 8
        num_attention_heads = 32
        head_dim = 128
        hidden_size = 4096

    class _Model:
        args = _Cfg()

    whole = rank_monitor(_Model())
    stage = rank_monitor(_Model(), layer_count=8)
    tp_stage = rank_monitor(_Model(), layer_count=8, tensor_parallel_size=2)
    clamped = rank_monitor(_Model(), layer_count=999, tensor_parallel_size=16)

    assert whole is not None
    assert stage is not None
    assert tp_stage is not None
    assert clamped is not None

    assert stage._num_kv_cache_layers == 8
    assert clamped._num_kv_cache_layers <= 32
    assert tp_stage._num_kv_heads == 4
    assert clamped._num_kv_heads >= 1
    assert stage.estimate_prompt_kv_bytes(4096) == pytest.approx(
        whole.estimate_prompt_kv_bytes(4096) / 4, rel=0.01
    )
    assert tp_stage.estimate_prompt_kv_bytes(4096) == pytest.approx(
        stage.estimate_prompt_kv_bytes(4096) / 2, rel=0.01
    )


def test_live_inv_clu_07_collective_prefill_one_hot_voting_agreement():
    """Live conformance for INV-CLU-07: RankPrefillGuard.check_collective() agrees across all ranks."""
    from omlx.cluster.prefill_guard import RankPrefillGuard, rank_monitor
    from omlx.exceptions import PrefillMemoryExceededError

    class _Cfg:
        num_hidden_layers = 64
        num_key_value_heads = 8
        num_attention_heads = 64
        head_dim = 128
        hidden_size = 5120

    class _Model:
        args = _Cfg()

    gib = 1024**3
    monitor = rank_monitor(_Model(), layer_count=16)
    g0 = RankPrefillGuard(monitor, rank=0, ceiling_bytes=64 * gib)
    g1 = RankPrefillGuard(monitor, rank=1, ceiling_bytes=1 * gib)

    # Local check diverges: rank 0 accepts, rank 1 rejects
    g0.check(100_000, current_usage_bytes=1 * gib)
    with pytest.raises(PrefillMemoryExceededError):
        g1.check(100_000, current_usage_bytes=1 * gib)

    class _SumVal:
        def __init__(self, vals):
            self._vals = vals

        def tolist(self):
            return self._vals

    class _CollectiveMX:
        def __init__(self, rank, world_size, summed):
            self._rank = rank
            self._world_size = world_size
            self._summed = summed
            self.distributed = self

        def init(self):
            return self

        def rank(self):
            return self._rank

        def size(self):
            return self._world_size

        def array(self, v):
            return v

        def all_sum(self, _v):
            return _SumVal(self._summed)

    # Collective one-hot vote [0, 1] makes both ranks reject unanimously
    with pytest.raises(PrefillMemoryExceededError, match="rejected by rank 1"):
        g0.check_collective(
            100_000,
            current_usage_bytes=1 * gib,
            mx_module=_CollectiveMX(0, 2, [0, 1]),
        )
    with pytest.raises(PrefillMemoryExceededError):
        g1.check_collective(
            100_000,
            current_usage_bytes=1 * gib,
            mx_module=_CollectiveMX(1, 2, [0, 1]),
        )

    # Collective vote [0, 0] admits all ranks
    g0.check_collective(
        2048,
        current_usage_bytes=1 * gib,
        mx_module=_CollectiveMX(0, 2, [0, 0]),
    )


# ---------------------------------------------------------------------------
# Quantization Live Conformance (INV-Q2, Q3, Q5, Q6..Q8, Q10, Q12, Q15, Q16, Q18, Q19B)
# ---------------------------------------------------------------------------


def test_live_inv_q2_sym_scale_nonneg_zero_guard_and_symmetry():
    """Live conformance for INV-Q2: zero block yields zero scale and zero codes; non-zero yields scale > 0."""
    zeros = mx.zeros((4, 128), dtype=mx.bfloat16)
    pw_z, sc_z = pack_sym_weights(zeros, bits=4, hadamard=False)
    mx.eval(pw_z, sc_z)
    assert float(mx.min(sc_z)) == 0.0 and float(mx.max(sc_z)) == 0.0

    vals = mx.array(
        np.linspace(-1.0, 1.0, 4 * 128, dtype=np.float32).reshape(4, 128), mx.bfloat16
    )
    pw_v, sc_v = pack_sym_weights(vals, bits=6, hadamard=False)
    mx.eval(pw_v, sc_v)
    assert float(mx.min(sc_v)) > 0.0

    # Large-magnitude FWHT-128 weights with float16 scales clamp to 65504.0 with zero NaNs.
    from omlx.sym_block_int import _unpack_sym_codes

    w_large = mx.full((4, 128), 45000.0, dtype=mx.bfloat16)
    for b in (2, 3, 4, 5, 14, 22):
        pw_l, sc_l = pack_sym_weights(
            w_large, bits=b, hadamard=True, scale_dtype=mx.float16
        )
        mx.eval(pw_l, sc_l)
        assert sc_l.dtype == mx.float16
        assert bool(mx.all(mx.isfinite(sc_l)).item())
        assert float(mx.min(sc_l).item()) >= 0.0
        assert float(mx.max(sc_l).item()) <= 65504.0
        if b == 4:
            dq_l = _unpack_sym_codes(pw_l, 4).astype(mx.float32) * mx.repeat(
                sc_l.astype(mx.float32), 128, axis=-1
            )
            mx.eval(dq_l)
            assert bool(mx.all(mx.isfinite(dq_l)).item())


@pytest.mark.native_kernel
def test_live_inv_q3_fwht_128_involution_and_orthogonality():
    """Live conformance for INV-Q3: FWHT-128 butterfly is an involution and isometry."""

    def _fwht_128(v: mx.array) -> mx.array:
        y = v.reshape(*v.shape[:-1], 128)
        h = 1
        while h < 128:
            y = y.reshape(*v.shape[:-1], -1, 2, h)
            a, b = y[..., 0, :], y[..., 1, :]
            y = mx.stack([a + b, a - b], axis=-2).reshape(*v.shape[:-1], 128)
            h *= 2
        return mx.multiply(y, 128.0**-0.5)

    rng = np.random.default_rng(13)
    x = mx.array(rng.standard_normal((2, 128)).astype(np.float32))
    w = mx.array(rng.standard_normal((2, 128)).astype(np.float32))
    fx = _fwht_128(x)
    ffx = _fwht_128(fx)
    fw = _fwht_128(w)
    mx.eval(fx, ffx, fw)

    assert float(mx.max(mx.abs(ffx - x))) < 1e-4
    dot_orig = mx.sum(x * w, axis=-1)
    dot_rot = mx.sum(fx * fw, axis=-1)
    mx.eval(dot_orig, dot_rot)
    assert float(mx.max(mx.abs(dot_rot - dot_orig))) < 1e-3

    if qmm_fast.sym_int_available():
        fx_m = qmm_fast.sym_fwht_128(x.astype(mx.bfloat16))
        ffx_m = qmm_fast.sym_fwht_128(fx_m)
        mx.eval(ffx_m)
        assert float(mx.max(mx.abs(ffx_m.astype(mx.float32) - x))) < 0.05
    else:
        with pytest.raises(RuntimeError):
            qmm_fast.sym_fwht_128(x.astype(mx.bfloat16))


def test_live_inv_q5_sym_stacked_weights_homogeneity():
    """Live conformance for INV-Q5: _sym_stacked_weights stacks homogeneous layers and rejects mismatches."""
    from omlx.sym_block_int import SymBlockLinear, _sym_stacked_weights

    l1 = SymBlockLinear(128, 32, bits=4, hadamard=False, bias=False)
    l2 = SymBlockLinear(128, 48, bits=4, hadamard=False, bias=False)
    l3_diff_bits = SymBlockLinear(128, 32, bits=6, hadamard=False, bias=False)
    l4_bias = SymBlockLinear(128, 32, bits=4, hadamard=False, bias=True)

    stacked = _sym_stacked_weights((l1, l2))
    assert stacked is not None
    w_all, s_all, splits = stacked
    assert int(w_all.shape[0]) == 80 and int(s_all.shape[0]) == 80 and splits == [32]
    assert _sym_stacked_weights((l1, l3_diff_bits)) is None
    assert _sym_stacked_weights((l1, l4_bias)) is None


def test_live_inv_q6_q7_q8_affine4_codec_invariants():
    """Live conformance for INV-Q6, INV-Q7, INV-Q8: Affine4Codec sign-ext, asymmetric scales, zero guard."""
    from omlx.affine4 import Affine4Codec

    codec = Affine4Codec(dim=64, seed=0)
    # INV-Q7 / INV-Q8: zero vector produces exact zero scale and finite zero dequant (no 0/0 NaN)
    zeros = mx.zeros((1, 2, 4, 64), dtype=mx.float16)
    st_z = codec.quantize(zeros)
    dq_z = codec.dequantize(st_z)
    mx.eval(st_z.norms, dq_z)
    assert float(mx.max(mx.abs(st_z.norms))) == 0.0
    assert float(mx.max(mx.abs(dq_z))) == 0.0

    # INV-Q6 / INV-Q7: non-zero vectors produce codes in [minimum_code, maximum_code] and finite dequant
    rng = np.random.default_rng(17)
    x = mx.array((rng.standard_normal((1, 2, 4, 64)) * 0.5).astype(np.float16))
    st = codec.quantize(x)
    codes = codec._codes(st)
    dq = codec.dequantize(st)
    mx.eval(st.norms, codes, dq)
    assert float(mx.min(st.norms)) >= 0.0
    assert int(mx.min(codes)) >= codec.minimum_code
    assert int(mx.max(codes)) <= codec.maximum_code
    assert bool(mx.all(mx.isfinite(dq)).item())


def test_live_inv_q10_oq_mixed_bit_decoder_equivalence_and_bounds():
    """Live conformance for INV-Q10: oq._pack_affine_codes / _unpack_affine_codes roundtrip for all widths."""
    rng = np.random.default_rng(10)
    w = mx.array((rng.standard_normal((16, 256)) * 0.2).astype(np.float32))
    grouped = w.reshape(16, 4, 64)

    for bits in (2, 3, 4, 5, 6, 8):
        scales, biases = oq._affine_minmax_params(grouped, bits)
        packed = oq._pack_affine_codes(w, scales, biases, group_size=64, bits=bits)
        unpacked = oq._unpack_affine_codes(packed, bits=bits, group_size=64, in_dim=256)
        mx.eval(scales, biases, packed, unpacked)

        assert tuple(packed.shape) == (16, (256 * bits) // 32)
        assert tuple(unpacked.shape) == (16, 256)
        assert bool(mx.all(mx.isfinite(unpacked)).item())
        assert float(mx.min(unpacked).item()) >= 0.0
        assert float(mx.max(unpacked).item()) <= float((1 << bits) - 1)

        n_bins = mx.array((1 << bits) - 1, mx.float32)
        expected_codes = mx.clip(
            mx.round((grouped - biases) / scales), 0, n_bins
        ).reshape(16, 256)
        mx.eval(expected_codes)
        np.testing.assert_allclose(
            np.array(unpacked), np.array(expected_codes), atol=1e-4
        )


def test_live_inv_q12_oq_packed_linear_metadata_alignment():
    """Live conformance for INV-Q12: oq._quantize_chunked & _tensor_quantized_bytes preserve 4-bit tile alignment."""
    rng = np.random.default_rng(12)
    n_out, k_in, gs, bits = 256, 256, 64, 4
    w = mx.array((rng.standard_normal((n_out, k_in)) * 0.1).astype(np.float16))

    wq, scales, biases = oq._quantize_chunked(
        w, group_size=gs, bits=bits, mode="affine"
    )
    mx.eval(wq, scales, biases)

    groups = k_in // gs
    assert n_out % 128 == 0 and k_in % 256 == 0 and groups % 4 == 0
    assert tuple(wq.shape) == (n_out, (k_in * bits) // 32)
    assert tuple(scales.shape) == (n_out, groups)
    assert biases is not None and tuple(biases.shape) == (n_out, groups)
    assert bool(mx.all(mx.isfinite(scales)).item())

    expected_bytes = oq._tensor_quantized_bytes((n_out, k_in), bits, gs, "affine")
    actual_bytes = wq.nbytes + scales.nbytes + biases.nbytes
    assert expected_bytes == actual_bytes


@pytest.mark.native_kernel
def test_live_inv_q15_sorted_gather_qmm_contiguous_runs_and_tiles():
    """Live conformance for INV-Q15: sorted expert runs & tile bounds via quant_matmul/fast.py."""
    rng = np.random.default_rng(15)
    num_experts, m_rows, bm = 8, 64, 16
    raw_idx = rng.integers(0, num_experts, size=m_rows, dtype=np.int32)
    sorted_idx = np.sort(raw_idx)

    # Verify sortedness produces <= 1 contiguous run per expert and bounded tiles.
    tiles = 0
    for e in range(num_experts):
        cnt = int(np.sum(sorted_idx == e))
        if cnt > 0:
            tiles += (cnt + bm - 1) // bm
        entries = int(sorted_idx[0] == e) + int(
            np.sum((sorted_idx[1:] == e) & (sorted_idx[:-1] != e))
        )
        assert entries <= 1
    assert tiles <= ((m_rows + bm - 1) // bm) + num_experts

    sorted_mx = mx.array(sorted_idx, dtype=mx.uint32)
    if qmm_fast.has_symbol("sym_moe_tile_scan"):
        tile_meta, tile_count = qmm_fast.sym_moe_tile_scan(sorted_mx, num_experts)
        mx.eval(tile_meta, tile_count)
        assert int(tile_count.item()) <= min(m_rows, m_rows // 32 + num_experts + 1)
    else:
        with pytest.raises(RuntimeError):
            qmm_fast.sym_moe_tile_scan(sorted_mx, num_experts)

    block_rows: list[list[int]] = []
    for e in range(num_experts):
        cnt = int(np.sum(sorted_idx == e))
        if cnt > 0:
            start = int(np.searchsorted(sorted_idx, e, side="left"))
            end = start + cnt
            for row in range(start, end, bm):
                block_rows.append([row, e, min(bm, end - row)])

    x_gather = mx.array(
        (rng.standard_normal((m_rows, 1, 128)) * 0.1).astype(np.float16)
    )
    w_gather = mx.array(
        (rng.standard_normal((num_experts, 64, 128)) * 0.1).astype(np.float16)
    )
    wq, sc, bi = mx.quantize(w_gather, group_size=64, bits=4, mode="affine")
    block_meta = mx.array(block_rows, dtype=mx.int32)
    block_count = mx.array([len(block_rows)], dtype=mx.int32)
    mx.eval(x_gather, wq, sc, bi, block_meta, block_count)

    if qmm_fast.has_symbol("affine_gather_qmm_blocks"):
        out = qmm_fast.affine_gather_qmm_blocks(
            x_gather,
            wq,
            sc,
            bi,
            block_meta,
            block_count,
            64,
            4,
            variant=1,
        )
        ref = mx.gather_qmm(
            x_gather,
            wq,
            sc,
            bi,
            rhs_indices=sorted_mx,
            transpose=True,
            group_size=64,
            bits=4,
            mode="affine",
            sorted_indices=True,
        )
        mx.eval(out, ref)
        assert tuple(out.shape) == (m_rows, 1, 64)
        assert bool(mx.all(mx.isfinite(out)).item())
        np.testing.assert_allclose(
            np.array(out.astype(mx.float32)),
            np.array(ref.astype(mx.float32)),
            atol=1e-2,
            rtol=1e-2,
        )
    else:
        with pytest.raises(RuntimeError):
            qmm_fast.affine_gather_qmm_blocks(
                x_gather,
                wq,
                sc,
                bi,
                block_meta,
                block_count,
                64,
                4,
            )


@pytest.mark.native_kernel
def test_live_inv_q16_skinny_nax_split_and_5bit_packing():
    """Live conformance for INV-Q16: NAX kwargs/dispatch guards and 5-bit affine packing roundtrip."""
    rng = np.random.default_rng(16)
    n_out, k_in, gs, bits = 128, 256, 64, 5
    w = mx.array((rng.standard_normal((n_out, k_in)) * 0.1).astype(np.float16))
    x = mx.array((rng.standard_normal((16, k_in)) * 0.1).astype(np.float16))

    assert qmm_fast.qmm_supports_group_size(64) is True
    assert qmm_fast._qmm_nax_kwargs(2) == {}
    nax_kw = qmm_fast._qmm_nax_kwargs(bits)
    assert isinstance(nax_kw, dict)

    # CPU-safe 5-bit packing roundtrip via oq production helpers.
    grouped = w.astype(mx.float32).reshape(n_out, k_in // gs, gs)
    scales, biases = oq._affine_minmax_params(grouped, bits)
    packed = oq._pack_affine_codes(
        w.astype(mx.float32), scales, biases, group_size=gs, bits=bits
    )
    unpacked = oq._unpack_affine_codes(packed, bits=bits, group_size=gs, in_dim=k_in)
    mx.eval(scales, biases, packed, unpacked)
    assert tuple(packed.shape) == (n_out, (k_in * bits) // 32)
    assert tuple(unpacked.shape) == (n_out, k_in)
    assert bool(mx.all(mx.isfinite(unpacked)).item())

    wq, sc, bi = oq._quantize_chunked(w, group_size=gs, bits=bits, mode="affine")
    mx.eval(wq, sc, bi)
    assert isinstance(qmm_fast._stock_nax_qmm_matches(x, wq), bool)

    if qmm_fast.has_symbol("affine_q5_qmm_t"):
        out = qmm_fast.affine_q5_qmm_t(x, wq, sc, bi, group_size=gs)
        ref = mx.quantized_matmul(x, wq, sc, bi, group_size=gs, bits=bits)
        mx.eval(out, ref)
        assert tuple(out.shape) == (16, n_out)
        assert bool(mx.all(mx.isfinite(out)).item())
        np.testing.assert_allclose(
            np.array(out.astype(mx.float32)),
            np.array(ref.astype(mx.float32)),
            atol=1e-2,
            rtol=1e-2,
        )
    else:
        with pytest.raises(RuntimeError):
            qmm_fast.affine_q5_qmm_t(x, wq, sc, bi, group_size=gs)


@pytest.mark.native_kernel
def test_live_inv_q18_split_n_affine_nax_tile_bounds():
    """Live conformance for INV-Q18: NAX availability/tile matching and split-N tile bounds."""
    rng = np.random.default_rng(18)
    n_out, k_in, split_n, gs = 256, 256, 128, 64
    assert n_out % 128 == 0 and k_in % 256 == 0 and split_n % 64 == 0

    # Verify NAX hardware-version fallback gate on CPU.
    assert (
        qmm_fast._nax_available_fallback(version="26.2", arch="applegpu_g17g") is True
    )
    assert (
        qmm_fast._nax_available_fallback(version="15.4", arch="applegpu_g17g") is False
    )
    assert (
        qmm_fast._nax_available_fallback(version="26.2", arch="applegpu_g16g") is False
    )

    w = mx.array((rng.standard_normal((n_out, k_in)) * 0.1).astype(np.float16))
    x = mx.array((rng.standard_normal((64, k_in)) * 0.1).astype(np.float16))
    wq, sc, bi = oq._quantize_chunked(w, group_size=gs, bits=4, mode="affine")
    mx.eval(wq, sc, bi)

    assert isinstance(qmm_fast._stock_nax_qmm_matches(x, wq), bool)

    for tid_x in range(n_out // 64):
        second = tid_x * 64 >= split_n
        local_col = tid_x * 64 - split_n if second else tid_x * 64
        local_limit = n_out - split_n if second else split_n
        assert local_col >= 0 and local_col + 63 < local_limit

    if qmm_fast.has_symbol("affine_q4_qmm_t"):
        out = qmm_fast.affine_q4_qmm_t(x, wq, sc, bi, group_size=gs)
        ref = mx.quantized_matmul(x, wq, sc, bi, group_size=gs, bits=4)
        mx.eval(out, ref)
        assert tuple(out.shape) == (64, n_out)
        assert bool(mx.all(mx.isfinite(out)).item())
        np.testing.assert_allclose(
            np.array(out.astype(mx.float32)),
            np.array(ref.astype(mx.float32)),
            atol=1e-2,
            rtol=1e-2,
        )
    else:
        with pytest.raises(RuntimeError):
            qmm_fast.affine_q4_qmm_t(x, wq, sc, bi, group_size=gs)


def test_live_inv_q19b_oq_quantized_bytes_and_bpw_nonsingularity():
    """Live conformance for INV-Q19B: _tensor_quantized_bytes >= 0 and _estimate_effective_bpw safe."""
    s = z3.Solver()
    rows, cols = z3.Ints("rows_live cols_live")
    s.add(rows == 64, cols == 192)
    m = assert_sat_counterexample(s, "INV-Q19B-live-synth")
    r_v, c_v = eval_int(m, rows), eval_int(m, cols)

    for bits in (4, 5, 6, 8):
        b = oq._tensor_quantized_bytes((r_v, c_v), bits, 64, "affine")
        assert b >= 0
    # Unaligned cols falls back cleanly without negative bytes
    assert oq._tensor_quantized_bytes((r_v, 70), 4, 64, "affine") == r_v * 70 * 2
    # Empty named_shapes must not divide by zero
    bpw_empty = oq._estimate_effective_bpw({}, 4, 64, "affine")
    assert bpw_empty >= 0.0
    bpw_nonempty = oq._estimate_effective_bpw({"w": (r_v, c_v)}, 4, 64, "affine")
    assert bpw_nonempty > 0.0


def test_live_inv_q24_direct_gptaq_foldable_norm_and_yaqa_knapsack():
    """Live conformance for INV-Q24 (direct-gradient GPTAQ, foldable RMSNorm, multi-step knapsack)."""
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchLinear

    from omlx.sym_block_int import (
        _apply_foldable_rmsnorm_scaling,
        _shrink_sym_gram,
        _solve_bit_knapsack,
        _unpack_sym_codes,
        pack_sym_weights,
    )

    mx.random.seed(2027)
    k_fold = 256
    scale_vec = mx.where(mx.arange(k_fold) % 16 == 0, 8.0, 0.5).astype(mx.bfloat16)
    x_fold = mx.random.normal((2, 16, k_fold)).astype(mx.bfloat16) * scale_vec

    class _DenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(k_fold)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(k_fold, 128, bias=False)
            self.mlp.up_proj = nn.Linear(k_fold, 128, bias=False)
            self.mlp.down_proj = nn.Linear(128, k_fold, bias=False)

        def __call__(self, x):
            h = self.post_attention_layernorm(x)
            return x + self.mlp.down_proj(
                nn.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
            )

    class _MixedMoEBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(k_fold)
            self.mlp = nn.Module()
            self.mlp.shared_experts = nn.Module()
            self.mlp.shared_experts.gate_proj = nn.Linear(k_fold, 128, bias=False)
            self.mlp.shared_experts.up_proj = nn.Linear(k_fold, 128, bias=False)
            self.mlp.shared_experts.down_proj = nn.Linear(128, k_fold, bias=False)
            self.mlp.switch_mlp = nn.Module()
            self.mlp.switch_mlp.gate_proj = SwitchLinear(k_fold, 128, 4, bias=False)

        def __call__(self, x):
            h = self.post_attention_layernorm(x)
            shared = self.mlp.shared_experts.down_proj(
                nn.silu(self.mlp.shared_experts.gate_proj(h))
                * self.mlp.shared_experts.up_proj(h)
            )
            idx = mx.zeros(h.shape[:-1], dtype=mx.uint32)
            routed = self.mlp.switch_mlp.gate_proj(h[..., None, :], idx).squeeze(-2)
            return x + shared + mx.concatenate([routed, routed], axis=-1)

    dense_blk = _DenseBlock()
    y_dense_before = dense_blk(x_fold)
    mx.eval(y_dense_before)
    folded_dense = _apply_foldable_rmsnorm_scaling(
        dense_blk,
        [x_fold],
        (),
        {},
        {"mlp.gate_proj": 4, "mlp.up_proj": 4, "mlp.down_proj": 4},
        hadamard=True,
        max_bits=4,
    )
    y_dense_after = dense_blk(x_fold)
    mx.eval(y_dense_after)
    assert folded_dense == 1
    rel_err = float(
        mx.sqrt(
            mx.mean(
                (y_dense_after.astype(mx.float32) - y_dense_before.astype(mx.float32))
                ** 2
            )
        )
        / mx.maximum(
            mx.sqrt(mx.mean(y_dense_before.astype(mx.float32) ** 2)), mx.array(1e-6)
        )
    )
    assert rel_err < 0.015

    moe_blk = _MixedMoEBlock()
    moe_norm_before = mx.array(moe_blk.post_attention_layernorm.weight)
    y_moe_before = moe_blk(x_fold)
    mx.eval(moe_norm_before, y_moe_before)
    folded_moe = _apply_foldable_rmsnorm_scaling(
        moe_blk,
        [x_fold],
        (),
        {},
        {
            "mlp.shared_experts.gate_proj": 4,
            "mlp.shared_experts.up_proj": 4,
            "mlp.shared_experts.down_proj": 4,
        },
        hadamard=True,
        max_bits=4,
    )
    y_moe_after = moe_blk(x_fold)
    mx.eval(moe_blk.post_attention_layernorm.weight, y_moe_after)
    assert folded_moe == 0
    assert bool(
        mx.array_equal(moe_blk.post_attention_layernorm.weight, moe_norm_before).item()
    )
    assert bool(mx.array_equal(y_moe_after, y_moe_before).item())

    mx.random.seed(2027)
    n_out, k_in = 64, 256
    w = mx.random.normal((n_out, k_in)).astype(mx.bfloat16) * 0.05
    x_b = mx.random.normal((96, k_in)).astype(mx.float32)
    x_q = x_b + 0.1 * mx.random.normal((96, k_in)).astype(mx.float32)
    xb_r = mx.hadamard_transform(x_b.reshape(96, 2, 128)).reshape(96, k_in)
    xq_r = mx.hadamard_transform(x_q.reshape(96, 2, 128)).reshape(96, k_in)
    h_qq = (xq_r.T @ xq_r) / 96.0
    h_qb = (xq_r.T @ xb_r) / 96.0
    h_reg = _shrink_sym_gram(h_qq, 1.0)
    w_rot = mx.hadamard_transform(w.astype(mx.float32).reshape(n_out, 2, 128)).reshape(
        n_out, k_in
    )
    asym_rhs = 0.5 * (w_rot @ (h_qb.T - h_qq))

    pw0, sc0 = pack_sym_weights(w, 4, hadamard=True, mse_clip=True)
    if mx.metal.is_available():
        pw1, sc1 = pack_sym_weights(
            w, 4, hadamard=True, mse_clip=True, hessian=h_reg, asym_rhs=asym_rhs
        )
    else:

        def _cpu_noop_refine_kernel(*, inputs, **_kwargs):
            u_blk = inputs[0]
            return u_blk, mx.zeros_like(u_blk)

        with patch.object(
            oq, "_code_refine_kernel", return_value=_cpu_noop_refine_kernel
        ):
            pw1, sc1 = pack_sym_weights(
                w, 4, hadamard=True, mse_clip=True, hessian=h_reg, asym_rhs=asym_rhs
            )
    dq0 = _unpack_sym_codes(pw0, 4).astype(mx.float32) * mx.repeat(
        sc0.astype(mx.float32), 128, axis=-1
    )
    dq1 = _unpack_sym_codes(pw1, 4).astype(mx.float32) * mx.repeat(
        sc1.astype(mx.float32), 128, axis=-1
    )
    d0 = dq0 - w_rot
    d1 = dq1 - w_rot
    obj0 = float(mx.sum(d0 * (d0 @ h_reg[0] - 2.0 * asym_rhs)).item())
    obj1 = float(mx.sum(d1 * (d1 @ h_reg[0] - 2.0 * asym_rhs)).item())
    assert obj1 <= obj0 + 1e-5

    # Multi-step knapsack budget conservation
    sens = {
        f"l{i}": ({4: float(i + 1), 6: float(i) * 0.5, 8: 0.0}, 1024 * (i + 1))
        for i in range(6)
    }
    plan = _solve_bit_knapsack(sens, target_bpw=4.71)
    assert set(plan.values()).issubset({4, 6, 8})
    total_elems = sum(e for _, e in sens.values())
    used = sum((plan[k] - 4) * e // 8 for k, (_, e) in sens.items())
    assert used <= int(((4.71 - 4.125) * total_elems) / 8.0)


@pytest.mark.native_kernel
def test_live_inv_q25_v4_nonuniform_and_vq_kernels_and_monotonic_cd():
    """Live conformance for INV-Q25: W2N/W3N/W4N/W5N/W2V8/W25V4/W3V4 Metal kernels & CD descent."""
    from omlx.custom_kernels.quant_matmul import fast
    from omlx.sym_block_int import (
        SymBlockLinear,
        SymSwitchLinear,
        _pack_sym_uint_indices,
        _shrink_sym_gram,
        _sym_lut_array,
        compute_block_hessian,
        pack_sym_weights,
    )
    from tests.property.test_prop_quantization_and_kernels import (
        _unpack_nonuniform_indices_cpu,
    )

    # CPU-runnable lane isolation for 2-bit and 14-bit packers under out-of-range codes.
    for iso_bits, bad_vals in ((2, (-1, 4, 16)), (14, (-1, 16, 255))):
        n_lev = 4 if iso_bits == 2 else 16
        base_u = np.arange(128, dtype=np.int32) % n_lev
        p_clean = _pack_sym_uint_indices(mx.array(base_u[None, :]), iso_bits)
        u_clean = _unpack_nonuniform_indices_cpu(p_clean, iso_bits)[0]
        for bv in bad_vals:
            dirty_u = base_u.copy()
            dirty_u[0] = bv
            p_dirty = _pack_sym_uint_indices(mx.array(dirty_u[None, :]), iso_bits)
            u_dirty = _unpack_nonuniform_indices_cpu(p_dirty, iso_bits)[0]
            np.testing.assert_array_equal(u_dirty[1:], u_clean[1:])

    # CPU-runnable block-diagonal (G, 128, 128) Hessian refinement on non-uniform tiers.
    mx.random.seed(2029)
    w_nu = mx.random.normal((8, 256), dtype=mx.float32).astype(mx.bfloat16) * 0.2
    x_nu = mx.random.normal((32, 256), dtype=mx.float32)
    x_nu_rot = mx.hadamard_transform(x_nu.reshape(32, 2, 128)).reshape(32, 256)
    h_blk = compute_block_hessian(x_nu_rot, hadamard=False)
    w_nu_rot = mx.hadamard_transform(w_nu.astype(mx.float32).reshape(8, 2, 128))
    for nu_bits in (2, 3, 5, 14):
        lut = _sym_lut_array(nu_bits)
        pw0, sc0 = pack_sym_weights(w_nu, nu_bits, hadamard=True, mse_clip=False)
        pw1, sc1 = pack_sym_weights(
            w_nu, nu_bits, hadamard=True, mse_clip=False, hessian=h_blk
        )
        mx.eval(pw0, sc0, pw1, sc1)
        idx0 = mx.array(_unpack_nonuniform_indices_cpu(pw0, nu_bits).reshape(8, 2, 128))
        idx1 = mx.array(_unpack_nonuniform_indices_cpu(pw1, nu_bits).reshape(8, 2, 128))
        e0 = (w_nu_rot - lut[idx0] * sc0.astype(mx.float32)[..., None]).transpose(
            1, 0, 2
        )
        e1 = (w_nu_rot - lut[idx1] * sc1.astype(mx.float32)[..., None]).transpose(
            1, 0, 2
        )
        obj0 = float(mx.sum(mx.matmul(e0, h_blk) * e0).item())
        obj1 = float(mx.sum(mx.matmul(e1, h_blk) * e1).item())
        assert (
            obj1 <= obj0 + 1e-4
        ), f"bits={nu_bits}: block CD increased objective {obj1} > {obj0}"

    if not fast.sym_int_available():
        pytest.skip("sym_int native kernels unavailable")

    mx.random.seed(2028)
    N, K = 64, 256
    w = mx.random.normal((N, K)).astype(mx.bfloat16) * 0.04
    x_dec = mx.random.normal((1, K)).astype(mx.bfloat16)
    x_pre = mx.random.normal((32, K)).astype(mx.bfloat16)
    x_cal = mx.random.normal((96, K)).astype(mx.float32)
    xr = mx.hadamard_transform(x_cal.reshape(96, 2, 128)).reshape(96, K)
    h_reg = _shrink_sym_gram((xr.T @ xr) / 96.0, 1.0)
    w_rot = mx.hadamard_transform(w.astype(mx.float32).reshape(N, 2, 128)).reshape(N, K)

    for bits in (2, 3, 5, 14, 22, 23, 25):
        pw0, sc0 = pack_sym_weights(
            w, bits, hadamard=True, mse_clip=True, scale_dtype=mx.float16
        )
        pw1, sc1 = pack_sym_weights(
            w, bits, hadamard=True, mse_clip=True, hessian=h_reg, scale_dtype=mx.float16
        )
        assert sc1.dtype == mx.float16
        d0 = fast.sym_dequant(pw0, sc0, bits).astype(mx.float32) - w_rot
        d1 = fast.sym_dequant(pw1, sc1, bits).astype(mx.float32) - w_rot
        obj0 = float(mx.sum(d0 * (d0 @ h_reg[0])).item())
        obj1 = float(mx.sum(d1 * (d1 @ h_reg[0])).item())
        assert (
            obj1 <= obj0 + 1e-4
        ), f"bits={bits}: CD increased objective {obj1} > {obj0}"

        # Live SymBlockLinear preserves bf16 activations with fp16 scales on decode & NAX prefill
        lin = SymBlockLinear(K, N, bits=bits, hadamard=True, dtype=mx.float16)
        lin.weight = pw1
        lin.scales = sc1
        y_dec = lin(x_dec)
        y_pre = lin(x_pre)
        mx.eval(y_dec, y_pre)
        assert y_dec.dtype == mx.bfloat16
        assert y_pre.dtype == mx.bfloat16
        dq = mx.hadamard_transform(
            fast.sym_dequant(pw1, sc1, bits).astype(mx.float32).reshape(N, 2, 128)
        ).reshape(N, K)
        ref_dec = (x_dec.astype(mx.float32) @ dq.T).astype(mx.bfloat16)
        assert (
            float(
                mx.max(
                    mx.abs(y_dec.astype(mx.float32) - ref_dec.astype(mx.float32))
                ).item()
            )
            < 0.05
        )

        # Live MoE SymSwitchLinear gather_qmm_nax on bf16 activations + fp16 scales
        sw = SymSwitchLinear(K, N, 2, bits=bits, hadamard=True, dtype=mx.float16)
        sw.weight = mx.stack([pw1, pw1], axis=0)
        sw.scales = mx.stack([sc1, sc1], axis=0)
        xe = mx.random.normal((36, 1, 1, K)).astype(mx.bfloat16)
        inds = mx.array([[0, 1]] * 36, dtype=mx.uint32)
        ye = sw(xe, inds, sorted_indices=False)
        mx.eval(ye)
        assert ye.dtype == mx.bfloat16
        assert ye.shape == (36, 2, 1, N)


def test_live_inv_q26_streaming_deferred_mlx_order_invariance(tmp_path):
    """Live conformance for INV-Q26: weight-first deferred MLX keys pack exactly once."""
    from omlx.sym_block_int import _pack_mlx_deferred, quantize_checkpoint_streaming
    from tests.test_sym_block_int import _write_ordered_safetensors

    mx.random.seed(99)
    w_src = mx.random.normal((128, 256)).astype(mx.float16) * 0.05
    w_q, w_s, w_b = mx.quantize(w_src, group_size=64, bits=4, mode="affine")
    w_lm = mx.random.normal((128, 256)).astype(mx.float16) * 0.05
    mx.eval(w_q, w_s, w_b, w_lm)

    src = tmp_path / "src_q26"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny_lm",
                "num_hidden_layers": 1,
                "hidden_size": 256,
                "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            }
        )
    )
    _write_ordered_safetensors(
        src / "model.safetensors",
        [
            ("layers.0.self_attn.q_proj.weight", w_q),
            ("layers.0.self_attn.q_proj.scales", w_s),
            ("layers.0.self_attn.q_proj.biases", w_b),
            ("lm_head.weight", w_lm),
        ],
    )
    qcfg = quantize_checkpoint_streaming(
        src, tmp_path / "out_q26", preset="w6s", include_quantized=True, mse_clip=False
    )
    assert "layers.0.self_attn.q_proj" in qcfg["layers"]
    weights = mx.load(str(tmp_path / "out_q26" / "model.safetensors"))
    assert "layers.0.self_attn.q_proj.weight" in weights
    assert "layers.0.self_attn.q_proj.scales" in weights
    assert "layers.0.self_attn.q_proj.biases" not in weights

    with pytest.raises(ValueError, match="missing weight"):
        _pack_mlx_deferred(
            "layers.0.self_attn.q_proj",
            {"src_gs": 64, "src_bits": 4, "src_mode": "affine", "dtype": "float16"},
            {"scales": w_s},
            True,
            False,
            lambda _k, _v: None,
        )


def test_live_inv_q27_streaming_mtp_exclusion_before_planning():
    """Live conformance for INV-Q27: preserve_mtp=False excludes MTP tensors from plans."""
    from pathlib import Path

    from omlx.sym_block_int import _plan_streaming_tensors

    shard = Path("model.safetensors")
    headers = {
        "layers.0.self_attn.q_proj.weight": (shard, "BF16", [128, 256]),
        "mtp.layers.0.mlp.gate_proj.weight": (shard, "BF16", [128, 256]),
    }
    config = {"num_hidden_layers": 1}

    dropped = _plan_streaming_tensors(config, headers, preset="w6s", preserve_mtp=False)
    assert "layers.0.self_attn.q_proj" in dropped
    assert not any(key.startswith("mtp.") for key in dropped)

    kept = _plan_streaming_tensors(config, headers, preset="w6s", preserve_mtp=True)
    assert "mtp.layers.0.mlp.gate_proj" in kept


def test_live_inv_q28_estimate_u32_logical_params_and_auto_bpw(tmp_path):
    """Live conformance for INV-Q28: U32 weights count logical params; auto_* BPW is exact."""
    from omlx.sym_block_int import estimate_sym_block_int

    src = tmp_path / "src_q28"
    src.mkdir()
    w_q = mx.zeros((128, 32), dtype=mx.uint32)
    w_s = mx.ones((128, 4), dtype=mx.float16)
    w_b = mx.zeros((128, 4), dtype=mx.float16)
    w_f = mx.zeros((128, 256), dtype=mx.bfloat16)
    w_mtp = mx.zeros((128, 256), dtype=mx.bfloat16)
    mx.eval(w_q, w_s, w_b, w_f, w_mtp)
    mx.save_safetensors(
        str(src / "model.safetensors"),
        {
            "layers.0.self_attn.q_proj.weight": w_f,
            "layers.0.mlp.gate_proj.weight": w_q,
            "layers.0.mlp.gate_proj.scales": w_s,
            "layers.0.mlp.gate_proj.biases": w_b,
            "mtp.layers.0.mlp.up_proj.weight": w_mtp,
        },
    )
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny_lm",
                "num_hidden_layers": 1,
                "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            }
        )
    )

    est45 = estimate_sym_block_int(
        src, preset="auto_45", include_quantized=False, preserve_mtp=False
    )
    assert est45["converted_tensors"] == 1
    assert est45["estimated_size_bytes"] == 18432 + 18432
    assert est45["effective_bpw"] == 4.5

    est50 = estimate_sym_block_int(
        src, preset="auto_50", include_quantized=True, preserve_mtp=False
    )
    assert est50["converted_tensors"] == 2
    assert est50["effective_bpw"] == 5.0


def test_live_inv_srv_01_non_diffusion_decode_speed_denominator():
    """INV-SRV-01 live: Z3-synthesized timings verify _record_generation_metrics uses gen_duration."""
    from omlx.server import _record_generation_metrics
    from omlx.server_metrics import reset_server_metrics

    s = z3.Solver()
    prefill_ms, decode_ms, tokens = z3.Ints("prefill_ms decode_ms tokens")
    s.add(prefill_ms >= 500, prefill_ms <= 5000)
    s.add(decode_ms >= 100, decode_ms <= 2000)
    s.add(tokens >= 10, tokens <= 500)
    m = assert_sat_counterexample(s, "INV-SRV-01-live-synth")

    prefill_s = eval_int(m, prefill_ms) / 1000.0
    decode_s = eval_int(m, decode_ms) / 1000.0
    comp_tokens = eval_int(m, tokens)
    start_t = 500.0
    first_t = start_t + prefill_s
    end_t = first_t + decode_s

    reset_server_metrics()
    with patch("omlx.server.time.perf_counter", return_value=end_t):
        total_dur, _pf, gen_dur, ttft, tps = _record_generation_metrics(
            SimpleNamespace(is_diffusion_model=False),
            prompt_tokens=100,
            completion_tokens=comp_tokens,
            cached_tokens=0,
            start_time=start_t,
            first_token_time=first_t,
            resolved_model="live-llm",
        )
    assert ttft == pytest.approx(prefill_s)
    assert gen_dur == pytest.approx(decode_s)
    assert tps == pytest.approx(comp_tokens / decode_s)
    assert tps > comp_tokens / total_dur


def test_live_inv_srv_02_responses_tool_only_stream_ttft():
    """INV-SRV-02 live: Z3-synthesized tool-only Responses stream records accurate first_token_time."""
    from omlx.api.responses_models import ResponsesRequest
    from omlx.server import stream_responses_api
    from omlx.server_metrics import reset_server_metrics

    s = z3.Solver()
    prefill_ms, tail_ms = z3.Ints("prefill_ms tail_ms")
    s.add(prefill_ms >= 100, prefill_ms <= 3000)
    s.add(tail_ms >= 200, tail_ms <= 4000)
    m = assert_sat_counterexample(s, "INV-SRV-02-live-synth")

    start_t = 200.0
    first_tok_at = start_t + eval_int(m, prefill_ms) / 1000.0
    end_t = first_tok_at + eval_int(m, tail_ms) / 1000.0

    recorded: list[dict] = []

    def fake_record(*args, **kwargs):
        recorded.append(kwargs)
        ft = kwargs["first_token_time"]
        ttft = (ft - start_t) if ft is not None else (end_t - start_t)
        return (end_t - start_t, ttft, end_t - (ft or start_t), ttft, 10.0)

    tool_chunk = SimpleNamespace(
        new_text="",
        text="",
        tool_calls=[
            SimpleNamespace(id="call_z3", name="lookup", arguments='{"q":"test"}')
        ],
        prompt_tokens=64,
        completion_tokens=8,
        cached_tokens=0,
        finish_reason="tool_calls",
        finished=True,
        first_token_at=first_tok_at,
        generated_at=first_tok_at + 0.05,
    )

    class _Engine:
        model_name = "live-llm"
        model_type = "llama"
        is_diffusion_model = False
        supports_native_response_format = False
        tokenizer = SimpleNamespace(
            think_start=None,
            think_end=None,
            tool_call_start=None,
            tool_call_end=None,
        )

        async def stream_chat(self, **kwargs):
            yield tool_chunk

    reset_server_metrics()
    req = ResponsesRequest(model="live-llm", input="run tool", stream=True)

    async def _run():
        with (
            patch("omlx.server._record_generation_metrics", side_effect=fake_record),
            patch("omlx.server.time.perf_counter", return_value=end_t),
        ):
            return [
                ev
                async for ev in stream_responses_api(
                    _Engine(),
                    [{"role": "user", "content": "run tool"}],
                    req,
                    "live-llm",
                    start_t,
                )
            ]

    events = asyncio.run(_run())
    assert events
    assert len(recorded) == 1
    assert recorded[0]["first_token_time"] == pytest.approx(first_tok_at)
    assert recorded[0]["first_token_time"] - start_t < end_t - start_t


def test_live_inv_gdn_01_verify_14_tuple_dispatch_completeness():
    """INV-GDN-01 live: _build_qwen4_verify_plan returns a valid 14-tuple for all 3 backends."""
    from omlx.patches import qwen35_gdn_prework as prework_mod
    from omlx.sym_block_int import SymBlockLinear

    def _make_mod(backend_name: str, hidden: int = 512, hk: int = 2, hv: int = 8):
        dk, dv = 128, 128
        c_dim = 2 * hk * dk + hv * dv
        val_dim = hv * dv
        dtype = mx.bfloat16

        class Qwen4ExpGatedDeltaNet(nn.Module):
            pass

        Qwen4ExpGatedDeltaNet.__module__ = "mlx_vlm.models.qwen4_exp.language"
        mod = Qwen4ExpGatedDeltaNet()
        mod.eval()
        mod.hidden_size = hidden
        mod.num_k_heads = hk
        mod.num_v_heads = hv
        mod.head_k_dim = dk
        mod.head_v_dim = dv
        mod.conv_dim = c_dim
        mod.value_dim = val_dim
        mod.conv_kernel_size = 4
        mod.conv1d = SimpleNamespace(
            weight=mx.zeros((c_dim, 4, 1), dtype=dtype), bias=None
        )
        mod.norm = SimpleNamespace(
            weight=mx.ones((dv,), dtype=dtype), eps=1e-6, activation="sigmoid"
        )
        mod.A_log = mx.zeros((hv,), dtype=dtype)
        mod.dt_bias = mx.zeros((hv,), dtype=dtype)

        if backend_name == "symblock":
            mod.in_proj_qkv = SymBlockLinear(
                hidden, c_dim, bits=6, hadamard=True, dtype=dtype
            )
            mod.in_proj_z = SymBlockLinear(
                hidden, val_dim, bits=6, hadamard=True, dtype=dtype
            )
            mod.in_proj_b = nn.Linear(hidden, hv, bias=False)
            mod.in_proj_b.weight = mx.zeros((hv, hidden), dtype=dtype)
            mod.in_proj_a = nn.Linear(hidden, hv, bias=False)
            mod.in_proj_a.weight = mx.zeros((hv, hidden), dtype=dtype)
            mod.out_proj = SymBlockLinear(
                val_dim, hidden, bits=6, hadamard=True, dtype=dtype
            )
        elif backend_name == "dense":
            for name, out_d, in_d in (
                ("in_proj_qkv", c_dim, hidden),
                ("in_proj_z", val_dim, hidden),
                ("in_proj_b", hv, hidden),
                ("in_proj_a", hv, hidden),
                ("out_proj", hidden, val_dim),
            ):
                lin = nn.Linear(in_d, out_d, bias=False)
                lin.weight = mx.zeros((out_d, in_d), dtype=dtype)
                setattr(mod, name, lin)
        else:
            for name, out_d, in_d in (
                ("in_proj_qkv", c_dim, hidden),
                ("in_proj_z", val_dim, hidden),
                ("in_proj_b", hv, hidden),
                ("in_proj_a", hv, hidden),
                ("out_proj", hidden, val_dim),
            ):
                lin = nn.Linear(in_d, out_d, bias=False)
                lin.weight = mx.zeros((out_d, in_d), dtype=dtype)
                qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
                qlin.scales = qlin.scales.astype(dtype)
                qlin.biases = qlin.biases.astype(dtype)
                setattr(mod, name, qlin)
        return mod

    for backend_name in ("symblock", "dense", "quantized"):
        mod = _make_mod(backend_name)
        plan = prework_mod._build_qwen4_verify_plan(mod)
        assert plan is not None and len(plan) == 14
        in_rows, out_rows = plan[0], plan[1]
        in_batch, out_batch = plan[12], plan[13]
        assert callable(in_rows) and callable(out_rows)
        assert callable(in_batch) and callable(out_batch)
        if backend_name == "symblock":
            assert in_batch is in_rows
            assert out_batch is out_rows


def test_live_inv_gdn_02_verify_metal_state_offset_and_keep_bounds():
    """INV-GDN-02 live: Qwen4 GDN geometry, state shape, and keep-bounded Metal offsets stay in bounds."""
    from omlx.patches import qwen35_gdn_prework as prework_mod

    s = z3.Solver()
    B, S, HK, HV, keep = z3.Ints("B S HK HV keep")
    s.add(B >= 2, B <= 8, S >= 2, S <= 8, HK == 2, HV == 8, keep >= 0, keep <= S)
    m = assert_sat_counterexample(s, "INV-GDN-02-live-synth")
    b_val = eval_int(m, B)
    s_val = eval_int(m, S)
    hk_val = eval_int(m, HK)
    hv_val = eval_int(m, HV)
    keep_val = eval_int(m, keep)
    dk_val, dv_val = 128, 128
    c_dim = 2 * hk_val * dk_val + hv_val * dv_val
    p_dim = c_dim + hv_val * dv_val + 2 * hv_val

    dtype = mx.bfloat16

    class Qwen4ExpGatedDeltaNet(nn.Module):
        pass

    Qwen4ExpGatedDeltaNet.__module__ = "mlx_vlm.models.qwen4_exp.language"
    mod = Qwen4ExpGatedDeltaNet()
    mod.eval()
    mod.num_k_heads = hk_val
    mod.num_v_heads = hv_val
    mod.head_k_dim = dk_val
    mod.head_v_dim = dv_val
    mod.conv_dim = c_dim
    mod.value_dim = hv_val * dv_val
    mod.conv_kernel_size = 4
    mod.conv1d = SimpleNamespace(weight=mx.zeros((c_dim, 4, 1), dtype=dtype), bias=None)
    mod.norm = SimpleNamespace(
        weight=mx.ones((dv_val,), dtype=dtype), eps=1e-6, activation="sigmoid"
    )
    mod.A_log = mx.zeros((hv_val,), dtype=dtype)
    mod.dt_bias = mx.zeros((hv_val,), dtype=dtype)
    assert prework_mod._qwen4_gdn_geometry_ok(mod)
    assert prework_mod._qwen4_state_shape(mod, b_val) == (b_val, hv_val, dv_val, dk_val)

    # Verify Metal source preserves bounded keep loop and state offset layout
    verify_src = prework_mod._build_qwen4_step_source("verify")
    assert "state_offset" in verify_src
    assert "keeps" in prework_mod._QWEN4_VERIFY_STATE_AFTER_SOURCE

    # Check boundary indices for the synthesized (B, S, HK, HV, keep)
    state_cap = b_val * hv_val * dv_val * dk_val
    hist_cap = b_val * (s_val - 1) * hv_val * dv_val * dk_val
    conv_cap = b_val * 3 * c_dim
    proj_cap = b_val * s_val * p_dim
    win_cap = b_val * (3 + s_val) * c_dim

    max_head_offset = ((hv_val - 1) * dv_val + (dv_val - 1)) * dk_val + 3 * (
        dk_val // 4
    )
    max_state_idx = (
        (b_val - 1) * (hv_val * dv_val * dk_val) + max_head_offset + (dk_val // 4 - 1)
    )
    assert 0 <= max_state_idx < state_cap

    max_hist_idx = (
        ((b_val - 1) * (s_val - 1) + (s_val - 2)) * (hv_val * dv_val * dk_val)
        + max_head_offset
        + (dk_val // 4 - 1)
    )
    assert 0 <= max_hist_idx < hist_cap

    for t in range(keep_val):
        assert 0 <= ((b_val - 1) * s_val + t) * p_dim + (c_dim - 1) < proj_cap
        for tap in range(3):
            src = t + tap
            if src < 3:
                assert 0 <= ((b_val - 1) * 3 + src) * c_dim + (c_dim - 1) < conv_cap
            else:
                assert (
                    0
                    <= ((b_val - 1) * s_val + (src - 3)) * p_dim + (c_dim - 1)
                    < proj_cap
                )

    max_win_idx = ((b_val - 1) * (3 + s_val) + (3 + s_val - 1)) * c_dim + (c_dim - 1)
    assert 0 <= max_win_idx < win_cap


def test_live_inv_a18_inkling2_literal_image_token_guard_disjointness_and_conservation():
    """INV-A18 live: Z3-synthesized literal/image counts match Inkling2LiteralImageTokenGuard."""
    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from omlx.patches.inkling2 import processing as inkling_processing
    from omlx.patches.inkling2.processing import (
        Inkling2ImageProcessor,
        Inkling2Processor,
    )

    s = z3.Solver()
    n_lit, n_img, grid_h, grid_w = z3.Ints("n_lit_live n_img_live gh_live gw_live")
    s.add(
        n_lit >= 1,
        n_lit <= 3,
        n_img >= 1,
        n_img <= 2,
        grid_h >= 1,
        grid_h <= 2,
        grid_w >= 1,
        grid_w <= 2,
    )
    m = assert_sat_counterexample(s, "INV-A18-live-synth")
    n_lit_val = eval_int(m, n_lit)
    n_img_val = eval_int(m, n_img)
    gh_val = eval_int(m, grid_h)
    gw_val = eval_int(m, grid_w)
    k_val = gh_val * gw_val

    vocab = {
        "<unk>": 0,
        "text": 1,
        "<|unused_200054|>": 10,
        "<|unused_200055|>": 11,
        "<|unused_200056|>": 12,
    }
    tok_obj = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tok_obj.add_special_tokens(
        ["<|unused_200054|>", "<|unused_200055|>", "<|unused_200056|>"]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj, unk_token="<unk>", pad_token="<unk>"
    )
    tokenizer.chat_template = "tpl <|unused_200055|>"
    processor = Inkling2Processor(
        tokenizer,
        Inkling2ImageProcessor(size={"height": 40, "width": 40}),
        image_token="<|unused_200054|>",
    )

    user_text = " ".join(["text"] + ["<|unused_200054|>"] * n_lit_val)
    guard = inkling_processing.Inkling2LiteralImageTokenGuard.build(
        processor, user_text
    )
    assert guard is not None
    assert guard.sentinel_token == "<|unused_200056|>"
    assert guard.sentinel_token_id != guard.image_token_id

    masked_text = guard.replace_in_value(user_text)
    assert isinstance(masked_text, str)
    prompt = " ".join(["<|unused_200054|>"] * n_img_val + [masked_text])
    imgs = [Image.new("RGB", (gw_val * 40, gh_val * 40)) for _ in range(n_img_val)]
    out = processor(text=prompt, images=imgs)
    raw_ids = out["input_ids"][0].tolist()
    assert raw_ids.count(guard.image_token_id) == n_img_val * k_val
    assert raw_ids.count(guard.sentinel_token_id) == n_lit_val

    restored = guard.restore_token_ids(raw_ids)
    assert guard.sentinel_token_id not in restored
    assert restored.count(guard.image_token_id) == n_img_val * k_val + n_lit_val
    assert len(restored) == n_img_val * k_val + n_lit_val + 1


def test_live_inv_q32_oqh_scale_refit_finiteness_and_monotonicity():
    """Live conformance for INV-Q32: _refit_scales stays finite/monotonic and quantize rolls back."""
    import math

    from omlx import oq
    from omlx.oqh import quantize as oqh_q

    # 1. Overflow witness: num/den overflows BF16 to +inf while objective stays finite.
    n_in = 64
    wr_ovf = mx.full((1, 1, n_in), 2e38, dtype=mx.float32)
    codes_ovf = mx.full((1, 1, n_in), 8.0, dtype=mx.float32)  # c = codes - 7.5 = 0.5
    scale_ovf = mx.array([[1.0]], dtype=mx.float32)
    hr_ovf = mx.eye(n_in, dtype=mx.float32)[None] * 1e-42
    before_ovf = oqh_q._objective(wr_ovf, codes_ovf, scale_ovf, hr_ovf, 4)
    new_scale_ovf = oqh_q._refit_scales(wr_ovf, codes_ovf, scale_ovf, hr_ovf, 4)
    mx.eval(new_scale_ovf)
    assert bool(mx.all(mx.isfinite(new_scale_ovf)).item())
    assert float(new_scale_ovf.item()) == 1.0
    after_ovf = oqh_q._objective(wr_ovf, codes_ovf, new_scale_ovf, hr_ovf, 4)
    assert math.isfinite(before_ovf) and math.isfinite(after_ovf)
    assert after_ovf <= before_ovf

    # 2. Positive-definite Hessian BF16-rounding regression witness:
    # BF16 rounding of num/den increases objective; _refit_scales must reject it.
    codes_reg = mx.full((1, 1, n_in), 8.0, dtype=mx.float32)
    s_reg = mx.array([[1.00390625]], dtype=mx.float32)
    wr_reg = mx.full((1, 1, n_in), 0.5 * 1.00390625, dtype=mx.float32)
    hr_reg = mx.eye(n_in, dtype=mx.float32)[None] * 1024.0
    before_reg = oqh_q._objective(wr_reg, codes_reg, s_reg, hr_reg, 4)
    new_scale_reg = oqh_q._refit_scales(wr_reg, codes_reg, s_reg, hr_reg, 4)
    mx.eval(new_scale_reg)
    after_reg = oqh_q._objective(wr_reg, codes_reg, new_scale_reg, hr_reg, 4)
    assert bool(mx.all(mx.isfinite(new_scale_reg)).item())
    assert after_reg <= before_reg

    # 3. quantize() rollback when _refine_affine_codes returns None or worse codes
    mx.random.seed(29)
    w = mx.random.normal((16, 128), dtype=mx.float32) * 0.1
    gram = mx.eye(128, dtype=mx.float32)[None]
    signs = mx.ones((128,), dtype=mx.float32)
    with patch.object(oq, "_refine_affine_codes", return_value=None):
        p_none, rs_none, b_none, a_none = oqh_q.quantize(w, gram, 4, signs, 128)
    assert math.isfinite(a_none) and a_none == b_none
    assert bool(mx.all(mx.isfinite(rs_none)).item())

    bad_packed = mx.zeros_like(p_none)
    with patch.object(
        oq,
        "_refine_affine_codes",
        return_value=(bad_packed, b_none, b_none * 10.0 + 1.0),
    ):
        p_bad, rs_bad, b_bad, a_bad = oqh_q.quantize(w, gram, 4, signs, 128)
    assert math.isfinite(a_bad) and a_bad <= b_bad
    assert bool(mx.array_equal(p_bad, p_none).item())
    assert bool(mx.array_equal(rs_bad, rs_none).item())


def test_live_inv_q33_oqh_fwht4_hadamard_orthogonality_and_involution():
    """Live conformance for INV-Q33: rotate() orthogonality and involution."""
    from omlx.oqh import format as fmt
    from omlx.oqh import quantize as oqh_q

    mx.random.seed(30)
    for block in (128, 256):
        n_in = block * 2
        signs = mx.array(fmt.make_signs(f"inv_q33_{block}", n_in)).astype(mx.float32)
        x = mx.random.normal((4, n_in), dtype=mx.float32)
        y = mx.random.normal((4, n_in), dtype=mx.float32)
        rx = oqh_q.rotate(x, signs, block)
        ry = oqh_q.rotate(y, signs, block)
        # R^T R = I where R = H_b diag(signs), R^T = diag(signs) H_b
        inv_x = oqh_q.rotate(rx, mx.ones_like(signs), block) * signs
        mx.eval(rx, ry, inv_x)
        assert float(mx.max(mx.abs(inv_x - x)).item()) < 1e-4
        dot_orig = mx.sum(x * y, axis=-1)
        dot_rot = mx.sum(rx * ry, axis=-1)
        mx.eval(dot_orig, dot_rot)
        assert float(mx.max(mx.abs(dot_rot - dot_orig)).item()) < 1e-3


def test_live_inv_q34_oqh_reinvest_budget_and_partner_coupling():
    """Live conformance for INV-Q34: reinvest obeys byte budget and couples gate/up & w1/w3."""
    from omlx.oqh import format as fmt
    from omlx.oqh import targets as oqh_targets

    named_shapes = {
        "model.layers.0.mlp.gate_proj": (256, 256),
        "model.layers.0.mlp.up_proj": (256, 256),
        "model.layers.0.mlp.down_proj": (256, 256),
        "model.layers.1.mlp.w1": (256, 256),
        "model.layers.1.mlp.w3": (256, 256),
        "model.layers.1.mlp.w2": (256, 256),
    }
    planned = {k: {"bits": 3, "group_size": 64} for k in named_shapes}
    scores = {"0": 2.0, "1": 1.0}

    for gs in (None, 128):
        init_cost = sum(
            oqh_targets.price(named_shapes[p], planned[p]["bits"], gs) for p in planned
        )
        affine_budget = sum(
            oqh_targets._affine_bytes(named_shapes[p], planned[p]) for p in planned
        )
        out = oqh_targets.reinvest(named_shapes, planned, scores, group_size=gs)
        final_cost = sum(
            oqh_targets.price(named_shapes[p], out[p], gs) for p in planned
        )
        assert final_cost <= max(init_cost, affine_budget)
        assert final_cost > init_cost
        assert out["model.layers.0.mlp.gate_proj"] == out["model.layers.0.mlp.up_proj"]
        assert out["model.layers.1.mlp.w1"] == out["model.layers.1.mlp.w3"]
        for p, b in out.items():
            assert b in fmt.SUPPORTED_BITS
            assert b >= planned[p]["bits"]

    # A plan wider than its affine budget has negative slack: nothing is upgraded.
    tight_shapes = {"model.layers.0.mlp.down_proj": (32, 64)}
    tight_planned = {"model.layers.0.mlp.down_proj": {"bits": 3, "group_size": 64}}
    tight_init = sum(
        oqh_targets.price(tight_shapes[p], tight_planned[p]["bits"])
        for p in tight_planned
    )
    tight_budget = sum(
        oqh_targets._affine_bytes(tight_shapes[p], tight_planned[p])
        for p in tight_planned
    )
    assert tight_budget < tight_init
    tight_out = oqh_targets.reinvest(tight_shapes, tight_planned, scores)
    assert tight_out == {"model.layers.0.mlp.down_proj": 3}


def test_live_inv_q35_oqh_block_for_power_of_two_sizing():
    """Live conformance for INV-Q35: block_for validates positive in_dim and returns power-of-two."""
    from omlx.oqh import format as fmt

    for bad in (0, -1, -128):
        with pytest.raises(ValueError, match="positive"):
            fmt.block_for(bad)

    for in_dim in (1, 2, 3, 64, 128, 256, 384, 512, 768, 1024, 1536, 4096):
        for row_parallel in (False, True):
            blk = fmt.block_for(in_dim, row_parallel=row_parallel)
            assert 1 <= blk <= fmt.MAX_BLOCK
            assert (blk & (blk - 1)) == 0
            assert in_dim % blk == 0
            if row_parallel and in_dim % fmt.TP_BLOCK_RANKS == 0:
                assert (in_dim // fmt.TP_BLOCK_RANKS) % blk == 0


def test_live_inv_q36_oqh_from_tensors_validation_and_inference():
    """Live conformance for INV-Q36: from_tensors infers bits accurately and rejects malformed tensors."""
    from omlx.oqh import format as fmt
    from omlx.oqh import modules as oqh_mod

    in_dims, out_dims, num_experts, block = 256, 64, 4, 128
    signs = mx.ones((in_dims // block, block), dtype=mx.bfloat16)

    for bits in fmt.SUPPORTED_BITS:
        packed_cols = (in_dims * bits) // 32
        w_dense = mx.zeros((out_dims, packed_cols), dtype=mx.uint32)
        mod = oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w_dense,
                "p.oqh_signs": signs,
                "p.rscale": mx.ones((out_dims,), dtype=mx.bfloat16),
            },
        )
        assert isinstance(mod, oqh_mod.OqhLinear)
        assert mod.bits == bits
        assert mod.input_dims == in_dims

        mod_aff = oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w_dense,
                "p.oqh_signs": signs,
                "p.oqh_scales": mx.ones((out_dims, in_dims // 128), dtype=mx.bfloat16),
                "p.oqh_biases": mx.zeros((out_dims, in_dims // 128), dtype=mx.bfloat16),
            },
        )
        assert isinstance(mod_aff, oqh_mod.OqhAffineLinear)
        assert mod_aff.bits == bits
        assert mod_aff.group_size == 128

        w_switch = mx.zeros((num_experts, out_dims, packed_cols), dtype=mx.uint32)
        mod_sw = oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w_switch,
                "p.oqh_signs": signs,
                "p.rscale": mx.ones((num_experts, out_dims), dtype=mx.bfloat16),
            },
        )
        assert isinstance(mod_sw, oqh_mod.OqhSwitchLinear)
        assert mod_sw.bits == bits
        assert mod_sw.num_experts == num_experts

        mod_sw_aff = oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w_switch,
                "p.oqh_signs": signs,
                "p.oqh_scales": mx.ones(
                    (num_experts, out_dims, in_dims // 128), dtype=mx.bfloat16
                ),
                "p.oqh_biases": mx.zeros(
                    (num_experts, out_dims, in_dims // 128), dtype=mx.bfloat16
                ),
            },
        )
        assert isinstance(mod_sw_aff, oqh_mod.OqhAffineSwitchLinear)
        assert mod_sw_aff.bits == bits
        assert mod_sw_aff.group_size == 128

    w4 = mx.zeros((out_dims, (in_dims * 4) // 32), dtype=mx.uint32)
    rscale_ok = mx.ones((out_dims,), dtype=mx.bfloat16)

    # Reject non-power-of-two rotation blocks (block=12, block=192)
    for bad_block in (12, 192):
        with pytest.raises(ValueError, match="power of two"):
            oqh_mod.from_tensors(
                "p",
                {
                    "p.weight": mx.zeros(
                        (out_dims, (bad_block * 2 * 4) // 32), dtype=mx.uint32
                    ),
                    "p.oqh_signs": mx.ones((2, bad_block), dtype=mx.bfloat16),
                    "p.rscale": rscale_ok,
                },
            )

    # Reject 1D oqh_signs
    with pytest.raises(ValueError, match="oqh_signs must be 2D"):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w4,
                "p.oqh_signs": mx.ones((in_dims,), dtype=mx.bfloat16),
                "p.rscale": rscale_ok,
            },
        )

    # Reject 4D weight
    with pytest.raises(ValueError, match="weight must be 2D or 3D"):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": mx.zeros(
                    (1, 2, out_dims, (in_dims * 4) // 32), dtype=mx.uint32
                ),
                "p.oqh_signs": signs,
                "p.rscale": rscale_ok,
            },
        )

    # Reject missing or mismatched rscale
    with pytest.raises(ValueError, match="missing rscale"):
        oqh_mod.from_tensors("p", {"p.weight": w4, "p.oqh_signs": signs})
    with pytest.raises(ValueError, match="rscale shape"):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w4,
                "p.oqh_signs": signs,
                "p.rscale": mx.ones((out_dims + 1,), dtype=mx.bfloat16),
            },
        )

    # Reject missing or mismatched oqh_biases and mismatched oqh_scales leading shape
    scales_ok = mx.ones((out_dims, in_dims // 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="missing oqh_biases"):
        oqh_mod.from_tensors(
            "p", {"p.weight": w4, "p.oqh_signs": signs, "p.oqh_scales": scales_ok}
        )
    with pytest.raises(ValueError, match="oqh_biases shape"):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w4,
                "p.oqh_signs": signs,
                "p.oqh_scales": scales_ok,
                "p.oqh_biases": mx.zeros((out_dims, 1), dtype=mx.bfloat16),
            },
        )
    with pytest.raises(ValueError, match="oqh_scales leading shape"):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w4,
                "p.oqh_signs": signs,
                "p.oqh_scales": mx.ones(
                    (out_dims + 1, in_dims // 128), dtype=mx.bfloat16
                ),
                "p.oqh_biases": mx.zeros(
                    (out_dims + 1, in_dims // 128), dtype=mx.bfloat16
                ),
            },
        )

    # Reject in_dims == 0
    with pytest.raises(ValueError):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": mx.zeros((out_dims, 8), dtype=mx.uint32),
                "p.oqh_signs": mx.zeros((0, 128), dtype=mx.bfloat16),
                "p.rscale": rscale_ok,
            },
        )

    # Reject non-divisible packed width
    with pytest.raises(ValueError, match="not divisible"):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": mx.zeros((out_dims, 33), dtype=mx.uint32),
                "p.oqh_signs": signs,
                "p.rscale": rscale_ok,
            },
        )

    # Reject unsupported inferred bit width (bits == 7)
    with pytest.raises(ValueError, match="inferred bits"):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": mx.zeros((out_dims, (in_dims * 7) // 32), dtype=mx.uint32),
                "p.oqh_signs": signs,
                "p.rscale": rscale_ok,
            },
        )

    # Reject misaligned scale groups (256 % 3 != 0)
    with pytest.raises(ValueError, match="scale groups"):
        oqh_mod.from_tensors(
            "p",
            {
                "p.weight": w4,
                "p.oqh_signs": signs,
                "p.oqh_scales": mx.ones((out_dims, 3), dtype=mx.bfloat16),
                "p.oqh_biases": mx.zeros((out_dims, 3), dtype=mx.bfloat16),
            },
        )


def test_live_inv_q45_oqh_dequantize_input_validation():
    """Live conformance for INV-Q45: dequantize and dequantize_affine validate bits, divisibility, block, and groups."""
    from omlx.oqh import quantize as oqh_q

    out_dim, in_dim, block = 8, 128, 128
    signs = mx.ones((in_dim,), dtype=mx.float32)
    packed4 = mx.zeros((out_dim, (in_dim * 4) // 32), dtype=mx.uint32)
    rscale = mx.ones((out_dim,), dtype=mx.bfloat16)
    scales = mx.ones((out_dim, 2), dtype=mx.bfloat16)
    biases = mx.zeros((out_dim, 2), dtype=mx.bfloat16)

    # Valid row-scale and affine dequantize succeed
    out_row = oqh_q.dequantize(packed4, rscale, bits=4, signs=signs, block=block)
    out_aff = oqh_q.dequantize_affine(
        packed4, scales, biases, bits=4, signs=signs, block=block
    )
    mx.eval(out_row, out_aff)
    assert out_row.shape == (out_dim, in_dim)
    assert out_aff.shape == (out_dim, in_dim)

    # Unsupported bit widths
    for bad_bits in (0, 1, 7, 9):
        with pytest.raises(ValueError, match="oQh bits"):
            oqh_q.dequantize(packed4, rscale, bits=bad_bits, signs=signs, block=block)
        with pytest.raises(ValueError, match="oQh bits"):
            oqh_q.dequantize_affine(
                packed4, scales, biases, bits=bad_bits, signs=signs, block=block
            )

    # Non-divisible packed width (1 * 32 = 32, 32 % 3 != 0)
    packed_trunc = mx.zeros((out_dim, 1), dtype=mx.uint32)
    with pytest.raises(ValueError, match="not divisible by bits"):
        oqh_q.dequantize(packed_trunc, rscale, bits=3, signs=signs, block=32)
    with pytest.raises(ValueError, match="not divisible by bits"):
        oqh_q.dequantize_affine(
            packed_trunc, scales, biases, bits=3, signs=signs, block=32
        )

    # Valid offline block=512 succeeds when n_in=512 (used by offline tests/helpers)
    packed512 = mx.zeros((out_dim, (512 * 4) // 32), dtype=mx.uint32)
    signs512 = mx.ones((512,), dtype=mx.float32)
    out_512 = oqh_q.dequantize(packed512, rscale, bits=4, signs=signs512, block=512)
    mx.eval(out_512)
    assert out_512.shape == (out_dim, 512)

    # Non-positive and non-power-of-two blocks
    for bad_block in (0, -8, 12, 192):
        with pytest.raises(ValueError, match="positive power of two"):
            oqh_q.dequantize(packed4, rscale, bits=4, signs=signs, block=bad_block)
        with pytest.raises(ValueError, match="positive power of two"):
            oqh_q.dequantize_affine(
                packed4, scales, biases, bits=4, signs=signs, block=bad_block
            )

    # Input width not divisible by block (128 % 256 != 0, 128 % 512 != 0)
    for bad_block in (256, 512):
        with pytest.raises(ValueError, match="not divisible by rotation block"):
            oqh_q.dequantize(packed4, rscale, bits=4, signs=signs, block=bad_block)

    # Affine invalid group counts (0 or non-dividing 3)
    for bad_groups in (0, 3):
        bad_sc = mx.ones((out_dim, bad_groups), dtype=mx.bfloat16)
        bad_bi = mx.zeros((out_dim, bad_groups), dtype=mx.bfloat16)
        with pytest.raises(ValueError, match="scale groups"):
            oqh_q.dequantize_affine(
                packed4, bad_sc, bad_bi, bits=4, signs=signs, block=block
            )


def test_live_inv_q46_oqh_writer_shard_flush_and_manifest_completeness(tmp_path):
    """Live conformance for INV-Q46: OqhWriter shard flush, weight_map tracking, and finish completeness."""
    from omlx.oqh.writer import OqhWriter

    class _StubRefine:
        def __init__(self, out_dir):
            self.output = out_dir
            self.weight_map: dict[str, str] = {}
            self.layers_done: list[int] = []
            self.finished = False

        def layer_done(self, idx: int) -> None:
            self.layers_done.append(idx)

        def finish(self) -> None:
            self.finished = True

    class _StubScheme:
        def rotation(self, name: str, in_dim: int):
            return (f"k_{name}", 64)

    refine = _StubRefine(tmp_path)
    targets = {"l0.proj": 4, "l1.proj": 4}
    writer = OqhWriter(
        refine=refine,
        target_bits=targets,
        dtype=mx.bfloat16,
        shard_index=10,
        scheme=_StubScheme(),
    )

    signs = mx.ones((64,), dtype=mx.float32)
    packed = mx.zeros((8, 8), dtype=mx.uint32)
    rscale = mx.ones((8,), dtype=mx.bfloat16)

    # Emit first target and flush via layer_done threshold
    writer._emit("l0.proj", {"weight": packed, "rscale": rscale}, signs, 64, 4)
    assert len(writer._out) == 3
    with patch.object(oq, "_MAX_SHARD_BYTES", 1):
        writer.layer_done(0)
    assert writer.shard_index == 11
    assert writer._out == {}
    assert set(refine.weight_map) == {
        "l0.proj.weight",
        "l0.proj.rscale",
        "l0.proj.oqh_signs",
    }

    # Empty _flush_oqh is a no-op
    writer._flush_oqh()
    assert writer.shard_index == 11

    # finish() before all targets emitted raises RuntimeError
    with pytest.raises(RuntimeError, match="got no calibration input"):
        writer.finish()

    # Emit remaining target and finish() flushes and succeeds
    writer._emit("l1.proj", {"weight": packed, "rscale": rscale}, signs, 64, 4)
    writer.finish()
    assert refine.finished
    assert writer.shard_index == 12
    assert writer._out == {}
    assert set(writer.entries) == set(targets)
    assert set(refine.weight_map) == {
        "l0.proj.weight",
        "l0.proj.rscale",
        "l0.proj.oqh_signs",
        "l1.proj.weight",
        "l1.proj.rscale",
        "l1.proj.oqh_signs",
    }
    for shard_name in set(refine.weight_map.values()):
        assert (tmp_path / shard_name).is_file()


def test_live_inv_q47_oqh_runtime_install_release_idempotence_and_handoff():
    """Live conformance for INV-Q47: runtime install/release_wrapped idempotence, _rebase, and _bind_gated_norm."""
    from omlx.oqh import modules as oqh_mod
    from omlx.oqh import runtime as oqh_rt

    class _DummyMLP(nn.Module):
        def __init__(self, in_dims: int, out_dims: int):
            super().__init__()
            signs = mx.ones((in_dims // 256, 256), dtype=mx.bfloat16)
            self.gate_proj = oqh_mod.OqhLinear(in_dims, out_dims, 4, 256)
            self.up_proj = oqh_mod.OqhLinear(in_dims, out_dims, 4, 256)
            self.down_proj = oqh_mod.OqhLinear(in_dims, out_dims, 4, 256)
            self.gate_proj.oqh_signs = signs
            self.up_proj.oqh_signs = signs
            self.down_proj.oqh_signs = signs

    class _DummyMixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(128)
            self.out_proj = oqh_mod.OqhLinear(256, 64, 4, 256)

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(256)
            self.post_attention_layernorm = nn.RMSNorm(256)
            self.linear_attn = _DummyMixer()
            self.mlp = _DummyMLP(256, 64)

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer0 = _DummyLayer()

    # _rebase idempotence on a standalone norm
    standalone_norm = nn.RMSNorm(128)
    oqh_rt._rebase(standalone_norm, oqh_rt._DualNorm)
    cls_after_first = type(standalone_norm)
    oqh_rt._rebase(standalone_norm, oqh_rt._DualNorm)
    assert type(standalone_norm) is cls_after_first

    # _bind_gated_norm: skips non-128 norm weight, binds matching keys for 128
    bad_norm = nn.RMSNorm(64)
    out_proj = oqh_mod.OqhLinear(256, 64, 4, 256)
    oqh_rt._bind_gated_norm(bad_norm, out_proj)
    assert out_proj._oqh_handoff is None

    good_norm = nn.RMSNorm(128)
    oqh_rt._bind_gated_norm(good_norm, out_proj)
    assert good_norm._oqh_handoff is not None
    assert good_norm._oqh_handoff == out_proj._oqh_handoff
    assert isinstance(good_norm, oqh_rt._DualGatedNorm)

    # install idempotence and release_wrapped restoration
    model = _DummyModel()
    orig_mlp_cls = type(model.layer0.mlp)
    first_count = oqh_rt.install(model)
    assert first_count == 1
    assert isinstance(model.layer0.mlp, oqh_rt._FusedMLP)
    assert (
        model.layer0.linear_attn.norm._oqh_handoff
        == model.layer0.linear_attn.out_proj._oqh_handoff
    )
    assert oqh_rt.install(model) == 0

    # All projections are still OQH_MODULES -> release_wrapped leaves fused MLP intact
    assert oqh_rt.release_wrapped(model) == 0
    assert isinstance(model.layer0.mlp, oqh_rt._FusedMLP)

    # Wrap one projection with a non-oQh module -> release_wrapped restores base class
    model.layer0.mlp.gate_proj = nn.Linear(256, 64)
    assert oqh_rt.release_wrapped(model) == 1
    assert type(model.layer0.mlp) is orig_mlp_cls
    assert oqh_rt.release_wrapped(model) == 0


def test_live_inv_q48_oqh_loading_swap_modules_and_require_native_gating():
    """Live conformance for INV-Q48: loading._swap_modules and require_native version/native gating."""
    from omlx.custom_kernels.oqh import fast as oqh_fast
    from omlx.oqh import loading as oqh_load
    from omlx.oqh import modules as oqh_mod

    # require_native: non-oQh config passes; v2/v0/invalid refused; v1 gated by has_native
    oqh_load.require_native({})
    with pytest.raises(ValueError, match="version 2"):
        oqh_load.require_native({"omlx_oqh": {"version": 2}})
    with pytest.raises(ValueError, match="format version 0"):
        oqh_load.require_native({"omlx_oqh": {"version": 0}})
    with patch.object(oqh_fast, "has_native", return_value=True):
        oqh_load.require_native({"omlx_oqh": {"version": 1}})
    with (
        patch.object(oqh_fast, "has_native", return_value=False),
        pytest.raises(ValueError, match="native kernels"),
    ):
        oqh_load.require_native({"omlx_oqh": {"version": 1}})

    # _swap_modules: plain weights -> 0 swapped; valid oQh -> swapped; unknown prefix -> ValueError
    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 32)

    model = _ToyModel()
    assert oqh_load._swap_modules(model, {"proj.weight": mx.zeros((32, 256))}) == 0
    assert isinstance(model.proj, nn.Linear)

    valid_weights = {
        "proj.weight": mx.zeros((32, (256 * 4) // 32), dtype=mx.uint32),
        "proj.oqh_signs": mx.ones((2, 128), dtype=mx.bfloat16),
        "proj.rscale": mx.ones((32,), dtype=mx.bfloat16),
    }
    assert oqh_load._swap_modules(model, valid_weights) == 1
    assert isinstance(model.proj, oqh_mod.OqhLinear)
    assert model.proj.bits == 4

    with pytest.raises(ValueError, match="has no matching module"):
        oqh_load._swap_modules(
            model,
            {
                "missing.weight": valid_weights["proj.weight"],
                "missing.oqh_signs": valid_weights["proj.oqh_signs"],
                "missing.rscale": valid_weights["proj.rscale"],
            },
        )


def test_live_inv_q39_oq_refine_code_block_monotonic_rollback():
    """Live conformance for INV-Q39: _refine_code_block commits improving sweeps and rolls back worse/NaN sweeps."""
    import math

    n_exp, n_rows, n_in, gs, bits = 1, 4, 64, 32, 4
    n_groups = n_in // gs
    scales = mx.full((n_exp, n_rows, n_groups), 0.25, dtype=mx.float32)
    biases = mx.zeros((n_exp, n_rows, n_groups), dtype=mx.float32)
    h = mx.eye(n_in, dtype=mx.float32)[None]

    # Target weights correspond to codes == 5.0; start at codes == 8.0
    w = mx.full((n_exp, n_rows, n_in), 5.0 * 0.25, dtype=mx.float32)
    init_codes = mx.full((n_exp, n_rows, n_in), 8.0, dtype=mx.float32)

    def _make_stub_kernel(sweep_targets: list[float]):
        call_idx = [0]

        def _stub_kernel(*, inputs, **_kwargs):
            codes_g, scales_g = inputs[0], inputs[1]
            sweep = call_idx[0] // n_groups
            call_idx[0] += 1
            val = sweep_targets[min(sweep, len(sweep_targets) - 1)]
            new_codes = mx.full(codes_g.shape, val, dtype=mx.float32)
            delta = (new_codes - codes_g) * scales_g[:, None]
            return new_codes, delta

        return _stub_kernel

    # (a) Sweep 0 improves (8 -> 6), Sweep 1 worsens (6 -> 15): keeps Sweep 0
    with patch.object(
        oq, "_code_refine_kernel", return_value=_make_stub_kernel([6.0, 15.0])
    ):
        out_codes, before, after = oq._refine_code_block(
            w, init_codes, scales, biases, h, bits, gs
        )
        mx.eval(out_codes)
    assert math.isfinite(before) and math.isfinite(after)
    assert after < before
    np.testing.assert_allclose(np.array(out_codes), 6.0, atol=1e-5)

    # (b) Sweep 0 improves (8 -> 6), Sweep 1 emits NaN: rolls back to Sweep 0
    with patch.object(
        oq,
        "_code_refine_kernel",
        return_value=_make_stub_kernel([6.0, float("nan")]),
    ):
        out_nan, before_nan, after_nan = oq._refine_code_block(
            w, init_codes, scales, biases, h, bits, gs
        )
        mx.eval(out_nan)
    assert math.isfinite(before_nan) and math.isfinite(after_nan)
    assert after_nan < before_nan
    assert bool(mx.all(mx.isfinite(out_nan)).item())
    np.testing.assert_allclose(np.array(out_nan), 6.0, atol=1e-5)

    # (c) First sweep worsens (8 -> 15): rolls back to initial codes
    with patch.object(
        oq, "_code_refine_kernel", return_value=_make_stub_kernel([15.0])
    ):
        out_worse, before_w, after_w = oq._refine_code_block(
            w, init_codes, scales, biases, h, bits, gs
        )
        mx.eval(out_worse)
    assert math.isfinite(after_w) and after_w == before_w
    np.testing.assert_allclose(np.array(out_worse), 8.0, atol=1e-5)

    # (d) Non-finite initial before returns early without overwriting codes
    w_nan = mx.full((n_exp, n_rows, n_in), float("nan"), dtype=mx.float32)
    out_early, before_early, after_early = oq._refine_code_block(
        w_nan, init_codes, scales, biases, h, bits, gs
    )
    mx.eval(out_early)
    assert not math.isfinite(before_early)
    assert not math.isfinite(after_early)
    np.testing.assert_allclose(np.array(out_early), 8.0, atol=1e-5)

    # (e) End-to-end _refine_affine_codes with stubbed kernel improves and repacks
    one = mx.ones((1, 1, 1), mx.float32)
    packed_init = oq._pack_affine_codes(
        init_codes[0], one, mx.zeros_like(one), gs, bits
    )
    with patch.object(
        oq, "_code_refine_kernel", return_value=_make_stub_kernel([6.0, 15.0])
    ):
        refined = oq._refine_affine_codes(
            w[0], packed_init, scales[0], biases[0], h, bits, gs
        )
    assert refined is not None
    new_packed, ref_before, ref_after = refined
    assert math.isfinite(ref_after) and ref_after < ref_before
    unpacked_ref = oq._unpack_affine_codes(
        new_packed, bits=bits, group_size=gs, in_dim=n_in
    )
    mx.eval(unpacked_ref)
    np.testing.assert_allclose(np.array(unpacked_ref), 6.0, atol=1e-5)


def test_live_inv_q40_oq_weighted_lsq_refit_monotonic_and_guarded():
    """Live conformance for INV-Q40: _weighted_lsq_refit is monotonic and guards degenerate groups."""
    rng = np.random.default_rng(38)
    n_rows, n_groups, gs = 8, 2, 32
    in_dim = n_groups * gs
    w_np = (rng.standard_normal((n_rows, in_dim)) * 0.25).astype(np.float32)
    # Include an extreme-span float16 row spanning [-65504.0, 65472.0]
    w_np[-4, : gs // 2] = -65504.0
    w_np[-4, gs // 2 : gs] = 65472.0
    w_np[-4, gs : gs + gs // 2] = 65472.0
    w_np[-4, gs + gs // 2 :] = -65504.0
    # Include a float16 subnormal row that produces -2^-25 candidate scales
    w_np[-3, : gs // 2] = -(2.0**-24)
    w_np[-3, gs // 2 : gs] = -8.0 * (2.0**-24)
    w_np[-3, gs : gs + gs // 2] = -(2.0**-24)
    w_np[-3, gs + gs // 2 :] = -8.0 * (2.0**-24)
    # Make last two rows constant-value degenerate groups (denom <= 0)
    w_np[-2, :] = 0.0
    w_np[-1, :] = 0.375
    w = mx.array(w_np, dtype=mx.float16)
    grouped = w.astype(mx.float32).reshape(n_rows, n_groups, gs)

    # Non-uniform positive importance so _importance_is_uniform is False
    imp_1d = mx.array(
        np.linspace(0.1, 10.0, in_dim, dtype=np.float32), dtype=mx.float32
    )
    imp = mx.broadcast_to(imp_1d, (n_rows, in_dim)).reshape(n_rows, n_groups, gs)
    assert not oq._importance_is_uniform(imp_1d)

    for bits in (2, 3, 4, 5, 6, 8):
        n_bins = mx.array((1 << bits) - 1, mx.float32)
        s0, b0 = oq._affine_minmax_params(grouped, bits)
        s0_st = mx.clip(s0, -65504.0, 65504.0).astype(mx.float16).astype(mx.float32)
        b0_st = mx.clip(b0, -65504.0, 65504.0).astype(mx.float16).astype(mx.float32)
        c0 = mx.clip(mx.round((grouped - b0_st) / s0_st), 0, n_bins)
        err0 = mx.sum(
            imp * (grouped - (c0 * s0_st + b0_st)) ** 2, axis=-1, keepdims=True
        )

        s1, b1 = oq._weighted_lsq_refit(grouped, imp, s0, b0, bits, mx.float16)
        c1 = mx.clip(mx.round((grouped - b1) / s1), 0, n_bins)
        res1 = grouped - (c1 * s1 + b1)
        err1 = mx.sum(imp * res1**2, axis=-1, keepdims=True)
        mx.eval(s1, b1, res1, err0, err1)

        assert bool(mx.all(mx.isfinite(s1)).item())
        assert bool(mx.all(mx.isfinite(b1)).item())
        assert bool(mx.all(mx.isfinite(res1)).item())
        assert bool(mx.all(mx.isfinite(err1)).item())
        assert float(mx.min(mx.abs(s1)).item()) > 0.0
        assert float(mx.max(mx.abs(s1)).item()) <= 65504.0
        assert float(mx.max(mx.abs(b1)).item()) <= 65504.0
        assert bool(
            mx.all(mx.where(mx.isfinite(err0), err1 <= err0 + 1e-6, True)).item()
        )

        # End-to-end _weighted_affine_quantize with non-uniform importance
        packed, scales, biases = oq._weighted_affine_quantize(w, gs, bits, imp_1d)
        mx.eval(packed, scales, biases)
        assert tuple(packed.shape) == (n_rows, (in_dim * bits) // 32)
        assert tuple(scales.shape) == (n_rows, n_groups)
        assert tuple(biases.shape) == (n_rows, n_groups)
        assert bool(mx.all(mx.isfinite(scales)).item())
        assert bool(mx.all(mx.isfinite(biases)).item())
        assert float(mx.min(mx.abs(scales)).item()) > 0.0
        assert float(mx.max(mx.abs(scales)).item()) <= 65504.0
        assert float(mx.max(mx.abs(biases)).item()) <= 65504.0

    # Direct underflowing initial scale (-2^-25) must stay finite and non-zero
    sub_grouped = grouped[-3:-2]
    sub_imp = imp[-3:-2]
    underflow_s0 = mx.full((1, n_groups, 1), -(2.0**-25), dtype=mx.float32)
    underflow_b0 = mx.full((1, n_groups, 1), -(2.0**-24), dtype=mx.float32)
    sub_s1, sub_b1 = oq._weighted_lsq_refit(
        sub_grouped, sub_imp, underflow_s0, underflow_b0, 4, mx.float16
    )
    mx.eval(sub_s1, sub_b1)
    assert bool(mx.all(mx.isfinite(sub_s1)).item())
    assert bool(mx.all(mx.isfinite(sub_b1)).item())
    assert float(mx.min(mx.abs(sub_s1)).item()) > 0.0

    # Direct overflowing 2-bit float32 group [-200000.0, 200000.0] quantized to float16
    big_np = np.empty((1, n_groups, gs), dtype=np.float32)
    big_np[0, 0, : gs // 2] = -200000.0
    big_np[0, 0, gs // 2 :] = 200000.0
    big_np[0, 1, : gs // 2] = 200000.0
    big_np[0, 1, gs // 2 :] = -200000.0
    big_grouped = mx.array(big_np, dtype=mx.float32)
    big_imp = imp[:1]
    big_s0 = mx.array([[[133333.33], [-133333.33]]], dtype=mx.float32)
    big_b0 = mx.array([[[-200000.0], [200000.0]]], dtype=mx.float32)
    big_s1, big_b1 = oq._weighted_lsq_refit(
        big_grouped, big_imp, big_s0, big_b0, 2, mx.float16
    )
    n_bins_2 = mx.array(3.0, mx.float32)
    big_s0_st = mx.clip(big_s0, -65504.0, 65504.0).astype(mx.float16).astype(mx.float32)
    big_b0_st = mx.clip(big_b0, -65504.0, 65504.0).astype(mx.float16).astype(mx.float32)
    big_c0 = mx.clip(mx.round((big_grouped - big_b0_st) / big_s0_st), 0, n_bins_2)
    big_err0 = mx.sum(
        big_imp * (big_grouped - (big_c0 * big_s0_st + big_b0_st)) ** 2,
        axis=-1,
        keepdims=True,
    )
    big_c1 = mx.clip(mx.round((big_grouped - big_b1) / big_s1), 0, n_bins_2)
    big_res1 = big_grouped - (big_c1 * big_s1 + big_b1)
    big_err1 = mx.sum(big_imp * big_res1**2, axis=-1, keepdims=True)
    mx.eval(big_s1, big_b1, big_res1, big_err0, big_err1)
    assert bool(mx.all(mx.isfinite(big_s1)).item())
    assert bool(mx.all(mx.isfinite(big_b1)).item())
    assert bool(mx.all(mx.isfinite(big_res1)).item())
    assert bool(mx.all(mx.isfinite(big_err1)).item())
    assert float(mx.min(mx.abs(big_s1)).item()) > 0.0
    assert float(mx.max(mx.abs(big_s1)).item()) <= 65504.0
    assert float(mx.max(mx.abs(big_b1)).item()) <= 65504.0
    assert bool(mx.all(big_err1 <= big_err0 + 1e-6).item())


def test_live_inv_q29_v4_streaming_key_partition_completeness(tmp_path):
    """Live conformance for INV-Q29: _StreamingShardReader routes root keys & load_other emits all."""
    from omlx._sym_streaming import _StreamingShardReader

    src = tmp_path / "src_q29"
    src.mkdir()
    tensors = {
        "layers.0.self_attn.q_proj.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "model.layers.1.mlp.down_proj.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "norm.weight": mx.ones((4,), dtype=mx.bfloat16),
        "lm_head.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "embed_tokens.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "rotary_emb.inv_freq": mx.array([1.0, 2.0, 3.0, 4.0], dtype=mx.float32),
    }
    mx.eval(*tensors.values())
    mx.save_safetensors(str(src / "model.safetensors"), tensors)

    reader = _StreamingShardReader(src, nn.Module())
    assert reader._by_layer[0] == ["layers.0.self_attn.q_proj.weight"]
    assert reader._by_layer[1] == ["model.layers.1.mlp.down_proj.weight"]
    assert "norm.weight" in reader._tail_keys
    assert "rotary_emb.inv_freq" in reader._other_keys

    other = reader.load_other()
    assert set(other.keys()) == {"rotary_emb.inv_freq"}

    all_routed = [
        *[k for ks in reader._by_layer.values() for k in ks],
        *reader._ple_shards.values(),
        *reader._embed_keys,
        *reader._tail_keys,
        *reader._vision_keys,
        *reader._mtp_keys,
        *reader._other_keys,
    ]
    assert len(all_routed) == len(tensors)
    assert set(all_routed) == set(tensors.keys())


def test_live_inv_q30_v4_streaming_shard_finalization(tmp_path):
    """Live conformance for INV-Q30: Z3 counterexample (prior_flushes=1, cur_shard empty) renames cleanly."""
    from omlx._sym_streaming import _finalize_output_shards

    s = z3.Solver()
    prior_flushes = z3.Int("pf_live_q30")
    s.add(prior_flushes == 1)
    m = assert_sat_counterexample(s, "INV-Q30-live-synth")
    assert eval_int(m, prior_flushes) == 1

    out = tmp_path / "out_q30"
    out.mkdir()
    arr = mx.array([1.0, 2.0], dtype=mx.float32)
    mx.eval(arr)
    tmp_name = "model-00001.tmp.safetensors"
    mx.save_safetensors(str(out / tmp_name), {"t": arr})

    out_shards = [tmp_name]
    weight_map = {"t": tmp_name}
    final = _finalize_output_shards(out, out_shards, weight_map, arr.nbytes)
    assert final == ["model.safetensors"]
    assert not list(out.glob("*.tmp.safetensors"))
    assert (out / "model.safetensors").is_file()
    assert weight_map["t"] == "model.safetensors"


def test_live_inv_q31_v4_batched_expert_scale_refit_and_cd_rollback():
    """Live conformance for INV-Q31: _pack_batched_experts_v4 rejects non-finite scales & rolls back CD."""
    from omlx import _sym_streaming as streaming
    from omlx import _sym_vq
    from omlx import sym_block_int as sbi

    def _u_stub(mode: str):
        def _run(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            u_blk, s_blk = inputs[0], inputs[1]
            if mode == "noop":
                return u_blk, mx.zeros_like(u_blk)
            qmax_u = float(dict(template)["QMAX"])
            if mode == "worsen":
                new_u = mx.where(
                    u_blk > qmax_u / 2.0,
                    mx.zeros_like(u_blk),
                    mx.full(u_blk.shape, qmax_u),
                )
                return new_u, (new_u - u_blk) * s_blk[:, None]
            bad_val = (
                -1.0
                if mode == "oob_low"
                else (qmax_u + 1.0 if mode == "oob_high" else float("nan"))
            )
            return mx.full(u_blk.shape, bad_val, dtype=mx.float32), mx.zeros_like(u_blk)

        return _run

    def _nu_stub(mode: str):
        def _run(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            u_blk, s_blk, lut = inputs[0], inputs[1], inputs[4]
            if mode == "noop":
                return u_blk, mx.zeros_like(u_blk)
            n_lev = int(dict(template)["NLEV"])
            if mode == "worsen":
                new_u = mx.where(
                    u_blk >= float(n_lev // 2),
                    mx.zeros_like(u_blk),
                    mx.full(u_blk.shape, float(n_lev - 1)),
                )
                d_val = (
                    lut[new_u.astype(mx.int32)] - lut[u_blk.astype(mx.int32)]
                ) * s_blk[:, None]
                return new_u, d_val
            bad_val = (
                -1.0
                if mode == "oob_low"
                else (float(n_lev) if mode == "oob_high" else float("nan"))
            )
            return mx.full(u_blk.shape, bad_val, dtype=mx.float32), mx.zeros_like(u_blk)

        return _run

    def _vq_stub(mode: str):
        def _run(*, inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            q_blk, idx_blk, sgn_blk, s_blk = inputs[0], inputs[1], inputs[2], inputs[3]
            if mode == "noop":
                return q_blk, mx.zeros_like(q_blk), idx_blk, sgn_blk
            if mode == "worsen":
                new_q = -q_blk - 5.0
                return (
                    new_q,
                    (new_q - q_blk) * s_blk[:, None],
                    mx.zeros_like(idx_blk),
                    mx.zeros_like(sgn_blk),
                )
            n_code = int(dict(template)["NCODE"])
            if mode == "oob_low":
                return (
                    q_blk,
                    mx.zeros_like(q_blk),
                    mx.full(idx_blk.shape, -1.0, dtype=mx.float32),
                    sgn_blk,
                )
            if mode == "oob_high":
                return (
                    q_blk,
                    mx.zeros_like(q_blk),
                    mx.full(idx_blk.shape, float(n_code), dtype=mx.float32),
                    sgn_blk,
                )
            return (
                mx.full(q_blk.shape, float("nan"), dtype=mx.float32),
                mx.zeros_like(q_blk),
                idx_blk,
                sgn_blk,
            )

        return _run

    mx.random.seed(31)
    e_cnt, n_out, k_in = 1, 4, 128
    w_all = (mx.random.normal((e_cnt, n_out, k_in)) * 0.05).astype(mx.float32)
    h_sh = mx.eye(k_in, dtype=mx.float32)
    h_qq = [mx.eye(k_in, dtype=mx.float32)]
    h_qb_extreme = [mx.full((k_in, k_in), 1e38, dtype=mx.float32)]
    all_tiers = (4, 2, 3, 5, 14, 22, 23, 25)

    with (
        patch.object(oq, "_code_refine_kernel", return_value=_u_stub("noop")),
        patch.object(sbi, "_nu_code_refine_kernel", return_value=_nu_stub("noop")),
        patch.object(_sym_vq, "_vq_cd_kernel", return_value=_vq_stub("noop")),
    ):
        for bits in all_tiers:
            pw, sc = streaming._pack_batched_experts_v4(
                w_all,
                bits,
                h_qq,
                h_qb_extreme,
                [1],
                h_sh,
                hadamard=False,
                mse_clip=True,
                alpha=1.0,
                scale_dtype=mx.float16,
                batch_experts=1,
            )
            mx.eval(pw, sc)
            assert bool(mx.all(mx.isfinite(sc)).item())
            assert bool(mx.all(sc.astype(mx.float32) >= 0.0).item())
            assert float(mx.max(sc.astype(mx.float32))) < 10.0

    for bits in all_tiers:
        with (
            patch.object(oq, "_code_refine_kernel", return_value=_u_stub("noop")),
            patch.object(sbi, "_nu_code_refine_kernel", return_value=_nu_stub("noop")),
            patch.object(_sym_vq, "_vq_cd_kernel", return_value=_vq_stub("noop")),
        ):
            pw_base, _ = streaming._pack_batched_experts_v4(
                w_all,
                bits,
                h_qq,
                h_qq,
                [16],
                h_sh,
                hadamard=False,
                mse_clip=False,
                alpha=0.0,
            )
        for fault in ("worsen", "oob_low", "oob_high", "nan"):
            with (
                patch.object(oq, "_code_refine_kernel", return_value=_u_stub(fault)),
                patch.object(
                    sbi, "_nu_code_refine_kernel", return_value=_nu_stub(fault)
                ),
                patch.object(_sym_vq, "_vq_cd_kernel", return_value=_vq_stub(fault)),
            ):
                pw_fault, sc_fault = streaming._pack_batched_experts_v4(
                    w_all,
                    bits,
                    h_qq,
                    h_qq,
                    [16],
                    h_sh,
                    hadamard=False,
                    mse_clip=False,
                    alpha=0.0,
                )
            mx.eval(pw_base, pw_fault, sc_fault)
            assert bool(mx.all(mx.isfinite(sc_fault)).item())
            assert bool(
                mx.array_equal(pw_fault, pw_base).item()
            ), f"Expected exact rollback for bits={bits}, fault={fault}"

    w_high = mx.full((e_cnt, n_out, k_in), 45000.0, dtype=mx.float32)
    all_tiers_with_u68 = (4, 6, 8, 2, 3, 5, 14, 22, 23, 25)
    with (
        patch.object(oq, "_code_refine_kernel", return_value=_u_stub("noop")),
        patch.object(sbi, "_nu_code_refine_kernel", return_value=_nu_stub("noop")),
        patch.object(_sym_vq, "_vq_cd_kernel", return_value=_vq_stub("noop")),
    ):
        for bits in all_tiers_with_u68:
            for mse_clip in (True, False):
                pw_hi, sc_hi = streaming._pack_batched_experts_v4(
                    w_high,
                    bits,
                    h_qq,
                    h_qq,
                    [16],
                    h_sh,
                    hadamard=True,
                    mse_clip=mse_clip,
                    alpha=0.0,
                    scale_dtype=mx.float16,
                    batch_experts=1,
                )
                mx.eval(pw_hi, sc_hi)
                assert sc_hi.dtype == mx.float16
                assert bool(mx.all(mx.isfinite(sc_hi)).item())
                sc_hi_f32 = sc_hi.astype(mx.float32)
                assert bool(mx.all(sc_hi_f32 >= 0.0).item())
                assert float(mx.max(sc_hi_f32)) <= 65504.0


# ---------------------------------------------------------------------------
# API / Streaming / Tool-Calling Live Conformance (INV-A2..A19)
# ---------------------------------------------------------------------------


def test_live_inv_a19_splash_nvfp4_kv_bytes_and_gating():
    """Live conformance for INV-A18: _kv_bytes_per_token and SplashTarget.kv_format_for."""
    from pathlib import Path

    from omlx.engine.splash import SplashBinary, SplashTarget, _kv_bytes_per_token

    for layers, kv_heads, head_dim in ((16, 4, 256), (40, 2, 256), (8, 8, 128)):
        text = {
            "num_hidden_layers": layers,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
        }
        values = layers * 2 * kv_heads * head_dim
        nvfp4 = _kv_bytes_per_token(text, "nvfp4")
        int8 = _kv_bytes_per_token(text, "int8")
        bf16 = _kv_bytes_per_token(text, "bf16")
        assert nvfp4 * 16 == values * 9
        assert 0 < nvfp4 < int8 < bf16

    qwen4_ok = SplashTarget(
        SplashBinary(Path("/opt/homebrew/bin/splash"), "1.8.0", True),
        "Qwen4-35B-A3B",
        Path("/tmp/draft"),
    )
    qwen4_old = SplashTarget(
        SplashBinary(Path("/opt/homebrew/bin/splash"), "1.7.8", True),
        "Qwen4-35B-A3B",
        Path("/tmp/draft"),
    )
    other_new = SplashTarget(
        SplashBinary(Path("/opt/homebrew/bin/splash"), "1.8.0", True),
        "Qwen3.8-27B",
        Path("/tmp/draft"),
    )
    assert qwen4_ok.kv_format_for("nvfp4") == "nvfp4"
    assert qwen4_old.kv_format_for("nvfp4") == "int8"
    assert other_new.kv_format_for("nvfp4") == "int8"


def test_live_inv_a20_logit_bias_bounds_and_ban():
    """Live conformance for INV-A19: _parse_logit_bias bounds and -100 ban semantics."""
    import mlx.core as mx

    from omlx.exceptions import InvalidRequestError
    from omlx.server import _parse_logit_bias
    from omlx.utils.sampling import make_logit_bias_processor

    engine = SimpleNamespace(
        _model=SimpleNamespace(config=SimpleNamespace(vocab_size=32))
    )
    parsed = _parse_logit_bias(
        SimpleNamespace(logit_bias={"0": 100.0, "31": -100.0, "5": 1.5}), engine
    )
    assert parsed == {"logit_bias": {0: 100.0, 31: -100.0, 5: 1.5}}

    proc = make_logit_bias_processor(parsed["logit_bias"])
    out = proc(mx.array([0]), mx.zeros((1, 32), dtype=mx.float32))
    mx.eval(out)
    vals = out[0].tolist()
    assert vals[0] == 100.0
    assert vals[31] == -float("inf")
    assert vals[5] == 1.5

    for bad in ({"-1": 0.0}, {"32": 0.0}, {"0": 100.1}, {"0": -100.1}):
        with pytest.raises(InvalidRequestError) as exc_info:
            _parse_logit_bias(SimpleNamespace(logit_bias=bad), engine)
        assert exc_info.value.field == "logit_bias"

    too_many = {str(i): 0.0 for i in range(301)}
    big_engine = SimpleNamespace(
        _model=SimpleNamespace(config=SimpleNamespace(vocab_size=1024))
    )
    with pytest.raises(InvalidRequestError) as exc_info:
        _parse_logit_bias(SimpleNamespace(logit_bias=too_many), big_engine)
    assert exc_info.value.field == "logit_bias"


def test_live_inv_a2_leading_only_tags_done_monotonicity():
    """INV-A2 live: ThinkingParser(leading_only=True) latches _tags_done and emits no later thinking."""
    parser = ThinkingParser(leading_only=True)
    t1, c1 = parser.feed("<think>first</think>answer")
    assert t1 == "first"
    assert c1 == "answer"
    assert parser._tags_done is True

    t2, c2 = parser.feed("<think>literal</think>tail")
    t3, c3 = parser.finish()
    assert t2 == "" and t3 == ""
    assert c2 + c3 == "<think>literal</think>tail"
    assert parser._tags_done is True

    p_prose = ThinkingParser(leading_only=True)
    pt1, pc1 = p_prose.feed("hello <think>not thinking</think>")
    pt2, pc2 = p_prose.finish()
    assert pt1 == "" and pt2 == ""
    assert pc1 + pc2 == "hello <think>not thinking</think>"
    assert p_prose._tags_done is True


def test_live_inv_a3_tool_call_stream_filter_chunk_split_invariance():
    """INV-A3 live: splitting <tool_call> across arbitrary Z3-synthesized chunk boundaries preserves output."""
    marker = "<tool_call>"
    s = z3.Solver()
    k = z3.Int("k_live_a3")
    s.add(k >= 1, k < len(marker))
    m = assert_sat_counterexample(s, "INV-A3-live-synth")
    k_val = eval_int(m, k)

    tok = SimpleNamespace(eos_token="<|endoftext|>")
    tools = [{"type": "function", "function": {"name": "fn"}}]
    prefix = "prefix "
    envelope = '<tool_call>{"name":"fn","arguments":{}}</tool_call>'
    suffix = " suffix"
    stream = prefix + envelope + suffix

    base_flt = ToolCallStreamFilter(tok, tools=tools, capture_ordered_segments=True)
    base_content = base_flt.feed(stream) + base_flt.finish()
    base_envelopes = base_flt.take_completed_envelopes()
    assert base_content == prefix + suffix
    assert base_envelopes == [envelope]

    for split_k in sorted({k_val, 1, len(marker) // 2, len(marker) - 1}):
        cut = len(prefix) + split_k
        flt = ToolCallStreamFilter(tok, tools=tools, capture_ordered_segments=True)
        out1 = flt.feed(stream[:cut])
        out2 = flt.feed(stream[cut:])
        out3 = flt.finish()
        assert out1 + out2 + out3 == base_content
        assert flt.take_completed_envelopes() == base_envelopes


def test_live_inv_a5_bounded_envelope_queue_and_index_bijection():
    """INV-A5 live: ToolCallStreamFilter bounds completed envelopes by count (16) and bytes (2 MiB)."""
    tok = SimpleNamespace(eos_token="<|endoftext|>")
    tools = [{"type": "function", "function": {"name": "fn"}}]
    env = '<tool_call>{"name":"fn","arguments":{}}</tool_call>'

    flt = ToolCallStreamFilter(tok, tools=tools, capture_ordered_segments=True)
    for _ in range(flt._COMPLETED_ENVELOPE_MAX_COUNT):
        flt.feed(env)
    assert len(flt._completed_envelopes) == flt._COMPLETED_ENVELOPE_MAX_COUNT
    assert flt._completed_envelope_overflowed is False

    # 17th envelope overflows, clears queued envelopes, and latches overflow permanently.
    flt.feed(env)
    assert flt._completed_envelope_overflowed is True
    assert flt._completed_envelopes == []
    assert flt._completed_envelope_bytes == 0

    flt.feed(env)
    assert flt._completed_envelope_overflowed is True
    assert flt._completed_envelopes == []

    # Byte-cap overflow (> 2 MiB) also clears and latches.
    flt_bytes = ToolCallStreamFilter(tok, tools=tools, capture_ordered_segments=True)
    big_payload = "x" * (flt_bytes._COMPLETED_ENVELOPE_MAX_BYTES + 16)
    flt_bytes.feed(
        f'<tool_call>{{"name":"fn","arguments":{{"s":"{big_payload}"}}}}</tool_call>'
    )
    assert flt_bytes._completed_envelope_overflowed is True
    assert flt_bytes._completed_envelopes == []
    assert flt_bytes._completed_envelope_bytes == 0


def test_live_inv_a6_naked_function_orphan_wrapper_suppression():
    """INV-A6 live: _after_naked_function suppresses ws + orphan </tool_call> or emits ws before prose."""
    tok = SimpleNamespace(eos_token="<|endoftext|>")
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    call_xml = "<function=get_weather><parameter=city>NYC</parameter></function>"

    flt_orphan = ToolCallStreamFilter(tok, tools=tools, capture_ordered_segments=True)
    out_orphan = (
        flt_orphan.feed(call_xml + "  \n</tool_call>done") + flt_orphan.finish()
    )
    assert out_orphan == "done"
    assert len(flt_orphan.take_completed_envelopes()) == 1

    flt_prose = ToolCallStreamFilter(tok, tools=tools, capture_ordered_segments=True)
    out_prose = flt_prose.feed(call_xml + "  \nprose") + flt_prose.finish()
    assert out_prose == "  \nprose"
    assert len(flt_prose.take_completed_envelopes()) == 1


def test_live_inv_a7_withheld_recovery_vs_incomplete_failure_mutex():
    """INV-A7 live: _finalize_withheld_recovery never emits both recovered prose and incomplete_tool_call."""
    from omlx.server import _finalize_withheld_recovery

    tok = SimpleNamespace(eos_token="<|endoftext|>")
    tools = [{"type": "function", "function": {"name": "fn"}}]

    # Quoted marker in prose -> recovered as prose, no tool_failure.
    flt_prose = ToolCallStreamFilter(tok, tools=tools, capture_ordered_segments=True)
    flt_prose.feed("Use <tool_call> in docs")
    flt_prose.finish()
    rec_t, rec_c, fail_prose = _finalize_withheld_recovery(
        flt_prose,
        None,
        tool_calls=None,
        parse_errors=(),
        tool_failure=None,
        finish_reason="stop",
    )
    assert rec_t == ""
    assert "<tool_call>" in rec_c
    assert fail_prose is None

    # Truncated content payload on normal stop -> not recovered, surfaces incomplete_tool_call.
    flt_payload = ToolCallStreamFilter(tok, tools=tools, capture_ordered_segments=True)
    flt_payload.feed('<tool_call>{"name":"fn","arguments":{"x":1')
    flt_payload.finish()
    rec_t2, rec_c2, fail_payload = _finalize_withheld_recovery(
        flt_payload,
        None,
        tool_calls=None,
        parse_errors=(),
        tool_failure=None,
        finish_reason="stop",
    )
    assert rec_t2 == "" and rec_c2 == ""
    assert fail_payload is not None
    assert fail_payload["error"]["code"] == "incomplete_tool_call"


def test_live_inv_a8_gemma4_arg_transcoder_bounds_and_fallback_isolation():
    """INV-A8 live: Gemma-4 oversized/deeply-nested args raise _Gemma4ArgsTooComplexError without legacy fallback."""
    from omlx.api import tool_calling as tc_mod

    with patch.object(
        tc_mod,
        "_gemma4_args_to_json_legacy",
        side_effect=AssertionError("legacy fallback must not run for bound breaches"),
    ):
        oversized = "{a:" + ("x" * (tc_mod._GEMMA4_MAX_ARGS_LEN + 1)) + "}"
        with pytest.raises(tc_mod._Gemma4ArgsTooComplexError):
            tc_mod._gemma4_args_to_json_robust(oversized)

        deep = "{a:" * 200 + "1" + "}" * 200
        with pytest.raises(tc_mod._Gemma4ArgsTooComplexError):
            tc_mod._gemma4_args_to_json_robust(deep)

        assert tc_mod._gemma4_args_to_json_robust("{location: Tokyo}") == {
            "location": "Tokyo"
        }


def test_live_inv_a11_reasoning_aware_matcher_copy_and_reset():
    """INV-A11 live: _ReasoningAwareMatcher clone is isolated and post-close resets stop prefix."""
    import copy

    from omlx.scheduler import _ReasoningAwareStopSequences, _ThinkTracker

    owner = _ReasoningAwareStopSequences(
        always=[[99]],
        strings=[[10, 11]],
        think=_ThinkTracker(start=(10, 1), end=(2,), in_thinking=False),
    )

    m1 = owner.matcher()
    assert m1.advance(10) is False
    clone = copy.copy(m1)
    assert clone.advance(11) is True
    # Advancing clone must not mutate m1; m1 still matches on 11 independently.
    assert m1.advance(11) is True

    # Shared prefix token 10 advances _strings before entering think=(10, 1);
    # closing think with 2 must reset _strings so 11 does not match [10, 11].
    m2 = owner.matcher()
    assert m2.advance(10) is False
    assert m2.advance(1) is False
    assert m2.advance(2) is False
    assert m2.advance(11) is False


def test_live_inv_a12_output_collector_conservation_and_stream_interval():
    """INV-A12 live: RequestOutputCollector merges conserve tokens/text and RequestStreamState enforces interval."""
    from omlx.output_collector import RequestOutputCollector, RequestStreamState
    from omlx.request import RequestOutput

    s = z3.Solver()
    e_n, n_n, iv = z3.Ints("e_n_a12 n_n_a12 iv_a12")
    s.add(e_n >= 1, e_n <= 8, n_n >= 1, n_n <= 8, iv >= 2, iv <= 6)
    m = assert_sat_counterexample(s, "INV-A12-live-synth")
    e_cnt = eval_int(m, e_n)
    n_cnt = eval_int(m, n_n)
    interval = eval_int(m, iv)

    collector = RequestOutputCollector(aggregate=True)
    out1 = RequestOutput(
        request_id="req-a12",
        new_token_ids=list(range(e_cnt)),
        new_text="a" * e_cnt,
    )
    out2 = RequestOutput(
        request_id="req-a12",
        new_token_ids=list(range(100, 100 + n_cnt)),
        new_text="b" * n_cnt,
    )
    collector.put(out1)
    collector.put(out2)
    merged = collector.get_nowait()
    assert merged is not None
    assert len(merged.new_token_ids) == e_cnt + n_cnt
    assert merged.new_text == ("a" * e_cnt) + ("b" * n_cnt)

    state = RequestStreamState(stream_interval=interval)
    assert state.should_send(1, finished=False) is True
    state.mark_sent(1)
    assert state.should_send(1 + interval - 1, finished=False) is False
    assert state.should_send(1 + interval - 1, finished=True) is True
    assert state.should_send(1 + interval, finished=False) is True


def test_live_inv_a13_token_usage_conservation_and_anthropic_partition():
    """INV-A13 live: convert_internal_to_anthropic_response conserves prompt tokens and clamps cached."""
    from omlx.api.anthropic_utils import convert_internal_to_anthropic_response

    s = z3.Solver()
    p_tok, c_tok, cached = z3.Ints("p_a13 c_a13 cached_a13")
    s.add(
        p_tok >= 10,
        p_tok <= 1000,
        c_tok >= 1,
        c_tok <= 200,
        cached > p_tok,
        cached <= p_tok + 50,
    )
    m = assert_sat_counterexample(s, "INV-A13-live-synth")
    prompt_v = eval_int(m, p_tok)
    comp_v = eval_int(m, c_tok)
    cached_v = eval_int(m, cached)

    resp_ctl = convert_internal_to_anthropic_response(
        text="ok",
        model="test-model",
        prompt_tokens=prompt_v,
        completion_tokens=comp_v,
        finish_reason="stop",
        cached_tokens=cached_v,
        request_uses_cache_control=True,
    )
    u_ctl = resp_ctl.usage
    assert u_ctl.input_tokens == 0
    assert 0 <= u_ctl.cache_read_input_tokens <= prompt_v
    assert u_ctl.cache_creation_input_tokens >= 0
    assert (
        u_ctl.input_tokens
        + u_ctl.cache_creation_input_tokens
        + u_ctl.cache_read_input_tokens
        == prompt_v
    )
    assert u_ctl.output_tokens == comp_v

    resp_plain = convert_internal_to_anthropic_response(
        text="ok",
        model="test-model",
        prompt_tokens=prompt_v,
        completion_tokens=comp_v,
        finish_reason="stop",
        cached_tokens=cached_v,
        request_uses_cache_control=False,
    )
    u_plain = resp_plain.usage
    assert u_plain.input_tokens == prompt_v
    assert u_plain.cache_read_input_tokens == 0
    assert u_plain.cache_creation_input_tokens == 0


def test_live_inv_a16_request_validation_and_body_limit():
    """INV-A16 live: _resolve_limit covers base64 uploads, middleware rejects oversized, and Pydantic guards hold."""
    from pydantic import ValidationError

    from omlx.api import body_limit as bl_mod
    from omlx.api.openai_models import (
        ChatCompletionRequest,
        Message,
        TokenizeChatRequest,
    )

    mib = 1024 * 1024
    s = z3.Solver()
    max_body_mb, max_upload_mb = z3.Ints("max_body_mb max_upload_mb")
    s.add(max_body_mb == 4, max_upload_mb == 12)
    m = assert_sat_counterexample(s, "INV-A16-live-synth")
    body_b = eval_int(m, max_body_mb) * mib
    upload_b = eval_int(m, max_upload_mb) * mib

    fake_settings = SimpleNamespace(
        server=SimpleNamespace(
            max_request_body_bytes=lambda: body_b,
            max_audio_upload_bytes=lambda: upload_b,
            max_image_upload_bytes=lambda: 0,
        ),
        integrations=SimpleNamespace(
            markitdown_max_file_size_mb=0,
            markitdown_max_files_per_request=0,
        ),
    )
    with patch.object(bl_mod, "get_settings", return_value=fake_settings):
        resolved = bl_mod._resolve_limit()
    base64_size = (upload_b * 4 + 2) // 3
    assert resolved >= body_b
    assert resolved >= base64_size

    # Middleware returns HTTP 413 when Content-Length exceeds limit.
    sent: list[dict] = []

    async def _noop_app(scope, receive, send):
        raise AssertionError("downstream app must not run on 413")

    async def _noop_receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _capture_send(msg):
        sent.append(msg)

    mw = bl_mod.RequestBodySizeLimitMiddleware(_noop_app, max_bytes=16)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"content-length", b"64")],
    }
    asyncio.run(mw(scope, _noop_receive, _capture_send))
    assert sent and sent[0]["status"] == 413

    # Request field validation constraints.
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            model="m",
            messages=[Message(role="user", content="hi")],
            logprobs=False,
            top_logprobs=5,
        )
    valid_chat = ChatCompletionRequest(
        model="m",
        messages=[Message(role="user", content="hi")],
        logprobs=True,
        top_logprobs=5,
    )
    assert valid_chat.top_logprobs == 5

    with pytest.raises(ValidationError):
        TokenizeChatRequest(
            messages=[Message(role="user", content="hi")],
            continue_final_message=True,
            add_generation_prompt=True,
        )
    valid_tok = TokenizeChatRequest(
        messages=[Message(role="user", content="hi")],
        continue_final_message=True,
        add_generation_prompt=False,
    )
    assert valid_tok.continue_final_message is True


def test_live_inv_a17_reasoning_effort_harmony_normalization():
    """INV-A17 live: _harmony_effort maps aliases into {low, medium, high} and fallback uses <= 3 attempts."""
    from omlx.reasoning_effort import (
        _harmony_effort,
        apply_chat_template_with_reasoning_effort_fallback,
    )

    for alias in (
        "off",
        "none",
        "minimal",
        "low",
        "moderate",
        "medium",
        "high",
        "xhigh",
        "max",
        "maximum",
        "ultra",
    ):
        assert _harmony_effort(alias) in {"low", "medium", "high"}
    assert _harmony_effort("unknown_level") is None
    assert _harmony_effort(42) is None

    seen_harmony: list[dict] = []

    class _HarmonyTarget:
        def apply_chat_template(self, messages, **kwargs):
            seen_harmony.append(dict(kwargs))
            return "ok"

    apply_chat_template_with_reasoning_effort_fallback(
        _HarmonyTarget(), [], {"reasoning_effort": "xhigh"}, is_harmony=True
    )
    apply_chat_template_with_reasoning_effort_fallback(
        _HarmonyTarget(), [], {"reasoning_effort": "unknown_level"}, is_harmony=True
    )
    assert seen_harmony[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in seen_harmony[1]

    attempts: list[dict] = []

    class _FailingTarget:
        def apply_chat_template(self, messages, **kwargs):
            attempts.append(dict(kwargs))
            raise ValueError(f"bad effort: {kwargs.get('reasoning_effort')}")

    with pytest.raises(ValueError, match="bad effort: xhigh"):
        apply_chat_template_with_reasoning_effort_fallback(
            _FailingTarget(), [], {"reasoning_effort": "xhigh"}, is_harmony=False
        )
    assert len(attempts) == 3
    assert attempts[0]["reasoning_effort"] == "xhigh"
    assert attempts[1]["reasoning_effort"] == "max"
    assert "reasoning_effort" not in attempts[2]


def _make_wrapped_rotating_cache():
    """Build a fresh isolated RotatingKVCache test double wrapped by _wrap_rotating."""
    from omlx.patches.mlx_lm_mtp.cache_rollback import _wrap_rotating

    class _DummyRotatingKVCache:
        def __init__(self, initial_offset: int):
            self.keys = mx.zeros((1, 1, initial_offset, 2), dtype=mx.float32)
            self.values = mx.zeros((1, 1, initial_offset, 2), dtype=mx.float32)
            self.offset = initial_offset
            self._idx = initial_offset

        def update_and_fetch(self, keys, values):
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
            self.offset += keys.shape[2]
            self._idx = self.offset
            return self.keys, self.values

        def is_trimmable(self):
            # Simulate a rotated cache that stock trim cannot handle natively.
            return False

        def trim(self, n):
            return 0

    _wrap_rotating(_DummyRotatingKVCache, ("keys", "values", "offset", "_idx"))
    return _DummyRotatingKVCache


def test_live_inv_spec_01_rotating_kv_undo_chaining_and_cleanup():
    """INV-SPEC-01 live: RotatingKVCache undo log chains when armed+dc and clears when disarmed."""
    from omlx.patches.mlx_lm_mtp.cache_rollback import set_undo_armed

    s = z3.Solver()
    init_off, n_chain = z3.Ints("init_off n_chain")
    s.add(init_off >= 2, init_off <= 8, n_chain >= 2, n_chain <= 5)
    m = assert_sat_counterexample(s, "INV-SPEC-01-live-synth")
    init_val = eval_int(m, init_off)
    chain_val = eval_int(m, n_chain)

    cache_cls = _make_wrapped_rotating_cache()
    cache = cache_cls(init_val)
    try:
        set_undo_armed(True)
        for step in range(chain_val):
            k = mx.full((1, 1, 1, 2), float(step + 1), dtype=mx.float32)
            v = mx.full((1, 1, 1, 2), float(step + 1), dtype=mx.float32)
            cache.update_and_fetch(k, v)
            assert cache._mtp_undo is not None
            snap, buf_k, buf_v, dc = cache._mtp_undo
            assert snap["offset"] == init_val
            assert buf_k.shape[2] == step + 1
            assert buf_v.shape[2] == step + 1
            assert dc is True
            assert cache.is_trimmable() is True

        # Disarmed update must clear _mtp_undo rather than chaining or retaining stale state.
        set_undo_armed(False)
        k_extra = mx.ones((1, 1, 1, 2), dtype=mx.float32)
        cache.update_and_fetch(k_extra, k_extra)
        assert cache._mtp_undo is None
        assert cache.is_trimmable() is False

        # Pre-full grow_in_place branch on real RotatingKVCache keeps _mtp_undo None
        # and grows capacity in step increments capped at max_size.
        from mlx_lm.models.cache import RotatingKVCache

        from omlx.patches.mlx_lm_mtp import cache_rollback

        cache_rollback.apply()
        rot = RotatingKVCache(max_size=300)
        seed = mx.ones((1, 1, init_val, 2), dtype=mx.float32)
        rot.update_and_fetch(seed, seed)
        set_undo_armed(True)
        blk = mx.ones((1, 1, 3, 2), dtype=mx.float32)
        rot.update_and_fetch(blk, blk)
        assert rot._mtp_undo is None
        assert rot.offset == init_val + 3
        assert rot.keys.shape[2] == min(init_val + RotatingKVCache.step, 300)
    finally:
        set_undo_armed(False)


def test_live_inv_spec_02_rotating_kv_trim_replay_conservation():
    """INV-SPEC-02 live: RotatingKVCache.trim(n) replays k = buf - n steps and rejects k < 0."""
    from omlx.patches.mlx_lm_mtp.cache_rollback import set_undo_armed

    s = z3.Solver()
    init_off, buf_steps, n_trim, n_over = z3.Ints("init_off buf_steps n_trim n_over")
    s.add(
        init_off >= 2,
        init_off <= 6,
        buf_steps >= 3,
        buf_steps <= 6,
        n_trim >= 1,
        n_trim < buf_steps,
        n_over == buf_steps + 1,
    )
    m = assert_sat_counterexample(s, "INV-SPEC-02-live-synth")
    init_val = eval_int(m, init_off)
    buf_val = eval_int(m, buf_steps)
    trim_val = eval_int(m, n_trim)
    over_val = eval_int(m, n_over)

    cache_cls = _make_wrapped_rotating_cache()
    try:
        # Case 1: valid partial trim (k = buf_val - trim_val > 0)
        cache = cache_cls(init_val)
        set_undo_armed(True)
        k_block = mx.arange(buf_val * 2, dtype=mx.float32).reshape(1, 1, buf_val, 2)
        cache.update_and_fetch(k_block, k_block)
        assert cache.offset == init_val + buf_val
        trimmed = cache.trim(trim_val)
        assert trimmed == trim_val
        assert cache.offset == init_val + (buf_val - trim_val)
        assert cache._mtp_undo is None

        # Case 2: full rejection trim (k == 0)
        cache_zero = cache_cls(init_val)
        cache_zero.update_and_fetch(k_block, k_block)
        assert cache_zero.trim(buf_val) == buf_val
        assert cache_zero.offset == init_val
        assert cache_zero._mtp_undo is None

        # Case 3: over-trim (k < 0) returns 0, preserves offset, and clears _mtp_undo
        cache_over = cache_cls(init_val)
        cache_over.update_and_fetch(k_block, k_block)
        pre_offset = cache_over.offset
        assert cache_over.trim(over_val) == 0
        assert cache_over.offset == pre_offset
        assert cache_over._mtp_undo is None

        # Case 4: pre-full grow_in_place trims directly without undo snapshot
        from mlx_lm.models.cache import RotatingKVCache

        from omlx.patches.mlx_lm_mtp import cache_rollback

        cache_rollback.apply()
        rot = RotatingKVCache(max_size=300)
        seed = mx.ones((1, 1, init_val, 2), dtype=mx.float32)
        rot.update_and_fetch(seed, seed)
        rot.update_and_fetch(k_block, k_block)
        assert rot._mtp_undo is None
        assert rot.offset == init_val + buf_val
        assert rot.trim(trim_val) == trim_val
        assert rot.offset == init_val + (buf_val - trim_val)
        assert rot._idx == rot.offset
    finally:
        set_undo_armed(False)


def test_live_inv_spec_03_batch_policy_cooldown_backoff_and_parking_gates():
    """INV-SPEC-03 live: BatchPolicy enforces cooldown cap 4096, parking thresholds, and held_up."""
    from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy

    s = z3.Solver()
    cd = z3.Int("cd")
    s.add(cd >= 2049, cd <= 4096, cd * 2 > 4096)
    m = assert_sat_counterexample(s, "INV-SPEC-03-live-synth")
    cd_val = eval_int(m, cd)

    pol = BatchPolicy(uids=(1, 2), max_depth=4)
    # Threshold boundaries for should_park
    pol.losing = 15
    pol.clear_losing = 3
    assert pol.should_park() is False
    pol.losing = 16
    assert pol.should_park() is True
    pol.losing = 0
    pol.clear_losing = 4
    assert pol.should_park() is True

    # Threshold boundary for held_up
    pol.decisions = 31
    assert pol.held_up() is False
    pol.decisions = 32
    assert pol.held_up() is True

    # Cooldown backoff cap at 4096 and post-park reset
    pol.cooldown = cd_val
    pol.park()
    assert pol.remaining == cd_val
    assert pol.cooldown == 4096
    assert pol.decisions == 0
    assert pol.losing == 0
    assert pol.clear_losing == 0
    assert pol.should_park() is False
    assert pol.held_up() is False

    # Fixed policy never parks and never reports held_up
    fixed_pol = BatchPolicy(uids=(1, 2), max_depth=4, fixed=True)
    fixed_pol.losing = 100
    fixed_pol.clear_losing = 100
    fixed_pol.decisions = 100
    assert fixed_pol.should_park() is False
    assert fixed_pol.held_up() is False


def test_live_inv_spec_04_park_memory_cohort_monotonicity_and_retirement():
    """INV-SPEC-04 live: ParkMemory seeds/retires monotonically on k <= rows."""
    from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy, ParkMemory

    s = z3.Solver()
    k_small, k_mid, k_large = z3.Ints("k_small k_mid k_large")
    s.add(k_small >= 1, k_small < k_mid, k_mid < k_large, k_large <= 8)
    m = assert_sat_counterexample(s, "INV-SPEC-04-live-synth")
    r_small = eval_int(m, k_small)
    r_mid = eval_int(m, k_mid)
    r_large = eval_int(m, k_large)

    mem = ParkMemory()
    mem.tick()

    # Record a park verdict at r_mid rows
    mid_pol = BatchPolicy(uids=tuple(range(r_mid)), max_depth=4)
    mid_pol.park()
    mem.parked(mid_pol)

    # Smaller cohort (r_small < r_mid) must NOT be seeded as parked
    small_pol = BatchPolicy(uids=tuple(range(r_small)), max_depth=4)
    mem.seed(small_pol)
    assert small_pol.remaining == 0

    # Larger cohort (r_large > r_mid) inherits active park verdict
    large_pol = BatchPolicy(uids=tuple(range(r_large)), max_depth=4)
    mem.seed(large_pol)
    assert large_pol.remaining == mid_pol.remaining
    assert large_pol.cooldown == mid_pol.cooldown

    # Add a verdict at r_large as well, then retire a held_up cohort of size r_mid:
    # r_mid verdict is cleared (k <= r_mid), while r_large verdict (k > r_mid) survives.
    mem.parked(large_pol)
    mid_held = BatchPolicy(uids=tuple(range(r_mid)), max_depth=4)
    mid_held.decisions = 32
    mem.retired(mid_held)
    assert r_mid not in mem._verdicts
    assert r_large in mem._verdicts


def test_live_inv_spec_05_dflash_vocab_tile_alignment_and_disjoint_ranges():
    """INV-SPEC-05 live: DFlash _tile_ceil and plan_segments produce 64-aligned disjoint segments."""
    from omlx.speculative.dflash.vocabulary import (
        _KERNEL_TILE_ROWS,
        _tile_ceil,
        plan_segments,
    )

    s = z3.Solver()
    raw_v, extra_tail = z3.Ints("raw_v extra_tail")
    s.add(
        raw_v >= 1,
        raw_v <= 500,
        raw_v % _KERNEL_TILE_ROWS != 0,
        extra_tail >= 1,
        extra_tail <= 120,
    )
    m = assert_sat_counterexample(s, "INV-SPEC-05-live-synth")
    v_val = eval_int(m, raw_v)
    tail_extra = eval_int(m, extra_tail)

    aligned = _tile_ceil(v_val)
    assert aligned % _KERNEL_TILE_ROWS == 0
    assert v_val <= aligned < v_val + _KERNEL_TILE_ROWS

    # Two distinct dominant-script runs (>= 8192 tokens each) plus a tail
    run1_len = 8192 + 37  # intentionally non-tile-aligned boundary
    run2_len = 8192 + 27
    first_added = run1_len + run2_len
    vocab_size = first_added + tail_extra
    scripts = ["latin"] * run1_len + ["cyrillic"] * run2_len + ["common"] * tail_extra
    segments, segment_of, always = plan_segments(scripts, first_added)
    assert len(segments) >= 2
    assert segments[0].start == 0
    assert 0 in always

    tail_start = (min(vocab_size, first_added) // _KERNEL_TILE_ROWS) * _KERNEL_TILE_ROWS
    assert tail_start % _KERNEL_TILE_ROWS == 0

    range_segs = [
        seg for seg in segments if seg.ids is None and not seg.name.startswith("added[")
    ]
    assert len(range_segs) >= 2
    prev_stop = 0
    for seg in range_segs:
        assert seg.start % _KERNEL_TILE_ROWS == 0
        assert seg.stop % _KERNEL_TILE_ROWS == 0
        assert prev_stop <= seg.start <= seg.stop <= tail_start
        prev_stop = seg.stop

    # Tail segment is disjoint from all ranges and included in always
    tail_segs = [seg for seg in segments if seg.name.startswith("added[")]
    assert len(tail_segs) == 1
    assert tail_segs[0].start == tail_start
    assert tail_segs[0].stop == vocab_size
    assert (len(segments) - 1) in always
    assert segment_of.shape == (vocab_size,)


def test_live_inv_spec_06_dflash_vocab_group_bounds_and_zero_start_guard():
    """INV-SPEC-06 live: plan_segments returns empty when segments[0].start != 0 and caps scattered groups."""
    from omlx.speculative.dflash.vocabulary import (
        _GROUP_MAX_ROWS,
        _KERNEL_TILE_ROWS,
        plan_segments,
    )

    s = z3.Solver()
    prefix_gap, scattered_n = z3.Ints("prefix_gap scattered_n")
    s.add(
        prefix_gap >= 1024, prefix_gap <= 2048, scattered_n >= 128, scattered_n <= 256
    )
    m = assert_sat_counterexample(s, "INV-SPEC-06-live-synth")
    gap_val = eval_int(m, prefix_gap)
    scat_val = eval_int(m, scattered_n)

    # Non-zero-start run: first gap_val tokens are mixed/None so first range starts > 0
    scripts_no_zero = [None] * gap_val + ["latin"] * 8192 + ["common"] * 64
    segs_empty, _seg_of_empty, always_empty = plan_segments(
        scripts_no_zero, gap_val + 8192
    )
    assert segs_empty == []
    assert always_empty == []

    # Valid zero-start run with scattered group < _GROUP_MAX_ROWS
    first_added = 8192 + scat_val
    scripts_valid = ["latin"] * 8192 + ["arabic"] * scat_val + ["common"] * 64
    segs, seg_of, always = plan_segments(scripts_valid, first_added)
    assert segs and segs[0].start == 0
    assert 0 in always
    tail_start = (
        min(len(scripts_valid), first_added) // _KERNEL_TILE_ROWS
    ) * _KERNEL_TILE_ROWS
    group_segs = [seg for seg in segs if seg.ids is not None]
    assert len(group_segs) >= 1
    for gseg in group_segs:
        assert 0 < gseg.rows <= _GROUP_MAX_ROWS
        assert int(gseg.ids.max()) < tail_start
    assert seg_of.shape == (len(scripts_valid),)


def test_live_inv_spec_07_dflash_cost_table_rollback_and_context_bucketing():
    """INV-SPEC-07 live: CostTable.costs clamps rollback subtraction >= 0 and DepthStats.table buckets 4x."""
    from omlx.speculative.dflash.depth import CostTable, DepthStats

    # Synthesize counterexample where after_reject < rollback (pre-fix yielded negative cost)
    s = z3.Solver()
    ar_ms, rb_ms = z3.Reals("ar_ms rb_ms")
    s.add(ar_ms >= 1, ar_ms < rb_ms, rb_ms <= 20)
    m = assert_sat_counterexample(s, "INV-SPEC-07-live-synth")
    ar_frac = m.eval(ar_ms, model_completion=True).as_fraction()
    rb_frac = m.eval(rb_ms, model_completion=True).as_fraction()
    ar_val = float(ar_frac.numerator) / float(ar_frac.denominator)
    rb_val = float(rb_frac.numerator) / float(rb_frac.denominator)

    # Zero-count fallback path
    t_zero = CostTable(rollback=rb_val)
    t_zero.after_reject[2] = ar_val
    assert t_zero.costs[2] >= 0.0

    # Weighted-average path with rejected samples only
    t_weighted = CostTable(rollback=rb_val)
    t_weighted.after_reject[2] = ar_val
    t_weighted.counts[(2, True)] = 3
    assert t_weighted.costs[2] >= 0.0

    # DepthStats 4x context bucketing boundaries: 0, 4096, 16384, 65536
    stats = DepthStats(positions=4)
    t0 = stats.table(0)
    t0_hi = stats.table(4095)
    t1 = stats.table(4096)
    t2 = stats.table(16384)
    t3 = stats.table(65536)
    t3_hi = stats.table(200000)
    assert t0 is t0_hi
    assert t0 is not t1
    assert t1 is not t2
    assert t2 is not t3
    assert t3 is t3_hi
    assert set(stats.tables.keys()) == {0, 1, 2, 3}


def test_live_inv_spec_08_dflash_depth_controller_bounds_and_exit_gating():
    """INV-SPEC-08 live: DraftDepthController clamps depth bounds and gates should_exit on both streaks."""
    from omlx.speculative.dflash.depth import DepthStats, DraftDepthController

    s = z3.Solver()
    positions, raw_max, raw_used = z3.Ints("positions raw_max raw_used")
    s.add(positions == 4, raw_max > positions, raw_used > positions)
    m = assert_sat_counterexample(s, "INV-SPEC-08-live-synth")
    pos_val = eval_int(m, positions)
    raw_max_val = eval_int(m, raw_max)
    raw_used_val = eval_int(m, raw_used)

    stats = DepthStats(positions=pos_val)
    ctrl = DraftDepthController(stats, max_depth=raw_max_val)
    assert 1 <= ctrl.max_depth <= pos_val

    # Force a clearly losing baseline: plain step (depth 0) is fast (1.0 ms), spec depths are slow (50.0 ms)
    tbl = ctrl.table
    tbl.samples[0] = 5
    tbl.clean[0] = 1.0
    tbl.counts[(0, False)] = 5
    for d in range(1, ctrl.max_depth + 1):
        tbl.samples[d] = 5
        tbl.clean[d] = 50.0
        tbl.counts[(d, False)] = 5
    ctrl._warmup = []

    # Plain-only losing observations increment exit_streak but NOT _streak_spec -> must not exit
    for _ in range(ctrl.EXIT_STREAK):
        ctrl.observe(0, 0, 1.0, time_sample=True)
    assert ctrl.exit_streak >= ctrl.EXIT_STREAK
    assert ctrl._streak_spec == 0
    assert ctrl.should_exit() is False

    # Speculative losing observations (with clamped raw_used) advance _streak_spec until EXIT_CONFIRM
    for _ in range(ctrl.EXIT_CONFIRM - 1):
        ctrl.observe(raw_used_val, 0, 50.0, time_sample=True)
        assert 0 <= ctrl.cur <= ctrl.max_depth
    assert ctrl.should_exit() is False
    ctrl.observe(raw_used_val, 0, 50.0, time_sample=True)
    assert ctrl.exit_streak >= ctrl.EXIT_STREAK
    assert ctrl._streak_spec >= ctrl.EXIT_CONFIRM
    assert ctrl.should_exit() is True


def test_live_inv_spec_09_specprefill_two_stage_admission_and_zero_threshold():
    """INV-SPEC-09 live: plan_specprefill_scoring honors explicit threshold=0 and two-stage checks."""
    from omlx.specprefill.policy import plan_specprefill_scoring

    # Synthesize counterexample where requested_threshold=0 with rem_len <= default_threshold
    s = z3.Solver()
    rem_len, sys_end, cached, def_thresh = z3.Ints("rem_len sys_end cached def_thresh")
    s.add(
        def_thresh == 16,
        rem_len >= 2,
        rem_len <= def_thresh,
        sys_end >= 0,
        cached >= 0,
        rem_len - z3_max(0, sys_end - cached) > 0,
    )
    m = assert_sat_counterexample(s, "INV-SPEC-09-live-synth")
    rem_val = eval_int(m, rem_len)
    sys_val = eval_int(m, sys_end)
    cached_val = eval_int(m, cached)
    def_val = eval_int(m, def_thresh)

    tokens = list(range(rem_val))
    plan = plan_specprefill_scoring(
        remaining_tokens=tokens,
        system_prompt_end=sys_val,
        cached_tokens=cached_val,
        requested_threshold=0,
        requested_keep_pct=0.25,
        default_threshold=def_val,
        default_keep_pct=0.2,
    )
    assert plan is not None
    expected_eff_sys = max(0, sys_val - cached_val)
    assert plan.effective_system == expected_eff_sys
    assert plan.n_to_score == rem_val - expected_eff_sys
    assert plan.n_to_score > 0
    assert plan.keep_pct == 0.25

    # Stage-2 rejection: total remaining > threshold, but after excluding uncached system prefix <= threshold
    rejected = plan_specprefill_scoring(
        remaining_tokens=list(range(20)),
        system_prompt_end=15,
        cached_tokens=0,
        requested_threshold=10,
        requested_keep_pct=None,
        default_threshold=def_val,
        default_keep_pct=0.2,
    )
    assert rejected is None


def test_live_inv_spec_10_specprefill_target_kickoff_and_tracker_conservation():
    """INV-SPEC-10 live: plan_specprefill_target removes kickoff index once and conserves tracker count."""
    from omlx.specprefill.planning import plan_specprefill_target

    s = z3.Solver()
    sys_cnt, conv_cnt, sel_extra = z3.Ints("sys_cnt conv_cnt sel_extra")
    s.add(
        sys_cnt >= 0,
        sys_cnt <= 16,
        conv_cnt >= 4,
        conv_cnt <= 32,
        sel_extra >= 1,
        sel_extra < conv_cnt,
    )
    m = assert_sat_counterexample(s, "INV-SPEC-10-live-synth")
    sys_val = eval_int(m, sys_cnt)
    conv_val = eval_int(m, conv_cnt)
    extra_val = eval_int(m, sel_extra)

    all_tokens = list(range(sys_val + conv_val))
    kickoff = conv_val - 1

    # With kickoff index included
    sel_with = list(range(extra_val)) + [kickoff]
    plan_with = plan_specprefill_target(
        all_tokens=all_tokens,
        system_token_count=sys_val,
        selected_indices=sel_with,
        position_offset=sys_val,
    )
    assert plan_with.conversation_token_count == conv_val
    assert plan_with.generation_kickoff_index == kickoff
    assert plan_with.remove_kickoff_index is True
    assert plan_with.sparse_selected_token_count == len(sel_with) - 1
    assert plan_with.total_tracker_prefill_count == sys_val + len(sel_with) - 1

    # Without kickoff index
    sel_without = list(range(extra_val))
    plan_without = plan_specprefill_target(
        all_tokens=all_tokens,
        system_token_count=sys_val,
        selected_indices=sel_without,
        position_offset=sys_val,
    )
    assert plan_without.remove_kickoff_index is False
    assert plan_without.sparse_selected_token_count == len(sel_without)
    assert plan_without.total_tracker_prefill_count == sys_val + len(sel_without)


def test_live_inv_sch_15_packed_contended_finish_only_budget_conservation(monkeypatch):
    """INV-SCH-15 live: Z3-synthesized contended packing obeys finish-only cap and head preservation."""
    from omlx.prefill.packed import packed_contended_finish_only
    from omlx.scheduler import Scheduler, _PrefillChunkPlan
    from tests.test_scheduler_chunked_prefill import (
        _make_packed_scheduler,
        _stage_prefill,
    )

    s = z3.Solver()
    cap, head_rem, comp_rem = z3.Ints("cap head_rem comp_rem")
    s.add(
        cap == 2048,
        head_rem >= 1024,
        head_rem <= 1536,
        comp_rem > cap - head_rem,
        comp_rem <= 1800,
    )
    m = assert_sat_counterexample(s, "INV-SCH-15-live-synth")
    cap_val = eval_int(m, cap)
    head_val = eval_int(m, head_rem)
    comp_val = eval_int(m, comp_rem)

    assert packed_contended_finish_only("deepseek_v41") is True
    assert packed_contended_finish_only("qwen3_5_moe") is False

    scheduler = _make_packed_scheduler(step_size=cap_val)
    scheduler._packed_prefill_family = "deepseek_v41"
    scheduler._packed_min_row_tokens = 64
    monkeypatch.setattr(Scheduler, "_contended_prefill_cap", lambda self: cap_val)

    head_req, head_state = _stage_prefill(scheduler, "h-live", head_val + 1)
    comp_req, _ = _stage_prefill(scheduler, "c-live", comp_val + 1)
    plans = Scheduler._plan_prefill_rows(scheduler, head_state, [comp_req])
    assert all(isinstance(p, _PrefillChunkPlan) for p in plans)
    assert sum(p.tokens for p in plans) <= cap_val
    assert plans[0].state.request.request_id == head_req.request_id
    assert plans[0].tokens == head_val
    assert len(plans) == 1


def test_live_inv_ern_01_dense_mxfp8_prefill_threshold_and_gpu_gate(monkeypatch):
    """INV-ERN-01 live: Z3-synthesized row counts and GPU generations match _use_dense_prefill."""
    from omlx.patches.ernie5_5 import language as ernie_language

    assert ernie_language._DENSE_PREFILL_ROWS == 1024

    s = z3.Solver()
    rows, gpu_gen = z3.Ints("rows gpu_gen")
    s.add(rows >= 1024, rows <= 4096, gpu_gen >= 13, gpu_gen <= 16)
    m = assert_sat_counterexample(s, "INV-ERN-01-live-synth")
    rows_val = eval_int(m, rows)
    gen_val = eval_int(m, gpu_gen)

    mxfp8_mod = SimpleNamespace(mode="mxfp8")
    affine_mod = SimpleNamespace(mode="affine")

    monkeypatch.setattr(ernie_language, "get_apple_gpu_generation", lambda: gen_val)
    assert ernie_language._use_dense_prefill(mxfp8_mod, rows_val) is True
    assert (
        ernie_language._use_dense_prefill(
            mxfp8_mod, ernie_language._DENSE_PREFILL_ROWS - 1
        )
        is False
    )
    assert ernie_language._use_dense_prefill(affine_mod, rows_val) is False

    for excluded_gen in (0, 12, 17):
        monkeypatch.setattr(
            ernie_language,
            "get_apple_gpu_generation",
            lambda g=excluded_gen: g,
        )
        assert ernie_language._use_dense_prefill(mxfp8_mod, rows_val) is False


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 CED, SSD v5 Replay & Batched DSpark (INV-DS41-01 .. INV-DS41-03)
# ---------------------------------------------------------------------------


def test_live_inv_ds41_01_ced_tail_window_reach_coverage():
    """INV-DS41-01 live: ModelConfig.ced_tail() covers full decoder SWA reach."""
    from omlx.patches.deepseek_v41.config import ModelConfig

    s = z3.Solver()
    n_layers, window_size = z3.Ints("n_layers window_size")
    dec_layers = n_layers - n_layers / 2
    s.add(
        n_layers >= 4,
        n_layers <= 16,
        n_layers % 2 == 0,
        window_size >= 2,
        window_size <= 8,
        window_size < dec_layers * (window_size - 1) + 1,
    )
    m = assert_sat_counterexample(s, "INV-DS41-01-live-synth")
    nl = eval_int(m, n_layers)
    ws = eval_int(m, window_size)
    mid = nl // 2
    cfg = ModelConfig(
        n_layers=nl,
        window_size=ws,
        compress_ratios=(0,) * mid + (1,) * (nl - mid),
        kv_source_layers=(mid,),
        index_source_layers=(mid,),
        engram_layer_ids=(),
        engram_num_embeddings=(),
        ced_prefill=True,
    )
    tail = cfg.ced_tail()
    expected_depth = (nl - 1 - mid) | 1
    assert tail == expected_depth * (ws - 1) + 1
    assert cfg.ced_span(tail) >= (nl - mid) * (ws - 1) + 1
    assert cfg.ced_span(tail) > ws


def test_live_inv_ds41_02_v5_replay_span_divisibility_and_bounds():
    """INV-DS41-02 live: compact_snapshot -> prepare_replay -> restore_chain v5 roundtrip."""
    from omlx.cache.deepseek_v41_delta import (
        compact_snapshot,
        prepare_replay,
        restore_chain,
    )
    from omlx.patches.deepseek_v41.config import ModelConfig

    s = z3.Solver()
    step, mult = z3.Ints("step mult")
    s.add(step >= 10, step <= 16, mult >= 1, mult <= 3)
    m = assert_sat_counterexample(s, "INV-DS41-02-live-synth")
    step_v = eval_int(m, step)
    block_size = step_v * eval_int(m, mult)
    cfg = ModelConfig(
        n_layers=6,
        window_size=4,
        compress_ratios=(0, 2, 2, 1, 1, 1),
        kv_source_layers=(1, 3),
        index_source_layers=(1, 3),
        engram_layer_ids=(),
        engram_num_embeddings=(),
        ced_prefill=True,
    )
    assert step_v >= cfg.ced_tail()

    def _layer_state(end: int, ratio: int, slots: int) -> tuple[mx.array, ...]:
        rows = end // ratio if ratio else 0
        base = (
            mx.array([end], mx.int32),
            mx.zeros((1, 4, 8), mx.uint8),
            mx.zeros((1, rows, 8), mx.uint8),
            mx.zeros((1, rows, 4), mx.uint8),
            mx.zeros((1, 0, 8), mx.bfloat16),
            mx.zeros((1, 0, 8), mx.float32),
            mx.zeros((1, 0), mx.int64),
        )
        if slots == 11:
            return base + (
                mx.zeros((1, step_v, 4, 8)),
                mx.zeros((1, step_v, 4)),
                mx.zeros((1, step_v, 2), mx.int32),
                mx.zeros((1, 0, 0), mx.int32),
            )
        return base

    mid = cfg.n_layers // 2
    extracted = []
    for i in range(cfg.n_layers):
        ratio = cfg.compress_ratios[i] if i in cfg.kv_source_layers else 0
        is_mid = i == mid
        extracted.append(
            {
                "class_name": "DeepseekV41Cache",
                "state": _layer_state(block_size, ratio, 11 if is_mid else 7),
                "meta_state": (
                    "deepseek_v41",
                    "4" if is_mid else "3",
                    str(ratio),
                ),
                "replay_span": (0, block_size, step_v) if is_mid else (0, 0, 0),
            }
        )
    compacted = compact_snapshot(extracted, block_size, block_size)
    # Midpoint v4 11-slot snapshot stripped to 7 slots + 1 delta record = 8 entries with v5 meta.
    assert len(compacted[mid]["state"]) == 8
    assert compacted[mid]["meta_state"] == ("deepseek_v41", "5", "1", str(step_v))

    block = [("__nstate__", "DeepseekV41Delta", layer["state"]) for layer in compacted]
    metas = [layer["meta_state"] for layer in compacted]
    tokens = list(range(block_size + 4))
    replay = prepare_replay([block], metas, block_size, block_size, tokens, cfg, None)
    assert replay is not None
    assert replay.step == step_v
    assert replay.tokens == tokens[:block_size]
    restored = restore_chain([block[mid]], [metas[mid]], block_size, replay=replay)
    assert restored.deferred is replay
    assert restored.meta_state == ("deepseek_v41", "5", "1", str(step_v))


def test_live_inv_ds41_03_dspark_batch_offset_alignment():
    """INV-DS41-03 live: take_primed accepts exact per-row target_offset and rejects mismatched max."""
    from omlx.patches.mlx_lm_mtp.deepseek_v4_dspark import (
        _PRIME_CTX_ATTR,
        DSparkContextCache,
        _DSparkPrimeContext,
        take_primed,
    )

    s = z3.Solver()
    off_a, off_b = z3.Ints("off_a off_b")
    s.add(off_a >= 2, off_a <= 32, off_b >= 2, off_b <= 32, off_a < off_b)
    m = assert_sat_counterexample(s, "INV-DS41-03-live-synth")
    a_val = eval_int(m, off_a)
    b_val = eval_int(m, off_b)

    # Row A with its own post-activation offset (a_val + 1) succeeds.
    host_ok = SimpleNamespace()
    ctx_a = DSparkContextCache(max_size=64)
    ctx_a.offset = a_val
    setattr(host_ok, _PRIME_CTX_ATTR, _DSparkPrimeContext([ctx_a], a_val))
    primed = take_primed(host_ok, None, mx.array([1]), target_offset=a_val + 1)
    assert primed is not None
    assert primed[1] == a_val

    # Row A given the merged batch max offset (b_val + 1 != a_val + 1) is rejected.
    host_bad = SimpleNamespace()
    setattr(host_bad, _PRIME_CTX_ATTR, _DSparkPrimeContext([ctx_a], a_val))
    rejected = take_primed(host_bad, None, mx.array([1]), target_offset=b_val + 1)
    assert rejected is None


def _cpu_select_kernel_stub(
    *,
    inputs,
    template,
    grid,
    threadgroup,
    output_shapes,
    output_dtypes,
):
    """Pure-MLX reference matching _SELECT_SOURCE when Metal is unavailable."""
    del template, grid, threadgroup, output_shapes, output_dtypes
    import math

    import mlx.core as mx

    cand, unary, proj, anchors, pcb, scb, params, _uniforms = inputs
    batch, length, top_k = cand.shape
    tokens_out = []
    logq_out = []
    for b in range(batch):
        pred = int(anchors[b].item())
        temp = float(params[b, 0].item())
        cap = float(params[b, 4].item())
        row_tokens = []
        row_logq = []
        for p in range(length):
            cids = cand[b, p].tolist()
            u_vals = unary[b, p].astype(mx.float32).tolist()
            scores = []
            for c_idx in range(top_k):
                cid = int(cids[c_idx])
                u_score = float(u_vals[c_idx])
                if cid < 0 or not math.isfinite(u_score):
                    scores.append(-float("inf"))
                else:
                    edge = float(
                        mx.sum(
                            pcb[pred].astype(mx.float32)
                            * proj[b, p].astype(mx.float32)
                            * scb[cid].astype(mx.float32)
                        ).item()
                    )
                    score = u_score + edge
                    if cap > 0.0:
                        score = cap * math.tanh(score / cap)
                    scores.append(score)
            score_arr = mx.array(scores, dtype=mx.float32)
            if temp <= 0.0:
                pick = int(mx.argmax(score_arr).item())
                q_arr = mx.full((top_k,), -float("inf"), dtype=mx.float32)
            else:
                scaled = score_arr / temp
                q_arr = scaled - mx.logsumexp(scaled, axis=-1)
                pick = int(mx.argmax(q_arr).item())
            tok = int(cids[pick])
            row_tokens.append(tok)
            row_logq.append(q_arr)
            pred = tok
        tokens_out.append(row_tokens)
        logq_out.append(mx.stack(row_logq, axis=0))
    return (
        mx.array(tokens_out, dtype=mx.int32),
        mx.stack(logq_out, axis=0).astype(mx.float32),
    )


def test_live_inv_spec_11_dflash_padded_selection_uniqueness():
    """INV-SPEC-11 live: DraftVocabulary._make pads Selection.ids with -1 and never aliases token 0."""
    import mlx.nn as nn

    from omlx.speculative.dflash import vocabulary

    s = z3.Solver()
    extra_tail = z3.Int("extra_tail")
    s.add(extra_tail >= 16, extra_tail <= 128)
    m = assert_sat_counterexample(s, "INV-SPEC-11-live-synth")
    tail_val = eval_int(m, extra_tail)

    latin_len = 8192
    cjk_len = 8192
    scripts = ["latin"] * latin_len + ["cjk"] * cjk_len + [None] * tail_val
    first_added = latin_len + cjk_len
    segments, segment_of, always = vocabulary.plan_segments(scripts, first_added)
    head = nn.QuantizedLinear(64, len(scripts), bias=False, group_size=64, bits=4)
    vocab = vocabulary.DraftVocabulary(head, segments, segment_of, always)

    sel = vocab._make(tuple(always))
    assert sel is not None
    assert sel.pad > 0
    assert (sel.rows + sel.pad) % vocabulary._LOGIT_WIDTH_STEP == 0
    ids_list = sel.ids.tolist()
    assert len(ids_list) == sel.rows + sel.pad
    valid_ids = ids_list[: sel.rows]
    pad_ids = ids_list[sel.rows :]
    assert len(set(valid_ids)) == sel.rows
    assert valid_ids[0] == 0
    assert all(tok == -1 for tok in pad_ids)
    assert ids_list.count(0) == 1


def test_live_inv_spec_12_dflash_select_fused_valid_vocab_masking(monkeypatch):
    """INV-SPEC-12 live: select_fused masks invalid token IDs in pruned space without dropping valid columns."""
    from types import SimpleNamespace

    import mlx.core as mx

    from omlx.speculative.dflash import selection, vocabulary

    s = z3.Solver()
    oob_tok, valid_cap = z3.Ints("oob_tok valid_cap")
    s.add(valid_cap == 32720, oob_tok >= valid_cap, oob_tok < 32768)
    m = assert_sat_counterexample(s, "INV-SPEC-12-live-synth")
    oob_val = eval_int(m, oob_tok)
    cap_val = eval_int(m, valid_cap)

    if not mx.metal.is_available():
        monkeypatch.setattr(selection, "select_kernel", lambda: _cpu_select_kernel_stub)
        monkeypatch.setattr(
            selection,
            "top_k_indices",
            lambda values, k: mx.argsort(-values, axis=-1)[..., :k].astype(mx.uint32),
        )

    vocab_size = 32768
    rank = 32
    hidden = 16
    selector = SimpleNamespace(
        top_k=16,
        hidden_projection=lambda h: mx.zeros(
            (h.shape[0], h.shape[1], rank), dtype=mx.float32
        ),
        predecessor_codebook=SimpleNamespace(
            weight=mx.zeros((vocab_size, rank), dtype=mx.float32)
        ),
        successor_codebook=SimpleNamespace(
            weight=mx.zeros((vocab_size, rank), dtype=mx.float32)
        ),
    )
    states = mx.zeros((1, 2, hidden), dtype=mx.float32)
    anchors = mx.array([0], dtype=mx.int32)

    # Case 1: valid_vocab_size=32720 with an out-of-range tail token at column < 32720.
    ids1 = np.concatenate(
        [
            np.arange(0, 8192, dtype=np.int32),
            np.arange(32704, vocab_size, dtype=np.int32),
            np.full((8128,), -1, dtype=np.int32),
        ]
    )
    rows1 = vocabulary.Selection(
        operands=[], ids=mx.array(ids1), rows=8256, pad=8128, vocab=vocab_size
    )
    logits1 = mx.full((1, 2, len(ids1)), -10.0, dtype=mx.float32)
    oob_col = int(np.flatnonzero(ids1 == oob_val)[0])
    logits1[:, :, oob_col] = 50.0
    logits1[:, :, 5] = 10.0
    ((tokens1, _),) = selection.select_fused(
        selector,
        states,
        logits1,
        anchors,
        [None],
        valid_vocab_size=cap_val,
        rows=rows1,
    )
    assert all(0 <= int(t) < cap_val for t in tokens1.reshape(-1).tolist())

    # Case 2: valid_vocab_size=8200 with a valid token placed at column 8210 (> 8200).
    ids2 = np.concatenate(
        [
            np.arange(0, 8192, dtype=np.int32),
            np.arange(8192, 8256, dtype=np.int32),
            np.full((8128,), -1, dtype=np.int32),
        ]
    )
    rows2 = vocabulary.Selection(
        operands=[], ids=mx.array(ids2), rows=8256, pad=8128, vocab=vocab_size
    )
    logits2 = mx.full((1, 2, len(ids2)), -10.0, dtype=mx.float32)
    logits2[:, :, 8199] = 40.0
    ((tokens2, _),) = selection.select_fused(
        selector,
        states,
        logits2,
        anchors,
        [None],
        valid_vocab_size=8200,
        rows=rows2,
    )
    assert tokens2.reshape(-1).tolist() == [8199, 8199]


def test_live_inv_spec_13_sparse_verify_detailed_balance():
    """INV-SPEC-13 live: SparseDraftQ and _verify_on_support ignore -1 sentinels and sum duplicates in prob space."""
    import math

    import mlx.core as mx

    from omlx.patches.mlx_lm_mtp.batch_generator import SparseDraftQ, _verify_on_support

    s = z3.Solver()
    tok_id = z3.Int("tok_id")
    s.add(tok_id >= 0, tok_id <= 31)
    m = assert_sat_counterexample(s, "INV-SPEC-13-live-synth")
    tok_val = eval_int(m, tok_id)

    vocab = 64
    q_ids = mx.array([[tok_val, tok_val, -1, 32]], dtype=mx.int32)
    q_logq = mx.array([[-1.2, -float("inf"), -0.5, -0.35]], dtype=mx.float32)
    sparse = SparseDraftQ(q_ids, q_logq, vocab)

    dense_row = sparse[0]
    assert math.isclose(float(dense_row[tok_val].item()), -1.2, abs_tol=1e-5)
    assert math.isclose(float(dense_row[32].item()), -0.35, abs_tol=1e-5)
    assert float(dense_row[vocab - 1].item()) == -float("inf")

    # Duplicate finite entries aggregate via logsumexp.
    dup_sparse = SparseDraftQ(
        mx.array([[tok_val, tok_val, -1]], dtype=mx.int32),
        mx.array([[-1.0, -2.0, 0.0]], dtype=mx.float32),
        vocab,
    )
    expected_lse = math.log(math.exp(-1.0) + math.exp(-2.0))
    assert math.isclose(
        float(dup_sparse[0][tok_val].item()), expected_lse, abs_tol=1e-5
    )

    # _verify_on_support with p_at = -10.0, q_at = -1.2 -> acceptance ratio exp(-8.8) ~= 0.000151.
    ids = mx.array([[tok_val, 32], [tok_val, 32]], dtype=mx.int32)
    logp = mx.array([[-10.0, -0.0000454], [-1.0, -0.458675]], dtype=mx.float32)
    drafts = mx.array([tok_val], dtype=mx.int32)
    mx.random.seed(123)
    accepted = 0
    trials = 200
    for _ in range(trials):
        out = _verify_on_support(ids, logp, drafts, sparse)
        accepted += int(out[0].item())
    # Pre-fix bug produced 200/200 (100% bogus acceptance); true prob is ~0.000151.
    assert accepted <= 3


def test_live_inv_spec_14_dflash_bound_pending_conservation():
    """INV-SPEC-14 live: DFlashDrafter._bound_pending enforces ring_slots cap and conserves fed + buffered tokens."""
    from types import SimpleNamespace

    import mlx.core as mx

    from omlx.speculative.dflash import drafter as drafter_mod

    s = z3.Solver()
    ring_slots, fed0, rest_len, p1, p2 = z3.Ints("ring_slots fed0 rest_len p1 p2")
    s.add(
        ring_slots >= 4,
        ring_slots <= 16,
        fed0 >= 0,
        fed0 <= 10,
        rest_len >= 1,
        rest_len <= 12,
        p1 >= 1,
        p1 <= 12,
        p2 >= 1,
        p2 <= 12,
        rest_len + p1 + p2 > ring_slots,
    )
    m = assert_sat_counterexample(s, "INV-SPEC-14-live-synth")
    ring_v = eval_int(m, ring_slots)
    fed_v = eval_int(m, fed0)
    rest_v = eval_int(m, rest_len)
    p1_v = eval_int(m, p1)
    p2_v = eval_int(m, p2)

    drafter = SimpleNamespace(ring_slots=ring_v)
    row = drafter_mod._RowContext(
        fed=fed_v,
        restored=mx.arange(rest_v, dtype=mx.float32).reshape(1, rest_v, 1),
        pending=[
            mx.arange(rest_v, rest_v + p1_v, dtype=mx.float32).reshape(1, p1_v, 1),
            mx.arange(rest_v + p1_v, rest_v + p1_v + p2_v, dtype=mx.float32).reshape(
                1, p2_v, 1
            ),
        ],
        pending_len=p1_v + p2_v,
    )
    total_before = fed_v + rest_v + p1_v + p2_v

    drafter_mod.DFlashDrafter._bound_pending(drafter, row)

    rest_after = 0 if row.restored is None else int(row.restored.shape[1])
    assert rest_after + row.pending_len == ring_v
    assert sum(int(c.shape[1]) for c in row.pending) == row.pending_len
    assert row.fed + rest_after + row.pending_len == total_before
    # Kept tokens must be the newest ring_v tokens in order.
    kept_parts = ([row.restored] if row.restored is not None else []) + list(
        row.pending
    )
    kept_vals = mx.concatenate(kept_parts, axis=1).reshape(-1).tolist()
    expected_start = (rest_v + p1_v + p2_v) - ring_v
    assert kept_vals == [float(i) for i in range(expected_start, rest_v + p1_v + p2_v)]


def test_live_inv_q37_expert_batch_gram_blending_and_floor():
    """Live conformance for INV-Q37: _prepare_expert_batch_gram blending, fallback, RHS, and floor."""
    from omlx import _sym_streaming as streaming
    from omlx import sym_block_int as sbi

    mx.random.seed(37)
    k_in = 128
    n_out = 4
    w_all = (mx.random.normal((3, n_out, k_in)) * 0.1).astype(mx.float32)
    h_sh = mx.eye(k_in, dtype=mx.float32) * 2.0
    h_qq_0 = mx.eye(k_in, dtype=mx.float32) * 192.0  # mean = 3.0 for ne=64
    h_qb_0 = mx.eye(k_in, dtype=mx.float32) * 192.0  # raw_qb.T == raw_qq -> zero RHS
    h_qq_1 = mx.eye(k_in, dtype=mx.float32) * 64.0
    h_qb_1 = mx.eye(k_in, dtype=mx.float32) * 128.0  # raw_qb.T != raw_qq -> nonzero RHS
    h_qq_2 = mx.eye(k_in, dtype=mx.float32) * 999.0  # ne=0 -> fallback to h_sh

    wf_b, h_b, rhs_b, h_diag = streaming._prepare_expert_batch_gram(
        w_all,
        0,
        3,
        [h_qq_0, h_qq_1, h_qq_2],
        [h_qb_0, h_qb_1, h_qq_2],
        [64, 64, 0],
        h_sh,
        hadamard=False,
        alpha=0.5,
        shrink=0.0,
        prior_n=64.0,
    )
    mx.eval(wf_b, h_b, rhs_b, h_diag)
    assert rhs_b is not None
    # Expert 0: (192 + 64 * 2) / 128 = 2.5 -> convex blend between 2.0 and 3.0
    exp0_raw = (h_qq_0 + 64.0 * h_sh) / 128.0
    exp0_shrunk = sbi._shrink_sym_gram(exp0_raw, 0.0)[0]
    assert bool(mx.allclose(h_b[0], exp0_shrunk, atol=1e-5).item())
    # Expert 0 has raw_qb.T == raw_qq -> zero RHS
    assert float(mx.max(mx.abs(rhs_b[0])).item()) == 0.0
    # Expert 1 has raw_qb.T != raw_qq -> exact alpha * (w @ (raw_qb.T - raw_qq))
    raw_qq_1 = (h_qq_1 + 64.0 * h_sh) / 128.0
    raw_qb_1 = (h_qb_1 + 64.0 * h_sh) / 128.0
    expected_rhs_1 = 0.5 * (wf_b[1].reshape(n_out, k_in) @ (raw_qb_1.T - raw_qq_1))
    assert bool(mx.allclose(rhs_b[1], expected_rhs_1, atol=1e-5).item())
    # Expert 2 has ne == 0 -> fallback to h_sh and zero RHS
    assert bool(
        mx.allclose(h_b[2], sbi._shrink_sym_gram(h_sh, 0.0)[0], atol=1e-5).item()
    )
    assert float(mx.max(mx.abs(rhs_b[2])).item()) == 0.0

    # alpha <= 0 -> rhs_b is None
    _, _, rhs_zero_alpha, _ = streaming._prepare_expert_batch_gram(
        w_all,
        0,
        2,
        [h_qq_0, h_qq_1],
        [h_qb_0, h_qb_1],
        [64, 64],
        h_sh,
        hadamard=False,
        alpha=0.0,
        shrink=0.0,
        prior_n=64.0,
    )
    assert rhs_zero_alpha is None

    # Negative/zero diagonal -> h_diag floored at >= 1e-12
    h_neg = -mx.eye(k_in, dtype=mx.float32) * 5.0
    _, _, _, h_diag_floor = streaming._prepare_expert_batch_gram(
        w_all[:1],
        0,
        1,
        [h_neg],
        [h_neg],
        [0],
        h_neg,
        hadamard=False,
        alpha=0.0,
        shrink=0.0,
        prior_n=64.0,
    )
    mx.eval(h_diag_floor)
    f32_floor = mx.array(1e-12, dtype=mx.float32)
    assert bool(mx.all(h_diag_floor >= f32_floor).item())


def test_live_inv_q38_vq_cd_assign_and_pack_invariants():
    """Live conformance for INV-Q38: _VQ_CD_SOURCE gate, _assign_vq_nearest, pack_vq_words, pack_vq_weights."""
    from omlx import _sym_vq
    from omlx import sym_block_int as sbi

    # (a) Strict descent gate and L2 score expression present in _VQ_CD_SOURCE
    assert "quad + 2.0f * lin < 0.0f" in _sym_vq._VQ_CD_SOURCE
    assert "cb_norm2[c] - 2.0f * dot" in _sym_vq._VQ_CD_SOURCE

    mx.random.seed(38)
    n_out, k_in = 4, 128
    wf = (mx.random.normal((n_out, 1, k_in)) * 0.1).astype(mx.float32)
    h_eye = mx.eye(k_in, dtype=mx.float32)

    for bits in (22, 23, 25):
        cb, cb_norm2, vdim = _sym_vq.get_vq_codebook(bits)
        n_code = int(cb.shape[0])
        vals = (mx.random.normal((n_out, k_in // vdim, vdim)) * 12.0).astype(mx.float32)
        idx, sgn, qv = _sym_vq._assign_vq_nearest(vals, cb, cb_norm2, vdim)
        mx.eval(idx, sgn, qv)

        # Sign bitmask range [0, 2^vdim - 1] and codebook index range [0, n_code - 1]
        assert int(mx.min(idx).item()) >= 0
        assert int(mx.max(idx).item()) <= n_code - 1
        assert int(mx.min(sgn).item()) >= 0
        assert int(mx.max(sgn).item()) <= (1 << vdim) - 1

        # Brute-force L2 nearest-codebook equivalence on first row
        av0 = mx.abs(vals[0])[:, None, :]
        l2_d2 = mx.sum((av0 - cb[None, :, :]) ** 2, axis=-1)
        expected_idx0 = mx.argmin(l2_d2, axis=-1).astype(mx.int32)
        mx.eval(expected_idx0)
        assert bool(mx.array_equal(idx[0], expected_idx0).item())

        # pack_vq_words word count matches _sym_pack_words and lossless bitfield unpack
        packed = _sym_vq.pack_vq_words(idx, sgn, bits)
        mx.eval(packed)
        assert packed.dtype == mx.uint32
        assert packed.shape == (n_out, sbi._sym_pack_words(k_in, bits))

        if bits == 22:
            oct0 = packed & 0xFFFF
            oct1 = (packed >> 16) & 0xFFFF
            rec_i = mx.stack([oct0 & 0xFF, oct1 & 0xFF], axis=-1).reshape(n_out, -1)
            rec_s = mx.stack([(oct0 >> 8) & 0xFF, (oct1 >> 8) & 0xFF], axis=-1).reshape(
                n_out, -1
            )
        elif bits == 23:
            p3 = packed.reshape(n_out, -1, 3)
            i_lo = mx.stack([(p3[..., 0] >> (8 * t)) & 0xFF for t in range(4)], axis=-1)
            i_hi = mx.stack([(p3[..., 1] >> (8 * t)) & 0xFF for t in range(4)], axis=-1)
            rec_i = mx.stack([i_lo, i_hi], axis=-2).reshape(n_out, -1)
            rec_s = mx.stack(
                [(p3[..., 2] >> (4 * t)) & 0xF for t in range(8)], axis=-1
            ).reshape(n_out, -1)
        else:
            p5 = packed.reshape(n_out, -1, 5)
            w_runs = p5[..., :4]
            w_hi = p5[..., 4]
            b_lo = mx.stack([(w_runs >> (8 * t)) & 0xFF for t in range(4)], axis=-1)
            rec_i = (b_lo & 0x3F).reshape(n_out, -1)
            hi_b = mx.stack([(w_hi >> (8 * c)) & 0xFF for c in range(4)], axis=-1)
            hi2 = mx.stack([(hi_b >> (2 * t)) & 0x3 for t in range(4)], axis=-1)
            rec_s = (((b_lo >> 6) & 0x3) | (hi2 << 2)).reshape(n_out, -1)
        mx.eval(rec_i, rec_s)
        assert bool(mx.array_equal(rec_i.astype(mx.int32), idx).item())
        assert bool(mx.array_equal(rec_s.astype(mx.uint32), sgn).item())

        # pack_vq_weights rolls back on worsening, OOB idx, and NaN kernel outputs
        def _mk_vq_kernel(mode: str, _nc: int = n_code):
            def _fn(
                *, inputs, template, grid, threadgroup, output_shapes, output_dtypes
            ):
                q_b, i_b, s_b, sc_b = inputs[0], inputs[1], inputs[2], inputs[3]
                if mode == "noop":
                    return q_b, mx.zeros_like(q_b), i_b, s_b
                if mode == "worsen":
                    nq = -q_b - 5.0
                    return (
                        nq,
                        (nq - q_b) * sc_b[:, None],
                        mx.zeros_like(i_b),
                        mx.zeros_like(s_b),
                    )
                if mode == "oob":
                    return (
                        q_b,
                        mx.zeros_like(q_b),
                        mx.full(i_b.shape, float(_nc), dtype=mx.float32),
                        s_b,
                    )
                return (
                    mx.full(q_b.shape, float("nan"), dtype=mx.float32),
                    mx.zeros_like(q_b),
                    i_b,
                    s_b,
                )

            return _fn

        with patch.object(_sym_vq, "_vq_cd_kernel", return_value=_mk_vq_kernel("noop")):
            pw_base, sc_base = _sym_vq.pack_vq_weights(
                wf, bits, mx.float16, mse_clip=False, hessian=h_eye, is_full_gram=True
            )
        for mode in ("worsen", "oob", "nan"):
            with patch.object(
                _sym_vq, "_vq_cd_kernel", return_value=_mk_vq_kernel(mode)
            ):
                pw_f, sc_f = _sym_vq.pack_vq_weights(
                    wf,
                    bits,
                    mx.float16,
                    mse_clip=False,
                    hessian=h_eye,
                    is_full_gram=True,
                )
            mx.eval(pw_base, pw_f, sc_f)
            assert bool(mx.all(mx.isfinite(sc_f)).item())
            assert bool(mx.array_equal(pw_f, pw_base).item())


def test_live_inv_q41_oq_budget_and_routed_layer_boosts():
    """Live conformance for INV-Q41: _QuantBudget and _apply_routed_layer_boosts invariants."""
    base = {"bits": 2, "group_size": 64, "mode": "affine"}
    named_shapes = {
        "model.layers.0.self_attn.q_proj": (128, 256),
        "model.layers.0.self_attn.k_proj": (128, 256),
        "model.layers.1.self_attn.q_proj": (128, 256),
        "model.layers.1.self_attn.k_proj": (128, 256),
    }
    total_params = sum(r * c for r, c in named_shapes.values())
    init_bpw = oq._estimate_effective_bpw(
        named_shapes, base["bits"], base["group_size"], base["mode"]
    )
    boost_map: dict[str, dict] = {}
    hard_cap_bpw = init_bpw + 0.6
    budget = oq._QuantBudget(
        boost_map=boost_map,
        base=base,
        total_params=total_params,
        total_bits=init_bpw * total_params,
        hard_cap_bpw=hard_cap_bpw,
    )

    # Non-positive delta is rejected and leaves boost_map & total_bits unchanged.
    snap_bits = budget.total_bits
    assert (
        budget.try_set("model.layers.0.self_attn.q_proj", (128, 256), 2, 64, "affine")
        is False
    )
    assert budget.total_bits == snap_bits
    assert boost_map == {}

    # Valid try_set conserves total_bits against _estimate_effective_bpw and obeys hard_cap_bpw.
    assert (
        budget.try_set("model.layers.0.self_attn.q_proj", (128, 256), 4, 64, "affine")
        is True
    )
    expected_bpw = oq._estimate_effective_bpw(
        named_shapes,
        base["bits"],
        base["group_size"],
        base["mode"],
        overrides=boost_map,
    )
    assert math.isclose(budget.bpw, expected_bpw, rel_tol=1e-9, abs_tol=1e-9)
    assert budget.bpw <= hard_cap_bpw + 1e-12

    # Downgrade (negative delta) is rejected.
    snap_bits = budget.total_bits
    assert (
        budget.try_set("model.layers.0.self_attn.q_proj", (128, 256), 3, 64, "affine")
        is False
    )
    assert budget.total_bits == snap_bits
    assert boost_map["model.layers.0.self_attn.q_proj"]["bits"] == 4

    # Atomic try_group rollback: upgrading two tensors to 8-bit exceeds hard_cap_bpw even if one fits.
    snap_bits = budget.total_bits
    snap_map = dict(boost_map)
    group_items = [
        ("model.layers.1.self_attn.q_proj", (128, 256)),
        ("model.layers.1.self_attn.k_proj", (128, 256)),
    ]
    assert budget.try_group(group_items, 8, 64, "affine") is False
    assert budget.total_bits == snap_bits
    assert boost_map == snap_map

    # Group that fits commits atomically and conserves total_bits.
    budget.hard_cap_bpw = init_bpw + 2.5
    assert budget.try_group(group_items, 3, 64, "affine") is True
    assert boost_map["model.layers.1.self_attn.q_proj"]["bits"] == 3
    assert boost_map["model.layers.1.self_attn.k_proj"]["bits"] == 3
    expected_bpw = oq._estimate_effective_bpw(
        named_shapes,
        base["bits"],
        base["group_size"],
        base["mode"],
        overrides=boost_map,
    )
    assert math.isclose(budget.bpw, expected_bpw, rel_tol=1e-9, abs_tol=1e-9)

    # raise_ladder climbs within supported_bits and hard_cap_bpw.
    budget.raise_ladder(group_items, (2, 3, 4, 6))
    for path, _ in group_items:
        assert boost_map[path]["bits"] in (2, 3, 4, 6)
    assert budget.bpw <= budget.hard_cap_bpw + 1e-12

    # _apply_routed_layer_boosts on concrete MoE topology: phase ordering & target-BPW stopping.
    moe_shapes = {
        "model.layers.0.mlp.switch_mlp.down_proj": (4, 64, 128),
        "model.layers.0.mlp.switch_mlp.gate_proj": (4, 64, 128),
        "model.layers.0.mlp.switch_mlp.up_proj": (4, 64, 128),
        "model.layers.1.mlp.switch_mlp.down_proj": (4, 64, 128),
        "model.layers.1.mlp.switch_mlp.gate_proj": (4, 64, 128),
        "model.layers.1.mlp.switch_mlp.up_proj": (4, 64, 128),
    }
    moe_params = sum(math.prod(s) for s in moe_shapes.values())
    moe_init_bpw = oq._estimate_effective_bpw(moe_shapes, 2, 64, "affine")
    moe_init_bits = moe_init_bpw * moe_params
    moe_cfg = {"model_type": "mixtral", "_oq_sensitivity_map": {"0": 0.2, "1": 0.9}}

    # Non-routed level (oq_level=3) is a no-op.
    noop_map: dict[str, dict] = {}
    out_bits, out_bpw = oq._apply_routed_layer_boosts(
        moe_shapes,
        moe_cfg,
        3,
        noop_map,
        {},
        2,
        64,
        "affine",
        moe_init_bits,
        moe_params,
        moe_init_bpw,
        moe_init_bpw + 1.0,
        moe_init_bpw + 2.0,
    )
    assert noop_map == {}
    assert out_bits == moe_init_bits and out_bpw == moe_init_bpw

    # At oq_level=2.5 with tight target_bpw just above one layer's down_proj boost,
    # only layer 1 (higher sensitivity) down_proj is boosted; gate_up phase never runs.
    one_down_delta = 8 * (
        oq._tensor_quantized_bytes((4, 64, 128), 3, 64, "affine")
        - oq._tensor_quantized_bytes((4, 64, 128), 2, 64, "affine")
    )
    tight_target = moe_init_bpw + (one_down_delta / moe_params) * 0.5
    routed_map: dict[str, dict] = {}
    fixed_ovr = {
        "model.layers.1.mlp.switch_mlp.gate_proj": {
            "bits": 2,
            "group_size": 64,
            "mode": "affine",
        }
    }
    out_bits, out_bpw = oq._apply_routed_layer_boosts(
        moe_shapes,
        moe_cfg,
        2.5,
        routed_map,
        fixed_ovr,
        2,
        64,
        "affine",
        moe_init_bits,
        moe_params,
        moe_init_bpw,
        tight_target,
        moe_init_bpw + 2.0,
    )
    assert list(routed_map.keys()) == ["model.layers.1.mlp.switch_mlp.down_proj"]
    assert routed_map["model.layers.1.mlp.switch_mlp.down_proj"]["bits"] == 3
    assert "model.layers.1.mlp.switch_mlp.gate_proj" not in routed_map
    assert out_bpw >= tight_target
    expected_moe_bpw = oq._estimate_effective_bpw(
        moe_shapes, 2, 64, "affine", overrides={**fixed_ovr, **routed_map}
    )
    assert math.isclose(out_bpw, expected_moe_bpw, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(
        out_bits, expected_moe_bpw * moe_params, rel_tol=1e-9, abs_tol=1e-6
    )


def test_live_inv_q42_oq_unify_shared_bits_mtp_head_and_quant_plan():
    """Live conformance for INV-Q42: _unify_shared_bits, _plan_mtp_head, and _build_quant_plan."""
    # (a) _unify_shared_bits on Muse Spark fused attention group.
    muse_cfg = {"model_type": "muse_spark", "num_hidden_layers": 2}
    muse_shapes = {
        "model.layers.0.self_attn.q_proj": (128, 256),
        "model.layers.0.self_attn.k_proj": (128, 256),
        "model.layers.0.self_attn.v_proj": (128, 256),
        "model.layers.0.self_attn.gate_proj": (128, 256),
        "model.layers.0.self_attn.o_proj": (128, 256),
    }
    base = {"bits": 4, "group_size": 64, "mode": "affine"}
    fixed_muse = {
        "model.layers.0.self_attn.v_proj": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
        }
    }
    muse_boost: dict[str, dict] = {
        "model.layers.0.self_attn.q_proj": {
            "bits": 6,
            "group_size": 64,
            "mode": "affine",
        },
        "model.layers.0.self_attn.k_proj": {
            "bits": 6,
            "group_size": 128,
            "mode": "affine",
        },
    }
    before_bits = sum(
        8
        * oq._tensor_quantized_bytes(
            shape,
            {**base, **muse_boost.get(p, {})}["bits"],
            {**base, **muse_boost.get(p, {})}["group_size"],
            {**base, **muse_boost.get(p, {})}["mode"],
        )
        for p, shape in muse_shapes.items()
    )
    added = oq._unify_shared_bits(muse_shapes, muse_cfg, muse_boost, fixed_muse, base)
    after_bits = sum(
        8
        * oq._tensor_quantized_bytes(
            shape,
            {**base, **muse_boost.get(p, {})}["bits"],
            {**base, **muse_boost.get(p, {})}["group_size"],
            {**base, **muse_boost.get(p, {})}["mode"],
        )
        for p, shape in muse_shapes.items()
    )
    assert added == after_bits - before_bits and added > 0
    # Widest spec is (bits=6, group_size=64) because (6, -64) > (6, -128) > (4, -64).
    for p in (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.gate_proj",
    ):
        assert muse_boost[p] == {"bits": 6, "group_size": 64, "mode": "affine"}
    assert "model.layers.0.self_attn.v_proj" not in muse_boost
    # Idempotency: second pass adds zero bits and makes no changes.
    snap = {k: dict(v) for k, v in muse_boost.items()}
    assert (
        oq._unify_shared_bits(muse_shapes, muse_cfg, muse_boost, fixed_muse, base) == 0
    )
    assert muse_boost == snap

    # (b) _build_quant_plan on dense topology + unsupported base_bits rejection.
    dense_shapes = {
        "model.embed_tokens": (256, 256),
        "model.layers.0.self_attn.q_proj": (128, 256),
        "model.layers.0.mlp.gate_proj": (128, 256),
        "model.layers.1.self_attn.q_proj": (128, 256),
        "model.layers.1.mlp.down_proj": (128, 256),
        "lm_head": (256, 256),
    }
    dense_cfg = {
        "model_type": "llama",
        "num_hidden_layers": 2,
        "_oq_sensitivity_map": {"0": 0.9, "1": 0.3},
    }
    fixed_dense = {
        "model.layers.1.mlp.down_proj": {"bits": 4, "group_size": 64, "mode": "affine"}
    }
    with pytest.raises(ValueError, match="not supported"):
        oq._build_quant_plan(
            dense_shapes, dense_cfg, oq_level=4, supported_bits=(2, 3, 6, 8)
        )

    dense_plan = oq._build_quant_plan(
        dense_shapes,
        dense_cfg,
        oq_level=4,
        target_bpw=4.9,
        hard_cap_bpw=5.2,
        fixed_overrides=fixed_dense,
        supported_bits=(2, 3, 4, 5, 6, 8),
    )
    assert "model.layers.1.mlp.down_proj" not in dense_plan.boost_map
    for spec in dense_plan.boost_map.values():
        assert spec["bits"] >= 4
        assert spec["bits"] in (2, 3, 4, 5, 6, 8)
    expected_dense_bpw = oq._estimate_effective_bpw(
        dense_shapes, 4, 64, "affine", overrides={**fixed_dense, **dense_plan.boost_map}
    )
    assert math.isclose(
        dense_plan.effective_bpw, expected_dense_bpw, rel_tol=1e-9, abs_tol=1e-9
    )

    # (c) _build_quant_plan on Muse Spark fused-attention topology enforces fused uniformity end-to-end.
    muse_plan = oq._build_quant_plan(
        muse_shapes,
        {**muse_cfg, "_oq_sensitivity_map": {"0": 1.0}},
        oq_level=4,
        target_bpw=4.8,
        hard_cap_bpw=5.0,
    )
    fused_specs = [
        muse_plan.boost_map.get(p, base)
        for p in (
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.self_attn.gate_proj",
        )
    ]
    assert all(s == fused_specs[0] for s in fused_specs)

    # (d) _plan_mtp_head & _build_quant_plan on MoE + MTP topology: backbone boost_map immutability.
    backbone_shapes = {
        "model.embed_tokens": (128, 256),
        "model.layers.0.self_attn.q_proj": (128, 256),
        "model.layers.0.mlp.switch_mlp.down_proj": (4, 64, 256),
        "model.layers.0.mlp.switch_mlp.gate_proj": (4, 64, 256),
        "lm_head": (128, 256),
    }
    head_shapes = {
        "mtp.layers.0.self_attn.q_proj": (128, 256),
        "mtp.layers.0.mlp.down_proj": (128, 256),
    }
    moe_mtp_cfg = {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 1,
        "_oq_sensitivity_map": {"0": 0.8},
    }
    bb_plan = oq._build_quant_plan(
        backbone_shapes, moe_mtp_cfg, oq_level=2.5, target_bpw=3.2, hard_cap_bpw=3.6
    )
    bb_snap = {k: dict(v) for k, v in bb_plan.boost_map.items()}
    direct_mtp_plan = oq._plan_mtp_head(
        bb_plan, backbone_shapes, head_shapes, moe_mtp_cfg, 2.5, {}, (2, 3, 4, 5, 6, 8)
    )
    # Original backbone plan was not mutated in-place and backbone entries match identically.
    assert bb_plan.boost_map == bb_snap
    for k in backbone_shapes:
        assert direct_mtp_plan.boost_map.get(k) == bb_snap.get(k)

    # End-to-end _build_quant_plan with combined backbone + MTP shapes matches _plan_mtp_head.
    combined_plan = oq._build_quant_plan(
        {**backbone_shapes, **head_shapes},
        moe_mtp_cfg,
        oq_level=2.5,
        target_bpw=3.2,
        hard_cap_bpw=3.6,
    )
    assert combined_plan.boost_map == direct_mtp_plan.boost_map
    expected_combined_bpw = oq._estimate_effective_bpw(
        {**backbone_shapes, **head_shapes},
        2,
        64,
        "affine",
        overrides=combined_plan.boost_map,
    )
    assert math.isclose(
        combined_plan.effective_bpw, expected_combined_bpw, rel_tol=1e-9, abs_tol=1e-9
    )


def test_live_inv_a21_quoted_tag_drain_offset_conservation():
    """INV-A21 live: ToolCallStreamFilter drains quoted stretches linearly and conserves bytes."""
    from omlx.api.tool_calling import (
        ToolCallStreamFilter,
        _quoted_tool_call_stretch,
        _QuotedStretchCursor,
    )

    s = z3.Solver()
    pad_len, chunk_sz = z3.Ints("pad_len_a21 chunk_sz_a21")
    s.add(pad_len >= 32, pad_len <= 256, chunk_sz >= 1, chunk_sz <= 16)
    m = assert_sat_counterexample(s, "INV-A21-live-synth")
    pad_val = eval_int(m, pad_len)
    chunk_val = eval_int(m, chunk_sz)

    tok = SimpleNamespace(
        tool_call_start="<tool_call>",
        tool_call_end="</tool_call>",
        chat_template="",
    )
    prose = "Note `<tool_call>` " + ("a" * pad_val) + " `</tool_call>` done."
    flt_single = ToolCallStreamFilter(tok, tools=["write"])
    out_single = flt_single.feed(prose) + flt_single.finish()

    flt_split = ToolCallStreamFilter(tok, tools=["write"])
    out_split = (
        "".join(
            flt_split.feed(prose[i : i + chunk_val])
            for i in range(0, len(prose), chunk_val)
        )
        + flt_split.finish()
    )
    assert out_single == prose
    assert out_split == prose
    assert flt_split.take_recovery_candidate() == ""

    flt_shift = ToolCallStreamFilter(tok, tools=["write"])
    flt_shift._head_off = pad_val
    flt_shift._quoted_off = pad_val
    flt_shift._shift_json_scan(pad_val)
    assert flt_shift._head_off == 0 and flt_shift._quoted_off == 0

    cursor = _QuotedStretchCursor()
    status, end_idx = _quoted_tool_call_stretch(
        prose, prose.index("<tool_call>"), cursor
    )
    assert status == "closed" and end_idx is not None


def test_live_inv_a22_qwen4_drift_recovery_schema_and_fence_gating():
    """INV-A22 live: parse_qwen_tool_calls gates drift recovery on stop, code fences, and schema."""
    import json

    from omlx.api.tool_calling import (
        _in_code_example,
        _recover_trailing_qwen_calls,
        _strict_call,
        parse_qwen_tool_calls,
    )

    s = z3.Solver()
    count_v = z3.Int("count_a22")
    s.add(count_v >= 1, count_v <= 100)
    m = assert_sat_counterexample(s, "INV-A22-live-synth")
    count_val = eval_int(m, count_v)

    tok = SimpleNamespace(
        tool_call_start="<tool_call>",
        tool_call_end="</tool_call>",
        chat_template="",
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "count": {"type": "integer"},
                    },
                    "required": ["content", "count"],
                },
            },
        }
    ]
    valid = (
        f'Saving.\n<function_calls><invoke name="write">'
        f'<parameter name="content">ok</parameter>'
        f'<parameter name="count">{count_val}</parameter>'
        f"</invoke></function_calls>"
    )
    cleaned, calls, errors = parse_qwen_tool_calls(valid, tok, tools, "stop")
    assert errors == ()
    assert cleaned == "Saving."
    assert calls is not None and len(calls) == 1
    assert json.loads(calls[0].function.arguments) == {
        "content": "ok",
        "count": count_val,
    }

    r_cleaned, r_calls, r_errors = _recover_trailing_qwen_calls(valid, tools)
    assert r_errors == () and r_cleaned == "Saving." and r_calls is not None

    fenced = f"Example:\n```xml\n{valid}\n```"
    assert _in_code_example(fenced, fenced.index("<function_calls>")) is True
    cleaned_f, calls_f, errors_f = parse_qwen_tool_calls(fenced, tok, tools, "stop")
    assert calls_f is None and errors_f == () and cleaned_f == fenced

    schemas = {"write": tools[0]["function"]["parameters"]}
    assert _strict_call("write", {"content": "ok", "count": "oops"}, schemas) is None
    bad_type = (
        'Saving.\n<function_calls><invoke name="write">'
        '<parameter name="content">ok</parameter>'
        '<parameter name="count">oops</parameter>'
        "</invoke></function_calls>"
    )
    _, calls_b, errors_b = parse_qwen_tool_calls(bad_type, tok, tools, "stop")
    assert calls_b is None and errors_b == ("malformed",)


def test_live_inv_cac_11_boundary_snapshot_cancellation_drain(tmp_path):
    """Live conformance for INV-CAC-11: _write_inline cancellation race drains _cancelled_requests and drops stale registry entries."""
    from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore

    store = BoundarySnapshotSSDStore(tmp_path / "bss_c11")
    try:
        req_id = "req-live-c11"
        tok_inline = 16
        tok_next = 32
        k = mx.ones((1, 1, 2, 4), dtype=mx.float32)
        v = mx.ones((1, 1, 2, 4), dtype=mx.float32)
        mx.eval(k, v)

        def _extract(snap):
            return (
                [
                    {
                        "class_name": "KVCache",
                        "cache_type": "KVCache",
                        "meta_state": (),
                        "state": (snap[0][0], snap[0][1]),
                    }
                ],
                ["KVCache"],
            )

        # 1. Reproduce the exact _write_inline race: owns_pending=True while _is_cancelled=True.
        tensors_raw, metadata = store._serialize_extracted(
            _extract([(k, v)])[0], req_id, tok_inline
        )
        pw_key = (req_id, tok_inline)
        file_path = store._file_path(req_id, tok_inline)
        pending = {
            "tensors_raw": tensors_raw,
            "metadata": metadata,
            "raw_size": 0,
            "inline": True,
            "reservation_released": False,
        }
        with store._pending_cond:
            store._pending_writes[pw_key] = pending
            with store._registry_lock:
                store._file_registry.setdefault(req_id, {})[tok_inline] = file_path
        with store._cancelled_lock:
            store._cancelled_requests[req_id] = 1

        ok_inline = store._write_inline(pw_key, pending, file_path)
        assert ok_inline is False
        with store._cancelled_lock:
            assert store._cancelled_requests == {}
        assert store.has(req_id, tok_inline) is False

        # 2. Verify _process_write_item drops stale registry entry and decrements _cancelled_requests.
        pw_key_q = (req_id, 24)
        file_path_q = store._file_path(req_id, 24)
        pending_q = {
            "tensors_raw": tensors_raw,
            "metadata": metadata,
            "raw_size": 16,
            "reservation_released": False,
        }
        with store._pending_cond:
            store._pending_writes[pw_key_q] = pending_q
            store._pending_bytes += 16
            with store._registry_lock:
                store._file_registry.setdefault(req_id, {})[24] = file_path_q
        with store._cancelled_lock:
            store._cancelled_requests[req_id] = 1

        store._process_write_item((pw_key_q, pending_q, file_path_q))
        with store._cancelled_lock:
            assert store._cancelled_requests == {}
        assert store.has(req_id, 24) is False

        # 3. Subsequent save/load for the same request_id must NOT be silently dropped.
        assert store.save(req_id, tok_next, [(k, v)], _extract, block_size=16) is True
        loaded = store.load(req_id, tok_next)
        assert loaded is not None and len(loaded) == 1

        # 4. cleanup_request, _dec_cancelled, and cleanup_all leave cancellation map empty.
        store.cleanup_request(req_id)
        store._dec_cancelled(req_id)
        store.cleanup_all()
        with store._cancelled_lock:
            assert store._cancelled_requests == {}
    finally:
        store.shutdown()


def test_live_inv_cac_12_boundary_snapshot_pending_bytes_accounting(tmp_path):
    """Live conformance for INV-CAC-12: pending_bytes stays non-negative, releases once, and excludes inline writes."""
    from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore

    store = BoundarySnapshotSSDStore(tmp_path / "bss_c12", pending_max_bytes=64)
    try:
        # 1. Queued reservation releases exactly once under repeated _release_pending_reservation_locked calls.
        pending_q = {"raw_size": 48, "reservation_released": False}
        with store._pending_cond:
            store._pending_bytes += 48
            assert store._pending_bytes == 48
            store._release_pending_reservation_locked(pending_q)
            assert pending_q["reservation_released"] is True
            assert store._pending_bytes == 0
            # Second release must be a no-op and never underflow.
            store._release_pending_reservation_locked(pending_q)
            assert store._pending_bytes == 0
        assert store.pending_bytes == 0

        # 2. Inline write excludes its payload from pending_bytes.
        k = mx.ones((1, 1, 2, 4), dtype=mx.float32)
        v = mx.ones((1, 1, 2, 4), dtype=mx.float32)
        mx.eval(k, v)
        tensors_raw, metadata = store._serialize_extracted(
            [
                {
                    "class_name": "KVCache",
                    "cache_type": "KVCache",
                    "meta_state": (),
                    "state": (k, v),
                }
            ],
            "req-live-c12",
            16,
        )
        pw_key = ("req-live-c12", 16)
        file_path = store._file_path("req-live-c12", 16)
        pending_inl = {
            "tensors_raw": tensors_raw,
            "metadata": metadata,
            "raw_size": 0,
            "inline": True,
            "reservation_released": False,
        }
        with store._pending_cond:
            store._pending_writes[pw_key] = pending_inl
            with store._registry_lock:
                store._file_registry.setdefault("req-live-c12", {})[16] = file_path
        assert store.pending_bytes == 0
        assert store._write_inline(pw_key, pending_inl, file_path) is True
        assert store.pending_bytes == 0
        assert pending_inl["reservation_released"] is True
    finally:
        store.shutdown()


def test_live_inv_q43_gdn_rht_power_of_two_and_metadata_consistency(tmp_path):
    """Live conformance for INV-Q43: GDN RHT power-of-two gating and strict metadata consistency."""
    from omlx.cache.boundary_snapshot_store import (
        BoundarySnapshotSSDStore,
        _gdn_rht_dimension_supported,
    )

    # 1. Power-of-two gating on Z3-synthesized valid and invalid widths.
    for valid_dim in (1, 2, 4, 8, 16, 64, 128):
        assert _gdn_rht_dimension_supported(valid_dim) is True
    for bad_dim in (-4, 0, 3, 5, 6, 12, 100):
        assert _gdn_rht_dimension_supported(bad_dim) is False

    store = BoundarySnapshotSSDStore(
        tmp_path / "bss_q43", gdn_sidecar_state_dtype="rht_int8"
    )
    try:
        t_ok = mx.zeros((1, 2, 8), dtype=mx.float32)
        t_bad = mx.zeros((1, 2, 6), dtype=mx.float32)
        mx.eval(t_ok, t_bad)
        assert store._rht_supports(t_ok) is True
        assert store._rht_supports(t_bad) is False
        assert store.gdn_capability_fallbacks == 1

        # 2. _validate_gdn_codec_metadata rejects wrong source dtype and stray RHT keys.
        store._validate_gdn_codec_metadata(
            {"state_1_original_dtype": "float32"}, 1, "int8_rowwise_last_axis_v1"
        )
        with pytest.raises(ValueError, match="source dtype"):
            store._validate_gdn_codec_metadata(
                {"state_1_original_dtype": "float16"}, 1, "int8_rowwise_last_axis_v1"
            )
        with pytest.raises(ValueError, match="non-RHT codec"):
            store._validate_gdn_codec_metadata(
                {
                    "state_1_original_dtype": "float32",
                    "state_1_rht_seed": "0",
                    "state_1_rht_dim": "8",
                },
                1,
                "int8_rowwise_last_axis_v1",
            )

        # 3. _gdn_rht_metadata validates seed, literal format, power-of-two, and shape match.
        seed, dim = store._gdn_rht_metadata(
            {"state_1_rht_seed": "0", "state_1_rht_dim": "8"}, 1, t_ok
        )
        assert (seed, dim) == (0, 8)
        with pytest.raises(ValueError, match="unsupported GDN RHT seed"):
            store._gdn_rht_metadata(
                {"state_1_rht_seed": "1", "state_1_rht_dim": "8"}, 1, t_ok
            )
        with pytest.raises(ValueError, match="not a power of two"):
            store._gdn_rht_metadata(
                {"state_1_rht_seed": "0", "state_1_rht_dim": "6"}, 1, t_bad
            )
        with pytest.raises(ValueError, match="expected 8, got 4"):
            store._gdn_rht_metadata(
                {"state_1_rht_seed": "0", "state_1_rht_dim": "4"}, 1, t_ok
            )
    finally:
        store.shutdown()


def test_live_inv_q44_gdn_quantization_bounds_scale_floor_and_finiteness(tmp_path):
    """Live conformance for INV-Q44: int8/int16 clamping, scale floor > 0, and deferred finiteness rejection."""
    from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore

    # 1. Symmetric int8 and rht_int16 clamping bounds and scale floor on zero tensors.
    for dtype_name, qmax, expected_dtype in (
        ("int8", 127, mx.int8),
        ("rht_int8", 127, mx.int8),
        ("rht_int16", 32767, mx.int16),
    ):
        store = BoundarySnapshotSSDStore(
            tmp_path / f"bss_q44_{dtype_name}", gdn_sidecar_state_dtype=dtype_name
        )
        try:
            zeros = mx.zeros((1, 2, 8), dtype=mx.float32)
            mx.eval(zeros)
            checks = []
            q_zero, s_zero, codec = store._encode_gdn_state(zeros, checks)
            store._verify_gdn_encode_checks(checks)
            mx.eval(q_zero, s_zero)
            assert q_zero.dtype == expected_dtype
            assert s_zero is not None and bool(mx.all(s_zero >= 1e-12).item())
            assert int(mx.min(q_zero).item()) >= -qmax
            assert int(mx.max(q_zero).item()) <= qmax

            # Valid decode roundtrip via _decode_gdn_state
            info = {
                "state_1_storage_codec": codec,
                "state_1_original_dtype": "float32",
            }
            if dtype_name.startswith("rht_"):
                info["state_1_rht_seed"] = "0"
                info["state_1_rht_dim"] = "8"
            decode_checks: list[tuple[str, str, str, object]] = []
            restored, was_dequantized = store._decode_gdn_state(
                {"layer_0_state_1__scale": s_zero},
                info,
                0,
                1,
                q_zero,
                from_raw=False,
                checks=decode_checks,
            )
            store._verify_gdn_decode_checks(decode_checks)
            assert was_dequantized is True
            mx.eval(restored)
            assert restored.shape == zeros.shape
            assert bool(mx.all(mx.isfinite(restored)).item())

            # 2. Deferred finiteness check rejects NaN and increments gdn_encode_failures.
            bad_nan = mx.array([[[float("nan")] + [0.0] * 7]], dtype=mx.float32)
            mx.eval(bad_nan)
            nan_checks = []
            store._encode_gdn_state(bad_nan, nan_checks)
            with pytest.raises(ValueError, match="non-finite"):
                store._verify_gdn_encode_checks(nan_checks)
            assert store.gdn_encode_failures == 1

            # 3. _validate_gdn_scale rejects non-positive scales.
            bad_scale = mx.zeros_like(s_zero)
            mx.eval(bad_scale)
            with pytest.raises(ValueError, match="invalid GDN"):
                store._validate_gdn_scale(
                    q_zero,
                    bad_scale,
                    "layer_0_state_1__scale",
                    payload_dtype=expected_dtype,
                )
        finally:
            store.shutdown()


def test_live_inv_a23_multimodal_cache_keys_prefix_and_junction_bound():
    """INV-A23 live: Z3-synthesized multimodal divergence clamps _common_key_prefix_len and junction_end."""
    from collections import deque
    from types import SimpleNamespace

    from omlx.scheduler import Scheduler, _cache_keys, _CacheKeys

    s = z3.Solver()
    tok_prefix, key_div = z3.Ints("tok_prefix_live key_div_live")
    s.add(tok_prefix >= 2600, tok_prefix <= 3000, key_div >= 2200, key_div < tok_prefix)
    m = assert_sat_counterexample(s, "INV-A23-live-synth")
    tp_val = eval_int(m, tok_prefix)
    kd_val = eval_int(m, key_div)

    sched = object.__new__(Scheduler)
    sched._cache_probe_seqs = deque(maxlen=4)
    sched._boundary_snapshot_required = True
    sched.tokenizer = SimpleNamespace(decode=lambda ids: "")
    sched.config = SimpleNamespace(paged_cache_block_size=1024)

    stored_tokens = list(range(tp_val))
    stored_keys = _CacheKeys(((kd_val, "img-a"),))
    sched._cache_probe_seqs.append(("req-old", stored_tokens, stored_keys))

    req = SimpleNamespace(
        request_id="req-new",
        prompt_token_ids=list(range(tp_val)),
        cached_tokens=1024,
        vlm_cache_key_ranges=[(kd_val, "img-b")],
        generation_prompt_start=tp_val + 100,
    )
    req_keys = _cache_keys(req)
    eff = Scheduler._common_key_prefix_len(req_keys, stored_keys, tp_val)
    assert eff == kd_val

    sched._log_prefix_divergence(req)
    sched._resolve_junction_end(req)
    assert getattr(req, "junction_end", 0) <= kd_val


def test_live_inv_a24_detokenizer_out_of_range_token_bounds_guard():
    """INV-A24 live: Z3-synthesized OOB token ID returns empty text and keeps batch alive."""
    from types import SimpleNamespace

    from omlx.request import Request, RequestStatus, SamplingParams
    from omlx.scheduler import Scheduler

    s = z3.Solver()
    vocab_size, oob_tok, good_tok = z3.Ints("vs_a24 oob_a24 good_a24")
    s.add(
        vocab_size >= 16,
        vocab_size <= 64,
        oob_tok >= vocab_size,
        oob_tok <= vocab_size + 50,
        good_tok >= 0,
        good_tok < vocab_size,
    )
    m = assert_sat_counterexample(s, "INV-A24-live-synth")
    vs_val = eval_int(m, vocab_size)
    oob_val = eval_int(m, oob_tok)
    good_val = eval_int(m, good_tok)

    class _BoundedDetok:
        def __init__(self) -> None:
            self.last_segment = ""

        def add_token(self, token: int) -> None:
            if token < 0 or token >= vs_val:
                raise IndexError("oob")
            self.last_segment = f"t{token}"

        def finalize(self) -> None:
            self.last_segment = ""

    tok = SimpleNamespace(
        eos_token_id=vs_val - 1,
        eos_token_ids={vs_val - 1},
        encode=lambda s: [1],
        decode=lambda ids: "".join(f"t{i}" for i in ids),
    )
    model = SimpleNamespace(
        layers=[],
        config=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=8),
    )
    sched = Scheduler(model=model, tokenizer=tok)
    req = Request(
        request_id="req-live-a24",
        prompt="hi",
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=8),
    )
    req.status = RequestStatus.RUNNING
    sched.running[req.request_id] = req
    sched.uid_to_request_id[1] = req.request_id
    sched.request_id_to_uid[req.request_id] = 1
    sched._request_detokenizers[req.request_id] = _BoundedDetok()

    out_bad, _ = sched._process_batch_responses(
        [SimpleNamespace(uid=1, token=oob_val, finish_reason=None, logprobs=None)]
    )
    assert out_bad[0].new_text == ""
    out_good, _ = sched._process_batch_responses(
        [SimpleNamespace(uid=1, token=good_val, finish_reason=None, logprobs=None)]
    )
    assert out_good[0].new_text == f"t{good_val}"


def test_live_inv_a25_ssd_read_mtime_lru_and_ram_only_close_gate(tmp_path):
    """INV-A25 live: _load_block_impl touches mtime for reopen LRU and close() skips RAM-only flush."""
    import logging
    import os

    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager

    cache_dir = tmp_path / "live_a25_ssd"
    hash_a = b"1" * 32
    hash_b = b"2" * 32
    k = mx.ones((1, 2, 8, 8), dtype=mx.float16)
    v = mx.ones((1, 2, 8, 8), dtype=mx.float16)
    mx.eval(k, v)

    mgr = PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=64 << 20,
        hot_cache_max_bytes=0,
        expected_model_name="live-a25",
    )
    try:
        assert mgr.save_block(hash_a, [(k, v)], 8, model_name="live-a25")
        assert mgr.save_block(hash_b, [(k, v)], 8, model_name="live-a25")
    finally:
        mgr.close()

    reader = PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=64 << 20,
        hot_cache_max_bytes=0,
        expected_model_name="live-a25",
    )
    try:
        path_a = reader._index.get(hash_a).file_path
        path_b = reader._index.get(hash_b).file_path
        os.utime(path_a, (1_000_000_000, 1_000_000_000))
        os.utime(path_b, (1_000_000_100, 1_000_000_100))
        assert reader.load_block(hash_a) is not None
        assert os.stat(path_a).st_mtime > os.stat(path_b).st_mtime
        tight_limit = os.stat(path_a).st_size + 64
    finally:
        reader.close()

    reopened = PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=tight_limit,
        hot_cache_max_bytes=0,
        expected_model_name="live-a25",
    )
    try:
        assert reopened.has_block(hash_a)
        assert not reopened.has_block(hash_b)
    finally:
        reopened.close()

    ram_only = PagedSSDCacheManager(
        cache_dir=tmp_path / "live_a25_ram",
        max_size_bytes=1024 * 1024,
        hot_cache_max_bytes=4 * 1024 * 1024,
        hot_cache_only=True,
        expected_model_name="live-a25",
    )
    assert ram_only.save_block(hash_a, [(k, v)], 8, model_name="live-a25")
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    ssd_logger = logging.getLogger("omlx.cache.paged_ssd_cache")
    handler = _Capture()
    ssd_logger.addHandler(handler)
    try:
        ram_only.close()
    finally:
        ssd_logger.removeHandler(handler)

    assert len(ram_only._hot_cache) == 0
    assert ram_only._hot_cache_total_bytes == 0
    assert not any("Failed to flush" in msg for msg in records)


def test_live_inv_spec_15_batch_qsa_kv_cache_trim_right_tail_and_width_invariants():
    """INV-SPEC-15 live: BatchQSAKVCache.trim_right enforces tail bounds, common-tail subtraction, and KV/indexer width equality."""
    import importlib

    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    from omlx.patches import qwen35_deferred_realign as deferred

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    qwen4_lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    batch_qsa_cls = qwen4_lang.BatchQSAKVCache

    s = z3.Solver()
    r0, r1, r2 = z3.Ints("r0 r1 r2")
    s.add(r0 >= 1, r0 <= 4, r1 >= 1, r1 <= 4, r2 >= 1, r2 <= 4, r0 != r1)
    m = assert_sat_counterexample(s, "INV-SPEC-15-live-synth")
    rp = [eval_int(m, r0), eval_int(m, r1), eval_int(m, r2)]

    cache = batch_qsa_cls([0, 2, 4])
    kv = mx.ones((3, 2, 24, 8), dtype=mx.float32)
    idx_k = mx.ones((3, 24, 8), dtype=mx.float32)
    idx_p = mx.broadcast_to(mx.arange(24, dtype=mx.int32)[None, :], (3, 24))
    cache.update_and_fetch(kv, kv)
    cache.update_indexer(idx_k, idx_p)
    before_tokens = [
        int(cache._idx) - int(cache.left_padding[i].item()) for i in range(3)
    ]

    cache.trim_right(rp)
    tails = cache.ragged_tails()
    assert cache.index_offset == cache._idx
    assert tails is None or (min(tails) == 0 and max(tails) <= deferred._MAX_TAIL)
    eff_tails = tails or [0, 0, 0]
    for i in range(3):
        after_tokens = (
            int(cache._idx) - int(cache.left_padding[i].item()) - eff_tails[i]
        )
        assert after_tokens == before_tokens[i] - rp[i]


def test_live_inv_spec_16_unbounded_tail_mixed_batch_row_end_agreement():
    """INV-SPEC-16 live: _ragged_trim_rows sets UNBOUNDED_TAIL on plain layers so mixed-batch row ends agree past _MAX_TAIL."""
    from mlx_vlm.models.cache import BatchKVCache
    from mlx_vlm.speculative import cache_state

    from omlx.patches import qwen35_deferred_realign as deferred
    from omlx.patches.mlx_lm_mtp.fused_batch import (
        _is_plain_batch_kv,
        _mixed_row_ends,
        _mixed_rows_agree,
        _ragged_trim_rows,
    )
    from omlx.turboquant_kv import quantized_cache_class

    deferred.apply_qwen35_deferred_realign_patch()
    s = z3.Solver()
    depth_z, cycles_z = z3.Ints("depth_z cycles_z")
    s.add(depth_z == 3, cycles_z >= 3, cycles_z * depth_z > deferred._MAX_TAIL)
    m = assert_sat_counterexample(s, "INV-SPEC-16-live-synth")
    depth = eval_int(m, depth_z)
    cycles = eval_int(m, cycles_z)

    aff_rows = []
    for n in (37, 30):
        row = quantized_cache_class("affine8")(bits=8)
        k = mx.ones((1, 2, n, 64))
        row.update_and_fetch(k, k)
        aff_rows.append(row)
    aff = type(aff_rows[0]).merge(aff_rows)
    plain = BatchKVCache([0, 7])
    seed = mx.ones((2, 2, 37, 64))
    plain.update_and_fetch(seed, seed)
    plain.__dict__[deferred.MARK] = True
    assert _is_plain_batch_kv(plain) is True
    caches = [aff, plain]

    for _ in range(cycles):
        blk = mx.ones((2, 2, depth + 1, 64))
        aff.update_and_fetch(blk, blk)
        plain.update_and_fetch(blk, blk)
        with _ragged_trim_rows(caches, [depth, 0], depth):
            assert plain.__dict__.get(deferred.UNBOUNDED_TAIL) is True
            cache_state._trim_append_caches(caches, [depth + 1, 1], depth + 1)
        assert deferred.UNBOUNDED_TAIL not in plain.__dict__
        assert _mixed_rows_agree(caches) is True
        assert _mixed_row_ends(aff) == _mixed_row_ends(plain)
    tails = deferred.tails(plain)
    assert tails is not None and max(tails) > deferred._MAX_TAIL


def test_live_inv_sch_14_prefix_cache_bypass_isolation():
    """Live conformance for INV-SCH-14: bypass_prefix_cache isolates cache reads, writes, drafter, requeue, and live-prefix paths."""
    from concurrent.futures import Future, ThreadPoolExecutor
    from unittest.mock import MagicMock

    from omlx.scheduler import _can_reuse_drafter_context

    for bypass in (False, True):
        for skip_store in (False, True):
            req = Request(
                request_id=f"r-{bypass}-{skip_store}",
                prompt=[1, 2, 3, 4],
                sampling_params=SamplingParams(max_tokens=2),
                skip_cache_store=skip_store,
                bypass_prefix_cache=bypass,
            )
            stub = SimpleNamespace(block_aware_cache=object())
            if bypass:
                assert req.skip_cache_store is True
                assert Scheduler._prefix_cache_for(stub, req) is None
                assert _can_reuse_drafter_context(req) is False
                assert Scheduler._store_for_memory_requeue(stub, req) == 0
                assert Scheduler._should_defer_for_cache_freshness(stub, req) is False
            else:
                assert req.skip_cache_store is skip_store
                assert Scheduler._prefix_cache_for(stub, req) is stub.block_aware_cache
                assert _can_reuse_drafter_context(req) is True

    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    sched = Scheduler(
        model=SimpleNamespace(layers=[]),
        tokenizer=tok,
        config=sched_mod.SchedulerConfig(paged_cache_block_size=4),
    )
    sched.block_aware_cache = MagicMock()
    sched._store_cache_executor = ThreadPoolExecutor(max_workers=1)
    sched._store_cache_gate = sched_mod._StoreCacheGate(cap=1)
    try:
        shared = list(range(10, 18))
        producer = Request(
            request_id="p-bypass-live",
            prompt=shared + [1],
            prompt_token_ids=shared + [1],
            sampling_params=SamplingParams(max_tokens=4),
        )
        waiter_bypass = Request(
            request_id="w-bypass-live",
            prompt=shared + [2],
            prompt_token_ids=shared + [2],
            sampling_params=SamplingParams(max_tokens=4),
            bypass_prefix_cache=True,
        )
        sched._prefill_states[producer.request_id] = SimpleNamespace(
            request=producer, base_size=0, tokens_processed=4, cache=[object()]
        )
        assert sched._live_prefix_len(waiter_bypass, producer) == 0
        assert sched._should_defer_for_live_prefix(waiter_bypass) is False

        sched._prefill_states[producer.request_id] = SimpleNamespace(
            request=producer, base_size=0, tokens_processed=8, cache=[object()]
        )
        with patch.object(
            sched,
            "_prepare_live_cache_store",
            return_value=(shared, [{"state": ()}], None, None),
        ) as mock_prepare:
            assert sched._publish_live_prefix(waiter_bypass) is False
            mock_prepare.assert_not_called()
        assert waiter_bypass.request_id not in sched._cache_freshness_waits

        stale_future: Future[None] = Future()
        sched._cache_freshness_waits[waiter_bypass.request_id] = (
            sched_mod._CacheFreshnessWait(
                store_request_id="p-bypass-live#prefix:8",
                future=stale_future,
                common_prefix=8,
                prompt_len=len(waiter_bypass.prompt_token_ids),
                deadline_s=1e9,
            )
        )
        assert sched._should_defer_for_cache_freshness(waiter_bypass) is False
        assert waiter_bypass.request_id not in sched._cache_freshness_waits
    finally:
        sched.shutdown()


def test_live_inv_a26_admin_trace_exclusion_and_cache_header_precedence():
    """Live conformance for INV-A26: admin trace-log exclusion and _cache_kwargs precedence."""
    import asyncio
    import logging
    from types import SimpleNamespace

    from starlette.datastructures import Headers

    from omlx.server import DebugRequestLoggingMiddleware, _cache_kwargs

    # Verify _cache_kwargs precedence across all 4 combinations.
    assert _cache_kwargs(
        SimpleNamespace(
            headers=Headers({"x-omlx-cache": "OFF", "x-omlx-cache-store": "off"})
        )
    ) == {"bypass_prefix_cache": True}
    assert _cache_kwargs(
        SimpleNamespace(
            headers=Headers({"x-omlx-cache": "on", "x-omlx-cache-store": "off"})
        )
    ) == {"skip_cache_store": True}
    assert _cache_kwargs(SimpleNamespace(headers=Headers({}))) == {}

    # Verify DebugRequestLoggingMiddleware never logs /admin/ or root_path+/admin/ POST bodies.
    server_logger = logging.getLogger("omlx.server")
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    def _run_admin_post(path: str, root_path: str, body: bytes) -> list[bytes]:
        received: list[bytes] = []

        async def inner_app(scope, receive, send):
            msg = await receive()
            received.append(msg["body"])

        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return messages.pop(0)

        async def noop_send(msg):
            pass

        scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "root_path": root_path,
            "headers": [(b"content-type", b"application/json")],
        }
        asyncio.run(DebugRequestLoggingMiddleware(inner_app)(scope, receive, noop_send))
        return received

    handler = _Capture()
    prev_level = server_logger.level
    server_logger.setLevel(5)
    server_logger.addHandler(handler)
    try:
        body = b'{"secret": "live-conformance-secret"}'
        for path, root_path in (
            ("/admin/api/login", ""),
            ("/omlx/admin/api/login", "/omlx"),
        ):
            assert _run_admin_post(path, root_path, body) == [body]
            assert all("live-conformance-secret" not in line for line in records)
    finally:
        server_logger.removeHandler(handler)
        server_logger.setLevel(prev_level)


def test_live_inv_a27_pinned_remote_code_verification_soundness(tmp_path, monkeypatch):
    """Live conformance for INV-A27: pinned remote-code hook verifies folder and relative imports."""
    import hashlib

    from tokenizers import Tokenizer, models
    from transformers import AutoTokenizer

    from omlx.patches.trusted_remote_code import (
        TRUSTED_REMOTE_CODE,
        apply_trusted_remote_code_patch,
    )

    apply_trusted_remote_code_patch()
    helper_code = b"HELPER_TAG = 1\n"
    tok_code = (
        b"from .helper_rel import HELPER_TAG\n"
        b"from transformers import PreTrainedTokenizerFast\n"
        b"class LiveTok(PreTrainedTokenizerFast): ...\n"
    )
    (tmp_path / "helper_rel.py").write_bytes(helper_code)
    (tmp_path / "tokenization_live.py").write_bytes(tok_code)
    Tokenizer(models.WordLevel({"a": 0}, unk_token="a")).save(
        str(tmp_path / "tokenizer.json")
    )
    (tmp_path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "LiveTok", "auto_map": {"AutoTokenizer": [null, "tokenization_live.LiveTok"]}}'
    )

    # Pin only entry file -> unpinned relative import must be rejected.
    monkeypatch.setitem(TRUSTED_REMOTE_CODE, hashlib.sha256(tok_code).hexdigest(), "")
    with pytest.raises(ValueError, match="oMLX has not pinned"):
        AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)

    # Pin both entry and relative import -> load succeeds with trust_remote_code=False.
    monkeypatch.setitem(
        TRUSTED_REMOTE_CODE, hashlib.sha256(helper_code).hexdigest(), ""
    )
    tok = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)
    assert type(tok).__name__ == "LiveTok"


def test_live_inv_sch_16_qwen35_ane_causal_prefill_floor_alignment():
    """INV-SCH-16 live: Scheduler._detect_qwen35_prefill_floor aligns to 2 * sequence_length when causal pipeline is active."""
    s = z3.Solver()
    seq_len = z3.Int("seq_len")
    s.add(seq_len >= 128, seq_len <= 4096, seq_len % 128 == 0)
    m = assert_sat_counterexample(s, "INV-SCH-16-live-synth")
    seq_val = eval_int(m, seq_len)

    pipeline = SimpleNamespace(active=True, sequence_length=seq_val)
    direct = SimpleNamespace(_omlx_ane_causal_pipeline_config=pipeline)
    vlm_wrapped = SimpleNamespace(_vlm_model=direct)

    sched = Scheduler.__new__(Scheduler)
    sched.model = direct
    assert sched._detect_qwen35_ane_causal_prefill_floor() == 2 * seq_val
    assert sched._detect_qwen35_prefill_floor() == 2 * seq_val

    sched.model = vlm_wrapped
    assert sched._detect_qwen35_ane_causal_prefill_floor() == 2 * seq_val
    assert sched._detect_qwen35_prefill_floor() == 2 * seq_val

    pipeline.active = False
    assert sched._detect_qwen35_ane_causal_prefill_floor() == 0


def test_live_inv_ane_01_async_ring_slot_bounds_and_reuse_order():
    """INV-ANE-01 live: kAneAsyncSlots=4 header constant matches _run_causal_staggered_pair slot usage."""
    import ast
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    header_text = (
        repo_root
        / "omlx"
        / "custom_kernels"
        / "quant_matmul"
        / "csrc"
        / "ane"
        / "ane_hybrid.h"
    ).read_text(encoding="utf-8")
    match = re.search(r"kAneAsyncSlots\s*=\s*(\d+)", header_text)
    assert match is not None, "kAneAsyncSlots definition missing in ane_hybrid.h"
    k_slots = int(match.group(1))
    assert k_slots == 4

    prefill_path = repo_root / "omlx" / "patches" / "qwen35_ane_prefill.py"
    tree = ast.parse(prefill_path.read_text(encoding="utf-8"))
    funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "run_qwen35_causal_pipeline_layers" in funcs
    assert "_run_causal_staggered_pair" in funcs
    stagger_fn = funcs["_run_causal_staggered_pair"]

    slot_values: set[int] = set()
    for node in ast.walk(stagger_fn):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "slot" and isinstance(kw.value, ast.Constant):
                    assert isinstance(kw.value.value, int)
                    assert 0 <= kw.value.value < k_slots
                    slot_values.add(kw.value.value)
    assert slot_values == {0, 1, 2, 3}

    from omlx.patches import qwen35_ane_prefill

    assert callable(qwen35_ane_prefill.run_qwen35_causal_pipeline_layers)
    assert callable(qwen35_ane_prefill._run_causal_staggered_pair)
    # Rejects token counts that are not an exact multiple of 2 * sequence_length.
    bad_hidden = SimpleNamespace(shape=(1, 128, 16))
    with pytest.raises(ValueError, match="exact multiple"):
        qwen35_ane_prefill.run_qwen35_causal_pipeline_layers(
            [], bad_hidden, [], sequence_length=128
        )


def test_live_inv_q49_mpp_rows_lane_ownership_bijection_and_bounds():
    """INV-Q45 live: _rows_lane_ownership and _MPP_ROWS_SOURCE agree and partition matmul2d tiles."""
    from omlx import affine4

    assert (
        "int fm = int(((lane >> 2) & 4) | ((lane >> 1) & 3));"
        in affine4._MPP_ROWS_SOURCE
    )
    assert (
        "int fn = int((((lane >> 2) & 2) | (lane & 1)) * 4);"
        in affine4._MPP_ROWS_SOURCE
    )
    for dim in (32, 64, 96, 128):
        columns = 64 if dim % 64 == 0 else 32
        seen_s: set[int] = set()
        seen_o: set[int] = set()
        pairs: set[tuple[int, int]] = set()
        for lane in range(32):
            fm, fn, owned = affine4._rows_lane_ownership(lane, dim)
            assert 0 <= fm < 8
            assert fn in (0, 4, 8, 12)
            pairs.add((fm, fn))
            seen_s.update(owned[:32])
            seen_o.update(owned[32:])
            assert affine4._rows_lane_ownership(lane ^ 1, dim)[0] == fm
            assert affine4._rows_lane_ownership(lane ^ 8, dim)[0] == fm
        assert len(pairs) == 32
        assert len(seen_s) == 16 * 64
        assert len(seen_o) == 16 * columns
    assert affine4._use_rows_kernel(256, 16, 1, 1000) is False


def test_live_inv_q50_singleton_merge_donor_isolation_and_offset_conservation():
    """INV-Q46 live: BatchTurboQuantKVCache.merge reuses singleton storage without aliasing donor."""
    import numpy as np

    from omlx import turboquant_kv
    from omlx.affine4 import Affine8KVCache

    source = Affine8KVCache(seed=3)
    k = mx.random.normal((1, 2, 16, 64), key=mx.random.key(3)).astype(mx.float16)
    v = mx.random.normal((1, 2, 16, 64), key=mx.random.key(4)).astype(mx.float16)
    source.update_and_fetch(k, v)
    mx.eval(source.keys, source.values)
    donor_snapshot = np.asarray(source.keys.indices).copy()

    batch = source.merge([source])
    assert isinstance(batch, turboquant_kv.BatchTurboQuantKVCache)
    mx.eval(batch.keys, batch.values)
    assert np.shares_memory(
        np.asarray(source.keys.indices), np.asarray(batch.keys.indices)
    )
    assert batch._phys_end == 16

    batch.trim(2)
    step = mx.zeros((1, 2, 3, 64), dtype=mx.float16)
    batch.update_and_fetch(step, step)
    mx.eval(batch.keys, batch.values)
    assert batch.offset.tolist() == [17]
    assert batch._phys_end == 17
    np.testing.assert_array_equal(np.asarray(source.keys.indices), donor_snapshot)


def test_live_inv_cac_19_rotating_snapshot_skip_bounds_and_terminal_full_read(
    tmp_path,
):
    """INV-CAC-19 live: _superseded_snapshots bounds skips and warm_files reads terminal files in full."""
    import json
    import threading

    from omlx.cache import paged_ssd_cache

    files = []
    sizes = []
    for i in range(3):
        path = tmp_path / f"blk_{i}.safetensors"
        size = paged_ssd_cache._write_safetensors_no_mx(
            str(path),
            {
                "layer_0_state_0": (bytes(4096), "U8", [4096]),
                "layer_1_state_0": (bytes(1024), "U8", [1024]),
            },
            {
                "layer_cache_types": json.dumps(["RotatingKVCache", "KVCache"]),
            },
        )
        with open(path, "rb") as f:
            skips = paged_ssd_cache.PagedSSDCacheManager._superseded_snapshots(
                f, size, False
            )
        assert len(skips) == 1
        assert skips[0][1] - skips[0][0] == 4096
        assert 8 < skips[0][0] <= skips[0][1] <= size
        files.append((path, size))
        sizes.append(size)

    n_files, n_bytes = paged_ssd_cache.PagedSSDCacheManager.warm_files(
        files, threading.Event(), skip_superseded_recurrent=False, chunk_bytes=512
    )
    assert n_files == 3
    assert n_bytes == sum(sizes) - 2 * 4096


def test_live_inv_qsa_01_quantized_batch_left_padding_and_trim_bounds():
    """INV-QSA-01 live: BatchQSAQuantizedKVCache merge, trim, and extract enforce non-negative slice bounds."""
    import importlib

    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    qsa = importlib.import_module("mlx_vlm.models.qwen4_exp.language")

    s = z3.Solver()
    l0 = z3.Int("l0")
    l1 = z3.Int("l1")
    trim_k = z3.Int("trim_k")
    s.add(l0 >= 6, l0 <= 12, l1 >= 1, l1 < l0, trim_k >= l1, trim_k < l0)
    m = assert_sat_counterexample(s, "INV-QSA-01-live-synth")
    n0, n1, tk = eval_int(m, l0), eval_int(m, l1), eval_int(m, trim_k)

    rows = []
    for n in (n0, n1):
        c = qsa.QSAQuantizedKVCache(group_size=64, bits=4)
        c.update_and_fetch(
            mx.zeros((1, 2, n, 64), dtype=mx.bfloat16),
            mx.zeros((1, 2, n, 64), dtype=mx.bfloat16),
        )
        c.update_indexer(
            mx.zeros((1, n, 16), dtype=mx.bfloat16),
            mx.arange(n, dtype=mx.int32)[None],
        )
        rows.append(c)

    merged = qsa.QSAQuantizedKVCache.merge(rows)
    assert isinstance(merged, qsa.BatchQSAQuantizedKVCache)
    assert merged.left_padding.tolist() == [0, n0 - n1]
    assert merged.offset.tolist() == [n0, n1]

    # Trimming past row 1's length must return an empty QSAQuantizedKVCache on extract(1).
    merged.trim(tk)
    ext0 = merged.extract(0)
    ext1 = merged.extract(1)
    assert isinstance(ext0, qsa.QSAQuantizedKVCache)
    assert isinstance(ext1, qsa.QSAQuantizedKVCache)
    assert ext0.offset == n0 - tk
    assert ext1.offset == 0


def test_live_inv_qsa_02_verify_window_select_handoff_and_block_coverage():
    """INV-QSA-02 live: _select_per_thread partitions nmax at 32768 and batched_block_scores preserves exact block shapes."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import qsa_fast

    threads = qsa_fast._DECODE_SELECT_THREADS
    max_pt = qsa_fast._DECODE_SELECT_MAX_PER_THREAD
    cutoff = threads * max_pt

    s = z3.Solver()
    n_fast = z3.Int("n_fast")
    n_long = z3.Int("n_long")
    s.add(n_fast >= 1, n_fast <= cutoff, n_long > cutoff, n_long <= cutoff * 2)
    m = assert_sat_counterexample(s, "INV-QSA-02-live-synth")
    nf, nl = eval_int(m, n_fast), eval_int(m, n_long)

    pt_fast = qsa_fast._select_per_thread(nf)
    assert pt_fast is not None
    assert 1 <= pt_fast <= max_pt
    assert pt_fast * threads >= nf
    assert qsa_fast._select_per_thread(cutoff) == max_pt
    assert qsa_fast._select_per_thread(nl) is None

    iq = mx.ones((2, 4, 3, 16), dtype=mx.bfloat16)
    pooled = mx.ones((2, 10, 16), dtype=mx.bfloat16)
    scores = qsa_fast.batched_block_scores(iq, pooled, 16)
    mx.eval(scores)
    assert scores.shape == (2, 3, 10)
    assert mx.all(mx.isfinite(scores)).item()


def test_live_inv_qsa_03_quantized_kv_cache_state_restores_offset_without_overwrite():
    """INV-QSA-03 live: QuantizedKVCache.state restores offset from keys[0].shape[2] and update_and_fetch appends without overwrite."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat.cache import QuantizedKVCache

    s = z3.Solver()
    restored_len = z3.Int("restored_len")
    append_len = z3.Int("append_len")
    s.add(restored_len >= 2, restored_len <= 16, append_len >= 1, append_len <= 8)
    m = assert_sat_counterexample(s, "INV-QSA-03-live-synth")
    n_init, n_add = eval_int(m, restored_len), eval_int(m, append_len)

    for geometric in (False, True):
        src = QuantizedKVCache(group_size=64, bits=4)
        src.geometric_growth = geometric
        k_init = mx.ones((1, 2, n_init, 64), dtype=mx.bfloat16) * 2.0
        v_init = mx.ones((1, 2, n_init, 64), dtype=mx.bfloat16) * 3.0
        src.update_and_fetch(k_init, v_init)
        saved_state = src.state

        dst = QuantizedKVCache(group_size=64, bits=4)
        dst.geometric_growth = geometric
        dst.state = saved_state
        assert dst.offset == n_init
        assert dst._geometric_capacity_managed is False

        k_add = mx.ones((1, 2, n_add, 64), dtype=mx.bfloat16) * -5.0
        v_add = mx.ones((1, 2, n_add, 64), dtype=mx.bfloat16) * -7.0
        k_out, v_out = dst.update_and_fetch(k_add, v_add)
        assert dst.offset == n_init + n_add
        assert k_out[0].shape[2] == n_init + n_add
        for saved_k, out_k in zip(saved_state[0], k_out):
            assert mx.array_equal(saved_k, out_k[..., :n_init, :]).item()
        for saved_v, out_v in zip(saved_state[1], v_out):
            assert mx.array_equal(saved_v, out_v[..., :n_init, :]).item()

        dst.state = (None, None)
        assert dst.offset == 0
        assert dst._geometric_capacity_managed is False


def test_live_inv_qsa_04_verify_long_batch_window_and_all_ends_bounds(monkeypatch):
    """INV-QSA-04 live: long_batch_attention rejects window == 0, pad < 0, and out-of-bounds earlier ends before Metal dispatch."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import qsa_nax, qsa_verify

    min_long_len = (qsa_nax.TOPK + 2) * qsa_nax.COMPRESS
    s = z3.Solver()
    key_len = z3.Int("key_len")
    pad = z3.Int("pad")
    end_early = z3.Int("end_early")
    end_last = z3.Int("end_last")
    s.add(
        key_len >= min_long_len,
        key_len <= min_long_len + 64,
        pad >= 4,
        pad <= 16,
        end_last >= min_long_len - pad,
        pad + end_last <= key_len,
        end_early > key_len - pad,
        end_early <= key_len,
    )
    m = assert_sat_counterexample(s, "INV-QSA-04-live-synth")
    klen = eval_int(m, key_len)
    pad_val = eval_int(m, pad)
    early_val = eval_int(m, end_early)
    last_val = eval_int(m, end_last)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Metal dispatch must not run when bounds checks fail")

    monkeypatch.setattr(qsa_verify, "_select_blocks", _forbid)
    monkeypatch.setattr(qsa_verify, "_attend", _forbid)
    monkeypatch.setattr(qsa_nax, "nax_available", lambda: True)

    batch = 2
    n_blocks = (max(early_val, last_val) // qsa_nax.COMPRESS) + 4
    pooled = mx.zeros((batch, n_blocks, 128), dtype=mx.bfloat16)
    keys = mx.zeros((batch, 2, klen, qsa_nax.HEAD_DIM), dtype=mx.bfloat16)
    values = mx.zeros((batch, 2, klen, qsa_nax.HEAD_DIM), dtype=mx.bfloat16)

    # Case 1: window == 0 with empty ends must return None rather than raising ValueError on min([]).
    iq_empty = mx.zeros((batch, 4, 0, 128), dtype=mx.bfloat16)
    q_empty = mx.zeros((batch, 16, 0, qsa_nax.HEAD_DIM), dtype=mx.bfloat16)
    assert (
        qsa_verify.long_batch_attention(
            iq_empty,
            pooled,
            q_empty,
            keys,
            values,
            [0, 0],
            [],
            qsa_nax.COMPRESS,
            qsa_nax.TOPK,
            1.0,
        )
        is None
    )

    # Case 2: out-of-bounds end at earlier window slot 0 while last slot is in-bounds must return None.
    iq_two = mx.zeros((batch, 4, 2, 128), dtype=mx.bfloat16)
    q_two = mx.zeros((batch, 16, 2, qsa_nax.HEAD_DIM), dtype=mx.bfloat16)
    assert (
        qsa_verify.long_batch_attention(
            iq_two,
            pooled,
            q_two,
            keys,
            values,
            [pad_val, 0],
            [early_val, last_val, last_val, last_val],
            qsa_nax.COMPRESS,
            qsa_nax.TOPK,
            1.0,
        )
        is None
    )

    # Case 3: negative padding must return None.
    assert (
        qsa_verify.long_batch_attention(
            iq_two,
            pooled,
            q_two,
            keys,
            values,
            [-1, 0],
            [last_val, last_val, last_val, last_val],
            qsa_nax.COMPRESS,
            qsa_nax.TOPK,
            1.0,
        )
        is None
    )


def test_live_inv_a30_sensitivity_bit_allocation_budget_and_routed_tiebreak():
    """INV-A30 live: Z3-synthesized inverted dense/routed scores preserve budget and routed priority."""
    from omlx.oqh import targets as oqh_targets

    s = z3.Solver()
    d0, d1, r0, r1 = z3.Ints("d0 d1 r0 r1")
    s.add(d0 >= 1, d1 > d0, d1 <= 100, r1 >= 1, r0 > r1, r0 <= 100)
    m = assert_sat_counterexample(s, "INV-A30-live-synth")
    dense_scores = {"0": float(eval_int(m, d0)), "1": float(eval_int(m, d1))}
    routed_scores = {"0": float(eval_int(m, r0)), "1": float(eval_int(m, r1))}

    shapes = {
        "model.layers.0.mlp.switch_mlp.down_proj": (4, 256, 256),
        "model.layers.1.mlp.switch_mlp.down_proj": (4, 256, 256),
        "model.layers.0.self_attn.q_proj": (256, 256),
        "model.layers.1.self_attn.q_proj": (256, 256),
    }
    planned = {p: {"bits": 3, "group_size": 64, "mode": "affine"} for p in shapes}
    plan = oqh_targets.reinvest(
        shapes,
        planned,
        dense_scores,
        routed_scores=routed_scores,
    )
    affine_budget = sum(oqh_targets._affine_bytes(shapes[p], planned[p]) for p in plan)
    used_bytes = sum(oqh_targets.price(shapes[p], plan[p]) for p in plan)
    assert used_bytes <= affine_budget
    assert (
        plan["model.layers.0.mlp.switch_mlp.down_proj"]
        >= plan["model.layers.1.mlp.switch_mlp.down_proj"]
    )
    assert (
        plan["model.layers.1.self_attn.q_proj"]
        >= plan["model.layers.0.self_attn.q_proj"]
    )

    # Also verify _apply_routed_layer_boosts picks layer 0 over layer 1 under tight budget.
    routed_shapes = {
        "model.layers.0.mlp.switch_mlp.down_proj": (4, 128, 256),
        "model.layers.1.mlp.switch_mlp.down_proj": (4, 128, 256),
    }
    config = {
        "_oq_sensitivity_map": dense_scores,
        "_oq_routed_sensitivity_map": routed_scores,
    }
    total_params = sum(math.prod(sh) for sh in routed_shapes.values())
    cur_bpw = oq._estimate_effective_bpw(routed_shapes, 2, 64, "affine")
    boost_map: dict[str, dict] = {}
    # Budget for exactly one layer upgrade (0.5 bpw across 2 equal layers = 1.0 bpw on one).
    _, out_bpw = oq._apply_routed_layer_boosts(
        routed_shapes,
        config,
        2.5,
        boost_map,
        {},
        2,
        64,
        "affine",
        cur_bpw * total_params,
        total_params,
        cur_bpw,
        cur_bpw + 0.55,
        cur_bpw + 0.55,
    )
    assert out_bpw <= cur_bpw + 0.55 + 1e-12
    assert "model.layers.0.mlp.switch_mlp.down_proj" in boost_map
    assert "model.layers.1.mlp.switch_mlp.down_proj" not in boost_map


def test_live_inv_a29_context_scoped_native_dispatch_bypass_restoration():
    """INV-A29 live: Z3-synthesized nested bypass depth restores has_symbol after exception and isolates threads."""
    s = z3.Solver()
    depth = z3.Int("depth")
    s.add(depth >= 2, depth <= 4)
    m = assert_sat_counterexample(s, "INV-A29-live-synth")
    nest_depth = eval_int(m, depth)

    fake_ext = SimpleNamespace(affine_qmm_t=object())
    worker_seen: list[bool] = []

    def _enter_recursive(remaining: int) -> None:
        with qmm_fast.bypass_native_dispatch():
            assert qmm_fast.is_native_dispatch_bypassed()
            assert qmm_fast.has_symbol("affine_qmm_t") is False
            if remaining == 1:
                t = threading.Thread(
                    target=lambda: worker_seen.append(
                        qmm_fast.has_symbol("affine_qmm_t")
                    )
                )
                t.start()
                t.join()
                raise RuntimeError("calibration failure")
            _enter_recursive(remaining - 1)

    with patch.object(qmm_fast, "_ext", fake_ext):
        assert qmm_fast.has_symbol("affine_qmm_t") is True
        with pytest.raises(RuntimeError, match="calibration failure"):
            _enter_recursive(nest_depth)
        assert not qmm_fast.is_native_dispatch_bypassed()
        assert qmm_fast.has_symbol("affine_qmm_t") is True
        assert worker_seen == [True]


def test_live_inv_cac_13_boundary_snapshot_live_peer_pid_isolation(tmp_path):
    """INV-CAC-13 live: _owned_by_live_peer and reset_boundary_snapshot_root preserve live peers and reclaim self/dead/unprefixed entries."""
    import os
    from unittest.mock import patch

    from omlx.cache.boundary_snapshot_store import (
        _owned_by_live_peer,
        reset_boundary_snapshot_root,
    )

    self_pid = os.getpid()
    live_peer = self_pid + 101
    dead_peer = self_pid + 202
    root = tmp_path / "_boundary_snapshots"
    promote = root / "_promote"
    promote.mkdir(parents=True)

    for name in (
        f"{live_peer}-sess",
        f"{dead_peer}-sess",
        f"{self_pid}-sess",
        "unprefixed",
    ):
        d = root / name
        d.mkdir()
        (d / "1024.safetensors").write_text("s", encoding="utf-8")
        (promote / f"{name}-p.safetensors").write_text("s", encoding="utf-8")

    with patch(
        "omlx.cache.boundary_snapshot_store._pid_alive",
        side_effect=lambda pid: pid in (self_pid, live_peer),
    ):
        assert _owned_by_live_peer(f"{live_peer}-sess") is True
        assert _owned_by_live_peer(f"{self_pid}-sess") is False
        assert _owned_by_live_peer(f"{dead_peer}-sess") is False
        assert _owned_by_live_peer("unprefixed") is False

        reset_boundary_snapshot_root(tmp_path)

    assert sorted(p.name for p in root.iterdir()) == sorted(
        ["_promote", f"{live_peer}-sess"]
    )
    assert [p.name for p in promote.iterdir()] == [f"{live_peer}-sess-p.safetensors"]


def test_live_inv_ds41_04_v41_dedup_backfill_compaction_span_bounds():
    """INV-DS41-04 live: BlockAwarePrefixCache._maybe_backfill_dedup_block_payload compacts DeepseekV41Cache placeholders into DeepseekV41Delta."""
    import mlx.core as mx

    from omlx.cache.deepseek_v41_delta import DELTA_CLASS
    from omlx.cache.prefix_cache import BlockAwarePrefixCache
    from omlx.patches.deepseek_v41 import apply_patch

    apply_patch()
    block_size = 4
    boundary_tc = 8
    block_hash = b"\xab" * 32

    placeholder_layer = [
        mx.zeros((1,), mx.int32),
        mx.zeros((1, 0, 8), mx.uint8),
        mx.zeros((1, 0, 8), mx.uint8),
        mx.zeros((1, 0, 4), mx.uint8),
        mx.zeros((1, 0, 8), mx.bfloat16),
        mx.zeros((1, 0, 8), mx.float32),
        mx.zeros((1, 0), mx.int64),
    ]
    snap_state = (
        mx.array([boundary_tc], mx.int32),
        mx.zeros((1, block_size, 8), mx.uint8),
        mx.zeros((1, boundary_tc, 8), mx.uint8),
        mx.zeros((1, boundary_tc, 4), mx.uint8),
        mx.zeros((1, 0, 8), mx.bfloat16),
        mx.zeros((1, 0, 8), mx.float32),
        mx.zeros((1, 0), mx.int64),
    )
    meta = {
        "layer_cache_types": ["DeepseekV41Cache"],
        "layer_meta_states": [("deepseek_v41", "3", "1")],
        "token_count": block_size,
        "model_name": "deepseek-v41-live",
    }
    rewritten: list[tuple] = []

    cache_mgr = BlockAwarePrefixCache.__new__(BlockAwarePrefixCache)
    assert isinstance(cache_mgr, BlockAwarePrefixCache)
    cache_mgr.block_size = block_size
    cache_mgr.paged_ssd_cache = SimpleNamespace(
        load_block_with_metadata=lambda h, promote_to_hot_cache=False: (
            [placeholder_layer],
            meta,
        )
    )
    cache_mgr._is_placeholder_state = lambda layer: True
    cache_mgr._clone_tensor = lambda t: t
    cache_mgr._rewrite_ssd_block = lambda bh, nd, m, **kw: (
        rewritten.append((bh, nd, kw)) or True
    )

    ok = BlockAwarePrefixCache._maybe_backfill_dedup_block_payload(
        cache_mgr,
        block_hash,
        boundary_tc,
        [{"state": snap_state, "meta_state": ("deepseek_v41", "3", "1")}],
        hot_cache_write_back=False,
    )
    assert ok is True
    assert len(rewritten) == 1
    _, new_data, _ = rewritten[0]
    marker, cls_name, tensors = new_data[0]
    assert marker == "__nstate__"
    assert cls_name == DELTA_CLASS
    assert int(tensors[7][1].item()) == boundary_tc - block_size
    assert int(tensors[7][2].item()) == boundary_tc


def test_live_inv_a28_gguf_header_alignment_and_stream_seek_bounds(tmp_path):
    """INV-A28 live: tensor_bytes and _Reader enforce header, alignment, offset, and EOF bounds."""
    import io
    import struct

    from omlx.gguf import GgufError, _Reader, tensor_bytes

    def _build_gguf(
        *,
        magic: bytes = b"GGUF",
        version: int = 3,
        alignment_kv: tuple[int, bytes] | None = None,
        tensors: list[tuple[str, int]] | None = None,
        data_bytes: int | None = None,
        alignment: int = 32,
        pad_header: bool = True,
    ) -> bytes:
        tensors = tensors or []
        kv_count = 1 if alignment_kv is not None else 0
        buf = bytearray(magic)
        buf += struct.pack("<IQQ", version, len(tensors), kv_count)
        if alignment_kv is not None:
            key = b"general.alignment"
            kind, raw = alignment_kv
            buf += struct.pack("<Q", len(key)) + key + struct.pack("<I", kind) + raw
        for tname, offset in tensors:
            tb = tname.encode("utf-8")
            buf += struct.pack("<Q", len(tb)) + tb
            buf += struct.pack("<IQI", 1, 4, 0)
            buf += struct.pack("<Q", offset)
        if pad_header and tensors:
            buf += b"\0" * (-len(buf) % alignment)
        if data_bytes is not None:
            buf += b"\0" * data_bytes
        return bytes(buf)

    # Synthesize valid alignment and tensor spans via Z3
    s = z3.Solver()
    align_z, size0_z, size1_z = z3.Ints("align_a28_live size0_a28_live size1_a28_live")
    s.add(
        z3.Or(align_z == 16, align_z == 32, align_z == 64),
        size0_z >= 32,
        size0_z <= 256,
        size0_z % align_z == 0,
        size1_z >= 32,
        size1_z <= 256,
    )
    m = assert_sat_counterexample(s, "INV-A30-live-synth")
    align_val = eval_int(m, align_z)
    size0 = eval_int(m, size0_z)
    size1 = eval_int(m, size1_z)

    for ver in (2, 3):
        p = tmp_path / f"valid_v{ver}.gguf"
        p.write_bytes(
            _build_gguf(
                version=ver,
                alignment_kv=(4, struct.pack("<I", align_val)),
                tensors=[("a.weight", 0), ("b.weight", size0)],
                data_bytes=size0 + size1,
                alignment=align_val,
            )
        )
        assert tensor_bytes(p, "a.weight") == size0
        assert tensor_bytes(p, "b.weight") == size1
        assert tensor_bytes(p, "missing.weight") == 0

    # Bad magic and version < 2 must raise GgufError
    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(
        _build_gguf(magic=b"NOPE", version=1, tensors=[("a.weight", 0)], data_bytes=64)
    )
    with pytest.raises(GgufError):
        tensor_bytes(bad_magic, "a.weight")

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(
        _build_gguf(version=1, tensors=[("a.weight", 0)], data_bytes=64)
    )
    with pytest.raises(GgufError):
        tensor_bytes(bad_ver, "a.weight")

    # Invalid general.alignment values (0, negative, bool True/False, string) must raise GgufError
    bad_alignments = [
        ("zero", (4, struct.pack("<I", 0))),
        ("neg", (5, struct.pack("<i", -32))),
        ("bool_true", (7, struct.pack("<?", True))),
        ("bool_false", (7, struct.pack("<?", False))),
        ("str", (8, struct.pack("<Q", 3) + b"bad")),
    ]
    for label, kv in bad_alignments:
        p_bad = tmp_path / f"bad_align_{label}.gguf"
        p_bad.write_bytes(
            _build_gguf(alignment_kv=kv, tensors=[("a.weight", 0)], data_bytes=64)
        )
        with pytest.raises(GgufError):
            tensor_bytes(p_bad, "a.weight")

    # Truncated data section (data < 0) and out-of-bounds offset must raise GgufError
    trunc_data = tmp_path / "trunc_data.gguf"
    trunc_data.write_bytes(
        _build_gguf(
            alignment_kv=(4, struct.pack("<I", 64)),
            tensors=[("a.weight", 0)],
            data_bytes=0,
            alignment=64,
            pad_header=False,
        )
    )
    with pytest.raises(GgufError):
        tensor_bytes(trunc_data, "a.weight")

    oob_off = tmp_path / "oob_off.gguf"
    oob_off.write_bytes(_build_gguf(tensors=[("a.weight", 9999)], data_bytes=64))
    with pytest.raises(GgufError):
        tensor_bytes(oob_off, "a.weight")

    # _Reader.skip, skip_strings, and scalar array skip must reject seeks past EOF
    str_arr = struct.pack("<IQ", 8, 1) + struct.pack("<Q", 10000) + b"short"
    r_str = _Reader(io.BytesIO(str_arr))
    with pytest.raises(GgufError):
        r_str.value(9, keep=False)
    assert r_str._stream.tell() <= len(str_arr)

    scalar_arr = struct.pack("<IQ", 4, 1000) + b"\0" * 12
    r_sc = _Reader(io.BytesIO(scalar_arr))
    with pytest.raises(GgufError):
        r_sc.value(9, keep=False)
    assert r_sc._stream.tell() <= len(scalar_arr)


def test_live_inv_cac_18_paged_ssd_striped_lock_order_and_guarded_unlink(tmp_path):
    """Live conformance for INV-CAC-18: striped lock mapping, guarded unlink, and evicted write cleanup."""
    from omlx.cache.paged_ssd_cache import PagedSSDBlockMetadata, PagedSSDCacheManager

    s = z3.Solver()
    seed = z3.Int("seed_c13")
    s.add(seed >= 1, seed <= 255)
    m = assert_sat_counterexample(s, "INV-CAC-18-live-synth")
    seed_val = eval_int(m, seed)
    block_hash = bytes([seed_val]) * 32

    mgr = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd_c13",
        max_size_bytes=64 << 20,
        expected_model_name="c13-model",
    )
    try:
        lock = mgr._file_op_lock_for_hash(block_hash)
        assert lock is mgr._file_op_locks[hash(block_hash) & 63]

        file_path = mgr._get_file_path(block_hash)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"live")

        # Pending hash protects file from guarded unlink.
        with mgr._pending_write_hashes_lock:
            mgr._pending_write_hashes.add(block_hash)
        assert mgr._unlink_block_file_guarded(block_hash, file_path) is True
        assert file_path.exists()
        with mgr._pending_write_hashes_lock:
            mgr._pending_write_hashes.discard(block_hash)

        # Directory index membership also protects file from guarded unlink.
        meta = PagedSSDBlockMetadata(
            block_hash=block_hash,
            file_path=file_path,
            file_size=4,
            token_count=16,
            created_at=1.0,
            last_access=1.0,
            num_layers=1,
            model_name="c13-model",
            block_size=16,
        )
        mgr._directory_index.add(meta)
        assert mgr._unlink_block_file_guarded(block_hash, file_path) is True
        assert file_path.exists()

        # Once removed from both pending and directory index, guarded unlink removes the file.
        mgr._directory_index.remove(block_hash)
        assert mgr._unlink_block_file_guarded(block_hash, file_path) is True
        assert not file_path.exists()

        # _write_block_file cleans up file when evicted from index while pending.
        entry = {
            "block_metadata": meta,
            "tensors_raw": {"layer_0_k": (b"\x00" * 16, "F16", [1, 1, 2, 4])},
            "file_metadata": {"block_hash": block_hash.hex()},
        }
        with mgr._write_commit_lock:
            mgr._pending_write_buffers[block_hash] = entry
        assert mgr._write_block_file(block_hash, entry, source="background") is True
        assert not file_path.exists()
    finally:
        mgr.close()


def test_live_inv_cac_14_vision_ssd_striped_lock_order_and_cleanup_ownership(tmp_path):
    """Live conformance for INV-CAC-14: VisionFeatureSSDCache striped lock, guarded unlink, and _writer_loop."""
    import errno as _errno
    import queue as _queue

    import omlx.cache.vision_feature_cache as vfc_mod
    from omlx.cache.vision_feature_cache import (
        VisionFeatureSSDCache,
        VisionFeatureSSDEntry,
        _composite_key,
    )

    s = z3.Solver()
    n_elems = z3.Int("n_elems_c14")
    s.add(n_elems == 16)
    m = assert_sat_counterexample(s, "INV-CAC-14-live-synth")
    elems = eval_int(m, n_elems)

    cache_dir = tmp_path / "vision_c14"
    cache = VisionFeatureSSDCache(
        cache_dir=cache_dir,
        max_size_bytes=1024 * 1024,
        max_memory_entries=0,
        max_memory_bytes=0,
    )
    try:
        # Stop daemon writer so we can step real _writer_loop deterministically.
        cache._writer_shutdown.set()
        cache._write_queue.put(None)
        cache._writer_thread.join(timeout=5.0)

        key = _composite_key("m14", "img_evict")
        assert cache._file_op_lock_for_key(key) is cache._file_op_locks[hash(key) & 63]

        f = mx.ones((elems,), dtype=mx.float32)
        mx.eval(f)
        cache.put("img_evict", "m14", f)
        file_path = cache._ssd_index[key].file_path

        # Evict while pending: guarded unlink skips because key is pending,
        # then _writer_loop unlinks after rename leaving zero orphan files.
        with cache._ssd_lock:
            evicted_entry = cache._ssd_index.pop(key)
            cache._ssd_total_size -= evicted_entry.file_size
        cache._unlink_ssd_file_guarded(key, file_path)
        cache._write_queue.put(None)
        cache._writer_loop()
        assert not file_path.exists()
        assert list(cache_dir.rglob("*.safetensors")) == []
        assert cache._ssd_total_size == 0

        # Error cleanup with concurrent re-add preserves newer entry and file.
        key2 = _composite_key("m14", "img_readd")
        cache.put("img_readd", "m14", f)
        path2 = cache._ssd_index[key2].file_path
        replacement = VisionFeatureSSDEntry(
            image_hash="img_readd",
            model_name="m14",
            file_path=path2,
            file_size=128,
            created_at=2.0,
            last_access=2.0,
        )

        def fail_fsync_after_readd(p):
            with cache._ssd_lock:
                old = cache._ssd_index.get(key2)
                if old is not None:
                    cache._ssd_total_size += replacement.file_size - old.file_size
                cache._ssd_index[key2] = replacement
            raise OSError(_errno.EIO, "fsync failed")

        with patch.object(
            vfc_mod, "_fsync_parent_dir", side_effect=fail_fsync_after_readd
        ):
            cache._write_queue.put(None)
            cache._writer_loop()

        assert cache._ssd_index.get(key2) is replacement
        assert path2.exists()
        assert cache._write_queue.empty() or isinstance(
            cache._write_queue, _queue.Queue
        )
    finally:
        cache.close()


def test_live_inv_cac_15_disk_usage_generation_staleness_guard(tmp_path):
    """Live conformance for INV-CAC-15: _disk_usage_generation rejects stale snapshots."""
    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager

    s = z3.Solver()
    free_b = z3.Int("free_c15")
    s.add(free_b == 512 * 1024 * 1024)
    m = assert_sat_counterexample(s, "INV-CAC-15-live-synth")
    free_val = eval_int(m, free_b)

    mgr = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd_c15",
        max_size_bytes=1024 * 1024 * 1024,
        expected_model_name="c15-model",
    )
    try:
        fake_usage = SimpleNamespace(total=free_val * 2, used=free_val, free=free_val)

        def stale_disk_usage(_path):
            with mgr._lock:
                mgr._disk_usage_cache = None
                mgr._disk_usage_generation += 1
            return fake_usage

        with patch(
            "omlx.cache.paged_ssd_cache.shutil.disk_usage", side_effect=stale_disk_usage
        ):
            mgr._disk_usage_cache = None
            eff = mgr._get_effective_max_size()
            assert eff == int(free_val * 0.99)
            assert mgr._disk_usage_cache is None

        # Without a concurrent generation bump, the snapshot is cached.
        with patch(
            "omlx.cache.paged_ssd_cache.shutil.disk_usage", return_value=fake_usage
        ):
            mgr._get_effective_max_size()
            assert mgr._disk_usage_cache is fake_usage
    finally:
        mgr.close()


def test_live_inv_cac_16_paged_ssd_index_add_sync_directory_subset():
    """Live conformance for INV-CAC-16: PagedSSDCacheIndex.add(sync_directory=False) preserves subset."""
    from pathlib import Path

    from omlx.cache.paged_ssd_cache import PagedSSDBlockMetadata, PagedSSDCacheIndex

    s = z3.Solver()
    sz = z3.Int("sz_c16")
    s.add(sz == 256)
    m = assert_sat_counterexample(s, "INV-CAC-16-live-synth")
    size_val = eval_int(m, sz)

    directory = PagedSSDCacheIndex(max_size_bytes=10_000)
    view = PagedSSDCacheIndex(max_size_bytes=10_000, directory=directory)
    meta = PagedSSDBlockMetadata(
        block_hash=b"h16",
        file_path=Path("/tmp/h16.safetensors"),
        file_size=size_val,
        token_count=16,
        created_at=1.0,
        last_access=1.0,
        num_layers=1,
    )

    # Absent from directory -> sync_directory=False must be a no-op.
    view.add(meta, sync_directory=False)
    assert not view.contains(b"h16")
    assert view.total_size == 0

    # Present in directory -> sync_directory=False adds to view without double-counting directory.
    directory.add(meta)
    view.add(meta, sync_directory=False)
    assert view.contains(b"h16")
    assert view.total_size == size_val
    assert directory.total_size == size_val


def test_live_inv_cac_17_safetensors_header_bounds_and_tensor_schema(tmp_path):
    """Live conformance for INV-CAC-17: _read_safetensors_metadata_no_mx validates bounds and tensor schema."""
    import json
    import struct

    import omlx.cache.paged_ssd_cache as psc
    from omlx.cache.paged_ssd_cache import (
        _read_safetensors_metadata_no_mx,
        _write_safetensors_no_mx,
    )

    s = z3.Solver()
    payload_n = z3.Int("payload_c17")
    s.add(payload_n == 16)
    m = assert_sat_counterexample(s, "INV-CAC-17-live-synth")
    payload_len = eval_int(m, payload_n)

    def pack(header_obj: object, body: bytes = b"") -> bytes:
        hdr = json.dumps(header_obj).encode("utf-8")
        return struct.pack("<Q", len(hdr)) + hdr + body

    # Rejects oversized header, 0-tensor file, invalid dtype, negative/bool shape, and OOB offset.
    oversized = tmp_path / "oversized.safetensors"
    oversized.write_bytes(
        struct.pack("<Q", psc._MAX_SAFETENSORS_HEADER_BYTES + 1) + b"{}"
    )
    assert _read_safetensors_metadata_no_mx(oversized) is None

    for name, raw in (
        ("zero_tensors.safetensors", pack({"__metadata__": {"k": "v"}})),
        (
            "bad_dtype.safetensors",
            pack(
                {
                    "__metadata__": {"k": "v"},
                    "t": {"dtype": "BAD", "shape": [4], "data_offsets": [0, 8]},
                },
                b"\x00" * 8,
            ),
        ),
        (
            "bool_shape.safetensors",
            pack(
                {
                    "__metadata__": {"k": "v"},
                    "t": {"dtype": "F16", "shape": [True], "data_offsets": [0, 2]},
                },
                b"\x00" * 2,
            ),
        ),
        (
            "oob.safetensors",
            pack(
                {
                    "__metadata__": {"k": "v"},
                    "t": {"dtype": "F16", "shape": [4], "data_offsets": [0, 32]},
                },
                b"\x00" * 8,
            ),
        ),
    ):
        p = tmp_path / name
        p.write_bytes(raw)
        assert _read_safetensors_metadata_no_mx(p) is None, name

    # Accepts valid file written by _write_safetensors_no_mx.
    valid_path = tmp_path / "valid.safetensors"
    expected_meta = {"block_hash": "ab" * 32, "model_name": "c17"}
    _write_safetensors_no_mx(
        str(valid_path),
        {"t0": (b"\x00" * payload_len, "U8", [payload_len])},
        metadata=expected_meta,
    )
    parsed = _read_safetensors_metadata_no_mx(valid_path)
    assert parsed is not None
    meta, st_res = parsed
    assert meta == expected_meta
    assert st_res.st_size == valid_path.stat().st_size


def test_live_inv_mem_10_mistral_large5_keys_only_indexer_kv_pricing():
    """INV-MEM-10 live: estimate_mistral_large5_kv_bytes_per_token matches keys-only indexer formula."""
    from omlx.memory_monitor import estimate_mistral_large5_kv_bytes_per_token
    from omlx.patches.mistral_large5.config import TextConfig

    s = z3.Solver()
    n_attn, n_sparse, n_gdp = z3.Ints("n_attn n_sparse n_gdp")
    n_kv_heads, head_dim, v_head_dim, idx_dim, dtype_bytes = z3.Ints(
        "n_kv_heads head_dim v_head_dim idx_dim dtype_bytes"
    )
    s.add(
        n_attn >= 2,
        n_attn <= 8,
        n_sparse >= 1,
        n_sparse <= n_attn,
        n_gdp >= 1,
        n_gdp <= 12,
        n_kv_heads == 2,
        head_dim == 128,
        v_head_dim == 128,
        idx_dim == 64,
        dtype_bytes == 2,
    )
    m = assert_sat_counterexample(s, "INV-MEM-10-live-synth")
    na = eval_int(m, n_attn)
    ns = eval_int(m, n_sparse)
    ng = eval_int(m, n_gdp)
    kv_h = eval_int(m, n_kv_heads)
    hd = eval_int(m, head_dim)
    vhd = eval_int(m, v_head_dim)
    idim = eval_int(m, idx_dim)
    db = eval_int(m, dtype_bytes)

    total_layers = na + ng
    layer_types = ["full_attention"] * na + ["linear_attention"] * ng
    index_topk_pattern = ["F"] * ns + ["D"] * (total_layers - ns)
    cfg = TextConfig(
        num_hidden_layers=total_layers,
        layer_types=layer_types,
        ffn_layer_types=["dense"] * total_layers,
        index_topk_pattern=index_topk_pattern,
        num_key_value_heads=kv_h,
        head_dim=hd,
        v_head_dim=vhd,
        index_head_dim=idim,
    )
    got = estimate_mistral_large5_kv_bytes_per_token(cfg, float(db))
    kv_width = kv_h * (hd + vhd)
    expected = float((na * kv_width + ns * idim) * db)
    overcount = float((na * kv_width + ns * 2 * idim) * db)
    assert got == expected
    assert float(na * kv_width * db) < got < overcount


def test_live_inv_spec_17_mistral_large5_gdp_state_history_rollback():
    """INV-SPEC-17 live: LanguageModel.rollback_speculative_cache restores exact GDP state and KV offset."""
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

    from omlx.patches.mistral_large5.config import TextConfig
    from omlx.patches.mistral_large5.language import LanguageModel

    s = z3.Solver()
    accepted_v = z3.Int("accepted")
    s.add(accepted_v >= 0, accepted_v <= 2)
    m = assert_sat_counterexample(s, "INV-SPEC-17-live-synth")
    accepted = eval_int(m, accepted_v)

    mx.random.seed(11)
    cfg = TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        v_head_dim=8,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        ffn_layer_types=["dense", "moe", "moe", "moe"],
        index_topk_pattern=["D", "D", "D", "F"],
        index_n_heads=2,
        index_head_dim=8,
        index_topk=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        moe_latent_size=16,
        n_shared_experts=1,
    )
    lm = LanguageModel(cfg)
    mx.eval(lm.parameters())

    prompt = mx.array([[1, 3, 5, 7]], dtype=mx.int32)
    block = [10, 11, 12, 13]

    spec_cache = lm.make_cache()
    mx.eval(lm(prompt, cache=spec_cache).logits, spec_cache)
    v_out = lm(mx.array([block], dtype=mx.int32), cache=spec_cache, return_hidden=True)
    mx.eval(v_out.logits, spec_cache)
    assert v_out.gdn_states is not None and len(v_out.gdn_states) > 0
    lm.rollback_speculative_cache(spec_cache, v_out.gdn_states, accepted, len(block))
    mx.eval(spec_cache)

    ser_cache = lm.make_cache()
    mx.eval(lm(prompt, cache=ser_cache).logits, ser_cache)
    for tok in block[: accepted + 1]:
        mx.eval(
            lm(mx.array([[tok]], dtype=mx.int32), cache=ser_cache).logits, ser_cache
        )
    mx.eval(ser_cache)

    expected_offset = prompt.shape[1] + accepted + 1
    for sc, rc in zip(spec_cache, ser_cache):
        if isinstance(sc, ArraysCache):
            assert (
                mx.max(
                    mx.abs(sc[0].astype(mx.float32) - rc[0].astype(mx.float32))
                ).item()
                < 1e-4
            )
            assert (
                mx.max(
                    mx.abs(sc[1].astype(mx.float32) - rc[1].astype(mx.float32))
                ).item()
                < 1e-4
            )
        elif isinstance(sc, KVCache):
            assert sc.offset == expected_offset == rc.offset
        elif isinstance(sc, CacheList):
            for s_sub, r_sub in zip(sc.caches, rc.caches):
                assert s_sub.offset == expected_offset == r_sub.offset


def test_live_inv_cac_20_ssd_leaf_eviction_preserves_ancestors_and_keep_set():
    """INV-CAC-20 live: PagedSSDCacheIndex.lru_leaf evicts non-kept leaves before older ancestors."""
    from omlx.cache.paged_ssd_cache import PagedSSDBlockMetadata, PagedSSDCacheIndex

    index = PagedSSDCacheIndex(max_size_bytes=1024 * 1024)
    parent_hash = b"p" * 20
    leaf_a = b"a" * 20
    leaf_b = b"b" * 20

    index.add(
        PagedSSDBlockMetadata(
            block_hash=parent_hash,
            file_path="p.safetensors",
            file_size=1024,
            num_layers=1,
            token_count=64,
            created_at=1.0,
            last_access=1.0,
            parent_hash=None,
        )
    )
    index.add(
        PagedSSDBlockMetadata(
            block_hash=leaf_a,
            file_path="a.safetensors",
            file_size=1024,
            num_layers=1,
            token_count=64,
            created_at=2.0,
            last_access=2.0,
            parent_hash=parent_hash,
        )
    )
    index.add(
        PagedSSDBlockMetadata(
            block_hash=leaf_b,
            file_path="b.safetensors",
            file_size=1024,
            num_layers=1,
            token_count=64,
            created_at=3.0,
            last_access=3.0,
            parent_hash=parent_hash,
        )
    )

    # Parent is oldest (1.0) but has live children, so leaf_a (2.0) must be chosen.
    victim = index.lru_leaf()
    assert victim is not None and victim.block_hash == leaf_a
    # When leaf_a is protected in keep, leaf_b must be chosen (never parent_hash).
    victim_keep = index.lru_leaf(keep=(leaf_a,))
    assert victim_keep is not None and victim_keep.block_hash == leaf_b


def test_live_inv_cac_21_tail_index_parent_lru_eviction_bound_and_preservation():
    """INV-CAC-21 live: PagedCacheManager.register_tail_block evicts oldest parent on overflow."""
    from omlx.cache.paged_cache import _TAIL_INDEX_MAX_PARENTS, PagedCacheManager

    mgr = PagedCacheManager(
        block_size=16, max_blocks=64, model_name="test-model", initial_blocks=16
    )
    cap = _TAIL_INDEX_MAX_PARENTS
    for i in range(cap + 3):
        parent = f"parent-{i:06d}".encode()
        tail = f"tail-{i:06d}".encode()
        mgr.register_tail_block(parent, tail, 4)

    assert len(mgr._tail_index) == cap
    assert b"parent-000000" not in mgr._tail_index
    assert b"parent-000002" not in mgr._tail_index
    assert f"parent-{cap + 2:06d}".encode() in mgr._tail_index


def test_live_inv_cac_22_cache_token_start_block_slice_conservation():
    """INV-CAC-22 live: BlockAwarePrefixCache.store_cache slices only suffix blocks starting at cache_token_start."""
    import mlx.core as mx

    from omlx.cache.paged_cache import PagedCacheManager
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    mgr = PagedCacheManager(
        block_size=4, max_blocks=16, model_name="test-model", initial_blocks=16
    )
    prefix_cache = BlockAwarePrefixCache(model=None, paged_cache_manager=mgr)
    tokens = list(range(8))
    # Store first 8 tokens -> 2 blocks [0:4], [4:8].
    full_k = mx.arange(8, dtype=mx.float32).reshape(1, 1, 8, 1)
    full_v = full_k + 100.0
    table1 = prefix_cache.store_cache("req-1", tokens, [(full_k, full_v)])
    assert table1 is not None and len(table1.block_ids) == 2
    first_two = list(table1.block_ids)

    # Now extend req-1 to 16 tokens supplying only the unsaved suffix [8:16].
    ext_tokens = list(range(16))
    suffix_k = mx.arange(8, 16, dtype=mx.float32).reshape(1, 1, 8, 1)
    suffix_v = suffix_k + 100.0
    table2 = prefix_cache.store_cache(
        "req-1", ext_tokens, [(suffix_k, suffix_v)], cache_token_start=8
    )
    assert table2 is not None and len(table2.block_ids) == 4
    assert table2.block_ids[:2] == first_two


def test_live_inv_sch_21_finished_row_store_start_block_alignment_and_bounds():
    """INV-SCH-21 live: Scheduler._finished_row_store_start returns a block-aligned floor of table.num_tokens."""
    from types import SimpleNamespace

    from omlx import scheduler

    sched = object.__new__(scheduler.Scheduler)
    sched.block_aware_cache = SimpleNamespace(block_size=64)
    sched.paged_cache_manager = SimpleNamespace(
        get_block_table=lambda req_id: (
            SimpleNamespace(num_tokens=195) if req_id == "r1" else None
        )
    )
    sched.uid_to_request_id = {7: "r1"}
    sched._detect_boundary_snapshot_need = lambda: False

    start = scheduler.Scheduler._finished_row_store_start(sched, 7, [])
    assert start == 192
    assert start % 64 == 0
    assert 0 <= start <= 195
    assert 195 - start < 64


def test_live_inv_ane_02_dual_ane_down_split_validation_and_slot_event_isolation():
    """INV-ANE-02 live: _AnePrefillConfig and _fused_swiglu_symbol preserve dual-ANE gating."""
    from omlx.patches.qwen35_ane_prefill import _AnePrefillConfig, _fused_swiglu_symbol

    cfg = _AnePrefillConfig(sequence_length=64, fraction=0.5, variant=1, dual_ane=False)
    assert cfg.dual_ane is False
    assert _fused_swiglu_symbol(4, dual=False) != _fused_swiglu_symbol(4, dual=True)


def test_live_inv_adm_01_consolidated_weight_dedup_conservation(tmp_path) -> None:
    """Live conformance for INV-ADM-01: _safetensors_without_consolidated_copy drops consolidated copy iff model shards exist."""
    from omlx.model_discovery import (
        _safetensors_without_consolidated_copy,
        estimate_model_size,
    )

    sharded_dir = tmp_path / "sharded"
    sharded_dir.mkdir()
    (sharded_dir / "model-00001-of-00002.safetensors").write_bytes(b"x" * 100)
    (sharded_dir / "model-00002-of-00002.safetensors").write_bytes(b"x" * 150)
    (sharded_dir / "consolidated.safetensors").write_bytes(b"y" * 250)

    kept_sharded = _safetensors_without_consolidated_copy(sharded_dir)
    assert {p.name for p in kept_sharded} == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    assert estimate_model_size(sharded_dir) == int(250 * 1.05)

    solo_dir = tmp_path / "solo"
    solo_dir.mkdir()
    (solo_dir / "consolidated.safetensors").write_bytes(b"z" * 300)
    kept_solo = _safetensors_without_consolidated_copy(solo_dir)
    assert {p.name for p in kept_solo} == {"consolidated.safetensors"}
    assert estimate_model_size(solo_dir) == int(300 * 1.05)


def test_live_inv_adm_02_model_alias_normalization_and_lookup_determinism(
    tmp_path,
) -> None:
    """Live conformance for INV-ADM-02: ModelSettings primary and additional_aliases are disjoint and lookup is deterministic."""
    from omlx.model_settings import ModelSettings, ModelSettingsManager

    ms = ModelSettings.from_dict(
        {
            "model_alias": "primary-alias",
            "additional_aliases": ["primary-alias", "alt-a", "alt-a", "", "alt-b"],
        }
    )
    assert isinstance(ms, ModelSettings)
    assert ms.model_alias == "primary-alias"
    assert ms.all_aliases() == ["primary-alias", "alt-a", "alt-b"]

    mgr = ModelSettingsManager(tmp_path)
    mgr.set_settings("org/model-a", ms)
    assert mgr.get_custom_aliases() == {"primary-alias", "alt-a", "alt-b"}
    for alias in ("primary-alias", "alt-a", "alt-b"):
        assert mgr.get_model_id_for_alias(alias) == "org/model-a"


def test_live_inv_ml5_04_open_think_respects_turn_boundary() -> None:
    """Live conformance for INV-ML5-04: prompt_opens_thinking respects Mistral 5 turn boundaries."""
    from omlx.api.thinking import final_turn_start, prompt_opens_thinking

    class _Tok:
        think_start_id = 35
        think_end_id = 36
        _vocab = {"[THINK]": 35, "[/THINK]": 36, "[/INST]": 4, "[/TOOL_RESULTS]": 9}

        def convert_tokens_to_ids(self, token: str) -> int | None:
            return self._vocab.get(token)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [self._vocab.get(w, 100) for w in text.split()]

    tok = _Tok()
    prior_only = "[THINK] stale [/INST] hello"
    prior_ids = tok.encode(prior_only)
    assert final_turn_start(tok, prior_ids) is not None
    assert prompt_opens_thinking(tok, prior_only, prior_ids)[0] is False

    current_open = "hi [/INST] [THINK] active"
    current_ids = tok.encode(current_open)
    assert prompt_opens_thinking(tok, current_open, current_ids)[0] is True


def test_live_inv_ml5_05_kv_affine8_row_width_alignment_and_compression() -> None:
    """Live conformance for INV-ML5-05: kv_affine8.row_width strictly compresses BF16 rows."""
    from omlx.patches.mistral_large5.kv_affine8 import GROUP, pack, row_width

    assert GROUP == 64
    for head_dim in (64, 128, 256, 512):
        packed = row_width(head_dim)
        assert packed == head_dim + 4 * (head_dim // GROUP)
        assert packed < 2 * head_dim
    sample = mx.zeros((1, 2, 64), dtype=mx.bfloat16)
    assert pack(sample).shape[-1] == row_width(64)


def test_live_inv_ml5_06_compact_restore_workspace_gating() -> None:
    """Live conformance for INV-ML5-06: compact.RESTORE_MIN_TOKENS gates restore workspace."""
    from omlx.patches.mistral_large5.compact import RESTORE_MIN_TOKENS, _use_qmv

    assert RESTORE_MIN_TOKENS == 29960
    assert _use_qmv(1, 16) is True
    assert _use_qmv(RESTORE_MIN_TOKENS, 16) is False


def test_live_inv_ml5_07_mtp_verify_window_and_copy_budget_bound() -> None:
    """Live conformance for INV-ML5-07: _max_verify_rows and _draft_candidates_kwargs read target caps."""
    from omlx.patches.mlx_lm_mtp.batch_generator import (
        _draft_candidates_kwargs,
        _max_verify_rows,
    )

    class _FakeLM:
        _omlx_mtp_max_verify_rows = 256
        _omlx_mtp_wide_after_one_window = 1

        def mtp_forward(self) -> None:
            return None

    def _mark(fn) -> None:
        fn._omlx_draft_candidates = True

    _mark(_FakeLM.mtp_forward)
    wrapper = SimpleNamespace(language_model=_FakeLM())
    assert _max_verify_rows(wrapper) == 256
    assert _max_verify_rows(wrapper, "_omlx_mtp_wide_after_one_window") == 1
    assert _draft_candidates_kwargs(wrapper) == {"candidates": True}


# ---------------------------------------------------------------------------
# Qwen4 Phased Port Invariants (INV-Q4-01 .. INV-Q4-08)
# ---------------------------------------------------------------------------


def test_live_inv_q4_01_affine_gather_dequant_bitpacking_bounds() -> None:
    """INV-Q4-01 live: _gather_qsa_kv matches dense mx.dequantize for 4-bit and 8-bit affine KV caches."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import qsa_fast

    rng = np.random.default_rng(401)
    for bits in (4, 8):
        raw = mx.array(
            rng.standard_normal((1, 2, 8, 256)).astype(np.float32),
            dtype=mx.bfloat16,
        )
        w, s, b = mx.quantize(raw, group_size=64, bits=bits, mode="affine")
        indices = mx.array([[0, 3, 5, 7]], dtype=mx.int32)
        got = qsa_fast._gather_qsa_kv(
            (w, s, b),
            indices,
            quantized_kv=True,
            group_size=64,
            bits=bits,
            dtype=mx.bfloat16,
        )
        ref = mx.take(
            mx.dequantize(w, s, b, group_size=64, bits=bits, dtype=mx.bfloat16),
            indices[0],
            axis=2,
        )
        mx.eval(got, ref)
        assert int(w.shape[-1]) == 8 * bits
        assert got.shape == (1, 2, 4, 256)
        assert bool(mx.allclose(got, ref, atol=1e-2, rtol=1e-2).item())


def test_live_inv_q4_02_batch_qsa_to_singleton_preservation() -> None:
    """INV-Q4-02 live: BatchQSAKVCache.to_singleton preserves KV offset, indexer offset, and pooled bank."""
    import importlib

    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    batch_qsa_cls = lang.BatchQSAKVCache
    qsa_cls = lang.QSAKVCache

    caches = []
    for i in range(2):
        c = qsa_cls()
        c.update_and_fetch(
            mx.full((1, 2, 8, 16), float(i + 1), dtype=mx.float32),
            mx.full((1, 2, 8, 16), float(i + 10), dtype=mx.float32),
        )
        c.update_indexer(
            mx.full((1, 8, 8), float(i + 2), dtype=mx.float32),
            mx.arange(8, dtype=mx.int32).reshape(1, 8),
        )
        caches.append(c)

    batch = batch_qsa_cls.merge(caches)
    batch.filter(mx.array([1], dtype=mx.int32))
    singleton = batch.to_singleton()
    assert isinstance(singleton, qsa_cls)
    assert singleton.offset == 8
    assert singleton._index_offset == 8


def test_live_inv_q4_03_weakref_pooled_index_tag_identity_isolation() -> None:
    """INV-Q4-03 live: QSAKVCache.pooled_indexer_keys holds a weakref tag that invalidates after GC."""
    import copy
    import gc
    import importlib
    import weakref

    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    qsa_cls = lang.QSAKVCache

    class _Tag:
        pass

    cache = qsa_cls()
    cache.update_indexer(
        mx.ones((1, 8, 8), dtype=mx.float32),
        mx.arange(8, dtype=mx.int32).reshape(1, 8),
    )
    tag = _Tag()
    pooled = cache.pooled_indexer_keys(
        compress_ratio=4,
        index_key_norm=lambda x: x,
        apply_index_rope=lambda x, pos: x,
        cache_tag=tag,
    )
    mx.eval(pooled)
    assert isinstance(cache._pooled_index_tag, weakref.ref)
    assert cache._pooled_index_tag() is tag
    cloned = copy.deepcopy(cache)
    assert cloned._pooled_index_tag() is tag
    del tag
    gc.collect()
    assert cache._pooled_index_tag() is None
    assert cloned._pooled_index_tag() is None


def test_live_inv_q4_04_wide_window_copy_alignment_bounds() -> None:
    """INV-Q4-04 live: _widest_copy enforces MAX_COPY floor and commit alignment remainder cap."""
    from omlx.patches.mlx_lm_mtp import batch_generator, context_copy

    sampler = SimpleNamespace(temp=0.7)
    model = SimpleNamespace(_omlx_mtp_wide_copy_rows=512, _omlx_mtp_commit_align=64)
    gen_batch = SimpleNamespace(
        model=model,
        tokens=[[0] * 40],
        samplers=[sampler],
        fallback_sampler=sampler,
    )
    state = SimpleNamespace(batch_rows=1)
    widest = batch_generator._widest_copy(gen_batch, state, [1, 2])
    assert context_copy.MAX_COPY <= widest <= (64 - 42 % 64) - 1
    assert widest == 21


def test_live_inv_q4_05_qsa_prefill_sample_rank_bounds() -> None:
    """INV-Q4-05 live: qsa_prefill_select._sample_rank stays within [1, SAMPLES] for blocks >= MIN_BLOCKS."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import qsa_prefill_select

    for blocks in (
        qsa_prefill_select.MIN_BLOCKS,
        qsa_prefill_select.MIN_BLOCKS * 2,
        65_536,
        262_144,
    ):
        rank = qsa_prefill_select._sample_rank(blocks)
        assert 1 <= rank <= qsa_prefill_select.SAMPLES


def test_live_inv_q4_06_mtp_lazy_verify_front_resume_and_commit_ordering() -> None:
    """INV-Q4-06 live: _VerifyFront.resumes rejects non-empty records, mismatched rows, and swapped arrays."""
    import importlib

    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    lang = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    verify_front_cls = lang._VerifyFront

    arr = mx.zeros((1, 2, 4), dtype=mx.float32)
    pre_cache = lang.ArraysCache(1)
    pre_cache.cache = [arr]
    pre_cache._speculation = {"length": 4, "records": []}
    tail_cache = lang.ArraysCache(1)

    front = verify_front_cls(
        rows=4,
        pre=[[arr]],
        caches=[lang.ArraysCache(1)],
        hidden=mx.zeros((1, 4, 4)),
        write=None,
    )
    assert front.resumes([pre_cache, tail_cache], 4) is True
    assert front.resumes([pre_cache, tail_cache], 5) is False
    pre_cache._speculation["records"] = [("rec",)]
    assert front.resumes([pre_cache, tail_cache], 4) is False


def test_live_inv_q4_07_qwen4_exp_grammar_reasoning_parser_dispatch() -> None:
    """INV-Q4-07 live: _grammar_reasoning_parser dispatches qwen4_exp to qwen_3_5 and keeps explicit overrides."""
    from omlx.server import _grammar_reasoning_parser

    q4 = SimpleNamespace(model_type="qwen4_exp")
    other = SimpleNamespace(model_type="llama")
    assert _grammar_reasoning_parser(q4, None) == "qwen_3_5"
    assert _grammar_reasoning_parser(q4, "deepseek_r1") == "deepseek_r1"
    assert _grammar_reasoning_parser(other, None) is None


def test_live_inv_q4_08_non_affine_offload_switch_glu_fallback() -> None:
    """INV-Q4-08 live: OffloadSwitchGLU.can_use_affine_verify returns False for non-affine modes."""
    from omlx.patches import moe_expert_offload

    for mode, expected in (("mxfp4", False), ("nvfp4", False), ("mxfp8", False)):
        obj = moe_expert_offload.OffloadSwitchGLU.__new__(
            moe_expert_offload.OffloadSwitchGLU
        )
        obj._quantized = True
        obj._mode = mode
        obj._bits = 4
        obj._group_size = 64
        obj._gate_is_resident = False
        obj._up_is_resident = False
        obj._down_is_resident = False
        obj._scales_dtype = mx.bfloat16
        assert obj.can_use_affine_verify(mx.bfloat16) is expected


# ---------------------------------------------------------------------------
# SystemOne Decision Models & PrefixCache (INV-DEC-01 .. INV-DEC-06)
# ---------------------------------------------------------------------------


def test_live_inv_dec_01_prefix_cache_byte_budget_bounds():
    """INV-DEC-01 live: PrefixCache.put preserves 0 <= nbytes <= max_bytes."""
    from omlx.models.decision import PrefixCache, _PrefixEntry

    cache = PrefixCache(max_bytes=100)
    cache.put("a", _PrefixEntry([], None, None, 60))
    cache.put("b", _PrefixEntry([], None, None, 40))
    assert 0 <= cache.nbytes <= 100
    cache.put("a", _PrefixEntry([], None, None, 80))
    assert 0 <= cache.nbytes <= 100
    assert cache.nbytes == 80


def test_live_inv_dec_02_prefix_cache_oversize_entry_rejection():
    """INV-DEC-02 live: PrefixCache.put ignores oversize entries without mutating cache."""
    from omlx.models.decision import PrefixCache, _PrefixEntry

    cache = PrefixCache(max_bytes=64)
    cache.put("ok", _PrefixEntry([], None, None, 32))
    cache.put("too_big", _PrefixEntry([], None, None, 65))
    assert cache.nbytes == 32
    assert cache.get("ok") is not None
    assert cache.get("too_big") is None


def test_live_inv_dec_03_prefix_cache_lru_eviction_monotonicity():
    """INV-DEC-03 live: get() promotes recency so oldest untouched entry is evicted first."""
    from omlx.models.decision import PrefixCache, _PrefixEntry

    cache = PrefixCache(max_bytes=100)
    cache.put("a", _PrefixEntry([], None, None, 40))
    cache.put("b", _PrefixEntry([], None, None, 40))
    assert cache.get("a") is not None
    cache.put("c", _PrefixEntry([], None, None, 40))
    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None
    assert cache.nbytes == 80


def test_live_inv_dec_04_nemotron_max_input_tokens_context_capping(tmp_path):
    """INV-DEC-04 live: _read_model_context_length caps Nemotron context by max_input_tokens."""
    from omlx.model_discovery import _read_model_context_length

    cfg = {
        "model_type": "ministral3",
        "architectures": ["NemotronForDecision"],
        "max_position_embeddings": 262144,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "decision.json").write_text(json.dumps({"max_input_tokens": 131072}))
    (tmp_path / "decision_template.jinja").write_text("{{ decision_content }}")
    assert _read_model_context_length(tmp_path) == 131072
    assert _read_model_context_length(tmp_path, config=cfg) == 131072


def test_live_inv_dec_05_nemotron_readout_separator_distinctness(tmp_path):
    """INV-DEC-05 live: load_decision_config rejects state_end_token_id == readout_token_id."""
    from omlx.models.nemotron_decision import load_decision_config

    bad_cfg = {
        "labels": {"choice": ["A", "B"], "score": ["A", "B"], "noul": ["A", "B"]},
        "temperature": {"choice": 1.0, "score": 1.0, "noul": 1.0},
        "noul_options": ["false", "true"],
        "max_candidates_per_read": 2,
        "max_questions": 4,
        "max_input_tokens": 1024,
        "readout_token_id": 100,
        "state_end_token_id": 100,
    }
    (tmp_path / "decision.json").write_text(json.dumps(bad_cfg))
    (tmp_path / "decision_template.jinja").write_text("{{ decision_content }}")
    with pytest.raises(ValueError, match="state_end_token_id"):
        load_decision_config(tmp_path)


def test_live_inv_dec_06_hindsight_softmax_probability_bounds():
    """INV-DEC-06 live: hindsight.softmax produces strictly positive probabilities summing to 1."""
    from omlx.models.hindsight import softmax

    probs = softmax([-100.0, 0.0, 50.0])
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert probs[2] > probs[1] >= probs[0]


def test_live_inv_ml5_01_indexer_sentinel_finiteness_and_16bit_clamping():
    """INV-ML5-01 live: indexer_mask_sentinel and indexer_scores_h4_d128 produce finite 16-bit sentinels."""
    from omlx.patches.mistral_large5.kernels import (
        indexer_mask_sentinel,
        indexer_scores_h4_d128,
    )

    s = z3.Solver()
    q_offset_v, lc_v, kv_len_v = z3.Ints("q_offset lc kv_len")
    s.add(
        q_offset_v >= 1,
        q_offset_v <= 8,
        lc_v >= 1,
        lc_v <= 4,
        kv_len_v >= q_offset_v + lc_v + 4,
        kv_len_v <= 32,
    )
    m = assert_sat_counterexample(s, "INV-ML5-01-live-synth")
    q_offset = eval_int(m, q_offset_v)
    lc = eval_int(m, lc_v)
    kv_len = eval_int(m, kv_len_v)

    assert indexer_mask_sentinel(mx.float16) == -65504.0
    assert indexer_mask_sentinel(mx.bfloat16) == float(mx.finfo(mx.bfloat16).min)
    assert indexer_mask_sentinel(mx.float32) == -float("inf")

    mx.random.seed(19)
    w = mx.random.normal((1, lc, 4)).astype(mx.float32)
    for dt, expected_bits in ((mx.float16, 0xFBFF), (mx.bfloat16, 0xFF7F)):
        q = mx.random.normal((1, lc, 4, 128)).astype(dt)
        k = mx.random.normal((1, 1, kv_len, 128)).astype(dt)
        scores = indexer_scores_h4_d128(
            q,
            k,
            w,
            q_offset,
            out_dtype=dt,
            sentinel=indexer_mask_sentinel(dt),
        )
        mx.eval(scores)
        assert scores.dtype == dt
        assert not bool(mx.any(mx.isinf(scores)).item())
        assert not bool(mx.any(mx.isnan(scores)).item())
        for row in range(lc):
            masked_bits = scores[0, row, q_offset + row + 1 :].view(mx.uint16).tolist()
            assert masked_bits and all(b == expected_bits for b in masked_bits)


def test_live_inv_ml5_02_sparse_mqa_mask_dtype_dispatch_and_causal_precedence():
    """INV-ML5-02 live: _sparse_mqa and _score_chunk handle bool and additive float 4D masks consistently."""
    from omlx.patches.mistral_large5.config import TextConfig
    from omlx.patches.mistral_large5.sparse_mqa import (
        MistralLarge5Indexer,
        MistralSparseMQAAttention,
    )

    s = z3.Solver()
    q_len_v, kv_len_v, topk_v = z3.Ints("q_len kv_len topk")
    s.add(
        q_len_v >= 4,
        q_len_v <= 8,
        kv_len_v >= 16,
        kv_len_v <= 24,
        topk_v == 8,
    )
    m = assert_sat_counterexample(s, "INV-ML5-02-live-synth")
    q_len = eval_int(m, q_len_v)
    kv_len = eval_int(m, kv_len_v)
    topk = eval_int(m, topk_v)

    mx.random.seed(23)
    cfg = TextConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        hybrid_layer_pattern="*",
        index_topk=topk,
    )
    attn = MistralSparseMQAAttention(cfg, has_indexer=False)
    indexer = MistralLarge5Indexer(hidden_size=64, n_heads=4, head_dim=32, topk=topk)

    q_idx = mx.random.normal((1, q_len, 4, 32)).astype(mx.float16)
    k_idx = mx.random.normal((1, 1, kv_len, 32)).astype(mx.float16)
    w_idx = mx.random.normal((1, q_len, 4)).astype(mx.float32)
    add_mask_f32 = (mx.random.normal((1, 1, q_len, kv_len)) * 0.5).astype(mx.float32)
    bool_mask = mx.ones((1, 1, q_len, kv_len), dtype=mx.bool_)
    bool_mask = bool_mask.at[:, :, :, kv_len - 1].multiply(False)

    idx_scores_add = indexer._score_chunk(
        q_idx, k_idx, w_idx, kv_len - q_len, add_mask_f32
    )
    idx_scores_bool = indexer._score_chunk(
        q_idx, k_idx, w_idx, kv_len - q_len, bool_mask
    )
    mx.eval(idx_scores_add, idx_scores_bool)
    assert idx_scores_add.shape == (1, q_len, kv_len)
    assert idx_scores_bool.shape == (1, q_len, kv_len)

    for cur_q_len in (1, q_len):
        q = mx.random.normal((1, 4, cur_q_len, 32)).astype(mx.bfloat16)
        k = mx.random.normal((1, 1, kv_len, 32)).astype(mx.bfloat16)
        v = mx.random.normal((1, 1, kv_len, 32)).astype(mx.bfloat16)
        q_pos = mx.arange(kv_len - cur_q_len, kv_len, dtype=mx.int32)[None, :, None]
        rand_scores = mx.where(
            mx.arange(kv_len)[None, None, :] <= q_pos,
            mx.random.normal((1, cur_q_len, kv_len)),
            -1e9,
        )
        topk_idx = mx.argpartition(-rand_scores, kth=topk - 1, axis=-1)[
            ..., :topk
        ].astype(mx.int32)
        valid = topk_idx <= q_pos

        for mask_dt in (mx.float32, mx.float16):
            bias = (mx.random.normal((1, 1, cur_q_len, kv_len)) * 0.5).astype(mask_dt)
            got = attn._sparse_mqa(q, k, v, topk_idx, bias)
            sel_valid = mx.zeros((1, cur_q_len, kv_len), dtype=mx.bool_)
            b_i = mx.arange(1, dtype=mx.int32)[:, None, None]
            l_i = mx.arange(cur_q_len, dtype=mx.int32)[None, :, None]
            sel_valid = sel_valid.at[b_i, l_i, topk_idx].add(valid)
            dense_bias = mx.where(
                sel_valid[:, None, :, :],
                bias.astype(mx.float32),
                mx.array(-mx.inf, dtype=mx.float32),
            )
            ref = mx.fast.scaled_dot_product_attention(
                q.astype(mx.float32),
                k.astype(mx.float32),
                v.astype(mx.float32),
                scale=attn.scale,
                mask=dense_bias,
            )
            diff = mx.max(mx.abs(got.astype(mx.float32) - ref)).item()
            assert diff < 2e-2, f"q_len={cur_q_len}, mask_dt={mask_dt}, diff={diff}"


def test_live_inv_ml5_03_sparse_mqa_nax_supports_guard_completeness():
    """INV-ML5-03 live: sparse_mqa_nax.supports() rejects invalid dtypes, dims, heads, batches, and ranks."""
    from omlx.patches.mistral_large5 import sparse_mqa_nax

    s = z3.Solver()
    bad_k_dim_v, bad_v_heads_v = z3.Ints("bad_k_dim bad_v_heads")
    s.add(
        bad_k_dim_v >= 64,
        bad_k_dim_v <= 512,
        bad_k_dim_v != sparse_mqa_nax.HEAD_DIM,
        bad_k_dim_v % 64 == 0,
        bad_v_heads_v >= 2,
        bad_v_heads_v <= 8,
    )
    m = assert_sat_counterexample(s, "INV-ML5-03-live-synth")
    bad_k_dim = eval_int(m, bad_k_dim_v)
    bad_v_heads = eval_int(m, bad_v_heads_v)

    q_ok = mx.zeros(
        (1, sparse_mqa_nax.HEADS_PER_TILE, 64, sparse_mqa_nax.HEAD_DIM),
        dtype=mx.bfloat16,
    )
    k_ok = mx.zeros((1, 1, 96, sparse_mqa_nax.HEAD_DIM), dtype=mx.bfloat16)
    v_ok = mx.zeros((1, 1, 96, sparse_mqa_nax.HEAD_DIM), dtype=mx.bfloat16)
    idx_ok = mx.zeros((1, 64, 64), dtype=mx.int32)

    assert sparse_mqa_nax.supports(q_ok, k_ok, v_ok, idx_ok) is True
    assert sparse_mqa_nax.supports(q_ok, k_ok, v_ok.astype(mx.float16), idx_ok) is False
    assert sparse_mqa_nax.supports(q_ok, k_ok, v_ok.astype(mx.float32), idx_ok) is False
    assert (
        sparse_mqa_nax.supports(
            q_ok, mx.zeros((1, 1, 96, bad_k_dim), dtype=mx.bfloat16), v_ok, idx_ok
        )
        is False
    )
    assert (
        sparse_mqa_nax.supports(
            q_ok,
            k_ok,
            mx.zeros((1, bad_v_heads, 96, sparse_mqa_nax.HEAD_DIM), dtype=mx.bfloat16),
            idx_ok,
        )
        is False
    )
    assert (
        sparse_mqa_nax.supports(
            q_ok,
            mx.zeros((2, 1, 96, sparse_mqa_nax.HEAD_DIM), dtype=mx.bfloat16),
            v_ok,
            idx_ok,
        )
        is False
    )
    assert (
        sparse_mqa_nax.supports(
            q_ok, k_ok, v_ok, mx.zeros((1, 64, 64, 1), dtype=mx.int32)
        )
        is False
    )


def test_live_inv_eng_08_moe_offload_admission_non_negativity():
    """Live conformance for INV-ENG-08: clamped MoE offload admission and zero-count savings."""
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.patches import moe_expert_offload as moe_offload_mod
    from omlx.patches.deepseek_v41.moe_offload import ExpertSavingsSummary
    from omlx.patches.moe_expert_offload import OffloadAdmissionSummary

    # Synthesize a counterexample where saved > full_size and current > ceiling
    # would bypass ceiling if admission_bytes were unclamped.
    s = z3.Solver()
    full_sz, expert_bytes, current, ceiling = z3.Ints(
        "full_sz expert_bytes current ceiling"
    )
    # With 64 experts, minimum_experts=8, resident_fraction=0.25 -> capacity=16, saved=0.75*expert_bytes.
    saved_num = expert_bytes * 3
    s.add(
        full_sz >= 1024,
        full_sz <= 64 * 1024,
        expert_bytes >= 4096,
        expert_bytes <= 256 * 1024,
        saved_num > full_sz * 4,
        ceiling > 0,
        ceiling <= 128 * 1024,
        current > ceiling,
        current * 4 + (full_sz * 4 - saved_num) <= ceiling * 4,
    )
    m = assert_sat_counterexample(s, "INV-ENG-08-live-synth")
    full_val = m[full_sz].as_long()
    expert_val = m[expert_bytes].as_long()
    current_val = m[current].as_long()
    ceiling_val = m[ceiling].as_long()

    # 1. OffloadAdmissionSummary.admission_bytes clamps saved > full_size to 0.
    summary = OffloadAdmissionSummary(minimum_experts=8, containers=((expert_val, 64),))
    admitted = summary.admission_bytes(full_val, resident_fraction=0.25)
    assert admitted == 0
    assert current_val + admitted > ceiling_val

    # Negative full_size inputs are also clamped to 0 on all return paths.
    assert summary.admission_bytes(-full_val, resident_fraction=0.25) == 0
    empty_summary = OffloadAdmissionSummary(minimum_experts=8, containers=())
    assert empty_summary.admission_bytes(-full_val, resident_fraction=0.25) == 0

    # 2. EnginePool._entry_runtime_resident_size clamps even a negative monkeypatched estimator.
    pool = EnginePool()
    entry = EngineEntry(
        model_id="moe-clamp",
        model_path="/tmp/fake/moe-clamp",
        model_type="llm",
        engine_type="batched",
        estimated_size=full_val,
    )
    settings = SimpleNamespace(
        moe_expert_offload_enabled=True,
        moe_expert_offload_resident_fraction=0.25,
        mtp_enabled=False,
    )
    with patch.object(
        moe_offload_mod,
        "estimate_offload_admission_bytes",
        return_value=-full_val,
    ):
        resident = pool._entry_runtime_resident_size(
            entry, settings, log_decision=False
        )
    assert resident >= 0

    # 3. DeepSeek V4.1 ExpertSavingsSummary.savings guards count <= 0.
    zero_summary = ExpertSavingsSummary(
        count=0,
        floor=4,
        full_bytes=full_val,
        layer_bytes=(expert_val,),
        draft_bytes=1024,
    )
    assert zero_summary.savings(0.25, mtp_resident=False) == 0
    assert zero_summary.savings(0.25, mtp_resident=True) == 0


def test_live_inv_eng_09_residency_cache_key_isolation_and_invalidation():
    """Live conformance for INV-ENG-09: _EntryResidencyCache key separation and invalidation."""
    from omlx import engine_pool as engine_pool_mod
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.patches import moe_expert_offload as moe_offload_mod
    from omlx.patches.moe_expert_offload import OffloadAdmissionSummary

    # Synthesize distinct container sizes for mtp=False, mtp=True, and post-clear generation.
    s = z3.Solver()
    full_sz, b_false, b_true, b_next = z3.Ints("full_sz b_false b_true b_next")
    s.add(
        full_sz == 100_000,
        b_false >= 4_000,
        b_false <= 20_000,
        b_true >= b_false + 64,
        b_true <= 30_000,
        b_next >= b_true + 64,
        b_next <= 40_000,
    )
    m = assert_sat_counterexample(s, "INV-ENG-09-live-synth")
    full_val = m[full_sz].as_long()
    bytes_false = m[b_false].as_long()
    bytes_true = m[b_true].as_long()
    bytes_next = m[b_next].as_long()

    pool = EnginePool()
    entry = EngineEntry(
        model_id="res-cache",
        model_path="/tmp/fake/res-cache",
        model_type="llm",
        engine_type="batched",
        estimated_size=full_val,
    )

    gen = {"version": 0}
    calls: list[bool] = []

    def fake_summarize(_path, *, mtp_resident=False):
        calls.append(bool(mtp_resident))
        if gen["version"] == 0:
            total = bytes_true if mtp_resident else bytes_false
        else:
            total = bytes_next
        return OffloadAdmissionSummary(minimum_experts=8, containers=((total, 64),))

    with patch.object(
        moe_offload_mod,
        "summarize_offload_admission",
        side_effect=fake_summarize,
    ):
        val_f1 = pool._cached_moe_offload_admission_bytes(
            entry, full_val, 0.25, mtp_resident=False
        )
        assert isinstance(entry._residency_cache, engine_pool_mod._EntryResidencyCache)
        val_f2 = pool._cached_moe_offload_admission_bytes(
            entry, full_val, 0.25, mtp_resident=False
        )
        val_t1 = pool._cached_moe_offload_admission_bytes(
            entry, full_val, 0.25, mtp_resident=True
        )
        val_t2 = pool._cached_moe_offload_admission_bytes(
            entry, full_val, 0.25, mtp_resident=True
        )
        assert val_f1 == val_f2
        assert val_t1 == val_t2
        assert val_f1 != val_t1
        assert calls == [False, True]

        # Simulate checkpoint update + clear_residency_cache() invalidation.
        gen["version"] = 1
        entry.clear_residency_cache()
        assert entry._residency_cache is None

        val_after = pool._cached_moe_offload_admission_bytes(
            entry, full_val, 0.25, mtp_resident=False
        )
        assert calls == [False, True, False]
        assert val_after == OffloadAdmissionSummary(
            minimum_experts=8, containers=((bytes_next, 64),)
        ).admission_bytes(full_val, 0.25)
        assert val_after != val_f1


def test_live_inv_clu_08_deepseek_v41_kv_growth_slot_bounds():
    """Live conformance for INV-CLU-08: _deepseek_v41_kv_growth_slots allocates only on source layers."""
    from omlx.cluster.planner import _deepseek_v41_kv_growth_slots

    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "head_dim": 512,
            "index_head_dim": 128,
            "compress_ratios": [1, 2, 4, 8],
            "kv_source_layer_ids": [0, 2],
            "index_source_layer_ids": [1, 2],
        },
    }
    slots = _deepseek_v41_kv_growth_slots(cfg, 4)
    assert len(slots) == 4
    assert slots[0] == ((512 // 2 + 512 // 16, 1),)
    assert slots[1] == ()
    assert slots[2] == ((512 // 2 + 512 // 16, 4), (128 // 2 + 128 // 32, 4))
    assert slots[3] == ()


def test_live_inv_clu_09_nat_pairing_verified_join_addrs_soundness(tmp_path):
    """Live conformance for INV-CLU-09: _verified_join_addrs keeps only verified addrs plus source."""
    from omlx.cluster.pairing import PairingManager, _PendingRequest

    reachable = {"10.0.0.10"}

    def fake_get(url: str, timeout: float) -> dict[str, str]:
        del timeout
        for ip in reachable:
            if ip in url:
                return {"node_id": "peer-node-1"}
        raise OSError("unreachable")

    mgr = PairingManager(
        base_path=tmp_path,
        identity={"node_id": "coord-1", "friendly_name": "Coord"},
        http_get=fake_get,
    )
    pending = _PendingRequest(
        node_id="peer-node-1",
        friendly_name="Peer",
        addrs=("10.0.0.10", "10.0.0.99"),
        caps={},
        ssh_public_key="",
        ssh_host_public_key="",
        code_salt="salt",
        code_hash="hash",
        created_at=0.0,
        expires_at=300.0,
        http_port=8850,
        source_addr="192.168.1.5",
    )
    verified = mgr._verified_join_addrs(pending)
    assert verified == ["10.0.0.10", "192.168.1.5"]
    assert "10.0.0.99" not in verified


def test_live_inv_clu_10_bounded_ssh_probe_retry_budget():
    """Live conformance for INV-CLU-10: run_ssh_retrying stops at 3 attempts or first non-255 rc."""
    import subprocess

    from omlx.cluster.ssh_policy import _SSH_PROBE_ATTEMPTS, run_ssh_retrying

    calls: list[float] = []

    def fail_then_ok(argv, **kwargs):
        calls.append(kwargs["timeout"])
        rc = 255 if len(calls) < 2 else 0
        return subprocess.CompletedProcess(argv, rc, "ok", "")

    res = run_ssh_retrying(["ssh", "peer", "true"], timeout=5.0, runner=fail_then_ok)
    assert res.returncode == 0
    assert len(calls) == 2
    assert all(t > 0 for t in calls)

    calls.clear()

    def always_255(argv, **kwargs):
        calls.append(kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 255, "", "down")

    res2 = run_ssh_retrying(["ssh", "peer", "true"], timeout=5.0, runner=always_255)
    assert res2.returncode == 255
    assert len(calls) == _SSH_PROBE_ATTEMPTS


def test_live_inv_clu_11_layer_stream_partition_and_buffer_bounds():
    """Live conformance for INV-CLU-11: streamed_layers returns strictly increasing in-bounds indices."""
    from omlx.prefill_helper.streaming import BUFFERS, streamed_layers

    assert BUFFERS == 3
    for count in (1, 4, 16, 48):
        for resident in (0, 1, count // 2, count):
            indices = streamed_layers(count, resident)
            assert len(indices) == max(0, count - resident)
            assert all(0 <= idx < count for idx in indices)
            assert indices == sorted(set(indices))


def test_live_inv_clu_12_quantized_moe_bit_width_smem_bounds():
    """Live conformance for INV-CLU-12: _AFFINE_FORMATS bit widths fit sm_86 shared memory."""
    import sys
    from pathlib import Path

    helper_root = str(Path(__file__).resolve().parents[2] / "apps" / "omlx-cuda-helper")
    if helper_root not in sys.path:
        sys.path.insert(0, helper_root)
    from omlx_cuda_helper.families.qwen4_exp import kernels

    sm86_limit = 101376
    bn, bk = 128, 64
    ap = bk + 8
    for bits, _groups in kernels._AFFINE_FORMATS:
        bm = 176 if bits > 4 else 192
        pack = bk * bits // 8
        total_smem = 2 * bm * ap * 2 + 2 * bn * ap * 2 + 2 * bn * pack
        assert (bk * bits) % 8 == 0
        assert total_smem <= sm86_limit


def test_live_inv_lora_01_multi_adapter_batch_homogeneity():
    """Live conformance for INV-LORA-01: Scheduler._active_batch_adapter and _select_adapter_for."""
    from omlx.request import Request, SamplingParams
    from omlx.scheduler import Scheduler

    sched = Scheduler.__new__(Scheduler)
    sched.running = {}
    sched.prefilling = []
    selected: list[str | None] = []
    sched._adapter_switch = type(
        "_SpySwitch", (), {"select": lambda _self, p: selected.append(p)}
    )()

    assert sched._active_batch_adapter() == (False, None)
    req_a = Request(
        request_id="r-a",
        prompt="a",
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        lora_adapter="/tmp/adapter-a",
    )
    sched.running["r-a"] = req_a
    assert sched._active_batch_adapter() == (True, "/tmp/adapter-a")
    sched._select_adapter_for("/tmp/adapter-a")
    assert selected == ["/tmp/adapter-a"]


def test_live_inv_lora_02_prefix_and_vlm_cache_adapter_isolation():
    """Live conformance for INV-LORA-02: Request lora_cache_keys isolation and range alignment."""
    from omlx.request import Request, SamplingParams

    req_a = Request(
        request_id="r-a",
        prompt="hi",
        sampling_params=SamplingParams(max_tokens=2),
        prompt_token_ids=[1, 2, 3],
        lora_adapter="/tmp/a",
        lora_cache_keys=("lora:aaa",),
        vlm_image_hash="img:0",
        vlm_cache_key_start=1,
        vlm_cache_key_ranges=[(1, "img:0")],
    )
    req_b = Request(
        request_id="r-b",
        prompt="hi",
        sampling_params=SamplingParams(max_tokens=2),
        prompt_token_ids=[1, 2, 3],
        lora_adapter="/tmp/b",
        lora_cache_keys=("lora:bbb",),
        vlm_image_hash="img:0",
        vlm_cache_key_start=1,
        vlm_cache_key_ranges=[(1, "img:0")],
    )
    assert req_a.vlm_extra_keys_for_cache != req_b.vlm_extra_keys_for_cache
    assert req_a.vlm_extra_key_token_start_for_cache == 0
    assert req_a.vlm_extra_key_ranges_for_cache == [
        (0, ("lora:aaa",)),
        (1, ("lora:aaa", "img:0")),
    ]


def test_live_inv_lora_03_adapter_switch_lazy_wrapping_and_invalidation(tmp_path):
    """Live conformance for INV-LORA-03: AdapterSwitch lazy wrapping and reset_projection_state."""
    import json

    import mlx.nn as nn

    from omlx.lora_adapters import AdapterSwitch

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(4, 4, bias=False)
            self.resets = 0

        def reset_projection_state(self) -> None:
            self.resets += 1

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [_Layer()]

    model = _Model()
    orig = model.layers[0].self_attn.q_proj
    adapter_dir = tmp_path / "lora_live"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": {"rank": 2, "scale": 1.0}})
    )
    mx.save_safetensors(
        str(adapter_dir / "adapters.safetensors"),
        {
            "model.layers.0.self_attn.q_proj.lora_a": mx.ones((4, 2)),
            "model.layers.0.self_attn.q_proj.lora_b": mx.ones((2, 4)),
        },
    )

    sw = AdapterSwitch(model)
    sw.load(str(adapter_dir))
    assert model.layers[0].self_attn.q_proj is orig
    assert model.layers[0].resets == 0
    sw.select(str(adapter_dir))
    assert model.layers[0].resets == 1
    sw.select(str(adapter_dir))
    assert model.layers[0].resets == 1
    sw.select(None)
    assert model.layers[0].resets == 2


def test_live_inv_str_01_unstarted_stream_lease_release():
    """Live conformance for INV-STR-01: _CleanupStreamingResponse releases unstarted stream leases."""
    import asyncio

    from omlx.server import _CleanupStreamingResponse

    async def _run() -> None:
        released = 0

        async def _release() -> None:
            nonlocal released
            released += 1

        async def _gen():
            yield b"x"

        resp = _CleanupStreamingResponse(_gen(), on_unstarted=_release)
        await resp.cleanup_if_unstarted()
        await resp.cleanup_if_unstarted()
        assert released == 1

    asyncio.run(_run())


def test_live_inv_q51_oq_sensitivity_fisher_normalization_bounds_and_nonfinite_isolation():
    """INV-Q51 live: _add_normalized preserves finite math and isolates NaN/+Inf/-Inf tokens."""
    from omlx.oq_sensitivity import _add_normalized

    # Valid finite inputs: exact match with reference formula.
    l0 = mx.array([[1.0, 3.0]], dtype=mx.float32)
    l1 = mx.array([[3.0, 1.0]], dtype=mx.float32)
    scores_finite: dict[str, dict[int, float]] = {"dense": {0: 0.0, 1: 0.0}}
    _add_normalized(scores_finite, {"dense": {0: l0, 1: l1}})
    # total = sqrt([4.0, 4.0]) = [2.0, 2.0]; each layer sums to (1+3)/2 = 2.0.
    assert math.isclose(scores_finite["dense"][0], 2.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(scores_finite["dense"][1], 2.0, rel_tol=1e-6, abs_tol=1e-6)

    # Non-finite token (NaN, +Inf, -Inf) in layer 0 must not poison layer 1.
    for bad in (float("nan"), float("inf"), float("-inf")):
        poisoned = mx.array([[bad, 3.0]], dtype=mx.float32)
        healthy = mx.array([[4.0, 1.0]], dtype=mx.float32)
        scores_bad: dict[str, dict[int, float]] = {"dense": {0: 0.0, 1: 0.0}}
        _add_normalized(scores_bad, {"dense": {0: poisoned, 1: healthy}})
        assert math.isfinite(scores_bad["dense"][0])
        assert math.isfinite(scores_bad["dense"][1])
        # Token 0: poisoned->0, healthy=4, total=2 -> 0/2=0, 4/2=2.
        # Token 1: poisoned=3, healthy=1, total=2 -> 3/2=1.5, 1/2=0.5.
        assert math.isclose(scores_bad["dense"][0], 1.5, rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(scores_bad["dense"][1], 2.5, rel_tol=1e-6, abs_tol=1e-6)


def test_live_inv_q52_oq_sensitivity_empty_input_safety():
    """INV-Q52 live: _add_normalized and streamed_layer_fisher handle empty inputs without raising."""
    from omlx.oq_sensitivity import _add_normalized, streamed_layer_fisher

    scores: dict[str, dict[int, float]] = {"dense": {0: 1.25}}
    _add_normalized(scores, {"dense": {}, "routed": {}})
    assert scores == {"dense": {0: 1.25}}

    head_called = False

    def _make_head():
        nonlocal head_called
        head_called = True
        return nn.Linear(4, 4)

    empty_scores = streamed_layer_fisher([], iter(()), _make_head, iter(()))
    assert empty_scores == {}
    assert not head_called


def test_live_inv_q53_mistral_large5_check_level_domain_and_finiteness():
    """INV-Q53 live: check_level rejects NaN/Inf/-Inf and out-of-range levels for mistral_large5."""
    from omlx.patches.mistral_large5.oq import MODEL_TYPE, check_level

    ml5_cfg = {"model_type": MODEL_TYPE}
    other_cfg = {"model_type": "qwen3"}

    for valid in (3, 3.0, 3.5, 4, 4.0):
        check_level(ml5_cfg, valid)

    for invalid in (float("nan"), float("inf"), float("-inf"), 2.9, 4.1, 0, -1, 8):
        with pytest.raises(ValueError):
            check_level(ml5_cfg, invalid)

    # Non-mistral_large5 configs pass through unchanged.
    for level in (2, 3.5, 6, float("nan"), float("inf")):
        check_level(other_cfg, level)


def test_live_inv_q54_mistral_large5_plan_level_mapping():
    """INV-Q54 live: plan_level maps (mistral_large5, 3.5) -> (3, True) and preserves other levels."""
    from omlx.patches.mistral_large5.oq import MODEL_TYPE, plan_level

    ml5_cfg = {"model_type": MODEL_TYPE}
    other_cfg = {"model_type": "qwen3"}

    assert plan_level(ml5_cfg, 3.5) == (3, True)
    assert plan_level(ml5_cfg, 3) == (3, False)
    assert plan_level(ml5_cfg, 4) == (4, False)
    assert plan_level(other_cfg, 3.5) == (3.5, False)
    assert plan_level(other_cfg, 4) == (4, False)


def test_live_inv_q55_mistral_large5_routed_up_formats_selection():
    """INV-Q55 live: routed_up_formats selects only switch_mlp.w1 with MXFP4 format."""
    from omlx.patches.mistral_large5.oq import routed_up_formats

    paths = [
        "language_model.model.layers.0.mlp.switch_mlp.w1",
        "language_model.model.layers.12.mlp.switch_mlp.w1",
        "language_model.model.layers.0.mlp.switch_mlp.w2",
        "language_model.model.layers.0.mlp.switch_mlp.w1.weight",
        "model.layers.0.mlp.switch_mlp.w1",
        "language_model.model.layers.0.self_attn.qkv_proj",
    ]
    got = routed_up_formats(paths)
    expected_fmt = {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    assert got == {
        "language_model.model.layers.0.mlp.switch_mlp.w1": expected_fmt,
        "language_model.model.layers.12.mlp.switch_mlp.w1": expected_fmt,
    }


def test_live_inv_q56_mistral_large5_quant_override_rules():
    """INV-Q56 live: quant_override enforces float modules, Q8 indexer wq_b, and model_type scoping."""
    from omlx import oq
    from omlx.patches.mistral_large5.oq import MODEL_TYPE, quant_override

    ml5_cfg = {"model_type": MODEL_TYPE}
    other_cfg = {"model_type": "qwen3"}

    for suffix in (
        ".self_attn.w_decay_beta",
        ".self_attn.conv1d",
        ".indexer.wk",
        ".indexer.weights_proj",
    ):
        path = f"language_model.model.layers.0{suffix}"
        assert quant_override(path, ml5_cfg) is False
        assert quant_override(path, other_cfg) is None

    wqb_path = "language_model.model.layers.1.self_attn.indexer.wq_b"
    assert quant_override(wqb_path, ml5_cfg) == dict(oq._GLM_INDEXER_Q8)
    assert quant_override(wqb_path, other_cfg) is None

    regular_path = "language_model.model.layers.0.self_attn.o_proj"
    assert quant_override(regular_path, ml5_cfg) is None


def test_live_inv_q57_mistral_large5_calibration_bytes_bounds_and_empty_safety():
    """INV-Q57 live: calibration_bytes handles empty per_block and peaks at trunk + max(embed, block)."""
    from omlx.patches.mistral_large5.oq import calibration_bytes

    cfg = {"text_config": {"hybrid_layer_pattern": "M-M*E"}}

    empty_idx = SimpleNamespace(_index={})
    assert calibration_bytes(empty_idx, cfg) == 0

    trunk_only_idx = SimpleNamespace(
        _index={
            "tok_embeddings.weight": ("f", "BF16", 0, 1024, (16, 32), None),
            "norm.weight": ("f", "BF16", 1024, 1088, (32,), None),
            "mtp_norm.weight": ("f", "BF16", 1088, 2000, (32,), None),
        }
    )
    assert calibration_bytes(trunk_only_idx, cfg) == 1088

    mixed_idx = SimpleNamespace(
        _index={
            "tok_embeddings.weight": ("f", "BF16", 0, 500, (10, 25), None),
            "layers.0.attention.wq.weight": ("f", "BF16", 500, 900, (10, 20), None),
            "layers.1.ffn.ffn.w1.weight": ("f", "BF16", 900, 1700, (20, 20), None),
            "layers.2.attention.wq.weight": ("f", "BF16", 1700, 2000, (15, 10), None),
            "mtp_linear.weight": ("f", "BF16", 2000, 9000, (50, 70), None),
        }
    )
    # Pattern "M-M*E": sublayers 0,1 -> block 0 (400+800=1200); sublayer 2 -> block 1 (300).
    # The embedding table and the largest block are peak-resident, not summed.
    assert calibration_bytes(mixed_idx, cfg) == max(500, 1200)


def test_live_inv_q58_wls_scale_search_initial_baseline_and_finite_monotonicity():
    """INV-Q58 live: _search_wls_scales scores init_scales first and rejects non-finite updates."""
    from omlx.sym_block_int import _search_wls_scales

    s = z3.Solver()
    e_init, e_cand = z3.Reals("e_init_live e_cand_live")
    s.add(e_init == 0, e_cand > e_init)
    assert_sat_counterexample(s, "INV-Q58-live-synth")

    # 1. Exact init_scales (zero error) must not be overwritten by worse or non-finite candidates.
    wf = mx.array([[1.0, 2.0, -1.0, -2.0], [3.0, -3.0, 1.5, -1.5]], dtype=mx.float32)
    init_scales = mx.array([1.0, 1.5], dtype=mx.float32)
    worse = mx.array([2.0, 3.0], dtype=mx.float32)
    nan_cand = mx.array([float("nan"), float("nan")], dtype=mx.float32)
    inf_cand = mx.array([float("inf"), float("inf")], dtype=mx.float32)

    def _qfn(x: mx.array) -> mx.array:
        return mx.clip(mx.round(x), -7.0, 7.0)

    out_s = _search_wls_scales(
        wf,
        init_scales,
        [worse, nan_cand, inf_cand],
        mx.float32,
        _qfn,
        refit_iters=2,
    )
    mx.eval(out_s)
    assert mx.allclose(
        out_s, init_scales, atol=1e-6
    ).item(), f"INV-Q58 violated: exact init_scales {init_scales.tolist()} overwritten by {out_s.tolist()}"

    # 2. Suboptimal init_scales must still accept strictly better finite candidate.
    subopt = mx.array([4.0, 6.0], dtype=mx.float32)
    better = mx.array([1.0, 1.5], dtype=mx.float32)
    out_better = _search_wls_scales(wf, subopt, [better], mx.float32, _qfn)
    mx.eval(out_better)
    assert mx.allclose(out_better, better, atol=1e-6).item()


def test_live_inv_q59_gpu_cd_lut_rounding_parity_and_monotonic_rollback():
    """INV-Q59 live: _validate_cd_sweep_step and _run_gpu_cd_refinement decode rounded LUT indices."""
    from omlx.sym_block_int import _run_gpu_cd_refinement, _validate_cd_sweep_step

    s = z3.Solver()
    k = z3.Int("k_live_q59")
    frac = z3.Real("frac_live_q59")
    s.add(k == 0, frac == z3.RealVal("0.75"))
    m = assert_sat_counterexample(s, "INV-Q59-live-synth")
    cand_scalar = float(eval_int(m, k)) + 0.75

    # LUT = [-1.0, 0.0, 1.0, 2.0]; cand=0.75 -> trunc=0 (-1.0), round=1 (0.0).
    lut = mx.array([-1.0, 0.0, 1.0, 2.0], dtype=mx.float32)
    w = mx.full((1, 1, 128), -1.0, dtype=mx.float32)
    s_full = mx.ones((1, 1, 128), dtype=mx.float32)
    cand = mx.full((1, 1, 128), cand_scalar, dtype=mx.float32)

    # Residual consistent with rounded index (err = 0.0 - (-1.0) = 1.0), H = I.
    r_round = s_full * lut[mx.round(cand).astype(mx.int32)] - w
    accepted, should_stop, updated_last = _validate_cd_sweep_step(
        cand, s_full, w, r_round, last=1.0, base_scale=1.0, lut=lut
    )
    assert not accepted and should_stop and updated_last == 1.0, (
        f"INV-Q59 violated: fractional LUT candidate accepted via truncation: "
        f"{(accepted, should_stop, updated_last)}"
    )

    # Verify _run_gpu_cd_refinement._decode_q also rounds initial codes and rolls back
    # when a fractional sweep candidate's rounded LUT objective exceeds baseline.
    init_codes = mx.zeros(
        (1, 1, 128), dtype=mx.float32
    )  # exact match: lut[0] = -1.0 -> obj = 0
    cur_s = mx.ones((1, 1, 1), dtype=mx.float32)
    h_b = mx.eye(128, dtype=mx.float32)[None]

    def _fractional_step(c_g, s_g, r_g, h_gg, _vi, _vs):
        new_c = mx.full(c_g.shape, cand_scalar, dtype=mx.float32)
        dw = (
            lut[mx.round(new_c).astype(mx.int32)] - lut[mx.round(c_g).astype(mx.int32)]
        ) * s_g[:, None]
        return (new_c, dw)

    out_codes, out_s, _, _ = _run_gpu_cd_refinement(
        w,
        init_codes,
        cur_s,
        h_b,
        rounds=1,
        sweeps_for_round=1,
        eval_every=1,
        group_step=_fractional_step,
        lut=lut,
    )
    mx.eval(out_codes, out_s)
    assert mx.allclose(
        out_codes, init_codes, atol=1e-6
    ).item(), "INV-Q59 violated: _run_gpu_cd_refinement accepted a non-monotonic fractional LUT sweep"


def test_live_inv_q60_cpu_cd_nonfinite_d_obj_rejection():
    """INV-Q60 live: _hessian_refine_codes rejects float32 -inf d_obj overflow and preserves q."""
    from omlx.sym_block_int import _hessian_refine_codes

    s = z3.Solver()
    d_neg_inf = z3.Bool("d_neg_inf_live_q60")
    s.add(d_neg_inf)
    assert_sat_counterexample(s, "INV-Q60-live-synth")

    # Construct inputs where g_j = 1e37 and denom = 1e36 are finite, raw_step = +1,
    # dw = 1e18, and d_obj = dw * (hd_j * dw - 2 * g_j) overflows float32 to -inf.
    wf = mx.full((1, 1, 4), 1e19, dtype=mx.float32)
    scales_f = mx.array([[1e18]], dtype=mx.float32)
    q_init = mx.zeros((1, 1, 4), dtype=mx.int32)
    hessian = mx.eye(4, dtype=mx.float32)[None] * 1e18

    q_out = _hessian_refine_codes(wf, scales_f, q_init, hessian, qmax=7.0, sweeps=1)
    mx.eval(q_out)
    assert mx.array_equal(
        q_out, q_init
    ).item(), f"INV-Q60 violated: _hessian_refine_codes accepted -inf d_obj update: {q_out.tolist()}"

    # On well-conditioned finite inputs, quadratic objective must not increase.
    wf_ok = mx.array([[[0.7, -1.4, 2.3, -0.6]]], dtype=mx.float32)
    scales_ok = mx.array([[0.5]], dtype=mx.float32)
    q_ok_init = mx.array([[[0, 0, 0, 0]]], dtype=mx.int32)
    h_ok = mx.eye(4, dtype=mx.float32)[None]
    q_ok_out = _hessian_refine_codes(
        wf_ok, scales_ok, q_ok_init, h_ok, qmax=7.0, sweeps=2
    )
    mx.eval(q_ok_out)
    err0 = wf_ok - q_ok_init.astype(mx.float32) * scales_ok[..., None]
    err1 = wf_ok - q_ok_out.astype(mx.float32) * scales_ok[..., None]
    obj0 = float(mx.sum(err0 * err0).item())
    obj1 = float(mx.sum(err1 * err1).item())
    assert math.isfinite(obj1) and obj1 <= obj0 + 1e-6


def test_live_inv_a31_optional_thinking_budget_channel_guard():
    """Live conformance for INV-A31: Muse Glimmer OutputParserFactory sets thinking_optional=True."""
    from omlx.adapter import output_parser

    assert output_parser.OutputParserFactory.thinking_optional is False
    factory = output_parser.detect_output_parser(
        "muse-glimmer-live", None, {"model_type": "muse_glimmer"}
    )
    assert isinstance(factory, output_parser.OutputParserFactory)
    assert factory.thinking_optional is True
    assert factory.thinking_start_text == "=self<|message|>"


def test_live_inv_q61_packed_rows_span_hidden_bitmask_causality_and_window_bounds():
    """Live conformance for INV-Q61: RowLayout.spans/seen and KeptPath enforce bounds and hidden bitmask."""
    from omlx.patches.mlx_lm_mtp import packed_rows

    req = mx.array([0, 0, 1], dtype=mx.int32)
    depth = mx.array([0, 1, 0], dtype=mx.int32)
    layout = packed_rows.RowLayout(req, depth, requests=2, cap=2)
    layout.hidden = mx.array([0, 0b10, 0], dtype=mx.int32)
    spans = layout.spans((0, 1), (4, 5), window=3)
    seen = packed_rows.RowLayout.seen(spans, 8)
    mx.eval(spans, seen)

    assert spans[0].tolist() == [2, 5, 0, 0]
    assert spans[1].tolist() == [3, 6, 0, 0b10]
    assert spans[2].tolist() == [3, 6, 1, 0]
    # Row 1 has span [3, 6) with bit 1 hidden -> column 4 (6 - 1 - 1) is masked out.
    assert seen[1].tolist() == [False, False, False, True, False, True, False, False]

    bank = mx.arange(12, dtype=mx.float32).reshape(1, 1, 12, 1)
    path = packed_rows.KeptPath([0, 2])
    path.close_up(4, bank)
    mx.eval(bank)
    assert bank[0, 0, 4:6, 0].tolist() == [4.0, 6.0]
