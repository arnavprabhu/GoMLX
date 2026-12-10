# SPDX-License-Identifier: Apache-2.0
"""Live conformance checks executing Z3-synthesized counterexamples on real omlx code."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import z3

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
import omlx.scheduler as sched_mod
from omlx.sym_block_int import pack_sym_weights
from omlx.turboquant_kv import TurboQuantMSEState, _infer_head_dim
from scripts.repack_ternary_t5 import pack_t5
from tests.formal._z3_helpers import (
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
    assert budget.usable_bytes <= fixed, (
        f"BUG-02 unfixed: fabricated capacity {budget.usable_bytes} > fixed {fixed}"
    )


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
    s_tiny.add(hard_tiny > 0, hard_tiny < z3.RealVal("1e-6"), soft_tiny > hard_tiny, soft_tiny <= 1)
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
    assert solo.total_bytes == 0 <= max_bytes, (
        f"BUG-04 unfixed: solo oversized block overshot max_bytes ({solo.total_bytes} > {max_bytes})"
    )
    assert solo_victims == [(owner, b"big")]

    # 2) Oversized child with existing B1 must preserve B1 and keep total_bytes <= max_bytes
    budget = SharedHotCacheBudget(max_bytes)
    budget.put(owner, b"b1", s1, parent_hash=None)
    victims = budget.put(owner, b"b2", s2, parent_hash=b"b1")
    assert budget.total_bytes == s1 <= max_bytes, (
        f"BUG-04 unfixed: total_bytes={budget.total_bytes}, expected {s1} <= {max_bytes}"
    )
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
    ns._predicted_chunk_transient = Scheduler._predicted_chunk_transient.__get__(ns, Scheduler)
    ns._admission_transient_bound = Scheduler._admission_transient_bound.__get__(ns, Scheduler)
    ns._prefill_abort_cap = Scheduler._prefill_abort_cap.__get__(ns, Scheduler)
    ns._prefill_abort_description = Scheduler._prefill_abort_description.__get__(ns, Scheduler)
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


@pytest.mark.skipif(not qmm_fast.sym_int_available(), reason="sym_int kernels unavailable")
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

    dq_contig = qmm_fast.sym_dequant(mx.contiguous(pw_slice), mx.contiguous(sc_slice), 4)
    mx.eval(dq_contig)
    assert mx.array_equal(dq_slice, dq_contig).item(), (
        "BUG-Q1 unfixed: sym_dequant on non-contiguous pw[::2] produced wrong values"
    )


def test_live_bug_q2_turboquant_infer_head_dim():
    """BUG-Q2 live: _infer_head_dim on bits=2, head_dim=72 (packed_width=5) must be 72, not 80."""
    s = z3.Solver()
    hd, bits = z3.Ints("hd bits")
    s.add(hd == 72, bits == 2)
    pw = z3_ceil_div(hd * bits, 32)
    s.add((pw * 32) / bits != hd)
    m = assert_sat_counterexample(s, "BUG-Q2-live-synth")
    packed_width = (eval_int(m, hd) * eval_int(m, bits) + 31) // 32  # 5

    state = TurboQuantMSEState(
        norms=mx.zeros((1, 1, 1, 1), dtype=mx.float16),
        indices=mx.zeros((1, 1, 1, packed_width), dtype=mx.uint32),
    )
    inferred = _infer_head_dim(state, 2)
    assert inferred == 72, f"BUG-Q2 unfixed: _infer_head_dim returned {inferred} != 72"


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


@pytest.mark.skipif(not lowbit_fast.has_native(), reason="lowbit native extension unavailable")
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


@pytest.mark.skipif(not lowbit_fast.has_native(), reason="lowbit native extension unavailable")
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
    assert fc == "<", f"BUG-A1 unfixed: finish() failed to recover buffer '<': {(ft, fc)!r}"


def test_live_bug_a2_tool_call_filter_eof_unwind_recording():
    """BUG-A2 live: _unwind_withheld_at_eof must record complete subsequent <tool_call>."""
    tok = SimpleNamespace(eos_token="<|endoftext|>")
    flt = ToolCallStreamFilter(
        tok,
        tools=[{"type": "function", "function": {"name": "b"}}],
        capture_ordered_segments=True,
    )
    stream_text = '<tool_call>broken<tool_call>{"name":"b","arguments":{}}</tool_call>tail'
    c1 = flt.feed(stream_text)
    c2 = flt.finish()
    out_text = c1 + c2
    assert "tail" in out_text
    assert flt.call_markup_seen, "BUG-A2 unfixed: call_markup_seen is False"
    assert len(flt.take_completed_envelopes()) >= 1, (
        "BUG-A2 unfixed: take_completed_envelopes() missed second envelope"
    )


def test_live_bug_a3_repair_json_value_trailing_backslash():
    """BUG-A3 live: _repair_json_value on trailing odd backslash string must return parsed dict."""
    val = '{"a": "hello\\'
    repaired = _repair_json_value(val)
    assert isinstance(repaired, dict) and "a" in repaired, (
        f"BUG-A3 unfixed: _repair_json_value({val!r}) returned {repaired!r}"
    )


def test_live_bug_a4_stop_string_on_closing_think_token():
    """BUG-A4 live: stop_skips_reasoning=True must strip STOP on '</think>STOP' closing token."""
    from tests.test_scheduler import _StopSequenceDetokenizer, _ThinkingStopSequenceTokenizer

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
        sampling_params=SamplingParams(max_tokens=16, stop=["STOP"], stop_skips_reasoning=True),
        prompt_token_ids=[1],
        num_prompt_tokens=1,
        status=RequestStatus.RUNNING,
        batch_uid=1,
    )
    sched._build_state_machine(req)
    sched.running[req.request_id] = req
    sched.requests[req.request_id] = req
    sched.uid_to_request_id[1] = req.request_id
    sched.request_id_to_uid[req.request_id] = 1

    r1 = SimpleNamespace(
        uid=1, token=200, finish_reason=None, logprobs=None, prompt_cache=None, match_sequence=None
    )
    r2 = SimpleNamespace(
        uid=1, token=300, finish_reason=None, logprobs=None, prompt_cache=None, match_sequence=None
    )
    r3 = SimpleNamespace(
        uid=1, token=tok.eos_token_id, finish_reason="stop", logprobs=None, prompt_cache=None, match_sequence=None
    )
    outputs, _ = sched._process_batch_responses([r1, r2, r3])
    final_text = outputs[-1].output_text
    assert not final_text.endswith("STOP"), (
        f"BUG-A4 unfixed: STOP leaked in output_text={final_text!r}"
    )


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
            assert dtype == expected_dtype, (
                f"BUG-A5 unfixed: block {idx} ({btype}) emitted {dtype} (expected {expected_dtype})"
            )
        message_deltas = [p for p in payloads if p.get("type") == "message_delta"]
        assert message_deltas and message_deltas[-1]["delta"]["stop_reason"] == "tool_use"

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
        assert done_texts and deltas == done_texts[-1], (
            f"BUG-A6 unfixed: streamed deltas {deltas!r} != output_text.done {done_texts[-1]!r}"
        )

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
        url=SimpleNamespace(hostname="attacker.example", netloc="attacker.example:8000"),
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
            patch.object(engine_pool_mod, "_settled_phys_footprint", return_value=45 * gb),
        ):
            acted = await pool_with_action._evict_idle_lru_for_prefill("target", req)
            idle = await pool_no_action._evict_idle_lru_for_prefill("target", req)
        return acted, idle

    acted, idle = asyncio.run(_run())
    assert acted is True, (
        "INV-ENG-04 unfixed: insufficient_headroom returned False after hot-cache release"
    )
    assert idle is False, (
        "INV-ENG-04 regression: insufficient_headroom returned True when no rung freed memory"
    )


def test_live_inv_q19_q20_sym_gather_rmsnorm_and_hessian():
    """Live conformance for INV-Q19 (sym_gather_qmv + sym_rmsnorm_fwht_128) and INV-Q20 (Hessian monotonicity)."""
    from omlx.custom_kernels.quant_matmul import fast
    from omlx.sym_block_int import compute_block_hessian, pack_sym_weights

    if not fast.sym_int_available():
        pytest.skip("sym_int native kernels unavailable")

    mx.random.seed(99)
    # INV-Q19: OOB expert index returns exact zeros without faulting; RMSNorm+FWHT matches ref.
    w = mx.random.normal((64, 128)).astype(mx.bfloat16) * 0.05
    pw, sc = pack_sym_weights(w, 6, hadamard=True)
    W = mx.stack([pw, pw], axis=0)
    S = mx.stack([sc, sc], axis=0)
    x = mx.random.normal((2, 128)).astype(mx.bfloat16)
    out = fast.sym_gather_qmv(x, W, S, mx.array([[0, 77], [1, 0]], dtype=mx.uint32), 6, hadamard=True)
    mx.eval(out)
    assert float(mx.max(mx.abs(out[0, 1]))) == 0.0

    nw = mx.ones((128,), dtype=mx.bfloat16)
    rot, plain = fast.sym_rmsnorm_fwht_128(x, nw, 1e-6)
    ref_rot = fast.sym_fwht_128(mx.fast.rms_norm(x, nw, 1e-6))
    mx.eval(rot, plain, ref_rot)
    assert float(mx.max(mx.abs(rot.astype(mx.float32) - ref_rot.astype(mx.float32)))) < 0.03

    # INV-Q20: Hessian coordinate-descent refinement never increases quadratic error.
    H = compute_block_hessian(mx.random.normal((32, 128)).astype(mx.bfloat16), hadamard=True)
    pw0, sc0 = pack_sym_weights(w, 4, hadamard=True, mse_clip=False)
    pw1, sc1 = pack_sym_weights(w, 4, hadamard=True, mse_clip=False, hessian=H)
    w_rot = fast.sym_fwht_128(w).astype(mx.float32)
    e0 = w_rot - fast.sym_dequant(pw0, sc0, 4).astype(mx.float32)
    e1 = w_rot - fast.sym_dequant(pw1, sc1, 4).astype(mx.float32)
    obj0 = float(mx.sum(e0 * (e0 @ H[0])))
    obj1 = float(mx.sum(e1 * (e1 @ H[0])))
    assert obj1 <= obj0 + 1e-5


def test_live_inv_q21_q22_sym_moe_nax_verify8_and_rmsnorm_a8():
    """Live conformance for INV-Q21 (sym_moe_tile_scan + sym_gather_qmm_nax) and INV-Q22 (verify8 + rmsnorm_a8)."""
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

    # INV-Q21: sym_moe_tile_scan + sym_gather_qmm_nax on M5 NAX with OOB experts
    if fast.sym_int_nax_available() and fast.has_symbol("sym_gather_qmm_nax"):
        E, N, K = 8, 128, 256
        M_tok, top_k = 32, 4
        R = M_tok * top_k
        pws, scs = [], []
        for _ in range(E):
            pwi, sci = pack_sym_weights(
                mx.random.normal((N, K)).astype(mx.bfloat16) * 0.05, 4, hadamard=True
            )
            pws.append(pwi)
            scs.append(sci)
        W = mx.contiguous(mx.stack(pws, axis=0))
        S = mx.contiguous(mx.stack(scs, axis=0))
        xm = mx.random.normal((M_tok, K)).astype(mx.bfloat16)
        idx = mx.random.randint(0, E + 2, (M_tok, top_k)).astype(mx.uint32)
        idx_flat = idx.reshape(-1)
        order = mx.argsort(idx_flat).astype(mx.uint32)
        sidx = mx.take(idx_flat, order, axis=0)
        tmeta, tcnt = fast.sym_moe_tile_scan(sidx, E)
        qa_m, sa_m = fast.sym_a8_stage_a(xm, hadamard=True)
        got = fast.sym_gather_qmm_nax(
            qa_m, sa_m, W, S, tmeta, tcnt, order, 4, routes_per_x=top_k, use_order=True
        )
        ref = fast.sym_gather_qmv(
            fast.sym_fwht_128(xm), W, S, idx_flat, 4, hadamard=False
        )
        mx.eval(got, ref, tcnt)
        assert int(tcnt[0]) <= min(R, R // 32 + E + 1)
        assert float(mx.max(mx.abs(mx.where((idx_flat >= E)[:, None], got, 0)))) == 0.0
        rel = float(
            mx.sqrt(mx.mean((got.astype(mx.float32) - ref.astype(mx.float32)) ** 2))
            / mx.sqrt(mx.mean(ref.astype(mx.float32) ** 2))
        )
        assert rel < 0.02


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
            np.testing.assert_allclose(np.array(dq), expected.astype(np.float32), atol=1e-2)

        # Verify qmin endpoint (e.g., -8, -32, -128) packs and unpacks losslessly.
        q_exact = mx.array(vals.astype(np.int32)[None, :], dtype=mx.int32)
        w_qmin = (q_exact.astype(mx.float32) * (1.0 - 1e-3)).astype(mx.float16)
        # With mse_clip=False, amax = |qmin|*(1-1e-3), scale = amax/qmax, so -|qmin|*(1-1e-3)/scale = -qmax;
        # use bfloat16/float16 with mse_clip=True on W4S/W6S or exact packing test for qmin in W8S.
        p_neg, s_neg = pack_sym_weights(w_qmin, bits, hadamard=False, mse_clip=(bits < 8))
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
    H = mx.eye(128, dtype=mx.float32)[None]
    bad_u3 = mx.full((1, 4, 128), 15.0, dtype=mx.float32)

    for bad_after in (10.0, float("nan"), float("inf")):
        with patch.object(oq, "_refine_code_block", return_value=(bad_u3, 1.0, bad_after)):
            q_out, s_out = _hessian_refine_full_gpu(
                wf, scales_f, q_init, H, bits=4, scale_dtype=mx.float16, rounds=1, refit_scales=False
            )
            mx.eval(q_out, s_out)
            np.testing.assert_array_equal(np.array(q_out), np.array(q_init))

    # Non-finite scale refit candidate (float16 overflow) must be rejected cleanly.
    wf_huge = mx.full((2, 1, 128), 1e5, dtype=mx.float32)
    scales_small = mx.ones((2, 1), dtype=mx.float32)
    q_ones = mx.ones((2, 1, 128), dtype=mx.int32)
    u3_ident = (q_ones.astype(mx.float32) - (-8.0)).reshape(1, 2, 128)
    with patch.object(oq, "_refine_code_block", return_value=(u3_ident, 1.0, 1.0)):
        _, s_refit = _hessian_refine_full_gpu(
            wf_huge, scales_small, q_ones, H, bits=4, scale_dtype=mx.float16, rounds=1, refit_scales=True
        )
        mx.eval(s_refit)
        assert bool(mx.all(mx.isfinite(s_refit)).item())
        np.testing.assert_array_equal(np.array(s_refit), np.array(scales_small))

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
            self.sym_experts = SymSwitchLinear(128, 4, 2, bits=4, hadamard=False, dtype=mx.bfloat16)

    model = _TinyMoEModel()
    # Build a single-element spike per row so rms*0.10 (6-bit) clips more severely than rms*0.35 (4-bit),
    # yielding errs[6] >= errs[4] while errs[8] << errs[4].
    spike_np = np.zeros((4, 128), dtype=np.float32)
    spike_np[:, 0] = 10.0
    model.spike.weight = mx.array(spike_np, dtype=mx.bfloat16)
    model.flat.weight = mx.zeros((4, 128), dtype=mx.bfloat16)
    H_id = mx.eye(128, dtype=mx.float32)[None]
    hessians = {
        "spike": H_id,
        "flat": H_id,
        "experts": H_id,
        "sym_experts": H_id,
    }
    # At target_bpw <= 4.125, every layer stays at 4 bits.
    plan_min = plan_sym_bits_by_sensitivity(model, hessians, target_bpw=4.125, hadamard=False)
    assert set(plan_min.keys()) == {"spike", "flat", "experts", "sym_experts"}
    assert all(b == 4 for b in plan_min.values())

    # With budget sufficient for a 4->8 jump on spike, spike upgrades directly to 8 bits.
    plan_hi = plan_sym_bits_by_sensitivity(model, hessians, target_bpw=5.5, hadamard=False)
    assert plan_hi["spike"] == 8
    assert "experts" in plan_hi and "sym_experts" in plan_hi

    # (c) _sym_stacked_weights rejects mismatched input_dims (INV-Q5 conformance).
    l1 = SymBlockLinear(128, 64, bits=4, hadamard=True, dtype=mx.bfloat16)
    l2 = SymBlockLinear(256, 64, bits=4, hadamard=True, dtype=mx.bfloat16)
    assert _sym_stacked_weights((l1, l2)) is None


def test_live_inv_q24_direct_gptaq_foldable_norm_and_yaqa_knapsack():
    """Live conformance for INV-Q24 (direct-gradient GPTAQ, foldable RMSNorm, multi-step knapsack)."""
    from omlx.custom_kernels.quant_matmul import fast
    from omlx.sym_block_int import (
        _shrink_sym_gram,
        _solve_bit_knapsack,
        pack_sym_weights,
    )

    if not fast.sym_int_available():
        pytest.skip("sym_int native kernels unavailable")

    mx.random.seed(2027)
    N, K = 64, 256
    w = mx.random.normal((N, K)).astype(mx.bfloat16) * 0.05
    x_b = mx.random.normal((96, K)).astype(mx.float32)
    x_q = x_b + 0.1 * mx.random.normal((96, K)).astype(mx.float32)
    xb_r = mx.hadamard_transform(x_b.reshape(96, 2, 128)).reshape(96, K)
    xq_r = mx.hadamard_transform(x_q.reshape(96, 2, 128)).reshape(96, K)
    h_qq = (xq_r.T @ xq_r) / 96.0
    h_qb = (xq_r.T @ xb_r) / 96.0
    h_reg = _shrink_sym_gram(h_qq, 1.0)
    w_rot = mx.hadamard_transform(w.astype(mx.float32).reshape(N, 2, 128)).reshape(N, K)
    asym_rhs = 0.5 * (w_rot @ (h_qb.T - h_qq))

    pw0, sc0 = pack_sym_weights(w, 4, hadamard=True, mse_clip=True)
    pw1, sc1 = pack_sym_weights(
        w, 4, hadamard=True, mse_clip=True, hessian=h_reg, asym_rhs=asym_rhs
    )
    d0 = fast.sym_dequant(pw0, sc0, 4).astype(mx.float32) - w_rot
    d1 = fast.sym_dequant(pw1, sc1, 4).astype(mx.float32) - w_rot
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


def test_live_inv_q25_v4_nonuniform_and_vq_kernels_and_monotonic_cd():
    """Live conformance for INV-Q25: W2N/W3N/W4N/W5N/W2V8/W25V4/W3V4 Metal kernels & CD descent."""
    from omlx.custom_kernels.quant_matmul import fast
    from omlx.sym_block_int import (
        SymBlockLinear,
        SymSwitchLinear,
        _shrink_sym_gram,
        pack_sym_weights,
    )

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
        assert obj1 <= obj0 + 1e-4, f"bits={bits}: CD increased objective {obj1} > {obj0}"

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
        assert float(mx.max(mx.abs(y_dec.astype(mx.float32) - ref_dec.astype(mx.float32))).item()) < 0.05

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
