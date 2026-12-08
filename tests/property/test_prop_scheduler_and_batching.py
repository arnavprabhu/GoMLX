# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 1: Scheduler & Batching (Families 1.1-1.5)."""

from __future__ import annotations

import copy
import math

import mlx.core as mx
from hypothesis import assume, given, strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, rule

from omlx.cache.paged_cache import PagedCacheManager
from omlx.output_collector import RequestOutputCollector
from omlx.prefill_boundaries import (
    clamp_prefill_chunk_to_boundary,
    should_emit_prefill_boundary,
    spread_throttled_chunk,
)
from omlx.prefill_transient_tracker import PrefillTransientTracker
from omlx.request import (
    Request,
    RequestOutput,
    RequestStatus,
    SamplingParams,
    add_decode_mark,
    live_decode_rate,
)
from omlx.scheduler import _ReasoningAwareStopSequences, _StoreCacheGate, _ThinkTracker
from omlx.utils.sampling import seed_request_stream


# ---------------------------------------------------------------------------
# Family 1.1: Scheduler Detokenizer, Stop Sequences & Generation Loop
# ---------------------------------------------------------------------------


@given(
    tokens=st.lists(st.integers(0, 31), min_size=1, max_size=64),
    split_idx=st.integers(0, 64),
    start_in_thinking=st.booleans(),
    always_stop=st.lists(st.integers(0, 31), min_size=1, max_size=3),
    string_stop=st.lists(st.integers(0, 31), min_size=1, max_size=3),
)
def test_reasoning_aware_matcher_copy_and_think_invariants(
    tokens: list[int],
    split_idx: int,
    start_in_thinking: bool,
    always_stop: list[int],
    string_stop: list[int],
) -> None:
    think_start = (28, 29)
    think_end = (30, 31)
    assume(always_stop != string_stop)

    owner = _ReasoningAwareStopSequences(
        always=[always_stop],
        strings=[string_stop],
        think=_ThinkTracker(think_start, think_end, start_in_thinking),
    )

    m_full = owner.matcher()
    full_hits = [m_full.advance(tok) for tok in tokens]

    idx = min(split_idx, len(tokens))
    m_split = owner.matcher()
    first_hits = [m_split.advance(tok) for tok in tokens[:idx]]
    m_cloned = copy.copy(m_split)
    second_hits = [m_cloned.advance(tok) for tok in tokens[idx:]]
    assert first_hits + second_hits == full_hits

    # While inside an unclosed leading think block, string_stop alone cannot fire.
    m_str_only = _ReasoningAwareStopSequences(
        always=[],
        strings=[string_stop],
        think=_ThinkTracker(think_start, think_end, True),
    ).matcher()
    for tok in tokens:
        was_thinking = m_str_only._think.in_thinking
        hit = m_str_only.advance(tok)
        if was_thinking and m_str_only._think.in_thinking:
            assert not hit


@given(
    steps=st.lists(
        st.tuples(
            st.floats(min_value=0.01, max_value=2.5, allow_nan=False, allow_infinity=False),
            st.integers(min_value=1, max_value=32),
        ),
        min_size=1,
        max_size=30,
    ),
    idle_tail=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_decode_marks_and_live_decode_rate_bounds(
    steps: list[tuple[float, int]],
    idle_tail: float,
) -> None:
    now = 100.0
    started_at = now
    last_at: float | None = None
    tokens = 0
    marks: tuple[tuple[float, int], ...] = ()

    for dt, n_new in steps:
        now += dt
        marks = add_decode_mark(marks, tokens, last_at, now)
        tokens += n_new
        last_at = now
        rate = live_decode_rate(marks, tokens, last_at, started_at, now)
        assert math.isfinite(rate)
        assert rate >= 0.0
        for i in range(len(marks) - 1):
            assert marks[i][0] <= marks[i + 1][0]
            assert marks[i][1] <= marks[i + 1][1]

    later = now + idle_tail
    rate_after_idle = live_decode_rate(marks, tokens, last_at, started_at, later)
    assert math.isfinite(rate_after_idle)
    assert rate_after_idle >= 0.0
    if idle_tail >= 4.0 and marks and marks[0][0] <= later - 3.0:
        assert rate_after_idle == 0.0


# ---------------------------------------------------------------------------
# Family 1.2: Scheduler Preflight Admission, Prefix Restore & Cache Store Gate
# ---------------------------------------------------------------------------


class StoreCacheGateStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.gate = _StoreCacheGate(cap=2)
        self.expected_in_flight = 0
        self.expected_cap = 2

    @rule(cap=st.integers(min_value=-2, max_value=16))
    def set_cap(self, cap: int) -> None:
        self.gate.set_cap(cap)
        self.expected_cap = max(1, cap)

    @rule()
    def submit(self) -> None:
        if self.gate.has_capacity:
            self.gate.note_submitted()
            self.expected_in_flight += 1

    @rule()
    def complete(self) -> None:
        self.gate.note_done()
        if self.expected_in_flight > 0:
            self.expected_in_flight -= 1

    @invariant()
    def check_gate_bounds(self) -> None:
        assert self.gate.cap == self.expected_cap >= 1
        assert self.gate.in_flight == self.expected_in_flight >= 0
        assert self.gate.has_capacity == (self.gate.in_flight < self.gate.cap)


TestStoreCacheGateStateMachine = StoreCacheGateStateMachine.TestCase


# ---------------------------------------------------------------------------
# Family 1.3: Continuous Batching Filter/Merge, RNG Isolation & Priority
# ---------------------------------------------------------------------------


@given(
    seed_a=st.integers(min_value=0, max_value=2**31 - 1),
    seed_b=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_seed_request_stream_rng_isolation(seed_a: int, seed_b: int) -> None:
    assume(seed_a != seed_b)

    seed_request_stream(seed_a)
    seq_a1 = [int(mx.random.randint(0, 100000).item()) for _ in range(4)]

    seed_request_stream(seed_b)
    _ = [int(mx.random.randint(0, 100000).item()) for _ in range(4)]

    seed_request_stream(seed_a)
    seq_a2 = [int(mx.random.randint(0, 100000).item()) for _ in range(4)]
    assert seq_a1 == seq_a2

    # Unseeded request following seed_a must re-seed away from seed_a's stream.
    seed_request_stream(seed_a)
    seed_request_stream(None)
    unseeded_1 = [int(mx.random.randint(0, 100000).item()) for _ in range(4)]
    assert unseeded_1 != seq_a1


@given(
    chunks=st.lists(
        st.tuples(
            st.lists(st.integers(1, 5000), min_size=1, max_size=5),
            st.text(min_size=1, max_size=10),
            st.integers(0, 64),
            st.integers(1, 16),
        ),
        min_size=1,
        max_size=12,
    ),
    block_size=st.sampled_from([16, 32, 64, 128]),
)
def test_request_output_collector_merge_preserves_tokens_and_benchmark_trace(
    chunks: list[tuple[list[int], str, int, int]],
    block_size: int,
) -> None:
    collector = RequestOutputCollector(aggregate=True)
    expected_new_tokens: list[int] = []
    expected_text = ""
    expected_chunks: list[int] = []
    expected_steps: list[int] = []
    cumulative: list[int] = []

    for i, (toks, txt, p_chunk, step) in enumerate(chunks):
        cumulative.extend(toks)
        expected_new_tokens.extend(toks)
        expected_text += txt
        if p_chunk > 0:
            expected_chunks.append(p_chunk)
        expected_steps.append(step)
        collector.put(
            RequestOutput(
                request_id="req-1",
                new_token_ids=list(toks),
                new_text=txt,
                output_token_ids=list(cumulative),
                output_text=expected_text,
                finished=(i == len(chunks) - 1),
                finish_reason="stop" if i == len(chunks) - 1 else None,
                prompt_tokens=16,
                completion_tokens=len(cumulative),
                generated_at=100.0 + i,
                generated_until=100.5 + i,
                benchmark_prefill_chunks=list(expected_chunks),
                benchmark_requested_steps=list(expected_steps),
                benchmark_boundary_enabled=True,
                benchmark_cache_block_size=block_size,
            )
        )

    merged = collector.get_nowait()
    assert merged is not None
    assert merged.new_token_ids == expected_new_tokens
    assert merged.new_text == expected_text
    assert merged.output_token_ids == cumulative
    assert merged.generated_at == 100.0
    assert merged.generated_until == 100.5 + len(chunks) - 1
    assert merged.benchmark_prefill_chunks == expected_chunks
    assert merged.benchmark_requested_steps == expected_steps
    assert merged.benchmark_boundary_enabled is True
    assert merged.benchmark_cache_block_size == block_size
    assert collector.get_nowait() is None


# ---------------------------------------------------------------------------
# Family 1.4: Chunked Prefill Sizing, Boundary Alignment & Transient Tracking
# ---------------------------------------------------------------------------


@given(
    total_tokens=st.integers(min_value=1, max_value=32768),
    max_chunk=st.integers(min_value=16, max_value=4096),
    cache_tokens=st.integers(min_value=0, max_value=8192),
    block_size=st.sampled_from([16, 32, 64, 128, 256]),
    grid_tokens=st.sampled_from([16, 32, 64, 128]),
    throttled_mult=st.integers(min_value=1, max_value=32),
)
def test_prefill_boundaries_clamp_and_spread_invariants(
    total_tokens: int,
    max_chunk: int,
    cache_tokens: int,
    block_size: int,
    grid_tokens: int,
    throttled_mult: int,
) -> None:
    clamped = clamp_prefill_chunk_to_boundary(
        min(max_chunk, total_tokens), cache_tokens=cache_tokens, block_size=block_size
    )
    assert 1 <= clamped <= min(max_chunk, total_tokens)
    assert cache_tokens + clamped <= ((cache_tokens // block_size) + 1) * block_size

    throttled = throttled_mult * grid_tokens
    spread = spread_throttled_chunk(throttled, total_tokens, grid_tokens)
    assert spread % grid_tokens == 0
    assert grid_tokens <= spread <= throttled

    at_boundary = ((cache_tokens // block_size) + 1) * block_size
    assert should_emit_prefill_boundary(
        total_tokens=at_boundary, block_size=block_size, last_emitted_tokens=at_boundary - block_size
    )
    assert not should_emit_prefill_boundary(
        total_tokens=at_boundary, block_size=block_size, last_emitted_tokens=at_boundary
    )


class PrefillTransientTrackerStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.tracker = PrefillTransientTracker("test-model")

    @rule(
        n_tokens=st.integers(min_value=0, max_value=4096),
        transient_bytes=st.integers(min_value=-10**9, max_value=8 * 1024**3),
        floor_sample=st.booleans(),
        gathered=st.booleans(),
    )
    def update(
        self, n_tokens: int, transient_bytes: int, floor_sample: bool, gathered: bool
    ) -> None:
        self.tracker.update(
            n_tokens,
            transient_bytes,
            floor_sample=floor_sample,
            gathered_core=gathered,
            request_id="r1",
        )

    @rule(reclaimed=st.integers(min_value=-1000, max_value=10**9))
    def reclaim(self, reclaimed: int) -> None:
        self.tracker.record_reclaim(reclaimed)
        self.tracker.record_flat_reclaim(reclaimed)

    @rule(
        n_tokens=st.integers(min_value=1, max_value=4096),
        delta_bytes=st.integers(min_value=-10**9, max_value=2 * 10**9),
        static_bytes=st.integers(min_value=0, max_value=5 * 10**8),
        gathered=st.booleans(),
        representative=st.booleans(),
    )
    def observe_flat(
        self,
        n_tokens: int,
        delta_bytes: int,
        static_bytes: int,
        gathered: bool,
        representative: bool,
    ) -> None:
        self.tracker.observe_flat_overhead(
            n_tokens,
            delta_bytes,
            static_bytes=static_bytes,
            gathered_core=gathered,
            representative=representative,
        )

    @rule(gathered=st.booleans())
    def reset_one(self, gathered: bool) -> None:
        self.tracker.reset_history(gathered_core=gathered)

    @invariant()
    def tracker_values_valid(self) -> None:
        for gathered in (False, True):
            bpt = self.tracker.bytes_per_token_for(gathered)
            assert math.isfinite(bpt) and bpt >= 0.0
            assert self.tracker.flat_overhead_bytes_for(gathered) >= 0
            assert self.tracker.reclaim_debt_bytes_for(gathered) >= 0
            assert 0 <= self.tracker.observed_max_bytes_for(gathered) <= self.tracker._OBSERVED_MAX_CLAMP_BYTES
            charge = self.tracker.flat_overhead_charge_for(gathered, 512)
            assert 0 <= charge <= self.tracker.flat_overhead_bytes_for(gathered)
            pred = self.tracker.predict(512, gathered_core=gathered)
            assert pred >= 0
        assert self.tracker.recent_reclaim_bytes >= 0


TestPrefillTransientTrackerStateMachine = PrefillTransientTrackerStateMachine.TestCase


# ---------------------------------------------------------------------------
# Family 1.5: Request Cancellation, Parking, Requeue & Resource Cleanup
# ---------------------------------------------------------------------------


class RequestLifecycleStateMachine(RuleBasedStateMachine):
    requests = Bundle("requests")

    def __init__(self) -> None:
        super().__init__()
        self.pcm = PagedCacheManager(
            block_size=16, max_blocks=64, initial_blocks=64, model_name="prop-model"
        )
        self.active_reqs: dict[str, Request] = {}
        self.next_id = 0

    @rule(
        target=requests,
        n_tokens=st.integers(min_value=16, max_value=64),
    )
    def create_request(self, n_tokens: int) -> Request:
        prompt_tokens = [100 + i for i in range(n_tokens)]
        self.next_id += 1
        rid = f"req-{self.next_id}"
        req = Request(request_id=rid, prompt=prompt_tokens, sampling_params=SamplingParams())
        req.prompt_token_ids = list(prompt_tokens)
        req.num_prompt_tokens = len(prompt_tokens)
        free_before = self.pcm.get_memory_usage()["free_blocks"]
        needed = (n_tokens + 15) // 16
        bt = self.pcm.create_block_table(rid)
        if free_before < needed:
            try:
                self.pcm.allocate_blocks_for_tokens(len(prompt_tokens))
            except ValueError:
                pass
            assert self.pcm.get_memory_usage()["free_blocks"] == free_before
            self.pcm.delete_block_table(rid)
            req.status = RequestStatus.FINISHED_ABORTED
            self.active_reqs[rid] = req
            return req

        allocated = self.pcm.allocate_blocks_for_tokens(len(prompt_tokens))
        remaining = len(prompt_tokens)
        for blk in allocated:
            bt.add_block(blk.block_id, min(16, remaining))
            remaining -= min(16, remaining)
        req.block_table = bt
        req.status = RequestStatus.RUNNING
        self.active_reqs[rid] = req
        return req

    @rule(req=requests)
    def step_decode(self, req: Request) -> None:
        if RequestStatus.is_finished(req.status):
            return
        if req.status == RequestStatus.RUNNING:
            req.output_token_ids.append(42)

    @rule(req=requests)
    def park_or_requeue(self, req: Request) -> None:
        if RequestStatus.is_finished(req.status):
            return
        if req.status == RequestStatus.RUNNING:
            req.status = RequestStatus.PREEMPTED
            req.memory_requeues += 1
        elif req.status == RequestStatus.PREEMPTED:
            req.status = RequestStatus.RUNNING

    @rule(req=requests)
    def abort_or_finish(self, req: Request) -> None:
        if not RequestStatus.is_finished(req.status):
            req.status = RequestStatus.FINISHED_ABORTED
            req.finish_reason = "abort"
        if req.block_table is not None:
            self.pcm.delete_block_table(req.request_id)
            req.block_table = None

    @invariant()
    def block_conservation_and_terminal_status(self) -> None:
        usage = self.pcm.get_memory_usage()
        assert usage["free_blocks"] + usage["allocated_blocks"] == usage["max_blocks"]
        for req in self.active_reqs.values():
            if RequestStatus.is_finished(req.status):
                assert req.block_table is None


TestRequestLifecycleStateMachine = RequestLifecycleStateMachine.TestCase
