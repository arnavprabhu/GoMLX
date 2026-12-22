# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 1: Scheduler & Batching (Families 1.1-1.5)."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, rule

from omlx.exceptions import PrefillMemoryExceededError, SchedulerQueueFullError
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
from omlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    _AdmissionEstimate,
    _PrefillEvictionNeeded,
    _ReasoningAwareStopSequences,
    _StoreCacheGate,
    _ThinkTracker,
    junction_end,
    system_prefix_end,
)
from omlx.utils.sampling import seed_request_stream

from .conftest import profile_settings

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


@given(
    current_usage=st.integers(min_value=0, max_value=32 * 1024**3),
    kv_exact=st.integers(min_value=0, max_value=16 * 1024**3),
    transient=st.integers(min_value=0, max_value=8 * 1024**3),
    hot_credit=st.integers(min_value=0, max_value=8 * 1024**3),
    cap=st.integers(min_value=0, max_value=48 * 1024**3),
    block_size=st.sampled_from([16, 32, 64]),
    prefix_len=st.integers(min_value=1, max_value=96),
    tail_len=st.integers(min_value=2, max_value=40),
    mismatch_tail=st.integers(min_value=0, max_value=6),
)
def test_scheduler_preflight_safety_and_prefix_boundary_invariants(
    current_usage: int,
    kv_exact: int,
    transient: int,
    hot_credit: int,
    cap: int,
    block_size: int,
    prefix_len: int,
    tail_len: int,
    mismatch_tail: int,
) -> None:
    est = _AdmissionEstimate(
        kv_exact=kv_exact,
        transient=transient,
        floor_chunk=256,
        kv_len=prefix_len + tail_len,
        estimated=current_usage + kv_exact + transient,
    )

    class _StubScheduler(Scheduler):
        def __init__(self) -> None:
            self._memory_static_ceiling_bytes = cap
            self._memory_abort_limit_bytes = cap
            self._memory_dynamic_ceiling_bytes = cap
            self._memory_metal_cap_bytes = cap
            self._memory_metal_cap_raw_bytes = cap
            self._memory_guard_tier = "balanced"
            self._memory_hot_cache_reserved_bytes = hot_credit

        def _prefill_abort_description(self) -> tuple[int, int, float]:
            return (cap, cap, 0.9)

    stub = _StubScheduler()
    rejection = Scheduler._preflight_safety_rejection(
        stub,
        est=est,
        current_usage_bytes=current_usage,
        hot_cache_credit=hot_credit,
    )
    predicted_net = current_usage + kv_exact + transient - hot_credit
    if cap <= 0 or predicted_net <= cap:
        assert rejection is None
    else:
        assert rejection is not None
        assert rejection.estimated_bytes == current_usage + kv_exact + transient
        assert rejection.limit_bytes == cap
        assert "preflight safety guard" in rejection.message

    # Prefix boundary invariants: off-grid, before generation_prompt_start, <=4 trailing mismatch tolerance.
    prefix_ids = list(range(100, 100 + prefix_len))
    eff_mismatch = min(mismatch_tail, prefix_len)
    prompt_ids = (
        prefix_ids[: prefix_len - eff_mismatch]
        + [9999 + i for i in range(eff_mismatch)]
        + [5000 + i for i in range(tail_len)]
    )
    req = Request(
        request_id="prop-prefix",
        prompt="",
        sampling_params=SamplingParams(),
        prompt_token_ids=prompt_ids,
    )
    req.system_prefix_ids = prefix_ids
    req.generation_prompt_start = len(prompt_ids) - 1
    req.cached_tokens = 0
    sys_end = system_prefix_end(req, block_size)
    matched = prefix_len - eff_mismatch
    if (
        eff_mismatch > 4
        or matched == 0
        or matched % block_size == 0
        or matched >= len(prompt_ids) - 1
    ):
        assert sys_end == 0
    else:
        assert sys_end == matched
        assert 0 < sys_end < len(prompt_ids) - 1
        assert sys_end % block_size != 0

    j_end = junction_end(req, matched, block_size)
    if (
        matched < Scheduler._JUNCTION_MIN_TOKENS
        or matched % block_size == 0
        or matched >= len(prompt_ids) - 1
    ):
        assert j_end == 0
    else:
        assert j_end == matched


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


class _StubDetokenizer:
    def __init__(self) -> None:
        self.last_segment = ""

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, token: int) -> None:
        self.last_segment = str(token)

    def finalize(self) -> None:
        self.last_segment = ""


class _StubTokenizer:
    eos_token_id = 2
    eos_token_ids = {2}

    def __init__(self) -> None:
        self.detokenizer = _StubDetokenizer()

    def encode(self, text: str) -> list[int]:
        return [10 + (ord(c) % 20) for c in text] or [10]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(t) for t in token_ids)


class _StubModel:
    def __init__(self) -> None:
        self.layers: list[object] = []
        self.config = SimpleNamespace(
            num_hidden_layers=4,
            num_key_value_heads=4,
            num_attention_heads=8,
            head_dim=64,
        )

    def __call__(self, inputs: mx.array, cache: object = None) -> mx.array:
        return mx.zeros((inputs.shape[0], inputs.shape[1], 32), dtype=mx.float32)


class _FakeBatchGenerator:
    def __init__(self) -> None:
        self.next_uid = 1
        self.active_uids: set[int] = set()

    def insert(self, prompts: list[list[int]], **kwargs: object) -> list[int]:
        uids: list[int] = []
        for _ in prompts:
            uid = self.next_uid
            self.next_uid += 1
            self.active_uids.add(uid)
            uids.append(uid)
        return uids

    def remove(self, uids: list[int]) -> None:
        for uid in uids:
            self.active_uids.discard(uid)

    def next_generated(self) -> object:
        return iter([])


class RequestLifecycleStateMachine(RuleBasedStateMachine):
    requests = Bundle("requests")

    def __init__(self) -> None:
        super().__init__()
        self.fake_bg = _FakeBatchGenerator()
        config = SchedulerConfig(
            max_num_seqs=4,
            prefill_step_size=64,
            chunked_prefill=False,
            paged_cache_block_size=16,
            max_cache_blocks=64,
            initial_cache_blocks=64,
            model_name="prop-model",
        )
        self.scheduler = Scheduler(
            model=_StubModel(),
            tokenizer=_StubTokenizer(),
            config=config,
        )
        self.scheduler.batch_generator = self.fake_bg
        self.scheduler._current_sampler_params = ()
        self.scheduler._prefill_headroom_safety = 1.0
        self.aborted_ids: set[str] = set()
        self.next_id = 0

    @rule(
        target=requests,
        n_tokens=st.integers(min_value=4, max_value=64),
    )
    def add_request(self, n_tokens: int) -> Request:
        prompt_tokens = [100 + i for i in range(n_tokens)]
        self.next_id += 1
        rid = f"req-{self.next_id}"
        req = Request(
            request_id=rid,
            prompt=prompt_tokens,
            sampling_params=SamplingParams(max_tokens=16),
        )
        try:
            self.scheduler.add_request(req)
        except SchedulerQueueFullError:
            req.status = RequestStatus.FINISHED_ABORTED
            self.aborted_ids.add(rid)
        return req

    @rule()
    def schedule_waiting(self) -> None:
        scheduled, _rejected = self.scheduler._schedule_waiting()
        for req in scheduled:
            assert req.request_id in self.scheduler.running
            assert req.request_id in self.scheduler.request_id_to_uid

    @rule(req=requests)
    def abort_request(self, req: Request) -> None:
        self.scheduler.abort_request(req.request_id)
        self.scheduler._process_pending_aborts()
        self.aborted_ids.add(req.request_id)

    @rule(
        requested=st.integers(min_value=16, max_value=2048),
        kv_len=st.integers(min_value=0, max_value=4096),
        usage_ratio=st.floats(min_value=0.1, max_value=1.2, allow_nan=False, allow_infinity=False),
    )
    def check_prefill_chunk_guards(
        self,
        requested: int,
        kv_len: int,
        usage_ratio: float,
    ) -> None:
        hard_cap = 4 * 1024**3
        soft_limit = int(hard_cap * 0.85)
        usage_bytes = int(hard_cap * usage_ratio)

        prev_soft = self.scheduler._memory_limit_bytes
        prev_hard = self.scheduler._memory_hard_limit_bytes
        prev_guard = self.scheduler._prefill_memory_guard
        prev_usage_fn = self.scheduler._current_usage_bytes
        try:
            self.scheduler._memory_limit_bytes = soft_limit
            self.scheduler._memory_hard_limit_bytes = hard_cap
            self.scheduler._prefill_memory_guard = True
            self.scheduler._current_usage_bytes = lambda: usage_bytes

            adaptive = self.scheduler._adaptive_chunk_size(
                requested,
                request_id="req-guard",
                loop_label="external",
                kv_len=kv_len,
            )
            assert 1 <= adaptive <= requested

            _, cap, _ = self.scheduler._prefill_abort_description()
            try:
                guarded = self.scheduler._guard_prefill_chunk(
                    requested,
                    kv_len=kv_len,
                    progress=0,
                    loop_label="external",
                    request_id="req-guard",
                )
            except (PrefillMemoryExceededError, RuntimeError, _PrefillEvictionNeeded):
                min_chunk = min(requested, max(1, self.scheduler._prefill_min_chunk_tokens))
                min_transient = self.scheduler._admission_transient_bound(min_chunk, kv_len)
                assert usage_bytes + min_transient > cap
            else:
                assert 1 <= guarded <= requested
                if cap > 0:
                    peak = usage_bytes + self.scheduler._admission_transient_bound(guarded, kv_len)
                    assert peak <= cap
        finally:
            self.scheduler._memory_limit_bytes = prev_soft
            self.scheduler._memory_hard_limit_bytes = prev_hard
            self.scheduler._prefill_memory_guard = prev_guard
            self.scheduler._current_usage_bytes = prev_usage_fn

    @invariant()
    def scheduler_lifecycle_and_block_conservation(self) -> None:
        assert len(self.scheduler.uid_to_request_id) == len(self.scheduler.request_id_to_uid)
        for uid, rid in self.scheduler.uid_to_request_id.items():
            assert self.scheduler.request_id_to_uid.get(rid) == uid
        assert self.fake_bg.active_uids == set(self.scheduler.uid_to_request_id.keys())
        assert len(self.scheduler.running) <= self.scheduler.config.max_num_seqs

        waiting_ids = {r.request_id for r in self.scheduler.waiting}
        running_ids = set(self.scheduler.running.keys())
        assert waiting_ids.isdisjoint(running_ids)

        for rid in self.aborted_ids:
            assert rid not in running_ids
            assert rid not in waiting_ids
            assert rid not in self.scheduler.requests
            assert rid not in self.scheduler.request_id_to_uid

        if self.scheduler.paged_cache_manager is not None:
            usage = self.scheduler.paged_cache_manager.get_memory_usage()
            assert usage["free_blocks"] + usage["allocated_blocks"] == usage["max_blocks"]


TestRequestLifecycleStateMachine = RequestLifecycleStateMachine.TestCase


@profile_settings(ci_max_examples=35)
@given(
    family=st.sampled_from(
        [
            "deepseek_v41",
            "glm5_next",
            "hy_v3",
            "qwen4_exp",
            "qwen4_moe",
            "qwen3_5",
            "qwen3_5_moe",
            None,
        ]
    ),
    experts=st.integers(min_value=1, max_value=512),
    top_k=st.integers(min_value=1, max_value=16),
)
def test_packed_min_row_tokens_and_contended_finish_only_gating(
    family: str | None,
    experts: int,
    top_k: int,
) -> None:
    from omlx.prefill.packed import (
        packed_contended_finish_only,
        packed_min_row_tokens,
    )

    assert packed_contended_finish_only(family) is (family == "deepseek_v41")

    if family == "deepseek_v41":
        model = SimpleNamespace(
            model_type=family,
            _language_model=SimpleNamespace(
                _config=SimpleNamespace(
                    n_routed_experts=experts,
                    n_activated_experts=top_k,
                )
            ),
            _vlm_model=None,
        )
    elif family == "hy_v3":
        model = SimpleNamespace(
            args=SimpleNamespace(
                model_type=family,
                num_experts=experts,
                num_experts_per_tok=top_k,
            )
        )
    else:
        model = SimpleNamespace(
            model_type=family,
            _language_model=SimpleNamespace(
                args=SimpleNamespace(
                    n_routed_experts=experts,
                    num_experts_per_tok=top_k,
                )
            ),
            _vlm_model=None,
        )

    got = packed_min_row_tokens(model)
    if family in {"glm5_next", "hy_v3", "deepseek_v41"}:
        expected = max(64, -(-4 * experts // top_k))
    else:
        expected = 64
    assert got == expected
    assert got >= 64


@profile_settings(ci_max_examples=35)
@given(
    cap_mult=st.integers(min_value=2, max_value=16),
    row_min=st.integers(min_value=32, max_value=128),
    head_rem=st.integers(min_value=64, max_value=1536),
    comp_rems=st.lists(
        st.integers(min_value=64, max_value=1536), min_size=1, max_size=3
    ),
    finish_only=st.booleans(),
)
def test_packed_contended_finish_only_budget_invariants(
    cap_mult: int,
    row_min: int,
    head_rem: int,
    comp_rems: list[int],
    finish_only: bool,
) -> None:
    from omlx.scheduler import (
        _CONTENDED_CHUNK_GRID,
        Scheduler,
        _ceil_to_contended_grid,
        _PrefillChunkPlan,
        _PrefillState,
    )

    cap = cap_mult * _CONTENDED_CHUNK_GRID
    assume(_ceil_to_contended_grid(row_min) <= cap)

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.model = SimpleNamespace()
    scheduler._packed_prefill_family = "deepseek_v41" if finish_only else "qwen3_5_moe"
    scheduler._packed_min_row_tokens = row_min
    scheduler._pending_abort_ids = set()

    def _make_state(rid: str, rem: int) -> tuple[Request, _PrefillState]:
        req = Request(request_id=rid, prompt="", sampling_params=SamplingParams())
        req.packed_prefill_excluded = False
        st_obj = _PrefillState.__new__(_PrefillState)
        st_obj.request = req
        st_obj.helper = None
        st_obj.tokens_remaining = SimpleNamespace(shape=(1, rem))
        return req, st_obj

    head_req, head_state = _make_state("head", head_rem)
    scheduler._prefill_states = {"head": head_state}
    candidates: list[Request] = []
    comp_map: dict[str, int] = {}
    for idx, rem in enumerate(comp_rems):
        rid = f"c{idx}"
        req, st_obj = _make_state(rid, rem)
        scheduler._prefill_states[rid] = st_obj
        candidates.append(req)
        comp_map[rid] = rem

    def _plan_chunk(
        state_obj: _PrefillState, *, limit: int | None = None, guarded: bool = True
    ) -> _PrefillChunkPlan:
        del guarded
        rem = int(state_obj.tokens_remaining.shape[1])
        tok = rem if limit is None else min(rem, limit)
        return _PrefillChunkPlan(
            state=state_obj,
            tokens=tok,
            requested_step=cap,
            gathered_core=False,
            qwen4_accounting=False,
            throttled=False,
            started=0.0,
            helper=False,
        )

    with (
        patch.object(Scheduler, "_contended_prefill_cap", return_value=cap),
        patch.object(Scheduler, "_packed_prefill_fits", return_value=True),
        patch.object(Scheduler, "_plan_prefill_chunk", side_effect=_plan_chunk),
    ):
        plans = Scheduler._plan_prefill_rows(scheduler, head_state, candidates)

    assert len(plans) >= 1
    assert plans[0].state.request.request_id == head_req.request_id
    if len(plans) > 1:
        assert sum(p.tokens for p in plans) <= cap
        if finish_only:
            if head_rem <= cap:
                assert plans[0].tokens == head_rem
            for comp_plan in plans[1:]:
                rid = comp_plan.state.request.request_id
                assert comp_plan.tokens == comp_map[rid]


@given(
    seq_len=st.integers(min_value=1, max_value=64).map(lambda k: k * 64),
    active=st.booleans(),
    wrap_mode=st.sampled_from(
        ["direct", "_vlm_model", "_language_model", "language_model"]
    ),
)
def test_qwen35_ane_causal_prefill_floor_and_block_alignment(
    seq_len: int,
    active: bool,
    wrap_mode: str,
) -> None:
    """Active causal 2-chunk ANE pipeline sets floor to 2 * sequence_length across LLM and VLM wrappers."""
    from omlx.scheduler import Scheduler

    pipeline = SimpleNamespace(active=active, sequence_length=seq_len)
    inner = SimpleNamespace(_omlx_ane_causal_pipeline_config=pipeline)
    model = inner if wrap_mode == "direct" else SimpleNamespace(**{wrap_mode: inner})

    sched = Scheduler.__new__(Scheduler)
    sched.model = model
    causal_floor = sched._detect_qwen35_ane_causal_prefill_floor()
    if active:
        assert causal_floor == 2 * seq_len
        assert sched._detect_qwen35_prefill_floor() == 2 * seq_len
        assert sched._qwen35_ane_pipeline is pipeline
    else:
        assert causal_floor == 0


@given(
    ranges_a=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=120),
            st.sampled_from(["h1", "h2", "h3"]),
        ),
        max_size=5,
    ),
    ranges_b=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=120),
            st.sampled_from(["h1", "h2", "h3"]),
        ),
        max_size=5,
    ),
    limit=st.integers(min_value=0, max_value=140),
)
def test_multimodal_cache_keys_common_prefix_and_junction_bound(
    ranges_a: list[tuple[int, str]],
    ranges_b: list[tuple[int, str]],
    limit: int,
) -> None:
    from collections import deque

    from omlx.scheduler import Scheduler, SchedulerConfig, _cache_keys

    req_a = SimpleNamespace(vlm_cache_key_ranges=ranges_a)
    req_b = SimpleNamespace(vlm_cache_key_ranges=ranges_b)
    ka = _cache_keys(req_a)
    kb = _cache_keys(req_b)

    def _active_key(ranges: tuple[tuple[int, str], ...], pos: int) -> str | None:
        active: str | None = None
        for start, key in ranges:
            if start <= pos:
                active = key
            else:
                break
        return active

    expected = limit
    for i in range(limit):
        if _active_key(ka.ranges, i) != _active_key(kb.ranges, i):
            expected = i
            break

    got = Scheduler._common_key_prefix_len(ka, kb, limit)
    assert got == expected

    # Verify _log_prefix_divergence + _resolve_junction_end never exceeds expected.
    sched = object.__new__(Scheduler)
    sched._cache_probe_seqs = deque(maxlen=4)
    sched._boundary_snapshot_required = True
    sched.tokenizer = SimpleNamespace(decode=lambda ids: "")
    sched.config = SchedulerConfig(paged_cache_block_size=32)
    prompt = list(range(limit))
    sched._cache_probe_seqs.append(("ref", prompt, ka))
    probe_req = Request(
        request_id="req-prop",
        prompt="",
        sampling_params=SamplingParams(),
        prompt_token_ids=prompt,
        cached_tokens=0,
        vlm_cache_key_ranges=ranges_b,
        generation_prompt_start=limit + 10,
    )
    sched._log_prefix_divergence(probe_req)
    sched._resolve_junction_end(probe_req)
    assert getattr(probe_req, "junction_end", 0) <= expected


@given(
    vocab_size=st.integers(min_value=8, max_value=48),
    tokens=st.lists(st.integers(min_value=-5, max_value=80), min_size=1, max_size=12),
)
def test_detokenizer_out_of_range_token_index_error_resilience(
    vocab_size: int,
    tokens: list[int],
) -> None:
    from omlx.request import Request, RequestStatus, SamplingParams
    from omlx.scheduler import Scheduler

    class _BoundedDetok:
        def __init__(self) -> None:
            self.last_segment = ""

        def add_token(self, token: int) -> None:
            if token < 0 or token >= vocab_size:
                raise IndexError("out of vocab range")
            self.last_segment = f"t{token}"

        def finalize(self) -> None:
            self.last_segment = ""

    tok = _StubTokenizer()
    tok.eos_token_id = vocab_size + 100
    tok.eos_token_ids = {vocab_size + 100}
    sched = Scheduler(model=_StubModel(), tokenizer=tok)
    req = Request(
        request_id="req-prop-oob",
        prompt="hi",
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=len(tokens) + 4),
    )
    req.status = RequestStatus.RUNNING
    sched.running[req.request_id] = req
    sched.uid_to_request_id[1] = req.request_id
    sched.request_id_to_uid[req.request_id] = 1
    sched._request_detokenizers[req.request_id] = _BoundedDetok()

    for tok_id in tokens:
        outputs, _ = sched._process_batch_responses(
            [SimpleNamespace(uid=1, token=tok_id, finish_reason=None, logprobs=None)]
        )
        assert len(outputs) == 1
        if 0 <= tok_id < vocab_size:
            assert outputs[0].new_text == f"t{tok_id}"
        else:
            assert outputs[0].new_text == ""


@given(
    block_size=st.integers(min_value=2, max_value=16),
    shared_len=st.integers(min_value=0, max_value=40),
    waiter_tail=st.integers(min_value=1, max_value=12),
    producer_tail=st.integers(min_value=1, max_value=12),
    published=st.integers(min_value=0, max_value=32),
    cached=st.integers(min_value=0, max_value=32),
    keys_match=st.booleans(),
    waiter_bypass=st.booleans(),
)
def test_prop_live_prefix_len_zero_copy_matches_slice_spec(
    block_size: int,
    shared_len: int,
    waiter_tail: int,
    producer_tail: int,
    published: int,
    cached: int,
    keys_match: bool,
    waiter_bypass: bool,
) -> None:
    """Zero-copy _live_prefix_len must match slice-based reference spec and block bounds."""
    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    sched = Scheduler(
        model=SimpleNamespace(layers=[]),
        tokenizer=tok,
        config=SchedulerConfig(paged_cache_block_size=block_size),
    )
    sched.block_aware_cache = MagicMock()
    shared = list(range(100, 100 + shared_len))
    prompt = shared + [1000 + i for i in range(waiter_tail)]
    source = shared + [2000 + i for i in range(producer_tail)]

    producer = Request(
        request_id="prod",
        prompt=source,
        prompt_token_ids=source,
        sampling_params=SamplingParams(max_tokens=4),
        cached_tokens=cached,
        prefix_published_tokens=published,
        vlm_image_hash="img-a" if not keys_match else None,
        vlm_cache_key_start=0,
    )
    waiter = Request(
        request_id="wait",
        prompt=prompt,
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=4),
        vlm_image_hash="img-b" if not keys_match else None,
        vlm_cache_key_start=0,
        bypass_prefix_cache=waiter_bypass,
    )

    got = sched._live_prefix_len(waiter, producer)
    reusable = max(published, cached)
    checked = reusable + block_size
    limit = min(len(prompt), len(source) - 1)
    if (
        waiter_bypass
        or not keys_match
        or limit < checked
        or prompt[:checked] != source[:checked]
    ):
        expected = 0
    else:
        target = min(shared_len, limit)
        restorable = (target // block_size) * block_size
        expected = restorable if restorable - reusable >= block_size else 0

    assert got == expected
    assert got >= 0
    assert got % block_size == 0
    assert got <= max(0, limit)


@given(
    admitted=st.integers(min_value=0, max_value=4),
    cached_tokens=st.integers(min_value=1, max_value=32),
    outcome=st.sampled_from(["evict", "reject"]),
)
def test_prop_pre_restore_memory_pricing_gates_reconstruction(
    admitted: int,
    cached_tokens: int,
    outcome: str,
) -> None:
    """When admitted > 0, preflight memory guard must fire before reconstruct_cache."""
    from omlx.scheduler import (
        PrefillEvictionRequest,
        PrefillMemoryExceededError,
        _PrefillEvictionNeeded,
        _PreflightRejection,
    )

    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    sched = Scheduler(
        model=SimpleNamespace(layers=[]),
        tokenizer=tok,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    table = SimpleNamespace(num_tokens=cached_tokens, block_ids=[1])
    sched.block_aware_cache = MagicMock()
    sched.block_aware_cache.fetch_cache.return_value = (table, [99])
    sched.block_aware_cache.reconstruct_cache.return_value = None

    req = Request(
        request_id="req-price",
        prompt=list(range(cached_tokens + 1)),
        prompt_token_ids=list(range(cached_tokens + 1)),
        sampling_params=SamplingParams(max_tokens=4),
    )

    if outcome == "evict":
        check_patch = patch.object(
            sched,
            "_preflight_memory_check",
            side_effect=_PrefillEvictionNeeded(
                PrefillEvictionRequest(
                    request_id=req.request_id,
                    model_id="test-model",
                    current_bytes=4096,
                    target_cap_bytes=1024,
                    predicted_transient_bytes=2048,
                    reason="pressure",
                )
            ),
        )
    else:
        check_patch = patch.object(
            sched,
            "_preflight_memory_check",
            return_value=_PreflightRejection(
                message="exceeded", estimated_bytes=4096, limit_bytes=1024
            ),
        )

    with check_patch:
        if admitted > 0:
            exc_type = (
                _PrefillEvictionNeeded
                if outcome == "evict"
                else PrefillMemoryExceededError
            )
            with pytest.raises(exc_type):
                sched._prepare_prefix_cache_for_request(req, admitted=admitted)
            sched.block_aware_cache.reconstruct_cache.assert_not_called()
            if outcome == "evict":
                assert req.block_table is table
        else:
            sched._prepare_prefix_cache_for_request(req, admitted=0)
            sched.block_aware_cache.reconstruct_cache.assert_called_once()


@given(
    n_waiting=st.integers(min_value=0, max_value=5),
    n_admitting=st.integers(min_value=0, max_value=2),
    n_finished=st.integers(min_value=0, max_value=2),
)
def test_prop_request_memory_requeue_queued_only_retention(
    n_waiting: int,
    n_admitting: int,
    n_finished: int,
) -> None:
    """request_memory_requeue retains queued requests iff all unfinished requests are in waiting."""
    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    sched = Scheduler(model=SimpleNamespace(layers=[]), tokenizer=tok)
    sched.paged_cache_manager = None

    for i in range(n_waiting):
        r = Request(
            request_id=f"w-{i}",
            prompt=[1, 2],
            prompt_token_ids=[1, 2],
            sampling_params=SamplingParams(max_tokens=4),
        )
        sched.requests[r.request_id] = r
        sched.waiting.append(r)

    for i in range(n_admitting):
        r = Request(
            request_id=f"a-{i}",
            prompt=[1, 2],
            prompt_token_ids=[1, 2],
            sampling_params=SamplingParams(max_tokens=4),
        )
        sched.requests[r.request_id] = r

    for i in range(n_finished):
        r = Request(
            request_id=f"f-{i}",
            prompt=[1, 2],
            prompt_token_ids=[1, 2],
            sampling_params=SamplingParams(max_tokens=4),
            status=RequestStatus.FINISHED_STOPPED,
        )
        sched.requests[r.request_id] = r

    got = sched.request_memory_requeue()
    if n_waiting > 0 and n_admitting == 0:
        assert got == n_waiting
    else:
        assert got == 0


@profile_settings(ci_max_examples=35)
@given(
    bypass=st.booleans(),
    skip_store=st.booleans(),
    has_vlm_hash=st.booleans(),
    has_cache=st.booleans(),
    prompt_len=st.integers(min_value=1, max_value=32),
)
def test_request_bypass_prefix_cache_enforces_skip_store_and_scheduler_isolation(
    bypass: bool,
    skip_store: bool,
    has_vlm_hash: bool,
    has_cache: bool,
    prompt_len: int,
) -> None:
    """bypass_prefix_cache implies skip_cache_store, null cache lookup, no drafter reuse, 0 requeue store, and live-prefix isolation."""
    from concurrent.futures import Future

    from omlx.scheduler import (
        _CacheFreshnessWait,
        _can_reuse_drafter_context,
        _PrefillState,
    )

    shared = list(range(prompt_len))
    req = Request(
        request_id="prop-bypass",
        prompt=shared,
        prompt_token_ids=shared,
        sampling_params=SamplingParams(max_tokens=2),
        skip_cache_store=skip_store,
        bypass_prefix_cache=bypass,
        vlm_image_hash="img-hash" if has_vlm_hash else None,
    )
    producer = Request(
        request_id="prop-producer",
        prompt=shared + [999],
        prompt_token_ids=shared + [999],
        sampling_params=SamplingParams(max_tokens=2),
        vlm_image_hash="img-hash" if has_vlm_hash else None,
    )
    tok = SimpleNamespace(encode=lambda text, **kw: [1, 2], eos_token_id=2)
    sched = Scheduler(
        model=SimpleNamespace(layers=[]),
        tokenizer=tok,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    cache_obj = MagicMock() if has_cache else None
    sched.block_aware_cache = cache_obj
    sched._store_cache_executor = MagicMock()
    sched._store_cache_gate = _StoreCacheGate(cap=1)
    sched._prefill_states[producer.request_id] = _PrefillState(
        request=producer,
        cache=[object()],
        tokens_remaining=mx.array([shared]),
        last_token=[999],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=4,
        total_length=len(shared) + 1,
    )

    if bypass:
        assert req.skip_cache_store is True
        assert Scheduler._prefix_cache_for(sched, req) is None
        assert _can_reuse_drafter_context(req) is False
        assert Scheduler._store_for_memory_requeue(sched, req) == 0
        assert Scheduler._live_prefix_len(sched, req, producer) == 0
        assert Scheduler._should_defer_for_live_prefix(sched, req) is False
        assert Scheduler._publish_live_prefix(sched, req) is False
        sched._store_cache_executor.submit.assert_not_called()
        assert req.request_id not in sched._cache_freshness_waits

        stale_future: Future[None] = Future()
        sched._cache_freshness_waits[req.request_id] = _CacheFreshnessWait(
            store_request_id="prop-producer#prefix:4",
            future=stale_future,
            common_prefix=4,
            prompt_len=prompt_len,
            deadline_s=1e9,
        )
        assert Scheduler._should_defer_for_cache_freshness(sched, req) is False
        assert req.request_id not in sched._cache_freshness_waits
    else:
        assert req.skip_cache_store is skip_store
        assert Scheduler._prefix_cache_for(sched, req) is cache_obj
        assert _can_reuse_drafter_context(req) is (not has_vlm_hash)
        expected_live = (prompt_len // 4) * 4 if has_cache and prompt_len >= 4 else 0
        assert Scheduler._live_prefix_len(sched, req, producer) == expected_live
        assert Scheduler._should_defer_for_live_prefix(sched, req) is (
            expected_live > 0
        )


@given(
    ranges_a=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=32),
            st.sampled_from(["img-a", "img-b", "img-c"]),
        ),
        max_size=4,
    ),
    ranges_b=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=32),
            st.sampled_from(["img-a", "img-b", "img-c"]),
        ),
        max_size=4,
    ),
    limit=st.integers(min_value=0, max_value=40),
)
def test_common_key_prefix_len_matches_store_info_and_respects_boundaries(
    ranges_a: list[tuple[int, str]],
    ranges_b: list[tuple[int, str]],
    limit: int,
) -> None:
    from omlx.request import Request, SamplingParams
    from omlx.scheduler import (
        Scheduler,
        _cache_keys,
        _cache_keys_from_store_info,
        _InflightStoreInfo,
    )

    req_a = Request(
        request_id="req-a",
        prompt=list(range(max(1, limit))),
        sampling_params=SamplingParams(max_tokens=2),
        vlm_cache_key_ranges=ranges_a or None,
    )
    req_b = Request(
        request_id="req-b",
        prompt=list(range(max(1, limit))),
        sampling_params=SamplingParams(max_tokens=2),
        vlm_cache_key_ranges=ranges_b or None,
    )
    store_b = _InflightStoreInfo(
        tokens=list(range(max(1, limit))),
        extra_key_ranges=req_b.vlm_extra_key_ranges_for_cache,
    )

    keys_a = _cache_keys(req_a)
    keys_b = _cache_keys(req_b)
    assert _cache_keys_from_store_info(store_b) == keys_b

    got = Scheduler._common_key_prefix_len(keys_a, keys_b, limit)
    assert got == Scheduler._common_key_prefix_len(keys_b, keys_a, limit)
    assert 0 <= got <= limit

    def _active_key(ranges: tuple[tuple[int, str], ...], pos: int) -> str | None:
        active: str | None = None
        for start, key in ranges:
            if start <= pos:
                active = key
            else:
                break
        return active

    expected = limit
    for pos in range(limit):
        if _active_key(keys_a.ranges, pos) != _active_key(keys_b.ranges, pos):
            expected = pos
            break
    assert got == expected
