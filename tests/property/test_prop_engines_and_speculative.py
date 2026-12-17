# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystems 6 & 7: Engines & Speculative Decoding (Families 6.1-6.5, 7.1-7.3)."""

from __future__ import annotations

import asyncio
import base64
import io
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, rule
from PIL import Image

from omlx.engine.forward_fairness import ForwardFairnessGate
from omlx.engine.splash import (
    SPLASH_FAMILIES,
    SplashBinary,
    resolve_splash_target,
    splash_family,
)
from omlx.engine.stt import (
    RealtimeTranscriptionSession,
    STTEngine,
    _WhisperRealtimeBackend,
)
from omlx.engine.vlm import (
    _apply_template_thinking_mode,
    _is_audio_weight_key,
    _is_vision_tensor_key,
    _is_vision_tower_key,
)
from omlx.engine_core import _EngineTeardown
from omlx.engine_pool import EngineEntry, EnginePool, build_claude_tier_aliases
from omlx.exceptions import InvalidRequestError
from omlx.model_settings import ModelSettings
from omlx.patches.mlx_lm_mtp import batch_generator as mtp_bg
from omlx.patches.mlx_lm_mtp import fused_batch as mtp_fused_batch
from omlx.patches.mlx_lm_mtp.batch_generator import (
    _MTP_REENTRY_INITIAL_COOLDOWN_TOKENS,
    _MTP_REENTRY_MAX_COOLDOWN_TOKENS,
    _DepthController,
    _MtpParkState,
)
from omlx.patches.mlx_lm_mtp.prompt_priming import _head_cache_arrays
from omlx.patches.mlx_vlm_mtp._qwen35_vlm_shared import make_mtp_mlp
from omlx.specprefill.draft import _last_reachable_boundary
from omlx.specprefill.planning import plan_specprefill_target
from omlx.specprefill.policy import plan_specprefill_scoring
from omlx.speculative.dflash.depth import (
    AcceptanceRates,
    CostTable,
    DepthStats,
    DraftDepthController,
)
from omlx.utils import image as image_utils
from omlx.utils.image import (
    clear_image_decode_cache,
    compute_image_hash,
    compute_per_image_hashes,
    extract_images_from_messages,
    image_hash_prefixes,
    validate_image_data_uri,
)

from .conftest import profile_settings


def _make_png_data_uri(
    width: int, height: int, rgb: tuple[int, int, int], mode: str = "RGB"
) -> str:
    img = Image.new(
        mode,
        (width, height),
        rgb if mode == "RGB" else (*rgb, 255) if mode == "RGBA" else rgb[0],
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# Family 6.1: VLM Image/Video Preprocessing, Cache & Multimodal Routing
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20)
@given(
    specs=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=16),
            st.integers(min_value=1, max_value=16),
            st.tuples(
                st.integers(0, 255),
                st.integers(0, 255),
                st.integers(0, 255),
            ),
            st.sampled_from(["RGB", "RGBA", "L"]),
        ),
        min_size=1,
        max_size=4,
    ),
    bad_uri=st.sampled_from(
        [
            "https://example.com/a.png",
            "/etc/passwd",
            "data:text/plain;base64,AAAA",
            "data:image/png;base64,!!!not-b64!!!",
        ]
    ),
)
def test_vlm_image_data_uri_validation_and_per_image_hashes(
    specs: list[tuple[int, int, tuple[int, int, int], str]],
    bad_uri: str,
) -> None:
    clear_image_decode_cache()
    uris = [_make_png_data_uri(w, h, rgb, mode) for w, h, rgb, mode in specs]
    for uri in uris:
        assert validate_image_data_uri(uri) == uri

    try:
        validate_image_data_uri(bad_uri)
        raise AssertionError(f"Expected InvalidRequestError for {bad_uri!r}")
    except InvalidRequestError:
        pass

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "look"}]
            + [{"type": "image_url", "image_url": {"url": u}} for u in uris],
            "tool_call_id": "tc-1",
        }
    ]
    text_msgs, images, _audios = extract_images_from_messages(messages)
    assert len(images) == len(uris)
    assert text_msgs[0]["content"] == "look"
    assert text_msgs[0]["tool_call_id"] == "tc-1"

    per_hashes = compute_per_image_hashes(images)
    assert len(per_hashes) == len(images)
    assert per_hashes == compute_per_image_hashes(images)

    prefixes = image_hash_prefixes(images)
    assert len(prefixes) == len(images)
    for k in range(len(images)):
        assert prefixes[k] == compute_image_hash(images[: k + 1])

    clear_image_decode_cache()
    assert image_utils._image_decode_cache_bytes == 0


@profile_settings(ci_max_examples=25)
@given(
    model_type=st.sampled_from(
        [
            "minimax_m3",
            "hy_v4_vl",
            "hy_v4_flash",
            "inkling2",
            "ernie5_5_moe",
            "qwen4_moe",
            "llama",
        ]
    ),
    enable_thinking=st.sampled_from([None, True, False]),
    effort=st.sampled_from([None, "none", "off", "low", "medium", "high", "max"]),
    prefix=st.sampled_from(["", "model."]),
    component=st.sampled_from(
        [
            "vision_tower.encoder.weight",
            "audio_tower.conv1.weight",
            "language_model.layers.0.weight",
        ]
    ),
)
def test_vlm_multimodal_thinking_mode_and_weight_key_routing(
    model_type: str,
    enable_thinking: bool | None,
    effort: str | None,
    prefix: str,
    component: str,
) -> None:
    kwargs: dict[str, object] = {}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    if effort is not None:
        kwargs["reasoning_effort"] = effort

    _apply_template_thinking_mode(model_type, kwargs)

    if model_type == "minimax_m3":
        assert "enable_thinking" not in kwargs
        if enable_thinking is True:
            assert kwargs.get("thinking_mode") == "enabled"
        elif enable_thinking is False or effort == "none":
            assert kwargs.get("thinking_mode") == "disabled"
    elif model_type in ("hy_v4_vl", "hy_v4_flash"):
        assert "enable_thinking" not in kwargs
        if effort in ("none", "off") or (effort is None and enable_thinking is False):
            assert kwargs.get("reasoning_effort") == "no_think"
    elif model_type == "inkling2":
        if effort == "off" or (effort is None and enable_thinking is False):
            assert kwargs.get("reasoning_effort") == "none"
    elif model_type == "ernie5_5_moe":
        if effort in ("none", "off"):
            assert kwargs.get("enable_thinking") is False
            assert "reasoning_effort" not in kwargs
    elif model_type == "qwen4_moe" and effort is not None:
        assert "enable_thinking" not in kwargs
        assert kwargs.get("reasoning_effort") in {"off", "low", "high", "xhigh"}
    elif model_type == "llama":
        if enable_thinking is not None:
            assert kwargs.get("enable_thinking") is enable_thinking
        if effort is not None:
            assert kwargs.get("reasoning_effort") == effort

    full_key = f"{prefix}{component}"
    if component.startswith("vision_tower"):
        assert _is_vision_tensor_key(full_key)
        assert _is_vision_tower_key(full_key)
        assert not _is_audio_weight_key(full_key)
    elif component.startswith("audio_tower"):
        assert _is_audio_weight_key(full_key)
        assert not _is_vision_tower_key(full_key)
    else:
        assert not _is_vision_tensor_key(full_key)
        assert not _is_vision_tower_key(full_key)
        assert not _is_audio_weight_key(full_key)


# ---------------------------------------------------------------------------
# Family 6.2: EnginePool Residency, Eviction, Load/Unload & Keep-Warm
# ---------------------------------------------------------------------------


class _FakePoolEngine:
    """Minimal async-stoppable fake engine for EnginePool stateful tests."""

    def __init__(self) -> None:
        self.stopped = False

    async def stop(self) -> None:
        self.stopped = True

    def has_active_requests(self) -> bool:
        return False


class EnginePoolResidencyStateMachine(RuleBasedStateMachine):
    models = Bundle("models")

    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.pool = EnginePool()
        self._patch_stack = ExitStack()

        async def _noop_metal_clear_cache(_model_id: str) -> None:
            return None

        self._patch_stack.enter_context(
            patch.object(
                self.pool, "_metal_sync_clear_cache", new=_noop_metal_clear_cache
            )
        )
        self._patch_stack.enter_context(
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0)
        )
        self._patch_stack.enter_context(
            patch("omlx.engine_pool.get_phys_footprint", return_value=0)
        )
        self.seq = 0
        self.resident: dict[str, int] = {}
        self.in_use: dict[str, int] = {}
        self.pinned: set[str] = set()
        self.engines: dict[str, _FakePoolEngine] = {}

    def teardown(self) -> None:
        try:
            self.loop.run_until_complete(self.pool._drain_lease_release_tasks())
        finally:
            self._patch_stack.close()
            self.loop.close()

    @rule(
        target=models,
        size=st.integers(min_value=100, max_value=5000),
        pin=st.booleans(),
    )
    def load_model(self, size: int, pin: bool) -> str:
        self.seq += 1
        mid = f"model-{self.seq}"
        engine = _FakePoolEngine()
        entry = EngineEntry(
            model_id=mid,
            model_path=f"/tmp/fake/{mid}",
            model_type="llm",
            engine_type="batched",
            estimated_size=size,
            engine=engine,
            is_pinned=pin,
            last_access=time.time(),
        )
        self.pool._entries[mid] = entry
        self.pool._current_model_memory += size
        self.resident[mid] = size
        self.in_use[mid] = 0
        self.engines[mid] = engine
        if pin:
            self.pinned.add(mid)
        return mid

    @rule(mid=models)
    def begin_request(self, mid: str) -> None:
        if mid in self.resident:
            engine = self.loop.run_until_complete(
                self.pool.get_engine(mid, _lease=True)
            )
            assert engine is self.engines[mid]
            self.in_use[mid] += 1

    @rule(mid=models)
    def end_request(self, mid: str) -> None:
        self.loop.run_until_complete(self.pool.release_engine(mid))
        if self.in_use.get(mid, 0) > 0:
            self.in_use[mid] -= 1

    @rule(mid=models)
    def unload_idle_model(self, mid: str) -> None:
        before_mem = self.pool._current_model_memory
        entry = self.pool._entries.get(mid)
        before_engine = entry.engine if entry is not None else None
        unloaded = self.loop.run_until_complete(self.pool.unload_if_idle_unpinned(mid))
        should_unload = (
            mid in self.resident
            and self.in_use.get(mid, 0) == 0
            and mid not in self.pinned
        )
        assert unloaded is should_unload
        if should_unload:
            assert isinstance(before_engine, _FakePoolEngine)
            assert before_engine.stopped is True
            assert entry is not None and entry.engine is None
            self.resident.pop(mid, None)
            self.in_use.pop(mid, None)
        else:
            assert self.pool._current_model_memory == before_mem
            if mid in self.resident:
                assert entry is not None and entry.engine is before_engine

    @rule(exclude_mid=models)
    def check_prefill_eviction_victim(self, exclude_mid: str) -> None:
        victim = self.pool._find_lru_prefill_eviction_victim(
            exclude_model_id=exclude_mid
        )
        eligible = [
            m
            for m in self.resident
            if m != exclude_mid and m not in self.pinned and self.in_use.get(m, 0) == 0
        ]
        if not eligible:
            assert victim is None
        else:
            expected = min(
                eligible, key=lambda m: (self.pool._entries[m].last_access, m)
            )
            assert victim == expected
            assert victim != exclude_mid
            assert victim not in self.pinned
            assert self.in_use.get(victim, 0) == 0

    @invariant()
    def check_residency_and_leases(self) -> None:
        assert set(self.pool.get_loaded_model_ids()) == set(self.resident.keys())
        assert self.pool._current_model_memory == sum(self.resident.values())
        for mid, entry in self.pool._entries.items():
            if mid in self.resident:
                assert entry.engine is not None
                assert entry.in_use == self.in_use[mid]
                assert entry.in_use >= 0
                assert entry.is_pinned == (mid in self.pinned)
            else:
                assert entry.engine is None
                assert entry.in_use == 0

        victim = self.pool._find_lru_victim()
        eligible = [
            m
            for m in self.resident
            if m not in self.pinned and self.in_use.get(m, 0) == 0
        ]
        if not eligible:
            assert victim is None
        else:
            expected = min(
                eligible, key=lambda m: (self.pool._entries[m].last_access, m)
            )
            assert victim == expected
            assert victim not in self.pinned
            assert self.in_use.get(victim, 0) == 0


TestEnginePoolResidencyStateMachine = EnginePoolResidencyStateMachine.TestCase


@given(
    desktop_enabled=st.booleans(),
    opus=st.one_of(st.none(), st.just(""), st.from_regex(r"model-[a-z0-9]{2,6}", fullmatch=True)),
    sonnet=st.one_of(st.none(), st.just(""), st.from_regex(r"model-[a-z0-9]{2,6}", fullmatch=True)),
    mtp_enabled=st.booleans(),
    mtp_depth=st.integers(min_value=1, max_value=8),
    tq_enabled=st.booleans(),
    tq_bits=st.sampled_from([2, 4, 8]),
)
def test_claude_tier_aliases_and_runtime_signature_invariants(
    desktop_enabled: bool,
    opus: str | None,
    sonnet: str | None,
    mtp_enabled: bool,
    mtp_depth: int,
    tq_enabled: bool,
    tq_bits: int,
) -> None:
    cfg = SimpleNamespace(
        desktop_enabled=desktop_enabled,
        opus_model=opus,
        sonnet_model=sonnet,
        haiku_model=None,
    )
    aliases = build_claude_tier_aliases(cfg)
    if not desktop_enabled:
        assert aliases == {}
    else:
        assert set(aliases.keys()) <= {"claude-opus", "claude-sonnet", "claude-haiku"}
        if opus:
            assert aliases["claude-opus"] == opus
        if sonnet:
            assert aliases["claude-sonnet"] == sonnet

    pool = EnginePool()
    s1 = ModelSettings(
        mtp_enabled=mtp_enabled,
        mtp_fixed_depth=1,
        turboquant_kv_enabled=tq_enabled,
        turboquant_kv_bits=tq_bits,
    )
    s2 = ModelSettings(
        mtp_enabled=mtp_enabled,
        mtp_fixed_depth=mtp_depth,
        turboquant_kv_enabled=tq_enabled,
        turboquant_kv_bits=tq_bits,
    )
    sig1 = pool._engine_runtime_signature("m", s1)
    sig2 = pool._engine_runtime_signature("m", s2)
    assert sig1 is not None and sig2 is not None
    if not mtp_enabled:
        # Inactive mtp_fixed_depth must not force reload when MTP is disabled.
        assert sig1 == sig2
    elif mtp_depth != 1:
        assert sig1 != sig2


# ---------------------------------------------------------------------------
# Family 6.3: Embedding/Reranker/Splash Batching & Numerical Stability
# ---------------------------------------------------------------------------


@given(
    maj_a=st.integers(0, 4),
    min_a=st.integers(0, 9),
    pat_a=st.integers(0, 20),
    maj_b=st.integers(0, 4),
    min_b=st.integers(0, 9),
    pat_b=st.integers(0, 20),
    suffix=st.sampled_from(["", "-rc1", "-m1", "+dev"]),
    bad_ver=st.sampled_from(["", "unknown", "v1.2", "abc"]),
    family_name=st.sampled_from(list(SPLASH_FAMILIES.keys())),
)
def test_splash_binary_version_monotonicity_and_family_detection(
    maj_a: int,
    min_a: int,
    pat_a: int,
    maj_b: int,
    min_b: int,
    pat_b: int,
    suffix: str,
    bad_ver: str,
    family_name: str,
) -> None:
    va = SplashBinary(Path("/usr/local/bin/splash"), f"{maj_a}.{min_a}.{pat_a}{suffix}", True)
    vb = SplashBinary(Path("/usr/local/bin/splash"), f"{maj_b}.{min_b}.{pat_b}", True)
    assert va.version_tuple == (maj_a, min_a, pat_a)
    assert vb.version_tuple == (maj_b, min_b, pat_b)

    if va.version_tuple <= vb.version_tuple:
        if va.loads_mixed_quantization:
            assert vb.loads_mixed_quantization
        if va.accepts_thinking_budget:
            assert vb.accepts_thinking_budget
        if va.loads_nvidia_quantization:
            assert vb.loads_nvidia_quantization
        if va.accepts_activations:
            assert vb.accepts_activations
        if va.accepts_max_concurrent_requests:
            assert vb.accepts_max_concurrent_requests

    v_bad = SplashBinary(Path("/usr/local/bin/splash"), bad_ver, False)
    assert v_bad.version_tuple == (0, 0, 0)

    sig = dict(SPLASH_FAMILIES[family_name])
    normalized_sig = {
        k: (next(iter(v)) if isinstance(v, frozenset) else v) for k, v in sig.items()
    }
    detected = splash_family({"text_config": normalized_sig})
    assert detected == family_name

    target, reason = resolve_splash_target("/nonexistent/model/dir", None, [])
    assert target is None
    assert isinstance(reason, str) and len(reason) > 0


# ---------------------------------------------------------------------------
# Family 6.4: EngineCore Loop, Teardown, Fairness & Batched Execution
# ---------------------------------------------------------------------------


@given(
    timeout=st.floats(min_value=1.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    elapsed=st.floats(min_value=0.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    recent_write_age=st.floats(min_value=0.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    forward_s=st.floats(min_value=0.001, max_value=2.0, allow_nan=False, allow_infinity=False),
    items=st.integers(min_value=1, max_value=32),
    soft_limit=st.integers(min_value=-100, max_value=10**9),
)
def test_engine_teardown_and_forward_fairness_gate_invariants(
    timeout: float,
    elapsed: float,
    recent_write_age: float,
    forward_s: float,
    items: int,
    soft_limit: int,
) -> None:
    td = _EngineTeardown("eng-1", timeout=timeout)
    rem_full = td.remaining(mlx=False)
    rem_mlx = td.remaining(mlx=True)
    assert 0.0 <= rem_mlx <= timeout + 1e-6
    assert 0.0 <= rem_full <= 2.0 * timeout + 1e-6

    now = td.started + elapsed
    last_write = now - recent_write_age
    if last_write >= td.started and recent_write_age <= timeout / 2.0:
        td.set_phase("ssd", progress=lambda: last_write)
    else:
        td.set_phase("ssd", progress=None)

    reason = td.check(now)
    if elapsed < timeout:
        assert reason is None
    elif elapsed >= 2.0 * timeout:
        assert reason is not None
    elif last_write >= td.started and recent_write_age <= timeout / 2.0:
        assert reason is None
        assert td.extended is True

    gate = ForwardFairnessGate("emb-key", scheduler_config=None)
    gate.set_memory_soft_limit(soft_limit)
    assert gate._memory_soft_limit_bytes == max(0, soft_limit)
    gate.settle(forward_s, items, contended=False)
    assert gate._per_item_s_ema is not None and gate._per_item_s_ema > 0.0


# ---------------------------------------------------------------------------
# Family 6.5: Audio/Speech Engine Buffers, Voice Routing & Realtime Loop
# ---------------------------------------------------------------------------


class RealtimeTranscriptionStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.backend = _WhisperRealtimeBackend(model=None)
        self.engine = MagicMock(spec=STTEngine)

        async def _release(_aid: str) -> None:
            return None

        self.engine._release_realtime_session = _release
        self.session = RealtimeTranscriptionSession(self.engine, self.backend, "act-1")
        self.loop = asyncio.new_event_loop()
        self.fed_samples = 0

    def teardown(self) -> None:
        self.loop.close()

    @rule(n_samples=st.integers(min_value=0, max_value=4096))
    def feed_even_pcm16(self, n_samples: int) -> None:
        pcm = np.zeros(n_samples, dtype="<i2").tobytes()
        self.session.feed_pcm16(pcm)
        if not self.session._closed:
            self.fed_samples += n_samples

    @rule(take_count=st.integers(min_value=1, max_value=4096))
    def take_chunk(self, take_count: int) -> None:
        out = self.backend._take(take_count)
        if out is not None:
            assert len(out) == self.fed_samples
            self.fed_samples = 0

    @rule()
    def close_and_release(self) -> None:
        self.loop.run_until_complete(self.session.release())
        assert self.session._closed is True

    @invariant()
    def buffer_samples_conserved(self) -> None:
        buffered = sum(len(x) for x in self.backend._buffer)
        assert buffered == self.fed_samples


TestRealtimeTranscriptionStateMachine = RealtimeTranscriptionStateMachine.TestCase


@given(
    n_bytes=st.integers(min_value=1, max_value=63).filter(lambda n: n % 2 == 1),
    n_bytes_2=st.integers(min_value=1, max_value=63).filter(lambda n: n % 2 == 1),
)
def test_realtime_feed_pcm16_odd_byte_chunk_does_not_crash(
    n_bytes: int,
    n_bytes_2: int,
) -> None:
    backend = _WhisperRealtimeBackend(model=None)
    session = RealtimeTranscriptionSession(MagicMock(spec=STTEngine), backend, "act-odd")
    session.feed_pcm16(b"\x01" * n_bytes)
    assert len(session._pcm_remainder) == 1
    assert sum(len(x) for x in backend._buffer) == n_bytes // 2

    session.feed_pcm16(b"\x02" * n_bytes_2)
    assert session._pcm_remainder == b""
    assert sum(len(x) for x in backend._buffer) == (n_bytes + n_bytes_2) // 2


# ---------------------------------------------------------------------------
# Family 7.1: MTP Batched Draft/Verify Rollback, Padding & Cache Sync
# ---------------------------------------------------------------------------


class MtpParkAndDepthStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.park = _MtpParkState(uid="req-1")
        self.ctrl = _DepthController(max_depth=4)

    @rule(steps=st.integers(min_value=1, max_value=200))
    def standard_steps(self, steps: int) -> None:
        for _ in range(steps):
            self.park.observe_standard()

    @rule()
    def failed_probe(self) -> None:
        self.park.restart_after_failed_probe()

    @rule()
    def defer(self) -> None:
        self.park.defer_probe()

    @rule(
        accepted=st.integers(min_value=0, max_value=4),
        cycle_ms=st.floats(min_value=0.5, max_value=80.0, allow_nan=False, allow_infinity=False),
        time_sample=st.booleans(),
    )
    def observe_depth(self, accepted: int, cycle_ms: float, time_sample: bool) -> None:
        used = self.ctrl.cur
        self.ctrl.observe(used, min(accepted, used), cycle_ms, time_sample=time_sample)

    @invariant()
    def check_park_and_depth_bounds(self) -> None:
        assert _MTP_REENTRY_INITIAL_COOLDOWN_TOKENS <= self.park.cooldown_tokens <= _MTP_REENTRY_MAX_COOLDOWN_TOKENS
        assert 0 <= self.park.tokens_remaining <= self.park.cooldown_tokens
        assert 0 <= self.ctrl.cur <= self.ctrl.max_depth


TestMtpParkAndDepthStateMachine = MtpParkAndDepthStateMachine.TestCase


@given(
    init_len=st.integers(min_value=1, max_value=32),
    steps=st.integers(min_value=2, max_value=8),
    extra_cap=st.integers(min_value=1, max_value=300),
    trim_frac=st.integers(min_value=0, max_value=8),
)
def test_rotating_kv_cache_prefill_in_place_verify_write_invariants(
    init_len: int,
    steps: int,
    extra_cap: int,
    trim_frac: int,
) -> None:
    import mlx.core as mx
    from mlx_lm.models.cache import RotatingKVCache

    from omlx.patches.mlx_lm_mtp import cache_rollback

    cache_rollback.apply()
    max_size = init_len + steps + extra_cap
    cache = RotatingKVCache(max_size=max_size)
    ref = RotatingKVCache(max_size=max_size)

    seed_k = mx.arange(init_len * 2, dtype=mx.float32).reshape(1, 1, init_len, 2)
    seed_v = seed_k + 10.0
    cache.update_and_fetch(seed_k, seed_v)
    ref.update_and_fetch(seed_k, seed_v)
    init_cap = int(cache.keys.shape[2])

    blk_k = mx.arange(steps * 2, dtype=mx.float32).reshape(1, 1, steps, 2) + 100.0
    blk_v = blk_k + 10.0
    cache_rollback.set_undo_armed(True)
    try:
        got_k, got_v = cache.update_and_fetch(blk_k, blk_v)
    finally:
        cache_rollback.set_undo_armed(False)
    exp_k, exp_v = ref.update_and_fetch(blk_k, blk_v)

    assert cache.__dict__["_mtp_undo"] is None
    assert cache.offset == init_len + steps
    assert cache._idx == cache.offset
    cap = int(cache.keys.shape[2])
    assert cache.offset <= cap <= max_size
    if cap > init_cap and cap != max_size:
        assert (cap - init_cap) % RotatingKVCache.step == 0
    assert mx.array_equal(got_k, exp_k).item()
    assert mx.array_equal(got_v, exp_v).item()

    n_trim = min(trim_frac, steps)
    assert cache.trim(n_trim) == n_trim
    assert ref.trim(n_trim) == n_trim
    assert cache.offset == init_len + steps - n_trim
    assert cache._idx == cache.offset


@given(
    depth=st.integers(min_value=2, max_value=4),
    accept_pairs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=4),
            st.integers(min_value=0, max_value=4),
        ),
        min_size=1,
        max_size=6,
    ),
)
def test_unbounded_tail_mixed_batch_row_end_agreement_invariants(
    depth: int,
    accept_pairs: list[tuple[int, int]],
) -> None:
    import mlx.core as mx
    from mlx_vlm.models.cache import BatchKVCache
    from mlx_vlm.speculative import cache_state

    from omlx.patches import qwen35_deferred_realign as deferred
    from omlx.patches.mlx_lm_mtp import fused_batch
    from omlx.turboquant_kv import quantized_cache_class

    deferred.apply_qwen35_deferred_realign_patch()
    aff_rows = []
    for n in (24, 18):
        row = quantized_cache_class("affine8")(bits=8)
        k = mx.ones((1, 2, n, 64))
        row.update_and_fetch(k, k)
        aff_rows.append(row)
    aff = type(aff_rows[0]).merge(aff_rows)
    plain = BatchKVCache([0, 6])
    seed = mx.ones((2, 2, 24, 64))
    plain.update_and_fetch(seed, seed)
    plain.__dict__[deferred.MARK] = True
    caches = [aff, plain]

    for a0, a1 in accept_pairs:
        acc = [min(a0, depth), min(a1, depth)]
        blk = mx.ones((2, 2, depth + 1, 64))
        aff.update_and_fetch(blk, blk)
        plain.update_and_fetch(blk, blk)
        with fused_batch._ragged_trim_rows(caches, acc, depth):
            assert plain.__dict__.get(deferred.UNBOUNDED_TAIL) is True
            cache_state._trim_append_caches(caches, [v + 1 for v in acc], depth + 1)
        assert deferred.UNBOUNDED_TAIL not in plain.__dict__
        assert fused_batch._mixed_rows_agree(caches) is True
        assert fused_batch._align_mixed_rows_if_needed(caches) is False
        assert fused_batch._mixed_row_ends(aff) == fused_batch._mixed_row_ends(plain)


# ---------------------------------------------------------------------------
# Family 7.2: DFlash Tree Verification, Compaction & Depth Control
# ---------------------------------------------------------------------------


@given(
    max_depth=st.integers(min_value=1, max_value=4),
    observations=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=4),
            st.floats(min_value=0.5, max_value=60.0, allow_nan=False, allow_infinity=False),
            st.booleans(),
        ),
        min_size=1,
        max_size=24,
    ),
)
def test_dflash_acceptance_rates_cost_table_and_depth_controller(
    max_depth: int,
    observations: list[tuple[int, float, bool]],
) -> None:
    stats = DepthStats(positions=4)
    ctrl = DraftDepthController(stats, max_depth=max_depth)
    rates = AcceptanceRates(4, *DepthStats.RATES)
    table = CostTable()

    for accepted, ms, full in observations:
        used = ctrl.cur
        acc = min(accepted, used)
        for pos in range(4):
            rates.add(pos, full, pos < acc)
            r = rates.rate(pos, full)
            assert 0.0 <= r <= 1.0
        table.clean[used] = ms
        table.counts[(used, False)] = table.counts.get((used, False), 0) + 1
        ctrl.observe(used, acc, ms)
        assert 0 <= ctrl.cur <= ctrl.max_depth

    costs = table.costs
    assert all(v >= 0.0 for v in costs.values())


# ---------------------------------------------------------------------------
# Family 7.3: SpecPrefill Token Selection, Draft Planning & Prefix Alignment
# ---------------------------------------------------------------------------


@given(
    system_len=st.integers(min_value=0, max_value=512),
    conv_len=st.integers(min_value=1, max_value=2048),
    keep_rate=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    cached_tokens=st.integers(min_value=0, max_value=512),
    threshold=st.integers(min_value=16, max_value=512),
    step=st.integers(min_value=16, max_value=256),
    block_size=st.sampled_from([16, 32, 64, 128]),
)
def test_specprefill_target_and_scoring_plan_invariants(
    system_len: int,
    conv_len: int,
    keep_rate: float,
    cached_tokens: int,
    threshold: int,
    step: int,
    block_size: int,
) -> None:
    all_tokens = list(range(system_len + conv_len))
    n_keep = max(1, min(conv_len, int(conv_len * keep_rate)))
    selected = list(range(n_keep))
    plan = plan_specprefill_target(
        all_tokens=all_tokens,
        system_token_count=system_len,
        selected_indices=selected,
        position_offset=system_len,
    )
    assert plan.conversation_token_count == conv_len
    assert plan.generation_kickoff_index == conv_len - 1
    assert plan.total_tracker_prefill_count == system_len + plan.sparse_selected_token_count
    assert plan.sparse_selected_token_count in (len(selected), len(selected) - 1)

    scoring = plan_specprefill_scoring(
        remaining_tokens=all_tokens,
        system_prompt_end=system_len,
        cached_tokens=cached_tokens,
        requested_threshold=threshold,
        requested_keep_pct=keep_rate,
        default_threshold=threshold,
        default_keep_pct=keep_rate,
    )
    if len(all_tokens) <= threshold:
        assert scoring is None
    elif scoring is not None:
        assert scoring.effective_system == max(0, system_len - cached_tokens)
        assert scoring.n_to_score == len(all_tokens) - scoring.effective_system
        assert scoring.n_to_score > threshold

    cached_len = min(cached_tokens, max(0, len(all_tokens) - 1))
    boundary = _last_reachable_boundary(cached_len, len(all_tokens), step, block_size)
    if boundary is not None:
        assert cached_len < boundary < len(all_tokens)
        assert boundary % block_size == 0


@given(
    backbone_experts=st.integers(min_value=0, max_value=128),
    backbone_topk=st.integers(min_value=1, max_value=8),
    mtp_experts=st.one_of(st.none(), st.integers(min_value=0, max_value=64)),
    mtp_topk=st.one_of(st.none(), st.integers(min_value=1, max_value=8)),
    n_tuple_arrays=st.integers(min_value=1, max_value=4),
)
def test_mtp_num_experts_factory_and_head_cache_arrays_invariants(
    backbone_experts: int,
    backbone_topk: int,
    mtp_experts: int | None,
    mtp_topk: int | None,
    n_tuple_arrays: int,
) -> None:
    import mlx.core as mx

    args = SimpleNamespace(
        hidden_size=64,
        intermediate_size=128,
        num_experts=backbone_experts,
        num_experts_per_tok=backbone_topk,
        mtp_num_experts=mtp_experts,
        mtp_num_experts_per_tok=mtp_topk,
    )
    created: dict[str, object] = {}

    def sparse_cls(a):
        created["kind"] = "sparse"
        created["args"] = a
        return ("sparse", a.num_experts, a.num_experts_per_tok)

    def dense_cls(h, inter):
        created["kind"] = "dense"
        return ("dense", h, inter)

    res = make_mtp_mlp(args, sparse_cls, dense_cls)
    # Original args must never be mutated.
    assert args.num_experts == backbone_experts
    assert args.num_experts_per_tok == backbone_topk

    eff_exp = mtp_experts if mtp_experts is not None else backbone_experts
    if eff_exp > 0:
        expected_topk = mtp_topk if mtp_topk is not None else backbone_topk
        assert res == ("sparse", eff_exp, expected_topk)
        assert created["args"] is not args
    else:
        assert res == ("dense", 64, 128)

    # _head_cache_arrays collects every mx.array from direct fields, tuples, and sub-caches.
    direct = mx.zeros((1,))
    tup = tuple(mx.ones((1,)) for _ in range(n_tuple_arrays))
    sub = SimpleNamespace(keys=direct, q_state=tup, offset=4, note="ignore")
    container = SimpleNamespace(caches=[sub])
    collected = _head_cache_arrays([container])
    assert len(collected) == 1 + n_tuple_arrays
    assert all(isinstance(arr, mx.array) for arr in collected)


@profile_settings(ci_max_examples=20)
@given(
    initial_dirs=st.lists(
        st.text(alphabet="abcdef0123456789", min_size=1, max_size=6),
        min_size=1,
        max_size=3,
        unique=True,
    ),
    updated_dirs=st.lists(
        st.text(alphabet="ghijkl0123456789", min_size=1, max_size=6),
        min_size=1,
        max_size=3,
        unique=True,
    ),
    pass_single_str=st.booleans(),
    pinned=st.lists(
        st.text(alphabet="mnopqr0123456789", min_size=1, max_size=6),
        min_size=0,
        max_size=2,
        unique=True,
    ),
)
def test_engine_pool_discover_models_rescans_current_directories(
    initial_dirs: list[str],
    updated_dirs: list[str],
    pass_single_str: bool,
    pinned: list[str],
) -> None:
    scanned_calls: list[list[Path]] = []

    def _fake_discover(dirs, _gguf_root, _adapters):
        scanned_calls.append(list(dirs))
        return {}

    pool = EnginePool()
    with patch("omlx.model_discovery.discover_models_from_dirs", side_effect=_fake_discover):
        first_arg = initial_dirs[0] if pass_single_str else initial_dirs
        pool.discover_models(first_arg)
        expected_first = [Path(initial_dirs[0])] if pass_single_str else [Path(d) for d in initial_dirs]
        assert pool._model_dirs == expected_first

        pool.discover_models(updated_dirs)
        expected_updated = [Path(d) for d in updated_dirs]
        assert pool._model_dirs == expected_updated

        pool.discover_models(pinned_models=pinned)
        assert pool._model_dirs == expected_updated
        assert scanned_calls == [expected_first, expected_updated, expected_updated]


@profile_settings(ci_max_examples=20)
@given(
    n_rows=st.integers(min_value=2, max_value=4),
    n_active_jobs=st.integers(min_value=0, max_value=4),
    predrafted=st.booleans(),
)
def test_mtp_fused_batch_skips_batched_draft_when_no_row_has_draft_job(
    n_rows: int,
    n_active_jobs: int,
    predrafted: bool,
) -> None:
    active_jobs = min(n_active_jobs, n_rows)
    draft_calls: list[list[object]] = []
    discard_calls: list[int] = []

    class _FakeDrafter:
        context_copy = False

        def draft(self, jobs: list[object]) -> None:
            if not jobs:
                raise ValueError("max() arg is an empty sequence")
            draft_calls.append(list(jobs))

        def predraft_batch(self, _items: list[object]) -> bool:
            return predrafted

        def adopt_predraft_batch(self, _states: list[object], _counts: list[int]) -> None:
            pass

        def discard_predraft(self) -> None:
            discard_calls.append(1)

    drafter = _FakeDrafter()
    model = SimpleNamespace(_omlx_drafter=drafter)
    batch = SimpleNamespace(
        model=model,
        prompt_cache=None,
        _token_context=[[] for _ in range(n_rows)],
        _omlx_mtp_batch_state=SimpleNamespace(),
    )
    rows = []
    for i in range(n_rows):
        row = SimpleNamespace(prompt_cache=[], _token_context=[[i]])
        state = SimpleNamespace(
            uid=i + 1,
            next_main=mx.array([1], dtype=mx.int32),
            drafts=mx.array([2], dtype=mx.int32),
            copy_drafts=False,
            boundary_emit_pending=False,
        )
        rows.append((i, row, state))

    fake_cache = [SimpleNamespace(extract=lambda _idx: SimpleNamespace())]
    logits = mx.zeros((n_rows, 2, 4), dtype=mx.float32)
    hidden = mx.zeros((n_rows, 2, 4), dtype=mx.float32)
    captured = [mx.zeros((n_rows, 2, 4), dtype=mx.float32)]

    emitted = 0

    def _fake_verify_cycle(row, state, **kwargs):
        nonlocal emitted
        jobs = kwargs.get("draft_jobs")
        if jobs is not None and emitted < active_jobs:
            emitted += 1
            jobs.append((row, state, [mx.zeros((1, 1, 4))], mx.array([1]), None))
        row.prompt_cache = []

    replacements: dict[int, object] = {}
    with (
        patch.object(mtp_bg, "_merge_row_caches", return_value=fake_cache),
        patch.object(mtp_bg, "_set_batched_mrope_deltas"),
        patch.object(mtp_bg, "_set_singleton_mrope_delta"),
        patch.object(mtp_bg, "_drafter_capture_ids", return_value=[]),
        patch.object(mtp_bg, "_call_backbone_captured", return_value=(logits, hidden, None, captured)),
        patch.object(mtp_bg, "_is_greedy", return_value=True),
        patch.object(mtp_bg, "_proc_list", return_value=None),
        patch.object(mtp_bg, "_run_verify_cycle_chain", side_effect=_fake_verify_cycle),
        patch.object(mtp_bg, "_clear_rollback"),
        patch.object(mtp_fused_batch, "_predraft_rows", return_value=predrafted),
    ):
        mtp_fused_batch._advance_group(batch, depth=1, rows=rows, replacements=replacements, cache=None)

    if active_jobs == 0:
        assert draft_calls == []
        assert len(discard_calls) == (1 if predrafted else 0)
    else:
        if not predrafted:
            assert len(draft_calls) == 1
            assert len(draft_calls[0]) == active_jobs


@given(
    with_vocabulary=st.booleans(),
    with_argmax=st.booleans(),
    block_size=st.integers(min_value=2, max_value=8),
)
def test_dflash_detach_releases_target_references_for_gc(
    with_vocabulary: bool,
    with_argmax: bool,
    block_size: int,
) -> None:
    import gc
    import weakref

    from omlx.speculative import dflash as dd

    class _TargetLanguageModel:
        def __init__(self) -> None:
            self.embed_tokens = object()
            self.lm_head = object()

        def speculative_argmax_from_hidden(self, hidden):
            return hidden

    lm = _TargetLanguageModel()
    lm_ref = weakref.ref(lm)
    draft_model = SimpleNamespace(
        config=SimpleNamespace(target_layer_ids=[0], is_causal=True, sliding_window=64),
        layers=[SimpleNamespace(self_attn=SimpleNamespace(causal=True))],
        embed_tokens=lm.embed_tokens,
        lm_head=lm.lm_head,
        argmax_from_hidden=lm.speculative_argmax_from_hidden if with_argmax else None,
    )
    vocab = SimpleNamespace(head=lm.lm_head) if with_vocabulary else None
    drafter = dd.DFlashDrafter(
        draft_model, block_size=block_size, source_path="prop-tiny", vocabulary=vocab
    )
    host = SimpleNamespace(_omlx_drafter=drafter, _omlx_mtp_decode_enabled=True)
    del lm, vocab

    returned = dd.detach_drafter(host)
    assert returned is drafter
    assert host._omlx_drafter is None
    assert host._omlx_mtp_decode_enabled is False
    assert drafter.model.embed_tokens is None
    assert drafter.model.lm_head is None
    assert drafter.model.argmax_from_hidden is None
    assert drafter.vocabulary is None

    gc.collect()
    assert lm_ref() is None


@given(
    latin_blocks=st.integers(min_value=8, max_value=14),
    cjk_blocks=st.integers(min_value=8, max_value=12),
    hangul_count=st.integers(min_value=64, max_value=512),
    added_count=st.integers(min_value=1, max_value=256),
    query_mode=st.sampled_from(["latin_only", "latin_and_hangul", "oob", "empty"]),
)
def test_dflash_draft_vocabulary_segment_selection_invariants(
    latin_blocks: int,
    cjk_blocks: int,
    hangul_count: int,
    added_count: int,
    query_mode: str,
) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    from omlx.speculative.dflash import vocabulary

    block = vocabulary._SCAN_BLOCK_TOKENS
    latin_len = latin_blocks * block
    cjk_len = cjk_blocks * block
    # Interleave hangul and thai in the scattered region so neither forms a range.
    scattered_pairs = max(hangul_count, 64)
    scripts: list[str | None] = (
        ["latin"] * latin_len
        + ["cjk"] * cjk_len
        + ["hangul", "thai"] * scattered_pairs
        + [None] * added_count
    )
    first_added = len(scripts) - added_count
    segments, segment_of, always = vocabulary.plan_segments(scripts, first_added)

    assert segments
    assert segments[0].start == 0
    assert always[0] == 0
    assert len(segment_of) == len(scripts)

    # Every segment's token_ids must map back to its own segment index and be pairwise disjoint.
    seen_ids: set[int] = set()
    for seg_idx, seg in enumerate(segments):
        ids = seg.token_ids.tolist()
        assert len(ids) == seg.rows
        assert (segment_of[seg.token_ids] == seg_idx).all()
        assert seen_ids.isdisjoint(ids)
        seen_ids.update(ids)

    head = nn.QuantizedLinear(64, len(scripts), bias=False, group_size=64, bits=4)
    vocab = vocabulary.DraftVocabulary(head, segments, segment_of, always)

    if query_mode == "empty":
        assert vocab.select([[], []]) is None
    elif query_mode == "oob":
        assert vocab.select([[len(scripts)]]) is None
        assert vocab.select([[-1]]) is None
    elif query_mode == "latin_only":
        sel = vocab.select([[0, latin_len - 1]])
        assert sel is not None
        assert sel.vocab == len(scripts)
        assert sel.rows < len(scripts)
        assert (sel.rows + sel.pad) % vocabulary._LOGIT_WIDTH_STEP == 0
        # CJK range must not be included when only latin tokens were seen.
        cjk_probe = latin_len + block
        assert cjk_probe not in set(sel.ids[: sel.rows].tolist())
    elif query_mode == "latin_and_hangul":
        hangul_id = latin_len + cjk_len
        sel = vocab.select([[0], [hangul_id]])
        assert sel is not None
        selected_set = set(sel.ids[: sel.rows].tolist())
        assert 0 in selected_set
        assert hangul_id in selected_set
        assert (latin_len + block) not in selected_set

    # Non-QuantizedLinear (e.g. SymBlockLinear / nn.Module) and biased heads must return None.
    class _StubHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = mx.zeros((len(scripts), 64), dtype=mx.float16)

    assert vocabulary.DraftVocabulary.build(_StubHead(), None) is None
    biased_head = nn.QuantizedLinear(64, len(scripts), bias=True, group_size=64, bits=4)
    assert vocabulary.DraftVocabulary.build(biased_head, None) is None


@given(
    cfg_scale=st.one_of(
        st.none(),
        st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    ),
    accepts_cfg=st.booleans(),
    stream=st.booleans(),
)
def test_tts_cfg_scale_validation_and_build_generate_kwargs_gating(
    cfg_scale: float | None,
    accepts_cfg: bool,
    stream: bool,
) -> None:
    import inspect

    from omlx.api.audio_models import AudioSpeechRequest
    from omlx.engine.tts import TTSEngine

    req = AudioSpeechRequest(model="ming3", input="hello", cfg_scale=cfg_scale)
    assert req.cfg_scale == cfg_scale

    params = [
        inspect.Parameter("text", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("verbose", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=False),
    ]
    if accepts_cfg:
        params.append(
            inspect.Parameter("cfg_scale", inspect.Parameter.KEYWORD_ONLY, default=2.0)
        )

    def _gen(**_kw):
        return []

    _gen.__signature__ = inspect.Signature(parameters=params)
    model = SimpleNamespace(generate=_gen)
    engine = TTSEngine("ming3")

    gen_kwargs = engine._build_generate_kwargs(
        model,
        req.input,
        cfg_scale=req.cfg_scale,
        stream=stream,
    )
    if cfg_scale is not None and accepts_cfg:
        assert gen_kwargs["cfg_scale"] == cfg_scale
    else:
        assert "cfg_scale" not in gen_kwargs


@given(
    layers=st.integers(min_value=1, max_value=64),
    kv_heads=st.integers(min_value=1, max_value=16),
    head_dim=st.sampled_from([64, 128, 256]),
    family=st.sampled_from(["Qwen4-35B-A3B", "Qwen3.8-27B", "Flint", "Inkling-2-Mini"]),
    major=st.integers(min_value=1, max_value=2),
    minor=st.integers(min_value=3, max_value=10),
    patch_v=st.integers(min_value=0, max_value=9),
)
def test_prop_splash_nvfp4_kv_bytes_ordering_and_gating(
    layers: int,
    kv_heads: int,
    head_dim: int,
    family: str,
    major: int,
    minor: int,
    patch_v: int,
) -> None:
    """Property: nvfp4 KV bytes < int8 < bf16 and nvfp4 gating requires Qwen4 + Splash >= 1.8.0."""
    from pathlib import Path

    from omlx.engine.splash import SplashBinary, SplashTarget, _kv_bytes_per_token

    text = {
        "num_hidden_layers": layers,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
    }
    values = layers * 2 * kv_heads * head_dim
    nvfp4 = _kv_bytes_per_token(text, "nvfp4")
    int8 = _kv_bytes_per_token(text, "int8")
    bf16 = _kv_bytes_per_token(text, "bf16")
    assert nvfp4 == values // 2 + values // 16
    assert int8 == values + values // 64
    assert bf16 == values * 2
    assert 0 < nvfp4 < int8 < bf16

    target = SplashTarget(
        SplashBinary(
            Path("/opt/homebrew/bin/splash"), f"{major}.{minor}.{patch_v}", True
        ),
        family,
        Path("/tmp/draft"),
    )
    expected = (
        "nvfp4"
        if family == "Qwen4-35B-A3B" and (major, minor, patch_v) >= (1, 8, 0)
        else "int8"
    )
    assert target.kv_format_for("nvfp4") == expected
    assert target.kv_format_for("int8") == "int8"
    assert target.kv_format_for("bf16") == "bf16"
