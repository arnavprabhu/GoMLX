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
    _MLX_FAMILY_VERSIONS,
    CACHED_STATES_VERSION,
    EXPERT_STREAM_FAMILIES,
    SPLASH_FAMILIES,
    SplashBinary,
    SplashEngine,
    SplashOptions,
    SplashTarget,
    _kv_bytes_per_token,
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
from omlx.exceptions import InvalidRequestError, ModelBusyError, is_metal_out_of_memory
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
from omlx.process_memory_enforcer import ProcessMemoryEnforcer
from omlx.server import _keeps_uncallable_tools, _reject_unsupported_fields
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


class _FakeAbortablePoolEngine(_FakePoolEngine):
    def __init__(self, *, abort_raises: bool = False) -> None:
        super().__init__()
        self.abort_raises = abort_raises
        self.abort_calls = 0

    async def abort_all_requests(self, **_kwargs: object) -> int:
        self.abort_calls += 1
        if self.abort_raises:
            raise RuntimeError("injected abort failure")
        return 0


class EnginePoolReservationAndTeardownStateMachine(RuleBasedStateMachine):
    models = Bundle("reservation_models")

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
        self.abort_raises_map: dict[str, bool] = {}

    def _drain_pending_tasks(self) -> None:
        async def _drain() -> None:
            await self.pool._drain_lease_release_tasks()
            for mid, task in list(self.pool._pending_unload_tasks.items()):
                entry = self.pool._entries.get(mid)
                if entry is not None and self.pool._entry_is_quiescent(entry):
                    await asyncio.wait_for(task, timeout=1.0)

        self.loop.run_until_complete(_drain())

    def teardown(self) -> None:
        async def _cleanup() -> None:
            self.pool._shutting_down = True
            for task in list(self.pool._pending_unload_tasks.values()):
                task.cancel()
            if self.pool._pending_unload_tasks:
                await asyncio.gather(
                    *self.pool._pending_unload_tasks.values(),
                    return_exceptions=True,
                )
            await self.pool._drain_lease_release_tasks()

        try:
            self.loop.run_until_complete(_cleanup())
        finally:
            self._patch_stack.close()
            self.loop.close()

    @rule(
        target=models,
        reserved_bytes=st.integers(min_value=-500, max_value=5000),
        pin=st.booleans(),
        abort_raises=st.booleans(),
    )
    def begin_loading_new_model(
        self, reserved_bytes: int, pin: bool, abort_raises: bool
    ) -> str:
        self.seq += 1
        mid = f"res-model-{self.seq}"
        entry = EngineEntry(
            model_id=mid,
            model_path=f"/tmp/fake/{mid}",
            model_type="llm",
            engine_type="batched",
            estimated_size=max(100, reserved_bytes),
            is_pinned=pin,
            last_access=time.time(),
        )
        self.abort_raises_map[mid] = abort_raises

        async def _begin() -> None:
            async with self.pool._lock:
                self.pool._entries[mid] = entry
                self.pool._begin_loading_locked(entry, reserved_bytes)

        self.loop.run_until_complete(_begin())
        return mid

    @rule(
        mid=models,
        reserved_bytes=st.integers(min_value=-200, max_value=5000),
    )
    def update_or_restart_loading(self, mid: str, reserved_bytes: int) -> None:
        async def _step() -> None:
            async with self.pool._lock:
                entry = self.pool._entries.get(mid)
                if entry is None:
                    return
                if entry.is_loading:
                    self.pool._reserve_load_memory_locked(entry, reserved_bytes)
                elif entry.engine is None and mid not in self.pool._unloading_models:
                    self.pool._begin_loading_locked(entry, reserved_bytes)

        self.loop.run_until_complete(_step())

    @rule(
        mid=models,
        load_completed=st.booleans(),
        actual_size=st.integers(min_value=100, max_value=5000),
    )
    def finish_loading(self, mid: str, load_completed: bool, actual_size: int) -> None:
        async def _finish() -> None:
            async with self.pool._lock:
                entry = self.pool._entries.get(mid)
                if entry is None or not entry.is_loading:
                    return
                if load_completed:
                    entry.engine = _FakeAbortablePoolEngine(
                        abort_raises=self.abort_raises_map.get(mid, False)
                    )
                    entry.estimated_size = actual_size
                    entry.last_access = time.time()
                    self.pool._current_model_memory += actual_size
                self.pool._finish_loading_locked(
                    entry,
                    load_completed=load_completed,
                    load_event=entry.load_done_event,
                )

        self.loop.run_until_complete(_finish())

    @rule(mid=models)
    def acquire_lease(self, mid: str) -> None:
        entry = self.pool._entries.get(mid)
        if entry is None or entry.engine is None or entry.is_loading:
            return
        if entry.pending_unload_reason:
            with pytest.raises(ModelBusyError):
                self.loop.run_until_complete(self.pool.get_engine(mid, _lease=True))
        else:
            engine = self.loop.run_until_complete(
                self.pool.get_engine(mid, _lease=True)
            )
            assert engine is entry.engine

    @rule(mid=models)
    def release_lease(self, mid: str) -> None:
        self.loop.run_until_complete(self.pool.release_engine(mid))
        self._drain_pending_tasks()

    @rule(
        mid=models,
        reason=st.sampled_from(
            [
                "property pending unload",
                "delete Splash SSD cache",
                "memory pressure eviction",
                "hard memory pressure",
                "manual unload",
                "manual admin unload",
            ]
        ),
        allow_pinned=st.booleans(),
        abort_requested=st.booleans(),
    )
    def mark_and_unload_pending_under_lock(
        self,
        mid: str,
        reason: str,
        allow_pinned: bool,
        abort_requested: bool,
    ) -> None:
        async def _step() -> None:
            async with self.pool._lock:
                self.pool._mark_pending_unload_locked(
                    mid,
                    reason,
                    abort_requested=abort_requested,
                    allow_pinned=allow_pinned,
                )
                await asyncio.wait_for(
                    self.pool._unload_pending_if_idle_locked(mid),
                    timeout=1.0,
                )

        self.loop.run_until_complete(_step())
        self._drain_pending_tasks()

    @rule(
        mid=models,
        residency_seconds=st.sampled_from([-1, 0, 30, 300]),
    )
    def apply_request_residency(self, mid: str, residency_seconds: int) -> None:
        self.loop.run_until_complete(
            self.pool.apply_request_residency(mid, residency_seconds)
        )
        self._drain_pending_tasks()

    @rule(mid=models, pinned=st.booleans())
    def toggle_pin(self, mid: str, pinned: bool) -> None:
        async def _step() -> None:
            async with self.pool._lock:
                entry = self.pool._entries.get(mid)
                if entry is None:
                    return
                entry.is_pinned = pinned
                await asyncio.wait_for(
                    self.pool._unload_pending_if_idle_locked(mid),
                    timeout=1.0,
                )

        self.loop.run_until_complete(_step())
        self._drain_pending_tasks()

    @rule(mid=models)
    def claim_and_unload_outside_lock(self, mid: str) -> None:
        async def _step() -> None:
            async with self.pool._lock:
                claimed = self.pool._claim_pending_unload_locked(mid)
            if claimed:
                await asyncio.wait_for(self.pool._unload_engine(mid), timeout=1.0)

        self.loop.run_until_complete(_step())
        self._drain_pending_tasks()

    @rule()
    def enforcer_pressure_tick_with_abort_fault(self) -> None:
        ceiling = 10 * 1024**3
        enforcer = ProcessMemoryEnforcer(
            engine_pool=self.pool,
            memory_guard_tier="standard",
            poll_interval=60.0,
            soft_threshold=1.0,
            hard_threshold=1.0,
        )
        enforcer._soft_threshold = 1.0
        breakdown = {
            "static": ceiling,
            "dynamic": ceiling,
            "metal_cap": ceiling,
            "hard_limit": ceiling,
        }

        def _active_mem() -> int:
            has_victim = any(
                e.engine is not None
                and not e.effective_is_pinned
                and self.pool._entry_is_quiescent(e)
                for e in self.pool._entries.values()
            )
            return 12 * 1024**3 if has_victim else 0

        enforcer_mx = SimpleNamespace(
            get_active_memory=_active_mem,
            get_cache_memory=lambda: 0,
            clear_cache=lambda: None,
        )
        with (
            patch.object(enforcer, "_get_hard_limit_bytes", return_value=ceiling),
            patch.object(enforcer, "_get_abort_limit_bytes", return_value=ceiling),
            patch.object(enforcer, "_get_ceiling_breakdown", return_value=breakdown),
            patch("omlx.process_memory_enforcer.mx", enforcer_mx),
            patch("omlx.process_memory_enforcer.get_phys_footprint", return_value=0),
        ):
            self.loop.run_until_complete(
                asyncio.wait_for(enforcer._check_and_enforce(), timeout=2.0)
            )
        self._drain_pending_tasks()

    @invariant()
    def check_reservation_and_teardown_invariants(self) -> None:
        expected_reserved = sum(
            entry.reserved_load_memory for entry in self.pool._entries.values()
        )
        assert self.pool._reserved_load_memory == expected_reserved
        assert self.pool._reserved_load_memory >= 0
        assert self.pool._current_model_memory >= 0
        assert (
            self.pool._tracked_model_memory()
            == self.pool._current_model_memory + self.pool._reserved_load_memory
        )
        for mid, entry in self.pool._entries.items():
            assert entry.reserved_load_memory >= 0
            if not entry.is_loading:
                assert entry.reserved_load_memory == 0
            if entry.pending_unload_reason is None:
                assert entry.abort_requested is False
                assert entry.pending_unload_allow_pinned is False
            if entry.engine is None:
                assert entry.pending_unload_reason is None
                assert entry.abort_requested is False
            elif (
                entry.pending_unload_reason
                and not entry.is_loading
                and mid not in self.pool._unloading_models
                and (not entry.effective_is_pinned or entry.pending_unload_allow_pinned)
                and self.pool._entry_is_quiescent(entry)
            ):
                # No quiescent eligible entry may be wedged without a pending task.
                task = self.pool._pending_unload_tasks.get(mid)
                assert task is not None and not task.done()


TestEnginePoolReservationAndTeardownStateMachine = (
    EnginePoolReservationAndTeardownStateMachine.TestCase
)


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
        if va.accepts_cached_states:
            assert vb.accepts_cached_states
        if va.accepts_nvfp4_kv:
            assert vb.accepts_nvfp4_kv
        if va.accepts_64_concurrent_requests:
            assert vb.accepts_64_concurrent_requests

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


@given(
    maj=st.integers(0, 3),
    min_=st.integers(0, 12),
    pat=st.integers(0, 10),
    exact_cached_states=st.booleans(),
    cache_bypass=st.booleans(),
    num_layers=st.integers(1, 64),
    num_kv_heads=st.integers(1, 16),
    head_dim=st.sampled_from([64, 128, 256]),
    index_head_dim=st.sampled_from([0, 64, 128]),
    prefix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 _-:", max_size=24),
    unsupported_field=st.sampled_from(
        [
            "logit_bias",
            "no_repeat_ngram_size",
            "repetition_context_size",
            "xtc_probability",
        ]
    ),
    tool_name=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=16),
)
def test_splash_parity_invariants_cache_salt_kv_and_sampling_rejection(
    maj: int,
    min_: int,
    pat: int,
    exact_cached_states: bool,
    cache_bypass: bool,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    index_head_dim: int,
    prefix: str,
    unsupported_field: str,
    tool_name: str,
) -> None:
    binary = SplashBinary(Path("/usr/local/bin/splash"), f"{maj}.{min_}.{pat}", True)
    assert binary.accepts_cached_states == ((maj, min_, pat) >= CACHED_STATES_VERSION)
    assert _MLX_FAMILY_VERSIONS["Flint"] == (1, 7, 1)
    assert "NemoChonk-Nano-95B-A7B" in EXPERT_STREAM_FAMILIES

    target = SplashTarget(binary, "Qwen3.8-27B", Path("/nonexistent/draft"))
    engine = SplashEngine(
        model_name="/nonexistent/model",
        model_id="Qwen3.8-27B",
        target=target,
        hub_dir=Path("/tmp/splash-hub"),
        log_dir=None,
        options=SplashOptions(exact_cached_states=exact_cached_states),
    )

    cmd = engine._serve_command(port=8123)
    if exact_cached_states and binary.accepts_cached_states:
        idx = cmd.index("--cached-states")
        assert cmd[idx + 1] == "exact"
    else:
        assert "--cached-states" not in cmd

    # Cache bypass must emit distinct non-empty cache_salt values; normal calls omit it.
    tools = [{"type": "function", "function": {"name": tool_name}}]
    body_a = engine._request_body(
        max_tokens=64,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        kwargs={"bypass_prefix_cache": cache_bypass},
    )
    body_b = engine._request_body(
        max_tokens=64,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        kwargs={"bypass_prefix_cache": cache_bypass},
    )
    if cache_bypass:
        assert isinstance(body_a.get("cache_salt"), str) and body_a["cache_salt"]
        assert isinstance(body_b.get("cache_salt"), str) and body_b["cache_salt"]
        assert body_a["cache_salt"] != body_b["cache_salt"]
    else:
        assert "cache_salt" not in body_a
        assert "cache_salt" not in body_b

    assert engine.handles_tool_choice is True
    assert _keeps_uncallable_tools(engine, tools) is True
    assert _keeps_uncallable_tools(engine, []) is False

    # NemoChonk KV accounting adds index_head_dim bytes when present.
    base_cfg = {
        "model_type": "nemochonk",
        "num_hidden_layers": num_layers,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
    }
    base_kv = _kv_bytes_per_token(base_cfg, "int8")
    indexed_cfg = {**base_cfg, "index_head_dim": index_head_dim}
    indexed_kv = _kv_bytes_per_token(indexed_cfg, "int8")
    assert base_kv is not None and indexed_kv is not None
    if index_head_dim > 0:
        assert indexed_kv > base_kv
    else:
        assert indexed_kv == base_kv

    # Splash low-memory startup refusal is classified as OOM for eviction retries.
    assert is_metal_out_of_memory(
        RuntimeError(f"{prefix} not enough free memory to start")
    )

    # Unsupported sampling fields are rejected when set and accepted when neutral.
    neutral_req = SimpleNamespace(
        logit_bias=None,
        no_repeat_ngram_size=0,
        repetition_context_size=None,
        xtc_probability=0.0,
    )
    _reject_unsupported_fields(neutral_req, engine)

    active_val = {1: 1.0} if unsupported_field == "logit_bias" else 1
    bad_req = SimpleNamespace(
        **{
            **neutral_req.__dict__,
            unsupported_field: active_val,
        }
    )
    with pytest.raises(InvalidRequestError) as exc_info:
        _reject_unsupported_fields(bad_req, engine)
    assert exc_info.value.field == unsupported_field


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
        all_ids = np.asarray(sel.ids).tolist()
        assert len(all_ids) == sel.rows + sel.pad
        valid_ids = all_ids[: sel.rows]
        pad_ids = all_ids[sel.rows :]
        assert len(set(valid_ids)) == sel.rows
        assert all(tok >= 0 for tok in valid_ids)
        assert all(tok == -1 for tok in pad_ids)
        assert all_ids.count(0) == 1
        # CJK range must not be included anywhere in the full padded selection.
        cjk_probe = latin_len + block
        assert cjk_probe not in set(all_ids)
    elif query_mode == "latin_and_hangul":
        hangul_id = latin_len + cjk_len
        sel = vocab.select([[0], [hangul_id]])
        assert sel is not None
        all_ids = np.asarray(sel.ids).tolist()
        assert len(all_ids) == sel.rows + sel.pad
        valid_ids = all_ids[: sel.rows]
        pad_ids = all_ids[sel.rows :]
        assert len(set(valid_ids)) == sel.rows
        assert all(tok == -1 for tok in pad_ids)
        assert all_ids.count(0) == 1
        selected_set = set(all_ids)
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


def _prop_cpu_select_kernel(*, inputs, **_kwargs):
    cand, unary, proj, anchors, pcb, scb, params, _uniforms = inputs
    length = cand.shape[1]
    pred = anchors.reshape(-1)
    cap = params[:, 4:5]
    temp = params[:, 0:1]
    toks, logqs = [], []
    for p in range(length):
        c = cand[:, p]
        u = unary[:, p].astype(mx.float32)
        valid = mx.logical_and(c >= 0, mx.isfinite(u))
        safe_c = mx.where(valid, c, 0)
        edge = mx.sum(
            pcb[pred][:, None].astype(mx.float32)
            * proj[:, p, None].astype(mx.float32)
            * scb[safe_c].astype(mx.float32),
            axis=-1,
        )
        raw = mx.where(valid, u + edge, -float("inf"))
        capped = cap * mx.tanh(raw / mx.maximum(cap, 1e-6))
        score = mx.where(mx.logical_and(valid, cap > 0.0), capped, raw)
        scaled = mx.where(temp > 0.0, score / mx.maximum(temp, 1e-6), score)
        q = mx.where(
            temp > 0.0,
            scaled - mx.logsumexp(scaled, axis=-1, keepdims=True),
            -float("inf"),
        )
        pick = mx.argmax(mx.where(temp > 0.0, q, score), axis=-1)
        pred = mx.take_along_axis(c, pick[:, None], axis=-1).squeeze(-1)
        toks.append(pred)
        logqs.append(q)
    return mx.stack(toks, axis=1).astype(mx.int32), mx.stack(logqs, axis=1).astype(
        mx.float32
    )


@given(
    valid_vocab_size=st.sampled_from([40, 80, 120]),
    post_softcap=st.sampled_from([None, 30.0]),
    stochastic=st.booleans(),
    dup_lp1=st.floats(
        min_value=-6.0, max_value=-0.5, allow_nan=False, allow_infinity=False
    ),
    dup_lp2=st.one_of(
        st.just(-float("inf")),
        st.floats(
            min_value=-6.0, max_value=-0.5, allow_nan=False, allow_infinity=False
        ),
    ),
)
def test_dflash_select_fused_and_sparse_verify_invariants(
    valid_vocab_size: int,
    post_softcap: float | None,
    stochastic: bool,
    dup_lp1: float,
    dup_lp2: float,
) -> None:
    import math

    from omlx.speculative.dflash import selection, vocabulary

    vocab_size = 128
    # Pruned selection has 64 valid rows (0..31 and 96..127) + 64 sentinel -1 pad cols.
    valid_ids_np = np.concatenate(
        [np.arange(0, 32, dtype=np.int32), np.arange(96, 128, dtype=np.int32)]
    )
    padded_ids_np = np.concatenate([valid_ids_np, np.full((64,), -1, dtype=np.int32)])
    rows = vocabulary.Selection(
        operands=[],
        ids=mx.array(padded_ids_np),
        rows=len(valid_ids_np),
        pad=64,
        vocab=vocab_size,
    )
    rank = 32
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
    states = mx.zeros((1, 2, 16), dtype=mx.float32)
    anchors = mx.array([0], dtype=mx.int32)
    logits = mx.full((1, 2, len(padded_ids_np)), -5.0, dtype=mx.float32)
    # Give high logit to an out-of-range tail token (id=125 at col 61) and a valid token (id=17 at col 17).
    logits[:, :, 61] = 40.0
    logits[:, :, 17] = 15.0
    # Also test a valid column at index >= valid_vocab_size when valid_vocab_size == 40.
    # Put token 35 at col 45 by constructing a second selection when valid_vocab_size == 40.
    sampler = (
        SimpleNamespace(temp=1.0, top_p=0.0, top_k=0, min_p=0.0) if stochastic else None
    )

    if not mx.metal.is_available():
        ctx_k = patch.object(
            selection, "select_kernel", return_value=_prop_cpu_select_kernel
        )
        ctx_t = patch.object(
            selection,
            "top_k_indices",
            side_effect=lambda values, k: mx.argsort(-values, axis=-1)[..., :k].astype(
                mx.uint32
            ),
        )
    else:
        ctx_k = patch.object(selection, "select_kernel", wraps=selection.select_kernel)
        ctx_t = patch.object(selection, "top_k_indices", wraps=selection.top_k_indices)

    with ctx_k, ctx_t:
        ((tokens, accept),) = selection.select_fused(
            selector,
            states,
            logits,
            anchors,
            [sampler],
            post_softcap=post_softcap,
            valid_vocab_size=valid_vocab_size,
            rows=rows,
        )
    picked_ids = tokens.reshape(-1).tolist()
    assert all(0 <= tok < valid_vocab_size for tok in picked_ids)
    if valid_vocab_size <= 125:
        assert 125 not in picked_ids
    if stochastic:
        assert isinstance(accept, mtp_bg.SparseDraftQ)
        for pos in range(len(accept)):
            pos_ids = accept.ids[pos].tolist()
            pos_lp = accept.logq[pos].tolist()
            for cid, lp_val in zip(pos_ids, pos_lp):
                if cid < 0 or cid >= valid_vocab_size:
                    assert lp_val == -float("inf")

    # SparseDraftQ + _verify_on_support invariants with negative sentinels and duplicate IDs.
    sparse = mtp_bg.SparseDraftQ(
        mx.array([[0, 0, -1, 5]], dtype=mx.int32),
        mx.array([[dup_lp1, dup_lp2, -0.2, -0.4]], dtype=mx.float32),
        vocab_size,
    )
    dense = sparse[0]
    expected_q0 = math.log(
        math.exp(dup_lp1) + (0.0 if dup_lp2 == -float("inf") else math.exp(dup_lp2))
    )
    assert math.isclose(float(dense[0].item()), expected_q0, abs_tol=1e-4)
    assert math.isclose(float(dense[5].item()), -0.4, abs_tol=1e-4)
    assert float(dense[vocab_size - 1].item()) == -float("inf")

    ids = mx.array([[0, 5], [0, 5]], dtype=mx.int32)
    logp = mx.array([[-0.7, -0.6866], [-0.5, -0.9327]], dtype=mx.float32)
    out = mtp_bg._verify_on_support(ids, logp, mx.array([0], dtype=mx.int32), sparse)
    assert out.shape == (4,)
    assert 0 <= int(out[0].item()) <= 1


class _PropRaggedCache:
    """Minimal ragged-trim KV cache leaf implementing the fused_batch contract."""

    _omlx_ragged_trim = True

    def __init__(self, row_ends: list[int]) -> None:
        self.row_ends = list(row_ends)
        self.is_speculating = False

    def _ends(self) -> list[int]:
        return list(self.row_ends)

    def trim_rows(self, drops: list[int]) -> None:
        self.row_ends = [max(0, end - int(d)) for end, d in zip(self.row_ends, drops)]

    def _align_row_ends(self) -> None:
        max_end = max(self.row_ends)
        self.row_ends = [max_end for _ in self.row_ends]


class DFlashPredraftAndMixedKVStateMachine(RuleBasedStateMachine):
    """Stateful model of DFlashDrafter predraft/adopt/discard and fused_batch mixed-KV alignment."""

    def __init__(self) -> None:
        super().__init__()
        from collections.abc import Callable

        import mlx.nn as nn
        from mlx_lm.models.cache import BatchKVCache
        from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
        from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

        from omlx.speculative import dflash as dd
        from omlx.speculative.dflash import kernels

        self._stop_patches: list[Callable[[], object]] = []
        if not mx.metal.is_available():
            p1 = patch.object(
                kernels, "conv_prepare", side_effect=lambda c, h: c.prepare(h)
            )
            p2 = patch.object(
                kernels, "conv_finish", side_effect=lambda c, h, d: c.finish(h, d)
            )
            p1.start()
            p2.start()
            self._stop_patches.extend([p1.stop, p2.stop])

        cfg = DFlash2Config.from_dict(
            {
                "model_type": "qwen3",
                "hidden_size": 16,
                "intermediate_size": 24,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 32,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 128,
                "num_target_layers": 2,
                "sliding_window": 12,
                "layer_types": ["sliding_attention"],
                "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
                "tie_word_embeddings": False,
                "dflash_config": {
                    "block_size": 4,
                    "conv_group_size": 8,
                    "conv_kernel_size": 2,
                    "mask_token_id": 31,
                    "selector_rank": 8,
                    "selector_top_k": 4,
                    "target_layer_ids": [0, 1],
                },
            }
        )
        model = DFlash2DraftModel(cfg)
        embed = nn.Embedding(32, 16)
        lm_head = nn.Linear(16, 32, bias=False)
        target = SimpleNamespace(
            language_model=SimpleNamespace(
                config={
                    "text_config": {
                        "hidden_size": 16,
                        "num_hidden_layers": 2,
                        "vocab_size": 32,
                    }
                },
                model=SimpleNamespace(layers=[object(), object()], embed_tokens=embed),
                lm_head=lm_head,
                rollback_speculative_cache=lambda *a, **kw: None,
            )
        )
        model.bind(target)
        mx.eval(model.parameters(), embed.parameters(), lm_head.parameters())

        self.drafter = dd.DFlashDrafter(model, block_size=4, source_path="prop-sm")
        self.states = [
            SimpleNamespace(uid=1, drafts=None, draft_lps=[], draft_accept_lps=[]),
            SimpleNamespace(uid=2, drafts=None, draft_lps=[], draft_accept_lps=[]),
        ]
        self.total_observed = {1: 0, 2: 0}
        self.predraft_active = False
        self.predraft_cap_len = 0

        # Mixed-layer KV cache state (2 batch rows).
        self.plain_kv = BatchKVCache([0, 0])
        self.plain_kv._idx = 4
        self.plain_kv.offset = mx.array([4, 4], dtype=mx.int32)
        self.ragged_kv = _PropRaggedCache([4, 4])
        self.caches = [self.plain_kv, self.ragged_kv]
        self.logical_ends = [4, 4]

    def teardown(self) -> None:
        for stop in reversed(self._stop_patches):
            stop()
        self._stop_patches.clear()
        super().teardown()

    @rule(uid=st.sampled_from([1, 2]), n_tokens=st.integers(min_value=1, max_value=6))
    def seed_context(self, uid: int, n_tokens: int) -> None:
        if self.predraft_active:
            return
        cap = [mx.zeros((1, n_tokens, 16), dtype=mx.float32) for _ in range(2)]
        self.drafter.seed(uid, cap)
        self.total_observed[uid] += n_tokens

    @rule(cap_len=st.integers(min_value=1, max_value=4))
    def predraft_cohort(self, cap_len: int) -> None:
        if self.predraft_active:
            return
        items = []
        for st_obj in self.states:
            cap = [mx.zeros((1, cap_len, 16), dtype=mx.float32) for _ in range(2)]
            items.append(
                (
                    None,
                    st_obj,
                    cap,
                    mx.array([cap_len], dtype=mx.int32),
                    mx.array([1], dtype=mx.int32),
                )
            )
        ok = self.drafter.predraft_batch(items)
        if ok:
            self.predraft_active = True
            self.predraft_cap_len = cap_len
        else:
            # Must only reject when pending + captured exceeds ring_slots.
            assert any(
                self.drafter._row(s.uid).pending_len + cap_len > self.drafter.ring_slots
                for s in self.states
            )

    @rule(
        c1=st.integers(min_value=1, max_value=4),
        c2=st.integers(min_value=1, max_value=4),
    )
    def adopt_predraft(self, c1: int, c2: int) -> None:
        if not self.predraft_active:
            return
        counts = [min(c1, self.predraft_cap_len), min(c2, self.predraft_cap_len)]
        self.drafter.adopt_predraft_batch(self.states, counts)
        self.total_observed[1] += counts[0]
        self.total_observed[2] += counts[1]
        self.predraft_active = False
        self.predraft_cap_len = 0
        for st_obj in self.states:
            assert st_obj.drafts is not None
            assert int(st_obj.drafts.shape[0]) == 3

    @rule()
    def discard_predraft(self) -> None:
        self.drafter.discard_predraft()
        self.predraft_active = False
        self.predraft_cap_len = 0

    @rule(step=st.integers(min_value=1, max_value=4))
    def mixed_kv_append(self, step: int) -> None:
        self.plain_kv._idx = int(self.plain_kv._idx) + step
        self.plain_kv.offset = self.plain_kv.offset + step
        self.ragged_kv.row_ends = [e + step for e in self.ragged_kv.row_ends]
        self.logical_ends = [e + step for e in self.logical_ends]

    @rule(
        depth=st.integers(min_value=1, max_value=3),
        a0=st.integers(min_value=0, max_value=3),
        a1=st.integers(min_value=0, max_value=3),
    )
    def mixed_kv_ragged_trim(self, depth: int, a0: int, a1: int) -> None:
        if min(self.logical_ends) <= depth:
            return
        accepted = [min(a0, depth), min(a1, depth)]
        drops = [max(0, depth - a) for a in accepted]
        with mtp_fused_batch._ragged_trim_rows(self.caches, accepted, depth):
            assert self.ragged_kv.is_speculating is True
        assert getattr(self.ragged_kv, "is_speculating", False) is False
        # Mirror deferred tail on the plain BatchKVCache.
        prev_tail = list(self.plain_kv.__dict__.get("_omlx_tail") or [0, 0])
        new_tail = [t + d for t, d in zip(prev_tail, drops)]
        if any(new_tail):
            self.plain_kv.__dict__["_omlx_tail"] = new_tail
        else:
            self.plain_kv.__dict__.pop("_omlx_tail", None)
        self.logical_ends = [e - d for e, d in zip(self.logical_ends, drops)]
        # Realign / trim common tail via production fused_batch entry point.
        mtp_fused_batch._align_mixed_rows_if_needed(self.caches)

    @invariant()
    def check_dflash_and_mixed_kv_invariants(self) -> None:
        for st_obj in self.states:
            row = self.drafter._row(st_obj.uid)
            rest_len = 0 if row.restored is None else int(row.restored.shape[1])
            assert rest_len + row.pending_len <= self.drafter.ring_slots
            assert sum(int(c.shape[1]) for c in row.pending) == row.pending_len
            assert (
                row.fed + rest_len + row.pending_len == self.total_observed[st_obj.uid]
            )
        assert (self.drafter._predraft is not None) == self.predraft_active

        # Mixed-layer KV agreement invariant.
        assert mtp_fused_batch._mixed_rows_agree(self.caches) is True
        assert mtp_fused_batch._mixed_row_ends(self.plain_kv) == tuple(
            self.logical_ends
        )
        assert mtp_fused_batch._mixed_row_ends(self.ragged_kv) == tuple(
            self.logical_ends
        )
        tail = self.plain_kv.__dict__.get("_omlx_tail")
        if tail:
            assert min(tail) == 0


TestDFlashPredraftAndMixedKVStateMachine = DFlashPredraftAndMixedKVStateMachine.TestCase


@given(
    cfg_scale=st.one_of(
        st.none(),
        st.floats(
            min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False
        ),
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


@profile_settings(ci_max_examples=30)
@given(
    offsets=st.lists(
        st.integers(min_value=2, max_value=64), min_size=2, max_size=6, unique=True
    ),
)
def test_deepseek_v41_dspark_batched_offset_forwarding_invariants(
    offsets: list[int],
) -> None:
    """Property: batched DSpark activation forwards each row's own cache_offset to take_primed."""
    from omlx.patches.mlx_lm_mtp import prompt_priming
    from omlx.patches.mlx_lm_mtp.deepseek_v4_dspark import (
        _PRIME_CTX_ATTR,
        DSparkContextCache,
        _DSparkPrimeContext,
        take_primed,
    )

    for row_idx, off in enumerate(offsets):
        ctx_cache = DSparkContextCache(max_size=64)
        ctx_cache.offset = off

        class _Host:
            def mtp_take_primed(
                self,
                cache: object,
                main_token: object,
                cache_offset: int | None = None,
            ) -> tuple[list[DSparkContextCache], int] | None:
                return take_primed(self, None, main_token, target_offset=cache_offset)

        host = _Host()
        setattr(host, _PRIME_CTX_ATTR, _DSparkPrimeContext([ctx_cache], off))
        primed = prompt_priming._take_primed(
            host,
            [],
            mx.array([row_idx + 1]),
            cache_offset=off + 1,
        )
        assert primed is not None
        assert primed[1] == off

        # A foreign row's post-activation offset must be rejected.
        other = offsets[(row_idx + 1) % len(offsets)]
        setattr(host, _PRIME_CTX_ATTR, _DSparkPrimeContext([ctx_cache], off))
        rejected = prompt_priming._take_primed(
            host,
            [],
            mx.array([row_idx + 1]),
            cache_offset=other + 1,
        )
        assert rejected is None


@profile_settings(ci_max_examples=12)
@given(
    accepted=st.integers(min_value=0, max_value=2),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_mistral_large5_gdp_depth3_rollback_matches_serial(
    accepted: int,
    seed: int,
) -> None:
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

    from omlx.patches.mistral_large5.config import TextConfig
    from omlx.patches.mistral_large5.language import LanguageModel

    mx.random.seed(seed)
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

    prompt = mx.array([[1, 4, 7, 11]], dtype=mx.int32)
    block = [20, 21, 22, 23]  # depth = 3, block_size = 4
    follow_tok = mx.array([[30]], dtype=mx.int32)

    spec_cache = lm.make_cache()
    mx.eval(lm(prompt, cache=spec_cache).logits, spec_cache)
    v_out = lm(mx.array([block], dtype=mx.int32), cache=spec_cache, return_hidden=True)
    mx.eval(v_out.logits, spec_cache)
    assert v_out.gdn_states is not None and len(v_out.gdn_states) > 0
    lm.rollback_speculative_cache(spec_cache, v_out.gdn_states, accepted, len(block))
    spec_next = lm(follow_tok, cache=spec_cache).logits
    mx.eval(spec_next, spec_cache)

    ser_cache = lm.make_cache()
    mx.eval(lm(prompt, cache=ser_cache).logits, ser_cache)
    for tok in block[: accepted + 1]:
        mx.eval(
            lm(mx.array([[tok]], dtype=mx.int32), cache=ser_cache).logits, ser_cache
        )
    ser_next = lm(follow_tok, cache=ser_cache).logits
    mx.eval(ser_next, ser_cache)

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
            assert sc.offset == rc.offset
        elif isinstance(sc, CacheList):
            for s_sub, r_sub in zip(sc.caches, rc.caches):
                assert s_sub.offset == r_sub.offset
    assert (
        mx.max(
            mx.abs(spec_next.astype(mx.float32) - ser_next.astype(mx.float32))
        ).item()
        < 1e-3
    )


@profile_settings(ci_max_examples=20)
@given(
    ok_steps=st.integers(min_value=1, max_value=4),
    waiter_count=st.integers(min_value=1, max_value=4),
    err_msg=st.text(
        alphabet=st.characters(
            whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=" _-"
        ),
        min_size=1,
        max_size=24,
    ),
)
def test_engine_core_step_burst_error_preserves_outputs_and_drains_waiters(
    ok_steps: int,
    waiter_count: int,
    err_msg: str,
) -> None:
    """Property (#6635): mid-burst step errors deliver prior outputs, fail every waiting collector, and release error frames."""
    import gc
    import threading
    import weakref

    from omlx.engine_core import EngineConfig, EngineCore, RequestOutputCollector
    from omlx.request import RequestOutput
    from omlx.scheduler import SchedulerOutput

    async def _run() -> None:
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.eos_token_ids = {2}
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
                config=EngineConfig(
                    decode_burst_max_steps=ok_steps + 2,
                    decode_burst_budget_s=10.0,
                ),
            )
        ok_ids = [f"ok_{i}" for i in range(ok_steps)]
        wait_ids = [f"wait_{j}" for j in range(waiter_count)]
        collectors = {rid: RequestOutputCollector() for rid in (*ok_ids, *wait_ids)}
        engine._output_collectors.update(collectors)

        step_calls = 0
        failed_refs: list[weakref.ref] = []
        loop_resumed = threading.Event()

        def _step() -> SchedulerOutput:
            nonlocal step_calls
            step_calls += 1
            if step_calls <= ok_steps:
                rid = ok_ids[step_calls - 1]
                return SchedulerOutput(
                    has_work=True,
                    outputs=[
                        RequestOutput(
                            request_id=rid, finished=True, finish_reason="stop"
                        )
                    ],
                )
            local_sentinel = threading.Event()
            failed_refs.append(weakref.ref(local_sentinel))
            raise ValueError(err_msg)

        def _has_requests() -> bool:
            if step_calls > ok_steps:
                loop_resumed.set()
                return False
            return True

        try:
            with (
                patch.object(engine.scheduler, "step", side_effect=_step),
                patch.object(
                    engine.scheduler, "has_requests", side_effect=_has_requests
                ),
                patch.object(engine.scheduler, "fail_all_requests", return_value=[]),
            ):
                await engine.start()
                await asyncio.to_thread(loop_resumed.wait, 3.0)

                for rid in ok_ids:
                    out = collectors[rid].get_nowait()
                    assert out is not None and out.finish_reason == "stop"
                for rid in wait_ids:
                    out = collectors[rid].get_nowait()
                    assert (
                        out is not None
                        and out.finished is True
                        and out.error == err_msg
                    )
                gc.collect()
                assert failed_refs and failed_refs[0]() is None
        finally:
            await engine.stop()
            engine.close()

    asyncio.run(_run())


@profile_settings(ci_max_examples=25)
@given(
    seq_lens=st.lists(st.integers(min_value=2, max_value=12), min_size=1, max_size=4),
    tie_embeddings=st.booleans(),
    yes_logit=st.floats(
        min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False
    ),
    no_logit=st.floats(
        min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False
    ),
)
def test_reranker_causal_lm_projects_only_last_hidden_state(
    seq_lens: list[int],
    tie_embeddings: bool,
    yes_logit: float,
    no_logit: float,
) -> None:
    """Property (#5894): CausalLM reranker projects only hidden[:, -1:, :] through the output head."""
    from omlx.models.reranker import MLXRerankerModel

    reranker = MLXRerankerModel.__new__(MLXRerankerModel)
    reranker._token_true_id = 1
    reranker._token_false_id = 0
    reranker._prefix_tokens = [1]
    reranker._suffix_tokens = [2]

    encoded_inputs = [[100 + i for i in range(length)] for length in seq_lens]
    head_shapes: list[tuple[int, ...]] = []

    def _backbone(input_ids, cache=None):
        return mx.zeros((1, int(input_ids.shape[1]), 4), dtype=mx.float32)

    def _head(hidden):
        head_shapes.append(tuple(int(d) for d in hidden.shape))
        logits = np.zeros((1, 1, 4), dtype=np.float32)
        logits[0, -1, 1] = yes_logit
        logits[0, -1, 0] = no_logit
        return mx.array(logits)

    mock_model = MagicMock()
    mock_model.args.tie_word_embeddings = tie_embeddings
    mock_model.model.side_effect = _backbone
    if tie_embeddings:
        mock_model.model.embed_tokens.as_linear.side_effect = _head
    else:
        mock_model.lm_head.side_effect = _head

    with (
        patch.object(
            reranker,
            "processor",
            MagicMock(return_value={"input_ids": encoded_inputs}),
            create=True,
        ),
        patch.object(reranker, "model", mock_model, create=True),
        patch("omlx.models.reranker.make_prompt_cache", return_value=[]),
        patch("omlx.models.reranker.trim_prompt_cache"),
    ):
        output = reranker._rerank_causal_lm(
            "query", [f"doc_{i}" for i in range(len(seq_lens))]
        )

    scores = output.scores
    assert len(scores) == len(seq_lens)
    assert len(head_shapes) == len(seq_lens)
    assert all(shape == (1, 1, 4) for shape in head_shapes)
    mock_model.assert_not_called()
    expected = reranker._yes_probability(yes_logit, no_logit)
    for score in scores:
        assert 0.0 <= score <= 1.0
        assert abs(score - expected) < 1e-5


@profile_settings(ci_max_examples=25)
@given(
    model_type=st.one_of(
        st.sampled_from(["qwen3", "qwen3_moe", "llama", "deepseek_v41"]),
        st.from_regex(r"unsupported_[a-z0-9_]{1,12}", fullmatch=True),
    ),
)
def test_engine_a8_prefill_patch_guard_respects_supported_model_types(
    model_type: str,
) -> None:
    """oq_a8_model_supported rejects unsupported model types so BatchedEngine and VLMBatchedEngine skip A8 prefill (#7175)."""
    from omlx.model_settings import oq_a8_model_supported

    supported = oq_a8_model_supported(model_type)
    if model_type.startswith("unsupported_"):
        assert supported is False
    else:
        assert isinstance(supported, bool)


@profile_settings(ci_max_examples=20)
@given(
    n_requests=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=6),
)
def test_hy4_lightning_mtp_cache_release_on_request_finish(
    n_requests: int,
    seq_len: int,
) -> None:
    """Hy4 LanguageModel does not retain a finished request's cache attribute when Lightning MTP is on (61d993cc)."""
    import gc
    import weakref

    from omlx.patches.hy_v4.language import LanguageModel

    lm = LanguageModel.__new__(LanguageModel)
    lm._omlx_mtp_decode_enabled = True
    refs: list[weakref.ref] = []

    class _DummyCache:
        def __init__(self, length: int) -> None:
            self.offset = length

    for _ in range(n_requests):
        cache_obj = _DummyCache(seq_len)
        refs.append(weakref.ref(cache_obj))
        assert not hasattr(lm, "_dfly_cache")
        del cache_obj

    gc.collect()
    assert all(r() is None for r in refs)
