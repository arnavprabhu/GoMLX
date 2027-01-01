# SPDX-License-Identifier: Apache-2.0
"""Status codes returned by POST /api/models/{model_id}/load.

Loading a model used to report every failure as 500, discarding the
actionable ``EnginePoolError`` subclasses that say whether the model cannot
fit, is busy, or disappeared.
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

import omlx.admin.routes as admin_routes
import omlx.server  # noqa: F401 — ensure server module is imported first
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import (
    EnginePoolError,
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
    ModelUnavailableError,
)


class _Pool:
    def __init__(self, error):
        self._error = error

    def get_entry(self, model_id):
        entry = type("E", (), {})()
        entry.engine = None
        entry.is_loading = False
        return entry

    async def get_engine(self, model_id):
        raise self._error


def _load(pool):
    originals = admin_routes._get_engine_pool
    admin_routes._get_engine_pool = lambda: pool
    try:
        return asyncio.run(admin_routes.load_model("m", is_admin=True))
    finally:
        admin_routes._get_engine_pool = originals


@pytest.mark.parametrize(
    "error, expected",
    [
        (ModelNotFoundError("m", ["a"]), 404),
        # "Cannot fit" is 507 on both load and inference (server.py maps
        # ModelTooLargeError the same way).
        (ModelTooLargeError("m", 100 << 30, 50 << 30, binding="final"), 507),
        (InsufficientMemoryError(100 << 30, 50 << 30, "need 100, have 50"), 507),
        (ModelUnavailableError("m"), 409),
        (ModelLoadingError("m"), 409),
        (ModelBusyError("m", "unload"), 409),
        # Anything else from the pool is still a server-side fault.
        (EnginePoolError("boom"), 500),
        (RuntimeError("VLM load failed"), 500),
    ],
)
def test_load_error_maps_to_status(error, expected):
    """Each EnginePoolError keeps its own status instead of a blanket 500."""
    with pytest.raises(HTTPException) as excinfo:
        _load(_Pool(error))
    assert excinfo.value.status_code == expected
    # The message carries the actionable detail; it must survive the mapping.
    assert str(excinfo.value.detail) == str(error)


def _pool_with_pending_unload():
    pool = EnginePool()
    pool._entries["m"] = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="embedding",
        engine_type="embedding",
        estimated_size=1024,
        engine=MagicMock(),
        pending_unload_reason="manual admin unload",
    )
    return pool


@pytest.mark.parametrize("route", ["admin", "public"])
def test_load_is_refused_while_unload_is_pending(route):
    pool = _pool_with_pending_unload()

    with pytest.raises(HTTPException) as excinfo:
        if route == "admin":
            with patch.object(admin_routes, "_get_engine_pool", lambda: pool):
                asyncio.run(admin_routes.load_model("m", is_admin=True))
        else:
            with patch.object(omlx.server._server_state, "engine_pool", pool):
                asyncio.run(omlx.server.load_model_public("m", _=True))

    assert excinfo.value.status_code == 409
    assert excinfo.value.detail == (
        "Model 'm' is busy; cannot start work while unload is pending until "
        "active requests finish or are aborted"
    )


def test_load_empty_body_returns_already_loaded():
    pool = EnginePool()
    pool._entries["m"] = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=MagicMock(),
    )
    with patch.object(admin_routes, "_get_engine_pool", lambda: pool):
        res = asyncio.run(admin_routes.load_model("m", is_admin=True))
    assert res == {"status": "ok", "model_id": "m", "message": "Already loaded: m"}


@pytest.mark.parametrize(
    "payload",
    [
        {"max_context_window": 0},
        {"max_context_window": -1024},
        {"ttl_seconds": -1},
        {"turboquant_kv_bits": 5},
        {"turboquant_kv_bits": 1},
    ],
)
def test_load_overrides_validation_errors(payload):
    pool = EnginePool()
    pool._entries["m"] = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
    )
    req = admin_routes.LoadModelRequest(**payload)
    with (
        patch.object(admin_routes, "_get_engine_pool", lambda: pool),
        patch.object(admin_routes, "_get_settings_manager", lambda: None),
        pytest.raises(HTTPException) as excinfo,
    ):
        asyncio.run(admin_routes.load_model("m", request=req, is_admin=True))
    assert excinfo.value.status_code == 400


def test_load_overrides_are_ephemeral_and_reload_loaded_engine():
    from omlx.model_settings import ModelSettings

    saved = ModelSettings(
        max_context_window=32768,
        ttl_seconds=600,
        turboquant_kv_enabled=False,
        turboquant_kv_bits=8,
        is_pinned=False,
    )
    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = saved

    captured = {}

    class _ReloadPool:
        def __init__(self):
            self.entry = EngineEntry(
                model_id="m",
                model_path="/models/m",
                model_type="llm",
                engine_type="batched",
                estimated_size=1024,
                engine=MagicMock(),
            )

        def get_entry(self, model_id):
            return self.entry if model_id == "m" else None

        async def get_engine(self, model_id, runtime_settings=None):
            captured["model_id"] = model_id
            captured["runtime_settings"] = runtime_settings
            self.entry.engine = MagicMock()
            return self.entry.engine

    pool = _ReloadPool()
    req = admin_routes.LoadModelRequest(
        max_context_window=8192,
        ttl_seconds=300,
        turboquant_kv_bits=4,
        is_pinned=True,
    )
    with (
        patch.object(admin_routes, "_get_engine_pool", lambda: pool),
        patch.object(admin_routes, "_get_settings_manager", lambda: settings_mgr),
    ):
        res = asyncio.run(admin_routes.load_model("m", request=req, is_admin=True))

    assert res["status"] == "ok"
    rs = captured["runtime_settings"]
    assert isinstance(rs, ModelSettings)
    assert rs.max_context_window == 8192
    assert rs.ttl_seconds == 300
    assert rs.turboquant_kv_enabled is True
    assert rs.turboquant_kv_bits == 4
    assert rs.is_pinned is True

    # Persisted settings were never mutated or saved.
    assert saved.max_context_window == 32768
    assert saved.ttl_seconds == 600
    assert saved.turboquant_kv_enabled is False
    assert saved.is_pinned is False
    settings_mgr.set_settings.assert_not_called()

    # Entry tracks transient overrides without mutating persisted entry.is_pinned.
    assert pool.entry.is_pinned is False
    assert pool.entry.runtime_pin_override is True
    assert pool.entry.effective_is_pinned is True
    assert pool.entry.runtime_ttl_seconds == 300
    assert pool.entry.runtime_max_context_window == 8192


@pytest.mark.asyncio
async def test_transient_ttl_and_pin_honored_and_cleared_on_unload():
    import time
    from unittest.mock import AsyncMock

    from omlx.model_settings import ModelSettings

    pool = EnginePool()
    engine = MagicMock()
    engine.has_active_requests.return_value = False
    engine.stop = AsyncMock()
    entry = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=engine,
        last_access=time.time() - 120.0,
        is_pinned=False,
        runtime_ttl_seconds=60,
        runtime_pin_override=True,
        runtime_max_context_window=8192,
    )
    pool._entries["m"] = entry

    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = ModelSettings(ttl_seconds=3600)

    # Pinned transiently -> check_ttl_expirations skips it even though idle > 60s.
    expired = await pool.check_ttl_expirations(settings_mgr)
    assert expired == []
    assert entry.engine is engine
    assert pool.get_status()["models"][0]["pinned"] is True

    # Unpin transiently -> check_ttl_expirations honors runtime_ttl_seconds=60 (not saved 3600s).
    entry.runtime_pin_override = False
    assert pool.get_status()["models"][0]["pinned"] is False
    with (
        patch.object(pool, "_unload_engine", wraps=pool._unload_engine),
        patch("omlx.engine_pool.mx.synchronize", lambda: None),
        patch("omlx.engine_pool.mx.clear_cache", lambda: None),
        patch("omlx.engine_pool.mx.get_active_memory", lambda: 0),
        patch("omlx.engine_pool.get_phys_footprint", lambda: 0),
    ):
        expired = await pool.check_ttl_expirations(settings_mgr)
    assert expired == ["m"]
    assert entry.engine is None
    assert entry.runtime_ttl_seconds is None
    assert entry.runtime_pin_override is None
    assert entry.runtime_max_context_window is None
    assert entry.effective_is_pinned is False


@pytest.mark.asyncio
async def test_get_activity_honors_transient_ttl_and_pin():
    import time

    from omlx.model_settings import ModelSettings

    pool = EnginePool()
    engine = MagicMock(spec=["has_active_requests"])
    engine.has_active_requests.return_value = False
    entry = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=engine,
        last_access=time.time() - 50.0,
        is_pinned=False,
        runtime_ttl_seconds=300,
        runtime_pin_override=True,
    )
    pool._entries["m"] = entry

    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = ModelSettings(ttl_seconds=3600)

    with (
        patch.object(admin_routes, "_get_engine_pool", lambda: pool),
        patch.object(admin_routes, "_get_settings_manager", lambda: settings_mgr),
        patch.object(admin_routes, "_get_global_settings", lambda: None),
    ):
        payload = await admin_routes.get_server_activity(is_admin=True)

    models = payload["active_models"]["models"]
    assert len(models) == 1
    assert models[0]["pinned"] is True
    # Effective TTL is 300s (not saved 3600s), minus ~50s idle -> ~250s.
    assert 240.0 <= models[0]["ttl_remaining_seconds"] <= 260.0


@pytest.mark.asyncio
async def test_request_residency_positive_forever_and_fallback_precedence():
    import time
    from unittest.mock import AsyncMock

    from omlx.model_settings import ModelSettings

    pool = EnginePool()
    engine = MagicMock()
    engine.has_active_requests.return_value = False
    engine.stop = AsyncMock()
    entry = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=engine,
        last_access=time.time() - 500.0,
        is_pinned=False,
    )
    pool._entries["m"] = entry

    saved = ModelSettings(ttl_seconds=60)
    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = saved

    # keep_alive=-1 prevents idle TTL expiry without pinning or mutating saved settings.
    await pool.apply_request_residency("m", -1)
    assert entry.runtime_ttl_never_expire is True
    assert entry.runtime_ttl_seconds is None
    assert entry.is_pinned is False
    assert entry.effective_is_pinned is False
    assert saved.ttl_seconds == 60
    settings_mgr.set_settings.assert_not_called()

    expired = await pool.check_ttl_expirations(
        settings_mgr, global_idle_timeout_seconds=10
    )
    assert expired == []
    assert entry.engine is engine

    with (
        patch.object(admin_routes, "_get_engine_pool", lambda: pool),
        patch.object(admin_routes, "_get_settings_manager", lambda: settings_mgr),
        patch.object(admin_routes, "_get_global_settings", lambda: None),
    ):
        activity = await admin_routes.get_server_activity(is_admin=True)
    assert activity["active_models"]["models"][0]["ttl_remaining_seconds"] is None

    # A later positive TTL clears never-expire and sets runtime_ttl_seconds.
    await pool.apply_request_residency("m", 300)
    assert entry.runtime_ttl_never_expire is False
    assert entry.runtime_ttl_seconds == 300

    with (
        patch("omlx.engine_pool.mx.synchronize", lambda: None),
        patch("omlx.engine_pool.mx.clear_cache", lambda: None),
        patch("omlx.engine_pool.mx.get_active_memory", lambda: 0),
        patch("omlx.engine_pool.get_phys_footprint", lambda: 0),
    ):
        expired = await pool.check_ttl_expirations(settings_mgr)
    assert expired == ["m"]
    assert entry.engine is None
    assert entry.runtime_ttl_seconds is None
    assert entry.runtime_ttl_never_expire is False


@pytest.mark.asyncio
async def test_request_residency_zero_drains_concurrent_leases_and_respects_pin():
    import time
    from unittest.mock import AsyncMock

    pool = EnginePool()
    engine = MagicMock(spec=["has_active_requests", "stop"])
    engine.has_active_requests.return_value = False
    engine.stop = AsyncMock()
    entry = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=engine,
        last_access=time.time(),
        is_pinned=False,
        in_use=2,
    )
    pool._entries["m"] = entry

    # Two concurrent leases: keep_alive=0 marks pending unload without aborting.
    await pool.apply_request_residency("m", 0)
    assert entry.abort_requested is False
    assert entry.pending_unload_reason == pool._REQUEST_UNLOAD_REASON
    assert entry.engine is engine

    with (
        patch("omlx.engine_pool.mx.synchronize", lambda: None),
        patch("omlx.engine_pool.mx.clear_cache", lambda: None),
        patch("omlx.engine_pool.mx.get_active_memory", lambda: 0),
        patch("omlx.engine_pool.get_phys_footprint", lambda: 0),
    ):
        # First lease releases: second lease still holds in_use=1, so model stays loaded.
        await pool.release_engine("m")
        assert entry.in_use == 1
        assert entry.engine is engine
        assert entry.pending_unload_reason == pool._REQUEST_UNLOAD_REASON

        # Second lease releases: in_use drops to 0 and model unloads immediately.
        await pool.release_engine("m")
        assert entry.in_use == 0
        assert entry.engine is None
        assert entry.pending_unload_reason is None

    # Admin-pinned model must not be evicted by keep_alive=0.
    pinned_engine = MagicMock()
    pinned_engine.has_active_requests.return_value = False
    pinned_engine.stop = AsyncMock()
    pinned_entry = EngineEntry(
        model_id="pinned-m",
        model_path="/models/pinned-m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=pinned_engine,
        last_access=time.time(),
        is_pinned=True,
        in_use=1,
    )
    pool._entries["pinned-m"] = pinned_entry

    await pool.apply_request_residency("pinned-m", 0)
    assert pinned_entry.pending_unload_reason is None
    await pool.release_engine("pinned-m")
    assert pinned_entry.engine is pinned_engine


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "eviction_reason",
    ["memory pressure eviction", "hard memory pressure"],
)
@pytest.mark.parametrize("followup_residency", [300, -1])
async def test_request_residency_cannot_clobber_memory_pressure_eviction_or_orphan_abort(
    eviction_reason: str,
    followup_residency: int,
):
    """keep_alive=0 then keep_alive>0/-1 must not cancel eviction or orphan abort_requested."""
    import time
    from unittest.mock import AsyncMock

    from omlx.engine_pool import EngineEntry, EnginePool

    pool = EnginePool()
    engine = MagicMock(spec=["has_active_requests", "stop"])
    engine.has_active_requests.return_value = False
    engine.stop = AsyncMock()
    entry = EngineEntry(
        model_id="busy-evict",
        model_path="/models/busy-evict",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=engine,
        last_access=time.time(),
        is_pinned=False,
        in_use=1,
    )
    pool._entries["busy-evict"] = entry

    async with pool._lock:
        assert pool._mark_pending_unload_locked(
            "busy-evict",
            eviction_reason,
            abort_requested=True,
            allow_pinned=False,
        )

    await pool.apply_request_residency("busy-evict", 0)
    assert entry.pending_unload_reason == eviction_reason
    assert entry.abort_requested is True
    assert pool.get_abort_requested_reason("busy-evict") == eviction_reason

    await pool.apply_request_residency("busy-evict", followup_residency)
    assert entry.pending_unload_reason == eviction_reason
    assert entry.abort_requested is True
    assert pool.get_abort_requested_reason("busy-evict") == eviction_reason

    with (
        patch("omlx.engine_pool.mx.synchronize", lambda: None),
        patch("omlx.engine_pool.mx.clear_cache", lambda: None),
        patch("omlx.engine_pool.mx.get_active_memory", lambda: 0),
        patch("omlx.engine_pool.get_phys_footprint", lambda: 0),
    ):
        await pool.release_engine("busy-evict")

    assert entry.engine is None
    assert entry.pending_unload_reason is None
    assert entry.abort_requested is False
    assert pool.get_abort_requested_reason("busy-evict") is None


@pytest.mark.asyncio
async def test_request_residency_zero_preserves_manual_admin_unload_allow_pinned():
    """keep_alive=0 must not downgrade manual admin unload priority or allow_pinned=True."""
    import time
    from unittest.mock import AsyncMock

    from omlx.engine_pool import EngineEntry, EnginePool

    pool = EnginePool()
    engine = MagicMock(spec=["has_active_requests", "stop"])
    engine.has_active_requests.return_value = False
    engine.stop = AsyncMock()
    entry = EngineEntry(
        model_id="busy-admin",
        model_path="/models/busy-admin",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=engine,
        last_access=time.time(),
        is_pinned=False,
        in_use=1,
    )
    pool._entries["busy-admin"] = entry

    async with pool._lock:
        assert pool._mark_pending_unload_locked(
            "busy-admin",
            "manual admin unload",
            abort_requested=True,
            allow_pinned=True,
        )

    await pool.apply_request_residency("busy-admin", 0)
    assert entry.pending_unload_reason == "manual admin unload"
    assert entry.pending_unload_allow_pinned is True
    assert entry.abort_requested is True

    # Pinning before active lease drains must not block teardown.
    entry.is_pinned = True
    async with pool._lock:
        entry.in_use = 0
        assert pool._can_claim_pending_unload_locked("busy-admin") is True
        entry.in_use = 1

    with (
        patch("omlx.engine_pool.mx.synchronize", lambda: None),
        patch("omlx.engine_pool.mx.clear_cache", lambda: None),
        patch("omlx.engine_pool.mx.get_active_memory", lambda: 0),
        patch("omlx.engine_pool.get_phys_footprint", lambda: 0),
    ):
        await pool.release_engine("busy-admin")

    assert entry.engine is None
    assert entry.pending_unload_reason is None
    assert entry.pending_unload_allow_pinned is False
    assert entry.abort_requested is False


@pytest.mark.asyncio
async def test_enforcer_recovery_clears_only_eviction_and_preserves_keep_alive_zero():
    """Failed eviction recovery resets abort_requested and preserves lower-priority keep_alive=0."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.process_memory_enforcer import ProcessMemoryEnforcer

    pool = EnginePool()
    engine = MagicMock()
    engine.has_active_requests.return_value = False
    engine.abort_all_requests = AsyncMock(return_value=0)
    engine.stop = AsyncMock()
    entry = EngineEntry(
        model_id="victim-recover",
        model_path="/models/victim-recover",
        model_type="llm",
        engine_type="batched",
        estimated_size=4 * 1024**3,
        engine=engine,
        last_access=1.0,
        is_pinned=False,
        in_use=0,
    )
    pool._entries["victim-recover"] = entry
    pool._current_model_memory = entry.estimated_size

    async def _failing_unload(model_id: str) -> None:
        # Simulate concurrent keep_alive=0 arriving while eviction is in-flight.
        async with pool._lock:
            entry.in_use = 1
        await pool.apply_request_residency(model_id, 0)
        assert entry.pending_unload_reason == "memory pressure eviction"
        assert entry.abort_requested is True
        raise RuntimeError("simulated unload failure")

    pool._unload_engine = AsyncMock(side_effect=_failing_unload)

    ceiling = 10 * 1024**3
    enforcer = ProcessMemoryEnforcer(
        engine_pool=pool,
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
        get_active_memory=lambda: 12 * 1024**3,
        get_cache_memory=lambda: 0,
        clear_cache=lambda: None,
    )

    with (
        patch("omlx.process_memory_enforcer.mx", enforcer_mx),
        patch("omlx.process_memory_enforcer.get_phys_footprint", return_value=0),
        pytest.raises(RuntimeError, match="simulated unload failure"),
    ):
        await enforcer._check_and_enforce()

    # Eviction marker cleared and abort_requested reset, while keep_alive=0 remains active.
    assert entry.pending_unload_reason == pool._REQUEST_UNLOAD_REASON
    assert entry.abort_requested is False
    assert entry.pending_unload_allow_pinned is False
    assert pool.get_abort_requested_reason("victim-recover") is None

    # A subsequent positive keep_alive clears the remaining keep_alive=0 marker cleanly.
    await pool.apply_request_residency("victim-recover", 300)
    assert entry.pending_unload_reason is None
    assert entry.abort_requested is False
    assert entry.pending_unload_allow_pinned is False


def test_public_load_overrides_are_ephemeral_and_reload_loaded_engine():
    from omlx.model_settings import ModelSettings

    saved = ModelSettings(
        max_context_window=32768,
        ttl_seconds=600,
        turboquant_kv_enabled=False,
        turboquant_kv_bits=8,
        is_pinned=False,
    )
    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = saved

    captured: dict = {}

    class _ReloadPool:
        def __init__(self):
            self.entry = EngineEntry(
                model_id="m",
                model_path="/models/m",
                model_type="llm",
                engine_type="batched",
                estimated_size=1024,
                engine=MagicMock(),
            )

        def get_entry(self, model_id):
            return self.entry if model_id == "m" else None

        async def get_engine(self, model_id, runtime_settings=None):
            captured["model_id"] = model_id
            captured["runtime_settings"] = runtime_settings
            self.entry.engine = MagicMock()
            return self.entry.engine

    pool = _ReloadPool()
    req = admin_routes.LoadModelRequest(
        max_context_window=8192,
        ttl_seconds=300,
        turboquant_kv_bits=4,
        is_pinned=True,
    )
    with (
        patch.object(omlx.server._server_state, "engine_pool", pool),
        patch.object(omlx.server._server_state, "settings_manager", settings_mgr),
    ):
        res = asyncio.run(omlx.server.load_model_public("m", request=req, _=True))

    assert res == {"status": "ok", "model_id": "m", "message": "Loaded m"}
    rs = captured["runtime_settings"]
    assert isinstance(rs, ModelSettings)
    assert rs.max_context_window == 8192
    assert rs.ttl_seconds == 300
    assert rs.turboquant_kv_enabled is True
    assert rs.turboquant_kv_bits == 4
    assert rs.is_pinned is True

    # Persisted settings were never mutated or saved.
    assert saved.max_context_window == 32768
    assert saved.ttl_seconds == 600
    assert saved.turboquant_kv_enabled is False
    assert saved.is_pinned is False
    settings_mgr.set_settings.assert_not_called()

    # Entry tracks transient overrides without mutating persisted entry.is_pinned.
    assert pool.entry.is_pinned is False
    assert pool.entry.runtime_pin_override is True
    assert pool.entry.effective_is_pinned is True
    assert pool.entry.runtime_ttl_seconds == 300
    assert pool.entry.runtime_max_context_window == 8192


@pytest.mark.parametrize(
    "payload",
    [
        {"max_context_window": 0},
        {"max_context_window": -1024},
        {"ttl_seconds": -1},
        {"turboquant_kv_bits": 5},
        {"turboquant_kv_bits": 1},
    ],
)
def test_public_load_overrides_validation_errors(payload):
    pool = EnginePool()
    pool._entries["m"] = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
    )
    req = admin_routes.LoadModelRequest(**payload)
    with (
        patch.object(omlx.server._server_state, "engine_pool", pool),
        patch.object(omlx.server._server_state, "settings_manager", None),
        pytest.raises(HTTPException) as excinfo,
    ):
        asyncio.run(omlx.server.load_model_public("m", request=req, _=True))
    assert excinfo.value.status_code == 400


def test_public_load_returns_409_when_is_loading():
    pool = EnginePool()
    pool._entries["m"] = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        is_loading=True,
    )
    with (
        patch.object(omlx.server._server_state, "engine_pool", pool),
        pytest.raises(HTTPException) as excinfo,
    ):
        asyncio.run(omlx.server.load_model_public("m", _=True))
    assert excinfo.value.status_code == 409
    assert excinfo.value.detail == "Model is already loading: m"


def test_public_load_echo_load_config_with_overrides():
    from omlx.model_settings import ModelSettings

    saved = ModelSettings(
        max_context_window=32768,
        ttl_seconds=600,
        turboquant_kv_enabled=False,
        turboquant_kv_bits=8,
        is_pinned=False,
    )
    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = saved

    class _PoolWithLoad:
        def __init__(self):
            self.entry = EngineEntry(
                model_id="m",
                model_path="/models/m",
                model_type="llm",
                engine_type="batched",
                estimated_size=1024,
            )

        def get_entry(self, model_id):
            return self.entry if model_id == "m" else None

        async def get_engine(self, model_id, runtime_settings=None):
            self.entry.engine = MagicMock()
            return self.entry.engine

    pool = _PoolWithLoad()
    req = admin_routes.LoadModelRequest(
        max_context_window=8192,
        turboquant_kv_bits=4,
        is_pinned=True,
        echo_load_config=True,
    )
    with (
        patch.object(omlx.server._server_state, "engine_pool", pool),
        patch.object(omlx.server._server_state, "settings_manager", settings_mgr),
    ):
        res = asyncio.run(omlx.server.load_model_public("m", request=req, _=True))

    assert res == {
        "status": "ok",
        "model_id": "m",
        "message": "Loaded m",
        "load_config": {
            "max_context_window": 8192,
            "ttl_seconds": 600,
            "turboquant_kv_enabled": True,
            "turboquant_kv_bits": 4,
            "is_pinned": True,
        },
    }


@pytest.mark.parametrize("route", ["admin", "public"])
def test_load_echo_load_config_when_already_loaded(route):
    from omlx.model_settings import ModelSettings

    saved = ModelSettings(
        max_context_window=16384,
        ttl_seconds=900,
        turboquant_kv_enabled=False,
        is_pinned=False,
    )
    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = saved

    pool = EnginePool()
    pool._entries["m"] = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=MagicMock(),
        runtime_ttl_seconds=120,
        runtime_max_context_window=4096,
        runtime_pin_override=True,
    )
    req = admin_routes.LoadModelRequest(echo_load_config=True)

    if route == "admin":
        with (
            patch.object(admin_routes, "_get_engine_pool", lambda: pool),
            patch.object(admin_routes, "_get_settings_manager", lambda: settings_mgr),
        ):
            res = asyncio.run(admin_routes.load_model("m", request=req, is_admin=True))
    else:
        with (
            patch.object(omlx.server._server_state, "engine_pool", pool),
            patch.object(omlx.server._server_state, "settings_manager", settings_mgr),
        ):
            res = asyncio.run(omlx.server.load_model_public("m", request=req, _=True))

    assert res == {
        "status": "ok",
        "model_id": "m",
        "message": "Already loaded: m",
        "load_config": {
            "max_context_window": 4096,
            "ttl_seconds": 120,
            "turboquant_kv_enabled": False,
            "turboquant_kv_bits": None,
            "is_pinned": True,
        },
    }


def test_public_load_http_empty_body_and_json_overrides():
    from fastapi.testclient import TestClient

    from omlx.model_settings import ModelSettings

    saved = ModelSettings(
        max_context_window=32768,
        ttl_seconds=600,
        turboquant_kv_enabled=False,
        is_pinned=False,
    )
    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = saved
    settings_mgr.resolve_model_identifier.return_value = ("m", None)

    captured: list = []

    class _HttpPool:
        def __init__(self):
            self.entry = EngineEntry(
                model_id="m",
                model_path="/models/m",
                model_type="llm",
                engine_type="batched",
                estimated_size=1024,
            )

        def get_entry(self, model_id):
            return self.entry if model_id == "m" else None

        async def get_engine(self, model_id, runtime_settings=None):
            captured.append(runtime_settings)
            self.entry.engine = MagicMock()
            return self.entry.engine

    pool = _HttpPool()
    state = omlx.server.ServerState()
    state.engine_pool = pool
    state.settings_manager = settings_mgr

    with patch("omlx.server._server_state", state):
        client = TestClient(omlx.server.app, raise_server_exceptions=False)

        # Empty body load preserves exact 3-key response.
        resp_empty = client.post("/v1/models/m/load")
        assert resp_empty.status_code == 200
        assert resp_empty.json() == {
            "status": "ok",
            "model_id": "m",
            "message": "Loaded m",
        }
        assert captured == [None]

        # Empty body when already loaded preserves exact 3-key response.
        resp_already = client.post("/v1/models/m/load")
        assert resp_already.status_code == 200
        assert resp_already.json() == {
            "status": "ok",
            "model_id": "m",
            "message": "Already loaded: m",
        }

        # Valid overrides + echo_load_config=True reloads and echoes effective config.
        resp_override = client.post(
            "/v1/models/m/load",
            json={
                "max_context_window": 4096,
                "ttl_seconds": 180,
                "turboquant_kv_bits": 4,
                "is_pinned": True,
                "echo_load_config": True,
            },
        )
        assert resp_override.status_code == 200
        assert resp_override.json() == {
            "status": "ok",
            "model_id": "m",
            "message": "Loaded m",
            "load_config": {
                "max_context_window": 4096,
                "ttl_seconds": 180,
                "turboquant_kv_enabled": True,
                "turboquant_kv_bits": 4,
                "is_pinned": True,
            },
        }
        assert len(captured) == 2
        assert isinstance(captured[1], ModelSettings)
        assert captured[1].max_context_window == 4096

        # Invalid override returns 400.
        resp_invalid = client.post(
            "/v1/models/m/load",
            json={"max_context_window": 0},
        )
        assert resp_invalid.status_code == 400
