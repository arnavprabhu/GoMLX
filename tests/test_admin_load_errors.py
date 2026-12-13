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
