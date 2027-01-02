# SPDX-License-Identifier: Apache-2.0
"""Regression tests for safe admin-triggered model unload."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from omlx import server
from omlx.admin import routes as admin_routes
from omlx.engine_core import _raise_request_output_error
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import RequestAbortedError
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.request import RequestOutput

UNLOAD_ABORT_MESSAGE = "Request aborted because model 'model-a' is being unloaded"


def _unload_abort_error() -> Exception:
    output = RequestOutput(
        request_id="req-1",
        finished=True,
        finish_reason="error",
        error=UNLOAD_ABORT_MESSAGE,
        error_code="model_unloading",
    )
    try:
        _raise_request_output_error(output)
    except Exception as e:
        return e
    raise AssertionError("error output did not raise")


@pytest.mark.asyncio
async def test_active_model_unload_returns_accepted_until_quiescent():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = False
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock(return_value=False)

    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        response = await admin_routes.unload_model("model-a", is_admin=True)

    assert response.status_code == 202
    assert json.loads(response.body) == {
        "status": "unloading",
        "model_id": "model-a",
        "message": "Aborting active requests before unloading model-a",
    }
    pool.request_unload.assert_awaited_once_with(
        "model-a", reason="manual admin unload"
    )


@pytest.mark.asyncio
async def test_idle_model_unload_returns_completed():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = False
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock(return_value=True)

    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        response = await admin_routes.unload_model("model-a", is_admin=True)

    assert response == {
        "status": "ok",
        "model_id": "model-a",
        "message": "Unloaded model-a",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["manual admin unload", "manual unload"])
async def test_lease_rejected_during_manual_unload_uses_unload_error(reason):
    pool = MagicMock()
    pool.get_abort_requested_reason.return_value = reason
    lease = server._LLMEngineLease(model_id="model-a")

    with (
        patch.object(server._server_state, "engine_pool", pool),
        pytest.raises(HTTPException) as exc_info,
    ):
        await server._raise_if_llm_lease_abort_requested(lease)

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == (
        "Request aborted because this model is being unloaded."
    )


@pytest.mark.asyncio
async def test_public_unload_of_active_model_aborts_requests_first():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = False
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock(return_value=False)

    with patch.object(server._server_state, "engine_pool", pool):
        response = await server.unload_model("model-a", _=True)

    assert response.status_code == 202
    assert json.loads(response.body) == {
        "status": "unloading",
        "model_id": "model-a",
        "message": "Aborting active requests before unloading model-a",
    }
    pool.request_unload.assert_awaited_once_with("model-a", reason="manual unload")
    pool._unload_engine.assert_not_called()


@pytest.mark.asyncio
async def test_public_unload_rejects_a_model_that_is_still_loading():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = True
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock()

    with (
        patch.object(server._server_state, "engine_pool", pool),
        pytest.raises(HTTPException) as exc_info,
    ):
        await server.unload_model("model-a", _=True)

    assert exc_info.value.status_code == 409
    pool.request_unload.assert_not_awaited()


def test_public_load_and_unload_accept_an_alias(tmp_path):
    state = server.ServerState()
    state.settings_manager = ModelSettingsManager(tmp_path)
    state.settings_manager.set_settings("model-a", ModelSettings(model_alias="org/a"))
    state.engine_pool = EnginePool()
    state.engine_pool._entries["model-a"] = EngineEntry(
        "model-a", "/models/model-a", "llm", "batched", 1024, engine=MagicMock()
    )
    state.engine_pool.request_unload = AsyncMock(return_value=True)

    with patch.object(server, "_server_state", state):
        client = TestClient(server.app)
        loaded = client.post("/v1/models/org/a/load")
        unloaded = client.post("/v1/models/org/a/unload")
        unknown = client.post("/v1/models/other/model-a/unload")

    assert loaded.json()["model_id"] == "model-a"
    assert unloaded.json() == {"status": "ok", "model_id": "model-a"}
    assert unknown.status_code == 404


def test_unload_abort_of_scheduled_request_returns_409():
    app = FastAPI()
    app.add_exception_handler(RequestAbortedError, server.request_aborted_handler)

    @app.post("/v1/chat/completions")
    async def chat():
        raise _unload_abort_error()

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions")

    assert response.status_code == 409
    assert response.json()["error"]["message"] == UNLOAD_ABORT_MESSAGE


@pytest.mark.asyncio
async def test_unload_abort_after_json_keepalive_started_keeps_409_body():
    result = asyncio.get_running_loop().create_future()
    stream = server._with_json_keepalive(None, result)
    assert await anext(stream) == " "
    result.set_exception(_unload_abort_error())

    chunks = [chunk async for chunk in stream]
    assert json.loads("".join(chunks)) == {
        "error": {
            "message": UNLOAD_ABORT_MESSAGE,
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }


@pytest.mark.asyncio
async def test_unload_abort_after_json_keepalive_on_messages_includes_anthropic_wrapper():
    req = MagicMock()
    req.url.path = "/v1/messages"
    req.is_disconnected = AsyncMock(return_value=False)

    result = asyncio.get_running_loop().create_future()
    stream = server._with_json_keepalive(req, result)
    assert await anext(stream) == " "
    result.set_exception(_unload_abort_error())

    chunks = [chunk async for chunk in stream]
    assert json.loads("".join(chunks)) == {
        "type": "error",
        "error": {
            "type": "api_error",
            "message": UNLOAD_ABORT_MESSAGE,
        },
    }


def test_unload_abort_on_messages_returns_409_api_error_without_openai_keys():
    app = FastAPI()
    app.add_exception_handler(RequestAbortedError, server.request_aborted_handler)

    @app.post("/v1/messages")
    async def messages():
        raise _unload_abort_error()

    with TestClient(app) as client:
        response = client.post("/v1/messages")

    assert response.status_code == 409
    assert response.json() == {
        "type": "error",
        "error": {
            "type": "api_error",
            "message": UNLOAD_ABORT_MESSAGE,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("found", [True, False])
async def test_admin_abort_stops_one_request_or_returns_404(found):
    entry = MagicMock()
    entry.engine.abort_request = AsyncMock(return_value=found)
    pool = MagicMock()
    pool.get_entry.return_value = entry

    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        if found:
            response = await admin_routes.abort_model_request(
                "model-a", "req-1", is_admin=True
            )
            assert response["status"] == "ok"
        else:
            with pytest.raises(HTTPException) as exc_info:
                await admin_routes.abort_model_request(
                    "model-a", "req-1", is_admin=True
                )
            assert exc_info.value.status_code == 404

    entry.engine.abort_request.assert_awaited_once_with(
        "req-1",
        reason="Request stopped by the server admin",
        error_code="admin_abort",
    )
    pool.request_unload.assert_not_called()


@pytest.mark.asyncio
async def test_unload_all_models_partitions_unloaded_queued_and_skipped():
    from omlx.exceptions import ModelLoadingError

    idle_entry = MagicMock(engine=object(), is_loading=False)
    busy_entry = MagicMock(engine=object(), is_loading=False)
    loading_entry = MagicMock(engine=None, is_loading=True)
    race_entry = MagicMock(engine=object(), is_loading=False)
    unloaded_entry = MagicMock(engine=None, is_loading=False)

    entries = {
        "a-idle": idle_entry,
        "b-busy": busy_entry,
        "c-loading": loading_entry,
        "d-race": race_entry,
        "e-unloaded": unloaded_entry,
    }
    pool = MagicMock()
    pool._entries = entries
    pool.get_entry.side_effect = entries.get

    async def _request_unload(model_id, *, reason=""):
        if model_id == "a-idle":
            return True
        if model_id == "b-busy":
            return False
        if model_id == "d-race":
            raise ModelLoadingError(model_id)
        raise AssertionError(f"Unexpected unload for {model_id}")

    pool.request_unload = AsyncMock(side_effect=_request_unload)

    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        res = await admin_routes.unload_all_models(is_admin=True)

    assert res["status"] == "ok"
    assert res["unloaded"] == ["a-idle"]
    assert res["queued"] == ["b-busy"]
    assert res["skipped"] == ["c-loading", "d-race"]


@pytest.mark.asyncio
async def test_unload_all_models_when_none_loaded():
    pool = MagicMock()
    pool._entries = {"unloaded": MagicMock(engine=None, is_loading=False)}
    pool.get_entry.side_effect = pool._entries.get
    pool.request_unload = AsyncMock()

    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        res = await admin_routes.unload_all_models(is_admin=True)

    assert res == {
        "status": "ok",
        "unloaded": [],
        "queued": [],
        "skipped": [],
        "message": "No models currently loaded.",
    }
    pool.request_unload.assert_not_awaited()


def test_admin_load_unload_path_ids_aliases_and_unload_all(tmp_path):
    pool = EnginePool()
    entry = EngineEntry(
        model_id="chat-a",
        model_path="/models/chat-a",
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
    )
    pool._entries["chat-a"] = entry

    captured_runtime_settings: list[ModelSettings | None] = []

    async def _get_engine(model_id: str, runtime_settings=None):
        assert model_id == "chat-a"
        captured_runtime_settings.append(runtime_settings)
        entry.engine = object()
        return entry.engine

    async def _request_unload(model_id: str, *, reason: str = ""):
        assert model_id == "chat-a"
        entry.engine = None
        return True

    pool.get_engine = AsyncMock(side_effect=_get_engine)
    pool.request_unload = AsyncMock(side_effect=_request_unload)

    settings_manager = ModelSettingsManager(base_path=tmp_path)
    settings_manager.set_settings(
        "chat-a",
        ModelSettings(model_alias="org/a", max_context_window=32768, ttl_seconds=600),
    )

    test_app = FastAPI()
    test_app.include_router(admin_routes.router)
    test_app.dependency_overrides[admin_routes.require_admin] = lambda: True

    with (
        patch.object(admin_routes, "_get_engine_pool", return_value=pool),
        patch.object(
            admin_routes, "_get_settings_manager", return_value=settings_manager
        ),
        TestClient(test_app) as client,
    ):
        for identifier in ("org/a", "org%2Fa", "omlx/chat-a"):
            load_resp = client.post(
                f"/admin/api/models/{identifier}/load",
                json={"ttl_seconds": 120},
            )
            assert load_resp.status_code == 200, identifier
            assert load_resp.json() == {
                "status": "ok",
                "model_id": "chat-a",
                "message": "Loaded chat-a",
            }
            rs = captured_runtime_settings[-1]
            assert rs is not None
            assert rs.max_context_window == 32768
            assert rs.ttl_seconds == 120

            unload_resp = client.post(f"/admin/api/models/{identifier}/unload")
            assert unload_resp.status_code == 200, identifier
            assert unload_resp.json() == {
                "status": "ok",
                "model_id": "chat-a",
                "message": "Unloaded chat-a",
            }

        missing_load = client.post("/admin/api/models/org/missing/load")
        missing_unload = client.post("/admin/api/models/org/missing/unload")
        assert missing_load.status_code == 404
        assert missing_load.json()["detail"] == "Model not found: org/missing"
        assert missing_unload.status_code == 404
        assert missing_unload.json()["detail"] == "Model not found: org/missing"

        # Verify POST /admin/api/models/unload-all still matches unload_all_models.
        entry.engine = object()
        unload_all_resp = client.post("/admin/api/models/unload-all")
        assert unload_all_resp.status_code == 200
        assert unload_all_resp.json()["unloaded"] == ["chat-a"]
