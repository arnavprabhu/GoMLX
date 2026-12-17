# SPDX-License-Identifier: Apache-2.0
"""Tests for GET /api/status endpoint."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from omlx.server import ServerState, app


@pytest.fixture
def client():
    return TestClient(app)


class TestStatusEndpoint:
    """Tests for /api/status lightweight status endpoint."""

    @pytest.fixture(autouse=True)
    def setup_server_state(self):
        """Set up a clean server state for each test."""
        state = ServerState()
        with patch("omlx.server._server_state", state):
            self._state = state
            yield

    def test_returns_ok_when_pool_is_none(self, client):
        """When engine pool is not initialized, return basic status."""
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["models_discovered"] == 0
        assert data["models_loaded"] == 0
        assert data["models_loading"] == 0
        assert data["loaded_models"] == []
        assert data["active_requests"] == 0
        assert data["waiting_requests"] == 0
        assert "version" in data
        assert "uptime_seconds" in data

    def test_returns_pool_info(self, client):
        """When engine pool exists, return model and memory stats."""
        pool = MagicMock(spec=[
            "model_count", "loaded_model_count", "get_loaded_model_ids",
            "current_model_memory", "_entries",
        ])
        pool.model_count = 5
        pool.loaded_model_count = 2
        pool.get_loaded_model_ids.return_value = ["model-a", "model-b"]
        pool.current_model_memory = 16 * 1024**3
        enforcer = MagicMock(spec=["get_final_ceiling"])
        enforcer.get_final_ceiling.return_value = 32 * 1024**3
        self._state.process_memory_enforcer = enforcer

        entry_a = MagicMock(spec=["is_loading", "engine"])
        entry_a.is_loading = False
        entry_a.engine = None
        entry_b = MagicMock(spec=["is_loading", "engine"])
        entry_b.is_loading = True
        entry_b.engine = None
        pool._entries = {"model-a": entry_a, "model-b": entry_b}

        self._state.engine_pool = pool

        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["models_discovered"] == 5
        assert data["models_loaded"] == 2
        assert data["models_loading"] == 1
        assert data["loaded_models"] == ["model-a", "model-b"]
        assert data["model_memory_used"] == 16 * 1024**3
        assert data["model_memory_max"] == 32 * 1024**3
        assert "GB" in data["model_memory_used_formatted"]
        assert "GB" in data["model_memory_max_formatted"]

    def test_status_ignores_memory_ceiling_error(self, client):
        """Memory telemetry failures should not break status polling."""
        pool = MagicMock(spec=[
            "model_count", "loaded_model_count", "get_loaded_model_ids",
            "current_model_memory", "_entries",
        ])
        pool.model_count = 1
        pool.loaded_model_count = 1
        pool.get_loaded_model_ids.return_value = ["model-a"]
        pool.current_model_memory = 16 * 1024**3
        pool._entries = {}
        enforcer = MagicMock(spec=["get_final_ceiling"])
        enforcer.get_final_ceiling.side_effect = RuntimeError(
            "host_statistics64 failed"
        )
        self._state.engine_pool = pool
        self._state.process_memory_enforcer = enforcer

        resp = client.get("/api/status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["model_memory_max"] is None
        assert data["model_memory_max_formatted"] == "unlimited"

    def test_health_ignores_memory_ceiling_error(self, client):
        """Health should stay healthy when optional memory telemetry fails."""
        pool = MagicMock(spec=[
            "model_count", "loaded_model_count", "current_model_memory",
        ])
        pool.model_count = 1
        pool.loaded_model_count = 1
        pool.current_model_memory = 16 * 1024**3
        enforcer = MagicMock(spec=["get_final_ceiling"])
        enforcer.get_final_ceiling.side_effect = RuntimeError(
            "host_statistics64 failed"
        )
        self._state.engine_pool = pool
        self._state.process_memory_enforcer = enforcer

        resp = client.get("/health")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["engine_pool"]["final_ceiling"] == 0

    def test_aggregates_active_waiting_requests(self, client):
        """Active/waiting request counts are summed across loaded engines."""
        # Build a mock engine with scheduler
        scheduler = MagicMock(spec=["waiting"])
        scheduler.waiting = [1, 2]  # 2 waiting

        core = MagicMock(spec=["scheduler"])
        core.scheduler = scheduler

        async_core = MagicMock(spec=["engine"])
        async_core.engine = core

        engine = MagicMock(spec=["_engine", "active_request_count"])
        engine._engine = async_core
        engine.active_request_count.return_value = 3

        entry = MagicMock(spec=["is_loading", "engine"])
        entry.is_loading = False
        entry.engine = engine

        pool = MagicMock(spec=[
            "model_count", "loaded_model_count", "get_loaded_model_ids",
            "current_model_memory", "_entries",
        ])
        pool.model_count = 1
        pool.loaded_model_count = 1
        pool.get_loaded_model_ids.return_value = ["model-a"]
        pool.current_model_memory = 0
        pool._entries = {"model-a": entry}

        self._state.engine_pool = pool

        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["active_requests"] == 3
        assert data["waiting_requests"] == 2

    def test_counts_splash_engine_without_async_core(self, client):
        """Splash engines report their own count; they have no _engine (#5296)."""
        engine = MagicMock(spec=["active_request_count", "has_active_requests"])
        engine.has_active_requests.return_value = True
        engine.active_request_count.return_value = 2

        entry = MagicMock(spec=["is_loading", "engine"])
        entry.is_loading = False
        entry.engine = engine

        pool = MagicMock(spec=[
            "model_count", "loaded_model_count", "get_loaded_model_ids",
            "current_model_memory", "_entries",
        ])
        pool.model_count = 1
        pool.loaded_model_count = 1
        pool.get_loaded_model_ids.return_value = ["splash-model"]
        pool.current_model_memory = 0
        pool._entries = {"splash-model": entry}

        self._state.engine_pool = pool

        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["active_requests"] == 2
        assert data["waiting_requests"] == 0

    def test_requires_auth_when_api_key_set(self, client):
        """The endpoint should require an API key when one is configured."""
        self._state.api_key = "test-secret-key"
        resp = client.get("/api/status")
        assert resp.status_code == 401

        resp = client.get(
            "/api/status",
            headers={"Authorization": "Bearer test-secret-key"},
        )
        assert resp.status_code == 200

    def test_serving_metrics_included(self, client):
        """Check that serving metrics from ServerMetrics are present."""
        resp = client.get("/api/status")
        data = resp.json()
        expected_keys = [
            "total_requests", "total_prompt_tokens", "total_completion_tokens",
            "total_cached_tokens", "cache_efficiency",
            "avg_prefill_tps", "avg_generation_tps",
        ]
        for key in expected_keys:
            assert key in data, f"Missing key: {key}"

    def test_unlimited_memory_max(self, client):
        """When no enforcer is present, formatted shows 'unlimited'."""
        pool = MagicMock(spec=[
            "model_count", "loaded_model_count", "get_loaded_model_ids",
            "current_model_memory", "_entries",
        ])
        pool.model_count = 0
        pool.loaded_model_count = 0
        pool.get_loaded_model_ids.return_value = []
        pool.current_model_memory = 0
        pool._entries = {}
        self._state.process_memory_enforcer = None

        self._state.engine_pool = pool

        resp = client.get("/api/status")
        data = resp.json()
        assert data["model_memory_max"] is None
        assert data["model_memory_max_formatted"] == "unlimited"


class TestStatusCustomKernels:
    """/api/status reports native custom kernel availability.

    Diagnosability for silently-degraded source installs: without the
    native extensions the affected model families fall back to much slower
    generic paths (issue #2137), and this block makes that detectable by
    external polling instead of only a log line.
    """

    @pytest.fixture(autouse=True)
    def setup_server_state(self):
        state = ServerState()
        with patch("omlx.server._server_state", state):
            yield

    def test_custom_kernels_block_lists_every_package(self, client):
        from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES

        resp = client.get("/api/status")
        assert resp.status_code == 200
        kernels = resp.json()["custom_kernels"]
        assert set(kernels) == set(NATIVE_KERNEL_PACKAGES)
        for report in kernels.values():
            assert set(report) == {"available", "import_error"}
            assert isinstance(report["available"], bool)
            assert report["import_error"] is None or isinstance(
                report["import_error"], str
            )

    def test_available_packages_report_no_import_error(self, client):
        resp = client.get("/api/status")
        for name, report in resp.json()["custom_kernels"].items():
            if report["available"]:
                assert report["import_error"] is None, name
            else:
                assert report["import_error"], name

    def test_native_kernel_status_never_raises_on_broken_package(self):
        from omlx import custom_kernels

        real_import = custom_kernels.importlib.import_module

        def broken_import(name, *args, **kwargs):
            if name.endswith(".fast"):
                raise RuntimeError("simulated native import explosion")
            return real_import(name, *args, **kwargs)

        with patch.object(
            custom_kernels.importlib, "import_module", side_effect=broken_import
        ):
            status = custom_kernels.native_kernel_status()
        for name, report in status.items():
            assert report["available"] is False, name
            assert "simulated native import explosion" in report["import_error"]

    def test_health_includes_custom_kernels_when_healthy_and_loading(self, client):
        from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES

        state = ServerState()
        with patch("omlx.server._server_state", state):
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "healthy"
            assert set(data["custom_kernels"]) == set(NATIVE_KERNEL_PACKAGES)

            state.pinned_preload_complete = False
            resp_loading = client.get("/health")
            assert resp_loading.status_code == 503
            loading_data = resp_loading.json()
            assert loading_data["status"] == "loading"
            assert set(loading_data["custom_kernels"]) == set(NATIVE_KERNEL_PACKAGES)

    def test_admin_stats_includes_custom_kernels(self, client):
        from omlx.admin import auth
        from omlx.admin import routes as admin_routes
        from omlx.custom_kernels import NATIVE_KERNEL_PACKAGES

        expected = {
            "status": "degraded",
            "all_available": False,
            "available_count": 1,
            "total_count": len(NATIVE_KERNEL_PACKAGES),
            "packages": {
                name: {
                    "available": name == "attention",
                    "import_error": None if name == "attention" else "missing",
                }
                for name in NATIVE_KERNEL_PACKAGES
            },
            "missing_packages": [n for n in NATIVE_KERNEL_PACKAGES if n != "attention"],
            "affected_model_families": ["GLM-5.2", "MiniMax M3", "Qwen3.5"],
            "install_method": "pip",
            "recovery_command": "OMLX_WITH_CUSTOM_KERNEL=1 pip install --no-build-isolation -e .",
            "recovery_steps": [],
        }
        with (
            patch.object(auth, "require_admin", return_value=True),
            patch("omlx.custom_kernels.native_kernel_health", return_value=expected),
            patch.object(admin_routes, "_get_global_settings", return_value=None),
            patch.object(admin_routes, "_build_active_models_data", return_value={"models": []}),
            patch.object(admin_routes, "_build_runtime_cache_observability", return_value={}),
            patch.object(admin_routes, "_get_engine_info", return_value={}),
        ):
            app.dependency_overrides[admin_routes.require_admin] = lambda: True
            try:
                resp = client.get("/admin/api/stats")
            finally:
                app.dependency_overrides.pop(admin_routes.require_admin, None)

        assert resp.status_code == 200
        assert resp.json()["custom_kernels"] == expected


class TestStatusReliabilityMetrics:
    """Integration tests for reliability counters exposed via GET /api/status."""

    @pytest.fixture(autouse=True)
    def setup_clean_metrics_and_state(self):
        from omlx.server_metrics import reset_server_metrics

        reset_server_metrics()
        state = ServerState()
        with patch("omlx.server._server_state", state):
            self._state = state
            yield
        reset_server_metrics()

    def test_status_exposes_reliability_section(self, client):
        resp = client.get("/api/status")
        assert resp.status_code == 200
        rel = resp.json()["reliability"]
        assert set(rel.keys()) == {
            "http_errors",
            "stream_aborts",
            "preflight_rejections",
            "tool_failures",
        }
        assert rel["http_errors"]["total"] == 0
        assert rel["stream_aborts"]["total"] == 0
        assert rel["preflight_rejections"]["total"] == 0
        assert rel["tool_failures"]["total"] == 0

    def test_all_exception_handlers_record_once_and_filter_admin_401(self, client):
        from fastapi import FastAPI, HTTPException
        from fastapi.exceptions import RequestValidationError
        from pydantic import BaseModel
        from starlette.exceptions import HTTPException as StarletteHTTPException

        import omlx.server as srv
        from omlx.engine.distributed import DistributedInferenceError
        from omlx.exceptions import (
            InvalidRequestError,
            PrefillMemoryExceededError,
            RequestAbortedError,
            SchedulerQueueFullError,
        )

        test_app = FastAPI()
        test_app.add_exception_handler(HTTPException, srv.http_exception_handler)
        test_app.add_exception_handler(
            StarletteHTTPException, srv.starlette_http_exception_handler
        )
        test_app.add_exception_handler(
            RequestValidationError, srv.validation_exception_handler
        )
        test_app.add_exception_handler(
            InvalidRequestError, srv.invalid_request_error_handler
        )
        test_app.add_exception_handler(
            RequestAbortedError, srv.request_aborted_handler
        )
        test_app.add_exception_handler(
            SchedulerQueueFullError, srv.scheduler_queue_full_handler
        )
        test_app.add_exception_handler(
            DistributedInferenceError, srv.distributed_unavailable_handler
        )
        test_app.add_exception_handler(
            PrefillMemoryExceededError, srv.prefill_memory_exceeded_handler
        )
        test_app.add_exception_handler(Exception, srv.unhandled_exception_handler)

        class _Body(BaseModel):
            prompt: str

        @test_app.get("/v1/chat/http-404")
        def _http_404():
            raise HTTPException(status_code=404, detail="missing")

        @test_app.get("/v1/completions/starlette-405")
        def _starlette_405():
            raise StarletteHTTPException(status_code=405, detail="method not allowed")

        @test_app.post("/v1/messages/validate")
        def _validate(_body: _Body):
            return {"ok": True}

        @test_app.get("/v1/responses/invalid")
        def _invalid():
            raise InvalidRequestError("bad field", field="input")

        @test_app.get("/v1/chat/aborted")
        def _aborted():
            raise RequestAbortedError("model unloaded")

        @test_app.get("/v1/chat/queue-full")
        def _queue_full():
            raise SchedulerQueueFullError(current_depth=10, max_depth=10)

        @test_app.get("/v1/messages/dist-down")
        def _dist_down():
            raise DistributedInferenceError("peer offline")

        @test_app.get("/v1/responses/prefill-oom")
        def _prefill_oom():
            raise PrefillMemoryExceededError(message="too large", request_id="r1")

        @test_app.get("/v1/completions/boom")
        def _boom():
            raise RuntimeError("unexpected crash")

        @test_app.get("/admin/api/stats")
        def _admin_expired():
            raise HTTPException(status_code=401, detail="session expired")

        @test_app.post("/admin/api/login")
        def _admin_login():
            raise HTTPException(status_code=401, detail="bad password")

        with TestClient(test_app, raise_server_exceptions=False) as tc:
            assert tc.get("/v1/chat/http-404").status_code == 404
            assert tc.get("/v1/completions/starlette-405").status_code == 405
            assert tc.post("/v1/messages/validate", json={}).status_code == 400
            assert tc.get("/v1/responses/invalid").status_code == 400
            assert tc.get("/v1/chat/aborted").status_code == 409
            assert tc.get("/v1/chat/queue-full").status_code == 503
            assert tc.get("/v1/messages/dist-down").status_code == 503
            assert tc.get("/v1/responses/prefill-oom").status_code == 400
            assert tc.get("/v1/completions/boom").status_code == 500
            assert tc.get("/admin/api/stats").status_code == 401
            assert tc.post("/admin/api/login").status_code == 401

        rel = client.get("/api/status").json()["reliability"]
        http_errors = rel["http_errors"]
        # 7 4xx (chat: 404+409, completions: 405, messages: 400, responses: 400+400, other: /admin/api/login 401)
        # /admin/api/stats 401 is filtered out.
        assert http_errors["4xx"] == 7
        # 3 5xx (chat: 503, messages: 503, completions: 500)
        assert http_errors["5xx"] == 3
        assert http_errors["total"] == 10
        assert http_errors["by_route"]["chat"] == {"4xx": 2, "5xx": 1}
        assert http_errors["by_route"]["completions"] == {"4xx": 1, "5xx": 1}
        assert http_errors["by_route"]["messages"] == {"4xx": 1, "5xx": 1}
        assert http_errors["by_route"]["responses"] == {"4xx": 2, "5xx": 0}
        assert http_errors["by_route"]["other"] == {"4xx": 1, "5xx": 0}

    @pytest.mark.asyncio
    async def test_sse_keepalive_and_disconnect_guard_record_stream_aborts(self, client):
        import asyncio

        import omlx.server as srv
        from omlx.exceptions import PrefillMemoryExceededError

        class _DisconnectedRequest:
            async def is_disconnected(self):
                return True

        async def _slow_gen():
            await asyncio.sleep(5)
            yield "data: never\n\n"

        async def _error_gen():
            raise RuntimeError("generator exploded")
            yield ""  # pragma: no cover

        async def _prefill_gen():
            raise PrefillMemoryExceededError(message="too large", request_id="r2")
            yield ""  # pragma: no cover

        # 1. Disconnect inside _with_sse_keepalive
        chunks = [
            c
            async for c in srv._with_sse_keepalive(
                _slow_gen(),
                interval=5.0,
                http_request=_DisconnectedRequest(),
                disconnect_poll=0.01,
                keepalive_chunk=None,
            )
        ]
        assert chunks == []

        # 2. Generic exception inside _with_sse_keepalive
        err_chunks = [
            c
            async for c in srv._with_sse_keepalive(
                _error_gen(),
                interval=5.0,
                keepalive_chunk=None,
            )
        ]
        assert any("server_error" in c for c in err_chunks)

        # 3. PrefillMemoryExceededError inside _with_sse_keepalive
        prefill_chunks = [
            c
            async for c in srv._with_sse_keepalive(
                _prefill_gen(),
                interval=5.0,
                keepalive_chunk=None,
            )
        ]
        assert any("prefill_memory_exceeded" in c for c in prefill_chunks)

        # 4. Disconnect inside _run_with_disconnect_guard
        async def _long_coro():
            await asyncio.sleep(5)
            return "done"

        result = await srv._run_with_disconnect_guard(
            _DisconnectedRequest(), _long_coro(), poll_interval=0.01
        )
        assert result is None

        aborts = client.get("/api/status").json()["reliability"]["stream_aborts"]
        assert aborts == {
            "total": 4,
            "client_disconnect": 2,
            "stream_error": 1,
            "prefill_rejected": 1,
            "by_route": {
                "chat": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 0,
                },
                "completions": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 0,
                },
                "messages": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 0,
                },
                "responses": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 0,
                },
                "other": {
                    "client_disconnect": 2,
                    "stream_error": 1,
                    "prefill_rejected": 1,
                },
            },
        }

    def test_scheduler_preflight_rejections_appear_in_status(self, client):
        from collections import deque
        from contextlib import nullcontext
        from types import SimpleNamespace

        from omlx.exceptions import PrefillMemoryExceededError
        from omlx.scheduler import Scheduler, _AdmissionEstimate, _PreflightRejection

        # 1. Synchronous preflight_or_raise -> hard_limit
        sched = SimpleNamespace(
            _prefill_memory_guard=True,
            _memory_hard_limit_bytes=1024,
            memory_monitor=object(),
            _admission_paused=False,
            _current_usage_bytes=lambda refresh_mlx_active=False: 512,
            _admission_estimate=lambda **kw: _AdmissionEstimate(
                kv_exact=1024,
                transient=512,
                floor_chunk=128,
                kv_len=128,
                estimated=2048,
            ),
            _cached_prefix_bytes=lambda cached: 0,
            _releasable_hot_cache_credit=lambda b: 0,
            _admission_limit_bytes=lambda: 1024,
            _format_rejection_message=lambda **kw: "exceeds hard limit",
        )
        with pytest.raises(PrefillMemoryExceededError):
            Scheduler.preflight_or_raise(sched, num_prompt_tokens=1000, request_id="r1")

        # 2. Synchronous preflight_or_raise while admission_paused -> admission_paused
        sched._admission_paused = True
        with pytest.raises(PrefillMemoryExceededError):
            Scheduler.preflight_or_raise(sched, num_prompt_tokens=1000, request_id="r2")

        # 3. _schedule_waiting preflight rejection -> hard_limit
        req = SimpleNamespace(
            request_id="r3",
            num_prompt_tokens=1000,
            prompt_token_ids=[1, 2, 3],
            remaining_tokens=None,
            prompt_cache=None,
            cached_tokens=0,
            vlm_inputs_embeds=None,
            sampling_params=None,
            specprefill_indices=None,
        )
        sched_wait = SimpleNamespace(
            waiting=deque([req]),
            running=[],
            requests={"r3": req},
            batch_generator=object(),
            _stream=None,
            _cache_freshness_waits={},
            _specprefill_active_request_id=None,
            _prefill_memory_guard=True,
            _memory_limit_bytes=0,
            _admission_paused=False,
            _store_cache_gate=None,
            _pending_async_removes=[],
            _is_harmony_model=False,
            _num_admitted_requests=lambda: 0,
            _effective_max_num_seqs=lambda: 4,
            _prefill_gate_open=lambda: True,
            _should_defer_for_cache_freshness=lambda r: False,
            _should_defer_for_ssd_prefetch=lambda r: False,
            _promote_past_ssd_prefetch=lambda: False,
            _ensure_batch_generator=lambda sp: None,
            _prepare_prefix_cache_for_request=lambda r: None,
            _detect_needs_think_prefix=lambda r: False,
            _build_sampler_and_processors=lambda sp, r: (None, []),
            _preflight_memory_check=lambda r: _PreflightRejection(
                message="too large", estimated_bytes=2048, limit_bytes=1024
            ),
            _release_paged_cache_for_request=lambda rid: None,
            _clear_request_admission_bookkeeping=lambda rid: None,
            _clear_memory_admission_blocker=lambda rid=None: None,
            _clear_store_cache_admission_blocker=lambda rid=None: None,
            _get_store_cache_gate=lambda: None,
        )
        # Exercise the _schedule_waiting rejection branch directly
        with patch("omlx.scheduler.mx.stream", nullcontext):
            scheduled, rejected = Scheduler._schedule_waiting(sched_wait)
        assert scheduled == []
        assert len(rejected) == 1
        assert rejected[0].finish_reason == "error"

        rejections = client.get("/api/status").json()["reliability"][
            "preflight_rejections"
        ]
        assert rejections == {
            "total": 3,
            "hard_limit": 2,
            "admission_paused": 1,
            "other": 0,
        }

    @pytest.mark.asyncio
    async def test_stream_generators_record_aborts_and_tool_failures(self, client):
        from types import SimpleNamespace

        import omlx.server as srv
        from omlx.api.openai_models import ChatCompletionRequest, CompletionRequest
        from omlx.api.responses_models import ResponsesRequest
        from omlx.exceptions import PrefillMemoryExceededError

        def _make_failing_engine(exc: Exception):
            async def _gen(*args, **kwargs):
                raise exc
                yield  # pragma: no cover

            return SimpleNamespace(
                tokenizer=None,
                stream_generate=_gen,
                stream_chat=_gen,
                get_model_type=lambda: None,
            )

        def _make_tool_failure_engine():
            async def _gen(*args, **kwargs):
                yield SimpleNamespace(
                    new_text="",
                    text="",
                    finished=True,
                    finish_reason="stop",
                    tool_calls=None,
                    thinking=None,
                    new_thinking=None,
                    prompt_tokens=10,
                    completion_tokens=5,
                    cached_tokens=0,
                    logprobs=None,
                    prefill_progress=None,
                )

            return SimpleNamespace(
                tokenizer=None,
                stream_generate=_gen,
                stream_chat=_gen,
                get_model_type=lambda: None,
            )

        # 1. Stream exceptions across all 4 streaming generators
        comp_req = CompletionRequest(model="test-model", prompt="hi", stream=True)
        _ = [
            c
            async for c in srv.stream_completion(
                _make_failing_engine(RuntimeError("comp fail")), "hi", comp_req
            )
        ]

        chat_req = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        _ = [
            c
            async for c in srv.stream_chat_completion(
                _make_failing_engine(
                    PrefillMemoryExceededError(message="oom", request_id="r1")
                ),
                [{"role": "user", "content": "hi"}],
                chat_req,
            )
        ]

        anth_req = srv.AnthropicMessagesRequest(
            model="test-model",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        _ = [
            c
            async for c in srv.stream_anthropic_messages(
                _make_failing_engine(RuntimeError("anth fail")),
                [{"role": "user", "content": "hi"}],
                anth_req,
            )
        ]

        resp_req = ResponsesRequest(model="test-model", input="hi", stream=True)
        _ = [
            c
            async for c in srv.stream_responses_api(
                _make_failing_engine(
                    PrefillMemoryExceededError(message="oom", request_id="r2")
                ),
                [{"role": "user", "content": "hi"}],
                resp_req,
                store_response=False,
            )
        ]

        # 2. Terminal tool_failure across chat, Anthropic Messages, and Responses streams
        fake_tool_failure = {
            "error": {"message": "malformed tool call", "code": "tool_parse_failed"}
        }
        fake_tools = [{"type": "function", "function": {"name": "search"}}]

        with patch.object(
            srv,
            "_resolve_stream_terminal_tool_calls",
            return_value=("", None, fake_tool_failure, (), None, ""),
        ):
            _ = [
                c
                async for c in srv.stream_chat_completion(
                    _make_tool_failure_engine(),
                    [{"role": "user", "content": "hi"}],
                    chat_req,
                    tools=fake_tools,
                )
            ]
            _ = [
                c
                async for c in srv.stream_anthropic_messages(
                    _make_tool_failure_engine(),
                    [{"role": "user", "content": "hi"}],
                    anth_req,
                    tools=fake_tools,
                )
            ]
            _ = [
                c
                async for c in srv.stream_responses_api(
                    _make_tool_failure_engine(),
                    [{"role": "user", "content": "hi"}],
                    resp_req,
                    store_response=False,
                    tools=fake_tools,
                )
            ]

        rel = client.get("/api/status").json()["reliability"]
        assert rel["stream_aborts"] == {
            "total": 4,
            "client_disconnect": 0,
            "stream_error": 2,
            "prefill_rejected": 2,
            "by_route": {
                "chat": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 1,
                },
                "completions": {
                    "client_disconnect": 0,
                    "stream_error": 1,
                    "prefill_rejected": 0,
                },
                "messages": {
                    "client_disconnect": 0,
                    "stream_error": 1,
                    "prefill_rejected": 0,
                },
                "responses": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 1,
                },
                "other": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 0,
                },
            },
        }
        assert rel["tool_failures"] == {
            "total": 3,
            "by_route": {
                "chat": 1,
                "completions": 0,
                "messages": 1,
                "responses": 1,
                "other": 0,
            },
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("path", "route"),
        [
            ("/v1/chat/completions", "chat"),
            ("/v1/completions", "completions"),
            ("/v1/messages", "messages"),
            ("/v1/responses", "responses"),
        ],
    )
    async def test_immediate_sse_aclose_records_once_by_route(
        self, client, path: str, route: str
    ):
        import asyncio

        from starlette.requests import Request

        import omlx.server as srv

        async def _receive():
            return {"type": "http.request"}

        req = Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
            },
            receive=_receive,
        )

        async def _slow_gen():
            await asyncio.sleep(60)
            yield "data: late\n\n"

        stream = srv._with_sse_keepalive(
            _slow_gen(),
            http_request=req,
            interval=60.0,
            disconnect_poll=60.0,
            keepalive_chunk=": keepalive\n\n",
        )
        first = await stream.__anext__()
        assert first == ": keepalive\n\n"
        await srv._aclose_async_iterator(stream)

        aborts = client.get("/api/status").json()["reliability"]["stream_aborts"]
        assert aborts["total"] == 1
        assert aborts["client_disconnect"] == 1
        assert aborts["by_route"][route]["client_disconnect"] == 1

    @pytest.mark.asyncio
    async def test_immediate_cancellation_across_wrappers_records_once(self, client):
        import asyncio

        from starlette.requests import Request

        import omlx.server as srv

        def _make_req(path: str) -> Request:
            async def _receive():
                return {"type": "http.request"}

            return Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": path,
                    "headers": [],
                    "query_string": b"",
                    "scheme": "http",
                    "server": ("testserver", 80),
                },
                receive=_receive,
            )

        # 1. CancelledError in _with_sse_keepalive before 60s poll
        sse_started = asyncio.Event()

        async def _slow_sse():
            sse_started.set()
            await asyncio.sleep(60)
            yield "data: never\n\n"

        async def _consume_sse():
            async for _ in srv._with_sse_keepalive(
                _slow_sse(),
                http_request=_make_req("/v1/messages"),
                interval=60.0,
                disconnect_poll=60.0,
                keepalive_chunk=None,
            ):
                pass

        t1 = asyncio.create_task(_consume_sse())
        await sse_started.wait()
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        # 2. CancelledError in _run_with_disconnect_guard before 60s poll
        guard_started = asyncio.Event()

        async def _slow_coro():
            guard_started.set()
            await asyncio.sleep(60)
            return "never"

        t2 = asyncio.create_task(
            srv._run_with_disconnect_guard(
                _make_req("/v1/responses"), _slow_coro(), poll_interval=60.0
            )
        )
        await guard_started.wait()
        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2

        # 3. Immediate aclose() in _with_json_keepalive right after initial space
        async def _slow_json():
            await asyncio.sleep(60)
            return '{"ok": true}'

        json_stream = srv._with_json_keepalive(
            _make_req("/v1/chat/completions"),
            _slow_json(),
            interval=60.0,
            disconnect_poll=60.0,
        )
        assert await json_stream.__anext__() == " "
        await srv._aclose_async_iterator(json_stream)

        aborts = client.get("/api/status").json()["reliability"]["stream_aborts"]
        assert aborts["total"] == 3
        assert aborts["client_disconnect"] == 3
        assert aborts["by_route"]["messages"]["client_disconnect"] == 1
        assert aborts["by_route"]["responses"]["client_disconnect"] == 1
        assert aborts["by_route"]["chat"]["client_disconnect"] == 1

    @pytest.mark.asyncio
    async def test_signal_disconnect_and_teardown_deduplicate_to_one(self, client):
        import asyncio

        from starlette.requests import Request

        import omlx.server as srv

        aborted: list[str] = []

        class _Engine:
            supports_request_scoped_abort = True

            async def abort_request(self, request_id, **_kwargs):
                aborted.append(request_id)
                return True

        signal = srv._ClientDisconnectSignal(route_group="messages")

        async def _receive():
            return {"type": "http.disconnect"}

        req = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/messages",
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
                srv._DISCONNECT_SIGNAL_SCOPE_KEY: signal,
            },
            receive=_receive,
        )

        async def _slow_gen():
            await asyncio.sleep(60)
            yield "data: never\n\n"

        wrapped = srv._with_request_disconnect_abort(
            srv._with_sse_keepalive(
                _slow_gen(),
                http_request=req,
                interval=60.0,
                disconnect_poll=60.0,
                keepalive_chunk=": keepalive\n\n",
            ),
            req,
            _Engine(),
            "req-dedup-1",
        )
        assert await wrapped.__anext__() == ": keepalive\n\n"

        # Trigger ASGI disconnect signal AND close the wrapped stream.
        signal.disconnect()
        await asyncio.sleep(0)
        await srv._aclose_async_iterator(wrapped)

        assert aborted == ["req-dedup-1"]
        aborts = client.get("/api/status").json()["reliability"]["stream_aborts"]
        assert aborts["total"] == 1
        assert aborts["client_disconnect"] == 1
        assert aborts["by_route"]["messages"]["client_disconnect"] == 1

    @pytest.mark.asyncio
    async def test_signal_disconnect_after_normal_completion_does_not_record(
        self, client
    ):
        from starlette.requests import Request

        import omlx.server as srv

        signal = srv._ClientDisconnectSignal(route_group="chat")

        async def _receive():
            return {"type": "http.request"}

        req = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
                srv._DISCONNECT_SIGNAL_SCOPE_KEY: signal,
            },
            receive=_receive,
        )

        async def _fast_gen():
            yield "data: ok\n\n"

        chunks = [
            c
            async for c in srv._with_sse_keepalive(
                _fast_gen(),
                http_request=req,
                keepalive_chunk=None,
            )
        ]
        assert chunks == ["data: ok\n\n"]

        # Socket closing after the stream completed normally must not count as an abort.
        signal.disconnect()

        aborts = client.get("/api/status").json()["reliability"]["stream_aborts"]
        assert aborts["total"] == 0
        assert aborts["client_disconnect"] == 0
        assert aborts["by_route"]["chat"]["client_disconnect"] == 0

    @pytest.mark.asyncio
    async def test_asgi_middleware_http_disconnect_records_once_by_route(self, client):
        import asyncio

        from fastapi import FastAPI, Request
        from fastapi.responses import StreamingResponse

        import omlx.server as srv

        aborted: list[str] = []
        abort_seen = asyncio.Event()
        first_chunk_sent = asyncio.Event()
        disconnect_gate = asyncio.Event()

        class _Engine:
            supports_request_scoped_abort = True

            async def abort_request(self, request_id, **_kwargs):
                aborted.append(request_id)
                abort_seen.set()
                return True

        asgi_app = FastAPI()
        asgi_app.add_middleware(srv.ClientDisconnectTrackingMiddleware)

        @asgi_app.post("/v1/responses")
        async def _stream_responses(http_request: Request):
            async def _slow_gen():
                await asyncio.sleep(60)
                yield "data: never\n\n"

            body = srv._with_request_disconnect_abort(
                srv._with_sse_keepalive(
                    _slow_gen(),
                    http_request=http_request,
                    interval=60.0,
                    disconnect_poll=60.0,
                    keepalive_chunk=": keepalive\n\n",
                ),
                http_request,
                _Engine(),
                "asgi-resp-1",
            )
            return StreamingResponse(body, media_type="text/event-stream")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/responses",
            "raw_path": b"/v1/responses",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def _receive():
            await disconnect_gate.wait()
            return {"type": "http.disconnect"}

        async def _send(message):
            if message.get("type") == "http.response.body" and message.get("body"):
                first_chunk_sent.set()

        app_task = asyncio.create_task(asgi_app(scope, _receive, _send))
        await asyncio.wait_for(first_chunk_sent.wait(), timeout=2.0)
        disconnect_gate.set()
        await asyncio.wait_for(abort_seen.wait(), timeout=2.0)
        await asyncio.wait_for(app_task, timeout=2.0)

        assert aborted == ["asgi-resp-1"]
        aborts = client.get("/api/status").json()["reliability"]["stream_aborts"]
        assert aborts["total"] == 1
        assert aborts["client_disconnect"] == 1
        assert aborts["by_route"]["responses"]["client_disconnect"] == 1
