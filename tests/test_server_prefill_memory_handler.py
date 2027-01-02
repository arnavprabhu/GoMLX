# SPDX-License-Identifier: Apache-2.0
"""Verify PrefillMemoryExceededError maps to HTTP 400 in server.py.

Regression-arming test for the actual prefill-guard chain validated
end-to-end on 2026-05-15: the message string format matches what the
guard surfaces in production, so a refactor that changes either the
error body shape or the HTTP code will be caught here.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx.server as srv
from omlx.api.anthropic_models import MessagesRequest
from omlx.engine.base import GenerationOutput
from omlx.exceptions import (
    DecodeMemoryExceededError,
    PrefillMemoryAbortedError,
    PrefillMemoryExceededError,
)


def _decode_refusal():
    return DecodeMemoryExceededError(
        "[metal::malloc] Resource limit (499000) exceeded."
    )


def _build_test_app():
    """Build a minimal FastAPI app that re-uses the production handler."""
    import omlx.server as srv

    app = FastAPI()
    app.add_exception_handler(
        PrefillMemoryExceededError, srv.prefill_memory_exceeded_handler
    )

    @app.get("/v1/raise")
    def raise_prefill_too_large():
        raise PrefillMemoryExceededError(
            message=(
                "Prefill would require ~43.56 GB peak "
                "(current 28.00 GB + KV+SDPA 15.56 GB) "
                "but limit is 40.00 GB. "
                "Reduce context length or increase --max-process-memory."
            ),
            request_id="req-abc",
            estimated_bytes=46_775_000_000,
            limit_bytes=42_949_672_960,
        )

    @app.get("/v1/raise-abort")
    def raise_prefill_aborted():
        raise PrefillMemoryAbortedError(
            message=(
                "Request aborted mid-prefill: process memory limit exceeded "
                "(usage 4.4 GB, abort threshold (hard watermark) 4.1 GB, "
                "dynamic ceiling 4.3 GB). "
                "Raise custom_ceiling_bytes in admin Memory settings."
            ),
            request_id="req-abort",
            limit_bytes=4_100_000_000,
        )

    @app.get("/health/raise")
    def raise_prefill_too_large_health():
        raise PrefillMemoryExceededError(
            message="Prefill would require ~50 GB peak but limit is 40 GB.",
            request_id="req-xyz",
        )

    return app


class TestPrefillMemoryHandler:
    def test_returns_400(self):
        with TestClient(_build_test_app()) as client:
            resp = client.get("/v1/raise")
        assert resp.status_code == 400

    def test_api_route_uses_openai_error_body(self):
        """/v1/* routes get the OpenAI-style {"error": {"message": ...}} wrapper."""
        with TestClient(_build_test_app()) as client:
            resp = client.get("/v1/raise")
        body = resp.json()
        assert body["type"] == "error"
        assert "error" in body
        msg = body["error"]["message"]
        # The guard's diagnostic format is part of the public contract — the
        # CLI hint at the end tells the user exactly how to recover.
        assert "Prefill would require" in msg
        assert "KV+SDPA" in msg
        assert "--max-process-memory" in msg
        assert "Memory Guard to aggressive" in msg
        assert "custom memory guard ceiling" in msg
        assert body["error"]["code"] == "prefill_memory_exceeded"
        assert body["error"]["omlx_code"] == "prefill_memory_exceeded"

    def test_api_route_body_carries_estimated_and_limit_bytes(self):
        """Clients branch on the numeric ``estimated_bytes`` /
        ``limit_bytes`` fields rather than regex-matching the human
        message (which is localized / format-prone). Regression for
        the body-shape gap: prior to the fix on 2026-05-15 the handler
        embedded these numbers only inside ``message`` and dropped the
        structured fields, defeating the point of the typed exception
        carrying them.
        """
        with TestClient(_build_test_app()) as client:
            resp = client.get("/v1/raise")
        body = resp.json()
        assert body["error"]["estimated_bytes"] == 46_775_000_000
        assert body["error"]["limit_bytes"] == 42_949_672_960

    def test_mid_prefill_abort_reuses_the_400_mapping(self):
        """The enforcer's mid-prefill abort is the same memory condition as
        the pre-flight rejection and must reach the client the same way.
        Before the subclass existed it escaped as a bare RuntimeError, so
        the client got a truncated body and a 500 traceback instead."""
        with TestClient(_build_test_app()) as client:
            resp = client.get("/v1/raise-abort")
        assert resp.status_code == 400
        body = resp.json()
        assert body["error"]["code"] == "prefill_memory_aborted"
        assert body["error"]["omlx_code"] == "prefill_memory_aborted"
        assert body["error"]["limit_bytes"] == 4_100_000_000

    def test_abort_wording_does_not_claim_the_prompt_was_rejected(self):
        """This request was admitted and then killed, so the pre-flight
        wording would misdescribe it — and its message already carries the
        binding ceiling plus advice, so the generic ladder is not appended."""
        with TestClient(_build_test_app()) as client:
            resp = client.get("/v1/raise-abort")
        msg = resp.json()["error"]["message"]
        assert msg == (
            "oMLX memory guard: Request aborted mid-prefill: process memory "
            "limit exceeded (usage 4.4 GB, abort threshold (hard watermark) "
            "4.1 GB, dynamic ceiling 4.3 GB). Raise custom_ceiling_bytes in "
            "admin Memory settings."
        )
        assert "rejected this prompt" not in msg
        assert "Memory Guard to aggressive" not in msg

    def test_non_api_route_uses_plain_detail(self):
        with TestClient(_build_test_app()) as client:
            resp = client.get("/health/raise")
        body = resp.json()
        assert "detail" in body
        assert "Prefill would require" in body["detail"]
        assert body["omlx_code"] == "prefill_memory_exceeded"


class TestPostCommitPrefillMemorySurface:
    @pytest.mark.asyncio
    async def test_json_keepalive_emits_openai_error_body(self):
        import json

        import omlx.server as srv

        class _Request:
            url = SimpleNamespace(path="/v1/chat/completions")

            async def is_disconnected(self):
                return False

        async def _raise_late():
            raise PrefillMemoryExceededError(
                message="Prefill context too large for available memory",
                request_id="req-json",
                estimated_bytes=123,
                limit_bytes=100,
            )

        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                _Request(), _raise_late(), disconnect_poll=0.001
            )
        ]
        body = json.loads("".join(chunks))
        assert body["error"]["code"] == "prefill_memory_exceeded"
        assert body["error"]["omlx_code"] == "prefill_memory_exceeded"
        assert body["error"]["estimated_bytes"] == 123
        assert body["error"]["limit_bytes"] == 100

    @pytest.mark.asyncio
    async def test_sse_keepalive_emits_openai_error_chunk(self):
        import json

        import omlx.server as srv

        async def _gen():
            raise PrefillMemoryExceededError(
                message="Prefill context too large for available memory",
                request_id="req-sse",
                estimated_bytes=123,
                limit_bytes=100,
            )
            yield ""

        chunks = [
            chunk
            async for chunk in srv._with_sse_keepalive(_gen(), keepalive_chunk=None)
        ]
        assert chunks[-1] == "data: [DONE]\n\n"
        data = chunks[0].removeprefix("data: ").strip()
        body = json.loads(data)
        assert body["error"]["code"] == "prefill_memory_exceeded"
        assert body["error"]["omlx_code"] == "prefill_memory_exceeded"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("path", "error_type"),
        [("/v1/chat/completions", "server_error"), ("/v1/messages", "api_error")],
    )
    async def test_json_keepalive_emits_decode_memory_error_body(
        self, path, error_type
    ):
        request = MagicMock(is_disconnected=AsyncMock(return_value=False))
        request.url.path = path
        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                request, AsyncMock(side_effect=_decode_refusal())()
            )
        ]
        error = json.loads("".join(chunks))["error"]
        assert (error["type"], error["code"]) == (error_type, "decode_memory_exceeded")


class TestJsonResponseOrKeepaliveFastPath:
    """Verify ``_json_response_or_keepalive`` in both default ``"off"`` mode
    and opt-in ``"space"`` keepalive mode.
    """

    class _Request:
        url = SimpleNamespace(path="/v1/chat/completions")

        async def is_disconnected(self):
            return False

    @staticmethod
    def _enable_space_mode(monkeypatch):
        from omlx.settings import GlobalSettings
        import omlx.server as srv

        settings = GlobalSettings()
        settings.server.json_keepalive_mode = "space"
        monkeypatch.setattr(srv._server_state, "global_settings", settings)

    @pytest.mark.asyncio
    async def test_fast_failure_returns_400_not_200(self, monkeypatch):
        import json

        import omlx.server as srv

        self._enable_space_mode(monkeypatch)

        async def _raise_fast():
            raise PrefillMemoryExceededError(
                message="Prefill context too large for available memory",
                request_id="req-fast",
                estimated_bytes=123,
                limit_bytes=100,
            )

        resp = await srv._json_response_or_keepalive(self._Request(), _raise_fast())
        assert resp.status_code == 400
        body = json.loads(resp.body)
        assert body["error"]["code"] == "prefill_memory_exceeded"
        assert body["error"]["estimated_bytes"] == 123

    @pytest.mark.asyncio
    async def test_fast_success_returns_200_with_body(self):
        import omlx.server as srv

        async def _succeed_fast():
            return '{"ok": true}'

        resp = await srv._json_response_or_keepalive(
            self._Request(), _succeed_fast()
        )
        assert resp.status_code == 200
        assert resp.body == b'{"ok": true}'

    @pytest.mark.asyncio
    async def test_decode_memory_fast_failure_keeps_status_and_headers(
        self, monkeypatch
    ):
        self._enable_space_mode(monkeypatch)
        request = MagicMock()
        request.url.path = "/v1/chat/completions"
        resp = await srv._json_response_or_keepalive(
            request,
            AsyncMock(side_effect=_decode_refusal())(),
            headers={"X-oMLX-Request-ID": "req-1"},
        )
        assert resp.status_code == 503
        assert resp.headers["X-oMLX-Request-ID"] == "req-1"
        assert json.loads(resp.body)["error"]["code"] == "decode_memory_exceeded"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["off", "space"])
    async def test_fast_failure_releases_lease(self, mode, monkeypatch):
        import omlx.server as srv

        if mode == "space":
            self._enable_space_mode(monkeypatch)

        released = []

        class _FakeLease:
            async def release(self):
                released.append(True)

        async def _raise_fast():
            raise PrefillMemoryExceededError(
                message="Prefill context too large for available memory",
                request_id="req-lease",
            )

        if mode == "off":
            with pytest.raises(PrefillMemoryExceededError):
                await srv._json_response_or_keepalive(
                    self._Request(), _raise_fast(), lease=_FakeLease()
                )
        else:
            resp = await srv._json_response_or_keepalive(
                self._Request(), _raise_fast(), lease=_FakeLease()
            )
            assert resp.status_code == 400
        assert released == [True]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["off", "space"])
    async def test_grace_period_cancellation_drains_task_before_releasing_lease(
        self, mode, monkeypatch
    ):
        import asyncio

        import omlx.server as srv

        if mode == "space":
            self._enable_space_mode(monkeypatch)
        monkeypatch.setattr(srv, "_JSON_KEEPALIVE_GRACE_S", 10.0)
        started = asyncio.Event()
        child_cancelled = asyncio.Event()
        released = []

        class _FakeLease:
            async def release(self):
                released.append(True)

        async def _wait_forever():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                child_cancelled.set()
                raise

        response_task = asyncio.create_task(
            srv._json_response_or_keepalive(
                self._Request(), _wait_forever(), lease=_FakeLease()
            )
        )
        await started.wait()
        response_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await response_task

        assert child_cancelled.is_set()
        assert released == [True]

    @pytest.mark.asyncio
    async def test_slow_task_falls_back_to_streaming_response(self, monkeypatch):
        import asyncio

        import omlx.server as srv

        self._enable_space_mode(monkeypatch)
        monkeypatch.setattr(srv, "_JSON_KEEPALIVE_GRACE_S", 0.01)

        async def _raise_slow():
            await asyncio.sleep(0.05)
            raise PrefillMemoryExceededError(
                message="Prefill context too large for available memory",
                request_id="req-slow",
            )

        resp = await srv._json_response_or_keepalive(self._Request(), _raise_slow())
        assert isinstance(resp, srv.StreamingResponse)
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_off_mode_disconnect_cancels_task_and_releases_lease(
        self, monkeypatch
    ):
        import asyncio

        import omlx.server as srv

        started = asyncio.Event()
        child_cancelled = asyncio.Event()
        released = []

        class _DisconnectingRequest:
            def __init__(self):
                self.checks = 0

            async def is_disconnected(self):
                self.checks += 1
                return self.checks >= 1

        class _FakeLease:
            async def release(self):
                released.append(True)

        async def _slow_work():
            started.set()
            try:
                await asyncio.sleep(10)
                return '{"ok": true}'
            except asyncio.CancelledError:
                child_cancelled.set()
                raise

        orig_guard = srv._run_with_disconnect_guard

        async def _fast_poll_guard(http_request, coro):
            return await orig_guard(http_request, coro, poll_interval=0.01)

        monkeypatch.setattr(srv, "_run_with_disconnect_guard", _fast_poll_guard)

        resp = await srv._json_response_or_keepalive(
            _DisconnectingRequest(), _slow_work(), lease=_FakeLease()
        )
        assert started.is_set()
        assert child_cancelled.is_set()
        assert released == [True]
        assert resp.body == b""

    @pytest.mark.parametrize(
        ("exc_factory", "expected_status", "expected_code"),
        [
            (
                lambda: PrefillMemoryAbortedError(
                    message="aborted mid-prefill",
                    request_id="req-abort",
                    estimated_bytes=2048,
                    limit_bytes=1024,
                ),
                400,
                "prefill_memory_aborted",
            ),
            (
                lambda: __import__(
                    "omlx.exceptions", fromlist=["RequestAbortedError"]
                ).RequestAbortedError("model unloading"),
                409,
                None,
            ),
            (
                lambda: __import__(
                    "omlx.server", fromlist=["_ToolCallGenerationError"]
                )._ToolCallGenerationError(
                    {"message": "bad tool call", "code": "invalid_tool_call"}
                ),
                500,
                "invalid_tool_call",
            ),
            (
                lambda: __import__("fastapi", fromlist=["HTTPException"]).HTTPException(
                    status_code=500, detail="upstream failure"
                ),
                500,
                None,
            ),
        ],
    )
    def test_off_mode_late_errors_return_real_http_status(
        self, exc_factory, expected_status, expected_code, monkeypatch
    ):
        import asyncio
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.testclient import TestClient

        import omlx.server as srv
        from omlx.exceptions import RequestAbortedError

        monkeypatch.setattr(srv, "_JSON_KEEPALIVE_GRACE_S", 0.01)

        test_app = FastAPI()
        test_app.add_exception_handler(
            PrefillMemoryExceededError, srv.prefill_memory_exceeded_handler
        )
        test_app.add_exception_handler(
            RequestAbortedError, srv.request_aborted_handler
        )
        test_app.add_exception_handler(HTTPException, srv.http_exception_handler)

        @test_app.post("/v1/chat/completions")
        async def _chat(request: Request):
            async def _late_fail():
                await asyncio.sleep(0.03)
                raise exc_factory()

            return await srv._json_response_or_keepalive(request, _late_fail())

        with TestClient(test_app) as client:
            resp = client.post("/v1/chat/completions")

        assert resp.status_code == expected_status
        body = resp.json()
        assert body["error"]["code"] == expected_code
        if expected_code == "prefill_memory_aborted":
            assert body["error"]["omlx_code"] == "prefill_memory_aborted"
            assert body["error"]["estimated_bytes"] == 2048
            assert body["error"]["limit_bytes"] == 1024

    @pytest.mark.parametrize("mode", ["off", "space"])
    @pytest.mark.parametrize("status_code", [409, 500])
    def test_v1_messages_late_errors_include_anthropic_wrapper(
        self, mode, status_code, monkeypatch
    ):
        import asyncio
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.testclient import TestClient

        import omlx.server as srv
        from omlx.exceptions import RequestAbortedError

        if mode == "space":
            self._enable_space_mode(monkeypatch)
        monkeypatch.setattr(srv, "_JSON_KEEPALIVE_GRACE_S", 0.01)

        test_app = FastAPI()
        test_app.add_exception_handler(
            RequestAbortedError, srv.request_aborted_handler
        )
        test_app.add_exception_handler(HTTPException, srv.http_exception_handler)

        @test_app.post("/v1/messages")
        async def _messages(request: Request):
            async def _late_fail():
                await asyncio.sleep(0.03)
                if status_code == 409:
                    raise RequestAbortedError("model unloading")
                raise HTTPException(status_code=500, detail="boom")

            return await srv._json_response_or_keepalive(request, _late_fail())

        with TestClient(test_app) as client:
            resp = client.post("/v1/messages")

        assert resp.status_code == (200 if mode == "space" else status_code)
        body = resp.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "api_error"
        assert set(body["error"].keys()) == {"type", "message"}

    @pytest.mark.asyncio
    async def test_admin_settings_api_updates_json_keepalive_mode(self, monkeypatch):
        from fastapi import HTTPException, Request, Response

        from omlx.admin import routes as admin_routes
        from omlx.settings import GlobalSettings

        settings = GlobalSettings()
        monkeypatch.setattr(
            admin_routes, "_get_global_settings", lambda: settings
        )
        monkeypatch.setattr(settings, "save", lambda: None)

        resp = await admin_routes.update_global_settings(
            admin_routes.GlobalSettingsRequest(json_keepalive_mode="space"),
            is_admin=True,
            response=Response(),
            http_request=Request({"type": "http", "headers": []}),
        )
        assert resp["success"] is True
        assert settings.server.json_keepalive_mode == "space"
        assert "json_keepalive_mode" in resp["runtime_applied"]
        assert (
            admin_routes._global_settings_response(settings)["server"][
                "json_keepalive_mode"
            ]
            == "space"
        )

        with pytest.raises(HTTPException) as exc_info:
            await admin_routes.update_global_settings(
                admin_routes.GlobalSettingsRequest(json_keepalive_mode="invalid"),
                is_admin=True,
                response=Response(),
                http_request=Request({"type": "http", "headers": []}),
            )
        assert exc_info.value.status_code == 400


class TestResponsesEndpointReaches400:
    """End-to-end regression for ``/v1/responses``. The handler-shape tests
    above use a synthetic ``/v1/raise`` route, which proves the handler
    body but NOT the wiring of every prompt-bearing endpoint to the
    preflight call. ``/v1/responses`` is the one route most-likely to
    silently regress because it shares the StreamingResponse pattern
    with ``/v1/chat/completions`` and reaches preflight via the same
    code path. This test forces the preflight to raise and asserts
    the route returns 400 instead of 200/500.
    """

    def _make_app_with_failing_preflight(self):
        """Mount the real ``/v1/responses`` route with a mocked
        engine_pool that returns an engine whose ``preflight_chat``
        raises ``PrefillMemoryExceededError``. Hits the *production*
        handler — not a synthesized stub — so a wiring regression is
        caught.
        """
        from unittest.mock import AsyncMock, MagicMock

        import omlx.server as srv

        # Build an engine mock whose preflight_chat raises. The
        # production handler awaits this BEFORE constructing
        # StreamingResponse, so the raise propagates to the
        # exception handler and the route can still emit 400.
        async def _raising_preflight(*args, **kwargs):
            raise PrefillMemoryExceededError(
                message=(
                    "Prefill would require ~50 GB peak "
                    "(current 30 GB + KV+SDPA 20 GB) but limit "
                    "is 40 GB. Reduce context length or "
                    "increase --max-process-memory."
                ),
                request_id="req-responses",
                estimated_bytes=53_687_091_200,
                limit_bytes=42_949_672_960,
            )

        engine = MagicMock()
        engine.preflight_chat = AsyncMock(side_effect=_raising_preflight)
        engine.start = AsyncMock()
        # The handler calls ``count_chat_tokens`` and feeds the result
        # into ``validate_context_window``; without a real int the
        # comparison ``num_prompt_tokens > max_context`` raises before
        # preflight ever runs.
        engine.count_chat_tokens = MagicMock(return_value=128)

        async def _get_engine_for_model(model_id, *, lease=None):
            return engine

        # Override the engine resolver and disable auth so the test
        # talks to the real route.
        srv.app.dependency_overrides[srv.verify_inference_api_key] = lambda: True
        srv.get_engine_for_model = _get_engine_for_model  # type: ignore[assignment]

        return srv.app

    def test_v1_responses_returns_400_when_preflight_rejects(self):
        from unittest.mock import MagicMock, patch

        import omlx.server as srv

        original_get_engine = srv.get_engine_for_model
        original_overrides = dict(srv.app.dependency_overrides)
        original_engine_pool = srv._server_state.engine_pool
        try:
            app = self._make_app_with_failing_preflight()
            # Mock engine_pool so get_engine_pool() doesn't raise 503.
            # get_entry returns None so the handler's preserve_thinking
            # short-circuit doesn't fire.
            from unittest.mock import AsyncMock

            fake_pool = MagicMock()
            # A mock cache dir makes lifespan create MagicMock/ dirs in CWD.
            fake_pool._scheduler_config.paged_ssd_cache_dir = None
            fake_pool.get_entry = MagicMock(return_value=None)
            fake_pool.preload_pinned_models = AsyncMock()
            fake_pool.check_ttl_expirations = AsyncMock()
            fake_pool.shutdown = AsyncMock()
            srv._server_state.engine_pool = fake_pool
            with TestClient(app, raise_server_exceptions=False) as client:
                with (
                    patch.object(srv, "resolve_model_id", lambda name: name),
                    patch.object(srv, "validate_context_window", lambda *a, **k: None),
                ):
                    resp = client.post(
                        "/v1/responses",
                        json={
                            "model": "test-model",
                            "input": "Hello, world.",
                            "stream": False,
                        },
                    )
            assert (
                resp.status_code == 400
            ), f"expected 400, got {resp.status_code}: {resp.text}"
            body = resp.json()
            assert "error" in body, body
            assert "Prefill would require" in body["error"]["message"]
            assert "--max-process-memory" in body["error"]["message"]
        finally:
            srv.get_engine_for_model = original_get_engine
            srv._server_state.engine_pool = original_engine_pool
            srv.app.dependency_overrides.clear()
            srv.app.dependency_overrides.update(original_overrides)


class TestStreamingErrorPayload:
    """#3036: a prefill-guard rejection raised inside a streaming generator
    must keep its structured body. The generators' blanket except is the
    innermost handler, so the classification has to happen there — these
    tests pin the payload the SSE error frame carries."""

    def _exceeded(self):
        return PrefillMemoryExceededError(
            message=(
                "Prefill context too large for available memory "
                "(pre-chunk guard at 48000 tokens, kv_len=48000)"
            ),
            request_id="req-stream",
            estimated_bytes=46_775_000_000,
            limit_bytes=42_949_672_960,
        )

    def test_prefill_exceeded_keeps_structured_body(self):
        from omlx.api.stream_lifecycle import format_openai_sse_error_body

        body = format_openai_sse_error_body(self._exceeded())
        assert body["type"] == "error"
        assert body["error"]["omlx_code"] == "prefill_memory_exceeded"
        assert body["error"]["estimated_bytes"] == 46_775_000_000
        assert body["error"]["limit_bytes"] == 42_949_672_960
        assert "prefill memory guard rejected" in body["error"]["message"]

    def test_prefill_aborted_keeps_aborted_code(self):
        from omlx.api.stream_lifecycle import format_openai_sse_error_body

        e = PrefillMemoryAbortedError(
            message=(
                "Request aborted during generation: process memory limit "
                "exceeded (usage 4.4 GB, abort threshold (hard watermark) "
                "4.1 GB, dynamic ceiling 4.3 GB)."
            ),
            request_id="req-abort-stream",
            limit_bytes=4_100_000_000,
        )
        body = format_openai_sse_error_body(e)
        assert body["type"] == "error"
        assert body["error"]["omlx_code"] == "prefill_memory_aborted"
        assert body["error"]["message"] == (
            "oMLX memory guard: Request aborted during generation: process "
            "memory limit exceeded (usage 4.4 GB, abort threshold (hard "
            "watermark) 4.1 GB, dynamic ceiling 4.3 GB)."
        )

    def test_generic_exception_stays_flat_server_error(self):
        from omlx.api.stream_lifecycle import format_openai_sse_error_body

        body = format_openai_sse_error_body(ValueError("boom"))
        assert body == {"error": {"message": "boom", "type": "server_error"}}

    def test_decode_memory_keeps_structured_body(self):
        body = srv._streaming_error_payload(_decode_refusal(), "chat streaming")
        assert body["error"]["code"] == "decode_memory_exceeded"
        assert "Resource limit (499000) exceeded" in body["error"]["message"]


class _FailedEngine:
    tokenizer = None

    async def stream_chat(self, messages, **kwargs):
        yield GenerationOutput(text="", finished=True, finish_reason="error")
        raise _decode_refusal()


@pytest.mark.asyncio
async def test_anthropic_stream_reports_decode_refusal_instead_of_end_turn():
    request = MessagesRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], max_tokens=8
    )
    frames = [
        frame
        async for frame in srv.stream_anthropic_messages(_FailedEngine(), [], request)
    ]
    events = [json.loads(frame.split("data: ", 1)[1]) for frame in frames]
    assert [event["type"] for event in events] == [
        "message_start",
        "error",
    ]
    assert events[1]["error"]["type"] == "api_error"
    assert "Resource limit (499000) exceeded" in events[1]["error"]["message"]
