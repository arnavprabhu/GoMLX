# SPDX-License-Identifier: Apache-2.0
"""Tests for _with_sse_keepalive SSE wrapper."""

import asyncio
import gc
import json
import socket
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import anyio
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from omlx import server
from omlx.api.responses_models import ResponsesRequest
from omlx.engine.base import GenerationOutput
from omlx.exceptions import RequestAbortedError
from omlx.server import (
    ClientDisconnectTrackingMiddleware,
    _ResponsesStreamState,
    _with_json_keepalive,
    _with_request_disconnect_abort,
    _with_sse_keepalive,
)
from omlx.settings import GlobalSettings


async def _collect(gen):
    """Collect all items from an async generator."""
    items = []
    async for item in gen:
        items.append(item)
    return items


class TestSSEKeepaliveExceptionHandling:
    """Tests for exception handling in _with_sse_keepalive."""

    @pytest.mark.asyncio
    async def test_normal_generator_passes_through(self):
        """Normal generator items should pass through unchanged."""

        async def gen():
            yield "data: chunk1\n\n"
            yield "data: chunk2\n\n"

        items = await _collect(_with_sse_keepalive(gen()))
        # First item is always the initial keepalive
        assert items[0] == ": keep-alive\n\n"
        assert "data: chunk1\n\n" in items
        assert "data: chunk2\n\n" in items

    @pytest.mark.asyncio
    async def test_generator_exception_yields_error_sse(self):
        """When inner generator raises, keepalive wrapper should yield
        error SSE data and [DONE] instead of propagating the exception."""

        async def gen():
            yield "data: first_chunk\n\n"
            raise RuntimeError("Memory limit exceeded during prefill")

        items = await _collect(_with_sse_keepalive(gen()))

        # Should contain initial keepalive + first chunk + error + done
        assert items[0] == ": keep-alive\n\n"
        assert "data: first_chunk\n\n" in items

        # Find the error SSE event
        error_items = [i for i in items if i.startswith("data: {")]
        assert len(error_items) == 1
        error_data = json.loads(error_items[0].removeprefix("data: ").strip())
        assert "error" in error_data
        assert "Memory limit exceeded during prefill" in error_data["error"]["message"]
        assert error_data["error"]["type"] == "server_error"

        # Must end with [DONE]
        assert "data: [DONE]\n\n" in items

    @pytest.mark.asyncio
    async def test_generator_exception_before_any_yield(self):
        """Exception on first iteration should still produce error SSE."""

        async def gen():
            if True:
                raise ValueError("Block allocation failed")
            yield  # unreachable, but makes this an async generator

        items = await _collect(_with_sse_keepalive(gen()))

        assert items[0] == ": keep-alive\n\n"

        error_items = [i for i in items if i.startswith("data: {")]
        assert len(error_items) == 1
        error_data = json.loads(error_items[0].removeprefix("data: ").strip())
        assert "Block allocation failed" in error_data["error"]["message"]
        assert "data: [DONE]\n\n" in items

    @pytest.mark.asyncio
    async def test_empty_generator_completes_cleanly(self):
        """Empty generator should complete without errors."""

        async def gen():
            return
            yield  # make it an async generator

        items = await _collect(_with_sse_keepalive(gen()))
        assert items[0] == ": keep-alive\n\n"
        # No error items
        error_items = [i for i in items if i.startswith("data: {")]
        assert len(error_items) == 0

    @pytest.mark.asyncio
    async def test_fast_stream_disconnect_closes_upstream_generator(self):
        """Fast tokens must not bypass disconnect polling indefinitely."""
        closed = asyncio.Event()

        async def gen():
            try:
                while True:
                    yield "data: token\n\n"
            finally:
                closed.set()

        class Request:
            def __init__(self):
                self.checks = 0

            async def is_disconnected(self):
                self.checks += 1
                return self.checks > 1

        request = Request()
        items = await asyncio.wait_for(
            _collect(
                _with_sse_keepalive(
                    gen(),
                    http_request=request,
                    disconnect_poll=0.0,
                )
            ),
            timeout=1.0,
        )

        assert items[0] == ": keep-alive\n\n"
        assert request.checks == 2
        assert closed.is_set()

    @pytest.mark.asyncio
    async def test_disconnect_poll_request_aborted_closes_iterator(self):
        """RequestAbortedError during disconnect cancel must not escape or skip aclose."""
        closed = asyncio.Event()
        blocked = asyncio.Event()

        class AbortingIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    await blocked.wait()
                except asyncio.CancelledError as err:
                    raise RequestAbortedError(
                        "client disconnected", request_id="req-poll"
                    ) from err
                return "data: unreachable\n\n"

            async def aclose(self):
                closed.set()

        class Request:
            async def is_disconnected(self):
                return True

        items = await asyncio.wait_for(
            _collect(
                _with_sse_keepalive(
                    AbortingIterator(),
                    http_request=Request(),
                    interval=10.0,
                    disconnect_poll=0.01,
                )
            ),
            timeout=1.0,
        )

        assert items == [": keep-alive\n\n"]
        assert closed.is_set()

    @pytest.mark.asyncio
    async def test_cancelled_response_scope_request_aborted_closes_iterator(self):
        """RequestAbortedError during cancelled scope unwind must still run aclose."""
        started = asyncio.Event()
        blocked = asyncio.Event()
        closed = asyncio.Event()

        class AbortingIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                started.set()
                try:
                    await blocked.wait()
                except asyncio.CancelledError as err:
                    raise RequestAbortedError(
                        "scope cancelled", request_id="req-scope"
                    ) from err
                return "data: unreachable\n\n"

            async def aclose(self):
                await asyncio.sleep(0)
                closed.set()

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(
                _collect,
                _with_sse_keepalive(AbortingIterator(), keepalive_chunk=None),
            )
            await started.wait()
            task_group.cancel_scope.cancel()

        assert closed.is_set()

    @pytest.mark.asyncio
    async def test_teardown_closes_iterator_when_task_fails_on_unwind(self):
        """Unexpected Exception raised while draining task must not skip aclose."""
        closed = asyncio.Event()
        blocked = asyncio.Event()

        class FailingUnwindIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    await blocked.wait()
                except asyncio.CancelledError as err:
                    raise RuntimeError("unwind failure") from err
                return "data: unreachable\n\n"

            async def aclose(self):
                closed.set()

        class Request:
            async def is_disconnected(self):
                return True

        items = await asyncio.wait_for(
            _collect(
                _with_sse_keepalive(
                    FailingUnwindIterator(),
                    http_request=Request(),
                    interval=10.0,
                    disconnect_poll=0.01,
                )
            ),
            timeout=1.0,
        )

        assert items == [": keep-alive\n\n"]
        assert closed.is_set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc",
        [
            RequestAbortedError("aborted during poll", request_id="req-race"),
            RuntimeError("failed during poll"),
        ],
    )
    async def test_disconnect_poll_retrieves_exception_from_completed_task(self, exc):
        """Task finishing with an exception during is_disconnected must be drained and closed."""
        trigger_fail = asyncio.Event()
        raising = asyncio.Event()
        closed = asyncio.Event()

        class RacingIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                await trigger_fail.wait()
                raising.set()
                raise exc

            async def aclose(self):
                closed.set()

        class Request:
            async def is_disconnected(self):
                trigger_fail.set()
                await raising.wait()
                await asyncio.sleep(0)
                return True

        loop = asyncio.get_running_loop()
        loop_exceptions: list[dict] = []
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: loop_exceptions.append(ctx))
        try:
            items = await asyncio.wait_for(
                _collect(
                    _with_sse_keepalive(
                        RacingIterator(),
                        http_request=Request(),
                        interval=10.0,
                        disconnect_poll=0.01,
                    )
                ),
                timeout=1.0,
            )
            gc.collect()
        finally:
            loop.set_exception_handler(previous_handler)

        assert items == [": keep-alive\n\n"]
        assert closed.is_set()
        assert loop_exceptions == []

    @pytest.mark.asyncio
    async def test_teardown_propagates_non_cancelled_base_exception_after_aclose(self):
        """Non-CancelledError BaseException must propagate after running aclose."""
        closed = asyncio.Event()
        blocked = asyncio.Event()

        class _FatalBaseException(BaseException):
            pass

        class FatalUnwindIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    await blocked.wait()
                except asyncio.CancelledError as err:
                    raise _FatalBaseException("fatal") from err
                return "data: unreachable\n\n"

            async def aclose(self):
                closed.set()

        class Request:
            async def is_disconnected(self):
                return True

        with pytest.raises(_FatalBaseException, match="fatal"):
            await asyncio.wait_for(
                _collect(
                    _with_sse_keepalive(
                        FatalUnwindIterator(),
                        http_request=Request(),
                        interval=10.0,
                        disconnect_poll=0.01,
                    )
                ),
                timeout=1.0,
            )

        assert closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper", ["sse", "json"])
async def test_cancelled_response_scope_lets_upstream_cleanup_finish(wrapper):
    """Starlette cancels the response scope on disconnect; cleanup must finish."""
    cleaned = asyncio.Event()
    produced = asyncio.Event()

    async def gen():
        try:
            while True:
                await asyncio.sleep(0.01)
                produced.set()
                yield "data: token\n\n"
        finally:
            await asyncio.sleep(0.01)  # e.g. closing the upstream connection
            cleaned.set()

    async def drain():
        async for _ in gen():
            pass

    if wrapper == "sse":
        body = _with_sse_keepalive(gen(), keepalive_chunk=None)
    else:
        body = _with_json_keepalive(None, drain())

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(_collect, body)
        # Cancel after the upstream yields but before the wrapper resumes.
        await produced.wait()
        task_group.cancel_scope.cancel()

    assert cleaned.is_set()


@pytest.mark.asyncio
async def test_real_uvicorn_socket_disconnect_aborts_only_its_request():
    """Exercise the real Uvicorn/Starlette receive race, not a mocked Request."""

    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse

    aborted: list[str] = []
    abort_seen = asyncio.Event()

    class Engine:
        supports_request_scoped_abort = True

        async def abort_request(self, request_id, **_kwargs):
            aborted.append(request_id)
            abort_seen.set()
            return True

    engine = Engine()
    socket_app = FastAPI()
    socket_app.add_middleware(ClientDisconnectTrackingMiddleware)

    @socket_app.get("/stream")
    async def stream(http_request: Request):
        async def prefill():
            while True:
                await asyncio.sleep(60)
                yield "data: token\n\n"

        body = _with_request_disconnect_abort(
            _with_sse_keepalive(
                prefill(),
                http_request=http_request,
                interval=60,
                disconnect_poll=60,
            ),
            http_request,
            engine,
            "transport-socket-owner",
        )
        return StreamingResponse(body, media_type="text/event-stream")

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.setblocking(False)
    port = listener.getsockname()[1]
    config = uvicorn.Config(socket_app, lifespan="off", log_level="warning")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"GET /stream HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
        await asyncio.wait_for(reader.read(1024), timeout=2.0)  # initial keepalive
        writer.close()
        await writer.wait_closed()

        await asyncio.wait_for(abort_seen.wait(), timeout=2.0)
    finally:
        server.should_exit = True
        await asyncio.wait_for(server_task, timeout=5.0)

    assert aborted == ["transport-socket-owner"]


@pytest.mark.asyncio
async def test_real_uvicorn_client_that_stops_reading_closes_the_stream(monkeypatch):
    monkeypatch.setattr(server, "_CLIENT_WRITE_STALL_S", 0.5, raising=False)
    closed = asyncio.Event()
    socket_app = FastAPI()
    socket_app.add_middleware(ClientDisconnectTrackingMiddleware)

    @socket_app.get("/stream")
    async def stream(http_request: Request):
        async def tokens():
            try:
                while True:
                    yield "data: " + "x" * 65536 + "\n\n"
            finally:
                closed.set()

        body = _with_sse_keepalive(
            tokens(), http_request=http_request, disconnect_poll=0.1
        )
        return StreamingResponse(body, media_type="text/event-stream")

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.setblocking(False)
    port = listener.getsockname()[1]
    config = uvicorn.Config(socket_app, lifespan="off", log_level="warning")
    uvicorn_server = uvicorn.Server(config)
    server_task = asyncio.create_task(uvicorn_server.serve(sockets=[listener]))
    try:
        while not uvicorn_server.started:
            await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"GET /stream HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
        writer.transport.pause_reading()

        await asyncio.wait_for(closed.wait(), timeout=5.0)
        writer.close()
    finally:
        uvicorn_server.should_exit = True
        await asyncio.wait_for(server_task, timeout=5.0)


class TestKeepaliveChunkFormats:
    """Tests for protocol-aware keepalive chunk emission."""

    @pytest.mark.asyncio
    async def test_chat_chunk_format_is_valid_chat_completion_chunk(self):
        from omlx.server import _KEEPALIVE_CHAT_CHUNK

        async def gen():
            yield "data: real\n\n"

        items = await _collect(
            _with_sse_keepalive(gen(), keepalive_chunk=_KEEPALIVE_CHAT_CHUNK)
        )
        assert items[0] == _KEEPALIVE_CHAT_CHUNK
        body = items[0].removeprefix("data: ").strip()
        payload = json.loads(body)
        assert payload["object"] == "chat.completion.chunk"
        assert payload["choices"][0]["delta"]["role"] == "assistant"
        assert payload["choices"][0]["delta"]["content"] == ""
        assert payload["choices"][0]["finish_reason"] is None

    @pytest.mark.asyncio
    async def test_completion_chunk_format_is_valid_text_completion(self):
        from omlx.server import _KEEPALIVE_COMPLETION_CHUNK

        async def gen():
            yield "data: real\n\n"

        items = await _collect(
            _with_sse_keepalive(gen(), keepalive_chunk=_KEEPALIVE_COMPLETION_CHUNK)
        )
        body = items[0].removeprefix("data: ").strip()
        payload = json.loads(body)
        assert payload["object"] == "text_completion"
        assert payload["choices"][0]["text"] == ""
        assert payload["choices"][0]["finish_reason"] is None

    @pytest.mark.asyncio
    async def test_anthropic_ping_event_format(self):
        from omlx.server import _KEEPALIVE_ANTHROPIC_PING

        async def gen():
            yield "event: message_start\ndata: {}\n\n"

        items = await _collect(
            _with_sse_keepalive(gen(), keepalive_chunk=_KEEPALIVE_ANTHROPIC_PING)
        )
        assert items[0].startswith("event: ping\n")
        assert 'data: {"type":"ping"}' in items[0]

    @pytest.mark.asyncio
    async def test_keepalive_off_skips_emission(self):
        async def gen():
            yield "data: real\n\n"

        items = await _collect(_with_sse_keepalive(gen(), keepalive_chunk=None))
        # No keepalive frame, just the real chunk passed through
        assert items == ["data: real\n\n"]


@pytest.mark.asyncio
async def test_ready_stream_does_not_allocate_tasks_or_waiters_per_frame(monkeypatch):
    """Immediately-ready frames must not create a Task or asyncio.wait call per item."""

    async def gen():
        for _ in range(100):
            yield "data: token\n\n"

    loop = asyncio.get_running_loop()
    created_tasks = 0
    real_create_task = loop.create_task

    def counting_create_task(coro, **kwargs):
        nonlocal created_tasks
        created_tasks += 1
        return real_create_task(coro, **kwargs)

    wait_calls = 0
    real_wait = asyncio.wait

    async def counting_wait(fs, *, timeout=None, return_when=asyncio.ALL_COMPLETED):
        nonlocal wait_calls
        wait_calls += 1
        return await real_wait(fs, timeout=timeout, return_when=return_when)

    monkeypatch.setattr(loop, "create_task", counting_create_task)
    monkeypatch.setattr(asyncio, "wait", counting_wait)

    items = await _collect(_with_sse_keepalive(gen(), keepalive_chunk=None))

    assert items == ["data: token\n\n"] * 100
    assert created_tasks == 0
    assert wait_calls == 0


@pytest.mark.asyncio
async def test_slow_anext_emits_keepalive_then_resumes():
    gate = asyncio.Event()

    async def gen():
        await gate.wait()
        yield "data: final\n\n"

    stream = _with_sse_keepalive(
        gen(),
        interval=0.01,
        keepalive_chunk=": keep-alive\n\n",
    )
    assert await anext(stream) == ": keep-alive\n\n"
    pending = asyncio.create_task(anext(stream))
    assert await asyncio.wait_for(pending, timeout=1.0) == ": keep-alive\n\n"
    gate.set()
    assert await asyncio.wait_for(_collect(stream), timeout=1.0) == ["data: final\n\n"]


@pytest.mark.asyncio
async def test_slow_anext_forwards_awaited_exception_to_generator():
    started = asyncio.Event()
    gate = asyncio.get_running_loop().create_future()

    async def gen():
        started.set()
        try:
            await gate
        except ValueError:
            yield "data: caught\n\n"

    stream = _with_sse_keepalive(gen(), keepalive_chunk=None)
    pending = asyncio.create_task(anext(stream))
    await started.wait()
    gate.set_exception(ValueError("await failed"))
    assert await asyncio.wait_for(pending, timeout=1.0) == "data: caught\n\n"


class TestCompletionKeepaliveSharesStreamId:
    def test_frame_uses_given_response_id(self):
        from omlx.server import _completion_keepalive_chunk

        frame = _completion_keepalive_chunk("cmpl-abc123", "test-model")
        assert frame.startswith("data: ")
        assert frame.endswith("\n\n")
        payload = json.loads(frame.removeprefix("data: ").strip())
        assert payload["id"] == "cmpl-abc123"
        assert payload["object"] == "text_completion"
        assert payload["choices"][0]["text"] == ""
        assert payload["choices"][0]["finish_reason"] is None

    def test_frame_does_not_use_sentinel_id(self):
        from omlx.server import _completion_keepalive_chunk

        payload = json.loads(
            _completion_keepalive_chunk("cmpl-real", "test-model")
            .removeprefix("data: ")
            .strip()
        )
        assert payload["id"] != "cmpl-keepalive"


class TestChatKeepaliveSharesStreamId:
    """The chunk-form chat keepalive must reuse the stream's completion id.

    Strict OpenAI stream accumulators key on a single per-stream ``id`` and
    drop chunks whose id differs from the first. A keepalive carrying the
    sentinel ``chatcmpl-keepalive`` id therefore causes them to discard the
    real tool_calls/usage chunks. _chat_keepalive_chunk reuses the stream id so
    the frame is a true no-op for those clients.
    """

    def test_frame_uses_given_response_id(self):
        from omlx.server import _chat_keepalive_chunk

        frame = _chat_keepalive_chunk("chatcmpl-abc123", "test-model")
        assert frame.startswith("data: ")
        assert frame.endswith("\n\n")
        payload = json.loads(frame.removeprefix("data: ").strip())
        assert payload["id"] == "chatcmpl-abc123"
        assert payload["object"] == "chat.completion.chunk"
        assert payload["choices"][0]["delta"]["role"] == "assistant"
        assert payload["choices"][0]["delta"]["content"] == ""
        assert payload["choices"][0]["finish_reason"] is None

    def test_frame_does_not_use_sentinel_id(self):
        from omlx.server import _chat_keepalive_chunk

        payload = json.loads(
            _chat_keepalive_chunk("chatcmpl-real", "test-model")
            .removeprefix("data: ")
            .strip()
        )
        assert payload["id"] != "chatcmpl-keepalive"


_KEEPALIVE_BUILDERS = ["_chat_keepalive_chunk", "_completion_keepalive_chunk"]


class TestKeepaliveSharesModelAndCreated:
    """Id-sharing keepalive frames carry the stream's model and creation time.

    Every real chunk carries ``request.model``, and the keepalive is the first
    frame of the stream, so clients that latch the model (or ``created``) from
    the first chunk would otherwise report the sentinel ``"keepalive"`` model
    (or epoch 0). The model string is client-supplied: it must be JSON-escaped
    so a quote cannot break the frame and a newline cannot end the SSE data
    line early.
    """

    @pytest.mark.parametrize("builder", _KEEPALIVE_BUILDERS)
    @pytest.mark.parametrize(
        "model",
        [
            'GLM-5.3-Flash-oQ4e "quoted"',
            "back\\slash",
            "a\nb\r\x00",
            "unicode-é",
            '","model":"injected',
        ],
    )
    def test_frame_uses_given_model(self, builder, model):
        import omlx.server as server

        frame = getattr(server, builder)("stream-id", model)
        assert frame.startswith("data: ")
        assert frame.endswith("\n\n")
        body = frame.removeprefix("data: ")[:-2]
        assert "\n" not in body and "\r" not in body
        payload = json.loads(body)
        assert payload["id"] == "stream-id"
        assert payload["model"] == model

    @pytest.mark.parametrize("builder", _KEEPALIVE_BUILDERS)
    def test_frame_stamps_creation_time(self, builder):
        import omlx.server as server

        before = int(time.time())
        frame = getattr(server, builder)("stream-id", "test-model")
        after = int(time.time())
        payload = json.loads(frame.removeprefix("data: ").strip())
        assert isinstance(payload["created"], int)
        assert before <= payload["created"] <= after


class TestStreamingRoutesShareKeepaliveIdentity:
    """Every frame of a chunk-mode stream shares one id and ``request.model``.

    The routes build the keepalive frame themselves, apart from the real
    chunks, so the helper tests above cannot see a call site that skips the
    rewrite (the static frame carries the sentinel id and model) or passes the
    wrong model. The requested alias resolves to a different pool id here, as
    an exposed profile alias does, so a call site that passes the resolved id
    instead of ``request.model`` (which every real chunk carries) fails too.
    """

    REQUESTED = "test-alias:instruct"
    RESOLVED = "test-model"

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient

        from omlx.server import ServerState, app
        from omlx.settings import GlobalSettings
        from tests.integration.test_e2e_streaming import (
            MockBaseEngine,
            MockEnginePool,
        )

        requested, resolved = self.REQUESTED, self.RESOLVED

        class AliasPool(MockEnginePool):
            def resolve_model_id(self, model_id_or_alias, settings_manager=None):
                if model_id_or_alias == requested:
                    return resolved
                return model_id_or_alias

        state = ServerState()
        state.engine_pool = AliasPool(MockBaseEngine(resolved))
        state.default_model = resolved
        state.global_settings = GlobalSettings()
        state.global_settings.server.sse_keepalive_mode = "chunk"
        with patch("omlx.server._server_state", state):
            yield TestClient(app)

    @staticmethod
    def _events(response) -> list:
        assert response.status_code == 200
        frames = [
            line.removeprefix("data: ")
            for line in response.text.split("\n")
            if line.startswith("data: ")
        ]
        assert frames[-1] == "[DONE]"
        # Parse strictly: a frame that fails to parse must fail the test, not
        # silently vanish from the identity check.
        events = [json.loads(frame) for frame in frames[:-1]]
        assert len(events) >= 2
        return events

    def _assert_one_identity(self, events, before, after):
        assert len({event["id"] for event in events}) == 1
        assert {event["model"] for event in events} == {self.REQUESTED}
        assert before <= events[0]["created"] <= after

    def test_chat_completion_stream(self, client):
        before = int(time.time())
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": self.REQUESTED,
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
        after = int(time.time())
        events = self._events(response)
        # The first frame is the chunk-mode keepalive, not the role chunk.
        assert events[0]["choices"][0]["delta"] == {
            "role": "assistant",
            "content": "",
        }
        self._assert_one_identity(events, before, after)

    def test_completion_stream(self, client):
        before = int(time.time())
        response = client.post(
            "/v1/completions",
            json={
                "model": self.REQUESTED,
                "prompt": "Once upon a time",
                "stream": True,
            },
        )
        after = int(time.time())
        events = self._events(response)
        # The first frame is the chunk-mode keepalive, not generated text.
        assert events[0]["object"] == "text_completion"
        assert events[0]["choices"][0]["text"] == ""
        assert any(event["choices"][0]["text"] for event in events[1:])
        self._assert_one_identity(events, before, after)


class TestChatKeepaliveCarriesRole:
    """Every chat keepalive delta must carry ``role: assistant``.

    The chunk-form keepalive is the first SSE event of every stream, and some
    accumulators type the whole stream from the first chunk's role.
    LangChain.js builds a generic ChatMessageChunk when the role is absent and
    then discards all tool_call_chunks when the real AI chunks merge into it,
    so streamed tool calls are silently lost (#2074, n8n AI Agent workflows).
    """

    def _first_chunk_role(self, frame: str):
        # Mirror the accumulator rule: the stream's type is decided by the
        # first chunk's delta.role alone.
        payload = json.loads(frame.removeprefix("data: ").strip())
        return payload["choices"][0]["delta"].get("role")

    def test_static_sentinel_frame_carries_assistant_role(self):
        from omlx.server import _KEEPALIVE_CHAT_CHUNK

        assert self._first_chunk_role(_KEEPALIVE_CHAT_CHUNK) == "assistant"

    def test_id_sharing_frame_carries_assistant_role(self):
        from omlx.server import _chat_keepalive_chunk

        assert (
            self._first_chunk_role(_chat_keepalive_chunk("chatcmpl-x", "test-model"))
            == "assistant"
        )


class TestResolveKeepalive:
    """Tests for _resolve_keepalive helper that maps settings to wire format."""

    def _set_mode(self, mode: str):
        from omlx.server import _server_state

        if _server_state.global_settings is None:
            pytest.skip("global_settings not initialized")
        _server_state.global_settings.server.sse_keepalive_mode = mode

    def test_chunk_mode_returns_protocol_specific_frames(self):
        from omlx.server import (
            _KEEPALIVE_ANTHROPIC_PING,
            _KEEPALIVE_CHAT_CHUNK,
            _KEEPALIVE_COMPLETION_CHUNK,
            _resolve_keepalive,
            _server_state,
        )

        if _server_state.global_settings is None:
            pytest.skip("global_settings not initialized")
        original = _server_state.global_settings.server.sse_keepalive_mode
        try:
            self._set_mode("chunk")
            assert _resolve_keepalive("openai_chat") == _KEEPALIVE_CHAT_CHUNK
            assert (
                _resolve_keepalive("openai_completion") == _KEEPALIVE_COMPLETION_CHUNK
            )
            assert _resolve_keepalive("anthropic") == _KEEPALIVE_ANTHROPIC_PING
            # Responses keepalives require per-stream identity and ordering.
            assert _resolve_keepalive("openai_responses") is None
            assert callable(
                _resolve_keepalive(
                    "openai_responses", responses_state=_ResponsesStreamState()
                )
            )
        finally:
            _server_state.global_settings.server.sse_keepalive_mode = original

    def test_comment_mode_returns_legacy_comment(self):
        from omlx.server import _KEEPALIVE_COMMENT, _resolve_keepalive, _server_state

        if _server_state.global_settings is None:
            pytest.skip("global_settings not initialized")
        original = _server_state.global_settings.server.sse_keepalive_mode
        try:
            self._set_mode("comment")
            for protocol in (
                "openai_chat",
                "openai_completion",
                "anthropic",
                "openai_responses",
            ):
                assert _resolve_keepalive(protocol) == _KEEPALIVE_COMMENT
        finally:
            _server_state.global_settings.server.sse_keepalive_mode = original

    def test_off_mode_returns_none(self):
        from omlx.server import _resolve_keepalive, _server_state

        if _server_state.global_settings is None:
            pytest.skip("global_settings not initialized")
        original = _server_state.global_settings.server.sse_keepalive_mode
        try:
            self._set_mode("off")
            for protocol in (
                "openai_chat",
                "openai_completion",
                "anthropic",
                "openai_responses",
            ):
                assert _resolve_keepalive(protocol) is None
        finally:
            _server_state.global_settings.server.sse_keepalive_mode = original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,error_type", [(400, "invalid_request_error"), (500, "server_error")]
)
async def test_json_keepalive_preserves_http_error_after_first_byte(
    status_code, error_type
):
    result = asyncio.get_running_loop().create_future()
    stream = _with_json_keepalive(None, result)
    assert await anext(stream) == " "
    result.set_exception(
        HTTPException(status_code=status_code, detail="Request failed")
    )

    chunks = [chunk async for chunk in stream]
    assert json.loads("".join(chunks)) == {
        "error": {
            "message": "Request failed",
            "type": error_type,
            "param": None,
            "code": None,
        }
    }


def _event(frame):
    return json.loads(frame.split("data: ", 1)[1])


@pytest.fixture
def responses_route(monkeypatch):
    ready = asyncio.Event()
    closed = asyncio.Event()
    started = asyncio.Event()
    requests = []
    finish = asyncio.Event()
    finish.set()
    output = GenerationOutput(
        text="Hello", new_text="Hello", prompt_tokens=10, completion_tokens=1
    )
    engine = SimpleNamespace(
        tokenizer=None,
        model_type="llama",
        unsupported_request_fields=(),
        start=AsyncMock(),
        count_chat_tokens=lambda *args, **kwargs: 10,
        preflight_chat=AsyncMock(),
        failure=None,
    )

    async def stream_chat(**kwargs):
        try:
            started.set()
            await ready.wait()
            if engine.failure:
                raise engine.failure
            yield output
            await finish.wait()
        finally:
            closed.set()

    engine.stream_chat = stream_chat
    monkeypatch.setattr(server, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(server, "get_server_metrics", Mock(return_value=Mock()))
    monkeypatch.setattr(
        server._server_state,
        "engine_pool",
        SimpleNamespace(
            get_entry=lambda _: None, resolve_model_id=lambda model, settings: model
        ),
    )
    for name in ("settings_manager", "mcp_manager", "oq_manager"):
        monkeypatch.setattr(server._server_state, name, None)
    release = AsyncMock()
    monkeypatch.setattr(server._LLMEngineLease, "release", release)

    # Exercise the route's actual wrapper selection with short test intervals.
    wrap = server._with_sse_keepalive

    def fast_keepalive(generator, **kwargs):
        return wrap(generator, interval=0.01, disconnect_poll=0.01, **kwargs)

    monkeypatch.setattr(server, "_with_sse_keepalive", fast_keepalive)

    async def create(mode="chunk", **kwargs):
        settings = GlobalSettings()
        settings.server.sse_keepalive_mode = mode
        monkeypatch.setattr(
            server._server_state, "global_settings", settings if mode else None
        )
        request = ResponsesRequest(
            model="test-model", input="Hello", stream=True, store=False, **kwargs
        )
        http_request = SimpleNamespace(
            headers={}, scope={}, is_disconnected=AsyncMock(return_value=False)
        )
        requests.append(http_request)
        response = await server.create_response(request, http_request, True)
        return response.body_iterator

    return SimpleNamespace(
        create=create,
        ready=ready,
        closed=closed,
        output=output,
        engine=engine,
        release=release,
        finish=finish,
        started=started,
        requests=requests,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chunk", None])
async def test_prefill_emits_response_events_before_model_output(
    responses_route, mode
):
    route = responses_route
    stream = await route.create(mode)
    try:
        events = [_event(await anext(stream)), _event(await anext(stream))]
        assert [e["type"] for e in events] == [
            "response.created",
            "response.in_progress",
        ]
        # No model token can arrive until ready is set. Require multiple real
        # data events, rather than comments ignored by event-level idle timers.
        for _ in range(2):
            events.append(_event(await asyncio.wait_for(anext(stream), timeout=1)))
        assert not route.ready.is_set()
        initial = events[0]["response"]
        for event in events[1:]:
            assert event["type"] == "response.in_progress"
            assert event["response"] == initial
            assert event["response"]["output"] == []
        route.ready.set()
        events.extend([_event(frame) async for frame in stream])
    finally:
        await stream.aclose()

    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    terminal = events[-1]
    assert terminal["type"] == "response.completed"
    assert terminal["response"]["id"] == initial["id"]
    assert terminal["response"]["model"] == "test-model"
    assert terminal["response"]["output"][0]["content"][0]["text"] == "Hello"
    assert terminal["response"]["usage"]["output_tokens"] == 1
    assert route.closed.is_set()
    route.release.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["comment", "off"])
async def test_responses_preserve_comment_and_off_modes(responses_route, mode):
    route = responses_route
    stream = await route.create(mode)
    timer = asyncio.get_running_loop().call_later(0.05, route.ready.set)
    try:
        frames = await asyncio.wait_for(_collect(stream), timeout=1)
    finally:
        timer.cancel()
        await stream.aclose()
    comments = [f for f in frames if f.startswith(":")]
    assert bool(comments) == (mode == "comment")
    events = [_event(f) for f in frames if not f.startswith(":")]
    assert sum(e["type"] == "response.in_progress" for e in events) == 1
    assert events[0]["type"] == "response.created"
    assert events[-1]["type"] == "response.completed"
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))


@pytest.mark.asyncio
async def test_cancel_during_prefill_closes_engine_and_releases_lease(responses_route):
    route = responses_route
    stream = await route.create()
    try:
        await anext(stream)  # response.created
        await anext(stream)  # initial response.in_progress
        heartbeat = _event(await asyncio.wait_for(anext(stream), timeout=1))
        assert heartbeat["type"] == "response.in_progress"
        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        await stream.aclose()
    assert route.closed.is_set()
    route.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_prefill_failure_after_keepalive_keeps_response_identity(responses_route):
    route = responses_route
    route.engine.failure = RuntimeError("prefill failed")
    stream = await route.create()
    try:
        events = [_event(await anext(stream)), _event(await anext(stream))]
        events.append(_event(await asyncio.wait_for(anext(stream), timeout=1)))
        route.ready.set()
        events.extend([_event(frame) async for frame in stream])
    finally:
        await stream.aclose()
    assert events[-1]["type"] == "response.failed"
    assert events[-1]["response"]["id"] == events[0]["response"]["id"]
    assert events[-1]["response"]["error"]["message"] == "prefill failed"
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    assert route.closed.is_set()
    route.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_failure_during_disconnect_poll_cannot_overtake_keepalive(
    responses_route,
):
    route = responses_route
    route.engine.failure = RuntimeError("prefill failed during disconnect check")
    stream = await route.create()

    async def is_disconnected():
        if route.started.is_set():
            route.ready.set()
            # Let the in-flight __anext__ produce response.failed while the
            # wrapper is awaiting its disconnect poll, before its next tick.
            await asyncio.sleep(0)
        return False

    route.requests[0].is_disconnected = is_disconnected
    try:
        events = [
            _event(frame) for frame in await asyncio.wait_for(_collect(stream), 1)
        ]
    finally:
        await stream.aclose()
    assert events[-1]["type"] == "response.failed"
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))


@pytest.mark.asyncio
async def test_no_empty_response_snapshot_after_output_starts(responses_route):
    route = responses_route
    route.finish.clear()
    stream = await route.create()
    pending = None
    try:
        await anext(stream)
        await anext(stream)
        assert (
            _event(await asyncio.wait_for(anext(stream), 1))["type"]
            == "response.in_progress"
        )
        route.ready.set()
        while _event(await anext(stream))["type"] != "response.output_text.delta":
            pass
        pending = asyncio.create_task(anext(stream))
        done, _ = await asyncio.wait({pending}, timeout=0.05)
        assert not done, "Empty response snapshot emitted after output started"
        route.finish.set()
        assert (
            _event(await asyncio.wait_for(pending, 1))["type"]
            == "response.output_text.done"
        )
        events = [_event(frame) async for frame in stream]
        assert all(e["type"] != "response.in_progress" for e in events)
        assert events[-1]["type"] == "response.completed"
    finally:
        route.finish.set()
        if pending is not None and not pending.done():
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,request_kwargs,chunk_text",
    [
        (
            "buffered_json",
            {"text": {"format": {"type": "json_object"}}},
            '{"ok": true}',
        ),
        (
            "buffered_tools",
            {
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ]
            },
            "Checking weather",
        ),
    ],
)
async def test_keepalive_continues_during_buffered_generation(
    responses_route, monkeypatch, case, request_kwargs, chunk_text
):
    route = responses_route
    route.finish.clear()
    first_processed = asyncio.Event()
    if case == "buffered_tools":
        monkeypatch.setattr(
            server,
            "_create_stream_tool_filters",
            lambda *args, **kwargs: (None, None, False),
        )

    async def buffered_stream_chat(**kwargs):
        try:
            route.started.set()
            await route.ready.wait()
            yield GenerationOutput(
                text=chunk_text,
                new_text=chunk_text,
                prompt_tokens=10,
                completion_tokens=1,
            )
            first_processed.set()
            await route.finish.wait()
        finally:
            route.closed.set()

    route.engine.stream_chat = buffered_stream_chat
    stream = await route.create(**request_kwargs)
    pending = None
    try:
        events = [_event(await anext(stream)), _event(await anext(stream))]
        assert [e["type"] for e in events] == [
            "response.created",
            "response.in_progress",
        ]
        route.ready.set()
        pending = asyncio.create_task(anext(stream))
        await asyncio.wait_for(first_processed.wait(), timeout=1)
        hb = _event(await asyncio.wait_for(pending, timeout=1))
        pending = None
        assert hb["type"] == "response.in_progress"
        assert hb["response"]["output"] == []
        events.append(hb)
        hb2 = _event(await asyncio.wait_for(anext(stream), timeout=1))
        assert hb2["type"] == "response.in_progress"
        assert hb2["response"]["output"] == []
        events.append(hb2)
        route.finish.set()
        events.extend([_event(frame) async for frame in stream])
    finally:
        route.finish.set()
        if pending is not None and not pending.done():
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        await stream.aclose()

    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    terminal = events[-1]
    assert terminal["type"] == "response.completed"
    assert terminal["response"]["output"][0]["content"][0]["text"] == chunk_text
    assert route.closed.is_set()
    route.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_keepalive_stops_when_reasoning_opens_before_buffered_json(
    responses_route,
):
    route = responses_route
    route.finish.clear()
    json_buffered = asyncio.Event()

    async def reasoning_then_json_stream_chat(**kwargs):
        try:
            route.started.set()
            await route.ready.wait()
            yield GenerationOutput(
                text="<think>plan</think>",
                new_text="<think>plan</think>",
                prompt_tokens=10,
                completion_tokens=1,
            )
            yield GenerationOutput(
                text='<think>plan</think>{"ok": ',
                new_text='{"ok": ',
                prompt_tokens=10,
                completion_tokens=2,
            )
            json_buffered.set()
            await route.finish.wait()
            yield GenerationOutput(
                text='<think>plan</think>{"ok": true}',
                new_text="true}",
                prompt_tokens=10,
                completion_tokens=3,
            )
        finally:
            route.closed.set()

    route.engine.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
    route.engine.stream_chat = reasoning_then_json_stream_chat
    stream = await route.create(text={"format": {"type": "json_object"}})
    pending = None
    try:
        events = [_event(await anext(stream)), _event(await anext(stream))]
        assert [e["type"] for e in events] == [
            "response.created",
            "response.in_progress",
        ]
        route.ready.set()
        while True:
            ev = _event(await asyncio.wait_for(anext(stream), timeout=1))
            events.append(ev)
            if ev["type"] == "response.reasoning_summary_text.delta":
                break
        pending = asyncio.create_task(anext(stream))
        await asyncio.wait_for(json_buffered.wait(), timeout=1)
        done, _ = await asyncio.wait({pending}, timeout=0.05)
        assert not done, "Empty response snapshot emitted after reasoning item opened"
        route.finish.set()
        first_after = _event(await asyncio.wait_for(pending, timeout=1))
        events.append(first_after)
        tail = [_event(frame) async for frame in stream]
        events.extend(tail)
        assert all(e["type"] != "response.in_progress" for e in [first_after, *tail])
    finally:
        route.finish.set()
        if pending is not None and not pending.done():
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        await stream.aclose()

    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    terminal = events[-1]
    assert terminal["type"] == "response.completed"
    output_types = [item["type"] for item in terminal["response"]["output"]]
    assert output_types == ["reasoning", "message"]
    assert terminal["response"]["output"][0]["summary"][0]["text"] == "plan"
    assert terminal["response"]["output"][1]["content"][0]["text"] == '{"ok": true}'
    assert route.closed.is_set()
    route.release.assert_awaited_once()


class TestStreamLifecycleProtocolFraming:
    """Protocol-aware SSE and JSON error framing via omlx.api.stream_lifecycle."""

    @pytest.mark.asyncio
    async def test_sse_keepalive_anthropic_emits_native_error_without_done(self):
        from omlx.api.stream_lifecycle import StreamProtocol

        async def failing_gen():
            yield 'event: message_start\ndata: {"type":"message_start"}\n\n'
            raise RuntimeError("anthropic backend failure")

        chunks = await _collect(
            _with_sse_keepalive(
                failing_gen(),
                keepalive_chunk=None,
                protocol=StreamProtocol.ANTHROPIC,
            )
        )
        assert not any("[DONE]" in chunk for chunk in chunks)
        assert not any(chunk.startswith("event: message_stop\n") for chunk in chunks)
        assert chunks[-1].startswith("event: error\n")
        error_payload = json.loads(chunks[-1].split("data: ", 1)[1])
        assert error_payload == {
            "type": "error",
            "error": {
                "type": "api_error",
                "message": "anthropic backend failure",
            },
        }

    @pytest.mark.asyncio
    async def test_sse_keepalive_anthropic_closes_open_block_on_escaped_exception(self):
        from omlx.api.stream_lifecycle import AnthropicStreamState, StreamProtocol

        state = AnthropicStreamState()

        async def failing_gen():
            yield 'event: message_start\ndata: {"type":"message_start"}\n\n'
            state.open_block("thinking")
            yield 'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
            raise RuntimeError("keepalive escaped failure")

        chunks = await _collect(
            _with_sse_keepalive(
                failing_gen(),
                keepalive_chunk=None,
                protocol=StreamProtocol.ANTHROPIC,
                anthropic_state=state,
            )
        )
        assert not any("[DONE]" in chunk for chunk in chunks)
        assert not any(chunk.startswith("event: message_stop\n") for chunk in chunks)
        assert chunks[-2].startswith("event: content_block_stop\n")
        stop_payload = json.loads(chunks[-2].split("data: ", 1)[1])
        assert stop_payload == {"type": "content_block_stop", "index": 0}
        assert chunks[-1].startswith("event: error\n")
        error_payload = json.loads(chunks[-1].split("data: ", 1)[1])
        assert error_payload == {
            "type": "error",
            "error": {
                "type": "api_error",
                "message": "keepalive escaped failure",
            },
        }
        assert state.open_block_type is None

    @pytest.mark.asyncio
    async def test_sse_keepalive_responses_emits_response_failed_without_done(self):
        from omlx.api.stream_lifecycle import StreamProtocol

        state = _ResponsesStreamState(
            sequence_number=2,
            response={"id": "resp_123", "object": "response", "model": "test-model", "output": []},
            prefilling=True,
        )

        async def failing_gen():
            if True:
                raise RuntimeError("responses backend failure")
            yield ""

        chunks = await _collect(
            _with_sse_keepalive(
                failing_gen(),
                keepalive_chunk=None,
                protocol=StreamProtocol.OPENAI_RESPONSES,
                responses_state=state,
            )
        )
        assert len(chunks) == 1
        assert "[DONE]" not in chunks[0]
        assert chunks[0].startswith("event: response.failed\n")
        payload = _event(chunks[0])
        assert payload["type"] == "response.failed"
        assert payload["sequence_number"] == 3
        assert payload["response"]["id"] == "resp_123"
        assert payload["response"]["status"] == "failed"
        assert payload["response"]["error"] == {
            "code": "server_error",
            "message": "responses backend failure",
        }
        assert state.prefilling is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc,expected_error_type",
        [
            (HTTPException(status_code=400, detail="Bad prompt"), "invalid_request_error"),
            (HTTPException(status_code=500, detail="Internal failure"), "api_error"),
            (RuntimeError("Unexpected crash"), "api_error"),
        ],
    )
    async def test_slow_anthropic_json_keepalive_emits_anthropic_error_envelope(
        self, monkeypatch, exc, expected_error_type
    ):
        monkeypatch.setattr(server, "_json_keepalive_mode", lambda: "space")
        monkeypatch.setattr(server, "_JSON_KEEPALIVE_GRACE_S", 0.01)

        class _AnthropicRequest:
            url = SimpleNamespace(path="/v1/messages")

            async def is_disconnected(self):
                return False

        async def slow_fail():
            await asyncio.sleep(0.05)
            raise exc

        response = await server._json_response_or_keepalive(
            _AnthropicRequest(), slow_fail()
        )
        assert isinstance(response, server.StreamingResponse)
        chunks = [chunk async for chunk in response.body_iterator]
        assert chunks[0] == " "
        body = json.loads("".join(chunks))
        assert body["type"] == "error"
        assert body["error"]["type"] == expected_error_type

    def test_format_sse_error_frames_covers_all_protocols_and_exceptions(self):
        from omlx.api.stream_lifecycle import (
            StreamProtocol,
            format_sse_error_frames,
        )
        from omlx.exceptions import PrefillMemoryExceededError, RequestAbortedError

        prefill_err = PrefillMemoryExceededError(
            message="Prompt too large", request_id="r1", estimated_bytes=200, limit_bytes=100
        )
        abort_err = RequestAbortedError("Model unloading", request_id="r2")
        http_err = HTTPException(status_code=503, detail="Overloaded")

        # Anthropic: single event: error when no block is open, never message_stop or [DONE]
        for exc, expected_type in (
            (prefill_err, "invalid_request_error"),
            (abort_err, "api_error"),
            (http_err, "overloaded_error"),
            (HTTPException(status_code=403, detail="Forbidden"), "permission_error"),
            (HTTPException(status_code=413, detail="Too large"), "request_too_large"),
            (HTTPException(status_code=529, detail="Overloaded"), "overloaded_error"),
        ):
            frames = format_sse_error_frames(StreamProtocol.ANTHROPIC, exc)
            assert len(frames) == 1
            assert not any("[DONE]" in f for f in frames)
            assert not any(f.startswith("event: message_stop\n") for f in frames)
            payload = json.loads(frames[0].split("data: ", 1)[1])
            assert payload["type"] == "error"
            assert payload["error"]["type"] == expected_type
            assert set(payload["error"].keys()) == {"type", "message"}

        # Anthropic with open block: content_block_stop followed by event: error, no message_stop
        from omlx.api.stream_lifecycle import AnthropicStreamState

        for block_type, block_idx in (("thinking", 0), ("text", 1)):
            anth_state = AnthropicStreamState(
                block_index=block_idx, open_block_type=block_type
            )
            frames = format_sse_error_frames(
                StreamProtocol.ANTHROPIC, abort_err, anthropic_state=anth_state
            )
            assert len(frames) == 2
            assert frames[0].startswith("event: content_block_stop\n")
            assert json.loads(frames[0].split("data: ", 1)[1]) == {
                "type": "content_block_stop",
                "index": block_idx,
            }
            assert frames[1].startswith("event: error\n")
            assert json.loads(frames[1].split("data: ", 1)[1]) == {
                "type": "error",
                "error": {"type": "api_error", "message": "Model unloading"},
            }
            assert anth_state.open_block_type is None

        # Responses: always single response.failed frame, never [DONE]
        state = _ResponsesStreamState(sequence_number=0)
        for idx, (exc, expected_code) in enumerate(
            (
                (prefill_err, "prefill_memory_exceeded"),
                (abort_err, "request_aborted"),
                (http_err, "server_error"),
            ),
            start=1,
        ):
            frames = format_sse_error_frames(
                StreamProtocol.OPENAI_RESPONSES, exc, responses_state=state
            )
            assert len(frames) == 1
            assert "[DONE]" not in frames[0]
            payload = _event(frames[0])
            assert payload["type"] == "response.failed"
            assert payload["sequence_number"] == idx
            assert payload["response"]["error"]["code"] == expected_code

        # OpenAI chat & completion: error chunk + [DONE]
        for proto in (StreamProtocol.OPENAI_CHAT, StreamProtocol.OPENAI_COMPLETION):
            frames = format_sse_error_frames(proto, abort_err)
            assert len(frames) == 2
            assert frames[1] == "data: [DONE]\n\n"
            payload = json.loads(frames[0].removeprefix("data: ").strip())
            assert payload["error"]["message"] == "Model unloading"

    @pytest.mark.parametrize(
        "status_code,expected_type",
        [
            (400, "invalid_request_error"),
            (401, "authentication_error"),
            (403, "permission_error"),
            (404, "not_found_error"),
            (413, "request_too_large"),
            (429, "rate_limit_error"),
            (500, "api_error"),
            (503, "overloaded_error"),
            (529, "overloaded_error"),
        ],
    )
    def test_anthropic_status_mapping_and_error_body_have_no_openai_keys(
        self, status_code, expected_type
    ):
        from omlx.api.stream_lifecycle import (
            StreamProtocol,
            anthropic_error_body,
            error_body_for_protocol,
            status_to_anthropic_error_type,
        )

        assert status_to_anthropic_error_type(status_code) == expected_type
        expected_body = {
            "type": "error",
            "error": {"type": expected_type, "message": "boom"},
        }
        assert anthropic_error_body("boom", status_code) == expected_body
        assert (
            error_body_for_protocol(
                StreamProtocol.ANTHROPIC,
                "boom",
                status_code,
                param="messages",
                code="some_code",
            )
            == expected_body
        )

    def test_format_error_helpers_preserve_invalid_request_and_queue_full(self):
        from omlx.api.stream_lifecycle import (
            StreamProtocol,
            format_json_error_body,
            format_openai_sse_error_body,
            format_sse_error_frames,
        )
        from omlx.exceptions import InvalidRequestError, SchedulerQueueFullError

        invalid_err = InvalidRequestError("bad bias", field="logit_bias")
        queue_err = SchedulerQueueFullError(current_depth=8, max_depth=8)
        rate_err = HTTPException(status_code=429, detail="Too many requests")
        rate_err.code = "rate_limit_exceeded"

        invalid_body = format_openai_sse_error_body(invalid_err)
        assert invalid_body == {
            "error": {
                "message": "bad bias",
                "type": "invalid_request_error",
                "param": "logit_bias",
                "code": None,
            }
        }
        queue_body = format_openai_sse_error_body(queue_err)
        assert queue_body["error"]["type"] == "server_error"
        assert queue_body["error"]["code"] == "scheduler_queue_full"
        assert "8 >= 8" in queue_body["error"]["message"]

        rate_body = format_openai_sse_error_body(rate_err)
        assert rate_body == {
            "error": {
                "message": "Too many requests",
                "type": "rate_limit_error",
                "param": None,
                "code": "rate_limit_exceeded",
            }
        }
        assert format_openai_sse_error_body(RuntimeError("boom")) == {
            "error": {"message": "boom", "type": "server_error"}
        }

        json_invalid = format_json_error_body(StreamProtocol.OPENAI_CHAT, invalid_err)
        assert json_invalid["error"]["type"] == "invalid_request_error"
        assert json_invalid["error"]["param"] == "logit_bias"
        json_queue = format_json_error_body(StreamProtocol.ANTHROPIC, queue_err)
        assert json_queue["type"] == "error"
        assert json_queue["error"]["type"] == "api_error"
        assert json_queue["error"]["code"] == "scheduler_queue_full"

        anth_invalid = format_sse_error_frames(StreamProtocol.ANTHROPIC, invalid_err)
        assert json.loads(anth_invalid[0].split("data: ", 1)[1])["error"]["type"] == (
            "invalid_request_error"
        )
        anth_queue = format_sse_error_frames(StreamProtocol.ANTHROPIC, queue_err)
        assert json.loads(anth_queue[0].split("data: ", 1)[1])["error"]["type"] == (
            "api_error"
        )

        resp_state = _ResponsesStreamState(sequence_number=0)
        resp_invalid = _event(
            format_sse_error_frames(
                StreamProtocol.OPENAI_RESPONSES,
                invalid_err,
                responses_state=resp_state,
            )[0]
        )
        assert resp_invalid["response"]["error"]["code"] == "invalid_request_error"
        resp_queue = _event(
            format_sse_error_frames(
                StreamProtocol.OPENAI_RESPONSES,
                queue_err,
                responses_state=resp_state,
            )[0]
        )
        assert resp_queue["response"]["error"]["code"] == "scheduler_queue_full"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("endpoint", ["chat", "completion"])
    @pytest.mark.parametrize(
        ("exc_factory", "expected_type", "expected_param", "expected_code"),
        [
            (
                lambda: RequestAbortedError("Model unloading", request_id="r-abort"),
                "invalid_request_error",
                None,
                None,
            ),
            (
                lambda: HTTPException(status_code=429, detail="Rate limited"),
                "rate_limit_error",
                None,
                None,
            ),
            (
                lambda: __import__(
                    "omlx.exceptions", fromlist=["InvalidRequestError"]
                ).InvalidRequestError("Invalid bias", field="logit_bias"),
                "invalid_request_error",
                "logit_bias",
                None,
            ),
            (
                lambda: __import__(
                    "omlx.exceptions", fromlist=["SchedulerQueueFullError"]
                ).SchedulerQueueFullError(current_depth=4, max_depth=4),
                "server_error",
                None,
                "scheduler_queue_full",
            ),
        ],
    )
    async def test_openai_stream_generators_emit_typed_sse_errors(
        self,
        endpoint,
        exc_factory,
        expected_type,
        expected_param,
        expected_code,
    ):
        from omlx.api.openai_models import ChatCompletionRequest, CompletionRequest

        exc = exc_factory()

        class _FailingEngine:
            tokenizer = None

            async def stream_chat(self, *args, **kwargs):
                if False:
                    yield None
                raise exc

            async def stream_generate(self, *args, **kwargs):
                if False:
                    yield None
                raise exc

        engine = _FailingEngine()
        if endpoint == "chat":
            req = ChatCompletionRequest(
                model="test-model",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            chunks = await _collect(
                server.stream_chat_completion(
                    engine, [{"role": "user", "content": "hi"}], req
                )
            )
        else:
            req = CompletionRequest(model="test-model", prompt="hi", stream=True)
            chunks = await _collect(server.stream_completion(engine, "hi", req))

        assert chunks[-1] == "data: [DONE]\n\n"
        payload = json.loads(chunks[-2].removeprefix("data: ").strip())
        assert payload["error"]["type"] == expected_type
        assert payload["error"]["param"] == expected_param
        assert payload["error"]["code"] == expected_code
