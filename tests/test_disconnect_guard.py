# SPDX-License-Identifier: Apache-2.0
"""
Tests for _run_with_disconnect_guard in server module.

Tests cover:
- Normal completion returns result
- Client disconnect cancels task
- Fast completion has no overhead from polling
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import pytest

import omlx.server as server
from omlx.engine_pool import EngineEntry, EnginePool


class TestDisconnectGuard:
    """Tests for _run_with_disconnect_guard."""

    @pytest.fixture
    def mock_request_connected(self):
        """Mock HTTP request that stays connected."""
        request = AsyncMock()
        request.is_disconnected = AsyncMock(return_value=False)
        return request

    @pytest.fixture
    def mock_request_disconnects(self):
        """Mock HTTP request that disconnects after first check."""
        request = AsyncMock()
        request.is_disconnected = AsyncMock(side_effect=[False, True])
        return request

    @pytest.mark.asyncio
    async def test_normal_completion(self, mock_request_connected):
        """Test that normal completion returns result."""
        from omlx.server import _run_with_disconnect_guard

        async def fake_generate():
            return "result"

        result = await _run_with_disconnect_guard(
            mock_request_connected, fake_generate(), poll_interval=0.1
        )
        assert result == "result"

    @pytest.mark.asyncio
    async def test_disconnect_cancels_task(self, mock_request_disconnects):
        """Test that disconnect cancels the running task."""
        from omlx.server import _run_with_disconnect_guard

        cancel_detected = False

        async def slow_generate():
            nonlocal cancel_detected
            try:
                await asyncio.sleep(10)
                return "should not reach"
            except asyncio.CancelledError:
                cancel_detected = True
                raise

        result = await _run_with_disconnect_guard(
            mock_request_disconnects, slow_generate(), poll_interval=0.1
        )

        assert result is None  # Client disconnected
        assert cancel_detected  # Task was actually cancelled

    @pytest.mark.asyncio
    async def test_fast_completion_no_disconnect_check(self, mock_request_connected):
        """Test that fast completions finish without disconnect check."""
        from omlx.server import _run_with_disconnect_guard

        async def fast_generate():
            return "fast_result"

        result = await _run_with_disconnect_guard(
            mock_request_connected, fast_generate(), poll_interval=1.0
        )
        assert result == "fast_result"
        # Task completed before poll interval, so is_disconnected should not be called
        mock_request_connected.is_disconnected.assert_not_called()

    @pytest.mark.asyncio
    async def test_disconnect_during_long_generation(self):
        """Test disconnect detection during a long-running generation."""
        from omlx.server import _run_with_disconnect_guard

        call_count = 0

        async def delayed_disconnect():
            nonlocal call_count
            call_count += 1
            # Stay connected for 2 checks, then disconnect
            return call_count > 2

        mock_request = AsyncMock()
        mock_request.is_disconnected = delayed_disconnect

        async def slow_generate():
            await asyncio.sleep(10)
            return "should not reach"

        result = await _run_with_disconnect_guard(
            mock_request, slow_generate(), poll_interval=0.05
        )

        assert result is None
        assert call_count == 3  # Connected, connected, disconnected

    @pytest.mark.asyncio
    async def test_task_exception_propagates(self, mock_request_connected):
        """Test that task exceptions propagate correctly."""
        from omlx.server import _run_with_disconnect_guard

        async def failing_generate():
            raise ValueError("generation failed")

        with pytest.raises(ValueError, match="generation failed"):
            await _run_with_disconnect_guard(
                mock_request_connected, failing_generate(), poll_interval=0.1
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pending_unload", [False, True])
    async def test_stream_disconnect_releases_lease_with_pool_lock_held(
        self, pending_unload, monkeypatch
    ):
        """ASGI cancellation must not permanently pin the streamed model."""
        pool = EnginePool()
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        engine.scheduler = None
        engine._engine = None
        pool._entries["model"] = EngineEntry(
            model_id="model",
            model_path="/models/model",
            model_type="llm",
            engine_type="batched",
            estimated_size=1,
            engine=engine,
            last_access=1.0,
            in_use=1,
        )
        if pending_unload:
            pool._entries["model"].pending_unload_reason = "manual unload"
        unload = AsyncMock()
        lease = server._LLMEngineLease(model_id="model")

        async def blocked_stream():
            await anyio.sleep_forever()
            yield "unreachable"

        async def consume_stream():
            async for _ in server._release_after_stream(blocked_stream(), lease):
                pass

        monkeypatch.setattr(pool, "_unload_engine", unload)
        await pool._lock.acquire()
        try:
            with patch.object(server, "get_engine_pool", return_value=pool):
                async with anyio.create_task_group() as task_group:
                    task_group.start_soon(consume_stream)
                    await anyio.sleep(0.01)
                    task_group.cancel_scope.cancel()

            assert lease.released is True
            assert pool._entries["model"].in_use == int(pending_unload)
            if pending_unload:
                assert len(pool._lease_release_tasks) == 1
        finally:
            pool._lock.release()

        await pool._drain_lease_release_tasks()

        assert pool._entries["model"].in_use == 0
        if pending_unload:
            unload.assert_awaited_once_with("model")
        else:
            unload.assert_not_awaited()
            assert pool._find_lru_victim() == "model"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["normal", "disconnect", "exception"])
    async def test_release_after_stream_closes_generator_before_lease_release(
        self, mode
    ):
        """Wrapped generator must finish aclose() before lease.release() runs."""
        events: list[str] = []
        started = asyncio.Event()

        class _TrackingLease:
            async def release(self):
                events.append("lease.release")

        async def wrapped_gen():
            try:
                events.append("gen.start")
                started.set()
                if mode == "normal":
                    yield "data: ok\n\n"
                elif mode == "exception":
                    yield "data: first\n\n"
                    raise RuntimeError("boom")
                else:
                    yield "data: first\n\n"
                    await anyio.sleep_forever()
            finally:
                await anyio.sleep(0.01)
                events.append("gen.closed")

        stream = server._release_after_stream(wrapped_gen(), _TrackingLease())
        if mode == "normal":
            chunks = [chunk async for chunk in stream]
            assert chunks == ["data: ok\n\n"]
        elif mode == "exception":
            with pytest.raises(RuntimeError, match="boom"):
                async for _ in stream:
                    pass
        else:
            async def consume():
                try:
                    async for _ in stream:
                        await anyio.sleep_forever()
                finally:
                    await stream.aclose()

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(consume)
                await started.wait()
                await anyio.sleep(0.01)
                task_group.cancel_scope.cancel()

        assert "gen.closed" in events
        assert "lease.release" in events
        assert events.index("gen.closed") < events.index("lease.release")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reason,expected_status",
        [("manual unload", 409), ("hard memory pressure", 507)],
    )
    async def test_precommit_lease_abort_returns_http_status_before_streaming_response(
        self, reason, expected_status
    ):
        """Pre-commit lease abort must raise HTTP 409/507 before StreamingResponse starts."""
        from types import SimpleNamespace
        from fastapi import HTTPException

        class _AbortingLease:
            def __init__(self):
                self.released = False

            def abort_reason(self):
                return reason

            async def release(self):
                self.released = True

        async def never_runs():
            yield "data: should-not-run\n\n"

        http_request = SimpleNamespace(
            headers={},
            scope={},
            url=SimpleNamespace(path="/v1/chat/completions"),
            is_disconnected=AsyncMock(return_value=False),
        )
        engine = SimpleNamespace(supports_request_scoped_abort=False)

        with pytest.raises(HTTPException) as exc_info:
            await server._streaming_sse_response(
                never_runs(),
                http_request,
                engine,
                _AbortingLease(),
                "req-abort-sse",
                keepalive_chunk=None,
            )
        assert exc_info.value.status_code == expected_status

        lease_json = _AbortingLease()

        async def slow_json():
            await asyncio.sleep(10)
            return '{"ok": true}'

        with pytest.raises(HTTPException) as exc_info_json:
            await server._json_response_or_keepalive(
                http_request, slow_json(), lease=lease_json
            )
        assert exc_info_json.value.status_code == expected_status
        assert lease_json.released is True

    @pytest.mark.asyncio
    async def test_completion_stream_disconnect_closes_engine_stream_generate(self):
        """Disconnecting during /v1/completions must aclose() engine.stream_generate()."""
        from types import SimpleNamespace
        from omlx.api.openai_models import CompletionRequest
        from omlx.engine.base import GenerationOutput

        closed = asyncio.Event()
        yielded = asyncio.Event()

        async def fake_stream_generate(**kwargs):
            try:
                yield GenerationOutput(
                    text="hi", new_text="hi", prompt_tokens=3, completion_tokens=1
                )
                yielded.set()
                await anyio.sleep_forever()
            finally:
                closed.set()

        engine = SimpleNamespace(
            tokenizer=None,
            model_type="llama",
            stream_generate=fake_stream_generate,
        )
        request = CompletionRequest(model="test-model", prompt="Hello", stream=True)
        lease = MagicMock()
        lease.release = AsyncMock()
        lease.abort_reason = MagicMock(return_value=None)

        stream = server._release_after_stream(
            server.stream_completion(engine, "Hello", request),
            lease,
        )

        async def consume():
            async for _ in stream:
                pass

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(consume)
            await yielded.wait()
            task_group.cancel_scope.cancel()

        assert closed.is_set()
        lease.release.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_completion_multi_prompt_stream_disconnect_closes_all_engine_iterators(
        self,
    ):
        """Cancelling a multi-prompt /v1/completions stream must aclose() every iterator."""
        from types import SimpleNamespace

        from omlx.api.openai_models import CompletionRequest
        from omlx.engine.base import GenerationOutput

        prompts = ["Hello 0", "Hello 1", "Hello 2"]
        closed_prompts: set[str] = set()
        yielded_prompts: set[str] = set()
        all_yielded = asyncio.Event()

        async def fake_stream_generate(**kwargs):
            prompt = kwargs["prompt"]
            try:
                yield GenerationOutput(
                    text=f"hi-{prompt}",
                    new_text=f"hi-{prompt}",
                    prompt_tokens=3,
                    completion_tokens=1,
                )
                yielded_prompts.add(prompt)
                if len(yielded_prompts) == len(prompts):
                    all_yielded.set()
                await anyio.sleep_forever()
            finally:
                closed_prompts.add(prompt)

        engine = SimpleNamespace(
            tokenizer=None,
            model_type="llama",
            stream_generate=fake_stream_generate,
        )
        request = CompletionRequest(model="test-model", prompt=prompts, stream=True)
        lease = MagicMock()
        lease.release = AsyncMock()
        lease.abort_reason = MagicMock(return_value=None)

        stream = server._release_after_stream(
            server.stream_completion(engine, prompts, request),
            lease,
        )

        async def consume():
            async for _ in stream:
                pass

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(consume)
            await asyncio.wait_for(all_yielded.wait(), timeout=2.0)
            task_group.cancel_scope.cancel()

        assert closed_prompts == set(prompts)
        lease.release.assert_awaited_once()
