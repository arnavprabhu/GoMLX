# SPDX-License-Identifier: Apache-2.0
"""Unified protocol-aware streaming lifecycle and error framing."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import StrEnum

import anyio
from fastapi import HTTPException

from .._distribution import PRODUCT_NAME
from ..exceptions import (
    DecodeMemoryExceededError,
    InvalidRequestError,
    PrefillMemoryAbortedError,
    PrefillMemoryExceededError,
    RequestAbortedError,
    SchedulerQueueFullError,
)
from .anthropic_utils import create_content_block_stop_event, create_error_event
from .responses_utils import format_sse_event


class StreamProtocol(StrEnum):
    """Canonical streaming API protocols supported by oMLX."""

    OPENAI_CHAT = "openai_chat"
    OPENAI_COMPLETION = "openai_completion"
    ANTHROPIC = "anthropic"
    OPENAI_RESPONSES = "openai_responses"
    OLLAMA_NDJSON = "ollama_ndjson"


STREAM_PROTOCOLS: dict[str, StreamProtocol] = {
    protocol.value: protocol for protocol in StreamProtocol
}


def protocol_for_path(path: str | None) -> StreamProtocol:
    """Infer the streaming protocol from an HTTP route path."""
    if not path:
        return StreamProtocol.OPENAI_CHAT
    if path.startswith("/v1/messages"):
        return StreamProtocol.ANTHROPIC
    if path.startswith("/v1/responses"):
        return StreamProtocol.OPENAI_RESPONSES
    if path.startswith("/v1/completions"):
        return StreamProtocol.OPENAI_COMPLETION
    if path in ("/api/chat", "/api/generate"):
        return StreamProtocol.OLLAMA_NDJSON
    return StreamProtocol.OPENAI_CHAT


def protocol_for_request(request: object | None) -> StreamProtocol:
    """Infer the streaming protocol from a FastAPI/Starlette request object."""
    url = getattr(request, "url", None)
    path = getattr(url, "path", None)
    return protocol_for_path(path if isinstance(path, str) else None)


def resolve_stream_protocol(
    protocol: str | StreamProtocol | None,
    *,
    request: object | None = None,
) -> StreamProtocol:
    """Resolve a protocol identifier or fall back to request path / OpenAI chat."""
    if isinstance(protocol, StreamProtocol):
        return protocol
    if isinstance(protocol, str):
        resolved = STREAM_PROTOCOLS.get(protocol)
        if resolved is not None:
            return resolved
        raise ValueError(f"Unknown stream protocol: {protocol!r}")
    return protocol_for_request(request)


@dataclass
class ResponsesStreamState:
    """Share response identity and event ordering with keepalives until the first output item opens."""

    sequence_number: int = 0
    response: dict | None = None
    prefilling: bool = True

    def next_sequence(self) -> int:
        self.sequence_number += 1
        return self.sequence_number

    def keepalive(self) -> str | None:
        # response.created must come first. prefilling stays True until the first
        # output item opens so empty-output snapshots never overwrite active output.
        if self.response is None or not self.prefilling:
            return None
        return format_sse_event(
            "response.in_progress",
            {
                "type": "response.in_progress",
                "response": self.response,
                "sequence_number": self.next_sequence(),
            },
        )

    def failed_event(self, error: dict) -> str:
        """Build a terminal response.failed SSE frame with monotonic sequence_number."""
        self.prefilling = False
        base_response = (
            dict(self.response)
            if self.response is not None
            else {"object": "response", "output": []}
        )
        return format_sse_event(
            "response.failed",
            {
                "type": "response.failed",
                "response": {
                    **base_response,
                    "status": "failed",
                    "error": error,
                },
                "sequence_number": self.next_sequence(),
            },
        )


@dataclass
class AnthropicStreamState:
    """Track active content block state across Anthropic streaming and keepalive errors."""

    block_index: int = 0
    open_block_type: str | None = None

    def open_block(self, block_type: str) -> None:
        self.open_block_type = block_type

    def close_block(self, *, advance: bool = False) -> int | None:
        """Close the currently open block and return its index, or None if none is open."""
        if self.open_block_type is None:
            return None
        closed_index = self.block_index
        self.open_block_type = None
        if advance:
            self.block_index += 1
        return closed_index

    def close_open_block_event(self, *, advance: bool = False) -> str | None:
        """Close any currently open block and return its content_block_stop SSE frame."""
        closed_index = self.close_block(advance=advance)
        if closed_index is None:
            return None
        return create_content_block_stop_event(index=closed_index)


def status_to_openai_error_type(status_code: int) -> str:
    """Map HTTP status code to OpenAI error type string."""
    if status_code == 401:
        return "authentication_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 413:
        return "invalid_request_error"
    if status_code == 429:
        return "rate_limit_error"
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


def status_to_anthropic_error_type(status_code: int) -> str:
    """Map HTTP status code to Anthropic error type string."""
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 413:
        return "request_too_large"
    if status_code == 429:
        return "rate_limit_error"
    if status_code in (503, 529):
        return "overloaded_error"
    if status_code >= 500:
        return "api_error"
    return "invalid_request_error"


def prefill_memory_error_detail(exc: PrefillMemoryExceededError) -> str:
    """Format the actionable human detail for a prefill memory-guard error."""
    if isinstance(exc, PrefillMemoryAbortedError):
        return f"oMLX memory guard: {str(exc)}"
    return (
        "oMLX prefill memory guard rejected this prompt: "
        f"{str(exc)} "
        "To continue, set Memory Guard to aggressive, raise the custom "
        "memory guard ceiling, free system memory, or compact/reduce context."
    )


def prefill_memory_error_code(exc: PrefillMemoryExceededError) -> str:
    """Return the structured oMLX code for a prefill memory-guard error."""
    if isinstance(exc, PrefillMemoryAbortedError):
        return "prefill_memory_aborted"
    return "prefill_memory_exceeded"


def openai_error_body(
    message, status_code: int, *, param=None, code=None
) -> dict:
    """Build an OpenAI-compatible JSON error envelope."""
    return {
        "error": {
            "message": message,
            "type": status_to_openai_error_type(status_code),
            "param": param,
            "code": code,
        }
    }


def anthropic_error_body(
    message,
    status_code: int = 500,
    *,
    error_type: str | None = None,
) -> dict:
    """Build an Anthropic-native JSON error envelope."""
    resolved_type = (
        error_type
        if error_type is not None
        else status_to_anthropic_error_type(status_code)
    )
    return {
        "type": "error",
        "error": {
            "type": resolved_type,
            "message": message,
        },
    }


def ollama_error_body(message) -> dict:
    """Build an Ollama-native JSON error envelope."""
    return {"error": str(message)}


def error_body_for_protocol(
    protocol: str | StreamProtocol,
    message,
    status_code: int,
    *,
    param=None,
    code=None,
) -> dict:
    """Build a protocol-native JSON error envelope aligned with _error_body_for."""
    resolved = resolve_stream_protocol(protocol)
    if resolved is StreamProtocol.ANTHROPIC:
        return anthropic_error_body(message, status_code)
    if resolved is StreamProtocol.OLLAMA_NDJSON:
        return ollama_error_body(message)
    return openai_error_body(message, status_code, param=param, code=code)


def prefill_memory_error_body(
    exc: PrefillMemoryExceededError,
    *,
    status_code: int = 400,
) -> dict:
    """Build the structured JSON error body for a prefill memory-guard rejection."""
    code = prefill_memory_error_code(exc)
    content = openai_error_body(
        prefill_memory_error_detail(exc),
        status_code,
        code=code,
    )
    content["type"] = "error"
    content["error"]["omlx_code"] = code
    if exc.estimated_bytes is not None:
        content["error"]["estimated_bytes"] = exc.estimated_bytes
    if exc.limit_bytes is not None:
        content["error"]["limit_bytes"] = exc.limit_bytes
    return content


def decode_memory_error_detail(exc: DecodeMemoryExceededError) -> str:
    """Return the user-facing error detail for a decode Metal allocation refusal."""
    return (
        f"{PRODUCT_NAME} failed this request because Metal refused an allocation "
        f"during decode: {exc} "
        "Retry shortly; if it recurs, free system memory or reduce "
        "concurrent requests / context length."
    )


def decode_memory_error_body(
    exc: DecodeMemoryExceededError,
    *,
    anthropic: bool = False,
) -> dict:
    """Build the structured JSON error body for a decode Metal allocation refusal."""
    content = openai_error_body(
        decode_memory_error_detail(exc),
        503,
        code="decode_memory_exceeded",
    )
    content["type"] = "error"
    content["error"]["omlx_code"] = "decode_memory_exceeded"
    if anthropic:
        content["error"]["type"] = "api_error"
    return content


def format_openai_sse_error_body(exc: Exception) -> dict:
    """Format an exception as an OpenAI SSE error payload."""
    if isinstance(exc, PrefillMemoryExceededError):
        return prefill_memory_error_body(exc)
    if isinstance(exc, DecodeMemoryExceededError):
        return decode_memory_error_body(exc)
    if isinstance(exc, InvalidRequestError):
        return openai_error_body(str(exc), 400, param=exc.field)
    if isinstance(exc, RequestAbortedError):
        return openai_error_body(str(exc), 409)
    if isinstance(exc, SchedulerQueueFullError):
        return openai_error_body(str(exc), 503, code="scheduler_queue_full")
    if isinstance(exc, HTTPException):
        return openai_error_body(
            exc.detail, exc.status_code, code=getattr(exc, "code", None)
        )
    return {"error": {"message": str(exc), "type": "server_error"}}


def format_json_error_body(
    protocol: str | StreamProtocol,
    exc: Exception,
) -> dict:
    """Format an exception as a protocol-native JSON error body."""
    resolved = resolve_stream_protocol(protocol)
    if isinstance(exc, PrefillMemoryExceededError):
        if resolved is StreamProtocol.OLLAMA_NDJSON:
            return ollama_error_body(prefill_memory_error_detail(exc))
        return prefill_memory_error_body(exc)
    if isinstance(exc, DecodeMemoryExceededError):
        return decode_memory_error_body(
            exc, anthropic=(resolved is StreamProtocol.ANTHROPIC)
        )
    if isinstance(exc, InvalidRequestError):
        return error_body_for_protocol(resolved, str(exc), 400, param=exc.field)
    if isinstance(exc, RequestAbortedError):
        if resolved is StreamProtocol.ANTHROPIC:
            return anthropic_error_body(str(exc), error_type="api_error")
        return error_body_for_protocol(resolved, str(exc), 409)
    if isinstance(exc, SchedulerQueueFullError):
        if resolved is StreamProtocol.ANTHROPIC:
            body = anthropic_error_body(str(exc), error_type="api_error")
            body["error"]["code"] = "scheduler_queue_full"
            return body
        return error_body_for_protocol(
            resolved, str(exc), 503, code="scheduler_queue_full"
        )
    if isinstance(exc, HTTPException):
        return error_body_for_protocol(
            resolved,
            exc.detail,
            exc.status_code,
            code=getattr(exc, "code", None),
        )
    return error_body_for_protocol(resolved, str(exc), 500)


def format_sse_error_frames(
    protocol: str | StreamProtocol,
    exc: Exception,
    *,
    responses_state: ResponsesStreamState | None = None,
    anthropic_state: AnthropicStreamState | None = None,
) -> tuple[str, ...]:
    """Format an exception as native terminal SSE frame(s) for the protocol."""
    resolved = resolve_stream_protocol(protocol)

    if resolved is StreamProtocol.ANTHROPIC:
        if isinstance(exc, PrefillMemoryExceededError):
            error_type = "invalid_request_error"
            message = prefill_memory_error_detail(exc)
        elif isinstance(exc, DecodeMemoryExceededError):
            error_type = "api_error"
            message = decode_memory_error_detail(exc)
        elif isinstance(exc, InvalidRequestError):
            error_type = status_to_anthropic_error_type(400)
            message = str(exc)
        elif isinstance(exc, RequestAbortedError):
            error_type = "api_error"
            message = str(exc)
        elif isinstance(exc, SchedulerQueueFullError):
            error_type = status_to_anthropic_error_type(500)
            message = str(exc)
        elif isinstance(exc, HTTPException):
            error_type = status_to_anthropic_error_type(exc.status_code)
            message = str(exc.detail)
        else:
            error_type = "api_error"
            message = str(exc)
        closed_event = (
            anthropic_state.close_open_block_event()
            if anthropic_state is not None
            else None
        )
        error_event = create_error_event(error_type, message)
        if closed_event is not None:
            return (closed_event, error_event)
        return (error_event,)

    if resolved is StreamProtocol.OPENAI_RESPONSES:
        if isinstance(exc, PrefillMemoryExceededError):
            failure_error = {
                "code": prefill_memory_error_code(exc),
                "message": prefill_memory_error_detail(exc),
            }
        elif isinstance(exc, DecodeMemoryExceededError):
            failure_error = {
                "code": "decode_memory_exceeded",
                "message": decode_memory_error_detail(exc),
            }
        elif isinstance(exc, InvalidRequestError):
            failure_error = {
                "code": "invalid_request_error",
                "message": str(exc),
            }
        elif isinstance(exc, RequestAbortedError):
            failure_error = {
                "code": getattr(exc, "error_code", None) or "request_aborted",
                "message": str(exc),
            }
        elif isinstance(exc, SchedulerQueueFullError):
            failure_error = {
                "code": "scheduler_queue_full",
                "message": str(exc),
            }
        elif isinstance(exc, HTTPException):
            failure_error = {
                "code": getattr(exc, "code", None)
                or status_to_openai_error_type(exc.status_code),
                "message": str(exc.detail),
            }
        else:
            failure_error = {"code": "server_error", "message": str(exc)}
        state = responses_state if responses_state is not None else ResponsesStreamState()
        return (state.failed_event(failure_error),)

    if resolved is StreamProtocol.OLLAMA_NDJSON:
        if isinstance(exc, PrefillMemoryExceededError):
            message = prefill_memory_error_detail(exc)
        elif isinstance(exc, HTTPException):
            message = str(exc.detail)
        else:
            message = str(exc)
        return (f"{json.dumps(ollama_error_body(message))}\n",)

    # OpenAI chat and text completions SSE format.
    error_data = format_openai_sse_error_body(exc)
    return (f"data: {json.dumps(error_data)}\n\n", "data: [DONE]\n\n")


async def aclose_async_iterator(iterator: object) -> None:
    """Close an async iterator or generator when the response transport ends."""
    close = getattr(iterator, "aclose", None)
    if callable(close):
        await close()


async def release_after_stream(
    generator: AsyncIterator[str],
    lease: object,
) -> AsyncIterator[str]:
    """Yield from generator, then close it in a shielded scope before releasing the lease."""
    try:
        async for chunk in generator:
            yield chunk
    finally:
        try:
            # Starlette cancels the response scope on disconnect; shield generator
            # teardown so upstream cleanup finishes before EnginePool releases the lease.
            with anyio.CancelScope(shield=True):
                await aclose_async_iterator(generator)
        finally:
            await lease.release()
