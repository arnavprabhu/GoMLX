# SPDX-License-Identifier: Apache-2.0
"""Native Ollama HTTP API router wired directly to GoMLX engine primitives.

Implements:
- ``GET /api/version``
- ``GET /api/tags``
- ``GET /api/ps``
- ``POST /api/show``
- ``POST /api/chat``
- ``POST /api/generate``
- ``POST /api/embed``
- ``POST /api/embeddings``
- Explicit HTTP 501 stubs for out-of-scope registry operations
  (``/api/pull``, ``/api/push``, ``/api/copy``, ``/api/create``).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi import Request as FastAPIRequest
from fastapi.responses import JSONResponse, StreamingResponse

from .. import __version__
from ..exceptions import InvalidRequestError
from .embedding_utils import (
    find_non_finite_embeddings,
    normalize_input,
    truncate_embedding,
)
from .ollama_models import (
    OllamaChatRequest,
    OllamaChatResponse,
    OllamaEmbeddingsRequest,
    OllamaEmbeddingsResponse,
    OllamaEmbedRequest,
    OllamaEmbedResponse,
    OllamaGenerateRequest,
    OllamaGenerateResponse,
    OllamaMessage,
    OllamaPsResponse,
    OllamaRunningModel,
    OllamaShowRequest,
    OllamaShowResponse,
    OllamaTagModel,
    OllamaTagsResponse,
    OllamaToolCall,
    OllamaVersionResponse,
)
from .ollama_utils import (
    build_model_details,
    build_model_digest,
    compute_expires_at,
    convert_ollama_format_to_response_format,
    convert_ollama_messages,
    convert_tool_calls_to_ollama,
    format_ndjson_line,
    format_ollama_model_name,
    load_model_config_dict,
    map_finish_reason_to_done_reason,
    model_modified_at,
    options_to_sampling_proxy,
    seconds_to_ns,
    utc_rfc3339_now,
)
from .stream_lifecycle import StreamProtocol

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["ollama"])


def _srv():
    from .. import server as srv

    return srv


@dataclass(slots=True)
class _PreparedOllamaChat:
    messages: list[dict[str, Any]]
    tools_for_template: list[dict[str, Any]] | None
    chat_kwargs: dict[str, Any]
    inference_request_id: str
    response_format_warning: str | None


def _response_headers(
    inference_request_id: str,
    *,
    serving_attribution: str | None = None,
    response_format_warning: str | None = None,
    streaming: bool = False,
) -> dict[str, str]:
    srv = _srv()
    headers = {srv._REQUEST_ID_HEADER: inference_request_id}
    if streaming:
        headers["X-Accel-Buffering"] = "no"
        headers["Cache-Control"] = "no-cache"
    if serving_attribution:
        headers["x-omlx-serving-model"] = serving_attribution
    if response_format_warning:
        headers["Warning"] = response_format_warning
    return headers


async def _streaming_ndjson_response(
    stream_gen: AsyncIterator[str],
    http_request: FastAPIRequest,
    engine: Any,
    lease: Any,
    inference_request_id: str,
    *,
    serving_attribution: str | None = None,
    response_format_warning: str | None = None,
) -> StreamingResponse:
    """Wrap an NDJSON async generator with lease release, disconnect abort, and Ollama error framing."""
    srv = _srv()
    try:
        await srv._raise_if_llm_lease_abort_requested(lease)
    except BaseException:
        await srv._aclose_async_iterator(stream_gen)
        raise

    headers = _response_headers(
        inference_request_id,
        serving_attribution=serving_attribution,
        response_format_warning=response_format_warning,
        streaming=True,
    )
    return StreamingResponse(
        srv._release_after_stream(
            srv._with_request_disconnect_abort(
                srv._with_sse_keepalive(
                    stream_gen,
                    http_request=http_request,
                    keepalive_chunk=None,
                    protocol=StreamProtocol.OLLAMA_NDJSON,
                ),
                http_request,
                engine,
                inference_request_id,
            ),
            lease,
        ),
        media_type="application/x-ndjson",
        headers=headers,
    )


def _single_ndjson_response(payload: dict[str, Any]) -> StreamingResponse:
    """Return a one-line ``application/x-ndjson`` response for preload/unload requests."""

    async def _one_chunk() -> AsyncIterator[str]:
        yield format_ndjson_line(payload)

    return StreamingResponse(
        _one_chunk(),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


def _find_model_status(
    status: dict[str, Any], resolved_id: str
) -> dict[str, Any] | None:
    for item in status.get("models", []):
        if isinstance(item, dict) and item.get("id") == resolved_id:
            return item
    return None


def _capabilities_for_model(
    model_status: dict[str, Any], config: dict[str, Any]
) -> list[str]:
    engine_type = str(model_status.get("engine_type") or "")
    if engine_type == "embedding":
        return ["embedding"]
    caps = ["completion", "tools"]
    if model_status.get("thinking_default") or model_status.get("reasoning_efforts"):
        caps.append("thinking")
    if engine_type == "vlm" or config.get("vision_config") is not None:
        caps.append("vision")
    return caps


def _build_done_timing_fields(
    *,
    finish_reason: str | None,
    total_start: float,
    model_load_duration: float,
    prompt_tokens: int,
    completion_tokens: int,
    prefill_duration: float,
    gen_duration: float,
) -> dict[str, Any]:
    return {
        "done": True,
        "done_reason": map_finish_reason_to_done_reason(finish_reason),
        "total_duration": seconds_to_ns(time.perf_counter() - total_start),
        "load_duration": seconds_to_ns(model_load_duration),
        "prompt_eval_count": prompt_tokens,
        "prompt_eval_duration": seconds_to_ns(prefill_duration),
        "eval_count": completion_tokens,
        "eval_duration": seconds_to_ns(gen_duration),
    }


def _finalize_stream_timing_fields(
    engine: Any,
    last_output: Any,
    *,
    start_time: float,
    first_token_time: float | None,
    resolved_model: str | None,
    total_start: float,
    model_load_duration: float,
) -> dict[str, Any]:
    srv = _srv()
    prompt_tokens = last_output.prompt_tokens if last_output is not None else 0
    completion_tokens = last_output.completion_tokens if last_output is not None else 0
    cached_tokens = last_output.cached_tokens if last_output is not None else 0
    finish_reason = last_output.finish_reason if last_output is not None else "stop"

    (
        _elapsed,
        metric_prefill_duration,
        metric_gen_duration,
        _ttft,
        _tokens_per_sec,
    ) = srv._record_generation_metrics(
        engine,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        start_time=start_time,
        first_token_time=first_token_time,
        resolved_model=resolved_model,
        output=last_output,
    )
    return _build_done_timing_fields(
        finish_reason=finish_reason,
        total_start=total_start,
        model_load_duration=model_load_duration,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prefill_duration=metric_prefill_duration,
        gen_duration=metric_gen_duration,
    )


async def _acquire_llm_with_residency(
    *,
    model: str,
    proxy: Any,
    residency_seconds: int | None,
    lease: Any,
) -> tuple[Any, float, str | None, str | None]:
    srv = _srv()
    load_start = time.perf_counter()
    engine = await srv.get_engine_for_model(model, lease=lease)
    model_load_duration = time.perf_counter() - load_start
    lease.limit_gpu_power(srv._resolve_gpu_power_limit(proxy, model))
    resolved_model = srv._serving_model_id(lease, model)
    await srv._apply_request_residency(resolved_model, residency_seconds)
    serving_attribution = srv._serving_attribution(resolved_model, model)
    return engine, model_load_duration, resolved_model, serving_attribution


@dataclass(slots=True)
class _OllamaRequestContext:
    response_format: Any
    total_start: float
    proxy: Any
    lease: Any
    engine: Any
    model_load_duration: float
    resolved_model: str | None
    serving_attribution: str | None


async def _begin_ollama_llm_request(
    request: OllamaChatRequest | OllamaGenerateRequest,
) -> _OllamaRequestContext:
    srv = _srv()
    response_format = _parse_ollama_format_or_raise(request.format)
    total_start = time.perf_counter()
    proxy = options_to_sampling_proxy(
        request.options, model=request.model, think=request.think
    )
    lease = srv._LLMEngineLease()
    try:
        engine, model_load_duration, resolved_model, serving_attribution = (
            await _acquire_llm_with_residency(
                model=request.model,
                proxy=proxy,
                residency_seconds=request.resolved_residency_seconds(),
                lease=lease,
            )
        )
    except BaseException:
        await lease.release()
        raise
    return _OllamaRequestContext(
        response_format=response_format,
        total_start=total_start,
        proxy=proxy,
        lease=lease,
        engine=engine,
        model_load_duration=model_load_duration,
        resolved_model=resolved_model,
        serving_attribution=serving_attribution,
    )


def _parse_ollama_format_or_raise(fmt: str | dict[str, Any] | None) -> Any:
    try:
        return convert_ollama_format_to_response_format(fmt)
    except ValueError as exc:
        raise InvalidRequestError(str(exc), field="format") from exc


async def _execute_nonstream_ollama_chat(
    engine: Any,
    lease: Any,
    prepared: _PreparedOllamaChat,
    *,
    resolved_model: str | None,
    response_format: Any,
    route_group: str,
    total_start: float,
    model_load_duration: float,
) -> tuple[Any, dict[str, Any]]:
    srv = _srv()
    try:
        result = await srv._run_nonstream_chat_and_extract(
            engine,
            lease,
            prepared.messages,
            prepared.chat_kwargs,
            resolved_model=resolved_model,
            tools=prepared.tools_for_template,
            response_format=response_format,
            route_group=route_group,
        )
    finally:
        await lease.release()
    output = result.output
    timing = _build_done_timing_fields(
        finish_reason=output.finish_reason,
        total_start=total_start,
        model_load_duration=model_load_duration,
        prompt_tokens=output.prompt_tokens,
        completion_tokens=output.completion_tokens,
        prefill_duration=result.metric_prefill_duration,
        gen_duration=result.metric_gen_duration,
    )
    return result, timing


async def _prepare_ollama_chat_pipeline(
    *,
    model: str,
    proxy: Any,
    engine: Any,
    lease: Any,
    http_request: FastAPIRequest,
    resolved_model: str | None,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    response_format: Any,
) -> _PreparedOllamaChat:
    srv = _srv()
    reasoning_parser = None
    settings_guided_grammar = None
    ms = srv.get_model_settings_for_request(model)
    if ms:
        reasoning_parser = ms.reasoning_parser
        settings_guided_grammar = srv._settings_guided_grammar(ms)

    merged_ct_kwargs, thinking_budget = srv._merge_chat_template_kwargs(proxy, ms)
    tools_for_template = (
        srv._resolve_tools_for_template(
            engine,
            tools,
            tools_disabled=False,
            resolved_model=resolved_model,
        )
        if tools is not None
        else None
    )

    (
        messages,
        compiled_grammar,
        native_response_format,
        response_format_warning,
        reasoning_parser,
    ) = await srv._prepare_structured_output(
        engine,
        messages,
        response_format=response_format,
        structured_outputs=None,
        request_guided_grammar=None,
        settings_guided_grammar=settings_guided_grammar,
        merged_ct_kwargs=merged_ct_kwargs,
        reasoning_parser=reasoning_parser,
        tools=tools_for_template,
    )

    messages, prepared_prompt = await srv._prepare_and_validate_prompt(
        engine,
        messages,
        tools_for_template,
        merged_ct_kwargs,
        resolved_model=resolved_model,
        is_partial=False,
        model=model,
    )

    prepared = await srv._prepare_chat_generation_request(
        proxy,
        engine,
        lease,
        messages,
        http_request,
        resolved_model=resolved_model,
        req_max_tokens=proxy.max_tokens,
        thinking_budget=thinking_budget,
        model_settings=ms,
        native_reasoning=False,
        prepared_prompt=prepared_prompt,
        compiled_grammar=compiled_grammar,
        reasoning_parser=reasoning_parser,
        native_response_format=native_response_format,
        tools=tools_for_template,
        chat_template_kwargs=merged_ct_kwargs,
        is_partial=False,
        include_seed=True,
        include_logprobs=False,
        include_specprefill_overrides=False,
        stop=proxy.stop,
    )
    return _PreparedOllamaChat(
        messages=messages,
        tools_for_template=tools_for_template,
        chat_kwargs=prepared.chat_kwargs,
        inference_request_id=prepared.inference_request_id,
        response_format_warning=response_format_warning,
    )


async def _handle_empty_residency(
    *,
    model: str,
    stream: bool,
    residency_seconds: int | None,
    build_payload: Callable[[str, int, int | None], dict[str, Any]],
) -> JSONResponse | StreamingResponse:
    """Handle empty-input preload or ``keep_alive: 0`` unload for chat/generate."""
    srv = _srv()
    total_start = time.perf_counter()

    if residency_seconds == 0:
        resolved_model = srv.resolve_model_id(model) or model
        await srv._apply_request_residency(resolved_model, 0)
        payload = build_payload(
            "unload", seconds_to_ns(time.perf_counter() - total_start), None
        )
        return (
            _single_ndjson_response(payload)
            if stream
            else JSONResponse(content=payload)
        )

    lease = srv._LLMEngineLease()
    try:
        load_start = time.perf_counter()
        await srv.get_engine_for_model(model, lease=lease)
        load_duration = time.perf_counter() - load_start
        resolved_model = srv._serving_model_id(lease, model)
        await srv._apply_request_residency(resolved_model, residency_seconds)
    finally:
        await lease.release()

    payload = build_payload(
        "load",
        seconds_to_ns(time.perf_counter() - total_start),
        seconds_to_ns(load_duration),
    )
    return _single_ndjson_response(payload) if stream else JSONResponse(content=payload)


@router.get("/version", response_model=OllamaVersionResponse)
async def ollama_version() -> OllamaVersionResponse:
    """Return server version in Ollama format."""
    return OllamaVersionResponse(version=__version__)


@router.get("/tags", response_model=OllamaTagsResponse)
async def ollama_tags() -> OllamaTagsResponse:
    """List discovered models from EnginePool in Ollama ``/api/tags`` format."""
    srv = _srv()
    pool = srv._server_state.engine_pool
    if pool is None:
        return OllamaTagsResponse(models=[])

    status = pool.get_status()
    models: list[OllamaTagModel] = []
    for item in status.get("models", []):
        if item.get("is_helper"):
            continue
        model_id = str(item.get("id") or "")
        if not model_id:
            continue
        display_name = format_ollama_model_name(model_id)
        model_path = item.get("model_path")
        config = load_model_config_dict(model_path)
        size = int(item.get("actual_size") or item.get("estimated_size") or 0)
        models.append(
            OllamaTagModel(
                name=display_name,
                model=display_name,
                modified_at=model_modified_at(model_path),
                size=size,
                digest=build_model_digest(model_id, model_path),
                details=build_model_details(item, config),
            )
        )
    return OllamaTagsResponse(models=models)


@router.get("/ps", response_model=OllamaPsResponse)
async def ollama_ps() -> OllamaPsResponse:
    """List currently loaded models with memory footprint and residency expiration."""
    srv = _srv()
    pool = srv._server_state.engine_pool
    if pool is None:
        return OllamaPsResponse(models=[])

    status = pool.get_status()
    settings_manager = srv._server_state.settings_manager
    global_settings = srv._server_state.global_settings
    running: list[OllamaRunningModel] = []

    for item in status.get("models", []):
        if not item.get("loaded"):
            continue
        model_id = str(item.get("id") or "")
        if not model_id:
            continue
        display_name = format_ollama_model_name(model_id)
        model_path = item.get("model_path")
        config = load_model_config_dict(model_path)
        size = int(item.get("actual_size") or item.get("estimated_size") or 0)
        entry = pool.get_entry(model_id) if hasattr(pool, "get_entry") else None
        expires_at = compute_expires_at(entry, settings_manager, global_settings)
        context_length = item.get("model_context_length")
        running.append(
            OllamaRunningModel(
                name=display_name,
                model=display_name,
                size=size,
                digest=build_model_digest(model_id, model_path),
                details=build_model_details(item, config),
                expires_at=expires_at,
                size_vram=size,
                context_length=int(context_length) if context_length else None,
            )
        )

    return OllamaPsResponse(models=running)


@router.post("/show", response_model=OllamaShowResponse)
async def ollama_show(request: OllamaShowRequest) -> OllamaShowResponse:
    """Inspect metadata and capabilities for a discovered model."""
    srv = _srv()
    target = request.target_model()
    if not target:
        raise HTTPException(status_code=400, detail="model is required")

    pool = srv._server_state.engine_pool
    if pool is None:
        raise HTTPException(status_code=404, detail=f"model '{target}' not found")

    resolved_id = srv.resolve_model_id(target) or target
    status = pool.get_status()
    model_status = _find_model_status(status, resolved_id)
    if model_status is None:
        raise HTTPException(status_code=404, detail=f"model '{target}' not found")

    model_path = model_status.get("model_path")
    config = load_model_config_dict(model_path)
    details = build_model_details(model_status, config)
    family = details.family or "mlx"

    model_info: dict[str, Any] = {
        "general.architecture": family,
        "general.file_type": details.format,
    }
    ctx_len = model_status.get("model_context_length")
    if ctx_len is not None:
        model_info[f"{family}.context_length"] = int(ctx_len)
    if config.get("vocab_size") is not None:
        model_info[f"{family}.vocab_size"] = config["vocab_size"]
    if config.get("hidden_size") is not None:
        model_info[f"{family}.embedding_length"] = config["hidden_size"]
    if config.get("num_hidden_layers") is not None:
        model_info[f"{family}.block_count"] = config["num_hidden_layers"]

    return OllamaShowResponse(
        modelfile=f"FROM {model_path or resolved_id}",
        parameters="",
        template="",
        details=details,
        model_info=model_info,
        capabilities=_capabilities_for_model(model_status, config),
        modified_at=model_modified_at(model_path),
    )


async def _stream_ollama_chat(
    engine: Any,
    messages: list[dict[str, Any]],
    *,
    model_name: str,
    resolved_model: str | None,
    model_load_duration: float,
    total_start: float,
    response_format: Any = None,
    **chat_kwargs: Any,
) -> AsyncIterator[str]:
    """Stream Ollama ``/api/chat`` NDJSON chunks from ``engine.stream_chat``."""
    srv = _srv()
    start_time = time.perf_counter()
    has_tools = bool(chat_kwargs.get("tools"))
    thinking_parser, leading_only, start_in_thinking = srv._init_stream_thinking_parser(
        engine, messages, chat_kwargs
    )
    tool_filter, thinking_filter, stream_content = srv._create_stream_tool_filters(
        engine, chat_kwargs.get("tools")
    )
    text_state = srv._StreamTextState(
        thinking_parser=thinking_parser,
        tool_filter=tool_filter,
        thinking_filter=thinking_filter,
        stream_content=stream_content,
    )

    def _chunk_line(
        *,
        content: str = "",
        thinking: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> str:
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if thinking:
            msg["thinking"] = thinking
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return format_ndjson_line(
            {
                "model": model_name,
                "created_at": utc_rfc3339_now(),
                "message": msg,
                "done": False,
            }
        )

    engine_stream = engine.stream_chat(messages=messages, **chat_kwargs)
    try:
        async for output in engine_stream:
            text_state.observe_output(output)
            if text_state.stream_content and output.new_text:
                thinking_delta, content_delta = text_state.thinking_parser.feed(
                    output.new_text
                )
                if thinking_delta:
                    if text_state.thinking_filter:
                        thinking_delta = text_state.thinking_filter.feed(thinking_delta)
                    if thinking_delta:
                        yield _chunk_line(thinking=thinking_delta)
                if content_delta:
                    if text_state.tool_filter:
                        content_delta = text_state.tool_filter.feed(content_delta)
                    if content_delta:
                        yield _chunk_line(content=content_delta)
    finally:
        await srv._aclose_async_iterator(engine_stream)

    last_output = text_state.last_output

    if text_state.stream_content:
        flushed_thinking, flushed_content, flushed_tail = text_state.flush()
        if flushed_thinking:
            yield _chunk_line(thinking=flushed_thinking)
        for text_part in (flushed_content, flushed_tail):
            if text_part:
                yield _chunk_line(content=text_part)

    terminal = srv._StreamTerminalPhase(
        *srv._resolve_stream_terminal_phase(
            engine,
            last_output,
            text_state.accumulated_text,
            chat_kwargs.get("tools"),
            leading_only=leading_only,
            start_in_thinking=start_in_thinking,
            tool_filter=text_state.tool_filter,
            thinking_filter=text_state.thinking_filter,
            streamed_tool_calls=[],
        )
    )
    cleaned_text = terminal.cleaned_text
    tool_calls = terminal.tool_calls
    cleaned_thinking = terminal.cleaned_thinking

    if has_tools and not stream_content:
        if response_format and not tool_calls:
            cleaned_text, _, _is_valid, _error = srv.parse_json_output(
                cleaned_text, response_format
            )
        if cleaned_thinking:
            yield _chunk_line(thinking=cleaned_thinking)
        if cleaned_text:
            yield _chunk_line(content=cleaned_text)

    if not tool_calls and not terminal.tool_failure:
        if terminal.recovered_thinking:
            yield _chunk_line(thinking=terminal.recovered_thinking)
        if terminal.recovered_content:
            yield _chunk_line(content=terminal.recovered_content)

    ollama_tool_calls = convert_tool_calls_to_ollama(tool_calls)
    if ollama_tool_calls:
        yield _chunk_line(tool_calls=ollama_tool_calls)

    timing = _finalize_stream_timing_fields(
        engine,
        last_output,
        start_time=start_time,
        first_token_time=text_state.first_token_time,
        resolved_model=resolved_model,
        total_start=total_start,
        model_load_duration=model_load_duration,
    )
    final_payload = OllamaChatResponse(
        model=model_name,
        created_at=utc_rfc3339_now(),
        message=OllamaMessage(role="assistant", content=""),
        **timing,
    ).model_dump(exclude_none=True)
    yield format_ndjson_line(final_payload)


async def _stream_ollama_generate_chat(
    engine: Any,
    messages: list[dict[str, Any]],
    *,
    model_name: str,
    resolved_model: str | None,
    model_load_duration: float,
    total_start: float,
    **chat_kwargs: Any,
) -> AsyncIterator[str]:
    """Stream Ollama ``/api/generate`` NDJSON chunks via ``engine.stream_chat``."""
    srv = _srv()
    start_time = time.perf_counter()
    thinking_parser, _leading_only, _start_in_thinking = (
        srv._init_stream_thinking_parser(engine, messages, chat_kwargs)
    )
    text_state = srv._StreamTextState(
        thinking_parser=thinking_parser,
        tool_filter=None,
        thinking_filter=None,
        stream_content=True,
    )

    def _chunk_line(*, response: str = "", thinking: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": model_name,
            "created_at": utc_rfc3339_now(),
            "response": response,
            "done": False,
        }
        if thinking:
            payload["thinking"] = thinking
        return format_ndjson_line(payload)

    engine_stream = engine.stream_chat(messages=messages, **chat_kwargs)
    try:
        async for output in engine_stream:
            text_state.observe_output(output)
            if output.new_text:
                thinking_delta, content_delta = text_state.thinking_parser.feed(
                    output.new_text
                )
                if thinking_delta:
                    yield _chunk_line(thinking=thinking_delta)
                if content_delta:
                    yield _chunk_line(response=content_delta)
    finally:
        await srv._aclose_async_iterator(engine_stream)

    flushed_thinking, flushed_content, flushed_tail = text_state.flush()
    if flushed_thinking:
        yield _chunk_line(thinking=flushed_thinking)
    for text_part in (flushed_content, flushed_tail):
        if text_part:
            yield _chunk_line(response=text_part)

    timing = _finalize_stream_timing_fields(
        engine,
        text_state.last_output,
        start_time=start_time,
        first_token_time=text_state.first_token_time,
        resolved_model=resolved_model,
        total_start=total_start,
        model_load_duration=model_load_duration,
    )
    final_payload = OllamaGenerateResponse(
        model=model_name,
        created_at=utc_rfc3339_now(),
        response="",
        **timing,
    ).model_dump(exclude_none=True)
    yield format_ndjson_line(final_payload)


async def _stream_ollama_generate_raw(
    engine: Any,
    prompt: str,
    *,
    model_name: str,
    resolved_model: str | None,
    model_load_duration: float,
    total_start: float,
    prompt_token_ids: list[int],
    inference_request_id: str,
    cache_kwargs: dict[str, Any],
    gen_kwargs: dict[str, Any],
) -> AsyncIterator[str]:
    """Stream raw (non-templated) Ollama ``/api/generate`` NDJSON chunks."""
    srv = _srv()
    start_time = time.perf_counter()
    first_token_time: float | None = None
    last_output = None

    stream_kwargs = {
        **gen_kwargs,
        **cache_kwargs,
        "_request_id": inference_request_id,
        "_prompt_token_ids": prompt_token_ids,
    }
    engine_stream = engine.stream_generate(prompt=prompt, **stream_kwargs)
    try:
        async for output in engine_stream:
            if first_token_time is None:
                first_token_time = srv._extract_stream_first_token_time(output)
            last_output = output
            if output.new_text:
                yield format_ndjson_line(
                    {
                        "model": model_name,
                        "created_at": utc_rfc3339_now(),
                        "response": output.new_text,
                        "done": False,
                    }
                )
    finally:
        await srv._aclose_async_iterator(engine_stream)

    timing = _finalize_stream_timing_fields(
        engine,
        last_output,
        start_time=start_time,
        first_token_time=first_token_time,
        resolved_model=resolved_model,
        total_start=total_start,
        model_load_duration=model_load_duration,
    )
    final_payload = OllamaGenerateResponse(
        model=model_name,
        created_at=utc_rfc3339_now(),
        response="",
        **timing,
    ).model_dump(exclude_none=True)
    yield format_ndjson_line(final_payload)


@router.post("/chat")
async def ollama_chat(
    request: OllamaChatRequest,
    http_request: FastAPIRequest,
):
    """Native Ollama ``POST /api/chat`` endpoint wired to GoMLX chat engine primitives."""
    srv = _srv()
    srv._reject_lone_surrogates(request)
    srv._require_not_quantizing()

    if not request.messages:
        return await _handle_empty_residency(
            model=request.model,
            stream=request.stream,
            residency_seconds=request.resolved_residency_seconds(),
            build_payload=lambda done_reason, total_ns, load_ns: OllamaChatResponse(
                model=request.model,
                created_at=utc_rfc3339_now(),
                message=OllamaMessage(role="assistant", content=""),
                done=True,
                done_reason=done_reason,
                total_duration=total_ns,
                load_duration=load_ns,
            ).model_dump(exclude_none=True),
        )

    ctx = await _begin_ollama_llm_request(request)
    try:
        prepared = await _prepare_ollama_chat_pipeline(
            model=request.model,
            proxy=ctx.proxy,
            engine=ctx.engine,
            lease=ctx.lease,
            http_request=http_request,
            resolved_model=ctx.resolved_model,
            messages=convert_ollama_messages(request.messages),
            tools=request.tools,
            response_format=ctx.response_format,
        )

        if request.stream:
            return await _streaming_ndjson_response(
                _stream_ollama_chat(
                    ctx.engine,
                    prepared.messages,
                    model_name=request.model,
                    resolved_model=ctx.resolved_model,
                    model_load_duration=ctx.model_load_duration,
                    total_start=ctx.total_start,
                    response_format=ctx.response_format,
                    **prepared.chat_kwargs,
                ),
                http_request,
                ctx.engine,
                ctx.lease,
                prepared.inference_request_id,
                serving_attribution=ctx.serving_attribution,
                response_format_warning=prepared.response_format_warning,
            )

        result, timing = await _execute_nonstream_ollama_chat(
            ctx.engine,
            ctx.lease,
            prepared,
            resolved_model=ctx.resolved_model,
            response_format=ctx.response_format,
            route_group="chat",
            total_start=ctx.total_start,
            model_load_duration=ctx.model_load_duration,
        )
        converted_tool_calls = convert_tool_calls_to_ollama(result.tool_calls)
        msg = OllamaMessage(
            role="assistant",
            content=result.cleaned_text or "",
            thinking=result.cleaned_thinking if result.cleaned_thinking else None,
            tool_calls=(
                [OllamaToolCall.model_validate(tc) for tc in converted_tool_calls]
                if converted_tool_calls
                else None
            ),
        )
        payload = OllamaChatResponse(
            model=request.model,
            created_at=utc_rfc3339_now(),
            message=msg,
            **timing,
        ).model_dump(exclude_none=True)
        headers = _response_headers(
            prepared.inference_request_id,
            serving_attribution=ctx.serving_attribution,
            response_format_warning=prepared.response_format_warning,
        )
        return JSONResponse(content=payload, headers=headers)

    except BaseException:
        await ctx.lease.release()
        raise


@router.post("/generate")
async def ollama_generate(
    request: OllamaGenerateRequest,
    http_request: FastAPIRequest,
):
    """Native Ollama ``POST /api/generate`` endpoint wired to GoMLX engine primitives."""
    srv = _srv()
    srv._reject_lone_surrogates(request)
    srv._require_not_quantizing()

    if not request.prompt and not request.images:
        return await _handle_empty_residency(
            model=request.model,
            stream=request.stream,
            residency_seconds=request.resolved_residency_seconds(),
            build_payload=lambda done_reason, total_ns, load_ns: OllamaGenerateResponse(
                model=request.model,
                created_at=utc_rfc3339_now(),
                response="",
                done=True,
                done_reason=done_reason,
                total_duration=total_ns,
                load_duration=load_ns,
            ).model_dump(exclude_none=True),
        )

    ctx = await _begin_ollama_llm_request(request)
    try:
        if request.raw:
            prompt_token_ids = await srv._prepare_prompt_off_loop(
                ctx.engine, srv._encode_completion_prompt, request.prompt
            )
            srv.validate_context_window(len(prompt_token_ids), request.model)

            upstream_request_id = http_request.headers.get("x-request-id")
            await srv._raise_if_llm_lease_abort_requested(ctx.lease)
            await ctx.engine.preflight_completion(
                request.prompt,
                request_id=upstream_request_id,
                prompt_token_ids=prompt_token_ids,
            )
            await srv._raise_if_llm_lease_abort_requested(ctx.lease)
            inference_request_id = str(uuid.uuid4())

            compiled_grammar = None
            if ctx.response_format is not None:
                srv._reject_diffusion_structured_outputs(
                    ctx.engine, response_format=ctx.response_format
                )
                compiled_grammar = await srv._compile_grammar_off_loop(
                    ctx.engine, response_format=ctx.response_format
                )

            gen_kwargs, _temperature, _top_p, max_tokens = (
                srv._build_sampling_generation_kwargs(
                    ctx.proxy,
                    ctx.engine,
                    ctx.resolved_model,
                    http_request=http_request,
                    req_max_tokens=ctx.proxy.max_tokens,
                    include_seed=True,
                )
            )
            srv._apply_compiled_grammar_kwargs(
                gen_kwargs, compiled_grammar, None, max_tokens
            )
            if ctx.proxy.stop:
                gen_kwargs["stop"] = ctx.proxy.stop

            if request.stream:
                return await _streaming_ndjson_response(
                    _stream_ollama_generate_raw(
                        ctx.engine,
                        request.prompt,
                        model_name=request.model,
                        resolved_model=ctx.resolved_model,
                        model_load_duration=ctx.model_load_duration,
                        total_start=ctx.total_start,
                        prompt_token_ids=prompt_token_ids,
                        inference_request_id=inference_request_id,
                        cache_kwargs=srv._cache_kwargs(http_request),
                        gen_kwargs=gen_kwargs,
                    ),
                    http_request,
                    ctx.engine,
                    ctx.lease,
                    inference_request_id,
                    serving_attribution=ctx.serving_attribution,
                )

            start_time = time.perf_counter()
            try:
                output = await ctx.engine.generate(
                    prompt=request.prompt,
                    _prompt_token_ids=prompt_token_ids,
                    _request_id=inference_request_id,
                    **srv._cache_kwargs(http_request),
                    **gen_kwargs,
                )
            finally:
                await ctx.lease.release()

            timing = _finalize_stream_timing_fields(
                ctx.engine,
                output,
                start_time=start_time,
                first_token_time=getattr(output, "first_token_at", None),
                resolved_model=ctx.resolved_model,
                total_start=ctx.total_start,
                model_load_duration=ctx.model_load_duration,
            )
            text = srv.clean_special_tokens(output.text) if output.text else ""
            payload = OllamaGenerateResponse(
                model=request.model,
                created_at=utc_rfc3339_now(),
                response=text,
                **timing,
            ).model_dump(exclude_none=True)
            headers = _response_headers(
                inference_request_id, serving_attribution=ctx.serving_attribution
            )
            return JSONResponse(content=payload, headers=headers)

        ollama_msgs: list[OllamaMessage] = []
        if request.system:
            ollama_msgs.append(OllamaMessage(role="system", content=request.system))
        ollama_msgs.append(
            OllamaMessage(
                role="user",
                content=request.prompt,
                images=request.images,
            )
        )
        prepared = await _prepare_ollama_chat_pipeline(
            model=request.model,
            proxy=ctx.proxy,
            engine=ctx.engine,
            lease=ctx.lease,
            http_request=http_request,
            resolved_model=ctx.resolved_model,
            messages=convert_ollama_messages(ollama_msgs),
            tools=None,
            response_format=ctx.response_format,
        )

        if request.stream:
            return await _streaming_ndjson_response(
                _stream_ollama_generate_chat(
                    ctx.engine,
                    prepared.messages,
                    model_name=request.model,
                    resolved_model=ctx.resolved_model,
                    model_load_duration=ctx.model_load_duration,
                    total_start=ctx.total_start,
                    **prepared.chat_kwargs,
                ),
                http_request,
                ctx.engine,
                ctx.lease,
                prepared.inference_request_id,
                serving_attribution=ctx.serving_attribution,
                response_format_warning=prepared.response_format_warning,
            )

        result, timing = await _execute_nonstream_ollama_chat(
            ctx.engine,
            ctx.lease,
            prepared,
            resolved_model=ctx.resolved_model,
            response_format=ctx.response_format,
            route_group="completions",
            total_start=ctx.total_start,
            model_load_duration=ctx.model_load_duration,
        )
        payload = OllamaGenerateResponse(
            model=request.model,
            created_at=utc_rfc3339_now(),
            response=result.cleaned_text or "",
            thinking=result.cleaned_thinking if result.cleaned_thinking else None,
            **timing,
        ).model_dump(exclude_none=True)
        headers = _response_headers(
            prepared.inference_request_id,
            serving_attribution=ctx.serving_attribution,
            response_format_warning=prepared.response_format_warning,
        )
        return JSONResponse(content=payload, headers=headers)

    except BaseException:
        await ctx.lease.release()
        raise


@router.post("/embed", response_model=OllamaEmbedResponse)
async def ollama_embed(request: OllamaEmbedRequest) -> OllamaEmbedResponse:
    """Native Ollama ``POST /api/embed`` endpoint supporting single or batched inputs."""
    srv = _srv()
    srv._require_not_quantizing()
    total_start = time.perf_counter()
    residency_seconds = request.resolved_residency_seconds()

    raw_inputs = (
        [request.input] if isinstance(request.input, str) else list(request.input)
    )
    is_empty = not raw_inputs or (len(raw_inputs) == 1 and raw_inputs[0] == "")
    if is_empty and residency_seconds == 0:
        resolved_model = srv.resolve_model_id(request.model) or request.model
        await srv._apply_request_residency(resolved_model, 0)
        return OllamaEmbedResponse(
            model=request.model,
            embeddings=[],
            total_duration=seconds_to_ns(time.perf_counter() - total_start),
            load_duration=0,
            prompt_eval_count=0,
        )

    embedding_inputs = normalize_input(request.input) if not is_empty else []
    if not embedding_inputs:
        load_start = time.perf_counter()
        acquire_ctx = (
            srv.acquire_embedding_engine(request.model)
            if residency_seconds is None
            else srv.acquire_embedding_engine(
                request.model, residency_seconds=residency_seconds
            )
        )
        async with acquire_ctx:
            load_duration = time.perf_counter() - load_start
        return OllamaEmbedResponse(
            model=request.model,
            embeddings=[],
            total_duration=seconds_to_ns(time.perf_counter() - total_start),
            load_duration=seconds_to_ns(load_duration),
            prompt_eval_count=0,
        )

    max_length = srv.get_embedding_max_length(request.model, None)
    load_start = time.perf_counter()
    acquire_ctx = (
        srv.acquire_embedding_engine(request.model)
        if residency_seconds is None
        else srv.acquire_embedding_engine(
            request.model, residency_seconds=residency_seconds
        )
    )
    try:
        async with acquire_ctx as engine:
            load_duration = time.perf_counter() - load_start
            output = await engine.embed(
                embedding_inputs,
                max_length=max_length,
                truncation=request.truncate,
            )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    non_finite = find_non_finite_embeddings(output.embeddings)
    if non_finite:
        raise HTTPException(
            status_code=500,
            detail=(
                "Embedding model returned non-finite (NaN/Inf) values for "
                f"input item(s) {non_finite}."
            ),
        )

    vectors = [list(vec) for vec in output.embeddings]
    if request.dimensions is not None and request.dimensions > 0:
        vectors = [truncate_embedding(vec, request.dimensions) for vec in vectors]

    return OllamaEmbedResponse(
        model=request.model,
        embeddings=vectors,
        total_duration=seconds_to_ns(time.perf_counter() - total_start),
        load_duration=seconds_to_ns(load_duration),
        prompt_eval_count=int(getattr(output, "total_tokens", 0) or 0),
    )


@router.post("/embeddings", response_model=OllamaEmbeddingsResponse)
async def ollama_embeddings_legacy(
    request: OllamaEmbeddingsRequest,
) -> OllamaEmbeddingsResponse:
    """Legacy Ollama ``POST /api/embeddings`` endpoint for single-prompt embeddings."""
    srv = _srv()
    srv._require_not_quantizing()
    residency_seconds = request.resolved_residency_seconds()

    if not request.prompt:
        if residency_seconds == 0:
            resolved_model = srv.resolve_model_id(request.model) or request.model
            await srv._apply_request_residency(resolved_model, 0)
        return OllamaEmbeddingsResponse(embedding=[])

    max_length = srv.get_embedding_max_length(request.model, None)
    acquire_ctx = (
        srv.acquire_embedding_engine(request.model)
        if residency_seconds is None
        else srv.acquire_embedding_engine(
            request.model, residency_seconds=residency_seconds
        )
    )
    try:
        async with acquire_ctx as engine:
            output = await engine.embed(
                [request.prompt],
                max_length=max_length,
                truncation=True,
            )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    non_finite = find_non_finite_embeddings(output.embeddings)
    if non_finite:
        raise HTTPException(
            status_code=500,
            detail="Embedding model returned non-finite (NaN/Inf) values.",
        )

    vector = list(output.embeddings[0]) if output.embeddings else []
    return OllamaEmbeddingsResponse(embedding=vector)


def _unsupported_registry_operation(operation: str) -> HTTPException:
    return HTTPException(
        status_code=501,
        detail=(
            f"Ollama '/api/{operation}' is not supported by oMLX; "
            "manage local models via the oMLX admin API or CLI."
        ),
    )


@router.post("/pull")
async def ollama_pull() -> JSONResponse:
    raise _unsupported_registry_operation("pull")


@router.post("/push")
async def ollama_push() -> JSONResponse:
    raise _unsupported_registry_operation("push")


@router.post("/copy")
async def ollama_copy() -> JSONResponse:
    raise _unsupported_registry_operation("copy")


@router.post("/create")
async def ollama_create() -> JSONResponse:
    raise _unsupported_registry_operation("create")
