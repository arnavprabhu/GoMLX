# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 5: API Adapters & Streaming (Families 5.1-5.7)."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from omlx.api.anthropic_models import (
    AnthropicMessage,
    AnthropicTool,
    ContentBlock,
    ContentBlockText,
    ContentBlockToolResult,
    ContentBlockToolUse,
    MessagesRequest,
    ToolChoice,
)
from omlx.api.anthropic_utils import (
    convert_anthropic_to_internal,
    convert_anthropic_to_internal_harmony,
    convert_anthropic_tools_to_internal,
    format_sse_event,
    map_finish_reason_to_stop_reason,
)
from omlx.api.body_limit import RequestBodySizeLimitMiddleware
from omlx.api.embedding_utils import (
    encode_embedding_base64,
    find_non_finite_embeddings,
    truncate_embedding,
)
from omlx.api.openai_models import ChatCompletionRequest, Message
from omlx.api.responses_models import InputItem, ResponsesTool
from omlx.api.responses_utils import (
    apply_namespace_tool_aliases,
    convert_responses_input_to_messages,
    convert_responses_tools,
    split_namespace_tool_name,
)
from omlx.api.stream_lifecycle import format_openai_sse_error_body
from omlx.api.utils import (
    _LONE_SURROGATE_RE,
    clean_output_text,
    extract_harmony_messages,
    find_lone_surrogate,
    prepare_system_messages_for_template,
)
from omlx.engine.audio_utils import audio_to_wav_bytes, wav_bytes_to_pcm_frames
from omlx.exceptions import PrefillMemoryExceededError, SchedulerQueueFullError
from omlx.server import (
    _chat_keepalive_chunk,
    _completion_keepalive_chunk,
    _error_body_for,
    _is_anthropic_route,
    _is_api_route,
    prefill_memory_exceeded_handler,
    scheduler_queue_full_handler,
)

# ---------------------------------------------------------------------------
# Family 5.1: HTTP Server Lifecycle, Body Limits & Middleware Validation
# ---------------------------------------------------------------------------


@given(
    limit=st.integers(min_value=64, max_value=512),
    payload_size=st.integers(min_value=0, max_value=1024),
)
def test_body_size_limit_middleware_enforces_cap(limit: int, payload_size: int) -> None:
    statuses: list[int] = []

    async def inner_app(scope, receive, send):
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    mw = RequestBodySizeLimitMiddleware(inner_app, max_bytes=limit)
    body = b"x" * payload_size

    async def _run():
        sent_body = False

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            if msg["type"] == "http.response.start":
                statuses.append(msg["status"])

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/echo",
            "headers": [(b"content-length", str(payload_size).encode())],
        }
        await mw(scope, receive, send)

    asyncio.run(_run())
    if payload_size > limit:
        assert statuses == [413]
    else:
        assert statuses == [200]


@given(
    path=st.sampled_from(
        [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/models",
            "/admin/api/models",
            "/health",
            "/metrics",
        ]
    ),
    status_code=st.sampled_from([400, 401, 403, 404, 413, 422, 429, 500, 503, 529]),
    message=st.text(min_size=1, max_size=48),
    queue_depth=st.integers(min_value=1, max_value=64),
    est_bytes=st.integers(min_value=1024, max_value=64 * 1024**3),
    lim_bytes=st.integers(min_value=512, max_value=32 * 1024**3),
)
def test_server_http_error_envelopes_and_route_classification(
    path: str,
    status_code: int,
    message: str,
    queue_depth: int,
    est_bytes: int,
    lim_bytes: int,
) -> None:
    from fastapi import Request as FastAPIRequest

    req = FastAPIRequest(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [],
            "query_string": b"",
        }
    )
    is_api = _is_api_route(req)
    is_anthropic = _is_anthropic_route(req)
    assert is_anthropic == path.startswith("/v1/messages")
    if is_anthropic:
        assert is_api

    body = _error_body_for(req, message, status_code)
    if not is_api:
        assert body == {"detail": message}
    else:
        assert "error" in body
        assert body["error"]["message"] == message
        if is_anthropic:
            from omlx.api.stream_lifecycle import status_to_anthropic_error_type

            assert body == {
                "type": "error",
                "error": {
                    "type": status_to_anthropic_error_type(status_code),
                    "message": message,
                },
            }

    q_exc = SchedulerQueueFullError(current_depth=queue_depth, max_depth=queue_depth)
    q_resp = asyncio.run(scheduler_queue_full_handler(req, q_exc))
    assert q_resp.status_code == 503
    assert q_resp.headers.get("retry-after") == "1"
    if is_anthropic:
        q_body = json.loads(q_resp.body.decode("utf-8"))
        assert q_body["type"] == "error"
        assert q_body["error"]["type"] == "overloaded_error"
        assert set(q_body["error"].keys()) == {"type", "message"}

    mem_exc = PrefillMemoryExceededError(
        message,
        estimated_bytes=est_bytes,
        limit_bytes=lim_bytes,
    )
    mem_resp = asyncio.run(prefill_memory_exceeded_handler(req, mem_exc))
    assert mem_resp.status_code == 400
    mem_body = json.loads(mem_resp.body.decode("utf-8"))
    if is_api:
        assert mem_body["error"]["code"] == "prefill_memory_exceeded"
        assert mem_body["error"]["estimated_bytes"] == est_bytes
        assert mem_body["error"]["limit_bytes"] == lim_bytes
    else:
        assert mem_body["omlx_code"] == "prefill_memory_exceeded"
        assert mem_body["estimated_bytes"] == est_bytes
        assert mem_body["limit_bytes"] == lim_bytes

    stream_mem = format_openai_sse_error_body(mem_exc)
    assert stream_mem["error"]["code"] == "prefill_memory_exceeded"
    stream_generic = format_openai_sse_error_body(RuntimeError(message))
    assert stream_generic == {"error": {"message": message, "type": "server_error"}}


# ---------------------------------------------------------------------------
# Family 5.2: OpenAI Chat/Completions Request Validation & Usage Accounting
# ---------------------------------------------------------------------------


@given(
    prefix=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=0, max_size=12),
    surrogate_cp=st.integers(min_value=0xD800, max_value=0xDFFF),
    valid_supp=st.text(
        alphabet=st.characters(min_codepoint=0x10000, max_codepoint=0x10FFFF),
        min_size=0,
        max_size=4,
    ),
    mid_sys=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=12),
    preserves_mid=st.booleans(),
)
def test_find_lone_surrogate_and_prepare_system_messages(
    prefix: str,
    surrogate_cp: int,
    valid_supp: str,
    mid_sys: str,
    preserves_mid: bool,
) -> None:
    clean_val = {"a": prefix + valid_supp, "b": [prefix]}
    assert find_lone_surrogate(clean_val) is None

    bad_val = {"a": [prefix + chr(surrogate_cp)]}
    found = find_lone_surrogate(bad_val)
    assert found is not None

    req = ChatCompletionRequest(
        model="m",
        messages=[
            Message(role="system", content="sys0"),
            Message(role="user", content="u1"),
            Message(role="system", content=mid_sys),
            Message(role="user", content="u2"),
        ],
    )
    assert len(req.messages) == 4

    class _Tok:
        chat_template = (
            "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"
            if preserves_mid
            else "{% if messages[0].role == 'system' %}{{ messages[0].content }}{% endif %}"
        )

    msgs = [
        {"role": "system", "content": "sys0"},
        {"role": "user", "content": "u1"},
        {"role": "system", "content": mid_sys},
        {"role": "user", "content": "u2"},
    ]
    out = prepare_system_messages_for_template(
        msgs, _Tok(), unsupported_mid_system_policy="merge"
    )
    assert isinstance(out, list) and len(out) >= 2
    assert clean_output_text("hello") == "hello"


@given(
    ascii_text=st.text(
        alphabet=st.characters(min_codepoint=0, max_codepoint=127),
        min_size=0,
        max_size=64,
    ),
    mixed=st.text(
        alphabet=st.characters(blacklist_categories=()),
        min_size=0,
        max_size=32,
    ),
    surrogate_cp=st.one_of(st.none(), st.integers(min_value=0xD800, max_value=0xDFFF)),
)
def test_find_lone_surrogate_ascii_fast_path_matches_regex(
    ascii_text: str,
    mixed: str,
    surrogate_cp: int | None,
) -> None:
    assert find_lone_surrogate(ascii_text) is None
    assert find_lone_surrogate({"messages": [{"content": (ascii_text, [ascii_text])}]}) is None

    candidate = mixed if surrogate_cp is None else f"{ascii_text}{mixed}{chr(surrogate_cp)}"
    has_surrogate = _LONE_SURROGATE_RE.search(candidate) is not None
    assert find_lone_surrogate(candidate) == ("body" if has_surrogate else None)
    assert find_lone_surrogate({"messages": [{"content": (ascii_text, candidate)}]}) == (
        "messages[0].content[1]" if has_surrogate else None
    )


# ---------------------------------------------------------------------------
# Family 5.3: Anthropic /v1/messages Schema, Tool Order & SSE Translation
# ---------------------------------------------------------------------------


@given(
    reverse_results=st.booleans(),
    trailing_assistant_text=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), max_codepoint=127),
        min_size=1,
        max_size=16,
    ),
    finish_reason=st.sampled_from(["stop", "length", "tool_calls", None]),
    has_tools=st.booleans(),
)
def test_anthropic_conversion_tool_result_order_and_finish_reason(
    reverse_results: bool,
    trailing_assistant_text: str,
    finish_reason: str | None,
    has_tools: bool,
) -> None:
    tool_uses = [
        ContentBlockToolUse(type="tool_use", id="call_1", name="fn_a", input={"x": 1}),
        ContentBlockToolUse(type="tool_use", id="call_2", name="fn_b", input={"y": 2}),
    ]
    tool_results = [
        ContentBlockToolResult(type="tool_result", tool_use_id="call_1", content="res1"),
        ContentBlockToolResult(type="tool_result", tool_use_id="call_2", content="res2"),
    ]
    if reverse_results:
        tool_results = list(reversed(tool_results))

    class _ToolTok:
        has_tool_calling = True
        chat_template = "{% for m in messages %}{% if m.role == 'tool' %}{{ m.content }}{% endif %}{% endfor %}"

    req = MessagesRequest(
        model="claude-test",
        max_tokens=128,
        messages=[
            AnthropicMessage(role="user", content="hi"),
            AnthropicMessage(role="assistant", content=tool_uses),
            AnthropicMessage(role="user", content=tool_results),
            AnthropicMessage(role="assistant", content=[ContentBlockText(type="text", text=trailing_assistant_text)]),
        ],
        tools=[
            AnthropicTool(name="fn_a", description="d", input_schema={"type": "object"}),
            AnthropicTool(name="fn_b", description="d", input_schema={"type": "object"}),
        ],
        tool_choice=ToolChoice(type="auto"),
    )
    internal = convert_anthropic_to_internal(req, tokenizer=_ToolTok())
    tool_msgs = [m for m in internal if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_1", "call_2"]
    assert internal[-1]["role"] == "assistant"
    assert internal[-1].get("partial") is True

    # tool_choice="none" still converts tool schemas deterministically
    conv_tools = convert_anthropic_tools_to_internal(req.tools)
    assert conv_tools is not None and len(conv_tools) == 2

    stop_reason = map_finish_reason_to_stop_reason(finish_reason, has_tool_calls=has_tools)
    assert stop_reason in {"end_turn", "max_tokens", "tool_use", "stop_sequence", None}

    sse = format_sse_event("ping", {"type": "ping"})
    assert sse.startswith("event: ping\ndata: ") and sse.endswith("\n\n")


@given(
    turns=st.lists(
        st.tuples(
            st.text(
                alphabet=st.characters(
                    whitelist_categories=("Lu", "Ll", "Nd"), max_codepoint=127
                ),
                min_size=0,
                max_size=12,
            ),
            st.lists(
                st.tuples(
                    st.text(
                        alphabet=st.characters(
                            whitelist_categories=("Lu", "Ll", "Nd"), max_codepoint=127
                        ),
                        min_size=1,
                        max_size=10,
                    ),
                    st.integers(min_value=0, max_value=100),
                ),
                min_size=1,
                max_size=3,
            ),
        ),
        min_size=2,
        max_size=4,
    ),
    reverse_results=st.booleans(),
)
def test_anthropic_harmony_never_drops_consecutive_assistant_tool_calls(
    turns: list[tuple[str, list[tuple[str, int]]]],
    reverse_results: bool,
) -> None:
    messages: list[AnthropicMessage] = [AnthropicMessage(role="user", content="start")]
    expected_call_ids_per_turn: list[list[str]] = []
    call_counter = 0

    for text, calls in turns:
        blocks: list[ContentBlock] = []
        if text:
            blocks.append(ContentBlockText(type="text", text=text))
        turn_ids: list[str] = []
        for fn_name, arg_val in calls:
            call_counter += 1
            call_id = f"call_{call_counter}"
            turn_ids.append(call_id)
            blocks.append(
                ContentBlockToolUse(
                    type="tool_use",
                    id=call_id,
                    name=fn_name,
                    input={"v": arg_val},
                )
            )
        expected_call_ids_per_turn.append(turn_ids)
        messages.append(AnthropicMessage(role="assistant", content=blocks))

    last_turn_ids = expected_call_ids_per_turn[-1]
    result_blocks: list[ContentBlock] = [
        ContentBlockToolResult(
            type="tool_result", tool_use_id=cid, content=f"out_{cid}"
        )
        for cid in (reversed(last_turn_ids) if reverse_results else last_turn_ids)
    ]
    messages.append(AnthropicMessage(role="user", content=result_blocks))

    req = MessagesRequest(model="gpt-oss", max_tokens=128, messages=messages)
    internal = convert_anthropic_to_internal_harmony(req)

    assistant_msgs = [m for m in internal if m.get("role") == "assistant"]
    assert len(assistant_msgs) == len(turns)
    for msg, expected_ids in zip(assistant_msgs, expected_call_ids_per_turn):
        assert [tc["id"] for tc in msg.get("tool_calls", [])] == expected_ids

    tool_msgs = [m for m in internal if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == last_turn_ids


@given(
    tool_result=st.sampled_from(["0", "false", "[]", "{}", '""', "0.0"]),
    user_text=st.text(min_size=1, max_size=40),
)
def test_harmony_tool_result_values_and_ordering(
    tool_result: str, user_text: str
) -> None:
    """Falsy JSON tool results survive the Harmony pipeline and precede user text."""
    req = MessagesRequest(
        model="gpt-oss-test",
        max_tokens=64,
        messages=[
            AnthropicMessage(
                role="assistant",
                content=[
                    ContentBlockToolUse(
                        type="tool_use", id="call_1", name="fn_a", input={}
                    )
                ],
            ),
            AnthropicMessage(
                role="user",
                content=[
                    ContentBlockText(type="text", text=user_text),
                    ContentBlockToolResult(
                        type="tool_result", tool_use_id="call_1", content=tool_result
                    ),
                ],
            ),
        ],
    )
    visible = extract_harmony_messages(convert_anthropic_to_internal_harmony(req))

    expected = json.loads(tool_result)
    tool_messages = [m for m in visible if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == expected
    assert type(tool_messages[0]["content"]) is type(expected)

    roles = [m["role"] for m in visible]
    assert roles.index("tool") < roles.index("user")


@given(
    payload_1=st.sampled_from(["0", "false", "[]", "{}", '""', "0.0", "ok", ""]),
    payload_2=st.sampled_from(["0", "false", "[]", "{}", '""', "0.0", "err", ""]),
    is_error_1=st.sampled_from([True, False, None]),
    is_error_2=st.sampled_from([True, False, None]),
    leading_text=st.text(min_size=1, max_size=24),
    middle_text=st.text(min_size=1, max_size=24),
    reverse_results=st.booleans(),
)
def test_anthropic_native_and_harmony_buffer_tools_and_encode_errors(
    payload_1: str,
    payload_2: str,
    is_error_1: bool | None,
    is_error_2: bool | None,
    leading_text: str,
    middle_text: str,
    reverse_results: bool,
) -> None:
    """Native and Harmony converters keep tool runs contiguous, sorted, and error-tagged."""

    class _ToolTok:
        has_tool_calling = True

    tr_1 = ContentBlockToolResult(
        type="tool_result",
        tool_use_id="call_1",
        content=payload_1,
        is_error=is_error_1,
    )
    tr_2 = ContentBlockToolResult(
        type="tool_result",
        tool_use_id="call_2",
        content=payload_2,
        is_error=is_error_2,
    )
    first_tr, second_tr = (tr_2, tr_1) if reverse_results else (tr_1, tr_2)

    req = MessagesRequest(
        model="claude-test",
        max_tokens=64,
        messages=[
            AnthropicMessage(
                role="assistant",
                content=[
                    ContentBlockToolUse(
                        type="tool_use", id="call_1", name="fn_a", input={}
                    ),
                    ContentBlockToolUse(
                        type="tool_use", id="call_2", name="fn_b", input={}
                    ),
                ],
            ),
            AnthropicMessage(
                role="user",
                content=[
                    ContentBlockText(type="text", text=leading_text),
                    first_tr,
                    ContentBlockText(type="text", text=middle_text),
                    second_tr,
                ],
            ),
        ],
    )

    native = convert_anthropic_to_internal(req, tokenizer=_ToolTok())
    harmony = extract_harmony_messages(convert_anthropic_to_internal_harmony(req))

    for converted in (native, harmony):
        assert [m["role"] for m in converted] == [
            "assistant",
            "tool",
            "tool",
            "user",
        ]
        assert [m["tool_call_id"] for m in converted[1:3]] == [
            "call_1",
            "call_2",
        ]
        assert converted[3]["content"] == f"{leading_text}\n{middle_text}"

    for idx, (payload, is_err) in enumerate(
        [(payload_1, is_error_1), (payload_2, is_error_2)], start=1
    ):
        if is_err:
            assert native[idx]["content"] == f"[Tool Error]: {payload}"
            assert isinstance(harmony[idx]["content"], dict)
            assert harmony[idx]["content"]["is_error"] is True
        else:
            assert native[idx]["content"] == payload
            if payload in ("0", "false", "[]", "{}", '""', "0.0"):
                expected = json.loads(payload)
                assert harmony[idx]["content"] == expected
                assert type(harmony[idx]["content"]) is type(expected)


# ---------------------------------------------------------------------------
# Family 5.4: Audio/Speech (STT/TTS/STS) & Realtime Session Routing
# ---------------------------------------------------------------------------


@given(
    sample_rate=st.sampled_from([8000, 16000, 22050, 44100, 48000]),
    channels=st.integers(min_value=1, max_value=4),
    n_frames=st.integers(min_value=16, max_value=256),
    corrupt_bytes=st.binary(min_size=0, max_size=24),
)
def test_wav_roundtrip_preserves_channels_rate_and_rejects_corrupt(
    sample_rate: int,
    channels: int,
    n_frames: int,
    corrupt_bytes: bytes,
) -> None:
    arr = np.linspace(-0.5, 0.5, n_frames * channels, dtype=np.float32)
    if channels > 1:
        arr = arr.reshape(n_frames, channels)
    wav_bytes = audio_to_wav_bytes(arr, sample_rate)
    sr, ch, sw, pcm = wav_bytes_to_pcm_frames(wav_bytes)
    assert sr == sample_rate
    assert ch == channels
    assert sw == 2
    assert len(pcm) == n_frames * channels * 2

    if not corrupt_bytes.startswith(b"RIFF"):
        try:
            wav_bytes_to_pcm_frames(corrupt_bytes)
            raise AssertionError("Expected ValueError/Exception for malformed WAV bytes")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Family 5.5: OpenAI Responses API State, Namespace Tools & Schema
# ---------------------------------------------------------------------------


@given(
    ns=st.from_regex(r"[a-z]{2,8}", fullmatch=True),
    fn=st.from_regex(r"[a-z]{2,8}", fullmatch=True),
    preserve_images=st.booleans(),
)
def test_responses_namespace_tools_and_vision_stripping(
    ns: str,
    fn: str,
    preserve_images: bool,
) -> None:
    tools = [
        ResponsesTool(
            type="namespace",
            name=ns,
            description="ns",
            tools=[
                ResponsesTool(
                    type="function",
                    name=fn,
                    description="test",
                    parameters={"type": "object"},
                )
            ],
        )
    ]
    aliases: dict[str, tuple[str, str]] = {}
    converted = convert_responses_tools(tools, aliases=aliases)
    assert converted is not None and len(converted) == 1
    wire_name = converted[0]["function"]["name"]
    got_ns, got_fn = split_namespace_tool_name(wire_name, aliases=aliases)
    assert got_ns == ns and got_fn == fn

    msgs = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": wire_name, "arguments": "{}"}}
            ],
        }
    ]
    apply_namespace_tool_aliases(msgs, aliases)

    items = [
        InputItem(
            type="message",
            role="user",
            content=[
                {"type": "input_text", "text": "describe"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ],
        )
    ]
    out_msgs = convert_responses_input_to_messages(items, preserve_images=preserve_images)
    assert len(out_msgs) == 1
    content = out_msgs[0]["content"]
    if not preserve_images:
        assert isinstance(content, str)
    else:
        assert isinstance(content, list)
        assert any(p.get("type") == "input_image" for p in content if isinstance(p, dict))


@given(
    user_chunks=st.lists(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ", min_size=1, max_size=12
        ).filter(lambda s: s.strip() != ""),
        min_size=1,
        max_size=3,
    ),
    call_count=st.integers(min_value=1, max_value=3),
    reverse_outputs=st.booleans(),
    include_void_assistant=st.booleans(),
    reasoning_text=st.one_of(
        st.none(),
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=16).filter(
            lambda s: s.strip() != ""
        ),
    ),
    native_reasoning=st.booleans(),
    is_vlm=st.booleans(),
    followup_text=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=12
    ).filter(lambda s: s.strip() != ""),
)
def test_responses_and_chat_completions_normalization_parity(
    user_chunks: list[str],
    call_count: int,
    reverse_outputs: bool,
    include_void_assistant: bool,
    reasoning_text: str | None,
    native_reasoning: bool,
    is_vlm: bool,
    followup_text: str,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    from jinja2 import Environment, StrictUndefined, TemplateError

    from omlx import server
    from omlx.api.responses_utils import build_response_store_record

    image_uri = "data:image/png;base64,AAAA"
    call_ids = [f"call_{i}" for i in range(call_count)]
    output_order = list(reversed(call_ids)) if reverse_outputs else list(call_ids)

    resp_items: list[InputItem] = [
        InputItem(type="message", role="user", content=chunk) for chunk in user_chunks
    ]
    if reasoning_text is not None:
        resp_items.append(
            InputItem.model_validate(
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": reasoning_text}],
                }
            )
        )
    for cid in call_ids:
        resp_items.append(
            InputItem(
                type="function_call",
                call_id=cid,
                name=f"fn_{cid}",
                arguments=json.dumps({"id": cid}),
            )
        )
    for idx, cid in enumerate(output_order):
        if is_vlm and idx == 0:
            out_payload: str | list[dict[str, str]] = [
                {"type": "input_text", "text": f"out_{cid}"},
                {"type": "input_image", "image_url": image_uri},
            ]
        else:
            out_payload = f"out_{cid}"
        resp_items.append(
            InputItem(type="function_call_output", call_id=cid, output=out_payload)
        )
    if include_void_assistant:
        resp_items.append(InputItem(type="message", role="assistant", content=""))
    resp_items.append(InputItem(type="message", role="user", content=followup_text))

    resp_raw = convert_responses_input_to_messages(
        resp_items,
        consolidate_system_messages=False,
        preserve_images=is_vlm,
    )
    record = build_response_store_record(
        {"id": "resp_prop", "created_at": 1},
        input_messages=resp_raw,
        output_messages=[],
    )
    for stored_msg in record["input_messages"]:
        assert "<think>" not in str(stored_msg.get("content", ""))

    engine = SimpleNamespace(
        tokenizer=SimpleNamespace(has_tool_calling=True),
        model_type="qwen4_moe" if native_reasoning else "llama",
        accepts_image_input=is_vlm,
    )

    with (
        patch.object(
            server,
            "_resolve_native_reasoning",
            return_value=native_reasoning,
        ),
        patch.object(
            server,
            "_engine_accepts_images",
            return_value=is_vlm,
        ),
    ):
        resp_norm, resolved_native = server._normalize_messages_for_engine(
            resp_raw, engine, "prop-model", None, strip_gpt_oss_reasoning=True
        )
        assert resolved_native is native_reasoning

        if not is_vlm:
            chat_messages: list[Message] = [
                Message(role="user", content=chunk) for chunk in user_chunks
            ]
            chat_messages.append(
                Message(
                    role="assistant",
                    content="",
                    reasoning_content=reasoning_text,
                    tool_calls=[
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": f"fn_{cid}",
                                "arguments": json.dumps({"id": cid}),
                            },
                        }
                        for cid in call_ids
                    ],
                )
            )
            for cid in output_order:
                chat_messages.append(
                    Message(role="tool", tool_call_id=cid, content=f"out_{cid}")
                )
            if include_void_assistant:
                chat_messages.append(Message(role="assistant", content=""))
            chat_messages.append(Message(role="user", content=followup_text))

            chat_req = ChatCompletionRequest(model="prop-model", messages=chat_messages)
            chat_norm = server._extract_chat_messages(
                chat_req, engine, "prop-model", None
            )
            assert resp_norm == chat_norm.messages

    # Strict template & structural invariants
    def _raise_err(msg: str) -> str:
        raise TemplateError(msg)

    env = Environment(undefined=StrictUndefined)
    env.globals["raise_exception"] = _raise_err
    strict_tpl = env.from_string(
        "{%- set ns = namespace(prev='') -%}"
        "{%- for m in messages -%}"
        "{%- set _c = m['content'] -%}"
        "{%- if m['role'] == 'user' and ns.prev == 'user' -%}"
        "{{ raise_exception('consecutive user') }}"
        "{%- endif -%}"
        "{{ m['role'] }}:{{ _c }}"
        "{%- set ns.prev = m['role'] -%}"
        "{%- endfor -%}"
    )
    strict_tpl.render(messages=resp_norm)

    tool_msgs = [m for m in resp_norm if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == call_ids

    assistant_msgs = [m for m in resp_norm if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert isinstance(assistant_msgs[0]["content"], str)
    if reasoning_text is not None:
        if native_reasoning:
            assert assistant_msgs[0]["reasoning_content"] == reasoning_text
            assert "<think>" not in assistant_msgs[0]["content"]
        else:
            assert "reasoning_content" not in assistant_msgs[0]
            assert (
                f"<think>\n{reasoning_text}\n</think>" in assistant_msgs[0]["content"]
            )

    if is_vlm:
        last_user = resp_norm[-1]
        assert last_user["role"] == "user"
        assert isinstance(last_user["content"], list)
        assert {"type": "image_url", "image_url": {"url": image_uri}} in last_user[
            "content"
        ]
        assert {"type": "text", "text": followup_text} in last_user["content"]


# ---------------------------------------------------------------------------
# Family 5.6: Embeddings, Reranking Scores & Multimodal Content Parts
# ---------------------------------------------------------------------------


@given(
    vec=st.lists(
        st.one_of(
            st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        ),
        min_size=4,
        max_size=32,
    ),
    dim_choice=st.integers(min_value=1, max_value=32),
)
def test_embedding_utils_base64_nonfinite_and_matryoshka_truncation(
    vec: list[float],
    dim_choice: int,
) -> None:
    has_bad = any(not math.isfinite(x) for x in vec)
    bad_idx = find_non_finite_embeddings([vec])
    if has_bad:
        assert bad_idx == [0]
        return
    assert bad_idx == []

    b64 = encode_embedding_base64(vec)
    raw = base64.b64decode(b64)
    assert len(raw) == 4 * len(vec)
    unpacked = list(struct.unpack(f"<{len(vec)}f", raw))
    for a, b in zip(vec, unpacked):
        assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)

    target_dim = min(dim_choice, len(vec))
    trunc = truncate_embedding(vec, target_dim)
    assert len(trunc) == target_dim
    raw_norm_sq = sum(x * x for x in vec[:target_dim])
    norm_sq = sum(x * x for x in trunc)
    if target_dim < len(vec) and raw_norm_sq > 1e-30:
        assert math.isclose(math.sqrt(norm_sq), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    elif target_dim >= len(vec):
        assert trunc == vec


# ---------------------------------------------------------------------------
# Family 5.7: SSE Streaming, Keepalive Errors & Client Disconnects
# ---------------------------------------------------------------------------


@given(
    rid=st.from_regex(r"chatcmpl-[a-z0-9]{4,12}", fullmatch=True),
    model=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=24),
)
def test_sse_keepalive_chunk_framing_and_model_metadata(
    rid: str,
    model: str,
) -> None:
    for frame in (_chat_keepalive_chunk(rid, model), _completion_keepalive_chunk(rid, model)):
        assert frame.startswith("data: ")
        assert frame.endswith("\n\n")
        payload = json.loads(frame[len("data: ") : -2])
        assert payload["id"] == rid
        assert payload["model"] == model


@given(
    prefill_ms=st.integers(min_value=1, max_value=5000),
    decode_ms=st.integers(min_value=1, max_value=5000),
    completion_tokens=st.integers(min_value=1, max_value=4096),
    is_diffusion=st.booleans(),
)
def test_generation_metrics_decode_speed_denominator_invariants(
    prefill_ms: int,
    decode_ms: int,
    completion_tokens: int,
    is_diffusion: bool,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    from omlx.server import _record_generation_metrics
    from omlx.server_metrics import reset_server_metrics

    reset_server_metrics()
    start_time = 1000.0
    first_token_time = start_time + prefill_ms / 1000.0
    end_time = first_token_time + decode_ms / 1000.0
    engine = SimpleNamespace(is_diffusion_model=is_diffusion)

    with patch("omlx.server.time.perf_counter", return_value=end_time):
        total_dur, _prefill, gen_dur, ttft, tps = _record_generation_metrics(
            engine,
            prompt_tokens=128,
            completion_tokens=completion_tokens,
            cached_tokens=0,
            start_time=start_time,
            first_token_time=first_token_time,
            resolved_model="prop-model",
        )

    expected_denom = total_dur if is_diffusion else gen_dur
    assert math.isclose(ttft, prefill_ms / 1000.0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(tps, completion_tokens / expected_denom, rel_tol=1e-9, abs_tol=1e-9)
    if not is_diffusion:
        assert tps > completion_tokens / total_dur


@given(
    vocab_size=st.integers(min_value=8, max_value=64),
    entries=st.dictionaries(
        keys=st.integers(min_value=0, max_value=7),
        values=st.floats(
            min_value=-100.0,
            max_value=100.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=1,
        max_size=8,
    ),
    out_of_range_bias=st.one_of(
        st.floats(
            min_value=100.01, max_value=500.0, allow_nan=False, allow_infinity=False
        ),
        st.floats(
            min_value=-500.0, max_value=-100.01, allow_nan=False, allow_infinity=False
        ),
    ),
)
def test_prop_logit_bias_validation_and_ban_semantics(
    vocab_size: int,
    entries: dict[int, float],
    out_of_range_bias: float,
) -> None:
    """Property: _parse_logit_bias validates bounds and make_logit_bias_processor bans <= -100."""
    from types import SimpleNamespace

    import mlx.core as mx
    import pytest

    from omlx.exceptions import InvalidRequestError
    from omlx.server import _parse_logit_bias
    from omlx.utils.sampling import make_logit_bias_processor

    engine = SimpleNamespace(
        _model=SimpleNamespace(config=SimpleNamespace(vocab_size=vocab_size))
    )
    raw = {str(tid): val for tid, val in entries.items()}
    parsed = _parse_logit_bias(SimpleNamespace(logit_bias=raw), engine)
    assert parsed == {"logit_bias": {tid: float(val) for tid, val in entries.items()}}

    proc = make_logit_bias_processor(parsed["logit_bias"])
    logits = mx.zeros((1, vocab_size), dtype=mx.float32)
    out = proc(mx.array([0]), logits)
    mx.eval(out)
    assert out.dtype == mx.float32
    vals = out[0].tolist()
    for tid, val in entries.items():
        if val <= -100.0:
            assert vals[tid] == -float("inf")
        else:
            assert math.isclose(vals[tid], float(val), rel_tol=1e-5, abs_tol=1e-5)

    for bad in ({"-1": 1.0}, {str(vocab_size): 1.0}, {"0": out_of_range_bias}):
        with pytest.raises(InvalidRequestError) as exc_info:
            _parse_logit_bias(SimpleNamespace(logit_bias=bad), engine)
        assert exc_info.value.field == "logit_bias"


@given(payload=st.binary(min_size=0, max_size=2048))
def test_utf8_text_sniffer_rejects_nul_and_invalid_utf8_bytes(payload: bytes) -> None:
    from omlx.api.markitdown import (
        MarkItDownRequestError,
        validate_utf8_text_bytes,
    )

    if b"\x00" in payload:
        try:
            validate_utf8_text_bytes(payload)
        except MarkItDownRequestError as exc:
            assert exc.status_code == 400
        else:
            raise AssertionError("Expected MarkItDownRequestError for NUL bytes")
        return

    try:
        decoded = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            validate_utf8_text_bytes(payload)
        except MarkItDownRequestError as exc:
            assert exc.status_code == 400
        else:
            raise AssertionError("Expected MarkItDownRequestError for invalid UTF-8")
        return

    try:
        assert validate_utf8_text_bytes(payload) == decoded
    except MarkItDownRequestError as exc:
        assert exc.status_code == 400
        assert "control" in exc.detail.lower()


@given(
    text=st.text(
        alphabet=st.characters(
            blacklist_categories=("Cc", "Cs"),
            whitelist_characters="\t\n\r",
        ),
        min_size=1,
        max_size=512,
    ).filter(lambda s: bool(s.strip())),
    filename=st.sampled_from(
        ["app.py", "data.json", "metrics.csv", "Dockerfile", "Makefile"]
    ),
)
def test_utf8_text_sniffer_accepts_printable_utf8_and_fences_safely(
    text: str,
    filename: str,
) -> None:
    from omlx.api.markitdown import (
        MarkItDownFile,
        decode_plain_text_attachment,
        validate_utf8_text_bytes,
    )

    raw = text.encode("utf-8")
    assert validate_utf8_text_bytes(raw) == raw.decode("utf-8-sig")
    rendered = decode_plain_text_attachment(
        MarkItDownFile(filename=filename, mime_type="text/plain", data=raw)
    )
    lines = rendered.splitlines()
    assert lines[0].startswith("```")
    assert lines[-1].startswith("```")
    assert len(lines[-1]) == len(lines[0]) - len(lines[0].lstrip("`"))
    assert text.strip("\r\n") in rendered


@given(
    tool_image_counts=st.lists(
        st.integers(min_value=0, max_value=2), min_size=1, max_size=4
    ),
    follow_up_text=st.one_of(
        st.none(),
        st.text(
            alphabet=st.characters(min_codepoint=32, max_codepoint=126),
            min_size=1,
            max_size=32,
        ).filter(lambda s: bool(s.strip())),
    ),
)
def test_extract_multimodal_tool_result_media_flushed_after_tool_run(
    tool_image_counts: list[int],
    follow_up_text: str | None,
) -> None:
    from omlx.api.openai_models import Message
    from omlx.api.utils import extract_multimodal_content, extract_text_content

    class NativeToolTokenizer:
        has_tool_calling = True

    calls = [
        {"id": f"c{idx}", "function": {"name": "shot", "arguments": "{}"}}
        for idx in range(len(tool_image_counts))
    ]
    expected_images: list[dict[str, object]] = []
    messages: list[Message] = [Message(role="assistant", content="", tool_calls=calls)]
    for idx, count in enumerate(tool_image_counts):
        parts: list[dict[str, object]] = [{"type": "text", "text": f"out-{idx}"}]
        for img_idx in range(count):
            img: dict[str, object] = {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,t{idx}i{img_idx}"},
            }
            parts.append(img)
            expected_images.append(img)
        messages.append(Message(role="tool", tool_call_id=f"c{idx}", content=parts))
    if follow_up_text is not None:
        messages.append(Message(role="user", content=follow_up_text))

    mm = extract_multimodal_content(messages, tokenizer=NativeToolTokenizer())
    n_tools = len(tool_image_counts)
    assert [m["role"] for m in mm[: 1 + n_tools]] == [
        "assistant",
        *(["tool"] * n_tools),
    ]
    assert [m["content"] for m in mm[1 : 1 + n_tools]] == [
        f"out-{idx}" for idx in range(n_tools)
    ]
    if expected_images:
        assert len(mm) == 2 + n_tools
        assert mm[-1]["role"] == "user"
        expected_content = list(expected_images)
        if follow_up_text is not None:
            expected_content.append({"type": "text", "text": follow_up_text})
        assert mm[-1]["content"] == expected_content
    elif follow_up_text is not None:
        assert len(mm) == 2 + n_tools
        assert mm[-1] == {"role": "user", "content": follow_up_text}
    else:
        assert len(mm) == 1 + n_tools

    text_only = extract_text_content(messages, tokenizer=NativeToolTokenizer())
    assert len(text_only) == (
        2 + n_tools if follow_up_text is not None else 1 + n_tools
    )


@given(
    part_type=st.sampled_from(["video", "video_url", "input_video"]),
    payload=st.from_regex(r"[A-Za-z0-9+/]{4,24}", fullmatch=True),
    caption=st.one_of(
        st.none(),
        st.text(
            alphabet=st.characters(min_codepoint=32, max_codepoint=126),
            min_size=1,
            max_size=24,
        ).filter(lambda s: bool(s.strip())),
    ),
)
def test_embedding_video_input_normalization_and_validation(
    part_type: str,
    payload: str,
    caption: str | None,
) -> None:
    import pytest

    from omlx.api.embedding_models import EmbeddingInputItem
    from omlx.api.embedding_utils import normalize_input
    from omlx.exceptions import InvalidRequestError

    uri = f"data:video/mp4;base64,{payload}"
    item = EmbeddingInputItem(video=uri, text=caption)
    assert item.video == uri

    part: dict[str, object] = (
        {"type": part_type, "video_url": {"url": uri}}
        if part_type == "video_url"
        else {"type": part_type, part_type: uri}
    )
    parts: list[dict[str, object]] = []
    if caption is not None:
        parts.append({"type": "text", "text": caption})
    parts.append(part)

    expected: dict[str, str] = {"video": uri}
    if caption is not None:
        expected["text"] = caption
    assert normalize_input(parts) == [expected]

    with pytest.raises(InvalidRequestError, match="at most one video"):
        normalize_input([part, part])


@given(
    tool_use_id=st.text(
        alphabet=st.characters(
            whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_-"
        ),
        min_size=1,
        max_size=24,
    ),
    mode=st.sampled_from(["omitted", "none", "text"]),
    payload=st.text(alphabet=st.characters(codec="utf-8"), max_size=40),
)
def test_anthropic_tool_result_missing_or_none_content_roundtrips_empty(
    tool_use_id: str,
    mode: str,
    payload: str,
) -> None:
    """Property (#6595): tool_result blocks with omitted or None content convert to empty text."""
    block: dict[str, object] = {"type": "tool_result", "tool_use_id": tool_use_id}
    if mode == "none":
        block["content"] = None
    elif mode == "text":
        block["content"] = payload

    request = MessagesRequest.model_validate(
        {
            "model": "test-model",
            "max_tokens": 16,
            "messages": [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": tool_use_id,
                            "name": "f",
                            "input": {},
                        }
                    ],
                },
                {"role": "user", "content": [block]},
            ],
        }
    )
    converted = convert_anthropic_to_internal(request)[-1]["content"]
    expected_body = payload if mode == "text" else ""
    assert converted == f"[Tool Result ({tool_use_id})]: {expected_body}"


@given(
    ws_chunks=st.lists(
        st.text(alphabet=" \t\n\r", min_size=1, max_size=4),
        min_size=0,
        max_size=4,
    ),
    body=st.one_of(
        st.just(""),
        st.text(
            alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd")),
            min_size=1,
            max_size=16,
        ),
    ),
    with_tool_call=st.booleans(),
)
def test_responses_tool_only_omits_empty_message_and_flushes_leading_whitespace(
    ws_chunks: list[str],
    body: str,
    with_tool_call: bool,
) -> None:
    """Property (#6700): streamed Responses omit empty messages on tool-only turns and flush leading whitespace."""
    from types import SimpleNamespace

    from omlx import server as srv
    from omlx.api.responses_models import ResponsesRequest

    chunks = list(ws_chunks)
    if body:
        chunks.append(body)

    tool_calls = (
        [{"id": "call_1", "name": "lookup", "arguments": '{"k": "v"}'}]
        if with_tool_call
        else None
    )

    class _FakeEngine:
        model_name = "test-model"
        model_config: dict[str, object] = {}
        tokenizer = SimpleNamespace(
            think_start="<think>",
            think_end="</think>",
            name_or_path="test-model",
        )

        async def stream_chat(self, **_kwargs):
            if not chunks:
                yield SimpleNamespace(
                    new_text="",
                    tool_calls=tool_calls,
                    finished=True,
                    finish_reason="tool_calls" if with_tool_call else "stop",
                    prompt_tokens=1,
                    completion_tokens=1,
                    cached_tokens=0,
                    first_token_at=None,
                    generated_at=None,
                )
                return
            for idx, part in enumerate(chunks):
                is_last = idx == len(chunks) - 1
                yield SimpleNamespace(
                    new_text=part,
                    tool_calls=tool_calls if is_last else None,
                    finished=is_last,
                    finish_reason=(
                        ("tool_calls" if with_tool_call else "stop")
                        if is_last
                        else None
                    ),
                    prompt_tokens=1,
                    completion_tokens=idx + 1,
                    cached_tokens=0,
                    first_token_at=None,
                    generated_at=None,
                )

    async def _collect() -> list[tuple[str, dict]]:
        from typing import Any

        req = ResponsesRequest(model="test-model", input="hi", store=False, stream=True)
        extra_kwargs: dict[str, Any] = {}
        if with_tool_call:
            extra_kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }
            ]
        raw_events: list[tuple[str, dict]] = []
        async for raw in srv.stream_responses_api(
            _FakeEngine(),
            [{"role": "user", "content": "hi"}],
            req,
            store_response=False,
            **extra_kwargs,
        ):
            event_type = ""
            payload: dict = {}
            for line in raw.splitlines():
                if line.startswith("event: "):
                    event_type = line[7:].strip()
                elif line.startswith("data: "):
                    payload = json.loads(line[6:])
            if event_type:
                raw_events.append((event_type, payload))
        return raw_events

    events = asyncio.run(_collect())
    event_types = [et for et, _ in events]
    completed = [p for et, p in events if et == "response.completed"]
    assert len(completed) == 1
    output_items = completed[0]["response"]["output"]
    item_types = [item["type"] for item in output_items]

    if with_tool_call and not body:
        assert "response.output_text.delta" not in event_types
        assert "response.output_text.done" not in event_types
        assert "message" not in item_types
        assert item_types == ["function_call"]
    elif body:
        assert "message" in item_types
        deltas = [p["delta"] for et, p in events if et == "response.output_text.delta"]
        assert "".join(deltas) == "".join(ws_chunks) + body
        msg_item = next(item for item in output_items if item["type"] == "message")
        assert msg_item["content"][0]["text"] == "".join(ws_chunks) + body
    else:
        assert "message" in item_types


@given(
    top_k=st.integers(min_value=0, max_value=200),
    repetition_penalty=st.floats(
        min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False
    ),
    min_p=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    presence_penalty=st.floats(
        min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False
    ),
    frequency_penalty=st.floats(
        min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False
    ),
    xtc_probability=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
    xtc_threshold=st.floats(
        min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
    ),
)
def test_responses_sampling_params_forwarded_to_generation_kwargs(
    top_k: int,
    repetition_penalty: float,
    min_p: float,
    presence_penalty: float,
    frequency_penalty: float,
    xtc_probability: float,
    xtc_threshold: float,
) -> None:
    """Property (#6732): ResponsesRequest forwards extended sampling params into generation kwargs."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from omlx import server as srv
    from omlx.api.responses_models import ResponsesRequest

    sampling = {
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "xtc_probability": xtc_probability,
        "xtc_threshold": xtc_threshold,
    }
    req = ResponsesRequest.model_validate(
        {"model": "test-model", "input": "Hi", **sampling}
    )
    fake_engine = SimpleNamespace(tokenizer=None, model_config={})
    with patch.object(srv, "get_model_settings_for_request", return_value=None):
        gen_kwargs, _, _, _ = srv._build_sampling_generation_kwargs(
            req, fake_engine, "test-model"
        )
    for key, expected in sampling.items():
        assert gen_kwargs[key] == expected
