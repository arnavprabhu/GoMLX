# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer channel-protocol output parsing.

Muse Glimmer generates a sequence of channel-scoped messages::

    [HEADER]<|message|>BODY(<|eom|>|<|eot|>)<|start|>[HEADER]<|message|>...

Generation begins right after the ``<|start|>assistant`` generation prompt,
so the first emitted text is a header remnant (e.g. `` to=self``). The
header's recipient classifies the body:

- ``to=self`` — reasoning; surfaced on the stream inside oMLX's
  ``<think>``/``</think>`` markers (minimax/inkling pattern: the API layer
  extracts ``reasoning_content`` from the block).
- ``to=user`` or no recipient — the visible answer.
- ``to=commentary`` - a visible progress note; the chat template renders the
  content of a tool-call turn back under this recipient.
- any other recipient — a tool call carrying an ATEM ``<atem:invoke>``
  block; suppressed while streaming and parsed at finalize. Per the
  model's own tool-definition prompt, the payload "is not expected to be
  valid XML and is parsed with regular expressions".

``<|eom|>`` ends a message with the turn continuing; ``<|eot|>`` and
``<|end_of_text|>`` end the turn (both are eos in generation_config).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..api.grammar import mark_grammar_thinking_phase
from ..api.tool_calling import _union_keyword_types
from .output_parser import (
    BaseChannelOutputParserSession,
    ChannelProtocolSplitter,
    OutputParserFinalizeResult,
)

logger = logging.getLogger(__name__)

_MUSE_START = "<|start|>"
_MUSE_MESSAGE = "<|message|>"
_MUSE_EOM = "<|eom|>"
_MUSE_EOT = "<|eot|>"
_MUSE_END_OF_TEXT = "<|end_of_text|>"

_MUSE_MARKERS = (
    _MUSE_START,
    _MUSE_MESSAGE,
    _MUSE_EOM,
    _MUSE_EOT,
    _MUSE_END_OF_TEXT,
)

MUSE_GLIMMER_MODEL_TYPES = frozenset(
    {"muse_glimmer", "muse_glimmer_text", "muse_spark"}
)

_MUSE_ANSWER_AFTER_HEADER = f"{_MUSE_START}assistant to=user{_MUSE_MESSAGE}"
_MUSE_DIRECT_HEADERS = (f" to=user{_MUSE_MESSAGE}", f"to=user{_MUSE_MESSAGE}")
_MUSE_THINKING_HEADERS = (f" to=self{_MUSE_MESSAGE}", f"to=self{_MUSE_MESSAGE}")

_RECIPIENT_RE = re.compile(r"\bto=([^\s<]+)")

# Headers are short ("assistant to=browser.search"). A head buffer growing
# past this without <|message|> means the model went off-protocol (e.g. a
# heavily quantized checkpoint emitting plain text); flush it as visible
# text so streaming keeps working instead of buffering to finalize.
_HEAD_FLUSH_LIMIT = 96

_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)(?:</atem:invoke>|\Z)',
    re.S,
)
_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)(?:</atem:parameter>|\Z)',
    re.S,
)


class _MuseChannelSplitter(ChannelProtocolSplitter):
    """Streaming splitter for the ``<|start|>``/``<|message|>`` protocol."""

    _markers = _MUSE_MARKERS
    _head_flush_limit = _HEAD_FLUSH_LIMIT

    def __init__(self) -> None:
        super().__init__()
        self._after_commentary = False

    def _close_channel(self) -> tuple[str, str]:
        stream, visible = self._close_think()
        self._channel = None
        self._head = ""
        return stream, visible

    def _handle_marker(self, marker: str) -> tuple[str, str]:
        if marker == _MUSE_MESSAGE:
            head, self._head = self._head, ""
            match = _RECIPIENT_RE.search(head)
            recipient = match.group(1) if match else None
            if recipient == "self":
                self._channel = "thinking"
                if not self._think_open:
                    self._think_open = True
                    return "<think>", "<think>"
                return "", ""
            stream, visible = self._close_think()
            if recipient is None or recipient in ("user", "commentary"):
                if self._after_commentary:
                    stream += "\n\n"
                    visible += "\n\n"
                self._after_commentary = recipient == "commentary"
                self._channel = "text"
            else:
                self._channel = "tool"
            return stream, visible
        if marker in (_MUSE_EOT, _MUSE_END_OF_TEXT):
            self.stopped = True
            return self._close_channel()
        if marker in (_MUSE_EOM, _MUSE_START):
            return self._close_channel()
        return "", ""


def _normalize_tool_name(name: str, registered: dict[str, dict[str, Any]]) -> str:
    if name in registered:
        return name
    head, _, tail = name.partition(".")
    if head == "functions" and tail in registered:
        return tail
    if head in registered and tail in ("", head):
        return head
    return name


def _tool_param_schemas(tools: list[dict] | None) -> dict[str, dict[str, Any]]:
    """Map function name -> {param name -> JSON schema} from an OpenAI tools list."""
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn_val = tool.get("function")
        fn = fn_val if isinstance(fn_val, dict) else tool
        name = fn.get("name")
        if not isinstance(name, str):
            continue
        parameters = fn.get("parameters")
        properties = (
            parameters.get("properties") if isinstance(parameters, dict) else None
        )
        schemas[name] = properties if isinstance(properties, dict) else {}
    return schemas


def _coerce_param_value(raw: str, schema: dict[str, Any] | None) -> Any:
    """Reverse the chat template's parameter rendering.

    The template emits strings and numbers as-is (spaces not stripped),
    booleans as ``true``/``false``, ``None`` as ``null``, and lists/objects
    via ``tojson``. With a schema, string-typed parameters stay strings even
    when they look numeric; without one, JSON-decodable values are decoded.
    """
    schema_type: Any = None
    if isinstance(schema, dict):
        schema_type = schema.get("type") or _union_keyword_types(schema)
    declared = schema_type if isinstance(schema_type, list) else [schema_type]
    if "string" in declared and all(t in ("string", "null") for t in declared):
        if "null" in declared and raw.strip() == "null":
            return None
        return raw
    whole = re.fullmatch(r"\s*([+-]?\d+)(\.0*)?\s*", raw)
    if whole and all(name in ("integer", "number", "null") for name in declared):
        schema_type = "integer"
        raw = whole[1]
    if schema_type == "boolean":
        if raw.strip() == "true":
            return True
        if raw.strip() == "false":
            return False
    if schema_type in ("integer", "number"):
        try:
            return int(raw.strip()) if schema_type == "integer" else float(raw.strip())
        except ValueError:
            pass
    stripped = raw.strip()
    if stripped == "null":
        return None
    if stripped in ("true", "false"):
        return stripped == "true"
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return raw


def _extract_tool_calls(
    raw_text: str, tools: list[dict] | None
) -> list[dict[str, str]]:
    """Extract ATEM tool calls from tool-channel message bodies.

    Only bodies whose header recipient is neither ``self`` nor ``user`` are
    scanned, so ATEM examples the model may quote inside reasoning are never
    parsed as calls. The first generated message has no leading
    ``<|start|>assistant`` (the generation prompt supplied it), so one is
    prepended before matching. The header regex allows ``\\s*`` rather than
    ``\\s+`` because the streaming detokenizer strips the leading space off
    the first segment: a turn that opens directly with a tool call (common
    right after a tool-error result) arrives as ``to=bash...``, and the
    prepend then yields ``assistantto=bash...``.
    """
    schemas = _tool_param_schemas(tools)
    tool_calls: list[dict[str, str]] = []

    search_text = _MUSE_START + "assistant" + raw_text
    message_re = re.compile(
        re.escape(_MUSE_START)
        + r"assistant\s*to=([^\s<]+)\s*"
        + re.escape(_MUSE_MESSAGE)
        + r"(.*?)(?:"
        + re.escape(_MUSE_EOM)
        + r"|"
        + re.escape(_MUSE_EOT)
        + r"|"
        + re.escape(_MUSE_END_OF_TEXT)
        + r"|"
        + re.escape(_MUSE_START)
        + r"|\Z)",
        re.S,
    )
    for match in message_re.finditer(search_text):
        recipient, body = match.group(1), match.group(2)
        if recipient in ("self", "user"):
            continue
        for invoke in _INVOKE_RE.finditer(body):
            name = _normalize_tool_name(invoke.group(1), schemas)
            arguments: dict[str, Any] = {}
            for param in _PARAM_RE.finditer(invoke.group(2)):
                arguments[param.group(1)] = _coerce_param_value(
                    param.group(2), schemas.get(name, {}).get(param.group(1))
                )
            tool_calls.append(
                {
                    "name": name,
                    "arguments": json.dumps(
                        arguments, ensure_ascii=False, separators=(",", ":")
                    ),
                }
            )
    return tool_calls


class MuseGlimmerOutputParserSession(BaseChannelOutputParserSession):
    """Parser session for Muse Glimmer channel output (thinking / text / tool)."""

    def __init__(
        self,
        tokenizer: Any,
        model_path: str | None = None,
        tools: list[dict] | None = None,
    ):
        super().__init__(tokenizer, _MuseChannelSplitter(), model_path=model_path)
        self._tools = tools

    def finalize(self) -> OutputParserFinalizeResult:
        stream_text, visible_text = self._finalize_channel_stream()

        tool_calls = _extract_tool_calls(self._raw_text, self._tools)
        return OutputParserFinalizeResult(
            stream_text=stream_text,
            visible_text=visible_text,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else None,
        )


def _channel(header: str) -> dict[str, Any]:
    return {
        "type": "tag",
        "begin": header,
        "content": {"type": "any_text", "excludes": list(_MUSE_MARKERS)},
        "end": _MUSE_EOM,
    }


def _tool_calls(before: str, tools: list[dict]) -> dict[str, Any]:
    def call(prefix: str) -> dict[str, Any]:
        headers = [f"{prefix}to={t['function']['name']}{_MUSE_MESSAGE}" for t in tools]
        return {
            "type": "or",
            "elements": [{"type": "const_string", "value": h} for h in headers],
        }

    note = _channel(f"{before}to=commentary{_MUSE_MESSAGE}")
    noted_call = {
        "type": "sequence",
        "elements": [note, call(f"{_MUSE_START}assistant ")],
    }
    header = {"type": "or", "elements": [call(before), noted_call]}
    return {"type": "sequence", "elements": [header, {"type": "any_text"}]}


def compile_muse_glimmer_grammar(
    compiler: Any,
    fmt: dict[str, Any],
    *,
    max_whitespace_cnt: int,
    tools: list[dict] | None = None,
) -> Any:
    """Compile a constrained answer inside Muse Glimmer/Spark channel framing.

    Keeps the optional ``to=self`` reasoning channel open on every request
    alongside direct ``to=user`` answers: oMLX remaps ``off``/``none`` effort
    to ``low`` for templates without an off level, so masking ``to=self``
    would block the model's reasoning header. A call to one of ``tools`` may
    replace the answer, with an optional ``to=commentary`` note before it.
    """
    if fmt["type"] == "json_schema":
        fmt = {
            "type": "sequence",
            "elements": [
                {"type": "regex", "pattern": rf"[ \t\r\n]{{0,{max_whitespace_cnt}}}"},
                {**fmt, "max_whitespace_cnt": max_whitespace_cnt},
            ],
        }
    turns: list[dict[str, Any]] = [
        {"type": "tag", "begin": header, "content": fmt, "end": ""}
        for header in _MUSE_DIRECT_HEADERS
    ]
    answer_after: dict[str, Any] = {
        "type": "tag",
        "begin": _MUSE_ANSWER_AFTER_HEADER,
        "content": fmt,
        "end": "",
    }
    if tools:
        turns += [_tool_calls(" ", tools), _tool_calls("", tools)]
        call_after = _tool_calls(f"{_MUSE_START}assistant ", tools)
        answer_after = {"type": "or", "elements": [answer_after, call_after]}
    for header in _MUSE_THINKING_HEADERS:
        turns.append({"type": "sequence", "elements": [_channel(header), answer_after]})
    compiled = compiler.compile_structural_tag(
        {"type": "structural_tag", "format": {"type": "or", "elements": turns}}
    )
    return mark_grammar_thinking_phase(compiled, enabled=True, optional=True)
