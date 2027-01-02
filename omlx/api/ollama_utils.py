# SPDX-License-Identifier: Apache-2.0
"""Conversion, normalization, and wire-formatting helpers for Ollama API routes."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .ollama_models import (
    OllamaMessage,
    OllamaModelDetails,
    OllamaOptions,
)
from .openai_models import ResponseFormat, ResponseFormatJsonSchema

_OLLAMA_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_NEVER_EXPIRES_AT = "0001-01-01T00:00:00Z"


def _sanitize_ollama_segment(segment: str) -> str:
    return _OLLAMA_SAFE_SEGMENT_RE.sub("-", segment).strip("-")


def ollama_model_id_candidates(model_id: str) -> list[str]:
    """Return candidate GoMLX model IDs normalized from an Ollama ``name:tag`` string.

    Mirrors the ``ollama--<name>--<tag>`` encoding produced by
    ``omlx.model_discovery._decode_ollama_model_id``.
    """
    raw = model_id.strip()
    if not raw or raw.startswith("ollama--"):
        return []

    candidates: list[str] = []

    def _add(candidate: str) -> None:
        if candidate and candidate != raw and candidate not in candidates:
            candidates.append(candidate)

    # Split optional ":tag" from the path/name portion.
    if ":" in raw:
        name_part, tag_part = raw.rsplit(":", 1)
    else:
        name_part, tag_part = raw, ""

    parts = [p for p in name_part.split("/") if p]
    if len(parts) >= 2 and parts[0] == "registry.ollama.ai":
        parts = parts[1:]
    if len(parts) >= 2 and parts[0] == "library":
        parts = parts[1:]

    cleaned_parts = [_sanitize_ollama_segment(p) for p in parts]
    cleaned_parts = [p for p in cleaned_parts if p]

    if cleaned_parts:
        if tag_part:
            cleaned_tag = _sanitize_ollama_segment(tag_part)
            if cleaned_tag:
                _add("ollama--" + "--".join([*cleaned_parts, cleaned_tag]))
        else:
            # Ollama defaults an untagged model name to ":latest".
            _add("ollama--" + "--".join([*cleaned_parts, "latest"]))
            _add("ollama--" + "--".join(cleaned_parts))

    # Also allow "<mlx-model>:latest" to resolve to "<mlx-model>" when a client
    # appends Ollama's default tag to a non-Ollama local MLX model ID.
    if tag_part == "latest" and name_part:
        _add(name_part)

    return candidates


def format_ollama_model_name(model_id: str) -> str:
    """Format a GoMLX model ID into an Ollama-friendly ``name:tag`` display name."""
    if not model_id.startswith("ollama--"):
        return model_id
    parts = [p for p in model_id.split("--")[1:] if p]
    if len(parts) >= 2:
        name = "/".join(parts[:-1])
        tag = parts[-1]
        return f"{name}:{tag}"
    if len(parts) == 1:
        return f"{parts[0]}:latest"
    return model_id


def utc_rfc3339_now() -> str:
    """Return current UTC timestamp in RFC3339 format with ``Z`` suffix."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def utc_rfc3339_from_timestamp(ts: float | None) -> str:
    """Format a POSIX timestamp as an RFC3339 UTC string."""
    if ts is None or ts <= 0:
        return utc_rfc3339_now()
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def seconds_to_ns(seconds: float | None) -> int:
    """Convert a non-negative duration in seconds to integer nanoseconds."""
    if seconds is None or seconds <= 0:
        return 0
    return int(round(seconds * 1_000_000_000))


def model_modified_at(model_path: str | None) -> str:
    """Return the RFC3339 modification time for a model path, falling back to now."""
    if model_path:
        try:
            mtime = os.path.getmtime(model_path)
            return utc_rfc3339_from_timestamp(mtime)
        except OSError:
            pass
    return utc_rfc3339_now()


def build_model_digest(model_id: str, model_path: str | None = None) -> str:
    """Return a deterministic 64-char hex digest for an Ollama tag/ps/show entry."""
    seed = f"{model_id}:{model_path or ''}".encode()
    return hashlib.sha256(seed).hexdigest()


def load_model_config_dict(model_path: str | None) -> dict[str, Any]:
    """Best-effort read of ``config.json`` from a model directory."""
    if not model_path:
        return {}
    path = Path(model_path)
    config_file = path / "config.json" if path.is_dir() else path.parent / "config.json"
    if not config_file.is_file():
        return {}
    try:
        data = json.loads(config_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def build_model_details(
    model_status: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> OllamaModelDetails:
    """Construct an ``OllamaModelDetails`` object from EnginePool status metadata."""
    family = (
        model_status.get("config_model_type")
        or model_status.get("model_type")
        or (config.get("model_type") if isinstance(config, dict) else None)
        or "mlx"
    )
    family_str = str(family)
    model_format = str(model_status.get("model_format") or "mlx")

    quant_level = ""
    sym_block = model_status.get("sym_block")
    if isinstance(sym_block, dict) and sym_block.get("bits") is not None:
        quant_level = f"SYM{sym_block['bits']}"
    elif isinstance(config, dict):
        quant = config.get("quantization")
        if isinstance(quant, dict) and quant.get("bits") is not None:
            quant_level = f"Q{quant['bits']}"

    return OllamaModelDetails(
        parent_model="",
        format=model_format,
        family=family_str,
        families=[family_str] if family_str else [],
        parameter_size="",
        quantization_level=quant_level,
    )


def compute_expires_at(
    entry: object | None,
    settings_manager: object | None = None,
    global_settings: object | None = None,
) -> str:
    """Compute Ollama ``expires_at`` RFC3339 timestamp from EngineEntry residency state."""
    if entry is None:
        return _NEVER_EXPIRES_AT
    if getattr(entry, "effective_is_pinned", False) or getattr(
        entry, "runtime_ttl_never_expire", False
    ):
        return _NEVER_EXPIRES_AT

    effective_ttl: int | None = getattr(entry, "runtime_ttl_seconds", None)
    if effective_ttl is None and settings_manager is not None:
        model_id = getattr(entry, "model_id", None)
        get_settings = getattr(settings_manager, "get_settings", None)
        if model_id and callable(get_settings):
            try:
                ms = get_settings(model_id)
                effective_ttl = getattr(ms, "ttl_seconds", None)
            except Exception:
                effective_ttl = None
    if effective_ttl is None and global_settings is not None:
        idle_cfg = getattr(global_settings, "idle_timeout", None)
        effective_ttl = getattr(idle_cfg, "idle_timeout_seconds", None)

    if effective_ttl is None:
        return _NEVER_EXPIRES_AT

    last_access = float(getattr(entry, "last_access", 0.0) or 0.0)
    if last_access <= 0:
        return utc_rfc3339_now()
    return utc_rfc3339_from_timestamp(last_access + max(0, int(effective_ttl)))


def convert_ollama_format_to_response_format(
    fmt: str | dict[str, Any] | None,
) -> ResponseFormat | None:
    """Map Ollama ``format`` (``"json"`` or JSON Schema dict) to ``ResponseFormat``."""
    if fmt is None or fmt == "":
        return None
    if isinstance(fmt, str):
        if fmt.lower() == "json":
            return ResponseFormat(type="json_object")
        raise ValueError(
            f"Unsupported Ollama format {fmt!r}; expected 'json' or a JSON Schema object."
        )
    if isinstance(fmt, dict):
        return ResponseFormat(
            type="json_schema",
            json_schema=ResponseFormatJsonSchema(
                name="ollama_schema",
                schema=fmt,
                strict=True,
            ),
        )
    raise ValueError(
        f"Unsupported Ollama format type {type(fmt).__name__}; expected 'json' or a JSON Schema object."
    )


def convert_ollama_messages(messages: list[OllamaMessage]) -> list[dict[str, Any]]:
    """Convert Ollama chat messages into GoMLX internal chat message dicts."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {"role": msg.role}
        if msg.images:
            parts: list[dict[str, Any]] = []
            if msg.content:
                parts.append({"type": "text", "text": msg.content})
            for image_b64 in msg.images:
                if image_b64.startswith("data:"):
                    url = image_b64
                else:
                    url = f"data:image/jpeg;base64,{image_b64}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            entry["content"] = parts
        else:
            entry["content"] = msg.content

        if msg.thinking is not None:
            entry["reasoning_content"] = msg.thinking

        if msg.tool_calls:
            normalized_calls: list[dict[str, Any]] = []
            for idx, tc in enumerate(msg.tool_calls):
                raw_args = tc.function.arguments
                if isinstance(raw_args, str):
                    args_str = raw_args
                else:
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                normalized_calls.append(
                    {
                        "id": tc.id or f"call_{idx}",
                        "type": tc.type or "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": args_str,
                        },
                    }
                )
            entry["tool_calls"] = normalized_calls

        if msg.role == "tool":
            if msg.tool_name:
                entry["name"] = msg.tool_name
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id

        converted.append(entry)
    return converted


def _parse_tool_arguments_dict(arguments: Any) -> dict[str, Any]:
    """Ensure tool call arguments are a JSON object (dict) per Ollama wire spec."""
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        text = arguments.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except ValueError:
            return {"raw": text}
    return {}


def convert_tool_calls_to_ollama(
    tool_calls: list[Any] | None,
) -> list[dict[str, Any]] | None:
    """Convert GoMLX/OpenAI tool calls to Ollama's ``message.tool_calls`` wire format."""
    if not tool_calls:
        return None
    result: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        if hasattr(tc, "function"):
            name = tc.function.name
            arguments = tc.function.arguments
            call_id = getattr(tc, "id", None)
        elif isinstance(tc, dict):
            fn = tc.get("function")
            if isinstance(fn, dict):
                name = fn.get("name", "")
                arguments = fn.get("arguments", {})
            else:
                name = tc.get("name", "")
                arguments = tc.get("arguments", {})
            call_id = tc.get("id") or tc.get("call_id")
        else:
            continue
        item: dict[str, Any] = {
            "function": {
                "index": idx,
                "name": str(name),
                "arguments": _parse_tool_arguments_dict(arguments),
            }
        }
        if call_id:
            item["id"] = str(call_id)
        result.append(item)
    return result or None


def map_finish_reason_to_done_reason(finish_reason: str | None) -> str:
    """Map GoMLX/OpenAI finish_reason to Ollama's ``done_reason``."""
    if finish_reason == "length":
        return "length"
    return "stop"


def options_to_sampling_proxy(
    options: OllamaOptions | None,
    *,
    model: str,
    think: bool | str | None = None,
) -> SimpleNamespace:
    """Build a lightweight request proxy carrying sampling attributes for GoMLX helpers."""
    max_tokens: int | None = None
    if (
        options is not None
        and options.num_predict is not None
        and options.num_predict > 0
    ):
        # In Ollama, -1 means unlimited and -2 means fill context.
        max_tokens = options.num_predict

    stop: list[str] | None = None
    if options is not None and options.stop is not None:
        stop = [options.stop] if isinstance(options.stop, str) else list(options.stop)

    reasoning_effort: str | None = None
    enable_thinking: bool | None = None
    if isinstance(think, bool):
        enable_thinking = think
    elif isinstance(think, str):
        normalized_think = think.strip().lower()
        if normalized_think in ("low", "medium", "high"):
            reasoning_effort = normalized_think
            enable_thinking = True
        elif normalized_think == "true":
            enable_thinking = True
        elif normalized_think in ("false", "off", "none"):
            enable_thinking = False

    return SimpleNamespace(
        model=model,
        temperature=options.temperature if options is not None else None,
        top_p=options.top_p if options is not None else None,
        top_k=options.top_k if options is not None else None,
        min_p=options.min_p if options is not None else None,
        max_tokens=max_tokens,
        max_completion_tokens=max_tokens,
        repetition_penalty=options.repeat_penalty if options is not None else None,
        presence_penalty=options.presence_penalty if options is not None else None,
        frequency_penalty=options.frequency_penalty if options is not None else None,
        seed=options.seed if options is not None else None,
        stop=stop,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        chat_template_kwargs=None,
        thinking_budget=None,
        logprobs=False,
        top_logprobs=None,
        specprefill=None,
        specprefill_keep_pct=None,
        specprefill_threshold=None,
    )


def format_ndjson_line(payload: dict[str, Any]) -> str:
    """Serialize a single Ollama NDJSON chunk terminated by a newline."""
    return json.dumps(payload, ensure_ascii=False) + "\n"
