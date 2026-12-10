# Copyright (c) 2023 DeepSeek
# SPDX-License-Identifier: MIT
"""DeepSeek V4 chat encoding built on ``mlx_vlm.models.deepseek_v4.encoding_dsv4``."""

import copy
import json
import logging
from typing import Any, Dict, List, Optional

import mlx_vlm.models.deepseek_v4.encoding_dsv4 as _enc
from mlx_vlm.models.deepseek_v4.encoding_dsv4 import (
    ASSISTANT_SP_TOKEN,
    DEFAULT_REASONING_EFFORT,
    DS_TASK_SP_TOKENS,
    LATEST_REMINDER_SP_TOKEN,
    REASONING_EFFORT_PROMPTS,
    TOOLS_TEMPLATE,
    USER_SP_TOKEN,
    VALID_TASKS,
    bos_token,
    decode_dsml_to_arguments,
    dsml_token,
    eos_token,
    find_last_user_index,
    merge_tool_messages,
    render_tools,
    sort_tool_results_by_call_order,
    thinking_end_token,
    thinking_start_token,
    tool_call_template,
    tool_calls_block_name,
    tool_calls_template,
    tool_calls_from_openai_format,
    tool_calls_to_openai_format,
    tools_from_openai_format,
)

logger = logging.getLogger(__name__)

supports_mid_system_messages = False

REASONING_EFFORT_ALIASES: Dict[str, str] = {
    "none": "low",
    "off": "low",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "moderate": "high",
    "high": "high",
    "xhigh": "max",
    "ultra": "max",
    "max": "max",
    "maximum": "max",
}


def normalize_reasoning_effort(value: Optional[str]) -> str:
    """Map a client-supplied reasoning effort to a supported level."""
    if not value:
        return DEFAULT_REASONING_EFFORT
    normalized = REASONING_EFFORT_ALIASES.get(str(value).strip().lower())
    if normalized is None:
        logger.warning(
            "Unknown reasoning effort %r; falling back to %r",
            value,
            DEFAULT_REASONING_EFFORT,
        )
        return DEFAULT_REASONING_EFFORT
    return normalized


def to_json(value: Any) -> str:
    """Serialize a value to JSON string."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(value, ensure_ascii=True)


def encode_arguments_to_dsml(tool_call: Dict[str, str]) -> str:
    """Convert tool_call arguments (dict or JSON string) to DSML parameter elements."""
    p_dsml_template = '<{dsml_token}parameter name="{key}" string="{is_str}">{value}</{dsml_token}parameter>'
    p_dsml_strs = []

    raw_arguments = tool_call["arguments"]
    if isinstance(raw_arguments, dict):
        arguments = raw_arguments
    else:
        try:
            arguments = json.loads(raw_arguments)
        except (TypeError, ValueError, json.JSONDecodeError):
            arguments = {"arguments": raw_arguments}

    for k, v in arguments.items():
        if isinstance(v, str):
            p_dsml_str = p_dsml_template.format(
                dsml_token=dsml_token, key=k, is_str="true", value=v
            )
        else:
            p_dsml_str = p_dsml_template.format(
                dsml_token=dsml_token, key=k, is_str="false", value=to_json(v)
            )
        p_dsml_strs.append(p_dsml_str)

    return "\n".join(p_dsml_strs)


_enc.to_json = to_json
_enc.encode_arguments_to_dsml = encode_arguments_to_dsml


def render_message(
    index: int,
    messages: List[Dict[str, Any]],
    thinking_mode: str,
    drop_thinking: bool = True,
    reasoning_effort: Optional[str] = None,
) -> str:
    return _enc.render_message(
        index,
        messages,
        thinking_mode=thinking_mode,
        drop_thinking=drop_thinking,
        reasoning_effort=normalize_reasoning_effort(reasoning_effort),
    )


def encode_messages(
    messages: List[Dict[str, Any]],
    thinking_mode: str = "thinking",
    context: Optional[List[Dict[str, Any]]] = None,
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: Optional[str] = None,
) -> str:
    return _enc.encode_messages(
        messages,
        thinking_mode=thinking_mode,
        context=context,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_default_bos_token,
        reasoning_effort=normalize_reasoning_effort(reasoning_effort),
    )


def _attach_request_tools(
    messages: List[Dict[str, Any]],
    tools: Any,
    context: Optional[List[Dict[str, Any]]] = None,
) -> tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """Attach request-level tools where the reference encoder expects them."""
    copied_messages = [copy.deepcopy(message) for message in messages]
    copied_context = (
        [copy.deepcopy(message) for message in context] if context else context
    )
    if not tools:
        return copied_messages, copied_context

    if copied_context and any(
        message.get("role") in {"system", "developer"} for message in copied_context
    ):
        return copied_messages, copied_context

    for message in copied_messages:
        if message.get("role") in {"system", "developer"}:
            message.setdefault("tools", tools)
            return copied_messages, copied_context

    copied_messages.insert(
        0,
        {"role": "system", "content": "", "tools": copy.deepcopy(tools)},
    )
    return copied_messages, copied_context


def _latest_reminder_content_as_text(content: Any) -> Optional[str]:
    """Return text-only system content, or None for unsupported content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None

    parts = []
    for block in content:
        if not isinstance(block, dict) or block.get("type", "text") != "text":
            return None
        text = block.get("text", "")
        if text is not None and not isinstance(text, str):
            return None
        if text:
            parts.append(text)
    return "\n".join(parts)


def relocate_mid_system_messages(
    messages: List[Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    """Move supported inline system runs to V4 ``latest_reminder`` context."""
    source = [copy.deepcopy(message) for message in messages]
    relocated: List[Dict[str, Any]] = []
    seen_non_system = False
    index = 0

    while index < len(source):
        message = source[index]
        if message.get("role") != "system":
            relocated.append(message)
            seen_non_system = True
            index += 1
            continue

        start = index
        parts = []
        while index < len(source) and source[index].get("role") == "system":
            text = _latest_reminder_content_as_text(source[index].get("content"))
            if text is None:
                return None
            if text:
                parts.append(text)
            index += 1

        if not seen_non_system:
            relocated.extend(source[start:index])
            continue

        next_role = source[index].get("role") if index < len(source) else None
        prev_role = relocated[-1].get("role") if relocated else None
        if prev_role not in {"user", "tool"} or next_role not in {None, "assistant"}:
            return None

        if prev_role == "user":
            associated_user = relocated.pop()
            if parts:
                relocated.append(
                    {"role": "latest_reminder", "content": "\n\n".join(parts)}
                )
            relocated.append(associated_user)
        elif parts:
            insert_at = len(relocated)
            while insert_at > 0 and relocated[insert_at - 1].get("role") == "tool":
                insert_at -= 1
            relocated.insert(
                insert_at,
                {"role": "latest_reminder", "content": "\n\n".join(parts)},
            )

    return relocated


def apply_chat_template(
    messages,
    continue_final_message: bool = False,
    add_generation_prompt: bool = False,
    **kwargs,
):
    """Expose the official encoder through mlx-lm's template callable API."""
    if continue_final_message and add_generation_prompt:
        raise ValueError(
            "Only one of continue_final_message or add_generation_prompt can be True"
        )

    if "enable_thinking" in kwargs and "thinking_mode" not in kwargs:
        kwargs["thinking_mode"] = (
            "thinking" if kwargs.pop("enable_thinking") else "chat"
        )
    else:
        kwargs.pop("enable_thinking", None)

    kwargs.setdefault("thinking_mode", "thinking")
    tools = kwargs.pop("tools", None)
    context = kwargs.get("context")
    prepared_messages, prepared_context = _attach_request_tools(
        messages,
        tools,
        context=context,
    )
    if context is not None:
        kwargs["context"] = prepared_context

    accepted = {
        "thinking_mode",
        "context",
        "drop_thinking",
        "add_default_bos_token",
        "reasoning_effort",
    }
    encode_kwargs = {key: value for key, value in kwargs.items() if key in accepted}
    out = encode_messages(prepared_messages, **encode_kwargs)

    if not add_generation_prompt:
        out = out.removesuffix(ASSISTANT_SP_TOKEN + thinking_start_token)
        out = out.removesuffix(ASSISTANT_SP_TOKEN + thinking_end_token)
    elif not (
        prepared_messages and prepared_messages[-1].get("task") is not None
    ) and not out.endswith(
        (
            ASSISTANT_SP_TOKEN + thinking_start_token,
            ASSISTANT_SP_TOKEN + thinking_end_token,
        )
    ):
        out += ASSISTANT_SP_TOKEN + (
            thinking_start_token
            if encode_kwargs.get("thinking_mode", "thinking") == "thinking"
            else thinking_end_token
        )
    if continue_final_message and messages and messages[-1].get("role") == "assistant":
        out = out.removesuffix(eos_token)
    return out


apply_chat_template.supports_mid_system_messages = (  # type: ignore[attr-defined]
    supports_mid_system_messages
)
apply_chat_template.relocate_mid_system_messages = (  # type: ignore[attr-defined]
    relocate_mid_system_messages
)

__all__ = [
    "ASSISTANT_SP_TOKEN",
    "DEFAULT_REASONING_EFFORT",
    "DS_TASK_SP_TOKENS",
    "LATEST_REMINDER_SP_TOKEN",
    "REASONING_EFFORT_ALIASES",
    "REASONING_EFFORT_PROMPTS",
    "TOOLS_TEMPLATE",
    "USER_SP_TOKEN",
    "VALID_TASKS",
    "apply_chat_template",
    "bos_token",
    "decode_dsml_to_arguments",
    "dsml_token",
    "encode_arguments_to_dsml",
    "encode_messages",
    "eos_token",
    "find_last_user_index",
    "merge_tool_messages",
    "normalize_reasoning_effort",
    "relocate_mid_system_messages",
    "render_message",
    "render_tools",
    "sort_tool_results_by_call_order",
    "supports_mid_system_messages",
    "thinking_end_token",
    "thinking_start_token",
    "to_json",
    "tool_call_template",
    "tool_calls_block_name",
    "tool_calls_from_openai_format",
    "tool_calls_template",
    "tool_calls_to_openai_format",
    "tools_from_openai_format",
]
