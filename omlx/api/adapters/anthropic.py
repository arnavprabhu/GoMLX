# SPDX-License-Identifier: Apache-2.0
"""
Anthropic API adapter for oMLX.

This adapter handles conversion between Anthropic Messages API format and the
internal request/response format used by the inference engine.
"""

import json
import uuid
from typing import Any, List, Optional

from .base import (
    BaseAdapter,
    InternalMessage,
    InternalRequest,
    InternalResponse,
    StreamChunk,
)
from ..anthropic_models import (
    MessagesRequest as AnthropicMessagesRequest,
)
from ..anthropic_utils import (
    convert_anthropic_to_internal,
    convert_anthropic_tools_to_internal,
    convert_internal_to_anthropic_response,
    create_content_block_start_event,
    create_content_block_stop_event,
    create_error_event,
    create_input_json_delta_event,
    create_message_delta_event,
    create_message_start_event,
    create_message_stop_event,
    create_text_delta_event,
    create_thinking_delta_event,
    map_finish_reason_to_stop_reason,
)


class AnthropicAdapter(BaseAdapter):
    """
    Adapter for Anthropic Messages API format.

    Handles conversion between Anthropic message requests/responses
    and the internal format used by the inference engine.
    """

    def __init__(self) -> None:
        self._block_index: int = 0
        self._open_block_type: Optional[str] = None
        self._seen_tool_use: bool = False

    @property
    def name(self) -> str:
        return "anthropic"

    def parse_request(self, request: AnthropicMessagesRequest) -> InternalRequest:
        """
        Convert an Anthropic MessagesRequest to internal format.

        Args:
            request: Anthropic messages request.

        Returns:
            InternalRequest in unified format.
        """
        # Convert messages to internal format (includes system message handling)
        messages = convert_anthropic_to_internal(request)

        # Convert to InternalMessage objects
        internal_messages = []
        for msg in messages:
            internal_messages.append(
                InternalMessage(
                    role=msg.get("role", "user"),
                    content=msg.get("content", ""),
                )
            )

        # Convert tools if provided
        tools = None
        if request.tools:
            tools = convert_anthropic_tools_to_internal(request.tools)

        return InternalRequest(
            messages=internal_messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature if request.temperature is not None else 1.0,
            top_p=request.top_p if request.top_p is not None else 1.0,
            top_k=request.top_k if request.top_k is not None else 0,
            stream=request.stream or False,
            stop=request.stop_sequences,
            tools=tools,
            model=request.model,
            request_id=f"msg_{uuid.uuid4().hex[:24]}",
        )

    def format_response(
        self,
        response: InternalResponse,
        request: AnthropicMessagesRequest,
    ) -> dict:
        """
        Convert an internal response to Anthropic Messages format.

        Args:
            response: Internal response object.
            request: Original Anthropic request.

        Returns:
            Response dict in Anthropic format.
        """
        return convert_internal_to_anthropic_response(
            text=response.text,
            finish_reason=response.finish_reason,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            model=request.model,
            tool_calls=response.tool_calls,
            stop_sequence=response.stop_sequence,
        )

    def format_stream_chunk(
        self,
        chunk: StreamChunk,
        request: AnthropicMessagesRequest,
    ) -> str:
        """
        Format a streaming chunk for SSE output in Anthropic format.

        Args:
            chunk: The stream chunk to format.
            request: Original Anthropic request.

        Returns:
            SSE-formatted string.
        """
        events = []

        def _ensure_block(block_type: str, **start_kwargs: Any) -> None:
            if self._open_block_type is not None and self._open_block_type != block_type:
                events.append(create_content_block_stop_event(self._block_index))
                self._block_index += 1
                self._open_block_type = None
            if self._open_block_type is None:
                events.append(
                    create_content_block_start_event(
                        self._block_index, block_type, **start_kwargs
                    )
                )
                self._open_block_type = block_type

        if chunk.is_first:
            self._block_index = 0
            self._open_block_type = None
            self._seen_tool_use = False
            message_id = f"msg_{uuid.uuid4().hex[:24]}"
            events.append(create_message_start_event(message_id, request.model))

        if chunk.reasoning_content:
            _ensure_block("thinking")
            events.append(
                create_thinking_delta_event(self._block_index, chunk.reasoning_content)
            )

        if chunk.text:
            _ensure_block("text")
            events.append(create_text_delta_event(self._block_index, chunk.text))

        if chunk.tool_call_delta:
            tc_fn = chunk.tool_call_delta.get("function")
            tc_id = chunk.tool_call_delta.get("id", "")
            tc_name = chunk.tool_call_delta.get(
                "name",
                tc_fn.get("name", "") if isinstance(tc_fn, dict) else "",
            )
            _ensure_block("tool_use", id=tc_id, name=tc_name)
            self._seen_tool_use = True
            partial_json = json.dumps(chunk.tool_call_delta)
            events.append(
                create_input_json_delta_event(self._block_index, partial_json)
            )

        if chunk.is_last:
            if self._open_block_type is None and self._block_index == 0:
                events.append(create_content_block_start_event(0, "text"))
                self._open_block_type = "text"
            if self._open_block_type is not None:
                events.append(create_content_block_stop_event(self._block_index))
                self._open_block_type = None
            stop_reason = map_finish_reason_to_stop_reason(
                chunk.finish_reason,
                self._seen_tool_use or bool(chunk.tool_call_delta),
                stop_sequence=chunk.stop_sequence,
            )
            events.append(
                create_message_delta_event(
                    stop_reason=stop_reason,
                    output_tokens=chunk.completion_tokens,
                    stop_sequence=(
                        chunk.stop_sequence
                        if stop_reason == "stop_sequence" and chunk.stop_sequence
                        else None
                    ),
                )
            )
            events.append(create_message_stop_event())
            self._block_index = 0
            self._seen_tool_use = False

        return "".join(events)

    def format_stream_end(self, request: AnthropicMessagesRequest) -> str:
        """
        Format the stream end marker for Anthropic format.

        Anthropic doesn't use [DONE] - the message_stop event is the end.

        Args:
            request: Original Anthropic request.

        Returns:
            Empty string (no additional marker needed).
        """
        return ""

    def create_error_response(
        self,
        error: str,
        error_type: str = "api_error",
        status_code: int = 500,
    ) -> dict:
        """
        Create an error response in Anthropic format.

        Args:
            error: Error message.
            error_type: Type of error (e.g., "invalid_request_error").
            status_code: HTTP status code (not used in Anthropic format).

        Returns:
            Error response dict in Anthropic format.
        """
        return {
            "type": "error",
            "error": {
                "type": error_type,
                "message": error,
            },
        }

    def format_error_event(
        self,
        error: str,
        error_type: str = "api_error",
    ) -> str:
        """
        Create an error event in Anthropic SSE format.

        Args:
            error: Error message.
            error_type: Type of error.

        Returns:
            SSE-formatted error event.
        """
        return create_error_event(error_type, error)
