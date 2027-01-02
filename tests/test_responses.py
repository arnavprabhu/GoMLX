# SPDX-License-Identifier: Apache-2.0
"""Tests for OpenAI Responses API models and utilities."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from omlx.api.responses_models import (
    InputItem,
    ResponseObject,
    ResponsesRequest,
    ResponsesTool,
    ResponseUsage,
    TextConfig,
    TextFormatConfig,
)
from omlx.api.responses_utils import (
    ResponseStateCorruptError,
    ResponseStateNotFoundError,
    ResponseStore,
    build_function_call_output_item,
    build_message_output_item,
    build_reasoning_output_item,
    build_response_store_record,
    build_response_usage,
    convert_responses_input_to_messages,
    convert_responses_tools,
    format_sse_event,
    normalize_response_output_to_messages,
    resolve_additional_tools,
    split_namespace_tool_name,
)
from omlx.api.shared_models import IDPrefix, generate_id

# =============================================================================
# ID Generation Tests
# =============================================================================


class TestIDGeneration:
    def test_response_id_prefix(self):
        rid = generate_id(IDPrefix.RESPONSE)
        assert rid.startswith("resp_")
        assert len(rid) == 29  # "resp_" + 24 hex chars

    def test_function_call_id_prefix(self):
        fid = generate_id(IDPrefix.FUNCTION_CALL)
        assert fid.startswith("fc_")
        assert len(fid) == 11  # "fc_" + 8 hex chars

    def test_reasoning_id_prefix(self):
        rid = generate_id(IDPrefix.REASONING)
        assert rid.startswith("rs_")
        assert len(rid) == 27  # "rs_" + 24 hex chars

    def test_unique_ids(self):
        ids = {generate_id(IDPrefix.RESPONSE) for _ in range(100)}
        assert len(ids) == 100


# =============================================================================
# Input Conversion Tests
# =============================================================================


class TestConvertResponsesInput:
    def test_string_input(self):
        messages = convert_responses_input_to_messages("Hello world")
        assert len(messages) == 1
        assert messages[0] == {"role": "user", "content": "Hello world"}

    def test_none_input(self):
        messages = convert_responses_input_to_messages(None)
        assert messages == []

    def test_instructions_prepended(self):
        messages = convert_responses_input_to_messages(
            "Hi", instructions="You are helpful"
        )
        assert len(messages) == 2
        assert messages[0] == {"role": "system", "content": "You are helpful"}
        assert messages[1] == {"role": "user", "content": "Hi"}

    def test_message_items(self):
        items = [
            InputItem(type="message", role="user", content="Hello"),
            InputItem(type="message", role="assistant", content="Hi there"),
            InputItem(type="message", role="user", content="How are you?"),
        ]
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[2]["content"] == "How are you?"

    def test_easy_input_message_no_type(self):
        """EasyInputMessage has no type field — just role and content."""
        items = [
            InputItem(role="user", content="Hello"),
            InputItem(role="assistant", content="Hi"),
        ]
        assert items[0].type is None  # No type set
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello"
        assert messages[1]["role"] == "assistant"

    def test_easy_input_message_from_dict(self):
        """Verify Pydantic parses EasyInputMessage dict (no type field)."""
        raw = {"role": "user", "content": "Hello from dict"}
        item = InputItem(**raw)
        assert item.type is None
        assert item.role == "user"
        messages = convert_responses_input_to_messages([item])
        assert messages[0]["content"] == "Hello from dict"

    def test_developer_role_maps_to_system(self):
        items = [
            InputItem(type="message", role="developer", content="Be concise"),
            InputItem(type="message", role="user", content="Hi"),
        ]
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "Be concise"
        assert messages[1]["role"] == "user"

    def test_developer_role_no_type(self):
        """EasyInputMessage with developer role (no type field)."""
        items = [InputItem(role="developer", content="Be brief")]
        messages = convert_responses_input_to_messages(items)
        assert messages[0]["role"] == "system"

    def test_instructions_and_developer_merged(self):
        """instructions + developer role in input → single system message."""
        items = [
            InputItem(role="developer", content="Working dir: /foo"),
            InputItem(role="user", content="Hello"),
        ]
        messages = convert_responses_input_to_messages(
            items, instructions="You are helpful"
        )
        # Should be exactly 2: one merged system + one user
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert "You are helpful" in messages[0]["content"]
        assert "Working dir: /foo" in messages[0]["content"]
        assert messages[1]["role"] == "user"

    def test_multiple_developer_messages_merged(self):
        """Multiple developer messages all merge into one system message."""
        items = [
            InputItem(role="developer", content="Rule 1"),
            InputItem(role="developer", content="Rule 2"),
            InputItem(role="user", content="Hi"),
        ]
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert "Rule 1" in messages[0]["content"]
        assert "Rule 2" in messages[0]["content"]

    def test_developer_position_can_be_deferred(self):
        """Server path can preserve developer/system position until template probe."""
        items = [
            InputItem(role="user", content="Hi"),
            InputItem(role="developer", content="Plan mode"),
        ]
        messages = convert_responses_input_to_messages(
            items,
            consolidate_system_messages=False,
        )
        assert [m["role"] for m in messages] == ["user", "system"]
        assert messages[1]["content"] == "Plan mode"

    def test_function_call_items(self):
        items = [
            InputItem(type="message", role="user", content="What's the weather?"),
            InputItem(
                type="function_call",
                call_id="call_abc",
                name="get_weather",
                arguments='{"location": "Paris"}',
            ),
            InputItem(
                type="function_call_output",
                call_id="call_abc",
                output='{"temp": 22}',
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        # function_call → assistant with tool_calls
        assert messages[1]["role"] == "assistant"
        assert len(messages[1]["tool_calls"]) == 1
        assert messages[1]["tool_calls"][0]["function"]["name"] == "get_weather"
        # arguments should be parsed as dict (not string) for Jinja2 chat templates
        assert messages[1]["tool_calls"][0]["function"]["arguments"] == {
            "location": "Paris"
        }
        # function_call_output → tool message
        assert messages[2]["role"] == "tool"
        assert messages[2]["tool_call_id"] == "call_abc"
        assert messages[2]["content"] == '{"temp": 22}'

    def test_multiple_function_calls_grouped(self):
        """Multiple consecutive function_calls should be grouped into one assistant message."""
        items = [
            InputItem(type="message", role="user", content="Do two things"),
            InputItem(
                type="function_call",
                call_id="call_1",
                name="fn_a",
                arguments="{}",
            ),
            InputItem(
                type="function_call",
                call_id="call_2",
                name="fn_b",
                arguments="{}",
            ),
            InputItem(
                type="function_call_output",
                call_id="call_1",
                output="result_a",
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        # user, assistant (2 tool_calls), tool (output for call_1)
        assert len(messages) == 3
        assert messages[1]["role"] == "assistant"
        assert len(messages[1]["tool_calls"]) == 2

    def test_assistant_message_merged_with_function_call(self):
        """Assistant message followed by function_call should produce a single
        assistant message (not two), preventing duplicate assistant turns that
        confuse chat templates."""
        items = [
            InputItem(type="message", role="user", content="Do something"),
            InputItem(
                type="message",
                role="assistant",
                content=[{"type": "output_text", "text": ""}],
            ),
            InputItem(
                type="function_call",
                call_id="call_abc",
                name="exec_command",
                arguments='{"cmd": "ls"}',
            ),
            InputItem(
                type="function_call_output",
                call_id="call_abc",
                output="file1.txt\nfile2.txt",
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        # user, assistant (content + tool_calls merged), tool
        assert len(messages) == 3
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == ""
        assert len(messages[1]["tool_calls"]) == 1
        assert messages[1]["tool_calls"][0]["function"]["name"] == "exec_command"
        assert messages[2]["role"] == "tool"

    def test_assistant_with_content_merged_with_function_call(self):
        """Assistant message with non-empty content merges with tool_calls."""
        items = [
            InputItem(type="message", role="user", content="Check weather"),
            InputItem(
                type="message",
                role="assistant",
                content=[{"type": "output_text", "text": "Let me check."}],
            ),
            InputItem(
                type="function_call",
                call_id="call_1",
                name="get_weather",
                arguments='{"city": "Seoul"}',
            ),
            InputItem(
                type="function_call_output",
                call_id="call_1",
                output='{"temp": 20}',
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 3
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "Let me check."
        assert len(messages[1]["tool_calls"]) == 1

    def test_multi_round_tool_calls_no_duplicate_assistant(self):
        """Multiple rounds of tool calls should not create duplicate assistant
        messages (the pattern that causes model EOS after many rounds)."""
        items = [
            InputItem(type="message", role="user", content="Explore the code"),
        ]
        # Simulate 3 rounds of tool calls (Codex pattern)
        for i in range(3):
            items.extend(
                [
                    InputItem(
                        type="message",
                        role="assistant",
                        content=[{"type": "output_text", "text": ""}],
                    ),
                    InputItem(
                        type="function_call",
                        call_id=f"call_{i}",
                        name="exec_command",
                        arguments=f'{{"cmd": "cmd_{i}"}}',
                    ),
                    InputItem(
                        type="function_call_output",
                        call_id=f"call_{i}",
                        output=f"result_{i}",
                    ),
                ]
            )
        messages = convert_responses_input_to_messages(items)
        # Count assistant messages — should be exactly 3 (one per round)
        assistant_msgs = [m for m in messages if m["role"] == "assistant"]
        assert len(assistant_msgs) == 3
        # Each assistant message should have tool_calls
        for msg in assistant_msgs:
            assert "tool_calls" in msg
            assert len(msg["tool_calls"]) == 1

    def test_output_text_content_type(self):
        """output_text content type should be parsed correctly."""
        items = [
            InputItem(
                type="message",
                role="assistant",
                content=[{"type": "output_text", "text": "Hello world"}],
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        assert messages[0]["content"] == "Hello world"

    def test_content_parts_array(self):
        items = [
            InputItem(
                type="message",
                role="user",
                content=[
                    {"type": "input_text", "text": "Hello"},
                    {"type": "input_text", "text": "World"},
                ],
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        assert messages[0]["content"] == "Hello\nWorld"

    def test_input_image_preserved_as_content_list(self):
        """input_image parts should be preserved as list for VLM processing."""
        items = [
            InputItem(
                type="message",
                role="user",
                content=[
                    {"type": "input_text", "text": "What is in this image?"},
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,abc123",
                        "detail": "high",
                    },
                ],
            ),
        ]
        messages = convert_responses_input_to_messages(items, preserve_images=True)
        content = messages[0]["content"]
        # Content should be a list (not flattened to string) when images present
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "What is in this image?"}
        assert content[1] == {
            "type": "input_image",
            "image_url": "data:image/png;base64,abc123",
            "detail": "high",
        }

    def test_input_image_url_field_fallback(self):
        """input_image with 'url' field instead of 'image_url' should also work."""
        items = [
            InputItem(
                type="message",
                role="user",
                content=[
                    {"type": "input_text", "text": "Describe"},
                    {"type": "input_image", "url": "https://example.com/img.png"},
                ],
            ),
        ]
        messages = convert_responses_input_to_messages(items, preserve_images=True)
        content = messages[0]["content"]
        assert isinstance(content, list)
        assert content[1]["image_url"] == "https://example.com/img.png"
        assert content[1]["detail"] == "auto"  # default

    def test_input_image_dropped_without_preserve_images(self):
        """Text engines get a string, as /v1/chat/completions does (#4069)."""
        items = [
            InputItem(
                type="message",
                role="user",
                content=[
                    {"type": "input_text", "text": "Reply OK."},
                    {"type": "input_image", "image_url": "data:image/png;base64,abc"},
                ],
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        assert messages[0]["content"] == "Reply OK."

    def test_text_only_content_parts_flattened(self):
        """Content with only text parts should still be flattened to string."""
        items = [
            InputItem(
                type="message",
                role="user",
                content=[
                    {"type": "input_text", "text": "Hello"},
                    {"type": "input_text", "text": "World"},
                ],
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        assert isinstance(messages[0]["content"], str)
        assert messages[0]["content"] == "Hello\nWorld"

    def test_previous_messages_prepended(self):
        prev = [{"role": "assistant", "content": "Previous answer"}]
        messages = convert_responses_input_to_messages(
            "Follow up", previous_messages=prev
        )
        assert len(messages) == 2
        assert messages[0]["role"] == "assistant"
        assert messages[1]["role"] == "user"

    def test_instructions_with_previous(self):
        prev = [{"role": "assistant", "content": "Previous"}]
        messages = convert_responses_input_to_messages(
            "New question",
            instructions="System prompt",
            previous_messages=prev,
        )
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "assistant"
        assert messages[2]["role"] == "user"

    def test_previous_system_messages_merge_with_current_instructions(self):
        prev = [{"role": "system", "content": "Previous instruction"}]
        messages = convert_responses_input_to_messages(
            "New question",
            instructions="Current instruction",
            previous_messages=prev,
        )
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert "Previous instruction" in messages[0]["content"]
        assert "Current instruction" in messages[0]["content"]

    def test_current_function_call_does_not_merge_into_previous_assistant(self):
        prev = [{"role": "assistant", "content": "Previous answer"}]
        items = [
            InputItem(
                type="function_call",
                call_id="call_next",
                name="exec_command",
                arguments='{"cmd":"pwd"}',
            )
        ]
        messages = convert_responses_input_to_messages(items, previous_messages=prev)
        assert len(messages) == 2
        assert messages[0]["content"] == "Previous answer"
        assert messages[1]["tool_calls"][0]["id"] == "call_next"

    def test_reasoning_then_message_attaches_reasoning_content(self):
        items = [
            InputItem(
                type="reasoning",
                summary=[{"type": "summary_text", "text": "step-by-step"}],
            ),
            InputItem(type="message", role="assistant", content="Final answer"),
        ]
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["content"] == "Final answer"
        assert messages[0]["reasoning_content"] == "step-by-step"

    def test_reasoning_then_function_call_attaches_reasoning_content(self):
        # Tool-call sequence: reasoning → function_call → function_call_output.
        # Reasoning must survive into the synthesized assistant tool_calls
        # message instead of being dropped on the floor.
        items = [
            InputItem(
                type="reasoning",
                summary=[{"type": "summary_text", "text": "need weather"}],
            ),
            InputItem(
                type="function_call",
                call_id="call_w",
                name="get_weather",
                arguments='{"city":"Paris"}',
            ),
            InputItem(type="function_call_output", call_id="call_w", output="sunny"),
        ]
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 2
        assert messages[0]["role"] == "assistant"
        assert messages[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert messages[0]["reasoning_content"] == "need weather"
        assert messages[1]["role"] == "tool"
        assert messages[1]["content"] == "sunny"

    def test_reasoning_with_multi_part_summary_joined(self):
        items = [
            InputItem(
                type="reasoning",
                summary=[
                    {"type": "summary_text", "text": "line1"},
                    {"type": "summary_text", "text": "line2"},
                ],
            ),
            InputItem(type="message", role="assistant", content="ok"),
        ]
        messages = convert_responses_input_to_messages(items)
        assert messages[0]["reasoning_content"] == "line1\nline2"

    def test_reasoning_orphan_then_tool_calls_only(self):
        # reasoning followed by function_call but no function_call_output
        # in the same input — reasoning still lands on the tool_calls message
        # when the final flush runs.
        items = [
            InputItem(
                type="reasoning",
                summary=[{"type": "summary_text", "text": "thinking"}],
            ),
            InputItem(
                type="function_call",
                call_id="call_x",
                name="lookup",
                arguments="{}",
            ),
        ]
        messages = convert_responses_input_to_messages(items)
        assert len(messages) == 1
        assert messages[0]["tool_calls"][0]["function"]["name"] == "lookup"
        assert messages[0]["reasoning_content"] == "thinking"

    def test_input_text_with_null_text_coerced_to_empty_string(self):
        items = [
            InputItem(
                type="message",
                role="user",
                content=[
                    {"type": "input_text", "text": None},
                    {"type": "input_text", "text": "hello"},
                ],
            )
        ]
        messages = convert_responses_input_to_messages(items)
        assert messages == [{"role": "user", "content": "\nhello"}]

    def test_input_text_only_null_text_returns_empty_content(self):
        items = [
            InputItem(
                type="message",
                role="user",
                content=[{"type": "input_text", "text": None}],
            )
        ]
        messages = convert_responses_input_to_messages(items)
        assert messages == [{"role": "user", "content": ""}]

    def test_multimodal_input_text_with_null_text_emits_empty_string(self):
        items = [
            InputItem(
                type="message",
                role="user",
                content=[
                    {"type": "input_text", "text": None},
                    {"type": "input_image", "image_url": IMAGE_URI},
                ],
            )
        ]
        messages = convert_responses_input_to_messages(items, preserve_images=True)
        assert messages == [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ""},
                    {
                        "type": "input_image",
                        "image_url": IMAGE_URI,
                        "detail": "auto",
                    },
                ],
            }
        ]

    @pytest.mark.parametrize("bad_text", [123, {"nested": "obj"}, ["a"], True])
    def test_input_text_with_non_string_raises_invalid_request(self, bad_text):
        from omlx.exceptions import InvalidRequestError

        items = [
            InputItem(
                type="message",
                role="user",
                content=[{"type": "input_text", "text": bad_text}],
            )
        ]
        with pytest.raises(InvalidRequestError) as exc_info:
            convert_responses_input_to_messages(items)
        assert exc_info.value.field == "input"


IMAGE_URI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="


class TestFunctionCallOutputMultimodal:
    """Images in function_call_output lists route to VLM, not the prompt (#2989)."""

    def _tool_round(self, outputs):
        items = [InputItem(type="message", role="user", content="take screenshots")]
        for i in range(len(outputs)):
            items.append(
                InputItem(
                    type="function_call",
                    call_id=f"call_{i}",
                    name="screenshot",
                    arguments="{}",
                )
            )
        for i, output in enumerate(outputs):
            items.append(
                InputItem(
                    type="function_call_output",
                    call_id=f"call_{i}",
                    output=output,
                )
            )
        return items

    def test_image_extracted_to_user_message(self):
        output = [
            {"type": "input_text", "text": "screenshot result"},
            {"type": "input_image", "detail": "auto", "image_url": IMAGE_URI},
        ]
        messages = convert_responses_input_to_messages(
            self._tool_round([output]), preserve_images=True
        )
        assert [m["role"] for m in messages] == ["user", "assistant", "tool", "user"]
        assert messages[2]["content"] == "screenshot result"
        assert messages[3]["content"] == [
            {"type": "input_image", "image_url": IMAGE_URI, "detail": "auto"}
        ]

    def test_parallel_outputs_keep_tool_messages_contiguous(self):
        output = [
            {"type": "input_text", "text": "shot"},
            {"type": "input_image", "detail": "auto", "image_url": IMAGE_URI},
        ]
        messages = convert_responses_input_to_messages(
            self._tool_round([output, output]), preserve_images=True
        )
        # Images flush once after the tool run, never between tool messages
        assert [m["role"] for m in messages] == [
            "user",
            "assistant",
            "tool",
            "tool",
            "user",
        ]
        assert len(messages[4]["content"]) == 2
        for msg in messages[2:4]:
            assert IMAGE_URI not in msg["content"]

    def test_images_flush_before_next_tool_round(self):
        items = self._tool_round(
            [[{"type": "input_image", "detail": "auto", "image_url": IMAGE_URI}]]
        )
        items.extend(
            [
                InputItem(
                    type="function_call",
                    call_id="call_next",
                    name="lookup",
                    arguments="{}",
                ),
                InputItem(
                    type="function_call_output",
                    call_id="call_next",
                    output="done",
                ),
            ]
        )
        messages = convert_responses_input_to_messages(items, preserve_images=True)
        assert [m["role"] for m in messages] == [
            "user",
            "assistant",
            "tool",
            "user",
            "assistant",
            "tool",
        ]
        assert messages[3]["content"][0]["type"] == "input_image"
        assert messages[5]["content"] == "done"

    def test_placeholder_without_preserve_images(self):
        output = [
            {"type": "input_text", "text": "screenshot result"},
            {"type": "input_image", "detail": "auto", "image_url": IMAGE_URI},
        ]
        messages = convert_responses_input_to_messages(self._tool_round([output]))
        assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
        assert messages[2]["content"] == "screenshot result\n(see attached image)"
        assert IMAGE_URI not in json.dumps(messages)

    def test_plain_json_list_falls_back_to_dumps(self):
        messages = convert_responses_input_to_messages(
            self._tool_round([[1, 2, 3]]), preserve_images=True
        )
        assert messages[2]["content"] == "[1, 2, 3]"
        messages = convert_responses_input_to_messages(
            self._tool_round([["a", "b"]]), preserve_images=True
        )
        assert messages[2]["content"] == '["a", "b"]'

    def test_text_only_typed_list_extracted(self):
        messages = convert_responses_input_to_messages(
            self._tool_round([[{"type": "input_text", "text": "hello"}]]),
            preserve_images=True,
        )
        assert messages[2]["content"] == "hello"


# =============================================================================
# Tool Conversion Tests
# =============================================================================


class TestConvertResponsesTools:
    def test_none_tools(self):
        assert convert_responses_tools(None) is None

    def test_empty_tools(self):
        assert convert_responses_tools([]) is None

    def test_single_tool(self):
        tools = [
            ResponsesTool(
                type="function",
                name="get_weather",
                description="Get weather info",
                parameters={
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            )
        ]
        result = convert_responses_tools(tools)
        assert result is not None
        assert len(result) == 1
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "get_weather"
        assert result[0]["function"]["description"] == "Get weather info"
        assert "parameters" in result[0]["function"]

    def test_strict_field(self):
        tools = [ResponsesTool(name="fn", strict=True)]
        result = convert_responses_tools(tools)
        assert result[0]["function"]["strict"] is True

    def test_minimal_tool(self):
        tools = [ResponsesTool(name="simple_fn")]
        result = convert_responses_tools(tools)
        assert result[0]["function"]["name"] == "simple_fn"
        assert "description" not in result[0]["function"]
        assert "parameters" not in result[0]["function"]

    def test_non_function_tools_skipped(self):
        """Non-function tool types (local_shell, mcp, etc.) should be skipped."""
        tools = [
            ResponsesTool(type="local_shell"),
            ResponsesTool(type="function", name="fn_a"),
            ResponsesTool(type="mcp"),
        ]
        result = convert_responses_tools(tools)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "fn_a"

    def test_only_non_function_tools_returns_none(self):
        tools = [ResponsesTool(type="local_shell")]
        result = convert_responses_tools(tools)
        assert result is None

    def test_namespace_tools_are_expanded(self):
        """Namespace groups hold client-executed function tools (#3371)."""
        aliases = {}
        tools = [
            ResponsesTool(
                type="namespace",
                name="mcp__demo__",
                description="Demo MCP server",
                tools=[
                    {
                        "type": "function",
                        "name": "get_weather",
                        "description": "Get the current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                    {"type": "function", "name": "get_time"},
                ],
            )
        ]
        result = convert_responses_tools(tools, aliases)
        assert result is not None
        # Wire names join the namespace like Codex's join_tool_name().
        assert [t["function"]["name"] for t in result] == [
            "mcp__demo__get_weather",
            "mcp__demo__get_time",
        ]
        assert result[0]["type"] == "function"
        assert result[0]["function"]["description"] == (
            "Get the current weather for a city."
        )
        assert result[0]["function"]["parameters"]["required"] == ["city"]
        assert aliases == {
            "mcp__demo__get_weather": ("mcp__demo__", "get_weather"),
            "mcp__demo__get_time": ("mcp__demo__", "get_time"),
        }

    def test_namespace_wire_name_survives_collision(self):
        """A flat tool already holding the joined name must not be shadowed."""
        aliases = {}
        tools = [
            ResponsesTool(type="function", name="mcp__demo__get_weather"),
            ResponsesTool(
                type="namespace",
                name="mcp__demo__",
                tools=[{"type": "function", "name": "get_weather"}],
            ),
        ]
        result = convert_responses_tools(tools, aliases)
        assert [t["function"]["name"] for t in result] == [
            "mcp__demo__get_weather",
            "mcp__demo__get_weather_2",
        ]
        assert aliases == {"mcp__demo__get_weather_2": ("mcp__demo__", "get_weather")}

    def test_split_namespace_tool_name(self):
        aliases = {"mcp__demo__get_weather": ("mcp__demo__", "get_weather")}
        assert split_namespace_tool_name("mcp__demo__get_weather", aliases) == (
            "mcp__demo__",
            "get_weather",
        )
        # Flat calls, and calls the model invented, pass through unchanged.
        assert split_namespace_tool_name("get_weather", aliases) == (
            None,
            "get_weather",
        )
        assert split_namespace_tool_name("get_weather") == (None, "get_weather")

    def test_namespace_serializes_only_when_set(self):
        namespaced = build_function_call_output_item(
            name="get_weather",
            arguments='{"city": "Paris"}',
            call_id="call_1",
            namespace="mcp__demo__",
        ).model_dump()
        assert namespaced["name"] == "get_weather"
        assert namespaced["namespace"] == "mcp__demo__"
        flat = build_function_call_output_item(
            name="get_weather", arguments="{}", call_id="call_2"
        ).model_dump()
        assert "namespace" not in flat
        # Other optional fields keep serializing as null, as before.
        assert flat["role"] is None and flat["summary"] is None

    def test_namespace_without_usable_members_contributes_nothing(self):
        tools = [
            ResponsesTool(type="namespace", name="empty__"),
            ResponsesTool.model_construct(
                type="namespace", name="junk__", tools=["not-a-tool"]
            ),
            ResponsesTool(type="function", name="fn_a"),
        ]
        result = convert_responses_tools(tools)
        assert [t["function"]["name"] for t in result] == ["fn_a"]

    def test_namespace_tool_expands_nested_function_member(self):
        aliases = {}
        tools = [
            ResponsesTool(
                type="namespace",
                name="mcp__stock",
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup_stock",
                            "description": "Look up stock.",
                            "parameters": {
                                "type": "object",
                                "properties": {"item": {"type": "string"}},
                            },
                        },
                    },
                    {"type": "custom", "function": {"name": "ignored"}},
                ],
            )
        ]
        result = convert_responses_tools(tools, aliases)
        assert result is not None
        assert [t["function"]["name"] for t in result] == ["mcp__stock__lookup_stock"]
        assert result[0]["function"]["description"] == "Look up stock."
        assert result[0]["function"]["parameters"]["properties"] == {
            "item": {"type": "string"}
        }
        assert aliases == {"mcp__stock__lookup_stock": ("mcp__stock", "lookup_stock")}


# =============================================================================
# InputItem Validation Tests
# =============================================================================


class TestResolveAdditionalTools:
    WEATHER = {"type": "function", "name": "weather"}
    TICKETS = {
        "type": "namespace",
        "name": "mcp__jira",
        "tools": [{"type": "function", "name": "search"}],
    }

    def _resolve(self, items, to_template=list, previous=None):
        aliases = {}
        messages = convert_responses_input_to_messages(
            [InputItem(**item) for item in items],
            previous_messages=previous,
            consolidate_system_messages=False,
        )
        return *resolve_additional_tools(messages, None, aliases, to_template), aliases

    def _item(self, *tools):
        return {"type": "additional_tools", "role": "developer", "tools": list(tools)}

    def test_engine_without_in_place_support_gets_one_list(self):
        user = {"role": "user", "content": "Hi"}
        messages, header, available, _ = self._resolve(
            [self._item(self.WEATHER), user, self._item(self.TICKETS)],
            to_template=None,
        )

        assert messages == [user]
        assert [tool["function"]["name"] for tool in header] == [
            "weather",
            "mcp__jira__search",
        ]
        assert available is None

    def test_redeclared_namespace_tool_keeps_its_wire_name(self):
        user = {"role": "user", "content": "Hi"}
        _, _, available, aliases = self._resolve(
            [self._item(self.TICKETS), user, self._item(self.TICKETS)]
        )

        assert [tool["function"]["name"] for tool in available] == ["mcp__jira__search"]
        assert aliases == {"mcp__jira__search": ("mcp__jira", "search")}

    @pytest.mark.parametrize("position", [1, 2, 3])
    def test_tools_added_among_parallel_calls_follow_the_results(self, position):
        turn = [
            {"type": "function_call", "call_id": "a", "name": "load"},
            {"type": "function_call", "call_id": "b", "name": "load"},
            {"type": "function_call_output", "call_id": "a", "output": "A"},
            {"type": "function_call_output", "call_id": "b", "output": "B"},
        ]
        turn.insert(position, self._item(self.WEATHER))
        messages = convert_responses_input_to_messages(
            [InputItem(**item) for item in turn], consolidate_system_messages=False
        )

        assert [message["role"] for message in messages] == [
            "assistant",
            "tool",
            "tool",
            "additional_tools",
        ]
        assert len(messages[0]["tool_calls"]) == 2

    def test_stored_response_chain_keeps_its_tools(self):
        store = ResponseStore()
        first_input = convert_responses_input_to_messages(
            [
                InputItem(**self._item(self.WEATHER)),
                InputItem(role="user", content="Hi"),
            ],
            consolidate_system_messages=False,
        )
        store.put(
            "resp_1",
            build_response_store_record(
                {"id": "resp_1"}, first_input, [{"role": "assistant", "content": "Hey"}]
            ),
        )

        messages, header, _, _ = self._resolve(
            [{"role": "user", "content": "Weather?"}],
            previous=store.resolve_chain_messages("resp_1"),
        )

        assert [message["role"] for message in messages] == [
            "user",
            "assistant",
            "user",
        ]
        assert [tool["function"]["name"] for tool in header] == ["weather"]


class TestInputItemOutputSerialization:
    """InputItem should accept list/dict output; dict serializes, list survives."""

    def test_list_output_preserved(self):
        # Lists pass through so multimodal parts stay extractable (#2989)
        item = InputItem(
            type="function_call_output",
            call_id="call_123",
            output=[{"type": "input_image", "image_url": "data:image/jpeg;base64,abc"}],
        )
        assert isinstance(item.output, list)
        assert item.output[0]["type"] == "input_image"

    def test_dict_output_serialized_to_json(self):
        item = InputItem(
            type="function_call_output",
            call_id="call_456",
            output={"result": "success", "data": [1, 2, 3]},
        )
        assert isinstance(item.output, str)
        parsed = json.loads(item.output)
        assert parsed["result"] == "success"

    def test_string_output_unchanged(self):
        item = InputItem(
            type="function_call_output",
            call_id="call_789",
            output="plain text result",
        )
        assert item.output == "plain text result"

    def test_none_output_unchanged(self):
        item = InputItem(type="function_call_output", call_id="call_000")
        assert item.output is None


# =============================================================================
# Response Building Tests
# =============================================================================


class TestBuildOutputItems:
    def test_message_output_item(self):
        item = build_message_output_item("Hello!")
        assert item.type == "message"
        assert item.role == "assistant"
        assert item.content[0].text == "Hello!"
        assert item.content[0].type == "output_text"
        assert item.status == "completed"
        assert item.id.startswith("msg_")

    def test_function_call_output_item(self):
        item = build_function_call_output_item(
            name="get_weather",
            arguments='{"location": "Paris"}',
            call_id="call_abc",
        )
        assert item.type == "function_call"
        assert item.name == "get_weather"
        assert item.call_id == "call_abc"
        assert item.arguments == '{"location": "Paris"}'
        assert item.id.startswith("fc_")

    def test_response_usage(self):
        usage = build_response_usage(100, 50)
        assert usage.input_tokens == 100
        assert usage.output_tokens == 50
        assert usage.total_tokens == 150
        assert usage.input_tokens_details.cached_tokens == 0
        assert usage.output_tokens_details.reasoning_tokens == 0

    def test_response_usage_with_cached_tokens(self):
        usage = build_response_usage(100, 50, cached_tokens=30)
        assert usage.input_tokens == 100
        assert usage.input_tokens_details.cached_tokens == 30

    def test_response_usage_with_reasoning_tokens(self):
        usage = build_response_usage(100, 50, reasoning_tokens=20, cached_tokens=30)
        assert usage.output_tokens == 50
        assert usage.output_tokens_details.reasoning_tokens == 20
        assert usage.input_tokens_details.cached_tokens == 30

    def test_build_reasoning_output_item(self):
        item = build_reasoning_output_item("Step 1: foo. Step 2: bar.")
        assert item.type == "reasoning"
        assert item.status == "completed"
        assert item.id.startswith("rs_")
        assert len(item.summary) == 1
        assert item.summary[0].type == "summary_text"
        assert item.summary[0].text == "Step 1: foo. Step 2: bar."

    def test_build_reasoning_output_item_empty_text(self):
        item = build_reasoning_output_item("")
        assert item.type == "reasoning"
        assert item.summary == []


class TestResponseObject:
    def test_defaults(self):
        resp = ResponseObject(model="test-model")
        assert resp.object == "response"
        assert resp.id.startswith("resp_")
        assert resp.status == "completed"
        assert resp.output == []

    def test_with_output(self):
        msg = build_message_output_item("Hi")
        resp = ResponseObject(
            model="test-model",
            output=[msg],
            usage=build_response_usage(10, 5),
        )
        assert len(resp.output) == 1
        assert resp.usage.total_tokens == 15

    def test_incomplete_details_on_truncation(self):
        # A max_output_tokens truncation must surface as status="incomplete"
        # with incomplete_details.reason, so clients can distinguish an
        # incomplete turn from a natural stop (the Responses API has no
        # finish_reason field).
        resp = ResponseObject(
            model="test-model",
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
        )
        assert resp.status == "incomplete"
        assert resp.incomplete_details == {"reason": "max_output_tokens"}
        dumped = resp.model_dump(exclude_none=True)
        assert dumped["incomplete_details"] == {"reason": "max_output_tokens"}

    def test_completed_response_omits_incomplete_details(self):
        resp = ResponseObject(model="test-model")
        dumped = resp.model_dump(exclude_none=True)
        assert "incomplete_details" not in dumped


# =============================================================================
# SSE Event Formatting Tests
# =============================================================================


class TestFormatSSEEvent:
    def test_dict_data(self):
        result = format_sse_event("response.created", {"id": "resp_123"})
        assert result.startswith("event: response.created\n")
        assert "data: " in result
        assert result.endswith("\n\n")
        data_line = result.split("\n")[1]
        parsed = json.loads(data_line.removeprefix("data: "))
        assert parsed["id"] == "resp_123"

    def test_string_data(self):
        result = format_sse_event("response.output_text.delta", '{"delta": "hi"}')
        assert "event: response.output_text.delta\n" in result
        assert 'data: {"delta": "hi"}\n' in result

    def test_pydantic_model(self):
        usage = ResponseUsage(input_tokens=10, output_tokens=5)
        result = format_sse_event("test", usage)
        assert "event: test\n" in result
        parsed = json.loads(result.split("\n")[1].removeprefix("data: "))
        assert parsed["input_tokens"] == 10


# =============================================================================
# Response Store Tests
# =============================================================================


class TestResponseStore:
    def test_put_and_get(self):
        store = ResponseStore(max_size=10)
        store.put("resp_1", {"id": "resp_1", "output": []})
        assert store.get("resp_1") is not None
        assert store.get("resp_1")["id"] == "resp_1"

    def test_get_nonexistent(self):
        store = ResponseStore()
        assert store.get("nonexistent") is None

    def test_delete(self):
        store = ResponseStore()
        store.put("resp_1", {"id": "resp_1"})
        assert store.delete("resp_1") is True
        assert store.get("resp_1") is None

    def test_delete_nonexistent(self):
        store = ResponseStore()
        assert store.delete("nonexistent") is False

    def test_lru_eviction(self):
        store = ResponseStore(max_size=3)
        store.put("resp_1", {"id": "resp_1"})
        store.put("resp_2", {"id": "resp_2"})
        store.put("resp_3", {"id": "resp_3"})
        # This should evict resp_1 (oldest)
        store.put("resp_4", {"id": "resp_4"})
        assert store.get("resp_1") is None
        assert store.get("resp_2") is not None
        assert store.get("resp_4") is not None
        assert len(store) == 3

    def test_lru_access_refreshes(self):
        store = ResponseStore(max_size=3)
        store.put("resp_1", {"id": "resp_1"})
        store.put("resp_2", {"id": "resp_2"})
        store.put("resp_3", {"id": "resp_3"})
        # Access resp_1 to refresh it
        store.get("resp_1")
        # Now resp_2 should be evicted (oldest after refresh)
        store.put("resp_4", {"id": "resp_4"})
        assert store.get("resp_1") is not None  # Refreshed, still here
        assert store.get("resp_2") is None  # Evicted
        assert store.get("resp_4") is not None

    def test_update_existing(self):
        store = ResponseStore(max_size=3)
        store.put("resp_1", {"id": "resp_1", "v": 1})
        store.put("resp_1", {"id": "resp_1", "v": 2})
        assert store.get("resp_1")["v"] == 2
        assert len(store) == 1

    def test_disk_persistence_round_trip(self, tmp_path):
        state_dir = tmp_path / "response-state"
        store = ResponseStore(max_size=10, state_dir=state_dir)
        public = {"id": "resp_1", "created_at": 1, "output": []}
        record = build_response_store_record(
            public, [{"role": "user", "content": "Hi"}], []
        )
        store.put("resp_1", record)

        reloaded = ResponseStore(max_size=10, state_dir=state_dir)
        assert reloaded.get("resp_1")["id"] == "resp_1"
        assert reloaded._store.get("resp_1")["input_messages"][0]["content"] == "Hi"

    def test_resolve_chain_messages(self, tmp_path):
        state_dir = tmp_path / "response-state"
        store = ResponseStore(max_size=10, state_dir=state_dir)
        store.put(
            "resp_1",
            build_response_store_record(
                {"id": "resp_1", "created_at": 1, "output": []},
                [{"role": "user", "content": "First"}],
                [{"role": "assistant", "content": "One"}],
            ),
        )
        store.put(
            "resp_2",
            build_response_store_record(
                {
                    "id": "resp_2",
                    "created_at": 2,
                    "previous_response_id": "resp_1",
                    "output": [],
                },
                [{"role": "tool", "tool_call_id": "call_1", "content": "result"}],
                [{"role": "assistant", "content": "Two"}],
            ),
        )

        messages = store.resolve_chain_messages("resp_2")
        assert [m["content"] for m in messages if "content" in m] == [
            "First",
            "One",
            "result",
            "Two",
        ]

    def test_missing_response_chain_raises_not_found(self):
        store = ResponseStore(max_size=10)
        with pytest.raises(ResponseStateNotFoundError):
            store.resolve_chain_messages("resp_missing")

    def test_missing_ancestor_raises_corrupt(self):
        store = ResponseStore(max_size=10)
        store.put(
            "resp_2",
            build_response_store_record(
                {
                    "id": "resp_2",
                    "created_at": 2,
                    "previous_response_id": "resp_missing",
                    "output": [],
                },
                [],
                [],
            ),
        )
        with pytest.raises(ResponseStateCorruptError):
            store.resolve_chain_messages("resp_2")

    @pytest.mark.asyncio
    async def test_aput_and_adelete_do_not_block_event_loop(
        self, tmp_path, monkeypatch
    ):
        import asyncio
        import threading
        import time

        state_dir = tmp_path / "response-state"
        store = ResponseStore(max_size=10, state_dir=state_dir)
        main_tid = threading.get_ident()
        worker_tids: list[int] = []
        orig_persist = store._persist_record
        orig_remove = store._remove_persisted_record

        def slow_persist(record):
            worker_tids.append(threading.get_ident())
            time.sleep(0.05)
            orig_persist(record)

        def slow_remove(response_id):
            worker_tids.append(threading.get_ident())
            time.sleep(0.05)
            orig_remove(response_id)

        monkeypatch.setattr(store, "_persist_record", slow_persist)
        monkeypatch.setattr(store, "_remove_persisted_record", slow_remove)

        try:
            ticks = 0
            stop = False

            async def heartbeat():
                nonlocal ticks
                while not stop:
                    await asyncio.sleep(0.005)
                    ticks += 1

            hb_task = asyncio.create_task(heartbeat())
            await store.aput("resp_1", {"id": "resp_1", "created_at": 1, "output": []})
            ticks_after_put = ticks
            assert await store.adelete("resp_1") is True
            ticks_after_delete = ticks - ticks_after_put
            stop = True
            await hb_task

            assert ticks_after_put >= 3
            assert ticks_after_delete >= 3
            assert len(worker_tids) == 2
            assert all(tid != main_tid for tid in worker_tids)
            assert not (state_dir / "resp_1.json").exists()
        finally:
            await store.aclose()

    @pytest.mark.asyncio
    async def test_concurrent_aput_eviction_and_adelete_match_disk(self, tmp_path):
        import asyncio

        state_dir = tmp_path / "response-state"
        store = ResponseStore(max_size=5, state_dir=state_dir)
        try:
            tasks = []
            for i in range(25):
                rid = f"resp_{i:02d}"
                tasks.append(
                    store.aput(
                        rid,
                        {"id": rid, "created_at": i, "output": [], "seq": i},
                    )
                )
                if i % 3 == 0:
                    tasks.append(store.adelete(rid))
            # Re-create one deleted ID and delete a surviving ID concurrently.
            tasks.append(
                store.aput(
                    "resp_00",
                    {"id": "resp_00", "created_at": 100, "output": [], "seq": 100},
                )
            )
            tasks.append(store.adelete("resp_24"))

            await asyncio.gather(*tasks)

            assert list(state_dir.glob("*.tmp")) == []
            disk_ids = {p.stem for p in state_dir.glob("*.json")}
            memory_ids = set(store._store.keys())
            assert disk_ids == memory_ids
            assert len(memory_ids) <= 5
            assert "resp_24" not in memory_ids

            reloaded = ResponseStore(max_size=5, state_dir=state_dir)
            assert set(reloaded._store.keys()) == memory_ids
            for rid in memory_ids:
                assert reloaded._store.get(rid) == store._store.get(rid)
        finally:
            await store.aclose()

    @pytest.mark.asyncio
    async def test_in_memory_mode_skips_executor_and_aclose_drains_threads(
        self, tmp_path
    ):
        import threading

        mem_store = ResponseStore(max_size=5)
        await mem_store.aput("resp_1", {"id": "resp_1"})
        assert await mem_store.adelete("resp_1") is True
        assert await mem_store.adelete("resp_missing") is False
        assert mem_store._io_executor is None
        mem_store.close()
        await mem_store.aclose()

        disk_store = ResponseStore(max_size=5, state_dir=tmp_path / "state")
        assert disk_store._io_executor is None
        await disk_store.aput("resp_1", {"id": "resp_1"})
        assert disk_store._io_executor is not None
        await disk_store.aclose()
        assert disk_store._io_executor is None
        alive = [
            t
            for t in threading.enumerate()
            if t.name.startswith("omlx-response-store") and t.is_alive()
        ]
        assert alive == []


# =============================================================================
# Previous Response Conversion Tests
# =============================================================================


class TestConvertStoredResponse:
    def test_message_output(self):
        output = [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello!"}],
            }
        ]
        messages = normalize_response_output_to_messages(output)
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["content"] == "Hello!"

    def test_function_call_output(self):
        output = [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Let me check."}],
            },
            {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "get_weather",
                "arguments": '{"location": "Paris"}',
            },
        ]
        messages = normalize_response_output_to_messages(output)
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["content"] == "Let me check."
        assert messages[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        # arguments should be parsed as dict for Jinja2 chat templates
        assert messages[0]["tool_calls"][0]["function"]["arguments"] == {
            "location": "Paris"
        }

    def test_empty_output(self):
        messages = normalize_response_output_to_messages([])
        assert messages == []

    def test_normalize_response_output_merges_assistant_tool_call_turn(self):
        output_items = [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Let me check."}],
            },
            {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "get_weather",
                "arguments": '{"location":"Paris"}',
            },
        ]
        messages = normalize_response_output_to_messages(output_items)
        assert len(messages) == 1
        assert messages[0]["content"] == "Let me check."
        assert messages[0]["tool_calls"][0]["id"] == "call_abc"

    def test_normalize_reasoning_then_message(self):
        output_items = [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "thinking"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "answer"}],
            },
        ]
        messages = normalize_response_output_to_messages(output_items)
        assert len(messages) == 1
        assert messages[0]["content"] == "answer"
        assert messages[0]["reasoning_content"] == "thinking"

    def test_normalize_reasoning_then_function_call(self):
        # Tool-call output sequence — reasoning must attach to the
        # synthesized assistant tool_calls message.
        output_items = [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "deciding"}],
            },
            {
                "type": "function_call",
                "call_id": "call_xyz",
                "name": "lookup",
                "arguments": '{"q":"foo"}',
            },
        ]
        messages = normalize_response_output_to_messages(output_items)
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["tool_calls"][0]["function"]["name"] == "lookup"
        assert messages[0]["reasoning_content"] == "deciding"


# =============================================================================
# Request Model Tests
# =============================================================================


class TestResponsesRequest:
    def test_minimal_request(self):
        req = ResponsesRequest(model="test-model")
        assert req.model == "test-model"
        assert req.input is None
        assert req.stream is False
        assert req.store is None

    @pytest.mark.parametrize(
        ("field", "value"),
        [("top_k", "abc"), ("repetition_context_size", "abc")],
    )
    def test_malformed_sampling_integer_is_rejected(self, field, value):
        with pytest.raises(ValidationError, match=field):
            ResponsesRequest(model="test", **{field: value})

    def test_string_input(self):
        req = ResponsesRequest(model="test", input="Hello")
        assert req.input == "Hello"

    def test_item_input(self):
        req = ResponsesRequest(
            model="test",
            input=[InputItem(type="message", role="user", content="Hi")],
        )
        assert len(req.input) == 1
        assert req.input[0].type == "message"

    def test_with_tools(self):
        req = ResponsesRequest(
            model="test",
            input="Hi",
            tools=[ResponsesTool(name="fn_a", description="Does A")],
        )
        assert len(req.tools) == 1
        assert req.tools[0].name == "fn_a"

    def test_text_format(self):
        req = ResponsesRequest(
            model="test",
            input="Hi",
            text=TextConfig(format=TextFormatConfig(type="json_object")),
        )
        assert req.text.format.type == "json_object"

    def test_codex_fields(self):
        """Codex CLI sends include, service_tier, prompt_cache_key, etc."""
        req = ResponsesRequest(
            model="test",
            input=[InputItem(role="user", content="Hi")],
            stream=True,
            store=False,
            include=["reasoning.encrypted_content"],
            service_tier="auto",
            prompt_cache_key="test-key",
            reasoning={"effort": "high", "summary": "auto"},
            parallel_tool_calls=True,
        )
        assert req.include == ["reasoning.encrypted_content"]
        assert req.service_tier == "auto"
        assert req.prompt_cache_key == "test-key"
        assert req.reasoning["effort"] == "high"

    def test_chat_template_kwargs(self):
        req = ResponsesRequest(
            model="test",
            input="Hi",
            chat_template_kwargs={"enable_thinking": False},
        )
        assert req.chat_template_kwargs == {"enable_thinking": False}

    def test_extra_fields_allowed(self):
        """Unknown fields should not cause validation errors."""
        req = ResponsesRequest(
            model="test",
            input="Hi",
            some_future_field="value",
            another_field=42,
        )
        assert req.model == "test"

    def test_input_item_extra_fields(self):
        """InputItem should accept unknown fields for forward compatibility."""
        item = InputItem(
            type="message",
            role="user",
            content="Hi",
            phase="final_answer",
        )
        assert item.role == "user"

    def test_request_from_codex_like_json(self):
        """Parse a request body similar to what Codex CLI sends."""
        raw = {
            "model": "Qwen3.5-122B-A10B-4bit",
            "instructions": "You are a helpful assistant.",
            "input": [
                {"role": "user", "content": "Hello!"},
            ],
            "tools": [
                {"type": "local_shell"},
                {
                    "type": "function",
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                    "strict": True,
                },
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "reasoning": {"effort": "xhigh", "summary": "auto"},
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
        }
        req = ResponsesRequest(**raw)
        assert req.model == "Qwen3.5-122B-A10B-4bit"
        assert req.stream is True
        assert len(req.input) == 1
        assert req.input[0].role == "user"
        assert req.input[0].type is None  # EasyInputMessage
        assert len(req.tools) == 2
        assert req.tools[0].type == "local_shell"
        assert req.tools[1].name == "read_file"


class TestResponsesStreamErrorFraming:
    """Tests that stream_responses_api emits native response.failed across all phases."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("phase", ["setup", "streaming", "finalization"])
    async def test_errors_across_phases_emit_response_failed_without_done(
        self, monkeypatch, phase
    ):
        from types import SimpleNamespace
        from omlx import server
        from omlx.engine.base import GenerationOutput

        async def stream_chat(**kwargs):
            if phase == "streaming":
                raise RuntimeError("responses streaming failure")
                yield None
            yield GenerationOutput(
                text="hello",
                new_text="hello",
                prompt_tokens=5,
                completion_tokens=1,
                finished=True,
            )

        engine = SimpleNamespace(
            tokenizer=None,
            model_type="llama",
            stream_chat=stream_chat,
        )
        if phase == "setup":
            monkeypatch.setattr(
                server,
                "_create_stream_tool_filters",
                lambda *args, **kwargs: (_ for _ in ()).throw(
                    RuntimeError("responses setup failure")
                ),
            )
        elif phase == "finalization":
            monkeypatch.setattr(
                server,
                "_flush_stream_text_filters",
                lambda *args, **kwargs: (_ for _ in ()).throw(
                    RuntimeError("responses finalization failure")
                ),
            )

        request = ResponsesRequest(
            model="test-model", input="Hi", stream=True, store=False
        )
        state = server._ResponsesStreamState()
        frames = [
            frame
            async for frame in server.stream_responses_api(
                engine,
                [{"role": "user", "content": "Hi"}],
                request,
                store_response=False,
                stream_state=state,
            )
        ]

        assert not any("[DONE]" in frame for frame in frames)
        events = [json.loads(frame.split("data: ", 1)[1]) for frame in frames]
        assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
        assert events[-1]["type"] == "response.failed"
        assert events[-1]["response"]["status"] == "failed"
        assert events[-1]["response"]["error"] == {
            "code": "server_error",
            "message": f"responses {phase} failure",
        }
        assert state.prefilling is False


def _render_strict_chat_template(messages: list[dict]) -> str:
    """Render messages with a strict Jinja2 template (Gemma/Mistral/Llama rules).

    Enforces:
    - Every message has a string or list `content` key (StrictUndefined).
    - No consecutive `user` roles (alternating role rule).
    - No void assistant turns (empty content without tool_calls or reasoning_content).
    - Tool outputs follow the preceding assistant tool_calls ID order.
    """
    from jinja2 import Environment, StrictUndefined, TemplateError

    def _raise_error(msg: str) -> str:
        raise TemplateError(msg)

    env = Environment(undefined=StrictUndefined)
    env.globals["raise_exception"] = _raise_error
    template = env.from_string(
        "{%- set ns = namespace(prev_role='', expected_ids=[], tool_idx=0) -%}"
        "{%- for m in messages -%}"
        "{%- set _content = m['content'] -%}"
        "{%- if m['role'] == 'user' and ns.prev_role == 'user' -%}"
        "{{ raise_exception('Conversation roles must alternate: consecutive user') }}"
        "{%- endif -%}"
        "{%- if m['role'] == 'assistant' -%}"
        "{%- set tcs = m.get('tool_calls') or [] -%}"
        "{%- set rc = m.get('reasoning_content') or '' -%}"
        "{%- if (not _content) and (not tcs) and (not rc) -%}"
        "{{ raise_exception('Void assistant message') }}"
        "{%- endif -%}"
        "{%- set ns.expected_ids = [] -%}"
        "{%- for tc in tcs -%}"
        "{%- set ns.expected_ids = ns.expected_ids + [tc['id']] -%}"
        "{%- endfor -%}"
        "{%- set ns.tool_idx = 0 -%}"
        "<|assistant|>{%- if rc -%}<|thought|>{{ rc }}</|thought|>{%- endif -%}"
        "{{ _content }}{%- for tc in tcs -%}<|call:{{ tc['function']['name'] }}|>{{ tc['function']['arguments'] }}{%- endfor -%}"
        "{%- elif m['role'] == 'tool' -%}"
        "{%- if ns.tool_idx < ns.expected_ids|length and m['tool_call_id'] != ns.expected_ids[ns.tool_idx] -%}"
        "{{ raise_exception('Tool output out of order: ' ~ m['tool_call_id']) }}"
        "{%- endif -%}"
        "{%- set ns.tool_idx = ns.tool_idx + 1 -%}"
        "<|tool:{{ m['tool_call_id'] }}|>{{ _content }}"
        "{%- else -%}"
        "<|{{ m['role'] }}|>{{ _content }}"
        "{%- endif -%}"
        "{%- set ns.prev_role = m['role'] -%}"
        "{%- endfor -%}"
    )
    return str(template.render(messages=messages))


class TestResponsesMessageNormalization:
    """Regression tests for routing /v1/responses through shared normalization."""

    def test_flush_pending_tool_calls_sets_empty_string_content(self):
        items = [
            InputItem(type="message", role="user", content="Check weather"),
            InputItem(
                type="function_call",
                call_id="call_1",
                name="get_weather",
                arguments='{"city": "Paris"}',
            ),
        ]
        input_msgs = convert_responses_input_to_messages(items)
        assert input_msgs[1]["role"] == "assistant"
        assert input_msgs[1]["content"] == ""
        assert input_msgs[1]["tool_calls"][0]["function"]["arguments"] == {
            "city": "Paris"
        }

        output_msgs = normalize_response_output_to_messages(
            [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Paris"}',
                }
            ]
        )
        assert output_msgs[0]["role"] == "assistant"
        assert output_msgs[0]["content"] == ""

    def test_extract_text_content_preserves_parsed_args_and_namespace(self):
        from types import SimpleNamespace

        from omlx.api.utils import extract_text_content

        items = [
            InputItem(type="message", role="user", content="Run search"),
            InputItem(
                type="function_call",
                call_id="call_ns",
                name="search",
                namespace="docs_mcp",
                arguments='{"tags": ["a", "b"]}',
            ),
            InputItem(type="function_call_output", call_id="call_ns", output="ok"),
        ]
        raw_msgs = convert_responses_input_to_messages(
            items, consolidate_system_messages=False
        )
        tokenizer = SimpleNamespace(has_tool_calling=True)
        normalized = extract_text_content(
            raw_msgs, tokenizer=tokenizer, consolidate_system_messages=False
        )
        tc_func = normalized[1]["tool_calls"][0]["function"]
        assert tc_func["name"] == "search"
        assert tc_func["arguments"] == {"tags": ["a", "b"]}
        assert tc_func["namespace"] == "docs_mcp"

    @pytest.mark.parametrize("native_reasoning", [False, True])
    def test_strict_template_multi_turn_normalization(
        self, monkeypatch, native_reasoning
    ):
        from types import SimpleNamespace

        from omlx import server

        engine = SimpleNamespace(
            tokenizer=SimpleNamespace(has_tool_calling=True),
            model_type="qwen4_moe" if native_reasoning else "llama",
            accepts_image_input=False,
        )
        monkeypatch.setattr(
            server,
            "_resolve_native_reasoning",
            lambda resolved_model, eng, entry=None: native_reasoning,
        )
        monkeypatch.setattr(
            server,
            "_engine_accepts_images",
            lambda eng: bool(getattr(eng, "accepts_image_input", False)),
        )

        items = [
            InputItem(type="message", role="user", content="First question"),
            InputItem(type="message", role="user", content="Extra context"),
            InputItem(
                type="reasoning",
                summary=[{"type": "summary_text", "text": "plan two calls"}],
            ),
            InputItem(
                type="function_call",
                call_id="call_1",
                name="read_file",
                arguments='{"path": "a.py"}',
            ),
            InputItem(
                type="function_call",
                call_id="call_2",
                name="read_file",
                arguments='{"path": "b.py"}',
            ),
            InputItem(type="function_call_output", call_id="call_2", output="B"),
            InputItem(type="function_call_output", call_id="call_1", output="A"),
            InputItem(type="message", role="assistant", content=""),
            InputItem(type="message", role="user", content="Now summarize"),
        ]
        raw_msgs = convert_responses_input_to_messages(
            items, consolidate_system_messages=False
        )
        normalized, resolved_native = server._normalize_messages_for_engine(
            raw_msgs, engine, "test-model", None, strip_gpt_oss_reasoning=True
        )
        assert resolved_native is native_reasoning

        rendered = _render_strict_chat_template(normalized)
        assert "First question\n\nExtra context" in rendered
        assert [m["role"] for m in normalized] == [
            "user",
            "assistant",
            "tool",
            "tool",
            "user",
        ]
        assert [m["tool_call_id"] for m in normalized[2:4]] == ["call_1", "call_2"]
        if native_reasoning:
            assert normalized[1]["reasoning_content"] == "plan two calls"
            assert normalized[1]["content"] == ""
        else:
            assert "reasoning_content" not in normalized[1]
            assert "<think>\nplan two calls\n</think>" in normalized[1]["content"]

    def test_vlm_tool_images_merged_with_following_user_turn(self, monkeypatch):
        from types import SimpleNamespace

        from omlx import server

        engine = SimpleNamespace(
            tokenizer=SimpleNamespace(has_tool_calling=True),
            model_type="qwen2_vl",
            accepts_image_input=True,
        )
        monkeypatch.setattr(
            server,
            "_resolve_native_reasoning",
            lambda resolved_model, eng, entry=None: False,
        )
        monkeypatch.setattr(
            server,
            "_engine_accepts_images",
            lambda eng: bool(getattr(eng, "accepts_image_input", False)),
        )

        items = [
            InputItem(type="message", role="user", content="Inspect screen"),
            InputItem(
                type="function_call",
                call_id="call_img",
                name="screenshot",
                arguments="{}",
            ),
            InputItem(
                type="function_call_output",
                call_id="call_img",
                output=[
                    {"type": "input_text", "text": "captured"},
                    {"type": "input_image", "image_url": IMAGE_URI},
                ],
            ),
            InputItem(type="message", role="user", content="What is shown?"),
        ]
        raw_msgs = convert_responses_input_to_messages(
            items, consolidate_system_messages=False, preserve_images=True
        )
        normalized, _ = server._normalize_messages_for_engine(
            raw_msgs, engine, "vlm-model", None, strip_gpt_oss_reasoning=True
        )

        _render_strict_chat_template(normalized)
        assert [m["role"] for m in normalized] == ["user", "assistant", "tool", "user"]
        user_content = normalized[-1]["content"]
        assert isinstance(user_content, list)
        assert {"type": "image_url", "image_url": {"url": IMAGE_URI}} in user_content
        assert {"type": "text", "text": "What is shown?"} in user_content

    def test_gpt_oss_strips_reasoning_without_inlining(self, monkeypatch):
        from types import SimpleNamespace

        from omlx import server

        engine = SimpleNamespace(
            tokenizer=SimpleNamespace(has_tool_calling=True),
            model_type="gpt_oss",
            accepts_image_input=False,
        )
        monkeypatch.setattr(
            server,
            "_resolve_native_reasoning",
            lambda resolved_model, eng, entry=None: False,
        )
        monkeypatch.setattr(
            server,
            "_engine_accepts_images",
            lambda eng: bool(getattr(eng, "accepts_image_input", False)),
        )

        raw_msgs = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "Answer",
                "reasoning_content": "secret chain",
            },
            {"role": "user", "content": "Next"},
        ]
        normalized, _ = server._normalize_messages_for_engine(
            raw_msgs, engine, "gpt-oss-model", None, strip_gpt_oss_reasoning=True
        )
        assert "reasoning_content" not in normalized[1]
        assert normalized[1]["content"] == "Answer"
        assert "<think>" not in normalized[1]["content"]
        # Caller dict must not be mutated
        assert raw_msgs[1]["reasoning_content"] == "secret chain"

    def test_engine_message_extractor_takes_precedence(self, monkeypatch):
        from types import SimpleNamespace

        from omlx import server

        sentinel = [{"role": "user", "content": "from-custom-extractor"}]
        called = {}

        def custom_extractor(
            messages,
            max_tool_result_tokens,
            tokenizer,
            consolidate_system_messages=True,
        ):
            called["consolidate"] = consolidate_system_messages
            return sentinel

        engine = SimpleNamespace(
            tokenizer=SimpleNamespace(has_tool_calling=True),
            model_type="gemma4",
            accepts_image_input=False,
            message_extractor=custom_extractor,
        )
        monkeypatch.setattr(
            server,
            "_resolve_native_reasoning",
            lambda resolved_model, eng, entry=None: False,
        )

        normalized, _ = server._normalize_messages_for_engine(
            [{"role": "user", "content": "hello"}],
            engine,
            "gemma4",
            None,
            strip_gpt_oss_reasoning=True,
        )
        assert normalized is sentinel
        assert called["consolidate"] is False

    def test_responses_and_chat_completions_normalization_parity(self, monkeypatch):
        from types import SimpleNamespace

        from omlx import server
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = SimpleNamespace(
            tokenizer=SimpleNamespace(has_tool_calling=True),
            model_type="llama",
            accepts_image_input=False,
        )
        monkeypatch.setattr(
            server,
            "_resolve_native_reasoning",
            lambda resolved_model, eng, entry=None: False,
        )
        monkeypatch.setattr(
            server,
            "_engine_accepts_images",
            lambda eng: bool(getattr(eng, "accepts_image_input", False)),
        )

        resp_items = [
            InputItem(type="message", role="user", content="Part 1"),
            InputItem(type="message", role="user", content="Part 2"),
            InputItem(
                type="reasoning",
                summary=[{"type": "summary_text", "text": "think step"}],
            ),
            InputItem(
                type="function_call",
                call_id="call_a",
                name="tool_a",
                arguments='{"x": 1}',
            ),
            InputItem(
                type="function_call",
                call_id="call_b",
                name="tool_b",
                arguments='{"y": 2}',
            ),
            InputItem(type="function_call_output", call_id="call_b", output="res_b"),
            InputItem(type="function_call_output", call_id="call_a", output="res_a"),
            InputItem(type="message", role="assistant", content=""),
            InputItem(type="message", role="user", content="Final"),
        ]
        resp_raw = convert_responses_input_to_messages(
            resp_items, consolidate_system_messages=False
        )
        resp_norm, _ = server._normalize_messages_for_engine(
            resp_raw, engine, "llama", None, strip_gpt_oss_reasoning=True
        )

        chat_req = ChatCompletionRequest(
            model="llama",
            messages=[
                Message(role="user", content="Part 1"),
                Message(role="user", content="Part 2"),
                Message(
                    role="assistant",
                    content="",
                    reasoning_content="think step",
                    tool_calls=[
                        {
                            "id": "call_a",
                            "type": "function",
                            "function": {"name": "tool_a", "arguments": '{"x": 1}'},
                        },
                        {
                            "id": "call_b",
                            "type": "function",
                            "function": {"name": "tool_b", "arguments": '{"y": 2}'},
                        },
                    ],
                ),
                Message(role="tool", tool_call_id="call_b", content="res_b"),
                Message(role="tool", tool_call_id="call_a", content="res_a"),
                Message(role="assistant", content=""),
                Message(role="user", content="Final"),
            ],
        )
        chat_norm = server._extract_chat_messages(chat_req, engine, "llama", None)
        assert resp_norm == chat_norm.messages

    @pytest.mark.asyncio
    async def test_create_response_normalizes_and_keeps_stored_state_un_inlined(
        self, monkeypatch
    ):
        from types import SimpleNamespace

        from omlx import server
        from omlx.engine.base import GenerationOutput

        store = ResponseStore()
        captured_messages: list[list[dict]] = []

        class _FakeLease:
            def limit_gpu_power(self, _limit):
                return None

            async def release(self):
                return None

        engine = SimpleNamespace(
            tokenizer=SimpleNamespace(
                has_tool_calling=True,
                encode=lambda text, add_special_tokens=False: text.split(),
            ),
            model_type="llama",
            accepts_image_input=False,
        )

        async def _fake_get_engine(_model, lease=None):
            return engine

        async def _fake_prepare_prompt(
            _engine, messages, _tools, _ct_kwargs, **_kwargs
        ):
            captured_messages.append([dict(m) for m in messages])
            _render_strict_chat_template(messages)
            return messages, None

        async def _fake_preflight(_engine, _lease, _messages, _http_req, _kwargs):
            return "req_test_1"

        async def _fake_nonstream(*_args, **_kwargs):
            return SimpleNamespace(
                output=GenerationOutput(
                    text="Done",
                    new_text="Done",
                    prompt_tokens=10,
                    completion_tokens=2,
                    finished=True,
                ),
                cleaned_text="Done",
                tool_calls=[],
                cleaned_thinking="model thought",
                elapsed=0.01,
                speed_text="200 tok/s",
            )

        async def _fake_json_or_keepalive(
            _http_req, coro, lease=None, headers=None, protocol=None
        ):
            return json.loads(await coro)

        monkeypatch.setattr(server._server_state, "responses_store", store)
        monkeypatch.setattr(
            server,
            "_engine_accepts_images",
            lambda eng: bool(getattr(eng, "accepts_image_input", False)),
        )
        monkeypatch.setattr(
            server, "get_engine_pool", lambda: SimpleNamespace(get_entry=lambda _: None)
        )
        monkeypatch.setattr(server, "_LLMEngineLease", lambda *_a, **_k: _FakeLease())
        monkeypatch.setattr(server, "get_engine_for_model", _fake_get_engine)
        monkeypatch.setattr(server, "_serving_model_id", lambda _l, m: m)
        monkeypatch.setattr(server, "get_model_settings_for_request", lambda _m: None)
        monkeypatch.setattr(
            server, "_prepare_and_validate_prompt", _fake_prepare_prompt
        )
        monkeypatch.setattr(server, "_preflight_chat_request", _fake_preflight)
        monkeypatch.setattr(server, "_run_nonstream_chat_and_extract", _fake_nonstream)
        monkeypatch.setattr(
            server, "_json_response_or_keepalive", _fake_json_or_keepalive
        )
        monkeypatch.setattr(
            server,
            "_resolve_native_reasoning",
            lambda resolved_model, eng, entry=None: False,
        )

        req1 = ResponsesRequest(
            model="llama-strict",
            input=[
                InputItem(type="message", role="user", content="Turn 1a"),
                InputItem(type="message", role="user", content="Turn 1b"),
                InputItem(
                    type="reasoning",
                    summary=[{"type": "summary_text", "text": "prior thought"}],
                ),
                InputItem(
                    type="function_call",
                    call_id="call_1",
                    name="fn_a",
                    arguments='{"k": 1}',
                ),
                InputItem(
                    type="function_call",
                    call_id="call_2",
                    name="fn_b",
                    arguments='{"k": 2}',
                ),
                InputItem(type="function_call_output", call_id="call_2", output="r2"),
                InputItem(type="function_call_output", call_id="call_1", output="r1"),
                InputItem(type="message", role="assistant", content=""),
                InputItem(type="message", role="user", content="Continue"),
            ],
            store=True,
            stream=False,
        )
        resp1 = await server.create_response(req1, SimpleNamespace(headers={}), True)
        assert len(captured_messages) == 1
        prompt_msgs_1 = captured_messages[0]
        assert [m["tool_call_id"] for m in prompt_msgs_1 if m["role"] == "tool"] == [
            "call_1",
            "call_2",
        ]
        assert "<think>\nprior thought\n</think>" in prompt_msgs_1[1]["content"]

        # Stored record must remain model-agnostic (no <think> inlining)
        stored_1 = store._store.get(resp1["id"])
        assert stored_1 is not None
        for msg in stored_1["input_messages"]:
            assert "<think>" not in str(msg.get("content", ""))
        assert stored_1["input_messages"][2]["content"] == ""
        assert stored_1["input_messages"][2]["reasoning_content"] == "prior thought"
        for msg in stored_1["output_messages"]:
            assert "<think>" not in str(msg.get("content", ""))

        # Second turn chained via previous_response_id renders cleanly on strict template
        req2 = ResponsesRequest(
            model="llama-strict",
            previous_response_id=resp1["id"],
            input="Follow up question",
            store=True,
            stream=False,
        )
        await server.create_response(req2, SimpleNamespace(headers={}), True)
        assert len(captured_messages) == 2
        prompt_msgs_2 = captured_messages[1]
        assert any(
            "<think>\nmodel thought\n</think>" in str(m.get("content", ""))
            for m in prompt_msgs_2
            if m["role"] == "assistant"
        )


class TestResponsesDeveloperSystemConsolidation:
    def test_consolidates_previous_developer_role_and_list_system_content(self):
        previous_messages = [
            {
                "role": "developer",
                "content": [{"type": "text", "text": "Prior developer rule"}],
            },
            {"role": "user", "content": "First turn"},
            {"role": "assistant", "content": "First reply"},
        ]

        messages = convert_responses_input_to_messages(
            input_data="Follow up",
            instructions="Top instruction",
            previous_messages=previous_messages,
            consolidate_system_messages=True,
        )

        assert messages[0] == {
            "role": "system",
            "content": "Top instruction\n\nPrior developer rule",
        }
        assert [m["role"] for m in messages[1:]] == ["user", "assistant", "user"]


class TestResponsesDeepCopyIsolationAndRegressions:
    """Tests for mutation isolation and redundant deep-copy elimination."""

    def test_resolve_chain_messages_mutation_does_not_corrupt_store(self):
        store = ResponseStore(max_size=10)
        store.put(
            "resp_1",
            build_response_store_record(
                {"id": "resp_1", "created_at": 1, "output": []},
                [{"role": "user", "content": "Original prompt"}],
                [
                    {
                        "role": "assistant",
                        "content": "Original reply",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": {"path": "a.py"},
                                },
                            }
                        ],
                    }
                ],
            ),
        )

        chain = store.resolve_chain_messages("resp_1")
        chain[0]["content"] = "MUTATED"
        chain[1]["tool_calls"][0]["function"]["name"] = "MUTATED_TOOL"
        chain[1]["tool_calls"][0]["function"]["arguments"]["path"] = "mutated.py"

        fresh = store.resolve_chain_messages("resp_1")
        assert fresh[0]["content"] == "Original prompt"
        assert fresh[1]["tool_calls"][0]["function"]["name"] == "read_file"
        assert fresh[1]["tool_calls"][0]["function"]["arguments"]["path"] == "a.py"

    def test_store_get_mutation_isolation_and_lru_order(self):
        store = ResponseStore(max_size=2)
        store.put(
            "resp_1",
            build_response_store_record(
                {
                    "id": "resp_1",
                    "created_at": 1,
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Hello"}],
                        }
                    ],
                },
                [{"role": "user", "content": "Hi"}],
                [{"role": "assistant", "content": "Hello"}],
            ),
        )
        store.put(
            "resp_2",
            build_response_store_record(
                {"id": "resp_2", "created_at": 2, "output": []},
                [{"role": "user", "content": "Second"}],
                [],
            ),
        )

        got = store.get("resp_1")
        assert got is not None
        got["output"][0]["content"][0]["text"] = "CORRUPTED"

        # Accessing resp_1 via get() must refresh LRU so resp_2 is evicted next.
        store.put("resp_3", {"id": "resp_3", "created_at": 3, "output": []})
        assert store.get("resp_2") is None
        fresh = store.get("resp_1")
        assert fresh is not None
        assert fresh["output"][0]["content"][0]["text"] == "Hello"

    def test_store_get_returns_isolated_public_response(self):
        store = ResponseStore(max_size=10)
        input_msgs = [{"role": "user", "content": "Prompt"}]
        output_msgs = [{"role": "assistant", "content": "Reply"}]
        public = {
            "id": "resp_1",
            "created_at": 1,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello"}],
                }
            ],
        }
        store.put(
            "resp_1",
            build_response_store_record(public, input_msgs, output_msgs),
            copy_record=False,
        )

        result = store.get("resp_1")
        assert result == public
        result["output"][0]["content"][0]["text"] = "Mutated"

        assert store.get("resp_1") == public
        record = store._store.get("resp_1")
        assert record["input_messages"] == input_msgs
        assert record["output_messages"] == output_msgs

    @pytest.mark.asyncio
    async def test_store_response_state_async_and_lifespan_shutdown_closes_store(
        self, tmp_path, monkeypatch
    ):
        import threading

        from omlx import server

        state_dir = tmp_path / "response-state"
        store = ResponseStore(max_size=10, state_dir=state_dir)
        monkeypatch.setattr(server._server_state, "responses_store", store)
        monkeypatch.setattr(server._server_state, "engine_pool", None)
        monkeypatch.setattr(server._server_state, "global_settings", None)
        monkeypatch.setattr(server._server_state, "gpu_power_limiter", None)
        monkeypatch.setattr(server._server_state, "process_memory_enforcer", None)
        monkeypatch.setattr(server._server_state, "hf_downloader", None)
        monkeypatch.setattr(server._server_state, "ms_downloader", None)
        monkeypatch.setattr(server._server_state, "mcp_manager", None)

        public = {
            "id": "resp_async_1",
            "created_at": 1,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Async done"}],
                }
            ],
        }
        input_messages = [{"role": "user", "content": "Async start"}]

        async with server.lifespan(server.app):
            await server._store_response_state_async(
                public, input_messages=input_messages
            )
            input_messages[0]["content"] = "Mutated"
            public["output"][0]["content"][0]["text"] = "Mutated"
            assert store._io_executor is not None

        assert store._io_executor is None
        alive = [
            t
            for t in threading.enumerate()
            if t.name.startswith("omlx-response-store") and t.is_alive()
        ]
        assert alive == []
        reloaded = ResponseStore(max_size=10, state_dir=state_dir)
        stored = reloaded._store.get("resp_async_1")
        assert stored is not None
        assert stored["input_messages"] == [{"role": "user", "content": "Async start"}]
        assert (
            stored["public_response"]["output"][0]["content"][0]["text"] == "Async done"
        )

    @pytest.mark.asyncio
    async def test_lifespan_shutdown_handles_mocked_responses_store(self, monkeypatch):
        from unittest.mock import MagicMock

        from omlx import server

        mock_state = MagicMock()
        mock_state.engine_pool = None
        mock_state.global_settings = None
        mock_state.distributed_inference_enabled = False
        mock_state.gpu_power_limiter = None
        mock_state.process_memory_enforcer = None
        mock_state.hf_downloader = None
        mock_state.ms_downloader = None
        mock_state.mcp_manager = None
        monkeypatch.setattr(server, "_server_state", mock_state)

        async with server.lifespan(server.app):
            pass

    @pytest.mark.asyncio
    @pytest.mark.parametrize("store_flag", [True, False])
    async def test_chained_create_response_prep_converts_input_once(
        self, monkeypatch, store_flag
    ):
        from types import SimpleNamespace

        from omlx import server

        store = ResponseStore(max_size=10)
        store.put(
            "resp_1",
            build_response_store_record(
                {"id": "resp_1", "created_at": 1, "output": []},
                [{"role": "user", "content": "Turn 1"}],
                [{"role": "assistant", "content": "Reply 1"}],
            ),
            copy_record=False,
        )
        store.put(
            "resp_2",
            build_response_store_record(
                {
                    "id": "resp_2",
                    "created_at": 2,
                    "previous_response_id": "resp_1",
                    "output": [],
                },
                [{"role": "user", "content": "Turn 2"}],
                [{"role": "assistant", "content": "Reply 2"}],
            ),
            copy_record=False,
        )

        class _StopAfterPrepError(Exception):
            pass

        captured_messages: list[dict] = []
        convert_calls = 0
        real_convert = server.convert_responses_input_to_messages

        def counting_convert(*args, **kwargs):
            nonlocal convert_calls
            convert_calls += 1
            return real_convert(*args, **kwargs)

        def capture_after_prep(messages, namespace_aliases):
            captured_messages.extend(messages)
            raise _StopAfterPrepError()

        async def fake_get_engine(model_name, lease=None):
            return SimpleNamespace(model_type="qwen", tokenizer=None)

        monkeypatch.setattr(server._server_state, "responses_store", store)
        monkeypatch.setattr(server, "get_engine_for_model", fake_get_engine)
        monkeypatch.setattr(server, "_serving_model_id", lambda lease, m: m)
        monkeypatch.setattr(server, "_engine_accepts_images", lambda engine: False)
        monkeypatch.setattr(
            server, "convert_responses_input_to_messages", counting_convert
        )
        monkeypatch.setattr(server, "apply_namespace_tool_aliases", capture_after_prep)

        req = ResponsesRequest(
            model="test-model",
            instructions="System prompt",
            previous_response_id="resp_2",
            store=store_flag,
            input="Turn 3",
        )
        with pytest.raises(_StopAfterPrepError):
            await server.create_response(req, SimpleNamespace(headers={}), True)

        assert convert_calls == 1
        assert [m["content"] for m in captured_messages] == [
            "System prompt",
            "Turn 1",
            "Reply 1",
            "Turn 2",
            "Reply 2",
            "Turn 3",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "raw_input",
        [
            None,
            "Hello string",
            [
                InputItem(type="message", role="developer", content="Dev note"),
                InputItem(type="message", role="user", content="List question"),
            ],
        ],
    )
    async def test_create_response_message_order_matches_reference_converter(
        self, monkeypatch, raw_input
    ):
        from types import SimpleNamespace

        from omlx import server

        store = ResponseStore(max_size=10)
        store.put(
            "resp_prev",
            build_response_store_record(
                {"id": "resp_prev", "created_at": 1, "output": []},
                [{"role": "user", "content": "Earlier"}],
                [{"role": "assistant", "content": "Earlier reply"}],
            ),
            copy_record=False,
        )
        expected = convert_responses_input_to_messages(
            raw_input,
            instructions="Top instructions",
            previous_messages=store.resolve_chain_messages("resp_prev"),
            consolidate_system_messages=False,
            preserve_images=False,
        )

        class _StopAfterPrepError(Exception):
            pass

        captured: list[dict] = []

        def capture_messages(messages, namespace_aliases):
            captured.extend(messages)
            raise _StopAfterPrepError()

        async def fake_get_engine(model_name, lease=None):
            return SimpleNamespace(model_type="qwen", tokenizer=None)

        monkeypatch.setattr(server._server_state, "responses_store", store)
        monkeypatch.setattr(server, "get_engine_for_model", fake_get_engine)
        monkeypatch.setattr(server, "_serving_model_id", lambda lease, m: m)
        monkeypatch.setattr(server, "_engine_accepts_images", lambda engine: False)
        monkeypatch.setattr(server, "apply_namespace_tool_aliases", capture_messages)

        req = ResponsesRequest(
            model="test-model",
            instructions="Top instructions",
            previous_response_id="resp_prev",
            store=False,
            input=raw_input,
        )
        with pytest.raises(_StopAfterPrepError):
            await server.create_response(req, SimpleNamespace(headers={}), True)

        assert captured == expected

    @pytest.mark.asyncio
    async def test_create_response_preserves_unmodified_input_messages_in_store(
        self, monkeypatch
    ):
        from types import SimpleNamespace

        from omlx import server
        from omlx.engine.base import GenerationOutput

        store = ResponseStore(max_size=10)
        seen_engine_messages: list[dict] = []

        class _FakeTokenizer:
            chat_template = "{% if m.role == 'tool' %}{{ m.tool_calls }}{% endif %}"

            def encode(self, text, add_special_tokens=False):
                return text.split()

            def decode(self, tokens, skip_special_tokens=True):
                return " ".join(tokens)

        engine = SimpleNamespace(
            model_type="gpt_oss",
            tokenizer=_FakeTokenizer(),
            is_diffusion_model=False,
        )

        async def fake_get_engine(model_name, lease=None):
            return engine

        async def fake_prepare_prompt(eng, messages, *args, **kwargs):
            return messages, None

        async def fake_preflight(eng, lease, messages, http_req, chat_kwargs):
            seen_engine_messages.extend(copy.deepcopy(messages))
            return "req_test_1"

        async def fake_run_nonstream(eng, lease, messages, chat_kwargs, **kwargs):
            return SimpleNamespace(
                output=GenerationOutput(
                    text="Final answer",
                    new_text="Final answer",
                    prompt_tokens=10,
                    completion_tokens=3,
                    finished=True,
                ),
                cleaned_text="Final answer",
                tool_calls=[],
                cleaned_thinking="",
                elapsed=0.01,
                speed_text="100 tok/s",
            )

        async def fake_json_or_keepalive(http_req, coro, **kwargs):
            return await coro

        monkeypatch.setattr(server._server_state, "responses_store", store)
        monkeypatch.setattr(server, "get_engine_for_model", fake_get_engine)
        monkeypatch.setattr(server, "_serving_model_id", lambda lease, m: m)
        monkeypatch.setattr(server, "_engine_accepts_images", lambda eng: False)
        from omlx.model_settings import ModelSettings

        monkeypatch.setattr(
            server,
            "get_model_settings_for_request",
            lambda model: ModelSettings(max_tool_result_tokens=4),
        )
        monkeypatch.setattr(
            server,
            "get_engine_pool",
            lambda: SimpleNamespace(get_entry=lambda model: None),
        )
        monkeypatch.setattr(server, "_apply_message_extractor", lambda *a, **kw: None)
        monkeypatch.setattr(
            server, "_merge_chat_template_kwargs", lambda *a, **kw: ({}, None)
        )
        monkeypatch.setattr(
            server, "_resolve_tools_for_template", lambda *a, **kw: a[1]
        )
        monkeypatch.setattr(server, "_prepare_and_validate_prompt", fake_prepare_prompt)
        monkeypatch.setattr(server, "_preflight_chat_request", fake_preflight)
        monkeypatch.setattr(
            server, "_run_nonstream_chat_and_extract", fake_run_nonstream
        )
        monkeypatch.setattr(
            server, "_json_response_or_keepalive", fake_json_or_keepalive
        )
        monkeypatch.setattr(server, "_estimate_reasoning_tokens", lambda *a, **kw: 0)

        long_tool_output = " ".join(f"word{i}" for i in range(40))
        req = ResponsesRequest(
            model="test-model",
            store=True,
            stream=False,
            tools=[
                ResponsesTool(
                    type="namespace",
                    name="fs",
                    tools=[{"type": "function", "name": "read", "parameters": {}}],
                )
            ],
            input=[
                InputItem(
                    type="reasoning",
                    summary=[{"type": "summary_text", "text": "keep my reasoning"}],
                ),
                InputItem(
                    type="function_call",
                    call_id="call_ns_1",
                    name="read",
                    namespace="fs",
                    arguments='{"path":"x"}',
                ),
                InputItem(
                    type="function_call_output",
                    call_id="call_ns_1",
                    output=long_tool_output,
                ),
            ],
        )

        expected_input = [item.model_dump() for item in req.input]

        body_json = await server.create_response(req, SimpleNamespace(headers={}), True)
        response_data = json.loads(body_json)
        stored_record = store._store.get(response_data["id"])
        assert stored_record is not None
        # Verify in-place mutations actually ran on messages sent to the engine:
        # 1) namespace tool call aliased to wire name "fs__read"
        # 2) gpt_oss stripped reasoning_content
        # 3) tool output was truncated
        assert (
            seen_engine_messages[0]["tool_calls"][0]["function"]["name"] == "fs__read"
        )
        assert "reasoning_content" not in seen_engine_messages[0]
        assert seen_engine_messages[1]["content"] != long_tool_output

        # Verify stored input_messages remain completely unmodified:
        stored_input = stored_record["input_messages"]
        assert stored_input[0]["tool_calls"][0]["function"]["name"] == "read"
        assert stored_input[0]["tool_calls"][0]["function"]["namespace"] == "fs"
        assert stored_input[0]["reasoning_content"] == "keep my reasoning"
        assert stored_input[1]["content"] == long_tool_output

        # Verify the caller's own request objects were not mutated either.
        assert [item.model_dump() for item in req.input] == expected_input


class TestResponsesStrictBoundaries:
    """Regression tests for strict Pydantic ingress and converter guards."""

    def test_namespace_tool_members_validated_at_ingress(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ResponsesRequest.model_validate(
                {
                    "model": "test",
                    "input": "hi",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "fs",
                            "tools": [{"type": "function", "name": 123}],
                        }
                    ],
                }
            )

        valid = ResponsesRequest.model_validate(
            {
                "model": "test",
                "input": "hi",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "fs",
                        "extra_ns_field": True,
                        "tools": [
                            {
                                "type": "function",
                                "name": "read",
                                "parameters": {"type": "object"},
                                "future_field": "ok",
                            }
                        ],
                    }
                ],
            }
        )
        assert valid.tools is not None
        assert valid.tools[0].tools is not None
        assert valid.tools[0].tools[0].name == "read"

    def test_convert_responses_tools_wraps_member_validation_error(self):
        from omlx.exceptions import InvalidRequestError

        tool = ResponsesTool.model_construct(
            type="namespace",
            name="fs",
            tools=[{"type": "function", "name": 123}],
        )
        with pytest.raises(InvalidRequestError) as exc_info:
            convert_responses_tools([tool])
        assert exc_info.value.field == "tools"

    @pytest.mark.parametrize(
        "item_payload",
        [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_text", "text": 123}],
            },
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": 123}],
            },
        ],
    )
    def test_input_item_rejects_non_string_text_at_ingress(self, item_payload):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ResponsesRequest.model_validate({"model": "test", "input": [item_payload]})

    @pytest.mark.parametrize(
        "item",
        [
            InputItem.model_construct(
                type="function_call_output",
                call_id="call_1",
                output=[{"type": "input_text", "text": 123}],
            ),
            InputItem.model_construct(
                type="reasoning",
                summary=[{"type": "summary_text", "text": 123}],
            ),
        ],
    )
    def test_convert_responses_input_rejects_non_string_text_directly(self, item):
        from omlx.exceptions import InvalidRequestError

        with pytest.raises(InvalidRequestError) as exc_info:
            convert_responses_input_to_messages([item])
        assert exc_info.value.field == "input"

    def test_system_message_with_input_image_consolidates_cleanly(self):
        items = [
            InputItem(
                type="message",
                role="system",
                content=[
                    {"type": "input_text", "text": "Be concise."},
                    {"type": "input_image", "image_url": "https://example.com/a.png"},
                ],
            ),
            InputItem(type="message", role="user", content="Hi"),
        ]
        messages = convert_responses_input_to_messages(
            items,
            preserve_images=True,
            consolidate_system_messages=True,
        )
        assert messages == [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
        ]

    def test_http_endpoints_reject_malformed_payloads_before_engine_load(
        self, monkeypatch
    ):
        from fastapi.testclient import TestClient

        from omlx import server

        engine_called = False

        async def fail_if_called(*args, **kwargs):
            nonlocal engine_called
            engine_called = True
            raise AssertionError("get_engine_for_model must not be called")

        monkeypatch.setattr(server, "get_engine_for_model", fail_if_called)
        client = TestClient(server.app, raise_server_exceptions=False)

        chat_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": "not-a-dict",
                },
            },
        )
        assert chat_resp.status_code == 422

        responses_payloads = [
            {
                "model": "test-model",
                "input": "hi",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "fs",
                        "tools": [{"type": "function", "name": 123}],
                    }
                ],
            },
            {
                "model": "test-model",
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": [{"type": "input_text", "text": 123}],
                    }
                ],
            },
            {
                "model": "test-model",
                "input": [
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": 123}],
                    }
                ],
            },
        ]
        for payload in responses_payloads:
            resp = client.post("/v1/responses", json=payload)
            assert resp.status_code == 422

        assert engine_called is False


@pytest.mark.asyncio
async def test_create_response_attaches_native_response_format_before_preflight_and_reuses_in_stream(
    monkeypatch,
):
    from omlx import server
    from omlx.engine.base import GenerationOutput

    preflight_kwargs: dict = {}
    stream_chat_kwargs: dict = {}
    native_rf_calls = 0
    real_native_rf = server._native_response_format

    def counting_native_rf(engine, response_format, structured_outputs=None):
        nonlocal native_rf_calls
        native_rf_calls += 1
        return real_native_rf(engine, response_format, structured_outputs)

    class _NativeFormatEngine:
        supports_native_response_format = True
        model_type = "qwen"
        tokenizer = None
        is_diffusion_model = False

        async def preflight_chat(self, messages, **kwargs):
            preflight_kwargs.update(kwargs)

        def count_chat_tokens(self, *args, **kwargs):
            return 4

        async def stream_chat(self, messages, **kwargs):
            stream_chat_kwargs.update(kwargs)
            yield GenerationOutput(
                text='{"ok": true}',
                new_text='{"ok": true}',
                prompt_tokens=4,
                completion_tokens=4,
                finished=True,
                finish_reason="stop",
            )

    engine = _NativeFormatEngine()
    monkeypatch.setattr(server, "_native_response_format", counting_native_rf)
    monkeypatch.setattr(
        server, "get_engine_pool", lambda: SimpleNamespace(get_entry=lambda name: None)
    )
    monkeypatch.setattr(server, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(server, "_serving_model_id", lambda lease, m: m)
    monkeypatch.setattr(server, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(server, "validate_context_window", lambda *a, **kw: None)

    req = ResponsesRequest(
        model="test-model",
        input="Return JSON",
        stream=True,
        store=False,
        text={"format": {"type": "json_object"}},
    )
    http_req = SimpleNamespace(
        headers={},
        scope={"path": "/v1/responses"},
        is_disconnected=AsyncMock(return_value=False),
    )
    response = await server.create_response(req, http_req, True)
    body = []
    async for chunk in response.body_iterator:
        body.append(chunk)

    assert preflight_kwargs["response_format"] == {"type": "json_object"}
    assert stream_chat_kwargs["response_format"] == {"type": "json_object"}
    assert "_native_response_format" not in stream_chat_kwargs
    assert native_rf_calls == 1
    assert any("response.completed" in str(chunk) for chunk in body)

    # Direct callers that omit _native_response_format still fall back to computing it.
    direct_kwargs: dict = {}

    class _DirectEngine(_NativeFormatEngine):
        async def stream_chat(self, messages, **kwargs):
            direct_kwargs.update(kwargs)
            yield GenerationOutput(
                text='{"ok": true}',
                new_text='{"ok": true}',
                prompt_tokens=4,
                completion_tokens=4,
                finished=True,
                finish_reason="stop",
            )

    direct_events = [
        ev
        async for ev in server.stream_responses_api(
            _DirectEngine(),
            [{"role": "user", "content": "Return JSON"}],
            req,
            store_response=False,
            response_format={"type": "json_object"},
        )
    ]
    assert direct_kwargs["response_format"] == {"type": "json_object"}
    assert native_rf_calls == 2
    assert any("response.completed" in ev for ev in direct_events)


@pytest.mark.asyncio
async def test_stream_responses_api_routes_exceptions_through_log_stream_exception(
    monkeypatch,
):
    from omlx import server

    logged: list[tuple[Exception, str]] = []
    monkeypatch.setattr(
        server,
        "_log_stream_exception",
        lambda exc, context: logged.append((exc, context)),
    )

    class _FailingEngine:
        supports_native_response_format = False
        tokenizer = None

        async def stream_chat(self, messages, **kwargs):
            raise RuntimeError("boom-responses")
            yield

    req = ResponsesRequest(model="test-model", input="Hi", stream=True, store=False)
    events = [
        ev
        async for ev in server.stream_responses_api(
            _FailingEngine(),
            [{"role": "user", "content": "Hi"}],
            req,
            store_response=False,
        )
    ]

    assert len(logged) == 1
    assert isinstance(logged[0][0], RuntimeError)
    assert str(logged[0][0]) == "boom-responses"
    assert logged[0][1] == "Responses API streaming"
    assert any("response.failed" in ev and "boom-responses" in ev for ev in events)
