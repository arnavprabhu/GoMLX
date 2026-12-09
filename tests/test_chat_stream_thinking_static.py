# SPDX-License-Identifier: Apache-2.0
"""Static guards for OpenAI chat streaming thinking separation."""

import ast
from pathlib import Path


def _server_stream_node(name: str):
    source = (Path(__file__).resolve().parents[1] / "omlx" / "server.py").read_text()
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    raise AssertionError(f"{name} not found in server.py")


def _assert_stream_uses_prompt_thinking_init(stream_name: str) -> None:
    stream_node = _server_stream_node(stream_name)
    assert "_init_stream_thinking_parser" in _called_names(stream_node), (
        f"{stream_name} must initialize ThinkingParser via "
        "_init_stream_thinking_parser so prompt-opened reasoning is not "
        "leaked as public content."
    )

    init_node = _server_stream_node("_init_stream_thinking_parser")
    assert "_chat_prompt_opens_thinking" in _called_names(init_node), (
        "_init_stream_thinking_parser must delegate to "
        "_chat_prompt_opens_thinking to detect prompt-opened thinking."
    )
    detector_node = _server_stream_node("_chat_prompt_opens_thinking")
    assert "prompt_opens_thinking" in _called_names(detector_node), (
        "_chat_prompt_opens_thinking must call prompt_opens_thinking."
    )

    thinking_parser_calls = [
        call
        for call in ast.walk(init_node)
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "ThinkingParser"
        )
    ]
    assert any(
        keyword.arg == "start_in_thinking"
        for call in thinking_parser_calls
        for keyword in call.keywords
    ), (
        "_init_stream_thinking_parser must pass start_in_thinking into "
        "ThinkingParser so prompt-opened reasoning streams as reasoning, "
        "not content."
    )


def test_stream_chat_completion_starts_parser_when_prompt_opens_thinking():
    """Chat streaming must not leak prompt-opened thinking as content."""
    _assert_stream_uses_prompt_thinking_init("stream_chat_completion")


def test_stream_responses_api_starts_parser_when_prompt_opens_thinking():
    """Responses streaming must not leak prompt-opened thinking as output_text."""
    _assert_stream_uses_prompt_thinking_init("stream_responses_api")


def _called_names(node) -> set[str]:
    return {
        call.func.id
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    }


def test_chat_prompt_detector_uses_scheduler_prompt_ids():
    """The shared detector must mirror the scheduler's token-level decision."""
    node = _server_stream_node("_chat_prompt_opens_thinking")
    assert "_render_chat_prompt_for_thinking_detection" in _called_names(node)
    assert any(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "prompt_opens_thinking"
        and any(keyword.arg == "prompt_token_ids" for keyword in call.keywords)
        for call in ast.walk(node)
    ), "_chat_prompt_opens_thinking must pass the rendered prompt ids through."


def test_nonstream_builders_split_prompt_opened_thinking():
    """Complete replies must classify prompt-opened reasoning like streams,
    whatever the finish reason, so the start flag is the detector itself."""
    for name in (
        "_build_chat_completion",
        "_build_anthropic_message",
        "_build_responses_api",
    ):
        node = _server_stream_node(name)
        assert "_execute_nonstream_chat_generation" in _called_names(node), name

    helper_node = _server_stream_node("_execute_nonstream_chat_generation")
    detector_assigns = [
        stmt
        for stmt in ast.walk(helper_node)
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "_chat_prompt_opens_thinking"
    ]
    assert len(detector_assigns) == 1, (
        "_execute_nonstream_chat_generation must compute "
        "_chat_prompt_opens_thinking once unconditionally"
    )
    flag_var = detector_assigns[0].targets[0].id

    split_calls = [
        call
        for call in ast.walk(helper_node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "extract_thinking"
    ]
    assert split_calls, "_execute_nonstream_chat_generation"
    for call in split_calls:
        flags = [kw.value for kw in call.keywords if kw.arg == "start_in_thinking"]
        assert len(flags) == 1, "extract_thinking must pass start_in_thinking"
        assert (
            isinstance(flags[0], ast.Name) and flags[0].id == flag_var
        ), "extract_thinking must not gate start_in_thinking on the finish reason"


def test_responses_stream_start_state_follows_rendered_prompt_only():
    """The Responses stream must not start in thinking on a template flag."""
    node = _server_stream_node("stream_responses_api")
    assert "native_reasoning" not in {
        arg.arg for arg in node.args.args + node.args.kwonlyargs
    }, "stream_responses_api must not take a native_reasoning start flag"
    assert not any(
        isinstance(name, ast.Name) and name.id == "native_reasoning"
        for name in ast.walk(node)
    ), "stream_responses_api must decide its start state from the prompt alone"
