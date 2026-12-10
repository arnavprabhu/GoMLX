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
        assert "_run_nonstream_chat_and_extract" in _called_names(node), (
            f"{name} must delegate to _run_nonstream_chat_and_extract"
        )

    helper = _server_stream_node("_run_nonstream_chat_and_extract")
    unconditional_assignments = [
        stmt
        for stmt in helper.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "start_in_thinking"
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "_chat_prompt_opens_thinking"
    ]
    assert len(unconditional_assignments) == 1, (
        "_run_nonstream_chat_and_extract must compute start_in_thinking "
        "unconditionally via _chat_prompt_opens_thinking"
    )

    for fn_name in ("extract_thinking", "_finalize_nonstream_tool_calls_and_json"):
        calls = [
            call
            for call in ast.walk(helper)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == fn_name
        ]
        assert calls, f"_run_nonstream_chat_and_extract must call {fn_name}"
        for call in calls:
            flags = [kw.value for kw in call.keywords if kw.arg == "start_in_thinking"]
            assert len(flags) == 1, f"{fn_name} must receive start_in_thinking"
            assert (
                isinstance(flags[0], ast.Name) and flags[0].id == "start_in_thinking"
            ), f"{fn_name} must reuse the unconditional start_in_thinking flag"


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


def test_resolve_stream_terminal_tool_calls_forwards_start_in_thinking():
    """Streaming terminal tool resolution must require and forward start_in_thinking."""
    node = _server_stream_node("_resolve_stream_terminal_tool_calls")
    kwonly_defaults = dict(zip(node.args.kwonlyargs, node.args.kw_defaults))
    start_arg = next(
        (arg for arg in node.args.kwonlyargs if arg.arg == "start_in_thinking"),
        None,
    )
    assert start_arg is not None, (
        "_resolve_stream_terminal_tool_calls must accept keyword-only start_in_thinking"
    )
    assert kwonly_defaults[start_arg] is None, (
        "_resolve_stream_terminal_tool_calls must require start_in_thinking with no default"
    )

    extract_calls = [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "extract_thinking"
    ]
    assert extract_calls, "_resolve_stream_terminal_tool_calls must call extract_thinking"
    for call in extract_calls:
        flags = [kw.value for kw in call.keywords if kw.arg == "start_in_thinking"]
        assert len(flags) == 1
        assert isinstance(flags[0], ast.Name) and flags[0].id == "start_in_thinking"


def test_stream_endpoints_pass_start_in_thinking_during_finalization():
    """All three streaming endpoints must forward start_in_thinking at finalization."""
    phase_node = _server_stream_node("_resolve_stream_terminal_phase")
    phase_kwonly_defaults = dict(
        zip(phase_node.args.kwonlyargs, phase_node.args.kw_defaults)
    )
    phase_start_arg = next(
        (arg for arg in phase_node.args.kwonlyargs if arg.arg == "start_in_thinking"),
        None,
    )
    assert phase_start_arg is not None, (
        "_resolve_stream_terminal_phase must accept keyword-only start_in_thinking"
    )
    assert phase_kwonly_defaults[phase_start_arg] is None, (
        "_resolve_stream_terminal_phase must require start_in_thinking with no default"
    )
    phase_resolve_calls = [
        call
        for call in ast.walk(phase_node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "_resolve_stream_terminal_tool_calls"
    ]
    assert phase_resolve_calls, (
        "_resolve_stream_terminal_phase must call _resolve_stream_terminal_tool_calls"
    )
    for call in phase_resolve_calls:
        flags = [kw.value for kw in call.keywords if kw.arg == "start_in_thinking"]
        assert len(flags) == 1
        assert isinstance(flags[0], ast.Name) and flags[0].id == "start_in_thinking"

    for name in (
        "stream_chat_completion",
        "stream_anthropic_messages",
        "stream_responses_api",
    ):
        node = _server_stream_node(name)
        resolve_calls = [
            call
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "_resolve_stream_terminal_phase"
        ]
        assert resolve_calls, f"{name} must call _resolve_stream_terminal_phase"
        for call in resolve_calls:
            flags = [kw.value for kw in call.keywords if kw.arg == "start_in_thinking"]
            assert len(flags) == 1, f"{name} must pass start_in_thinking to finalization"
            assert isinstance(flags[0], ast.Name) and flags[0].id == "start_in_thinking"

        extract_calls = [
            call
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "extract_thinking"
        ]
        if name == "stream_responses_api":
            assert extract_calls, "stream_responses_api no-tools branch must call extract_thinking"
        for call in extract_calls:
            flags = [kw.value for kw in call.keywords if kw.arg == "start_in_thinking"]
            assert len(flags) == 1, f"{name} must pass start_in_thinking to extract_thinking"
            assert isinstance(flags[0], ast.Name) and flags[0].id == "start_in_thinking"
