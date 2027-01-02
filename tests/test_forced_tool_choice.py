# SPDX-License-Identifier: Apache-2.0
"""Tests for forced tool_choice parsing, validation, filtering, xgrammar constraints, and fallback."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from omlx import server
from omlx.api.anthropic_models import ToolChoice as AnthropicToolChoice
from omlx.api.grammar import forced_tool_call_format
from omlx.api.tool_calling import (
    ToolChoicePolicy,
    build_forced_tool_choice_prompt,
    parse_tool_choice,
)
from omlx.exceptions import InvalidRequestError

xgr: Any
try:
    from omlx._torch_stub import install as _install_torch_stub

    _install_torch_stub()
    import xgrammar as _xgr

    xgr = _xgr
    HAS_XGRAMMAR = True
except ImportError:
    xgr = None
    HAS_XGRAMMAR = False

requires_xgrammar = pytest.mark.skipif(
    not HAS_XGRAMMAR, reason="xgrammar not installed"
)

_STOP_TOKEN_ID = 2


def _make_xgrammar_compiler():
    vocab = (
        [
            "<unk>",
            "<s>",
            "</s>",
            "<tool_call>",
            "</tool_call>",
            "<think>",
            "</think>",
        ]
        + [chr(i) for i in range(32, 127)]
        + ["\n", "\t"]
    )
    tinfo = xgr.TokenizerInfo(
        vocab, vocab_size=len(vocab), stop_token_ids=[_STOP_TOKEN_ID]
    )
    return xgr.GrammarCompiler(tinfo)


def _openai_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": "Search documentation",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
    ]


def _anthropic_tools():
    return [
        {
            "name": "get_weather",
            "description": "Get weather for a city",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        {
            "name": "search_docs",
            "description": "Search documentation",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    ]


def _responses_tools():
    return [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        {
            "type": "function",
            "name": "search_docs",
            "description": "Search documentation",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    ]


class _FakeTokenizer:
    def __init__(
        self,
        *,
        tool_call_start: str | None = "<tool_call>",
        tool_call_end: str | None = "</tool_call>",
    ):
        self.tool_call_start = tool_call_start
        self.tool_call_end = tool_call_end
        self.chat_template = (
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
        )

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    ):
        parts = [f"{m.get('role')}:{m.get('content', '')}" for m in messages]
        if tools:
            names = [t["function"]["name"] for t in tools]
            parts.append("tools:" + ",".join(names))
        text = "\n".join(parts)
        if tokenize:
            return [ord(c) % 100 for c in text]
        return text

    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(c) % 100 for c in text]


class _FakeEngine:
    def __init__(
        self,
        *,
        grammar_compiler=None,
        tool_call_start: str | None = "<tool_call>",
        tool_call_end: str | None = "</tool_call>",
        model_type: str = "qwen3",
        generated_text: str = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>',
        forbid_grammar_compiler_access: bool = False,
    ):
        self._grammar_compiler = grammar_compiler
        self._forbid_grammar_compiler_access = forbid_grammar_compiler_access
        self.tokenizer = _FakeTokenizer(
            tool_call_start=tool_call_start, tool_call_end=tool_call_end
        )
        self.model_type = model_type
        self.is_diffusion_model = False
        self.supports_tool_calling = True
        self.supports_logprobs = False
        self.supports_native_response_format = False
        self.accepts_image_input = False
        self.generated_text = generated_text
        self.captured_chat_calls: list[dict] = []
        self.captured_stream_calls: list[dict] = []

    @property
    def grammar_compiler(self):
        if self._forbid_grammar_compiler_access:
            raise AssertionError("grammar_compiler must not be accessed")
        return self._grammar_compiler

    async def start(self):
        return None

    async def preflight_chat(self, messages, **kwargs):
        return None

    def count_chat_tokens(self, messages, tools=None, **kwargs):
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
        return len(self.tokenizer.encode(prompt))

    async def chat(self, messages, **kwargs):
        self.captured_chat_calls.append({"messages": messages, "kwargs": dict(kwargs)})
        return SimpleNamespace(
            text=self.generated_text,
            prompt_tokens=10,
            completion_tokens=12,
            cached_tokens=0,
            finish_reason="stop",
            logprobs=None,
            matched_stop_sequence=None,
            tool_calls=None,
            reasoning_content=None,
        )

    async def stream_chat(self, messages, **kwargs):
        self.captured_stream_calls.append(
            {"messages": messages, "kwargs": dict(kwargs)}
        )
        yield SimpleNamespace(
            new_text=self.generated_text,
            prompt_tokens=10,
            completion_tokens=12,
            cached_tokens=0,
            finished=True,
            finish_reason="stop",
            logprobs=None,
            matched_stop_sequence=None,
            tool_calls=None,
            reasoning_content=None,
        )


# =============================================================================
# 1. Canonical tool_choice parsing
# =============================================================================


class TestParseToolChoice:
    def test_openai_shapes(self):
        assert parse_tool_choice(None, api="openai") == ToolChoicePolicy("auto")
        assert parse_tool_choice("auto", api="openai") == ToolChoicePolicy("auto")
        assert parse_tool_choice("none", api="openai") == ToolChoicePolicy("none")
        assert parse_tool_choice("required", api="openai") == ToolChoicePolicy(
            "required"
        )
        assert parse_tool_choice(
            {"type": "function", "function": {"name": "get_weather"}}, api="openai"
        ) == ToolChoicePolicy("required", ("get_weather",))
        assert parse_tool_choice(
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [
                        {"type": "function", "function": {"name": "get_weather"}},
                        {"type": "function", "function": {"name": "search_docs"}},
                        {"type": "function", "function": {"name": "get_weather"}},
                    ],
                },
            },
            api="openai",
        ) == ToolChoicePolicy("required", ("get_weather", "search_docs"))
        assert parse_tool_choice(
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [
                        {"type": "function", "function": {"name": "get_weather"}}
                    ],
                },
            },
            api="openai",
        ) == ToolChoicePolicy("auto", ("get_weather",))

    def test_responses_shapes_and_namespace_aliases(self):
        assert parse_tool_choice("required", api="responses") == ToolChoicePolicy(
            "required"
        )
        assert parse_tool_choice(
            {"type": "function", "name": "get_weather"}, api="responses"
        ) == ToolChoicePolicy("required", ("get_weather",))
        assert parse_tool_choice(
            {"type": "function", "namespace": "gh", "name": "search"},
            api="responses",
            namespace_aliases={"gh__search": ("gh", "search")},
        ) == ToolChoicePolicy("required", ("gh__search",))
        assert parse_tool_choice(
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "get_weather"}],
            },
            api="responses",
        ) == ToolChoicePolicy("required", ("get_weather",))

    def test_anthropic_shapes(self):
        assert parse_tool_choice(None, api="anthropic") == ToolChoicePolicy("auto")
        assert parse_tool_choice(
            AnthropicToolChoice(type="auto"), api="anthropic"
        ) == ToolChoicePolicy("auto")
        assert parse_tool_choice(
            AnthropicToolChoice(type="none"), api="anthropic"
        ) == ToolChoicePolicy("none")
        assert parse_tool_choice(
            AnthropicToolChoice(type="any"), api="anthropic"
        ) == ToolChoicePolicy("required")
        assert parse_tool_choice(
            AnthropicToolChoice(type="tool", name="get_weather"), api="anthropic"
        ) == ToolChoicePolicy("required", ("get_weather",))
        assert parse_tool_choice(
            {"type": "tool", "name": "get_weather"}, api="anthropic"
        ) == ToolChoicePolicy("required", ("get_weather",))

    @pytest.mark.parametrize(
        "api,payload",
        [
            ("openai", "always"),
            ("openai", {"type": "function", "function": {"name": ""}}),
            ("openai", {"type": "function", "function": {}}),
            ("openai", {"type": "bogus"}),
            (
                "openai",
                {
                    "type": "allowed_tools",
                    "allowed_tools": {"mode": "required", "tools": []},
                },
            ),
            (
                "openai",
                {
                    "type": "allowed_tools",
                    "allowed_tools": {
                        "mode": "none",
                        "tools": [{"type": "function", "function": {"name": "a"}}],
                    },
                },
            ),
            ("responses", {"type": "function", "name": ""}),
            ("responses", {"type": "allowed_tools", "mode": "required", "tools": []}),
            ("anthropic", AnthropicToolChoice(type="tool", name=None)),
            ("anthropic", {"type": "tool", "name": "   "}),
            ("anthropic", {"type": "required"}),
        ],
    )
    def test_invalid_shapes_raise_invalid_request(self, api, payload):
        with pytest.raises(InvalidRequestError) as exc_info:
            parse_tool_choice(payload, api=api)
        assert exc_info.value.field == "tool_choice"


# =============================================================================
# 2. Tool validation, filtering, and MCP merging
# =============================================================================


class TestResolveToolsForTemplate:
    def test_filters_to_named_tool(self):
        engine = _FakeEngine()
        policy = ToolChoicePolicy("required", ("get_weather",))
        resolved = server._resolve_tools_for_template(
            engine,
            _openai_tools(),
            tool_choice_policy=policy,
            resolved_model="qwen3",
        )
        assert resolved is not None
        assert [t["function"]["name"] for t in resolved] == ["get_weather"]

    def test_allowed_tools_auto_filters_without_forcing(self):
        engine = _FakeEngine()
        policy = ToolChoicePolicy("auto", ("search_docs",))
        resolved = server._resolve_tools_for_template(
            engine,
            _openai_tools(),
            tool_choice_policy=policy,
            resolved_model="qwen3",
        )
        assert resolved is not None
        assert [t["function"]["name"] for t in resolved] == ["search_docs"]

    def test_unknown_named_tool_raises_400(self):
        engine = _FakeEngine()
        policy = ToolChoicePolicy("required", ("does_not_exist",))
        with pytest.raises(InvalidRequestError) as exc_info:
            server._resolve_tools_for_template(
                engine,
                _openai_tools(),
                tool_choice_policy=policy,
                resolved_model="qwen3",
            )
        assert "does_not_exist" in str(exc_info.value)

    def test_forced_without_tools_raises_400(self):
        engine = _FakeEngine()
        policy = ToolChoicePolicy("required")
        with pytest.raises(InvalidRequestError):
            server._resolve_tools_for_template(
                engine,
                None,
                tool_choice_policy=policy,
                resolved_model="qwen3",
            )

    def test_mcp_tool_can_be_targeted_by_forced_tool_choice(self, monkeypatch):
        engine = _FakeEngine()
        mcp_tool = {
            "type": "function",
            "function": {
                "name": "mcp_lookup",
                "description": "Lookup via MCP",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        fake_mcp = MagicMock()
        fake_mcp.get_merged_tools.side_effect = lambda user_tools: [
            mcp_tool,
            *(user_tools or []),
        ]
        monkeypatch.setattr(server._server_state, "mcp_manager", fake_mcp)
        monkeypatch.setattr(server, "mcp_tools_exposed", lambda: True)

        resolved = server._resolve_tools_for_template(
            engine,
            _openai_tools(),
            tool_choice_policy=ToolChoicePolicy("required", ("mcp_lookup",)),
            resolved_model="qwen3",
        )
        assert resolved is not None
        assert [t["function"]["name"] for t in resolved] == ["mcp_lookup"]


# =============================================================================
# 3. xgrammar structural tag & thinking-phase wrapping
# =============================================================================


class TestForcedToolChoiceGrammar:
    @requires_xgrammar
    def test_forced_tool_call_format_accepts_allowed_and_rejects_disallowed(self):
        compiler = _make_xgrammar_compiler()
        fmt = forced_tool_call_format(["get_weather"], "<tool_call>", "</tool_call>")
        compiled = server._compile_bare_grammar(compiler, fmt)
        assert compiled is not None

        def accepts(text: str) -> bool:
            matcher = xgr.GrammarMatcher(compiled)
            return bool(
                matcher.accept_string(text) and matcher.accept_token(_STOP_TOKEN_ID)
            )

        assert (
            accepts(
                '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
            )
            is True
        )
        assert (
            accepts('<tool_call>{"arguments": {}, "name": "get_weather"}</tool_call>')
            is True
        )
        assert (
            accepts(
                '<tool_call>[{"name": "get_weather", "arguments": {"city": "NYC"}}]</tool_call>'
            )
            is True
        )
        assert (
            accepts(
                "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>"
            )
            is True
        )
        assert (
            accepts(
                '<tool_call><invoke name="get_weather"><parameter name="city">Paris</parameter></invoke></tool_call>'
            )
            is True
        )
        assert (
            accepts(
                "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
            )
            is True
        )
        assert (
            accepts('<tool_call>{"name": "search_docs", "arguments": {}}</tool_call>')
            is False
        )
        assert (
            accepts("<tool_call><function=search_docs></function></tool_call>") is False
        )
        assert accepts("Here is the weather in Paris.") is False
        assert accepts("") is False

    @requires_xgrammar
    def test_thinking_phase_stays_unconstrained_before_forced_tool_call(self):
        compiler = _make_xgrammar_compiler()
        engine = _FakeEngine(grammar_compiler=compiler)
        compiled = server._compile_grammar_for_request(
            engine,
            reasoning_parser="qwen_3",
            tools=[_openai_tools()[0]],
            tool_choice_policy=ToolChoicePolicy("required", ("get_weather",)),
        )
        assert compiled is not None

        def accepts(text: str) -> bool:
            matcher = xgr.GrammarMatcher(compiled)
            return bool(
                matcher.accept_string(text) and matcher.accept_token(_STOP_TOKEN_ID)
            )

        assert (
            accepts(
                '<think>I should check the weather.</think>\n\n<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
            )
            is True
        )
        assert (
            accepts("<think>Thinking...</think>\n\nJust a plain text answer.") is False
        )
        assert (
            accepts(
                '<think>Thinking...</think>\n\n<tool_call>{"name": "search_docs", "arguments": {}}</tool_call>'
            )
            is False
        )

    def test_auto_and_none_never_touch_grammar_compiler(self):
        engine = _FakeEngine(forbid_grammar_compiler_access=True)
        for policy in (ToolChoicePolicy("auto"), ToolChoicePolicy("none")):
            assert (
                server._compile_grammar_for_request(
                    engine,
                    tools=_openai_tools(),
                    tool_choice_policy=policy,
                )
                is None
            )

    @pytest.mark.asyncio
    async def test_fallback_when_xgrammar_unavailable_or_separate_parser(self):
        # Case 1: xgrammar unavailable (grammar_compiler is None)
        engine_no_xgr = _FakeEngine(grammar_compiler=None)
        messages, compiled, _, warning, _ = await server._prepare_structured_output(
            engine_no_xgr,
            [{"role": "user", "content": "Weather?"}],
            tools=[_openai_tools()[0]],
            tool_choice_policy=ToolChoicePolicy("required", ("get_weather",)),
        )
        assert compiled is None
        assert warning is not None and warning.startswith('199 omlx "')
        assert messages[0]["role"] == "system"
        assert "get_weather" in messages[0]["content"]

        # Case 2: separate tool-message parser (harmony)
        compiler = MagicMock()
        engine_harmony = _FakeEngine(grammar_compiler=compiler, model_type="gpt_oss")
        messages2, compiled2, _, warning2, _ = await server._prepare_structured_output(
            engine_harmony,
            [{"role": "user", "content": "Weather?"}],
            reasoning_parser="harmony",
            tools=[_openai_tools()[0]],
            tool_choice_policy=ToolChoicePolicy("required", ("get_weather",)),
        )
        assert compiled2 is None
        assert warning2 is not None and warning2.startswith('199 omlx "')
        assert messages2[0]["role"] == "system"
        assert "get_weather" in messages2[0]["content"]
        compiler.compile_structural_tag.assert_not_called()

    @pytest.mark.asyncio
    async def test_conflict_with_response_format_or_structured_outputs_raises_400(self):
        engine = _FakeEngine()
        policy = ToolChoicePolicy("required", ("get_weather",))
        with pytest.raises(InvalidRequestError):
            await server._prepare_structured_output(
                engine,
                [{"role": "user", "content": "hi"}],
                response_format={"type": "json_object"},
                tools=[_openai_tools()[0]],
                tool_choice_policy=policy,
            )
        with pytest.raises(InvalidRequestError):
            await server._prepare_structured_output(
                engine,
                [{"role": "user", "content": "hi"}],
                structured_outputs={"regex": r"\d+"},
                tools=[_openai_tools()[0]],
                tool_choice_policy=policy,
            )

    def test_build_forced_tool_choice_prompt_variants(self):
        single = build_forced_tool_choice_prompt(
            ToolChoicePolicy("required", ("get_weather",))
        )
        assert "get_weather" in single
        multi = build_forced_tool_choice_prompt(
            ToolChoicePolicy("required"), _openai_tools()
        )
        assert "get_weather" in multi and "search_docs" in multi


# =============================================================================
# 4. Route integration tests across /v1/chat/completions, /v1/messages, /v1/responses
# =============================================================================


def _patch_server_for_engine(monkeypatch, engine: _FakeEngine):
    async def _fake_get_engine(model_name, lease=None):
        return engine

    fake_pool = SimpleNamespace(get_entry=lambda *a, **kw: None)
    monkeypatch.setattr(server, "get_engine_pool", lambda: fake_pool)
    monkeypatch.setattr(server, "get_engine_for_model", _fake_get_engine)
    monkeypatch.setattr(server, "_serving_model_id", lambda lease, model: model)
    monkeypatch.setattr(server, "_apply_request_residency", AsyncMock())
    monkeypatch.setattr(server, "_require_not_quantizing", lambda: None)
    monkeypatch.setattr(server, "get_model_settings_for_request", lambda model: None)
    monkeypatch.setattr(server, "validate_context_window", lambda *a, **kw: None)
    monkeypatch.setattr(server._server_state, "mcp_manager", None)


class TestRouteForcedToolChoice:
    def test_all_three_routes_return_400_for_unknown_named_tool(self, monkeypatch):
        engine = _FakeEngine(forbid_grammar_compiler_access=True)
        _patch_server_for_engine(monkeypatch, engine)
        client = TestClient(server.app, raise_server_exceptions=False)

        r_chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _openai_tools(),
                "tool_choice": {"type": "function", "function": {"name": "unknown_fn"}},
            },
        )
        assert r_chat.status_code == 400
        assert "unknown_fn" in r_chat.text

        r_msg = client.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _anthropic_tools(),
                "tool_choice": {"type": "tool", "name": "unknown_fn"},
            },
        )
        assert r_msg.status_code == 400
        assert "unknown_fn" in r_msg.text

        r_count = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _anthropic_tools(),
                "tool_choice": {"type": "tool", "name": "unknown_fn"},
            },
        )
        assert r_count.status_code == 400
        assert "unknown_fn" in r_count.text

        r_resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "hi",
                "tools": _responses_tools(),
                "tool_choice": {"type": "function", "name": "unknown_fn"},
            },
        )
        assert r_resp.status_code == 400
        assert "unknown_fn" in r_resp.text

    @requires_xgrammar
    @pytest.mark.parametrize("stream", [False, True])
    def test_chat_completions_enforces_named_tool_with_xgrammar(
        self, monkeypatch, stream
    ):
        compiler = _make_xgrammar_compiler()
        engine = _FakeEngine(grammar_compiler=compiler)
        _patch_server_for_engine(monkeypatch, engine)
        client = TestClient(server.app, raise_server_exceptions=False)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": _openai_tools(),
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"},
                },
                "stream": stream,
            },
        )
        assert resp.status_code == 200
        assert "Warning" not in resp.headers
        calls = engine.captured_stream_calls if stream else engine.captured_chat_calls
        assert len(calls) == 1
        assert [t["function"]["name"] for t in calls[0]["kwargs"]["tools"]] == [
            "get_weather"
        ]
        assert calls[0]["kwargs"].get("compiled_grammar") is not None
        if not stream:
            body = resp.json()
            assert (
                body["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
                == "get_weather"
            )
        else:
            assert "get_weather" in resp.text

    @requires_xgrammar
    @pytest.mark.parametrize("stream", [False, True])
    def test_anthropic_messages_enforces_named_tool_with_xgrammar(
        self, monkeypatch, stream
    ):
        compiler = _make_xgrammar_compiler()
        engine = _FakeEngine(grammar_compiler=compiler)
        _patch_server_for_engine(monkeypatch, engine)
        client = TestClient(server.app, raise_server_exceptions=False)

        resp = client.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": _anthropic_tools(),
                "tool_choice": {"type": "tool", "name": "get_weather"},
                "stream": stream,
            },
        )
        assert resp.status_code == 200
        assert "Warning" not in resp.headers
        calls = engine.captured_stream_calls if stream else engine.captured_chat_calls
        assert len(calls) == 1
        assert [t["function"]["name"] for t in calls[0]["kwargs"]["tools"]] == [
            "get_weather"
        ]
        assert calls[0]["kwargs"].get("compiled_grammar") is not None
        if not stream:
            body = resp.json()
            tool_blocks = [b for b in body["content"] if b["type"] == "tool_use"]
            assert len(tool_blocks) == 1
            assert tool_blocks[0]["name"] == "get_weather"
        else:
            assert "get_weather" in resp.text

    def test_anthropic_count_tokens_reflects_filtered_tools(self, monkeypatch):
        engine = _FakeEngine(forbid_grammar_compiler_access=True)
        _patch_server_for_engine(monkeypatch, engine)
        client = TestClient(server.app, raise_server_exceptions=False)

        r_all = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _anthropic_tools(),
                "tool_choice": {"type": "auto"},
            },
        )
        r_one = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _anthropic_tools(),
                "tool_choice": {"type": "tool", "name": "get_weather"},
            },
        )
        assert r_all.status_code == 200
        assert r_one.status_code == 200
        assert r_one.json()["input_tokens"] < r_all.json()["input_tokens"]

    @requires_xgrammar
    @pytest.mark.parametrize("stream", [False, True])
    def test_responses_enforces_named_tool_and_echoes_tool_choice(
        self, monkeypatch, stream
    ):
        compiler = _make_xgrammar_compiler()
        engine = _FakeEngine(grammar_compiler=compiler)
        _patch_server_for_engine(monkeypatch, engine)
        client = TestClient(server.app, raise_server_exceptions=False)

        tc = {"type": "function", "name": "get_weather"}
        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Weather in Paris?",
                "tools": _responses_tools(),
                "tool_choice": tc,
                "stream": stream,
            },
        )
        assert resp.status_code == 200
        assert "Warning" not in resp.headers
        calls = engine.captured_stream_calls if stream else engine.captured_chat_calls
        assert len(calls) == 1
        assert [t["function"]["name"] for t in calls[0]["kwargs"]["tools"]] == [
            "get_weather"
        ]
        assert calls[0]["kwargs"].get("compiled_grammar") is not None
        if not stream:
            body = resp.json()
            assert body["tool_choice"] == tc
            fn_calls = [o for o in body["output"] if o["type"] == "function_call"]
            assert len(fn_calls) == 1
            assert fn_calls[0]["name"] == "get_weather"
        else:
            assert "get_weather" in resp.text

    def test_fallback_warning_header_and_prompt_injection_across_routes(
        self, monkeypatch
    ):
        engine = _FakeEngine(grammar_compiler=None)
        _patch_server_for_engine(monkeypatch, engine)
        client = TestClient(server.app, raise_server_exceptions=False)

        r_chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": _openai_tools(),
                "tool_choice": "required",
            },
        )
        assert r_chat.status_code == 200
        assert "Warning" in r_chat.headers
        assert r_chat.headers["Warning"].startswith('199 omlx "')
        assert engine.captured_chat_calls[-1]["messages"][0]["role"] == "system"

        r_msg = client.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": _anthropic_tools(),
                "tool_choice": {"type": "any"},
            },
        )
        assert r_msg.status_code == 200
        assert "Warning" in r_msg.headers
        assert r_msg.headers["Warning"].startswith('199 omlx "')
        assert engine.captured_chat_calls[-1]["messages"][0]["role"] == "system"

        r_resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Weather?",
                "tools": _responses_tools(),
                "tool_choice": "required",
            },
        )
        assert r_resp.status_code == 200
        assert "Warning" in r_resp.headers
        assert r_resp.headers["Warning"].startswith('199 omlx "')
        assert engine.captured_chat_calls[-1]["messages"][0]["role"] == "system"

    def test_responses_rejects_forced_tool_choice_with_text_format_json(
        self, monkeypatch
    ):
        engine = _FakeEngine(forbid_grammar_compiler_access=True)
        _patch_server_for_engine(monkeypatch, engine)
        client = TestClient(server.app, raise_server_exceptions=False)

        resp = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Weather?",
                "tools": _responses_tools(),
                "tool_choice": "required",
                "text": {"format": {"type": "json_object"}},
            },
        )
        assert resp.status_code == 400
