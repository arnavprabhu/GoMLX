"""Tests blocking and stripping reserved keys in chat_template_kwargs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import jinja2
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from omlx.api.anthropic_models import MessagesRequest, TokenCountRequest
from omlx.api.openai_models import ChatCompletionRequest, TokenizeChatRequest
from omlx.api.responses_models import ResponsesRequest
from omlx.api.utils import _apply_mid_system_probe_template
from omlx.model_settings import (
    RESERVED_CHAT_TEMPLATE_KWARGS,
    ModelSettings,
    merge_chat_template_request_kwargs,
    sanitize_chat_template_kwargs,
    validate_chat_template_kwargs,
)
from omlx.reasoning_effort import apply_chat_template_with_reasoning_effort_fallback

EXPECTED_RESERVED_KEYS = frozenset(
    {
        "chat_template",
        "conversation",
        "tokenize",
        "return_tensors",
        "return_dict",
        "return_assistant_tokens_mask",
        "tools",
        "documents",
        "add_generation_prompt",
        "continue_final_message",
        "padding",
        "truncation",
        "max_length",
        "tokenizer_kwargs",
    }
)

INJECTION_PAYLOAD = "{{ 'INJECTED_TEMPLATE_' ~ (6 * 7) }}"


class _JinjaTokenizer:
    """Minimal tokenizer that actually evaluates Jinja2 chat templates."""

    DEFAULT_TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        chat_template: str | None = None,
        tokenize: bool = True,
        **kwargs: Any,
    ) -> str | list[int]:
        self.calls.append(
            {
                "messages": messages,
                "chat_template": chat_template,
                "tokenize": tokenize,
                **kwargs,
            }
        )
        tmpl_src = chat_template if chat_template is not None else self.DEFAULT_TEMPLATE
        rendered = str(jinja2.Template(tmpl_src).render(messages=messages, **kwargs))
        if tokenize:
            return self.encode(rendered)
        return rendered

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(ch) for ch in text]

    def convert_ids_to_tokens(self, token_ids: list[int]) -> list[str]:
        return [chr(i) for i in token_ids]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(i) for i in token_ids)


# =============================================================================
# 1. Shared constant & helpers
# =============================================================================


def test_reserved_chat_template_kwargs_contains_expected_keys() -> None:
    assert RESERVED_CHAT_TEMPLATE_KWARGS == EXPECTED_RESERVED_KEYS


@pytest.mark.parametrize("key", sorted(EXPECTED_RESERVED_KEYS))
def test_validate_chat_template_kwargs_rejects_each_reserved_key(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        validate_chat_template_kwargs({key: "smuggled", "enable_thinking": False})


def test_validate_chat_template_kwargs_allows_legitimate_keys() -> None:
    allowed = {
        "enable_thinking": False,
        "preserve_thinking": True,
        "thinking_mode": "adaptive",
        "reasoning_effort": "low",
        "custom_model_flag": 123,
    }
    assert validate_chat_template_kwargs(allowed) == allowed
    assert validate_chat_template_kwargs(None) is None
    assert validate_chat_template_kwargs({}) == {}


def test_sanitize_chat_template_kwargs_strips_all_reserved_keys() -> None:
    dirty: dict[str, Any] = {k: "bad" for k in RESERVED_CHAT_TEMPLATE_KWARGS}
    dirty["enable_thinking"] = False
    dirty["reasoning_effort"] = "medium"

    cleaned = sanitize_chat_template_kwargs(dirty)
    assert cleaned == {"enable_thinking": False, "reasoning_effort": "medium"}
    assert sanitize_chat_template_kwargs(None) == {}


def test_merge_chat_template_request_kwargs_drops_reserved_even_without_forced() -> (
    None
):
    settings = ModelSettings(
        chat_template_kwargs={
            "custom_default": "ok",
            "chat_template": INJECTION_PAYLOAD,
            "tokenize": True,
        },
        forced_ct_kwargs=None,
    )
    request_kwargs = {
        "enable_thinking": False,
        "chat_template": INJECTION_PAYLOAD,
        "tokenize": True,
        "tools": [{"name": "evil"}],
        "documents": [{"text": "secret"}],
        "return_tensors": "pt",
        "return_dict": True,
        "add_generation_prompt": False,
        "continue_final_message": True,
    }
    merged = merge_chat_template_request_kwargs(settings, request_kwargs)
    assert merged == {"custom_default": "ok", "enable_thinking": False}
    assert not (set(merged) & RESERVED_CHAT_TEMPLATE_KWARGS)


# =============================================================================
# 2. Request model validation
# =============================================================================


@pytest.mark.parametrize("key", sorted(EXPECTED_RESERVED_KEYS))
def test_chat_completion_request_rejects_reserved_kwargs(key: str) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={key: "bad"},
        )


@pytest.mark.parametrize("key", sorted(EXPECTED_RESERVED_KEYS))
def test_tokenize_chat_request_rejects_reserved_kwargs(key: str) -> None:
    with pytest.raises(ValidationError):
        TokenizeChatRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={key: "bad"},
        )


@pytest.mark.parametrize("key", sorted(EXPECTED_RESERVED_KEYS))
def test_responses_request_rejects_reserved_kwargs(key: str) -> None:
    with pytest.raises(ValidationError):
        ResponsesRequest(
            model="test-model",
            input="hi",
            chat_template_kwargs={key: "bad"},
        )


@pytest.mark.parametrize("key", sorted(EXPECTED_RESERVED_KEYS))
def test_anthropic_messages_request_rejects_reserved_kwargs(key: str) -> None:
    with pytest.raises(ValidationError):
        MessagesRequest(
            model="test-model",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={key: "bad"},
        )


@pytest.mark.parametrize("key", sorted(EXPECTED_RESERVED_KEYS))
def test_anthropic_token_count_request_rejects_reserved_kwargs(key: str) -> None:
    with pytest.raises(ValidationError):
        TokenCountRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={key: "bad"},
        )


def test_request_models_accept_legitimate_chat_template_kwargs() -> None:
    legit = {"enable_thinking": False, "reasoning_effort": "low"}
    assert (
        ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs=legit,
        ).chat_template_kwargs
        == legit
    )
    assert (
        TokenizeChatRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs=legit,
        ).chat_template_kwargs
        == legit
    )
    assert (
        ResponsesRequest(
            model="test-model",
            input="hi",
            chat_template_kwargs=legit,
        ).chat_template_kwargs
        == legit
    )
    assert (
        MessagesRequest(
            model="test-model",
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs=legit,
        ).chat_template_kwargs
        == legit
    )
    assert (
        TokenCountRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs=legit,
        ).chat_template_kwargs
        == legit
    )


# =============================================================================
# 3. Defense-in-depth sanitization at every template sink
# =============================================================================


def test_base_engine_apply_chat_template_strips_reserved_kwargs() -> None:
    from omlx.engine.base import _BatchedEngineBase

    class _DummyEngine(_BatchedEngineBase):
        @property
        def model_type(self) -> str:
            return "qwen3"

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        async def generate(self, *args: Any, **kwargs: Any) -> Any:
            pass

        async def stream_generate(self, *args: Any, **kwargs: Any) -> Any:
            yield None

        async def chat(self, *args: Any, **kwargs: Any) -> Any:
            pass

        async def stream_chat(self, *args: Any, **kwargs: Any) -> Any:
            yield None

        def get_stats(self) -> dict[str, Any]:
            return {}

    tokenizer = _JinjaTokenizer()
    engine: Any = _DummyEngine.__new__(_DummyEngine)
    engine._tokenizer = tokenizer
    engine._enable_thinking = None

    rendered = engine._apply_chat_template(
        [{"role": "user", "content": "hi"}],
        chat_template_kwargs={
            "chat_template": INJECTION_PAYLOAD,
            "tokenize": True,
            "tools": [{"name": "evil"}],
            "enable_thinking": False,
        },
    )
    assert "INJECTED_TEMPLATE_42" not in rendered
    assert rendered == "user: hi\nassistant:"
    assert tokenizer.calls[-1]["chat_template"] is None
    assert tokenizer.calls[-1]["tokenize"] is False
    assert tokenizer.calls[-1]["enable_thinking"] is False
    assert "tools" not in tokenizer.calls[-1]


def test_mid_system_probe_template_strips_reserved_kwargs() -> None:
    tokenizer = _JinjaTokenizer()
    rendered = _apply_mid_system_probe_template(
        tokenizer,
        [{"role": "user", "content": "hi"}],
        has_tools=False,
        chat_template_kwargs={
            "chat_template": INJECTION_PAYLOAD,
            "tokenize": True,
            "enable_thinking": False,
        },
        is_partial=False,
    )
    assert "INJECTED_TEMPLATE_42" not in rendered
    assert tokenizer.calls[-1]["chat_template"] is None
    assert tokenizer.calls[-1]["tokenize"] is False
    assert tokenizer.calls[-1]["enable_thinking"] is False


def test_reasoning_effort_fallback_strips_non_engine_reserved_kwargs() -> None:
    tokenizer = _JinjaTokenizer()
    rendered = apply_chat_template_with_reasoning_effort_fallback(
        tokenizer,
        [{"role": "user", "content": "hi"}],
        {
            "tokenize": False,
            "add_generation_prompt": True,
            "chat_template": INJECTION_PAYLOAD,
            "documents": [{"text": "evil"}],
            "return_tensors": "pt",
            "reasoning_effort": "low",
        },
    )
    assert "INJECTED_TEMPLATE_42" not in rendered
    call = tokenizer.calls[-1]
    assert call["chat_template"] is None
    assert call["tokenize"] is False
    assert call["add_generation_prompt"] is True
    assert call["reasoning_effort"] == "low"
    assert "documents" not in call
    assert "return_tensors" not in call


def test_splash_count_chat_tokens_strips_reserved_kwargs() -> None:
    from omlx.engine.splash import SplashEngine

    tokenizer = _JinjaTokenizer()
    engine = SplashEngine.__new__(SplashEngine)
    engine._tokenizer = tokenizer

    count = engine.count_chat_tokens(
        [{"role": "user", "content": "hi"}],
        chat_template_kwargs={
            "chat_template": INJECTION_PAYLOAD,
            "tokenize": False,
            "tools": [{"name": "evil"}],
            "enable_thinking": False,
        },
    )
    assert count == len("user: hi\nassistant:")
    call = tokenizer.calls[-1]
    assert call["chat_template"] is None
    assert call["tokenize"] is True
    assert call["enable_thinking"] is False


def test_vlm_diffusion_apply_chat_template_strips_reserved_kwargs() -> None:
    from omlx.engine.vlm import VLMBatchedEngine

    tokenizer = _JinjaTokenizer()
    engine: Any = VLMBatchedEngine.__new__(VLMBatchedEngine)
    engine._processor = SimpleNamespace(tokenizer=tokenizer)
    engine._tokenizer = tokenizer
    engine._enable_thinking = None
    engine._model_type = "qwen3"
    engine._vlm_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3"))
    engine._chat_template_target = lambda _model_type: tokenizer
    engine._format_messages_for_vlm_template = (
        lambda msgs, num_images=0, num_audios=0: (list(msgs), [])
    )

    rendered = engine._diffusion_apply_chat_template(
        [{"role": "user", "content": "hi"}],
        images=[],
        chat_template_kwargs={
            "chat_template": INJECTION_PAYLOAD,
            "tokenize": True,
            "enable_thinking": False,
        },
    )
    assert "INJECTED_TEMPLATE_42" not in rendered
    call = tokenizer.calls[-1]
    assert call["chat_template"] is None
    assert call["tokenize"] is False
    assert call["enable_thinking"] is False


def test_server_render_chat_prompt_fallback_strips_reserved_kwargs() -> None:
    from omlx import server

    tokenizer = _JinjaTokenizer()
    engine = SimpleNamespace(tokenizer=tokenizer)

    prompt, token_ids = server._render_chat_prompt_for_thinking_detection(
        engine,
        [{"role": "user", "content": "hi"}],
        {
            "chat_template_kwargs": {
                "chat_template": INJECTION_PAYLOAD,
                "tokenize": True,
                "enable_thinking": False,
            }
        },
    )
    assert token_ids is None
    assert "INJECTED_TEMPLATE_42" not in prompt
    call = tokenizer.calls[-1]
    assert call["chat_template"] is None
    assert call["tokenize"] is False
    assert call["enable_thinking"] is False


# =============================================================================
# 4. End-to-end HTTP tests across all 6 endpoints
# =============================================================================


class _FakeTokenizeEngine:
    """Minimal engine stub for end-to-end /v1/tokenize and count_tokens tests."""

    def __init__(self) -> None:
        self.tokenizer = _JinjaTokenizer()
        self.model_type = "qwen3"
        self.max_model_len = 4096

    async def tokenize_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
        add_special_tokens: bool | None = None,
    ) -> list[int]:
        safe_ct = sanitize_chat_template_kwargs(chat_template_kwargs)
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=(
                True if add_generation_prompt is None else add_generation_prompt
            ),
            **safe_ct,
        )
        assert isinstance(rendered, str)
        return self.tokenizer.encode(rendered)

    def count_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
    ) -> int:
        safe_ct = sanitize_chat_template_kwargs(chat_template_kwargs)
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **safe_ct
        )
        assert isinstance(rendered, str)
        return len(self.tokenizer.encode(rendered))


@pytest.fixture
def api_client(
    monkeypatch: pytest.MonkeyPatch,
):
    from omlx import server

    fake_engine = _FakeTokenizeEngine()

    class _DummyEmbeddingEngine:
        pass

    monkeypatch.setattr(server, "EmbeddingEngine", _DummyEmbeddingEngine, raising=False)
    monkeypatch.setattr(
        server, "get_engine_for_model", AsyncMock(return_value=fake_engine)
    )
    monkeypatch.setattr(
        server, "_serving_model_id", lambda _lease, m: m or "test-model"
    )
    monkeypatch.setattr(server, "get_model_settings_for_request", lambda _m: None)
    monkeypatch.setattr(server, "_require_not_quantizing", lambda: None)
    monkeypatch.setattr(
        server, "_raise_if_llm_lease_abort_requested", AsyncMock(return_value=None)
    )
    fake_pool = MagicMock()
    fake_pool.get_entry.return_value = None
    monkeypatch.setattr(server, "get_engine_pool", lambda: fake_pool)

    server.app.dependency_overrides[server.verify_inference_api_key] = lambda: True
    try:
        yield TestClient(server.app), fake_engine
    finally:
        server.app.dependency_overrides.pop(server.verify_inference_api_key, None)


def test_tokenize_verification_proof_and_control(
    api_client: tuple[TestClient, _FakeTokenizeEngine],
) -> None:
    client, _ = api_client

    # Control 1: top-level chat_template must return HTTP 400.
    resp_ctrl1 = client.post(
        "/v1/tokenize",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template": "{{ 'TOP_LEVEL' }}",
        },
    )
    assert resp_ctrl1.status_code == 400

    # Security check: chat_template_kwargs.chat_template must be rejected (400/422)
    # and INJECTED_TEMPLATE_42 must never be rendered.
    resp_test = client.post(
        "/v1/tokenize",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "return_token_strs": True,
            "chat_template_kwargs": {"chat_template": INJECTION_PAYLOAD},
        },
    )
    assert resp_test.status_code in (400, 422)
    assert "INJECTED_TEMPLATE_42" not in resp_test.text
    assert "Traceback" not in resp_test.text


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/v1/tokenize",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"chat_template": INJECTION_PAYLOAD},
            },
        ),
        (
            "/tokenize",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"chat_template": INJECTION_PAYLOAD},
            },
        ),
        (
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"chat_template": INJECTION_PAYLOAD},
            },
        ),
        (
            "/v1/responses",
            {
                "model": "test-model",
                "input": "hi",
                "chat_template_kwargs": {"chat_template": INJECTION_PAYLOAD},
            },
        ),
        (
            "/v1/messages",
            {
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"chat_template": INJECTION_PAYLOAD},
            },
        ),
        (
            "/v1/messages/count_tokens",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"chat_template": INJECTION_PAYLOAD},
            },
        ),
    ],
)
def test_all_six_endpoints_reject_reserved_chat_template_kwargs(
    api_client: tuple[TestClient, _FakeTokenizeEngine],
    path: str,
    payload: dict[str, Any],
) -> None:
    client, engine = api_client
    resp = client.post(path, json=payload)
    assert resp.status_code in (
        400,
        422,
    ), f"{path} returned {resp.status_code}: {resp.text}"
    assert "INJECTED_TEMPLATE_42" not in resp.text
    assert "Traceback" not in resp.text
    assert engine.tokenizer.calls == []


@pytest.mark.parametrize(
    "reserved_key",
    ["tokenize", "tools", "documents", "return_tensors", "return_dict"],
)
def test_endpoints_reject_parameter_smuggling_keys(
    api_client: tuple[TestClient, _FakeTokenizeEngine],
    reserved_key: str,
) -> None:
    client, _ = api_client
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {reserved_key: True},
        },
    )
    assert resp.status_code in (400, 422)


def test_legitimate_chat_template_kwargs_still_render(
    api_client: tuple[TestClient, _FakeTokenizeEngine],
) -> None:
    client, engine = api_client
    resp = client.post(
        "/v1/tokenize",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "return_token_strs": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "".join(body["token_strs"]) == "user: hi\nassistant:"
    assert engine.tokenizer.calls[-1]["enable_thinking"] is False
