# SPDX-License-Identifier: Apache-2.0
"""Tests for native Ollama FastAPI router, models, utilities, and NDJSON lifecycle."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import omlx.server as srv
from omlx import __version__
from omlx.api.ollama_models import OllamaChatRequest, OllamaGenerateRequest
from omlx.api.ollama_utils import (
    compute_expires_at,
    convert_ollama_format_to_response_format,
    convert_ollama_messages,
    convert_tool_calls_to_ollama,
    format_ollama_model_name,
    ollama_model_id_candidates,
    options_to_sampling_proxy,
)
from omlx.api.stream_lifecycle import (
    StreamProtocol,
    error_body_for_protocol,
    format_json_error_body,
    format_sse_error_frames,
    protocol_for_path,
)
from omlx.engine.base import GenerationOutput
from omlx.exceptions import PrefillMemoryExceededError
from omlx.server import ServerState, app


def _make_pool(
    *,
    entries: dict[str, object] | None = None,
    status_models: list[dict] | None = None,
) -> MagicMock:
    pool = MagicMock()
    pool._scheduler_config.paged_ssd_cache_dir = None
    pool._entries = entries or {}
    pool.current_model_memory = 0
    pool.model_count = len(status_models or [])
    pool.loaded_model_count = sum(1 for m in (status_models or []) if m.get("loaded"))
    pool.get_entry.side_effect = lambda mid: pool._entries.get(mid)
    pool.get_status.return_value = {
        "final_ceiling": 16 * 1024**3,
        "current_model_memory": 4 * 1024**3,
        "model_count": len(status_models or []),
        "loaded_count": sum(1 for m in (status_models or []) if m.get("loaded")),
        "models": status_models or [],
    }

    def _resolve(model_id, settings_manager=None, claude_tier_aliases=None):
        if model_id in pool._entries:
            return model_id
        return model_id

    pool.resolve_model_id.side_effect = _resolve
    pool.apply_request_residency = AsyncMock()
    pool.release_engine = AsyncMock()
    return pool


def _make_fake_llm_engine(
    *,
    stream_outputs: list[GenerationOutput] | None = None,
    nonstream_output: GenerationOutput | None = None,
) -> MagicMock:
    engine = MagicMock()
    engine.tokenizer = None
    engine.is_diffusion_model = False
    engine.supports_request_scoped_abort = False
    engine.start = AsyncMock()
    engine.preflight_chat = AsyncMock()
    engine.preflight_completion = AsyncMock()

    default_out = nonstream_output or GenerationOutput(
        text="Hello from GoMLX!",
        prompt_tokens=12,
        completion_tokens=4,
        finish_reason="stop",
    )
    engine.chat = AsyncMock(return_value=default_out)
    engine.generate = AsyncMock(return_value=default_out)

    chunks = stream_outputs or [
        GenerationOutput(
            text="Hello",
            new_text="Hello",
            prompt_tokens=12,
            completion_tokens=1,
            finished=False,
        ),
        GenerationOutput(
            text="Hello world",
            new_text=" world",
            prompt_tokens=12,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
        ),
    ]

    async def _stream_chat(**_kwargs):
        for chunk in chunks:
            yield chunk

    async def _stream_generate(**_kwargs):
        for chunk in chunks:
            yield chunk

    engine.stream_chat = _stream_chat
    engine.stream_generate = _stream_generate
    return engine


class TestOllamaNormalizationAndUtils:
    def test_ollama_model_id_candidates(self):
        assert "ollama--llama3.2--latest" in ollama_model_id_candidates(
            "llama3.2:latest"
        )
        assert "ollama--llama3.2--latest" in ollama_model_id_candidates("llama3.2")
        assert "ollama--myorg--llama3.2--7b" in ollama_model_id_candidates(
            "myorg/llama3.2:7b"
        )
        assert "ollama--llama3.2--latest" in ollama_model_id_candidates(
            "registry.ollama.ai/library/llama3.2:latest"
        )
        assert "qwen3-8b" in ollama_model_id_candidates("qwen3-8b:latest")
        assert ollama_model_id_candidates("ollama--llama3.2--latest") == []

    def test_format_ollama_model_name(self):
        assert format_ollama_model_name("ollama--llama3.2--latest") == "llama3.2:latest"
        assert (
            format_ollama_model_name("ollama--myorg--llama3.2--7b")
            == "myorg/llama3.2:7b"
        )
        assert format_ollama_model_name("qwen3-8b") == "qwen3-8b"

    def test_resolve_model_id_normalizes_ollama_name_tag(self):
        entry = SimpleNamespace(model_id="ollama--llama3.2--latest")
        pool = _make_pool(entries={"ollama--llama3.2--latest": entry})
        state = ServerState()
        state.engine_pool = pool

        with patch("omlx.server._server_state", state):
            assert srv.resolve_model_id("llama3.2:latest") == "ollama--llama3.2--latest"
            assert srv.resolve_model_id("llama3.2") == "ollama--llama3.2--latest"
            assert (
                srv.resolve_model_id("ollama--llama3.2--latest")
                == "ollama--llama3.2--latest"
            )

    def test_convert_ollama_format_to_response_format(self):
        rf_json = convert_ollama_format_to_response_format("json")
        assert rf_json is not None
        assert rf_json.type == "json_object"

        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        rf_schema = convert_ollama_format_to_response_format(schema)
        assert rf_schema is not None
        assert rf_schema.type == "json_schema"
        assert rf_schema.json_schema is not None
        assert rf_schema.json_schema.schema_ == schema

        with pytest.raises(ValueError, match="Unsupported Ollama format"):
            convert_ollama_format_to_response_format("xml")

    def test_convert_tool_calls_to_ollama_parses_json_arguments_to_dict(self):
        tool_call = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="get_weather", arguments='{"city": "NYC"}'),
        )
        converted = convert_tool_calls_to_ollama([tool_call])
        assert converted is not None
        assert len(converted) == 1
        assert converted[0]["function"]["name"] == "get_weather"
        assert converted[0]["function"]["arguments"] == {"city": "NYC"}

    def test_convert_ollama_messages_handles_images_and_tool_calls(self):
        req = OllamaChatRequest(
            model="llama3.2:latest",
            messages=[
                {
                    "role": "user",
                    "content": "Describe this",
                    "images": ["aGVsbG8="],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "thinking": "Let me check",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "lookup",
                                "arguments": {"q": "test"},
                            }
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_name": "lookup",
                    "content": "42",
                },
            ],
        )
        converted = convert_ollama_messages(req.messages)
        assert isinstance(converted[0]["content"], list)
        assert converted[0]["content"][1]["type"] == "image_url"
        assert converted[1]["reasoning_content"] == "Let me check"
        assert converted[1]["tool_calls"][0]["function"]["arguments"] == '{"q": "test"}'
        assert converted[2]["name"] == "lookup"

    def test_stream_defaults_to_true(self):
        assert OllamaChatRequest(model="m").stream is True
        assert OllamaGenerateRequest(model="m").stream is True

    def test_compute_expires_at_respects_residency_fields(self):
        now = 1_700_000_000.0
        entry_ttl = SimpleNamespace(
            model_id="m1",
            effective_is_pinned=False,
            runtime_ttl_never_expire=False,
            runtime_ttl_seconds=300,
            last_access=now,
        )
        expires = compute_expires_at(entry_ttl)
        assert expires.startswith("2023-11-14T22:18:20")
        assert expires.endswith("Z")

        entry_pinned = SimpleNamespace(
            model_id="m2",
            effective_is_pinned=True,
            runtime_ttl_never_expire=False,
            runtime_ttl_seconds=300,
            last_access=now,
        )
        assert compute_expires_at(entry_pinned) == "0001-01-01T00:00:00Z"


class TestOllamaOptionsToSamplingProxy:
    @pytest.mark.parametrize("think", ["false", "off", "none", "OFF", " None "])
    def test_falsy_think_strings_disable_thinking(self, think):
        proxy = options_to_sampling_proxy(None, model="m", think=think)
        assert proxy.enable_thinking is False
        assert proxy.reasoning_effort is None

    @pytest.mark.parametrize("think", ["low", "medium", "high", "LOW", " High "])
    def test_thinking_level_strings_enable_thinking_and_effort(self, think):
        proxy = options_to_sampling_proxy(None, model="m", think=think)
        assert proxy.enable_thinking is True
        assert proxy.reasoning_effort == think.strip().lower()

    @pytest.mark.parametrize("think", ["true", "TRUE", " True "])
    def test_true_think_string_enables_thinking_without_effort(self, think):
        proxy = options_to_sampling_proxy(None, model="m", think=think)
        assert proxy.enable_thinking is True
        assert proxy.reasoning_effort is None

    def test_bool_and_unknown_think_values(self):
        assert (
            options_to_sampling_proxy(None, model="m", think=True).enable_thinking
            is True
        )
        assert (
            options_to_sampling_proxy(None, model="m", think=False).enable_thinking
            is False
        )
        assert (
            options_to_sampling_proxy(None, model="m", think=None).enable_thinking
            is None
        )
        unknown = options_to_sampling_proxy(None, model="m", think="maybe")
        assert unknown.enable_thinking is None
        assert unknown.reasoning_effort is None


class TestOllamaStreamLifecycle:
    def test_stream_protocol_ollama_ndjson(self):
        assert protocol_for_path("/api/chat") is StreamProtocol.OLLAMA_NDJSON
        assert protocol_for_path("/api/generate") is StreamProtocol.OLLAMA_NDJSON
        assert error_body_for_protocol(StreamProtocol.OLLAMA_NDJSON, "boom", 500) == {
            "error": "boom"
        }

        frames = format_sse_error_frames(
            StreamProtocol.OLLAMA_NDJSON, HTTPException(status_code=400, detail="bad")
        )
        assert len(frames) == 1
        assert frames[0].endswith("\n")
        assert json.loads(frames[0]) == {"error": "bad"}

        mem_err = PrefillMemoryExceededError("too big")
        assert "error" in format_json_error_body(StreamProtocol.OLLAMA_NDJSON, mem_err)
        mem_frames = format_sse_error_frames(StreamProtocol.OLLAMA_NDJSON, mem_err)
        assert len(mem_frames) == 1
        assert "error" in json.loads(mem_frames[0])


class TestOllamaMetadataRoutes:
    def test_version_tags_ps_and_show(self, tmp_path):
        model_dir = tmp_path / "llama3.2"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "vocab_size": 128256,
                    "hidden_size": 3072,
                    "num_hidden_layers": 28,
                    "quantization": {"bits": 4},
                }
            )
        )

        now = time.time()
        entry = SimpleNamespace(
            model_id="ollama--llama3.2--latest",
            effective_is_pinned=False,
            runtime_ttl_never_expire=False,
            runtime_ttl_seconds=600,
            last_access=now,
        )
        status_models = [
            {
                "id": "ollama--llama3.2--latest",
                "model_path": str(model_dir),
                "loaded": True,
                "estimated_size": 2_000_000_000,
                "actual_size": 2_100_000_000,
                "engine_type": "llm",
                "model_type": "llama",
                "config_model_type": "llama",
                "model_context_length": 131072,
                "is_helper": False,
                "thinking_default": True,
                "reasoning_efforts": None,
                "model_format": "mlx",
                "sym_block": None,
            },
            {
                "id": "helper-drafter",
                "model_path": str(model_dir),
                "loaded": False,
                "estimated_size": 500_000_000,
                "actual_size": 0,
                "engine_type": "llm",
                "model_type": "llama",
                "is_helper": True,
            },
        ]
        pool = _make_pool(
            entries={"ollama--llama3.2--latest": entry},
            status_models=status_models,
        )
        state = ServerState()
        state.engine_pool = pool

        with patch("omlx.server._server_state", state):
            client = TestClient(app)

            # GET /api/version
            r_ver = client.get("/api/version")
            assert r_ver.status_code == 200
            assert r_ver.json() == {"version": __version__}

            # GET /api/tags
            r_tags = client.get("/api/tags")
            assert r_tags.status_code == 200
            tags_data = r_tags.json()
            assert len(tags_data["models"]) == 1
            m = tags_data["models"][0]
            assert m["name"] == "llama3.2:latest"
            assert m["model"] == "llama3.2:latest"
            assert m["size"] == 2_100_000_000
            assert m["details"]["family"] == "llama"
            assert m["details"]["quantization_level"] == "Q4"

            # GET /api/ps
            r_ps = client.get("/api/ps")
            assert r_ps.status_code == 200
            ps_data = r_ps.json()
            assert len(ps_data["models"]) == 1
            rm = ps_data["models"][0]
            assert rm["name"] == "llama3.2:latest"
            assert rm["size_vram"] == 2_100_000_000
            assert rm["context_length"] == 131072
            assert rm["expires_at"].endswith("Z")
            assert rm["expires_at"] != "0001-01-01T00:00:00Z"

            # POST /api/show with Ollama name:tag
            r_show = client.post("/api/show", json={"model": "llama3.2:latest"})
            assert r_show.status_code == 200
            show_data = r_show.json()
            assert show_data["details"]["family"] == "llama"
            assert show_data["model_info"]["llama.context_length"] == 131072
            assert "thinking" in show_data["capabilities"]
            assert "tools" in show_data["capabilities"]

            # POST /api/show unknown model -> 404 with Ollama {"error": ...}
            r_404 = client.post("/api/show", json={"model": "does-not-exist:latest"})
            assert r_404.status_code == 404
            assert "error" in r_404.json()


class TestOllamaChatAndGenerateRoutes:
    def test_chat_streaming_ndjson_default_with_thinking_and_tools(self):
        stream_chunks = [
            GenerationOutput(
                text="<think>hmm</think>",
                new_text="<think>hmm</think>",
                prompt_tokens=15,
                completion_tokens=3,
                finished=False,
            ),
            GenerationOutput(
                text="<think>hmm</think>Checking weather.",
                new_text="Checking weather.",
                prompt_tokens=15,
                completion_tokens=6,
                finished=True,
                finish_reason="stop",
                tool_calls=[
                    {
                        "id": "call_abc",
                        "name": "get_weather",
                        "arguments": '{"location": "San Francisco"}',
                    }
                ],
            ),
        ]
        engine = _make_fake_llm_engine(stream_outputs=stream_chunks)
        pool = _make_pool(
            entries={
                "ollama--llama3.2--latest": SimpleNamespace(
                    model_id="ollama--llama3.2--latest"
                )
            }
        )
        state = ServerState()
        state.engine_pool = pool

        with (
            patch("omlx.server._server_state", state),
            patch(
                "omlx.server.get_engine_for_model", new=AsyncMock(return_value=engine)
            ),
            patch(
                "omlx.server._prepare_and_validate_prompt",
                new=AsyncMock(side_effect=lambda _e, msgs, *_a, **_kw: (msgs, None)),
            ),
        ):
            client = TestClient(app)
            resp = client.post(
                "/api/chat",
                json={
                    "model": "llama3.2:latest",
                    "messages": [{"role": "user", "content": "Weather in SF?"}],
                    "think": True,
                    "keep_alive": "10m",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get weather",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("application/x-ndjson")

            lines = [
                json.loads(line)
                for line in resp.text.strip().splitlines()
                if line.strip()
            ]
            assert len(lines) >= 2
            assert lines[-1]["done"] is True
            assert lines[-1]["done_reason"] == "stop"
            assert lines[-1]["prompt_eval_count"] == 15
            assert lines[-1]["eval_count"] == 6
            assert isinstance(lines[-1]["total_duration"], int)
            assert isinstance(lines[-1]["load_duration"], int)
            assert isinstance(lines[-1]["prompt_eval_duration"], int)
            assert isinstance(lines[-1]["eval_duration"], int)

            thinking_parts = [
                line["message"].get("thinking", "")
                for line in lines
                if not line["done"]
            ]
            assert "hmm" in "".join(thinking_parts)

            tool_chunks = [
                line["message"]["tool_calls"]
                for line in lines
                if line["message"].get("tool_calls")
            ]
            assert len(tool_chunks) == 1
            assert tool_chunks[0][0]["function"]["name"] == "get_weather"
            assert tool_chunks[0][0]["function"]["arguments"] == {
                "location": "San Francisco"
            }

            pool.apply_request_residency.assert_awaited_once_with(
                "ollama--llama3.2--latest", 600
            )

    def test_chat_non_streaming_with_json_schema_format(self):
        engine = _make_fake_llm_engine(
            nonstream_output=GenerationOutput(
                text='{"city": "Paris"}',
                prompt_tokens=10,
                completion_tokens=5,
                finish_reason="stop",
            )
        )
        pool = _make_pool(entries={"qwen3-8b": SimpleNamespace(model_id="qwen3-8b")})
        state = ServerState()
        state.engine_pool = pool

        captured_rf = {}

        async def _fake_prepare_structured_output(_engine, messages, **kwargs):
            captured_rf["response_format"] = kwargs.get("response_format")
            return messages, object(), None, None, kwargs.get("reasoning_parser")

        with (
            patch("omlx.server._server_state", state),
            patch(
                "omlx.server.get_engine_for_model", new=AsyncMock(return_value=engine)
            ),
            patch(
                "omlx.server._prepare_structured_output",
                new=_fake_prepare_structured_output,
            ),
            patch(
                "omlx.server._prepare_and_validate_prompt",
                new=AsyncMock(side_effect=lambda _e, msgs, *_a, **_kw: (msgs, None)),
            ),
        ):
            client = TestClient(app)
            schema = {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
            resp = client.post(
                "/api/chat",
                json={
                    "model": "qwen3-8b",
                    "messages": [{"role": "user", "content": "Capital of France?"}],
                    "format": schema,
                    "stream": False,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["done"] is True
            assert data["message"]["content"] == '{"city": "Paris"}'
            assert data["prompt_eval_count"] == 10
            assert data["eval_count"] == 5
            assert captured_rf["response_format"].type == "json_schema"
            assert captured_rf["response_format"].json_schema.schema_ == schema

    def test_generate_streaming_and_raw_non_streaming(self):
        engine = _make_fake_llm_engine()
        pool = _make_pool(
            entries={
                "qwen3-8b": SimpleNamespace(
                    model_id="qwen3-8b", model_context_length=32768
                )
            }
        )
        state = ServerState()
        state.engine_pool = pool

        with (
            patch("omlx.server._server_state", state),
            patch(
                "omlx.server.get_engine_for_model", new=AsyncMock(return_value=engine)
            ),
            patch(
                "omlx.server._prepare_and_validate_prompt",
                new=AsyncMock(side_effect=lambda _e, msgs, *_a, **_kw: (msgs, None)),
            ),
            patch(
                "omlx.server._prepare_prompt_off_loop",
                new=AsyncMock(return_value=[1, 2, 3]),
            ),
        ):
            client = TestClient(app)

            # Default streaming NDJSON
            r_stream = client.post(
                "/api/generate",
                json={"model": "qwen3-8b", "prompt": "Say hi"},
            )
            assert r_stream.status_code == 200
            assert r_stream.headers["content-type"].startswith("application/x-ndjson")
            lines = [json.loads(line) for line in r_stream.text.strip().splitlines()]
            assert (
                "".join(line["response"] for line in lines if not line["done"])
                == "Hello world"
            )
            assert lines[-1]["done"] is True
            assert lines[-1]["done_reason"] == "stop"

            # Raw non-streaming
            r_raw = client.post(
                "/api/generate",
                json={
                    "model": "qwen3-8b",
                    "prompt": "Hello",
                    "raw": True,
                    "stream": False,
                },
            )
            assert r_raw.status_code == 200
            raw_data = r_raw.json()
            assert raw_data["done"] is True
            assert raw_data["response"] == "Hello from GoMLX!"
            engine.preflight_completion.assert_awaited_once()

    def test_empty_prompt_preload_and_keep_alive_zero_unload(self):
        engine = _make_fake_llm_engine()
        pool = _make_pool(
            entries={
                "ollama--llama3.2--latest": SimpleNamespace(
                    model_id="ollama--llama3.2--latest"
                )
            }
        )
        state = ServerState()
        state.engine_pool = pool

        with (
            patch("omlx.server._server_state", state),
            patch(
                "omlx.server.get_engine_for_model", new=AsyncMock(return_value=engine)
            ) as mock_get,
        ):
            client = TestClient(app)

            # Unload via /api/generate with empty prompt and keep_alive=0 (should NOT load)
            r_unload = client.post(
                "/api/generate",
                json={
                    "model": "llama3.2:latest",
                    "prompt": "",
                    "keep_alive": 0,
                    "stream": False,
                },
            )
            assert r_unload.status_code == 200
            assert r_unload.json()["done"] is True
            assert r_unload.json()["done_reason"] == "unload"
            mock_get.assert_not_awaited()
            pool.apply_request_residency.assert_awaited_once_with(
                "ollama--llama3.2--latest", 0
            )

            # Preload via /api/chat with empty messages and keep_alive="5m"
            pool.apply_request_residency.reset_mock()
            r_load = client.post(
                "/api/chat",
                json={
                    "model": "llama3.2:latest",
                    "messages": [],
                    "keep_alive": "5m",
                    "stream": False,
                },
            )
            assert r_load.status_code == 200
            assert r_load.json()["done"] is True
            assert r_load.json()["done_reason"] == "load"
            mock_get.assert_awaited_once()
            pool.apply_request_residency.assert_awaited_once_with(
                "ollama--llama3.2--latest", 300
            )


class TestOllamaEmbeddingsAndGuardrails:
    def test_embed_single_batched_and_legacy_embeddings(self):
        embed_engine = MagicMock()
        embed_engine.embed = AsyncMock(
            side_effect=lambda texts, **_kw: SimpleNamespace(
                embeddings=[[0.6, 0.8, 0.0] for _ in texts],
                dimensions=3,
                total_tokens=len(texts) * 4,
            )
        )

        @asynccontextmanager
        async def _fake_acquire(_model, residency_seconds=None):
            yield embed_engine

        state = ServerState()
        state.engine_pool = _make_pool()

        with (
            patch("omlx.server._server_state", state),
            patch("omlx.server.acquire_embedding_engine", side_effect=_fake_acquire),
        ):
            client = TestClient(app)

            # Batched /api/embed with dimension truncation
            r_embed = client.post(
                "/api/embed",
                json={
                    "model": "nomic-embed-text",
                    "input": ["hello", "world"],
                    "dimensions": 2,
                    "keep_alive": "5m",
                },
            )
            assert r_embed.status_code == 200
            data = r_embed.json()
            assert data["model"] == "nomic-embed-text"
            assert len(data["embeddings"]) == 2
            assert len(data["embeddings"][0]) == 2
            assert data["prompt_eval_count"] == 8
            assert isinstance(data["total_duration"], int)

            # Legacy /api/embeddings
            r_legacy = client.post(
                "/api/embeddings",
                json={"model": "nomic-embed-text", "prompt": "hello"},
            )
            assert r_legacy.status_code == 200
            assert r_legacy.json() == {"embedding": [0.6, 0.8, 0.0]}

    def test_out_of_scope_registry_routes_return_501(self):
        state = ServerState()
        state.engine_pool = _make_pool()
        with patch("omlx.server._server_state", state):
            client = TestClient(app)
            for path in ("/api/pull", "/api/push", "/api/copy", "/api/create"):
                resp = client.post(path, json={"model": "llama3.2"})
                assert resp.status_code == 501
                assert "error" in resp.json()

    def test_api_key_authentication_enforced(self):
        state = ServerState()
        state.api_key = "secret-key"
        state.engine_pool = _make_pool()
        with patch("omlx.server._server_state", state):
            client = TestClient(app)
            r_unauth = client.get("/api/version")
            assert r_unauth.status_code == 401
            assert "error" in r_unauth.json()

            r_auth = client.get(
                "/api/version", headers={"Authorization": "Bearer secret-key"}
            )
            assert r_auth.status_code == 200
            assert r_auth.json() == {"version": __version__}

    def test_existing_api_status_route_unchanged(self):
        state = ServerState()
        state.engine_pool = _make_pool()
        with patch("omlx.server._server_state", state):
            client = TestClient(app)
            resp = client.get("/api/status")
            assert resp.status_code == 200
            assert (
                "models" in resp.json()
                or "status" in resp.json()
                or "uptime_seconds" in resp.json()
            )

    def test_validation_error_on_ollama_route_returns_400_error_json(self):
        state = ServerState()
        state.engine_pool = _make_pool()
        with patch("omlx.server._server_state", state):
            client = TestClient(app)
            resp = client.post("/api/chat", json={"messages": []})
        assert resp.status_code == 400
        body = resp.json()
        assert set(body) == {"error"}
        assert "model" in body["error"].lower()

    def test_prefill_memory_error_on_ollama_route_returns_error_json(self):
        engine = _make_fake_llm_engine()
        engine.chat = AsyncMock(
            side_effect=PrefillMemoryExceededError(
                "prompt requires more memory than the guard allows",
                estimated_bytes=8 * 1024**3,
                limit_bytes=4 * 1024**3,
            )
        )

        async def _fake_prepare_structured_output(_engine, messages, **kwargs):
            return messages, None, None, None, kwargs.get("reasoning_parser")

        pool = _make_pool(entries={"qwen3-8b": SimpleNamespace(model_id="qwen3-8b")})
        state = ServerState()
        state.engine_pool = pool
        with (
            patch("omlx.server._server_state", state),
            patch(
                "omlx.server.get_engine_for_model", new=AsyncMock(return_value=engine)
            ),
            patch(
                "omlx.server._prepare_structured_output",
                new=_fake_prepare_structured_output,
            ),
            patch(
                "omlx.server._prepare_and_validate_prompt",
                new=AsyncMock(side_effect=lambda _e, msgs, *_a, **_kw: (msgs, None)),
            ),
        ):
            client = TestClient(app)
            resp = client.post(
                "/api/chat",
                json={
                    "model": "qwen3-8b",
                    "messages": [{"role": "user", "content": "too long"}],
                    "stream": False,
                },
            )
        assert resp.status_code == 400
        body = resp.json()
        assert set(body) == {"error"}
        assert isinstance(body["error"], str)
        assert "memory" in body["error"].lower()
