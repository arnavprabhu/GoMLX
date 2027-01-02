# SPDX-License-Identifier: Apache-2.0
"""Tests for the MarkItDown integration."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import json
import logging
import sys
import threading
import time
import types
import warnings
from dataclasses import dataclass
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from starlette.responses import StreamingResponse

import omlx.server as server_module
from omlx.api.markitdown import (
    MARKITDOWN_EMPTY_PDF_MESSAGE,
    MARKITDOWN_MAX_CONCURRENT_CONVERSIONS,
    MARKITDOWN_MODEL_ID,
    MarkItDownFile,
    MarkItDownRequestError,
    convert_attachment_to_markdown_async,
    convert_file_to_markdown,
    convert_html_to_markdown,
    decode_plain_text_attachment,
    markitdown_attachment_capabilities,
    parse_file_part,
    preprocess_markitdown_file_parts_async,
    quiet_pdf_parser_loggers,
    stream_attachment_to_markdown_async,
    stream_messages_to_markdown_async,
    validate_utf8_text_bytes,
)
from omlx.api.markitdown_pdf_fallback import (
    convert_pdf_with_ocr_engine,
    resolve_pdf_ocr_model,
    stream_pdf_with_ocr_engine,
)
from omlx.api.openai_models import ChatCompletionRequest, Message
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.server import ServerState, app
from omlx.settings import GlobalSettings


def _data_uri(payload: bytes = b"doc", mime_type: str = "application/pdf") -> str:
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _file_part(
    filename: str = "sample.pdf",
    data: str | None = None,
    mime_type: str = "application/pdf",
) -> dict:
    return {
        "type": "file",
        "file": {
            "filename": filename,
            "mime_type": mime_type,
            "file_data": data or _data_uri(mime_type=mime_type),
        },
    }


class _EmptyPool:
    def get_status(self) -> dict:
        return {
            "final_ceiling": 0,
            "current_model_memory": 0,
            "model_count": 0,
            "loaded_count": 0,
            "models": [],
        }


def _settings_with_markitdown_model() -> GlobalSettings:
    settings = GlobalSettings()
    settings.integrations.markitdown_expose_model = True
    return settings


def test_openai_models_hides_markitdown_by_default():
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = GlobalSettings()

    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/v1/models")

    assert response.status_code == 200
    ids = [m["id"] for m in response.json()["data"]]
    assert MARKITDOWN_MODEL_ID not in ids


def test_openai_models_includes_markitdown_when_exposed():
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()

    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/v1/models")

    assert response.status_code == 200
    ids = [m["id"] for m in response.json()["data"]]
    assert "MarkItDown" in ids


def test_openai_models_hides_markitdown_when_disabled():
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()
    state.global_settings.integrations.markitdown_enabled = False

    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/v1/models")

    assert response.status_code == 200
    ids = [m["id"] for m in response.json()["data"]]
    assert MARKITDOWN_MODEL_ID not in ids


def test_openai_models_hides_markitdown_when_not_exposed():
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = GlobalSettings()
    state.global_settings.integrations.markitdown_expose_model = False

    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/v1/models")

    assert response.status_code == 200
    ids = [m["id"] for m in response.json()["data"]]
    assert MARKITDOWN_MODEL_ID not in ids


@pytest.mark.parametrize("mime_type", ["application/pdf", "application/octet-stream"])
def test_markitdown_chat_completion_converts_file(monkeypatch, mime_type):
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()

    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        assert file.filename == "sample.pdf"
        assert file.mime_type == "application/pdf"
        return "# Converted"

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)

    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": MARKITDOWN_MODEL_ID,
                "messages": [
                    {"role": "user", "content": [_file_part(mime_type=mime_type)]}
                ],
            },
        )

    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert "## Attached file: sample.pdf" in content
    assert "# Converted" in content


def test_markitdown_chat_completion_uses_latest_user_turn(monkeypatch):
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()

    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        return f"# Converted {file.filename}"

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)

    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": MARKITDOWN_MODEL_ID,
                "messages": [
                    {"role": "user", "content": [_file_part("file1.pdf")]},
                    {
                        "role": "assistant",
                        "content": (
                            "## Attached file: file1.pdf\n\n# Converted file1.pdf"
                        ),
                    },
                    {"role": "user", "content": [_file_part("file2.pdf")]},
                ],
            },
        )

    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert "file2.pdf" in content
    assert "file1.pdf" not in content


def test_markitdown_chat_completion_disabled_returns_404():
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = GlobalSettings()
    state.global_settings.integrations.markitdown_enabled = False

    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": MARKITDOWN_MODEL_ID,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code == 404
    assert "markitdown" in response.json()["error"]["message"].lower()


def test_markitdown_chat_completion_hidden_model_returns_404():
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = GlobalSettings()
    state.global_settings.integrations.markitdown_expose_model = False

    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": MARKITDOWN_MODEL_ID,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code == 404
    assert "markitdown" in response.json()["error"]["message"].lower()


def test_markitdown_stream_response_starts_before_conversion(monkeypatch):
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()
    started = False

    async def fake_stream_messages(*args, **kwargs):
        nonlocal started
        started = True
        yield "Converted markdown"

    monkeypatch.setattr(
        server_module,
        "stream_messages_to_markdown_async",
        fake_stream_messages,
    )
    request = ChatCompletionRequest(
        model=MARKITDOWN_MODEL_ID,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )

    async def exercise():
        with patch("omlx.server._server_state", state):
            response = await server_module._create_markitdown_chat_completion(
                request,
                None,
            )

        assert isinstance(response, StreamingResponse)
        assert started is False

        iterator = response.body_iterator.__aiter__()
        first = await iterator.__anext__()
        assert first.startswith("data: ")
        assert started is False

        role_chunk = await iterator.__anext__()
        assert '"role":"assistant"' in role_chunk
        assert started is False

        # The first frame is the chunk-mode keepalive; it must share the
        # stream's id and model with the real chunks.
        keepalive = json.loads(first.removeprefix("data: ").strip())
        role = json.loads(role_chunk.removeprefix("data: ").strip())
        assert keepalive["choices"][0]["delta"] == {
            "role": "assistant",
            "content": "",
        }
        assert keepalive["model"] == role["model"] == MARKITDOWN_MODEL_ID
        assert keepalive["id"] == role["id"]

        content_chunk = await iterator.__anext__()
        assert "Converted markdown" in content_chunk
        assert started is True
        await iterator.aclose()

    asyncio.run(exercise())


def test_markitdown_fast_conversion_returns_plain_response(monkeypatch):
    """A conversion that resolves within the keepalive grace period skips
    the StreamingResponse/leading-space dance entirely and returns a plain
    response with a real status code -- see
    ``omlx.server._json_response_or_keepalive``.
    """
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()

    async def fake_convert_messages(*args, **kwargs):
        return "Converted markdown"

    monkeypatch.setattr(
        server_module,
        "convert_messages_to_markdown_async",
        fake_convert_messages,
    )
    request = ChatCompletionRequest(
        model=MARKITDOWN_MODEL_ID,
        messages=[{"role": "user", "content": "hello"}],
    )

    async def exercise():
        with patch("omlx.server._server_state", state):
            response = await server_module._create_markitdown_chat_completion(
                request,
                None,
            )

        assert not isinstance(response, StreamingResponse)
        assert response.status_code == 200
        assert "Converted markdown" in response.body.decode()

    asyncio.run(exercise())


def test_markitdown_slow_conversion_streams_keepalive_before_body(monkeypatch):
    """A conversion that outlives the grace period falls back to
    keepalive streaming so the client doesn't read-timeout waiting for
    headers on a long MarkItDown/OCR pass.
    """
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()
    state.global_settings.server.json_keepalive_mode = "space"
    started = False

    monkeypatch.setattr(server_module, "_JSON_KEEPALIVE_GRACE_S", 0.01)

    async def fake_convert_messages(*args, **kwargs):
        nonlocal started
        started = True
        await asyncio.sleep(0.05)
        return "Converted markdown"

    monkeypatch.setattr(
        server_module,
        "convert_messages_to_markdown_async",
        fake_convert_messages,
    )
    request = ChatCompletionRequest(
        model=MARKITDOWN_MODEL_ID,
        messages=[{"role": "user", "content": "hello"}],
    )

    async def exercise():
        with patch("omlx.server._server_state", state):
            response = await server_module._create_markitdown_chat_completion(
                request,
                None,
            )

        assert isinstance(response, StreamingResponse)

        iterator = response.body_iterator.__aiter__()
        first = await iterator.__anext__()
        assert first == " "
        chunk = await iterator.__anext__()
        assert "Converted markdown" in chunk
        assert started is True
        await iterator.aclose()

    asyncio.run(exercise())


def test_preprocess_file_parts_for_llm(monkeypatch):
    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        return "Converted text"

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)
    messages = [
        Message(
            role="user",
            content=[
                {"type": "text", "text": "Summarize this."},
                _file_part("paper.pdf"),
            ],
        )
    ]

    processed = asyncio.run(
        preprocess_markitdown_file_parts_async(
            messages,
            global_settings=GlobalSettings(),
        )
    )

    parts = processed[0].content
    assert isinstance(parts, list)
    assert parts[0].type == "text"
    assert parts[1].type == "text"
    assert "## Attached file: paper.pdf" in (parts[1].text or "")
    assert "Converted text" in (parts[1].text or "")


def test_preprocess_file_parts_works_when_model_not_exposed(monkeypatch):
    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        return "Converted text"

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)
    settings = GlobalSettings()
    settings.integrations.markitdown_expose_model = False

    processed = asyncio.run(
        preprocess_markitdown_file_parts_async(
            [Message(role="user", content=[_file_part("paper.pdf")])],
            global_settings=settings,
        )
    )

    parts = processed[0].content
    assert isinstance(parts, list)
    assert parts[0].type == "text"
    assert "Converted text" in (parts[0].text or "")


def test_text_and_markdown_file_parts_are_inlined_without_converter(monkeypatch):
    called = False

    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        nonlocal called
        called = True
        raise AssertionError("plain text attachments should not use MarkItDown")

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)

    processed = asyncio.run(
        preprocess_markitdown_file_parts_async(
            [
                Message(
                    role="user",
                    content=[
                        _file_part(
                            "notes.txt",
                            data=_data_uri(b"Plain notes", mime_type="text/plain"),
                            mime_type="text/plain",
                        ),
                        _file_part(
                            "guide.md",
                            data=_data_uri(b"# Guide", mime_type="text/markdown"),
                            mime_type="text/markdown",
                        ),
                    ],
                )
            ],
            global_settings=GlobalSettings(),
        )
    )

    parts = processed[0].content
    assert isinstance(parts, list)
    rendered = "\n".join(part.text or "" for part in parts)
    assert "## Attached file: notes.txt" in rendered
    assert "Plain notes" in rendered
    assert "## Attached file: guide.md" in rendered
    assert "# Guide" in rendered
    assert called is False


def test_preprocess_file_parts_does_not_create_mixed_content_warning(monkeypatch):
    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        return "Converted text"

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)
    messages = [
        Message(
            role="user",
            content=[
                {"type": "text", "text": "Summarize this."},
                _file_part("paper.pdf"),
            ],
        )
    ]

    processed = asyncio.run(
        preprocess_markitdown_file_parts_async(
            messages,
            global_settings=GlobalSettings(),
        )
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        processed[0].model_dump()

    assert not [
        warning
        for warning in caught
        if "Pydantic serializer warnings" in str(warning.message)
    ]


def test_preprocess_allows_missing_historical_file_parts(monkeypatch):
    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        raise AssertionError("missing historical files should not be converted")

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)

    processed = asyncio.run(
        preprocess_markitdown_file_parts_async(
            [
                Message(
                    role="user",
                    content=[
                        {"type": "text", "text": "Summarize this."},
                        {
                            "type": "file",
                            "file": {
                                "filename": "paper.pdf",
                                "mime_type": "application/pdf",
                                "data": "",
                            },
                        },
                    ],
                ),
                Message(role="assistant", content="Done."),
                Message(role="user", content="Continue."),
            ],
            global_settings=GlobalSettings(),
            allow_missing_historical_files=True,
        )
    )

    parts = processed[0].content
    assert isinstance(parts, list)
    assert parts[0].type == "text"
    assert parts[1].type == "text"
    assert "Attached file unavailable: paper.pdf" in (parts[1].text or "")
    assert processed[2].content == "Continue."


def test_preprocess_still_rejects_missing_latest_file_part():
    with pytest.raises(MarkItDownRequestError, match="file_data"):
        asyncio.run(
            preprocess_markitdown_file_parts_async(
                [
                    Message(
                        role="user",
                        content=[
                            {
                                "type": "file",
                                "file": {
                                    "filename": "paper.pdf",
                                    "mime_type": "application/pdf",
                                    "data": "",
                                },
                            }
                        ],
                    )
                ],
                global_settings=GlobalSettings(),
                allow_missing_historical_files=True,
            )
        )


def test_async_preprocess_allows_missing_historical_file_parts(monkeypatch):
    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        raise AssertionError("missing historical files should not be converted")

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)

    async def exercise():
        return await preprocess_markitdown_file_parts_async(
            [
                Message(
                    role="user",
                    content=[
                        {
                            "type": "file",
                            "file": {
                                "filename": "paper.pdf",
                                "mime_type": "application/pdf",
                                "data": "",
                            },
                        }
                    ],
                ),
                Message(role="assistant", content="Done."),
                Message(role="user", content="Continue."),
            ],
            global_settings=GlobalSettings(),
            allow_missing_historical_files=True,
        )

    processed = asyncio.run(exercise())

    parts = processed[0].content
    assert isinstance(parts, list)
    assert parts[0].type == "text"
    assert "Attached file unavailable: paper.pdf" in (parts[0].text or "")


def test_server_llm_preprocess_allows_stored_document_placeholders(monkeypatch):
    def fake_convert(file: MarkItDownFile, **kwargs) -> str:
        raise AssertionError("stored document placeholders should not be converted")

    monkeypatch.setattr("omlx.api.markitdown.convert_file_to_markdown", fake_convert)

    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = GlobalSettings()
    request = ChatCompletionRequest(
        model="test-model",
        messages=[
            Message(
                role="user",
                content=[
                    {
                        "type": "file",
                        "file": {
                            "filename": "paper.pdf",
                            "mime_type": "application/pdf",
                            "data": "",
                        },
                    }
                ],
            ),
            Message(role="assistant", content="Done."),
            Message(role="user", content="Continue."),
        ],
    )

    async def exercise():
        with patch("omlx.server._server_state", state):
            return await server_module._preprocess_markitdown_files_for_llm(request)

    processed = asyncio.run(exercise())

    parts = processed.messages[0].content
    assert isinstance(parts, list)
    assert parts[0].type == "text"
    assert "Attached file unavailable: paper.pdf" in (parts[0].text or "")


def test_preprocess_file_parts_rejects_when_disabled():
    settings = GlobalSettings()
    settings.integrations.markitdown_enabled = False

    with pytest.raises(MarkItDownRequestError, match="disabled"):
        asyncio.run(
            preprocess_markitdown_file_parts_async(
                [Message(role="user", content=[_file_part()])],
                global_settings=settings,
            )
        )


def test_xlsx_is_rejected_without_pandas_dependency():
    part = {
        "type": "file",
        "file": {
            "filename": "sheet.xlsx",
            "mime_type": (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ),
            "file_data": _data_uri(),
        },
    }

    with pytest.raises(MarkItDownRequestError, match="Spreadsheet"):
        parse_file_part(part, max_file_size_mb=25)


def test_openai_file_data_without_filename_infers_from_data_uri():
    parsed = parse_file_part(
        {
            "type": "file",
            "file": {
                "file_data": _data_uri(
                    b"Plain notes",
                    mime_type="text/plain",
                ),
            },
        },
        max_file_size_mb=25,
    )

    assert parsed.filename == "attachment.txt"
    assert parsed.mime_type == "text/plain"
    assert parsed.data == b"Plain notes"


@pytest.mark.parametrize(
    ("filename", "expected_mime_type"),
    [
        ("notes.MD", "text/markdown"),
        ("notes.txt", "text/plain"),
        ("sample.pdf", "application/pdf"),
        (
            "sample.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        (
            "sample.pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ),
    ],
)
@pytest.mark.parametrize("explicit_mime", [True, False])
@pytest.mark.parametrize(
    "mime_type", ["application/octet-stream", "application/x-genesis-rom"]
)
def test_generic_attachment_mime_uses_supported_filename(
    filename, expected_mime_type, explicit_mime, mime_type
):
    part = _file_part(
        filename=filename,
        data=_data_uri(b"document", mime_type=mime_type),
        mime_type=mime_type if explicit_mime else "",
    )

    parsed = parse_file_part(part, max_file_size_mb=25)

    assert parsed.mime_type == expected_mime_type
    assert parsed.filename == filename
    assert parsed.data == b"document"


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("sheet.xlsx", b"doc"),
        ("sheet.xls", b"doc"),
        ("archive.bin", b"\x00\x01\x02\x03"),
        ("page.html", b"\xff\xfe\x00\x01"),
        ("sample", b"hello\x00world"),
    ],
)
def test_generic_attachment_mime_does_not_allow_unsupported_filename(filename, payload):
    with pytest.raises(
        MarkItDownRequestError,
        match="not supported|Unsupported|not valid UTF-8",
    ):
        parse_file_part(
            _file_part(
                filename=filename,
                data=_data_uri(payload, mime_type="application/octet-stream"),
                mime_type="application/octet-stream",
            ),
            max_file_size_mb=25,
        )


def test_file_id_is_rejected():
    with pytest.raises(MarkItDownRequestError, match="file_id"):
        parse_file_part(
            {"type": "file", "file": {"file_id": "file_123", "filename": "x.pdf"}},
            max_file_size_mb=25,
        )


def test_empty_pdf_conversion_logs_warning(monkeypatch, caplog):
    @dataclass(frozen=True)
    class FakeStreamInfo:
        extension: str | None = None
        mimetype: str | None = None
        filename: str | None = None

    class FakeResult:
        markdown = ""

    class FakeConverter:
        def convert_stream(self, stream, stream_info=None):
            return FakeResult()

    fake_markitdown = types.ModuleType("markitdown")
    fake_markitdown.StreamInfo = FakeStreamInfo
    monkeypatch.setitem(sys.modules, "markitdown", fake_markitdown)
    monkeypatch.setattr("omlx.api.markitdown._converter", FakeConverter())

    caplog.set_level("WARNING")
    with pytest.raises(MarkItDownRequestError) as exc_info:
        convert_file_to_markdown(
            MarkItDownFile(
                filename="scan.pdf",
                mime_type="application/pdf",
                data=b"%PDF",
            )
        )

    assert exc_info.value.detail == MARKITDOWN_EMPTY_PDF_MESSAGE
    assert "no extractable text" in caplog.text.lower()


def test_pdf_parser_debug_loggers_are_quieted():
    logger_names = ("pdfminer", "pdfminer.psparser", "pdfminer.pdfinterp")
    original_levels = {name: logging.getLogger(name).level for name in logger_names}
    try:
        for name in logger_names:
            logging.getLogger(name).setLevel(logging.DEBUG)

        quiet_pdf_parser_loggers()

        for name in logger_names:
            assert logging.getLogger(name).level == logging.WARNING
    finally:
        for name, level in original_levels.items():
            logging.getLogger(name).setLevel(level)


def test_ocr_pdf_engine_converts_pages_in_order_limits_concurrency_and_unloads(
    monkeypatch,
):
    class FakePool:
        def __init__(self):
            self.engine = FakeEngine()
            self.unloaded = []

        def resolve_model_id(self, model_id, settings_manager):
            return model_id

        def get_entry(self, model_id):
            return types.SimpleNamespace(
                config_model_type="dots_ocr",
                engine_type="vlm",
            )

        def acquire(self, model_id):
            assert model_id == "OCR-Model"
            pool = self

            class Lease:
                async def __aenter__(self):
                    return pool.engine

                async def __aexit__(self, exc_type, exc, tb):
                    return None

            return Lease()

        async def unload_if_idle_unpinned(self, model_id):
            self.unloaded.append(model_id)
            return True

    active = 0
    max_active = 0

    class FakeEngine:
        async def chat(self, messages, **kwargs):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.01)
                url = messages[0]["content"][0]["image_url"]["url"]
                return types.SimpleNamespace(text=f"markdown for {url[-1]}")
            finally:
                active -= 1

    settings = GlobalSettings()
    settings.scheduler.max_concurrent_requests = 2
    pool = FakePool()

    monkeypatch.setattr(
        "omlx.api.markitdown_pdf_fallback.render_pdf_pages_to_image_data_uris",
        lambda file: ["page1", "page2", "page3"],
    )

    markdown = asyncio.run(
        convert_pdf_with_ocr_engine(
            MarkItDownFile(
                filename="scan.pdf",
                mime_type="application/pdf",
                data=b"%PDF",
            ),
            engine_model_id="OCR-Model",
            engine_pool=pool,
            settings_manager=None,
            global_settings=settings,
            get_sampling_params=lambda *_args: (
                0.0,
                1.0,
                0,
                1.0,
                0.0,
                0.0,
                0.0,
                4096,
                0.0,
                0.1,
            ),
        )
    )

    assert "### Page 1\n\nmarkdown for 1" in markdown
    assert "### Page 2\n\nmarkdown for 2" in markdown
    assert "### Page 3\n\nmarkdown for 3" in markdown
    assert max_active == 2
    assert pool.unloaded == ["OCR-Model"]


def test_ocr_pdf_engine_streams_ready_prefix_in_page_order(monkeypatch):
    class FakePool:
        def __init__(self):
            self.engine = FakeEngine()

        def resolve_model_id(self, model_id, settings_manager):
            return model_id

        def get_entry(self, model_id):
            return types.SimpleNamespace(
                config_model_type="dots_ocr",
                engine_type="vlm",
            )

        def acquire(self, model_id):
            pool = self

            class Lease:
                async def __aenter__(self):
                    return pool.engine

                async def __aexit__(self, exc_type, exc, tb):
                    return None

            return Lease()

        async def unload_if_idle_unpinned(self, model_id):
            return True

    class FakeEngine:
        async def chat(self, messages, **kwargs):
            url = messages[0]["content"][0]["image_url"]["url"]
            delay_by_page = {"page1": 0.03, "page2": 0.0, "page3": 0.01}
            await asyncio.sleep(delay_by_page[url])
            return types.SimpleNamespace(text=f"markdown for {url[-1]}")

    settings = GlobalSettings()
    settings.scheduler.max_concurrent_requests = 3
    monkeypatch.setattr(
        "omlx.api.markitdown_pdf_fallback.render_pdf_pages_to_image_data_uris",
        lambda file: ["page1", "page2", "page3"],
    )

    async def collect_chunks():
        chunks = []
        async for chunk in stream_pdf_with_ocr_engine(
            MarkItDownFile(
                filename="scan.pdf",
                mime_type="application/pdf",
                data=b"%PDF",
            ),
            engine_model_id="OCR-Model",
            engine_pool=FakePool(),
            settings_manager=None,
            global_settings=settings,
            get_sampling_params=lambda *_args: (
                0.0,
                1.0,
                0,
                1.0,
                0.0,
                0.0,
                0.0,
                4096,
                0.0,
                0.1,
            ),
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect_chunks())

    assert [chunk.split("\n", 1)[0] for chunk in chunks] == [
        "### Page 1",
        "### Page 2",
        "### Page 3",
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_missing_ocr_model_falls_back_to_markitdown(monkeypatch, stream, empty):
    class FakePool:
        def resolve_model_id(self, model_id, settings_manager):
            return model_id

        def get_entry(self, model_id):
            return None

    calls = []

    def fake_convert(file):
        calls.append(file.filename)
        return "" if empty else "Extracted PDF text"

    monkeypatch.setattr(
        "omlx.api.markitdown._convert_file_with_markitdown", fake_convert
    )
    settings = GlobalSettings()
    settings.integrations.markitdown_pdf_processing_engine = "GLM-OCR-bf16"
    file = MarkItDownFile("paper.pdf", "application/pdf", b"pdf")

    async def convert():
        kwargs = dict(global_settings=settings, engine_pool=FakePool())
        if stream:
            return "".join(
                [
                    chunk
                    async for chunk in stream_attachment_to_markdown_async(
                        file, **kwargs
                    )
                ]
            )
        return await convert_attachment_to_markdown_async(file, **kwargs)

    if empty:
        with pytest.raises(MarkItDownRequestError, match="Select an OCR"):
            asyncio.run(convert())
    else:
        assert "Extracted PDF text" in asyncio.run(convert())
    assert calls == ["paper.pdf"]
    assert settings.integrations.markitdown_pdf_processing_engine == "GLM-OCR-bf16"


@pytest.mark.parametrize("stream", [False, True])
def test_ocr_runtime_error_does_not_fall_back(monkeypatch, stream):
    class FakePool:
        def resolve_model_id(self, model_id, settings_manager):
            return model_id

        def get_entry(self, model_id):
            return types.SimpleNamespace(config_model_type="glm_ocr", engine_type="vlm")

        def acquire(self, model_id):
            raise RuntimeError("OCR loading failed")

    def unexpected_fallback(file):
        pytest.fail("An available OCR model must not fall back to MarkItDown")

    monkeypatch.setattr(
        "omlx.api.markitdown._convert_file_with_markitdown", unexpected_fallback
    )
    monkeypatch.setattr(
        "omlx.api.markitdown_pdf_fallback.render_pdf_pages_to_image_data_uris",
        lambda file: ["data:image/png;base64,test"],
    )
    settings = GlobalSettings()
    settings.integrations.markitdown_pdf_processing_engine = "GLM-OCR-bf16"
    file = MarkItDownFile("paper.pdf", "application/pdf", b"pdf")

    async def convert():
        kwargs = dict(
            global_settings=settings,
            engine_pool=FakePool(),
            get_sampling_params=lambda *_: (0, 1, 0, 1, 0, 0, 0, 128, 0, 0),
        )
        if stream:
            return [
                chunk
                async for chunk in stream_attachment_to_markdown_async(file, **kwargs)
            ]
        return await convert_attachment_to_markdown_async(file, **kwargs)

    with pytest.raises(RuntimeError, match="OCR loading failed"):
        asyncio.run(convert())


def test_ocr_pdf_engine_rejects_non_ocr_config_model_type():
    class FakePool:
        def resolve_model_id(self, model_id, settings_manager):
            return model_id

        def get_entry(self, model_id):
            return types.SimpleNamespace(
                config_model_type="qwen3_vl",
                engine_type="vlm",
            )

    with pytest.raises(MarkItDownRequestError, match="OCR"):
        resolve_pdf_ocr_model(
            "plain-model",
            engine_pool=FakePool(),
            settings_manager=None,
        )


def test_ocr_pdf_engine_ignores_model_id_ocr_without_ocr_config_model_type():
    class FakePool:
        def resolve_model_id(self, model_id, settings_manager):
            return model_id

        def get_entry(self, model_id):
            return types.SimpleNamespace(
                model_id="Invoice-OCR",
                source_repo_id=None,
                config_model_type="qwen2_vl",
                engine_type="vlm",
            )

    with pytest.raises(MarkItDownRequestError, match="config model_type"):
        resolve_pdf_ocr_model(
            "Invoice-OCR",
            engine_pool=FakePool(),
            settings_manager=None,
        )


def test_async_preprocess_uses_ocr_pdf_processing_engine(monkeypatch):
    class FakePool:
        def resolve_model_id(self, model_id, settings_manager):
            return model_id

        def get_entry(self, model_id):
            return types.SimpleNamespace(
                config_model_type="dots_ocr",
                engine_type="vlm",
            )

        def acquire(self, model_id):
            class Lease:
                async def __aenter__(self):
                    return types.SimpleNamespace(
                        chat=lambda **kwargs: None,
                    )

                async def __aexit__(self, exc_type, exc, tb):
                    return None

            return Lease()

    async def fake_convert(file, **kwargs):
        assert file.filename == "paper.pdf"
        assert kwargs["engine_model_id"] == "OCR-Model"
        return "OCR markdown"

    settings = GlobalSettings()
    settings.integrations.markitdown_pdf_processing_engine = "OCR-Model"
    monkeypatch.setattr(
        "omlx.api.markitdown_pdf_fallback.convert_pdf_with_ocr_engine",
        fake_convert,
    )

    processed = asyncio.run(
        preprocess_markitdown_file_parts_async(
            [Message(role="user", content=[_file_part("paper.pdf")])],
            global_settings=settings,
            engine_pool=FakePool(),
            settings_manager=None,
            get_sampling_params=lambda *_args: None,
        )
    )

    parts = processed[0].content
    assert isinstance(parts, list)
    assert "OCR markdown" in (parts[0].text or "")


def test_unload_if_idle_unpinned_skips_pinned_and_unloads_idle(monkeypatch):
    class FakeEngine:
        def has_active_requests(self):
            return False

    pool = EnginePool()
    pool._entries["OCR-Model"] = EngineEntry(
        model_id="OCR-Model",
        model_path="/models/OCR-Model",
        model_type="vlm",
        engine_type="vlm",
        estimated_size=1,
        config_model_type="dots_ocr",
        is_pinned=True,
        engine=FakeEngine(),
    )

    unloaded = []

    async def fake_unload(model_id):
        unloaded.append(model_id)

    monkeypatch.setattr(pool, "_unload_engine", fake_unload)

    assert asyncio.run(pool.unload_if_idle_unpinned("OCR-Model")) is False
    assert unloaded == []

    pool._entries["OCR-Model"].is_pinned = False
    assert asyncio.run(pool.unload_if_idle_unpinned("OCR-Model")) is True
    assert unloaded == ["OCR-Model"]


@pytest.mark.parametrize(
    ("filename", "payload", "expected_lang"),
    [
        ("server.py", b"def ping():\n    return 'ok'\n", "python"),
        ("app.ts", b"export const version: number = 1;\n", "typescript"),
        ("config.json", b'{"host": "127.0.0.1", "port": 8000}\n', "json"),
        ("config.yaml", b"server:\n  port: 8000\n", "yaml"),
        ("metrics.csv", b"ts,latency_ms\n1,12.4\n", "csv"),
        ("server.log", b"2026-12-11 INFO started\n", "log"),
        ("Dockerfile", b"FROM python:3.12-slim\nRUN echo ok\n", "dockerfile"),
        ("Makefile", b"all:\n\techo build\n", "makefile"),
    ],
)
def test_utf8_code_config_data_and_extensionless_files_are_fenced_markdown(
    filename, payload, expected_lang
):
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()

    part = _file_part(
        filename=filename,
        data=_data_uri(payload, mime_type="application/octet-stream"),
        mime_type="application/octet-stream",
    )
    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": MARKITDOWN_MODEL_ID,
                "messages": [{"role": "user", "content": [part]}],
            },
        )

    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert f"## Attached file: {filename}" in content
    assert f"```{expected_lang}\n" in content
    assert payload.decode("utf-8").strip("\r\n") in content
    assert content.rstrip().endswith("```")


def test_fenced_text_attachment_uses_longer_fence_when_content_has_backticks():
    payload = b'const snippet = "```js\\nconsole.log(1)\\n```";\n'
    parsed = parse_file_part(
        _file_part(
            filename="example.js",
            data=_data_uri(payload, mime_type="application/octet-stream"),
            mime_type="application/octet-stream",
        ),
        max_file_size_mb=25,
    )
    rendered = decode_plain_text_attachment(parsed)
    assert rendered.startswith("````javascript\n")
    assert rendered.endswith("\n````")
    assert "```js" in rendered


@pytest.mark.parametrize(
    ("filename", "payload", "expected_error"),
    [
        ("binary.bin", b"\x7fELF\x02\x01\x01\x00\x00", "NUL"),
        ("bad_utf8.py", b"\xff\xfe\xfd\xfc", "UTF-8"),
        ("control.dat", bytes(range(1, 20)) * 4, "control"),
        ("workbook.xls", b"col1,col2\n1,2\n", "Spreadsheet"),
        ("workbook.xlsx", b"col1,col2\n1,2\n", "Spreadsheet"),
    ],
)
def test_binary_and_spreadsheet_attachments_return_400(
    filename, payload, expected_error
):
    state = ServerState()
    state.engine_pool = _EmptyPool()
    state.global_settings = _settings_with_markitdown_model()

    part = _file_part(
        filename=filename,
        data=_data_uri(payload, mime_type="application/octet-stream"),
        mime_type="application/octet-stream",
    )
    with patch("omlx.server._server_state", state):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": MARKITDOWN_MODEL_ID,
                "messages": [{"role": "user", "content": [part]}],
            },
        )

    assert response.status_code == 400
    assert expected_error.lower() in response.json()["error"]["message"].lower()


def test_utf8_sniffer_helpers_handle_bom_and_binary():
    assert (
        validate_utf8_text_bytes(b"\xef\xbb\xbfprint('hello')\n") == "print('hello')\n"
    )
    with pytest.raises(MarkItDownRequestError):
        validate_utf8_text_bytes(b"abc\x00def")
    with pytest.raises(MarkItDownRequestError):
        validate_utf8_text_bytes(b"\x80\x81\x82")


def test_admin_settings_exposes_markitdown_attachment_capabilities():
    settings = GlobalSettings()
    settings.integrations.markitdown_max_file_size_mb = 40
    settings.integrations.markitdown_max_files_per_request = 8
    caps = markitdown_attachment_capabilities(settings)
    assert caps == {
        "document_extensions": [".docx", ".pdf", ".pptx"],
        "blocked_extensions": [".xls", ".xlsx"],
        "max_file_size_mb": 40,
        "max_files_per_request": 8,
    }


def test_preprocess_text_only_messages_skips_thread_dispatch(monkeypatch):
    async def fail_to_thread(*args, **kwargs):
        raise AssertionError(
            "text-only messages should not dispatch to a worker thread"
        )

    monkeypatch.setattr("omlx.api.markitdown.asyncio.to_thread", fail_to_thread)

    plain_messages = [Message(role="user", content="hello world")]
    list_messages = [
        Message(role="user", content=[{"type": "text", "text": "hello world"}])
    ]

    assert asyncio.run(preprocess_markitdown_file_parts_async(plain_messages)) == (
        plain_messages
    )
    assert asyncio.run(preprocess_markitdown_file_parts_async(list_messages)) == (
        list_messages
    )


def test_preprocess_and_stream_offload_parse_off_event_loop(monkeypatch):
    real_parse = parse_file_part
    parse_threads: list[int] = []

    def slow_parse(part: dict, *, max_file_size_mb: int):
        parse_threads.append(threading.get_ident())
        time.sleep(0.06)
        return real_parse(part, max_file_size_mb=max_file_size_mb)

    monkeypatch.setattr("omlx.api.markitdown.parse_file_part", slow_parse)

    txt_part = _file_part(
        filename="notes.txt",
        data=_data_uri(b"hello from attachment", mime_type="text/plain"),
        mime_type="text/plain",
    )
    messages = [Message(role="user", content=[txt_part])]

    async def run_with_heartbeat(coro):
        loop_thread = threading.get_ident()
        ticks = 0
        done = False

        async def heartbeat():
            nonlocal ticks
            while not done:
                ticks += 1
                await asyncio.sleep(0.005)

        hb_task = asyncio.create_task(heartbeat())
        try:
            result = await coro
        finally:
            done = True
            await hb_task
        return loop_thread, ticks, result

    loop_tid, preprocess_ticks, processed = asyncio.run(
        run_with_heartbeat(preprocess_markitdown_file_parts_async(messages))
    )
    assert parse_threads[-1] != loop_tid
    assert preprocess_ticks >= 2
    assert isinstance(processed[0].content, list)
    assert "hello from attachment" in (processed[0].content[0].text or "")

    async def collect_stream():
        chunks = []
        async for chunk in stream_messages_to_markdown_async(messages):
            chunks.append(chunk)
        return "".join(chunks)

    loop_tid_stream, stream_ticks, streamed = asyncio.run(
        run_with_heartbeat(collect_stream())
    )
    assert parse_threads[-1] != loop_tid_stream
    assert stream_ticks >= 2
    assert "hello from attachment" in streamed


def test_preprocess_converts_multiple_attachments_concurrently_with_bounded_order(
    monkeypatch,
):
    in_flight = 0
    peak_in_flight = 0
    delays = {
        "doc_0.pdf": 0.08,
        "doc_1.pdf": 0.07,
        "doc_2.pdf": 0.06,
        "doc_3.pdf": 0.04,
        "doc_4.pdf": 0.02,
    }

    async def fake_convert_async(file: MarkItDownFile, **kwargs) -> str:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            await asyncio.sleep(delays[file.filename])
            return f"body-{file.filename}"
        finally:
            in_flight -= 1

    monkeypatch.setattr(
        "omlx.api.markitdown.convert_attachment_to_markdown_async",
        fake_convert_async,
    )

    messages = [
        Message(
            role="user",
            content=[
                {"type": "text", "text": "first turn"},
                _file_part("doc_0.pdf"),
                _file_part("doc_1.pdf"),
                _file_part("doc_2.pdf"),
            ],
        ),
        Message(role="assistant", content="noted"),
        Message(
            role="user",
            content=[
                _file_part("doc_3.pdf"),
                _file_part("doc_4.pdf"),
            ],
        ),
    ]

    processed = asyncio.run(preprocess_markitdown_file_parts_async(messages))

    assert 1 < peak_in_flight <= MARKITDOWN_MAX_CONCURRENT_CONVERSIONS
    assert [part.text for part in processed[0].content] == [
        "first turn",
        "## Attached file: doc_0.pdf\n\nbody-doc_0.pdf",
        "## Attached file: doc_1.pdf\n\nbody-doc_1.pdf",
        "## Attached file: doc_2.pdf\n\nbody-doc_2.pdf",
    ]
    assert processed[1].content == "noted"
    assert [part.text for part in processed[2].content] == [
        "## Attached file: doc_3.pdf\n\nbody-doc_3.pdf",
        "## Attached file: doc_4.pdf\n\nbody-doc_4.pdf",
    ]


def test_preprocess_concurrent_conversion_propagates_request_error(monkeypatch):
    async def fake_convert_async(file: MarkItDownFile, **kwargs) -> str:
        await asyncio.sleep(0.01)
        if file.filename == "bad.pdf":
            raise MarkItDownRequestError("corrupt pdf", status_code=400)
        return f"ok-{file.filename}"

    monkeypatch.setattr(
        "omlx.api.markitdown.convert_attachment_to_markdown_async",
        fake_convert_async,
    )

    messages = [
        Message(
            role="user",
            content=[
                _file_part("good1.pdf"),
                _file_part("bad.pdf"),
                _file_part("good2.pdf"),
            ],
        )
    ]

    with pytest.raises(MarkItDownRequestError, match="corrupt pdf") as exc_info:
        asyncio.run(preprocess_markitdown_file_parts_async(messages))

    assert exc_info.value.status_code == 400


def test_thread_local_converters_allow_parallel_document_and_html_conversion(
    monkeypatch,
):
    @dataclass(frozen=True)
    class FakeStreamInfo:
        extension: str | None = None
        mimetype: str | None = None
        filename: str | None = None
        url: str | None = None

    class FakeResult:
        def __init__(self, markdown: str):
            self.markdown = markdown

    barrier = threading.Barrier(2, timeout=2.0)
    calls_lock = threading.Lock()
    converter_ids_by_thread: dict[int, list[int]] = {}
    instances_created = 0

    class FakeMarkItDown:
        def __init__(self, enable_plugins: bool = False):
            nonlocal instances_created
            assert enable_plugins is False
            with calls_lock:
                instances_created += 1

        def convert_stream(self, stream, stream_info=None):
            tid = threading.get_ident()
            with calls_lock:
                converter_ids_by_thread.setdefault(tid, []).append(id(self))
            if stream_info and stream_info.filename != "reuse.pdf":
                barrier.wait()
            if stream_info and stream_info.extension == ".html":
                return FakeResult("HTML body")
            return FakeResult("PDF body")

    fake_markitdown = types.ModuleType("markitdown")
    fake_markitdown.MarkItDown = FakeMarkItDown
    fake_markitdown.StreamInfo = FakeStreamInfo
    monkeypatch.setitem(sys.modules, "markitdown", fake_markitdown)
    monkeypatch.setattr("omlx.api.markitdown._converter", None)
    monkeypatch.setattr("omlx.api.markitdown._converter_local", threading.local())

    pdf_file = MarkItDownFile(
        filename="parallel.pdf",
        mime_type="application/pdf",
        data=b"%PDF-1.4",
    )
    reuse_pdf_file = MarkItDownFile(
        filename="reuse.pdf",
        mime_type="application/pdf",
        data=b"%PDF-1.4",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        doc_future = pool.submit(convert_file_to_markdown, pdf_file)
        html_future = pool.submit(
            convert_html_to_markdown, b"<html>hello</html>", "https://example.com"
        )
        assert doc_future.result(timeout=3.0) == "PDF body"
        assert html_future.result(timeout=3.0) == "HTML body"

        # A subsequent call on a pooled worker thread reuses its thread-local converter.
        reuse_future = pool.submit(convert_file_to_markdown, reuse_pdf_file)
        assert reuse_future.result(timeout=3.0) == "PDF body"

    assert instances_created == 2
    assert len(converter_ids_by_thread) == 2
    distinct_converters = {ids[0] for ids in converter_ids_by_thread.values()}
    assert len(distinct_converters) == 2
    assert any(
        len(ids) == 2 and len(set(ids)) == 1 for ids in converter_ids_by_thread.values()
    )
