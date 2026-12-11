# SPDX-License-Identifier: Apache-2.0
"""MarkItDown integration helpers."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .openai_models import ContentPart, Message

logger = logging.getLogger(__name__)
NOISY_PDF_LOGGERS = (
    "pdfminer",
    "pdfminer.cmapdb",
    "pdfminer.converter",
    "pdfminer.layout",
    "pdfminer.pdfdocument",
    "pdfminer.pdfinterp",
    "pdfminer.pdfpage",
    "pdfminer.pdfparser",
    "pdfminer.psparser",
)

MARKITDOWN_MODEL_ID = "MarkItDown"
MARKITDOWN_MODEL_ALIASES = {"markitdown"}
MARKITDOWN_SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx"}
PLAIN_TEXT_SUPPORTED_EXTENSIONS = {".txt", ".md"}
SUPPORTED_ATTACHMENT_EXTENSIONS = (
    MARKITDOWN_SUPPORTED_EXTENSIONS | PLAIN_TEXT_SUPPORTED_EXTENSIONS
)
MARKITDOWN_UNSUPPORTED_SPREADSHEET_EXTENSIONS = {".xls", ".xlsx"}
DOCX_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
PPTX_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.presentationml.presentation"
)
MARKITDOWN_SUPPORTED_MIME_TYPES = {
    "application/pdf",
    DOCX_MIME_TYPE,
    PPTX_MIME_TYPE,
}
PLAIN_TEXT_SUPPORTED_MIME_TYPES = {"text/plain", "text/markdown", "text/x-markdown"}
SUPPORTED_ATTACHMENT_MIME_TYPES = (
    MARKITDOWN_SUPPORTED_MIME_TYPES | PLAIN_TEXT_SUPPORTED_MIME_TYPES
)
MARKITDOWN_SPREADSHEET_MIME_TYPES = {
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}
MARKITDOWN_EMPTY_PDF_MESSAGE = (
    "No extractable text found. This PDF appears to be scanned or image-only. "
    "Select an OCR PDF processing engine for scanned or image-only PDFs."
)
MARKITDOWN_EMPTY_MESSAGE = "No extractable text found in the attached document."
PDF_PROCESSING_MARKITDOWN = "markitdown"
DEFAULT_PDF_PROCESSING_ENGINE = PDF_PROCESSING_MARKITDOWN
UTF8_MAX_CONTROL_BYTE_RATIO = 0.05
_DISALLOWED_CONTROL_BYTES = bytes(
    b for b in range(0x20) if b not in (0x09, 0x0A, 0x0B, 0x0C, 0x0D)
) + bytes([0x7F])
_BACKTICK_RUN_RE = re.compile(r"`+")
_FILENAME_LANGUAGE_MAP = {
    "dockerfile": "dockerfile",
    "containerfile": "dockerfile",
    "makefile": "makefile",
    "gnumakefile": "makefile",
    "justfile": "makefile",
    "gemfile": "ruby",
    "rakefile": "ruby",
    "podfile": "ruby",
    "fastfile": "ruby",
    "vagrantfile": "ruby",
    "jenkinsfile": "groovy",
    "brewfile": "ruby",
    ".bashrc": "bash",
    ".zshrc": "bash",
    ".bash_profile": "bash",
    ".profile": "sh",
    ".env": "dotenv",
}
_EXTENSION_LANGUAGE_MAP = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "jsx",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".json": "json",
    ".jsonl": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".csv": "csv",
    ".tsv": "tsv",
    ".log": "log",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".fish": "fish",
    ".rs": "rust",
    ".go": "go",
    ".rb": "ruby",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".cs": "csharp",
    ".php": "php",
    ".sql": "sql",
    ".html": "html",
    ".htm": "html",
    ".xml": "xml",
    ".svg": "xml",
    ".css": "css",
    ".scss": "scss",
    ".sass": "sass",
    ".less": "less",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".conf": "ini",
    ".env": "dotenv",
    ".diff": "diff",
    ".patch": "diff",
    ".proto": "protobuf",
    ".graphql": "graphql",
    ".gql": "graphql",
    ".tf": "hcl",
    ".hcl": "hcl",
    ".lua": "lua",
    ".zig": "zig",
    ".pl": "perl",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hs": "haskell",
    ".ml": "ocaml",
    ".scala": "scala",
    ".dart": "dart",
    ".vue": "vue",
    ".svelte": "svelte",
    ".ps1": "powershell",
    ".bat": "batch",
    ".cmd": "batch",
    ".r": "r",
    ".m": "objectivec",
    ".mm": "objectivec",
    ".cmake": "cmake",
    ".nix": "nix",
    ".prisma": "prisma",
    ".dockerfile": "dockerfile",
}

_converter_lock = threading.Lock()
_converter: Any | None = None


@dataclass(frozen=True)
class MarkItDownFile:
    filename: str
    mime_type: str
    data: bytes
    decoded_text: str | None = None

    @property
    def extension(self) -> str:
        return Path(self.filename).suffix.lower()


class MarkItDownRequestError(ValueError):
    """Client-side request error for document conversion."""

    def __init__(self, detail: str, *, status_code: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def is_markitdown_model(model: str | None) -> bool:
    normalized = (model or "").strip()
    return normalized == MARKITDOWN_MODEL_ID or normalized in MARKITDOWN_MODEL_ALIASES


def markitdown_enabled(global_settings: Any | None) -> bool:
    if global_settings is None:
        return True
    integrations = getattr(global_settings, "integrations", None)
    if integrations is None:
        return True
    return bool(getattr(integrations, "markitdown_enabled", True))


def markitdown_model_visible(global_settings: Any | None) -> bool:
    if not markitdown_enabled(global_settings):
        return False
    integrations = getattr(global_settings, "integrations", None)
    if integrations is None:
        return False
    return bool(getattr(integrations, "markitdown_expose_model", False))


def markitdown_limits(global_settings: Any | None) -> tuple[int, int]:
    integrations = getattr(global_settings, "integrations", None)
    max_mb = getattr(integrations, "markitdown_max_file_size_mb", 25)
    max_files = getattr(integrations, "markitdown_max_files_per_request", 5)
    return int(max_mb or 25), int(max_files or 5)


def markitdown_attachment_capabilities(
    global_settings: Any | None = None,
) -> dict[str, Any]:
    """Return server-driven attachment capability metadata for Web Chat."""
    max_file_size_mb, max_files_per_request = markitdown_limits(global_settings)
    return {
        "document_extensions": sorted(MARKITDOWN_SUPPORTED_EXTENSIONS),
        "blocked_extensions": sorted(MARKITDOWN_UNSUPPORTED_SPREADSHEET_EXTENSIONS),
        "utf8_text_sniffing": True,
        "max_file_size_mb": max_file_size_mb,
        "max_files_per_request": max_files_per_request,
    }


def validate_utf8_text_bytes(data: bytes, *, filename: str = "") -> str:
    """Validate and decode UTF-8 text bytes in a single O(N) pass."""
    suffix = f": {filename}" if filename else ""
    if b"\x00" in data:
        raise MarkItDownRequestError(
            f"Binary attachment is not supported (contains NUL bytes){suffix}",
            status_code=400,
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MarkItDownRequestError(
            f"Attachment is not valid UTF-8 text{suffix}",
            status_code=400,
        ) from exc

    if data:
        control_bytes = len(data) - len(data.translate(None, _DISALLOWED_CONTROL_BYTES))
        if control_bytes / len(data) > UTF8_MAX_CONTROL_BYTE_RATIO:
            raise MarkItDownRequestError(
                "Binary attachment is not supported "
                f"(excessive non-printable control bytes){suffix}",
                status_code=400,
            )
    return text


def is_utf8_text_bytes(data: bytes) -> bool:
    """Return True if bytes represent valid UTF-8 text without binary markers."""
    try:
        validate_utf8_text_bytes(data)
    except MarkItDownRequestError:
        return False
    return True


def quiet_pdf_parser_loggers() -> None:
    for logger_name in NOISY_PDF_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def markitdown_pdf_processing_engine(global_settings: Any | None) -> str:
    integrations = getattr(global_settings, "integrations", None)
    value = getattr(
        integrations,
        "markitdown_pdf_processing_engine",
        DEFAULT_PDF_PROCESSING_ENGINE,
    )
    return normalize_pdf_processing_engine(value)


def normalize_pdf_processing_engine(value: Any) -> str:
    engine = str(value or DEFAULT_PDF_PROCESSING_ENGINE).strip()
    if not engine:
        return DEFAULT_PDF_PROCESSING_ENGINE

    if engine.lower() == PDF_PROCESSING_MARKITDOWN:
        return PDF_PROCESSING_MARKITDOWN
    return engine


def request_has_file_parts(messages: list[Message]) -> bool:
    return any(_iter_file_part_dicts(msg.content) for msg in messages)


async def convert_messages_to_markdown_async(
    messages: list[Message],
    *,
    global_settings: Any | None = None,
    engine_pool: Any | None = None,
    settings_manager: Any | None = None,
    get_sampling_params: Any | None = None,
    latest_user_only: bool = False,
) -> str:
    """Render request messages into Markdown, converting file parts asynchronously."""
    if latest_user_only:
        messages = _latest_user_turn(messages)

    converted_messages = await preprocess_markitdown_file_parts_async(
        messages,
        global_settings=global_settings,
        engine_pool=engine_pool,
        settings_manager=settings_manager,
        get_sampling_params=get_sampling_params,
        fail_when_disabled=True,
    )
    sections: list[str] = []
    for msg in converted_messages:
        text = _content_text(msg.content).strip()
        if text:
            sections.append(text)
    return "\n\n".join(sections).strip()


async def stream_messages_to_markdown_async(
    messages: list[Message],
    *,
    global_settings: Any | None = None,
    engine_pool: Any | None = None,
    settings_manager: Any | None = None,
    get_sampling_params: Any | None = None,
    latest_user_only: bool = False,
):
    """Stream request messages into Markdown chunks, preserving OCR PDF page order."""
    if latest_user_only:
        messages = _latest_user_turn(messages)

    if request_has_file_parts(messages) and not markitdown_enabled(global_settings):
        raise MarkItDownRequestError(
            "MarkItDown integration is disabled.",
            status_code=400,
        )

    max_file_size_mb, max_files = markitdown_limits(global_settings)
    files_seen = 0
    emitted = False

    async def emit_chunk_stream(chunks):
        nonlocal emitted
        started = False
        async for chunk in chunks:
            if not chunk:
                continue
            if not started:
                if emitted:
                    yield "\n\n"
                emitted = True
                started = True
            yield chunk

    for msg in messages:
        content = msg.content
        if isinstance(content, str):
            async for chunk in emit_chunk_stream(_single_chunk(content.strip())):
                yield chunk
            continue
        if not isinstance(content, list):
            async for chunk in emit_chunk_stream(_single_chunk(str(content))):
                yield chunk
            continue

        for part in content:
            part_dict = _part_to_dict(part)
            if part_dict.get("type") in {"text", "input_text"}:
                async for chunk in emit_chunk_stream(
                    _single_chunk(str(part_dict.get("text") or "").strip())
                ):
                    yield chunk
                continue

            if part_dict.get("type") != "file":
                continue

            files_seen += 1
            if files_seen > max_files:
                raise MarkItDownRequestError(
                    f"Too many attached files. Maximum is {max_files} per request.",
                    status_code=400,
                )

            parsed = parse_file_part(part_dict, max_file_size_mb=max_file_size_mb)
            async for chunk in emit_chunk_stream(
                stream_attachment_to_markdown_async(
                    parsed,
                    global_settings=global_settings,
                    engine_pool=engine_pool,
                    settings_manager=settings_manager,
                    get_sampling_params=get_sampling_params,
                )
            ):
                yield chunk


async def _single_chunk(text: str):
    if text:
        yield text


def _latest_user_turn(messages: list[Message]) -> list[Message]:
    for msg in reversed(messages):
        if msg.role == "user":
            return [msg]
    return messages[-1:] if messages else []


def _plan_markitdown_file_parts(
    messages: list[Message],
    *,
    global_settings: Any | None,
    fail_when_disabled: bool,
    allow_missing_historical_files: bool,
) -> tuple[list[Message], list[tuple[int, int, MarkItDownFile]], bool]:
    """Validate and collect file parts that require Markdown conversion."""
    if not request_has_file_parts(messages):
        return messages, [], False

    if not markitdown_enabled(global_settings):
        if fail_when_disabled:
            raise MarkItDownRequestError(
                "MarkItDown integration is disabled.",
                status_code=400,
            )
        return messages, [], False

    max_file_size_mb, max_files = markitdown_limits(global_settings)
    files_seen = 0
    latest_user_index = _latest_user_index(messages)
    staged: list[Any] = []
    pending: list[tuple[int, int, MarkItDownFile]] = []

    for msg_index, msg in enumerate(messages):
        content = msg.content
        if not isinstance(content, list):
            staged.append((msg, None, False))
            continue

        new_parts: list[ContentPart] = []
        changed = False
        for part in content:
            part_dict = _part_to_dict(part)
            if part_dict.get("type") != "file":
                new_parts.append(ContentPart.model_validate(part_dict))
                continue

            if allow_missing_historical_files and _is_missing_historical_file_part(
                part_dict,
                msg=msg,
                msg_index=msg_index,
                latest_user_index=latest_user_index,
            ):
                new_parts.append(
                    ContentPart(
                        type="text",
                        text=_format_missing_attachment(part_dict),
                    )
                )
                changed = True
                continue

            files_seen += 1
            if files_seen > max_files:
                raise MarkItDownRequestError(
                    f"Too many attached files. Maximum is {max_files} per request.",
                    status_code=400,
                )

            parsed = parse_file_part(part_dict, max_file_size_mb=max_file_size_mb)
            pending.append((msg_index, len(new_parts), parsed))
            new_parts.append(ContentPart(type="text", text=""))
            changed = True

        staged.append((msg, new_parts, changed))

    return staged, pending, True


def _apply_markitdown_conversions(
    staged: list[Any],
    conversions: list[tuple[int, int, str, str]],
) -> list[Message]:
    for msg_index, part_index, filename, markdown in conversions:
        _, new_parts, _ = staged[msg_index]
        new_parts[part_index] = ContentPart(
            type="text",
            text=_format_attachment_markdown(filename, markdown),
        )
    return [
        msg.model_copy(update={"content": new_parts}) if changed else msg
        for msg, new_parts, changed in staged
    ]


def preprocess_markitdown_file_parts(
    messages: list[Message],
    *,
    global_settings: Any | None = None,
    fail_when_disabled: bool = True,
    allow_missing_historical_files: bool = False,
) -> list[Message]:
    """Replace file content parts with Markdown text parts."""
    staged, pending, should_run = _plan_markitdown_file_parts(
        messages,
        global_settings=global_settings,
        fail_when_disabled=fail_when_disabled,
        allow_missing_historical_files=allow_missing_historical_files,
    )
    if not should_run:
        return staged
    conversions = [
        (
            msg_index,
            part_index,
            parsed.filename,
            convert_attachment_to_markdown(parsed, global_settings=global_settings),
        )
        for msg_index, part_index, parsed in pending
    ]
    return _apply_markitdown_conversions(staged, conversions)


async def preprocess_markitdown_file_parts_async(
    messages: list[Message],
    *,
    global_settings: Any | None = None,
    engine_pool: Any | None = None,
    settings_manager: Any | None = None,
    get_sampling_params: Any | None = None,
    fail_when_disabled: bool = True,
    allow_missing_historical_files: bool = False,
) -> list[Message]:
    """Replace file content parts with Markdown text parts asynchronously."""
    staged, pending, should_run = _plan_markitdown_file_parts(
        messages,
        global_settings=global_settings,
        fail_when_disabled=fail_when_disabled,
        allow_missing_historical_files=allow_missing_historical_files,
    )
    if not should_run:
        return staged
    conversions = []
    for msg_index, part_index, parsed in pending:
        markdown = await convert_attachment_to_markdown_async(
            parsed,
            global_settings=global_settings,
            engine_pool=engine_pool,
            settings_manager=settings_manager,
            get_sampling_params=get_sampling_params,
        )
        conversions.append((msg_index, part_index, parsed.filename, markdown))
    return _apply_markitdown_conversions(staged, conversions)


def parse_file_part(part: dict[str, Any], *, max_file_size_mb: int) -> MarkItDownFile:
    file_obj = part.get("file")
    if not isinstance(file_obj, dict):
        raise MarkItDownRequestError("File content part must include a file object.")

    data_value = file_obj.get("file_data") or file_obj.get("data")
    if not data_value and file_obj.get("file_id"):
        raise MarkItDownRequestError(
            "File content part file_id is not supported. "
            "Send base64 content in file.file_data instead.",
            status_code=400,
        )
    if not isinstance(data_value, str) or not data_value.strip():
        raise MarkItDownRequestError(
            "File content part requires file.file_data.",
            status_code=400,
        )

    data_uri_mime_type = _mime_type_from_data_uri(data_value)
    mime_type = (
        str(file_obj.get("mime_type") or data_uri_mime_type or "").strip().lower()
    )

    filename = str(file_obj.get("filename") or "").strip()
    if not filename:
        extension = _extension_for_mime_type(mime_type)
        if not extension:
            raise MarkItDownRequestError(
                "File content part requires file.filename.",
                status_code=400,
            )
        filename = f"attachment{extension}"

    extension = Path(filename).suffix.lower()
    _validate_supported_file(filename, mime_type)

    data = _decode_data(data_value)
    max_bytes = max_file_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise MarkItDownRequestError(
            f"Attached file exceeds the {max_file_size_mb}MB limit: {filename}",
            status_code=400,
        )

    if extension in MARKITDOWN_SUPPORTED_EXTENSIONS:
        # Browser MIME types come from OS file associations, so the extension decides.
        if mime_type not in MARKITDOWN_SUPPORTED_MIME_TYPES:
            mime_type = _mime_type_for_extension(extension)
        return MarkItDownFile(filename=filename, mime_type=mime_type, data=data)

    decoded_text = validate_utf8_text_bytes(data, filename=filename)
    if extension in PLAIN_TEXT_SUPPORTED_EXTENSIONS:
        if mime_type not in PLAIN_TEXT_SUPPORTED_MIME_TYPES:
            mime_type = _mime_type_for_extension(extension)
    elif not mime_type or mime_type == "application/octet-stream":
        mime_type = "text/plain"

    return MarkItDownFile(
        filename=filename,
        mime_type=mime_type,
        data=data,
        decoded_text=decoded_text,
    )


def _latest_user_index(messages: list[Message]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "user":
            return index
    return -1


def _is_missing_historical_file_part(
    part: dict[str, Any],
    *,
    msg: Message,
    msg_index: int,
    latest_user_index: int,
) -> bool:
    if msg.role != "user" or msg_index >= latest_user_index:
        return False
    file_obj = part.get("file")
    if not isinstance(file_obj, dict):
        return False
    data_value = file_obj.get("file_data") or file_obj.get("data")
    return not isinstance(data_value, str) or not data_value.strip()


def _format_missing_attachment(part: dict[str, Any]) -> str:
    file_obj = part.get("file") if isinstance(part.get("file"), dict) else {}
    filename = str(file_obj.get("filename") or "attachment").strip()
    return f"## Attached file unavailable: {filename}"


def convert_attachment_to_markdown(
    file: MarkItDownFile,
    *,
    global_settings: Any | None = None,
) -> str:
    if _is_plain_text_attachment(file):
        return decode_plain_text_attachment(file)
    return convert_file_to_markdown(file, global_settings=global_settings)


async def convert_attachment_to_markdown_async(
    file: MarkItDownFile,
    *,
    global_settings: Any | None = None,
    engine_pool: Any | None = None,
    settings_manager: Any | None = None,
    get_sampling_params: Any | None = None,
) -> str:
    if _is_plain_text_attachment(file):
        return decode_plain_text_attachment(file)

    if file.extension == ".pdf":
        pdf_engine = markitdown_pdf_processing_engine(global_settings)
        if pdf_engine != PDF_PROCESSING_MARKITDOWN:
            from .markitdown_pdf_fallback import convert_pdf_with_ocr_engine

            return await convert_pdf_with_ocr_engine(
                file,
                engine_model_id=pdf_engine,
                engine_pool=engine_pool,
                settings_manager=settings_manager,
                global_settings=global_settings,
                get_sampling_params=get_sampling_params,
            )

    import asyncio

    return await asyncio.to_thread(
        convert_file_to_markdown,
        file,
        global_settings=global_settings,
    )


async def stream_attachment_to_markdown_async(
    file: MarkItDownFile,
    *,
    global_settings: Any | None = None,
    engine_pool: Any | None = None,
    settings_manager: Any | None = None,
    get_sampling_params: Any | None = None,
):
    if _is_plain_text_attachment(file):
        markdown = decode_plain_text_attachment(file)
        yield _format_attachment_markdown(file.filename, markdown)
        return

    if file.extension == ".pdf":
        pdf_engine = markitdown_pdf_processing_engine(global_settings)
        if pdf_engine != PDF_PROCESSING_MARKITDOWN:
            from .markitdown_pdf_fallback import stream_pdf_with_ocr_engine

            yield f"## Attached file: {file.filename}\n\n"
            async for chunk in stream_pdf_with_ocr_engine(
                file,
                engine_model_id=pdf_engine,
                engine_pool=engine_pool,
                settings_manager=settings_manager,
                global_settings=global_settings,
                get_sampling_params=get_sampling_params,
            ):
                yield chunk
            return

    markdown = await convert_attachment_to_markdown_async(
        file,
        global_settings=global_settings,
        engine_pool=engine_pool,
        settings_manager=settings_manager,
        get_sampling_params=get_sampling_params,
    )
    yield _format_attachment_markdown(file.filename, markdown)


def decode_plain_text_attachment(file: MarkItDownFile) -> str:
    text = (
        file.decoded_text
        if file.decoded_text is not None
        else validate_utf8_text_bytes(file.data, filename=file.filename)
    )

    if not text.strip():
        raise MarkItDownRequestError(MARKITDOWN_EMPTY_MESSAGE, status_code=400)
    if file.extension in PLAIN_TEXT_SUPPORTED_EXTENSIONS:
        return text.strip()
    return _format_fenced_text_attachment(file.filename, text)


def convert_file_to_markdown(
    file: MarkItDownFile,
    *,
    global_settings: Any | None = None,
) -> str:
    if file.extension == ".pdf":
        return convert_pdf_file_to_markdown(file)

    markdown = _convert_file_with_markitdown(file)
    if not _has_extractable_text(markdown):
        logger.warning(
            "MarkItDown found no extractable text: filename=%s mime_type=%s",
            file.filename,
            file.mime_type,
        )
        raise MarkItDownRequestError(MARKITDOWN_EMPTY_MESSAGE, status_code=400)

    return markdown


def convert_pdf_file_to_markdown(
    file: MarkItDownFile,
) -> str:
    quiet_pdf_parser_loggers()
    markdown = _convert_file_with_markitdown(file)
    if not _has_extractable_text(markdown):
        logger.warning(
            "MarkItDown found no extractable text: filename=%s mime_type=%s",
            file.filename,
            file.mime_type,
        )
        raise MarkItDownRequestError(MARKITDOWN_EMPTY_PDF_MESSAGE, status_code=400)
    return markdown


def _convert_file_with_markitdown(file: MarkItDownFile) -> str:
    converter = _get_converter()

    try:
        from markitdown import StreamInfo
    except ImportError as exc:
        raise RuntimeError(
            "MarkItDown is not installed. Install markitdown[pdf,docx,pptx]."
        ) from exc

    stream = io.BytesIO(file.data)
    stream_info = StreamInfo(
        extension=file.extension,
        mimetype=file.mime_type or None,
        filename=file.filename,
    )

    try:
        with _converter_lock:
            result = converter.convert_stream(stream, stream_info=stream_info)
    except Exception as exc:
        logger.warning(
            "MarkItDown conversion failed: filename=%s mime_type=%s error=%s",
            file.filename,
            file.mime_type,
            exc,
        )
        raise MarkItDownRequestError(
            f"Failed to convert attached file '{file.filename}': {exc}",
            status_code=400,
        ) from exc

    return _normalize_markdown_text(getattr(result, "markdown", "") or "")


def convert_html_to_markdown(data: bytes, url: str | None = None) -> str:
    """Convert raw HTML bytes to normalized markdown text.

    Used by the web fetch tool. Raises RuntimeError if MarkItDown is not
    installed and propagates conversion errors to the caller.
    """
    converter = _get_converter()

    try:
        from markitdown import StreamInfo
    except ImportError as exc:
        raise RuntimeError(
            "MarkItDown is not installed. Install markitdown[pdf,docx,pptx]."
        ) from exc

    stream_info = StreamInfo(extension=".html", mimetype="text/html", url=url)
    with _converter_lock:
        result = converter.convert_stream(io.BytesIO(data), stream_info=stream_info)
    return _normalize_markdown_text(getattr(result, "markdown", "") or "")


def _normalize_markdown_text(markdown: str) -> str:
    lines = [
        line.rstrip()
        for line in (markdown or "")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .split("\n")
    ]
    normalized: list[str] = []
    previous_blank = False
    for line in lines:
        is_blank = not line.strip()
        if is_blank and previous_blank:
            continue
        normalized.append(line)
        previous_blank = is_blank
    return "\n".join(normalized).strip()


def _get_converter() -> Any:
    global _converter
    if _converter is not None:
        return _converter
    with _converter_lock:
        if _converter is not None:
            return _converter
        try:
            from markitdown import MarkItDown
        except ImportError as exc:
            raise RuntimeError(
                "MarkItDown is not installed. Install markitdown[pdf,docx,pptx]."
            ) from exc
        _converter = MarkItDown(enable_plugins=False)
        return _converter


def _iter_file_part_dicts(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    return [
        part
        for part in (_part_to_dict(item) for item in content)
        if part.get("type") == "file"
    ]


def _part_to_dict(part: Any) -> dict[str, Any]:
    if hasattr(part, "model_dump"):
        return part.model_dump(exclude_none=True)
    return part if isinstance(part, dict) else {}


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    text_parts: list[str] = []
    for part in content:
        part_dict = _part_to_dict(part)
        if part_dict.get("type") in {"text", "input_text"}:
            text_parts.append(str(part_dict.get("text") or ""))
    return "\n".join(p for p in text_parts if p)


def _format_attachment_markdown(filename: str, markdown: str) -> str:
    return f"## Attached file: {filename}\n\n{markdown.strip()}"


def _markdown_language_for_filename(filename: str) -> str:
    path = Path(filename)
    basename = path.name.lower()
    if basename in _FILENAME_LANGUAGE_MAP:
        return _FILENAME_LANGUAGE_MAP[basename]
    extension = path.suffix.lower()
    if extension in _EXTENSION_LANGUAGE_MAP:
        return _EXTENSION_LANGUAGE_MAP[extension]
    if extension:
        candidate = extension.lstrip(".")
        if candidate.isalnum():
            return candidate
    return "text"


def _markdown_fence_for_text(text: str) -> str:
    max_run = max((len(m.group(0)) for m in _BACKTICK_RUN_RE.finditer(text)), default=0)
    return "`" * max(3, max_run + 1)


def _format_fenced_text_attachment(filename: str, text: str) -> str:
    body = text.strip("\r\n")
    lang = _markdown_language_for_filename(filename)
    fence = _markdown_fence_for_text(body)
    return f"{fence}{lang}\n{body}\n{fence}"


def _validate_supported_file(filename: str, mime_type: str) -> None:
    extension = Path(filename).suffix.lower()
    if (
        extension in MARKITDOWN_UNSUPPORTED_SPREADSHEET_EXTENSIONS
        or mime_type in MARKITDOWN_SPREADSHEET_MIME_TYPES
    ):
        raise MarkItDownRequestError(
            "Spreadsheet attachments are not supported. "
            "Supported formats are PDF, DOCX, PPTX, and UTF-8 text files.",
            status_code=400,
        )


def _mime_type_for_extension(extension: str) -> str:
    if extension == ".txt":
        return "text/plain"
    if extension == ".md":
        return "text/markdown"
    if extension == ".pdf":
        return "application/pdf"
    if extension == ".docx":
        return DOCX_MIME_TYPE
    if extension == ".pptx":
        return PPTX_MIME_TYPE
    return "application/octet-stream"


def _extension_for_mime_type(mime_type: str) -> str:
    if mime_type == "application/pdf":
        return ".pdf"
    if mime_type == DOCX_MIME_TYPE:
        return ".docx"
    if mime_type == PPTX_MIME_TYPE:
        return ".pptx"
    if mime_type == "text/plain":
        return ".txt"
    if mime_type in {"text/markdown", "text/x-markdown"}:
        return ".md"
    if mime_type == "application/json":
        return ".json"
    if mime_type == "text/csv":
        return ".csv"
    if mime_type in {"application/yaml", "application/x-yaml", "text/yaml"}:
        return ".yaml"
    return ""


def _is_plain_text_attachment(file: MarkItDownFile) -> bool:
    return file.extension not in MARKITDOWN_SUPPORTED_EXTENSIONS


def _decode_data(value: str) -> bytes:
    data = value.strip()
    if data.startswith("data:"):
        marker = ";base64,"
        idx = data.find(marker)
        if idx < 0:
            raise MarkItDownRequestError("Only base64 data URIs are supported.")
        data = data[idx + len(marker) :]
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MarkItDownRequestError("File data must be valid base64.") from exc


def _mime_type_from_data_uri(value: str) -> str:
    data = value.strip()
    if not data.startswith("data:"):
        return ""
    marker = ";base64,"
    idx = data.find(marker)
    if idx < 0:
        return ""
    return data[5:idx].strip().lower()


def _has_extractable_text(markdown: str) -> bool:
    text = markdown.strip()
    if not text:
        return False
    return any(ch.isalnum() for ch in text)
