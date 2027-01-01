# SPDX-License-Identifier: Apache-2.0
"""Local SQLite and content-addressed blob storage for Web Chat history."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
from collections.abc import Callable, Iterable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

ATTACHMENT_URL_PREFIX = "/admin/api/chats/attachments/"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ATTACHMENT_URL_RE = re.compile(
    r"^/admin/api/chats/attachments/([0-9a-f]{64})(?:[/?#].*)?$"
)
_ATTACHMENT_URL_INLINE_RE = re.compile(
    r"/admin/api/chats/attachments/[0-9a-f]{64}(?:[/?#][^\s)\"']*)?"
)
_DATA_URL_RE = re.compile(r"^data:([^;,]+)?(?:;[^,]*)?;base64,(.+)$", re.DOTALL)
_DATA_URL_INLINE_RE = re.compile(
    r"data:[^;\s]+(?:;[^,\s]*)?;base64,[A-Za-z0-9+/=\s]+"
)
_FTS_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_FTS_QUERY_TOKENS = 32
_MAX_SNIPPET_CHARS = 160
_DEFAULT_SEARCH_LIMIT = 50
_MAX_SEARCH_LIMIT = 200
_MIME_TYPE_RE = re.compile(
    r"^[a-z0-9][a-z0-9!#$&^_.+-]{0,126}/[a-z0-9][a-z0-9!#$&^_.+-]{0,126}$"
)

INLINE_SAFE_IMAGE_MIME_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
        "image/bmp",
        "image/avif",
    }
)
ALLOWED_IMAGE_MIME_TYPES = INLINE_SAFE_IMAGE_MIME_TYPES | frozenset(
    {
        "image/jpg",
        "image/svg+xml",
        "image/tiff",
        "image/x-icon",
    }
)
ALLOWED_DOCUMENT_MIME_TYPES = frozenset(
    {
        "application/epub+zip",
        "application/gzip",
        "application/javascript",
        "application/json",
        "application/msword",
        "application/octet-stream",
        "application/pdf",
        "application/rtf",
        "application/sql",
        "application/toml",
        "application/vnd.ms-excel",
        "application/vnd.ms-powerpoint",
        "application/vnd.oasis.opendocument.presentation",
        "application/vnd.oasis.opendocument.spreadsheet",
        "application/vnd.oasis.opendocument.text",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/x-javascript",
        "application/x-tar",
        "application/x-yaml",
        "application/xhtml+xml",
        "application/xml",
        "application/yaml",
        "application/zip",
        "image/svg+xml",
        "text/rtf",
    }
)
UNSAFE_ACTIVE_MIME_TYPES = frozenset(
    {
        "image/svg+xml",
        "text/html",
        "application/xhtml+xml",
        "text/javascript",
        "application/javascript",
        "application/x-javascript",
        "text/xml",
        "application/xml",
    }
)
ALLOWED_ATTACHMENT_KINDS = frozenset({"image", "document", "tool_image"})

_METADATA_COLUMNS = (
    "id",
    "title",
    "manual_title",
    "pinned",
    "model",
    "system_prompt",
    "active_profile",
    "model_settings_json",
    "speculative_engine",
    "speculative_draft_model",
    "model_settings_by_model_json",
    "context_tokens",
    "updated_at",
)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _parse_iso_ts(value: object) -> float:
    if not isinstance(value, str) or not value:
        return 0.0
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _sanitize_filename(name: str) -> str:
    cleaned = os.path.basename(name or "").replace("\r", "").replace("\n", "")
    cleaned = cleaned.replace('"', "").replace("\\", "").strip()
    return cleaned or "attachment"


def normalize_mime_type(
    mime_type: object, *, default: str = "application/octet-stream"
) -> str:
    """Normalize and validate a MIME type, stripping parameters and lowercasing."""
    candidate = str(mime_type or "").split(";", 1)[0].strip().lower()
    if not candidate:
        candidate = default
    if not _MIME_TYPE_RE.match(candidate):
        raise ValueError("Invalid MIME type")
    if candidate == "image/jpg":
        return "image/jpeg"
    return candidate


def validate_attachment_mime_type(mime_type: str, kind: str) -> str:
    """Validate an attachment MIME type against its declared kind."""
    if kind not in ALLOWED_ATTACHMENT_KINDS:
        raise ValueError("Invalid attachment kind")
    normalized = normalize_mime_type(mime_type)
    if kind in ("image", "tool_image"):
        if normalized not in ALLOWED_IMAGE_MIME_TYPES:
            raise ValueError(f"Unsupported image MIME type: {normalized}")
        return normalized
    if normalized.startswith("text/"):
        return normalized
    if normalized not in ALLOWED_DOCUMENT_MIME_TYPES:
        raise ValueError(f"Unsupported document MIME type: {normalized}")
    return normalized


def parse_data_url(data_url: str) -> tuple[str, bytes] | None:
    """Decode a base64 data URL into ``(mime_type, raw_bytes)``."""
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        return None
    match = _DATA_URL_RE.match(data_url.strip())
    if not match:
        return None
    try:
        mime_type = normalize_mime_type(match.group(1))
    except ValueError:
        return None
    b64_payload = match.group(2).strip()
    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    return mime_type, raw


def format_data_url(mime_type: str, raw: bytes) -> str:
    """Encode raw bytes and MIME type as a base64 data URL."""
    try:
        safe_mime = normalize_mime_type(mime_type)
    except ValueError:
        safe_mime = "application/octet-stream"
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{safe_mime};base64,{encoded}"


def extract_attachment_id_from_url(url: object) -> str | None:
    """Extract a validated SHA-256 attachment ID from a server attachment URL."""
    if not isinstance(url, str):
        return None
    match = _ATTACHMENT_URL_RE.match(url.strip())
    return match.group(1) if match else None


def is_valid_attachment_id(attachment_id: object) -> bool:
    """Return True if *attachment_id* is a valid 64-char lowercase hex SHA-256."""
    return isinstance(attachment_id, str) and bool(_SHA256_RE.match(attachment_id))


def _walk_message_attachments(
    messages: list[dict],
    *,
    on_image_url: Callable[[dict], dict | None] | None = None,
    on_file: Callable[[dict], dict | None] | None = None,
    on_tool_image: Callable[[object], str | None] | None = None,
    on_message: Callable[[dict], None] | None = None,
    strip_images_flag: bool = False,
) -> list[dict]:
    result: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        out = dict(msg)
        if on_message is not None:
            on_message(out)

        content = out.get("content")
        if isinstance(content, list) and (
            on_image_url is not None or on_file is not None
        ):
            new_parts: list[object] = []
            for part in content:
                if not isinstance(part, dict):
                    new_parts.append(part)
                    continue
                part_type = part.get("type")
                replacement: dict | None = None
                if part_type == "image_url" and on_image_url is not None:
                    img = part.get("image_url")
                    if isinstance(img, dict):
                        replacement = on_image_url(img)
                elif part_type == "file" and on_file is not None:
                    file_obj = part.get("file")
                    if isinstance(file_obj, dict):
                        replacement = on_file(file_obj)
                new_parts.append(replacement if replacement is not None else part)
            out["content"] = new_parts

        tool_images = out.get("_images")
        if isinstance(tool_images, list) and tool_images and on_tool_image is not None:
            new_tool_images: list[str] = []
            for entry in tool_images:
                transformed = on_tool_image(entry)
                if transformed is not None:
                    new_tool_images.append(transformed)
            out["_images"] = new_tool_images
            if strip_images_flag:
                out.pop("_imagesStripped", None)

        result.append(out)
    return result


def _collect_referenced_attachment_ids(messages: list[dict]) -> set[str]:
    refs: set[str] = set()

    def _collect_image_url(img: dict) -> None:
        att_id = img.get("attachment_id")
        if is_valid_attachment_id(att_id):
            refs.add(str(att_id))
        url_id = extract_attachment_id_from_url(img.get("url"))
        if url_id:
            refs.add(url_id)

    def _collect_file(file_obj: dict) -> None:
        att_id = file_obj.get("attachment_id")
        if is_valid_attachment_id(att_id):
            refs.add(str(att_id))
        url_id = extract_attachment_id_from_url(file_obj.get("attachment_url"))
        if url_id:
            refs.add(url_id)

    def _collect_tool_image(entry: object) -> None:
        url_id = extract_attachment_id_from_url(entry)
        if url_id:
            refs.add(url_id)

    def _collect_image_attachments(msg: dict) -> None:
        tool_att_ids = msg.get("_imageAttachments")
        if isinstance(tool_att_ids, list):
            for att_id in tool_att_ids:
                if is_valid_attachment_id(att_id):
                    refs.add(str(att_id))

    _walk_message_attachments(
        messages,
        on_image_url=_collect_image_url,
        on_file=_collect_file,
        on_tool_image=_collect_tool_image,
        on_message=_collect_image_attachments,
    )
    return refs


def _delete_unreferenced_attachment_rows(
    connection: sqlite3.Connection, candidate_ids: Iterable[str]
) -> list[str]:
    removed_ids: list[str] = []
    for att_id in candidate_ids:
        remaining = connection.execute(
            "SELECT 1 FROM chat_attachments WHERE attachment_id = ? LIMIT 1",
            (att_id,),
        ).fetchone()
        if remaining is not None:
            continue
        cursor = connection.execute("DELETE FROM attachments WHERE id = ?", (att_id,))
        if cursor.rowcount > 0:
            removed_ids.append(att_id)
    return removed_ids


def _safe_json_loads(raw: str | None, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _sanitize_searchable_fragment(text: str) -> str:
    """Strip inline data URLs and attachment URLs from a text fragment."""
    cleaned = _DATA_URL_INLINE_RE.sub(" ", text)
    cleaned = _ATTACHMENT_URL_INLINE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _extract_searchable_text(messages: object) -> str:
    """Extract plain searchable text from a messages list or JSON string.

    Collects string ``content`` values and ``text`` fields from content arrays
    while excluding attachment URLs, base64 payloads, and JSON structural keys.
    """
    if isinstance(messages, str):
        messages = _safe_json_loads(messages, [])
    if not isinstance(messages, list):
        return ""
    chunks: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            fragment = _sanitize_searchable_fragment(content)
            if fragment:
                chunks.append(fragment)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                text = part.get("text")
                if isinstance(text, str):
                    fragment = _sanitize_searchable_fragment(text)
                    if fragment:
                        chunks.append(fragment)
    return "\n".join(chunks)


def _build_fts5_query(raw_query: str) -> str:
    """Escape raw user search text into a safe FTS5 prefix query."""
    if not isinstance(raw_query, str):
        return ""
    tokens = _FTS_TOKEN_RE.findall(raw_query)[:_MAX_FTS_QUERY_TOKENS]
    if not tokens:
        return ""
    return " ".join(f'"{token}"*' for token in tokens)


def _format_match_snippet(raw_snippet: object, title: str) -> str:
    """Normalize whitespace and cap snippet length for safe UI display."""
    if not isinstance(raw_snippet, str):
        return ""
    collapsed = " ".join(raw_snippet.split())
    if not collapsed:
        return ""
    normalized_title = " ".join((title or "").split())
    if normalized_title and collapsed.casefold() == normalized_title.casefold():
        return ""
    if len(collapsed) > _MAX_SNIPPET_CHARS:
        return collapsed[: _MAX_SNIPPET_CHARS - 1].rstrip() + "…"
    return collapsed


def _create_fts_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chats_fts USING fts5(
            chat_id UNINDEXED,
            title,
            body,
            tokenize='unicode61'
        )
        """
    )


def _upsert_fts_row(
    connection: sqlite3.Connection, chat_id: str, title: str, body: str
) -> None:
    connection.execute("DELETE FROM chats_fts WHERE chat_id = ?", (chat_id,))
    connection.execute(
        "INSERT INTO chats_fts (chat_id, title, body) VALUES (?, ?, ?)",
        (chat_id, title, body),
    )


class ChatStore:
    """SQLite and content-addressed file storage for Web Chat conversations.

    Follows the WAL, schema versioning, and corruption-recovery pattern in
    ``omlx.usage_history.UsageHistory``. All methods are synchronous and safe
    to invoke from FastAPI sync endpoints or worker threads.
    """

    def __init__(self, base_path: Path):
        self.base_path = Path(base_path).expanduser().resolve()
        self.db_path = self.base_path / "chats.sqlite3"
        self.attachments_dir = self.base_path / "chat_attachments"
        self._lock = threading.Lock()
        self._initialize()

    def _initialize(self) -> None:
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.attachments_dir.mkdir(parents=True, exist_ok=True)
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connect()
            if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("Chat store integrity check failed")
        except sqlite3.DatabaseError as exc:
            code = getattr(exc, "sqlite_errorcode", None)
            if (
                code not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)
                and str(exc) != "Chat store integrity check failed"
            ):
                raise
            if connection is not None:
                connection.close()
                connection = None
            if self.db_path.exists():
                self.db_path.replace(self.db_path.with_suffix(".sqlite3.corrupt"))
            for suffix in ("-wal", "-shm"):
                sidecar = Path(str(self.db_path) + suffix)
                if sidecar.exists():
                    sidecar.replace(Path(str(self.db_path) + ".corrupt" + suffix))
            logger.warning(
                "Corrupt chat history preserved as chats.sqlite3.corrupt; starting fresh"
            )
            connection = self._connect()
        finally:
            if connection is not None:
                connection.close()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2):
                raise ValueError("Unsupported chat store schema version")
            if version == 0:
                connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA foreign_keys=ON")
            if version in (0, 1):
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    current_version = connection.execute(
                        "PRAGMA user_version"
                    ).fetchone()[0]
                    if current_version == 0:
                        connection.execute("""
                            CREATE TABLE chats (
                                id TEXT PRIMARY KEY,
                                title TEXT NOT NULL DEFAULT '',
                                manual_title INTEGER NOT NULL DEFAULT 0,
                                pinned INTEGER NOT NULL DEFAULT 0,
                                model TEXT,
                                system_prompt TEXT NOT NULL DEFAULT '',
                                active_profile TEXT,
                                model_settings_json TEXT,
                                speculative_engine TEXT,
                                speculative_draft_model TEXT,
                                model_settings_by_model_json TEXT NOT NULL DEFAULT '{}',
                                context_tokens INTEGER NOT NULL DEFAULT 0,
                                messages_json TEXT NOT NULL DEFAULT '[]',
                                updated_at TEXT NOT NULL
                            )
                            """)
                        connection.execute("""
                            CREATE TABLE attachments (
                                id TEXT PRIMARY KEY,
                                mime_type TEXT NOT NULL,
                                filename TEXT NOT NULL DEFAULT '',
                                size_bytes INTEGER NOT NULL,
                                kind TEXT NOT NULL DEFAULT 'image',
                                created_at TEXT NOT NULL
                            )
                            """)
                        connection.execute("""
                            CREATE TABLE chat_attachments (
                                chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                                attachment_id TEXT NOT NULL REFERENCES attachments(id),
                                PRIMARY KEY (chat_id, attachment_id)
                            )
                            """)
                        connection.execute("""
                            CREATE INDEX idx_chats_pinned_updated
                            ON chats(pinned DESC, updated_at DESC)
                            """)
                        connection.execute("""
                            CREATE INDEX idx_chat_attachments_attachment_id
                            ON chat_attachments(attachment_id)
                            """)
                        _create_fts_table(connection)
                        connection.execute("PRAGMA user_version=2")
                    elif current_version == 1:
                        _create_fts_table(connection)
                        connection.execute("DELETE FROM chats_fts")
                        existing_rows = connection.execute(
                            "SELECT id, title, messages_json FROM chats"
                        ).fetchall()
                        for row in existing_rows:
                            connection.execute(
                                "INSERT INTO chats_fts (chat_id, title, body) VALUES (?, ?, ?)",
                                (
                                    row["id"],
                                    row["title"] or "",
                                    _extract_searchable_text(row["messages_json"]),
                                ),
                            )
                        connection.execute("PRAGMA user_version=2")
            return connection
        except Exception:
            connection.close()
            raise

    def _confined_attachment_path(self, attachment_id: str) -> Path:
        if not is_valid_attachment_id(attachment_id):
            raise ValueError("Invalid attachment ID")
        root = self.attachments_dir.resolve()
        candidate = (root / attachment_id).resolve()
        if candidate == root or not candidate.is_relative_to(root):
            raise ValueError("Attachment path escapes storage directory")
        return candidate

    def _write_blob_file(self, attachment_id: str, data: bytes) -> Path:
        self.attachments_dir.mkdir(parents=True, exist_ok=True)
        target = self._confined_attachment_path(attachment_id)
        if target.is_file():
            return target
        fd, tmp_name = tempfile.mkstemp(
            dir=self.attachments_dir, prefix=f".{attachment_id[:12]}."
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
            os.replace(tmp_path, target)
        except Exception:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    def _unlink_blobs(self, attachment_ids: list[str]) -> int:
        deleted = 0
        for att_id in attachment_ids:
            try:
                path = self._confined_attachment_path(att_id)
                if path.exists():
                    path.unlink()
                    deleted += 1
            except (OSError, ValueError) as exc:
                logger.warning("Failed to remove attachment blob %s: %s", att_id, exc)
        return deleted

    def _delete_unreferenced_attachments(self, candidate_ids: list[str]) -> int:
        unique_ids = sorted(
            {att_id for att_id in candidate_ids if is_valid_attachment_id(att_id)}
        )
        if not unique_ids:
            return 0
        removed_ids: list[str] = []
        with self._lock:
            connection = self._connect()
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    removed_ids = _delete_unreferenced_attachment_rows(
                        connection, unique_ids
                    )
            finally:
                connection.close()
        return self._unlink_blobs(removed_ids)

    def _sweep_orphan_blob_files(self) -> int:
        connection = self._connect()
        try:
            known_ids = {
                row["id"]
                for row in connection.execute("SELECT id FROM attachments").fetchall()
            }
        finally:
            connection.close()
        removed = 0
        try:
            entries = list(os.scandir(self.attachments_dir))
        except OSError as exc:
            logger.warning("Failed to scan attachment directory: %s", exc)
            return 0
        for entry in entries:
            if not entry.is_file() or not _SHA256_RE.match(entry.name):
                continue
            if entry.name in known_ids:
                continue
            try:
                os.unlink(entry.path)
                removed += 1
            except OSError as exc:
                logger.warning(
                    "Failed to remove orphan attachment blob %s: %s",
                    entry.name,
                    exc,
                )
        return removed

    def save_attachment(
        self,
        data: bytes,
        *,
        mime_type: str = "application/octet-stream",
        filename: str = "",
        kind: str = "image",
    ) -> dict[str, object]:
        """Store attachment bytes content-addressed by SHA-256 and record metadata."""
        if not isinstance(data, (bytes, bytearray)):
            raise ValueError("Attachment data must be bytes")
        raw = bytes(data)
        att_id = hashlib.sha256(raw).hexdigest()
        safe_kind = kind if isinstance(kind, str) else ""
        safe_mime = validate_attachment_mime_type(mime_type, safe_kind)
        safe_name = _sanitize_filename(filename) if filename else ""
        self._write_blob_file(att_id, raw)
        now = _now_iso()
        with self._lock:
            connection = self._connect()
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute(
                        """
                        INSERT INTO attachments (id, mime_type, filename, size_bytes, kind, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            mime_type = CASE
                                WHEN attachments.mime_type = 'application/octet-stream'
                                     AND excluded.mime_type != 'application/octet-stream'
                                THEN excluded.mime_type
                                ELSE attachments.mime_type
                            END,
                            filename = CASE
                                WHEN attachments.filename = '' AND excluded.filename != ''
                                THEN excluded.filename
                                ELSE attachments.filename
                            END
                        """,
                        (att_id, safe_mime, safe_name, len(raw), safe_kind, now),
                    )
            finally:
                connection.close()
        return {
            "id": att_id,
            "url": f"{ATTACHMENT_URL_PREFIX}{att_id}",
            "mime_type": safe_mime,
            "filename": safe_name,
            "size_bytes": len(raw),
            "kind": safe_kind,
        }

    def get_attachment(
        self, attachment_id: str
    ) -> tuple[dict[str, object], Path] | None:
        """Return ``(metadata, confined_path)`` for an attachment, or ``None``."""
        if not is_valid_attachment_id(attachment_id):
            return None
        path = self._confined_attachment_path(attachment_id)
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT id, mime_type, filename, size_bytes, kind, created_at
                FROM attachments
                WHERE id = ?
                """,
                (attachment_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None or not path.is_file():
            return None
        return (
            {
                "id": row["id"],
                "mime_type": row["mime_type"],
                "filename": row["filename"],
                "size_bytes": row["size_bytes"],
                "kind": row["kind"],
                "created_at": row["created_at"],
            },
            path,
        )

    def _externalize_messages(
        self,
        messages: list[dict],
        *,
        max_image_bytes: int | None = None,
        max_document_bytes: int | None = None,
        max_documents_per_message: int | None = None,
        created_ids: list[str] | None = None,
    ) -> list[dict]:
        """Extract inline data URLs from messages into content-addressed blobs."""
        doc_count = 0

        def _reset_message(_msg: dict) -> None:
            nonlocal doc_count
            doc_count = 0

        def _externalize_image_url(img: dict) -> dict | None:
            url = img.get("url")
            if not (isinstance(url, str) and url.startswith("data:")):
                return None
            parsed = parse_data_url(url)
            if parsed is None:
                return None
            mime_type, raw = parsed
            if max_image_bytes is not None and len(raw) > max_image_bytes:
                raise ValueError(
                    f"Image attachment exceeds limit ({len(raw)} > {max_image_bytes} bytes)"
                )
            saved = self.save_attachment(raw, mime_type=mime_type, kind="image")
            if created_ids is not None:
                created_ids.append(str(saved["id"]))
            return {
                "type": "image_url",
                "image_url": {
                    "url": saved["url"],
                    "attachment_id": saved["id"],
                    "mime_type": saved["mime_type"],
                },
            }

        def _externalize_file(file_obj: dict) -> dict | None:
            nonlocal doc_count
            raw_data = file_obj.get("file_data") or file_obj.get("data")
            if not (isinstance(raw_data, str) and raw_data.startswith("data:")):
                return None
            doc_count += 1
            if (
                max_documents_per_message is not None
                and doc_count > max_documents_per_message
            ):
                raise ValueError(
                    f"Too many document attachments in message (max {max_documents_per_message})"
                )
            parsed = parse_data_url(raw_data)
            if parsed is None:
                return None
            mime_type, raw = parsed
            if max_document_bytes is not None and len(raw) > max_document_bytes:
                raise ValueError(
                    f"Document attachment exceeds limit ({len(raw)} > {max_document_bytes} bytes)"
                )
            filename = str(file_obj.get("filename") or "")
            saved = self.save_attachment(
                raw,
                mime_type=str(file_obj.get("mime_type") or mime_type),
                filename=filename,
                kind="document",
            )
            if created_ids is not None:
                created_ids.append(str(saved["id"]))
            return {
                "type": "file",
                "file": {
                    "filename": filename,
                    "mime_type": saved["mime_type"],
                    "attachment_id": saved["id"],
                    "attachment_url": saved["url"],
                },
            }

        def _externalize_tool_image(entry: object) -> str | None:
            if isinstance(entry, str) and entry.startswith("data:"):
                parsed = parse_data_url(entry)
                if parsed is not None:
                    mime_type, raw = parsed
                    if max_image_bytes is not None and len(raw) > max_image_bytes:
                        raise ValueError(
                            f"Tool image attachment exceeds limit ({len(raw)} > {max_image_bytes} bytes)"
                        )
                    saved = self.save_attachment(
                        raw, mime_type=mime_type, kind="tool_image"
                    )
                    if created_ids is not None:
                        created_ids.append(str(saved["id"]))
                    return str(saved["url"])
            if isinstance(entry, str) and entry:
                return entry
            return None

        return _walk_message_attachments(
            messages,
            on_image_url=_externalize_image_url,
            on_file=_externalize_file,
            on_tool_image=_externalize_tool_image,
            on_message=_reset_message,
            strip_images_flag=True,
        )

    def _hydrate_messages_for_export(self, messages: list[dict]) -> list[dict]:
        """Inline stored attachment bytes as data URLs for portable JSON export."""
        cache: dict[str, str | None] = {}

        def _data_url_for(att_id: str, fallback_mime: str = "") -> str | None:
            if att_id in cache:
                return cache[att_id]
            loaded = self.get_attachment(att_id)
            if loaded is None:
                cache[att_id] = None
                return None
            meta, path = loaded
            try:
                raw = path.read_bytes()
            except OSError:
                cache[att_id] = None
                return None
            mime = str(
                meta.get("mime_type") or fallback_mime or "application/octet-stream"
            )
            url = format_data_url(mime, raw)
            cache[att_id] = url
            return url

        def _hydrate_image_url(img: dict) -> dict | None:
            att_id = img.get("attachment_id") or extract_attachment_id_from_url(
                img.get("url")
            )
            if not is_valid_attachment_id(att_id):
                return None
            data_url = _data_url_for(str(att_id), str(img.get("mime_type") or ""))
            if not data_url:
                return None
            return {
                "type": "image_url",
                "image_url": {"url": data_url},
            }

        def _hydrate_file(file_obj: dict) -> dict | None:
            att_id = file_obj.get("attachment_id") or extract_attachment_id_from_url(
                file_obj.get("attachment_url")
            )
            if not is_valid_attachment_id(att_id):
                return None
            data_url = _data_url_for(str(att_id), str(file_obj.get("mime_type") or ""))
            if not data_url:
                return None
            return {
                "type": "file",
                "file": {
                    "filename": file_obj.get("filename", ""),
                    "mime_type": file_obj.get("mime_type", ""),
                    "file_data": data_url,
                },
            }

        def _hydrate_tool_image(entry: object) -> str | None:
            att_id = extract_attachment_id_from_url(entry)
            if att_id:
                data_url = _data_url_for(att_id)
                if data_url:
                    return data_url
            if isinstance(entry, str):
                return entry
            return None

        return _walk_message_attachments(
            messages,
            on_image_url=_hydrate_image_url,
            on_file=_hydrate_file,
            on_tool_image=_hydrate_tool_image,
        )

    def _row_to_metadata(self, row: sqlite3.Row) -> dict[str, object]:
        return {
            "id": row["id"],
            "title": row["title"],
            "manualTitle": bool(row["manual_title"]),
            "pinned": bool(row["pinned"]),
            "model": row["model"],
            "systemPrompt": row["system_prompt"],
            "activeProfile": row["active_profile"],
            "modelSettings": _safe_json_loads(row["model_settings_json"], None),
            "speculativeEngine": row["speculative_engine"],
            "speculativeDraftModel": row["speculative_draft_model"],
            "modelSettingsByModel": _safe_json_loads(
                row["model_settings_by_model_json"], {}
            ),
            "contextTokens": int(row["context_tokens"] or 0),
            "updatedAt": row["updated_at"],
        }

    def list_chats(self) -> list[dict[str, object]]:
        """List chat metadata ordered by pinned status and recency, without messages."""
        cols = ", ".join(_METADATA_COLUMNS)
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT {cols} FROM chats ORDER BY pinned DESC, updated_at DESC"
            ).fetchall()
        finally:
            connection.close()
        return [self._row_to_metadata(row) for row in rows]

    def search_chats(
        self, query: str, *, limit: int = _DEFAULT_SEARCH_LIMIT
    ) -> list[dict[str, object]]:
        """Full-text search across chat titles and message bodies using SQLite FTS5."""
        fts_query = _build_fts5_query(query)
        if not fts_query:
            return []
        bounded_limit = max(1, min(int(limit), _MAX_SEARCH_LIMIT))
        cols = ", ".join(f"c.{col}" for col in _METADATA_COLUMNS)
        connection = self._connect()
        try:
            rows = connection.execute(
                f"""
                SELECT
                    {cols},
                    snippet(chats_fts, -1, '', '', '…', 18) AS best_snippet,
                    snippet(chats_fts, 2, '', '', '…', 18) AS body_snippet,
                    bm25(chats_fts, 0.0, 2.0, 1.0) AS rank
                FROM chats_fts
                JOIN chats c ON c.id = chats_fts.chat_id
                WHERE chats_fts MATCH ?
                ORDER BY c.pinned DESC, rank ASC, c.updated_at DESC
                LIMIT ?
                """,
                (fts_query, bounded_limit),
            ).fetchall()
        except sqlite3.OperationalError:
            logger.debug("Ignoring malformed FTS5 search query", exc_info=True)
            return []
        finally:
            connection.close()

        results: list[dict[str, object]] = []
        for row in rows:
            meta = self._row_to_metadata(row)
            title = str(meta.get("title") or "")
            snippet_text = _format_match_snippet(row["best_snippet"], title)
            if not snippet_text:
                snippet_text = _format_match_snippet(row["body_snippet"], title)
            meta["matchSnippet"] = snippet_text
            results.append(meta)
        return results

    def get_chat(self, chat_id: str) -> dict[str, object] | None:
        """Return full chat object including messages, or ``None`` if not found."""
        cols = ", ".join((*_METADATA_COLUMNS, "messages_json"))
        connection = self._connect()
        try:
            row = connection.execute(
                f"SELECT {cols} FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        chat = self._row_to_metadata(row)
        chat["messages"] = _safe_json_loads(row["messages_json"], [])
        return chat

    def upsert_chat(
        self,
        chat_data: dict,
        *,
        max_image_bytes: int | None = None,
        max_document_bytes: int | None = None,
        max_documents_per_message: int | None = None,
    ) -> dict[str, object]:
        """Insert or update a chat, reconciling attachment references and GCing orphans."""
        chat_id = str(chat_data.get("id") or "").strip()
        if not chat_id:
            raise ValueError("Chat id must not be empty")
        raw_messages = chat_data.get("messages")
        messages_list = raw_messages if isinstance(raw_messages, list) else []
        created_ids: list[str] = []
        orphan_ids: list[str] = []
        try:
            normalized_messages = self._externalize_messages(
                messages_list,
                max_image_bytes=max_image_bytes,
                max_document_bytes=max_document_bytes,
                max_documents_per_message=max_documents_per_message,
                created_ids=created_ids,
            )
            referenced_ids = _collect_referenced_attachment_ids(normalized_messages)
            updated_at = str(chat_data.get("updatedAt") or _now_iso())
            title_str = str(chat_data.get("title") or "")
            searchable_body = _extract_searchable_text(normalized_messages)

            with self._lock:
                connection = self._connect()
                try:
                    with connection:
                        connection.execute("BEGIN IMMEDIATE")
                        prev_rows = connection.execute(
                            "SELECT attachment_id FROM chat_attachments WHERE chat_id = ?",
                            (chat_id,),
                        ).fetchall()
                        prev_ids = {row["attachment_id"] for row in prev_rows}

                        connection.execute(
                            """
                            INSERT INTO chats (
                                id, title, manual_title, pinned, model, system_prompt,
                                active_profile, model_settings_json, speculative_engine,
                                speculative_draft_model, model_settings_by_model_json,
                                context_tokens, messages_json, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(id) DO UPDATE SET
                                title = excluded.title,
                                manual_title = excluded.manual_title,
                                pinned = excluded.pinned,
                                model = excluded.model,
                                system_prompt = excluded.system_prompt,
                                active_profile = excluded.active_profile,
                                model_settings_json = excluded.model_settings_json,
                                speculative_engine = excluded.speculative_engine,
                                speculative_draft_model = excluded.speculative_draft_model,
                                model_settings_by_model_json = excluded.model_settings_by_model_json,
                                context_tokens = excluded.context_tokens,
                                messages_json = excluded.messages_json,
                                updated_at = excluded.updated_at
                            """,
                            (
                                chat_id,
                                title_str,
                                1 if chat_data.get("manualTitle") else 0,
                                1 if chat_data.get("pinned") else 0,
                                chat_data.get("model"),
                                str(chat_data.get("systemPrompt") or ""),
                                chat_data.get("activeProfile"),
                                (
                                    json.dumps(chat_data["modelSettings"])
                                    if chat_data.get("modelSettings") is not None
                                    else None
                                ),
                                chat_data.get("speculativeEngine"),
                                chat_data.get("speculativeDraftModel"),
                                json.dumps(chat_data.get("modelSettingsByModel") or {}),
                                int(chat_data.get("contextTokens") or 0),
                                json.dumps(normalized_messages),
                                updated_at,
                            ),
                        )
                        _upsert_fts_row(connection, chat_id, title_str, searchable_body)

                        connection.execute(
                            "DELETE FROM chat_attachments WHERE chat_id = ?", (chat_id,)
                        )
                        if referenced_ids:
                            placeholders = ",".join("?" for _ in referenced_ids)
                            existing_att_rows = connection.execute(
                                f"SELECT id FROM attachments WHERE id IN ({placeholders})",
                                tuple(referenced_ids),
                            ).fetchall()
                            for att_row in existing_att_rows:
                                connection.execute(
                                    """
                                    INSERT OR IGNORE INTO chat_attachments (chat_id, attachment_id)
                                    VALUES (?, ?)
                                    """,
                                    (chat_id, att_row["id"]),
                                )

                        removed_from_chat = prev_ids - referenced_ids
                        if removed_from_chat:
                            orphan_ids = _delete_unreferenced_attachment_rows(
                                connection, removed_from_chat
                            )
                finally:
                    connection.close()
        except Exception:
            self._delete_unreferenced_attachments(created_ids)
            raise

        if orphan_ids:
            self._unlink_blobs(orphan_ids)
            self._sweep_orphan_blob_files()

        return {
            "id": chat_id,
            "title": str(chat_data.get("title") or ""),
            "manualTitle": bool(chat_data.get("manualTitle")),
            "pinned": bool(chat_data.get("pinned")),
            "model": chat_data.get("model"),
            "systemPrompt": str(chat_data.get("systemPrompt") or ""),
            "activeProfile": chat_data.get("activeProfile"),
            "modelSettings": chat_data.get("modelSettings"),
            "speculativeEngine": chat_data.get("speculativeEngine"),
            "speculativeDraftModel": chat_data.get("speculativeDraftModel"),
            "modelSettingsByModel": chat_data.get("modelSettingsByModel") or {},
            "contextTokens": int(chat_data.get("contextTokens") or 0),
            "messages": normalized_messages,
            "updatedAt": updated_at,
        }

    def patch_chat(self, chat_id: str, updates: dict) -> dict[str, object] | None:
        """Update metadata fields on an existing chat without modifying messages."""
        allowed = {
            "title": ("title", lambda v: str(v or "")),
            "manualTitle": ("manual_title", lambda v: 1 if v else 0),
            "pinned": ("pinned", lambda v: 1 if v else 0),
            "model": ("model", lambda v: v),
            "systemPrompt": ("system_prompt", lambda v: str(v or "")),
            "activeProfile": ("active_profile", lambda v: v),
            "modelSettings": (
                "model_settings_json",
                lambda v: json.dumps(v) if v is not None else None,
            ),
            "speculativeEngine": ("speculative_engine", lambda v: v),
            "speculativeDraftModel": ("speculative_draft_model", lambda v: v),
            "modelSettingsByModel": (
                "model_settings_by_model_json",
                lambda v: json.dumps(v or {}),
            ),
            "contextTokens": ("context_tokens", lambda v: int(v or 0)),
            "updatedAt": ("updated_at", lambda v: str(v or _now_iso())),
        }
        assignments: list[str] = []
        values: list[object] = []
        for key, (column, converter) in allowed.items():
            if key in updates:
                assignments.append(f"{column} = ?")
                values.append(converter(updates[key]))
        if not assignments:
            existing = self.get_chat(chat_id)
            if existing is None:
                return None
            existing.pop("messages", None)
            return existing

        cols = ", ".join(_METADATA_COLUMNS)
        with self._lock:
            connection = self._connect()
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    cursor = connection.execute(
                        f"UPDATE chats SET {', '.join(assignments)} WHERE id = ?",
                        (*values, chat_id),
                    )
                    if cursor.rowcount == 0:
                        return None
                    if "title" in updates:
                        new_title = str(updates["title"] or "")
                        fts_cursor = connection.execute(
                            "UPDATE chats_fts SET title = ? WHERE chat_id = ?",
                            (new_title, chat_id),
                        )
                        if fts_cursor.rowcount == 0:
                            msg_row = connection.execute(
                                "SELECT messages_json FROM chats WHERE id = ?",
                                (chat_id,),
                            ).fetchone()
                            body = (
                                _extract_searchable_text(msg_row["messages_json"])
                                if msg_row is not None
                                else ""
                            )
                            _upsert_fts_row(connection, chat_id, new_title, body)
                    row = connection.execute(
                        f"SELECT {cols} FROM chats WHERE id = ?", (chat_id,)
                    ).fetchone()
            finally:
                connection.close()
        return self._row_to_metadata(row) if row is not None else None

    def delete_chat(self, chat_id: str) -> tuple[bool, int]:
        """Delete a chat and garbage-collect attachments with zero remaining refs."""
        orphan_ids: list[str] = []
        deleted_chat = False
        with self._lock:
            connection = self._connect()
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    linked_rows = connection.execute(
                        "SELECT attachment_id FROM chat_attachments WHERE chat_id = ?",
                        (chat_id,),
                    ).fetchall()
                    linked_ids = [row["attachment_id"] for row in linked_rows]

                    cursor = connection.execute(
                        "DELETE FROM chats WHERE id = ?", (chat_id,)
                    )
                    deleted_chat = cursor.rowcount > 0
                    if deleted_chat:
                        connection.execute(
                            "DELETE FROM chats_fts WHERE chat_id = ?", (chat_id,)
                        )
                    if deleted_chat and linked_ids:
                        orphan_ids = _delete_unreferenced_attachment_rows(
                            connection, linked_ids
                        )
            finally:
                connection.close()

        deleted_blobs = self._unlink_blobs(orphan_ids) if orphan_ids else 0
        if deleted_chat:
            deleted_blobs += self._sweep_orphan_blob_files()
        return deleted_chat, deleted_blobs

    def clear_all_chats(self) -> int:
        """Delete all chats and remove all stored attachment blobs."""
        att_ids: list[str] = []
        with self._lock:
            connection = self._connect()
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    rows = connection.execute("SELECT id FROM attachments").fetchall()
                    att_ids = [row["id"] for row in rows]
                    connection.execute("DELETE FROM chat_attachments")
                    connection.execute("DELETE FROM chats_fts")
                    connection.execute("DELETE FROM chats")
                    connection.execute("DELETE FROM attachments")
            finally:
                connection.close()
        removed = self._unlink_blobs(att_ids)
        return removed + self._sweep_orphan_blob_files()

    def export_chats(
        self, *, include_attachments: bool = True
    ) -> list[dict[str, object]]:
        """Export all chats in recency order, optionally inlining attachment bytes."""
        cols = ", ".join((*_METADATA_COLUMNS, "messages_json"))
        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT {cols} FROM chats ORDER BY pinned DESC, updated_at DESC"
            ).fetchall()
        finally:
            connection.close()
        result: list[dict[str, object]] = []
        for row in rows:
            chat = self._row_to_metadata(row)
            messages = _safe_json_loads(row["messages_json"], [])
            if include_attachments and isinstance(messages, list):
                messages = self._hydrate_messages_for_export(messages)
            chat["messages"] = messages
            result.append(chat)
        return result

    def import_chats(
        self,
        chats: list[dict],
        *,
        only_missing: bool = False,
        skip_ids: set[str] | None = None,
        max_image_bytes: int | None = None,
        max_document_bytes: int | None = None,
        max_documents_per_message: int | None = None,
    ) -> int:
        """Import a list of chats, extracting inline attachments and skipping duplicates."""
        if not isinstance(chats, list):
            return 0
        existing_map: dict[str, float] = {}
        connection = self._connect()
        try:
            for row in connection.execute(
                "SELECT id, updated_at FROM chats"
            ).fetchall():
                existing_map[row["id"]] = _parse_iso_ts(row["updated_at"])
        finally:
            connection.close()

        imported = 0
        seen: set[str] = set()
        for entry in chats:
            if not isinstance(entry, dict):
                continue
            chat_id = str(entry.get("id") or "").strip()
            if not chat_id or chat_id in seen:
                continue
            if not isinstance(entry.get("messages"), list):
                continue
            if skip_ids and chat_id in skip_ids:
                continue
            if chat_id in existing_map:
                if only_missing:
                    continue
                if _parse_iso_ts(entry.get("updatedAt")) <= existing_map[chat_id]:
                    continue
            seen.add(chat_id)
            self.upsert_chat(
                entry,
                max_image_bytes=max_image_bytes,
                max_document_bytes=max_document_bytes,
                max_documents_per_message=max_documents_per_message,
            )
            imported += 1
        return imported
