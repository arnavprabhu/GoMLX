# SPDX-License-Identifier: Apache-2.0
"""Unit tests for omlx.chat_store SQLite and content-addressed blob storage."""

import base64
import hashlib
import sqlite3

import pytest

from omlx.chat_store import (
    ATTACHMENT_URL_PREFIX,
    ChatStore,
    format_data_url,
    parse_data_url,
    validate_attachment_mime_type,
)


def _sample_png_bytes() -> bytes:
    # Minimal valid 1x1 transparent PNG
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    )


def test_wal_mode_and_schema_version(tmp_path):
    store = ChatStore(tmp_path)
    conn = sqlite3.connect(store.db_path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        for table in ("chats_fts", "prompt_profiles"):
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            ).fetchone()
            assert exists is not None
    finally:
        conn.close()
    profiles = store.list_prompt_profiles()
    assert [p["name"] for p in profiles] == ["System Default"]


def test_corrupt_database_is_preserved_and_recovered(tmp_path):
    db_path = tmp_path / "chats.sqlite3"
    db_path.write_bytes(b"not a valid sqlite database at all")
    store = ChatStore(tmp_path)
    assert (tmp_path / "chats.sqlite3.corrupt").exists()
    assert store.list_chats() == []
    saved = store.upsert_chat({"id": "chat_ok", "title": "Recovered", "messages": []})
    assert saved["id"] == "chat_ok"


def test_content_addressed_attachment_dedup_and_confinement(tmp_path):
    store = ChatStore(tmp_path)
    payload = _sample_png_bytes()
    expected_id = hashlib.sha256(payload).hexdigest()

    first = store.save_attachment(
        payload, mime_type="image/png", filename="cat.png", kind="image"
    )
    second = store.save_attachment(
        payload, mime_type="image/png", filename="cat-copy.png", kind="image"
    )
    assert first["id"] == expected_id
    assert second["id"] == expected_id
    assert first["url"] == f"{ATTACHMENT_URL_PREFIX}{expected_id}"
    assert (store.attachments_dir / expected_id).read_bytes() == payload

    loaded = store.get_attachment(expected_id)
    assert loaded is not None
    meta, path = loaded
    assert meta["mime_type"] == "image/png"
    assert path.resolve().is_relative_to(store.attachments_dir.resolve())

    # Path traversal and invalid IDs are rejected
    assert store.get_attachment("../chats.sqlite3") is None
    assert store.get_attachment("not-a-sha256") is None
    with pytest.raises(ValueError):
        store._confined_attachment_path("../../etc/passwd")


def test_list_chats_returns_metadata_without_messages(tmp_path):
    store = ChatStore(tmp_path)
    store.upsert_chat(
        {
            "id": "chat_1",
            "title": "Older",
            "pinned": False,
            "updatedAt": "2026-01-01T00:00:00Z",
            "messages": [{"id": "m1", "role": "user", "content": "secret payload"}],
        }
    )
    store.upsert_chat(
        {
            "id": "chat_2",
            "title": "Pinned",
            "pinned": True,
            "updatedAt": "2025-01-01T00:00:00Z",
            "messages": [{"id": "m2", "role": "user", "content": "pinned payload"}],
        }
    )
    listing = store.list_chats()
    assert [c["id"] for c in listing] == ["chat_2", "chat_1"]
    assert all("messages" not in c for c in listing)

    full = store.get_chat("chat_1")
    assert full is not None
    assert full["messages"][0]["content"] == "secret payload"


def test_branch_shares_attachments_and_delete_gc_respects_refcount(tmp_path):
    store = ChatStore(tmp_path)
    img_bytes = _sample_png_bytes()
    doc_bytes = b"%PDF-1.4 sample document bytes"
    tool_bytes = b"\x89PNG\r\n\x1a\nfake-tool-image"

    img_data_url = format_data_url("image/png", img_bytes)
    doc_data_url = format_data_url("application/pdf", doc_bytes)
    tool_data_url = format_data_url("image/png", tool_bytes)

    orig = store.upsert_chat(
        {
            "id": "chat_orig",
            "title": "Original",
            "updatedAt": "2026-01-01T00:00:00Z",
            "messages": [
                {
                    "id": "u1",
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_data_url}},
                        {
                            "type": "file",
                            "file": {
                                "filename": "report.pdf",
                                "mime_type": "application/pdf",
                                "file_data": doc_data_url,
                            },
                        },
                        {"type": "text", "text": "Analyze these"},
                    ],
                },
                {
                    "id": "t1",
                    "role": "tool",
                    "content": "ok",
                    "_images": [tool_data_url],
                },
            ],
        }
    )

    img_id = hashlib.sha256(img_bytes).hexdigest()
    doc_id = hashlib.sha256(doc_bytes).hexdigest()
    tool_id = hashlib.sha256(tool_bytes).hexdigest()

    assert orig["messages"][0]["content"][0]["image_url"]["attachment_id"] == img_id
    assert orig["messages"][0]["content"][1]["file"]["attachment_id"] == doc_id
    assert "file_data" not in orig["messages"][0]["content"][1]["file"]
    assert orig["messages"][1]["_images"] == [f"{ATTACHMENT_URL_PREFIX}{tool_id}"]

    for att_id in (img_id, doc_id, tool_id):
        assert (store.attachments_dir / att_id).is_file()

    # Branch shares image and document, drops tool image
    store.upsert_chat(
        {
            "id": "chat_branch",
            "title": "Branch of Original",
            "updatedAt": "2026-01-02T00:00:00Z",
            "messages": [orig["messages"][0]],
        }
    )

    # Deleting original removes unreferenced tool image, keeps shared image & doc
    deleted, removed_blobs = store.delete_chat("chat_orig")
    assert deleted is True
    assert removed_blobs == 1
    assert not (store.attachments_dir / tool_id).exists()
    assert (store.attachments_dir / img_id).is_file()
    assert (store.attachments_dir / doc_id).is_file()

    # Deleting branch removes the remaining blobs
    deleted, removed_blobs = store.delete_chat("chat_branch")
    assert deleted is True
    assert removed_blobs == 2
    assert not (store.attachments_dir / img_id).exists()
    assert not (store.attachments_dir / doc_id).exists()


def test_export_and_reimport_roundtrip_and_over_100_chats(tmp_path):
    store = ChatStore(tmp_path / "source")
    img_bytes = _sample_png_bytes()
    img_data_url = format_data_url("image/png", img_bytes)

    for i in range(105):
        content = (
            [
                {"type": "image_url", "image_url": {"url": img_data_url}},
                {"type": "text", "text": f"msg {i}"},
            ]
            if i == 0
            else f"msg {i}"
        )
        store.upsert_chat(
            {
                "id": f"chat_{i:03d}",
                "title": f"Chat {i}",
                "updatedAt": f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z",
                "messages": [{"id": f"u_{i}", "role": "user", "content": content}],
            }
        )

    assert len(store.list_chats()) == 105
    exported = store.export_chats(include_attachments=True)
    assert len(exported) == 105

    chat0 = next(c for c in exported if c["id"] == "chat_000")
    exported_url = chat0["messages"][0]["content"][0]["image_url"]["url"]
    assert exported_url.startswith("data:image/png;base64,")
    assert parse_data_url(exported_url) == ("image/png", img_bytes)

    # Re-import into a fresh store
    dest = ChatStore(tmp_path / "dest")
    count = dest.import_chats(exported)
    assert count == 105
    # Re-importing same snapshot with only_missing=True creates 0 duplicates
    assert dest.import_chats(exported, only_missing=True) == 0
    assert len(dest.list_chats()) == 105
    reloaded = dest.get_chat("chat_000")
    assert reloaded is not None
    att_id = reloaded["messages"][0]["content"][0]["image_url"]["attachment_id"]
    assert (dest.attachments_dir / att_id).read_bytes() == img_bytes


def test_mime_validation_rejects_invalid_and_mismatched_types(tmp_path):
    store = ChatStore(tmp_path)
    assert validate_attachment_mime_type("IMAGE/PNG; charset=x", "image") == "image/png"
    assert (
        validate_attachment_mime_type("text/plain; charset=utf-8", "document")
        == "text/plain"
    )
    with pytest.raises(ValueError):
        validate_attachment_mime_type("not a mime type", "document")
    with pytest.raises(ValueError):
        validate_attachment_mime_type("text/html", "image")
    with pytest.raises(ValueError):
        validate_attachment_mime_type("application/x-msdownload", "document")
    with pytest.raises(ValueError):
        validate_attachment_mime_type("image/png", "other")
    assert parse_data_url("data:image/png;charset=utf-8;base64,AQID") == (
        "image/png",
        b"\x01\x02\x03",
    )
    assert parse_data_url("data:bad mime;base64,AQID") is None
    with pytest.raises(ValueError):
        store.save_attachment(b"x", mime_type="text/html", kind="image")


def test_failed_upsert_rolls_back_newly_uploaded_attachments(tmp_path):
    store = ChatStore(tmp_path)
    img_bytes = _sample_png_bytes()
    doc_bytes = b"%PDF-1.4 document"
    with pytest.raises(ValueError, match="exceeds limit"):
        store.upsert_chat(
            {
                "id": "chat_failed",
                "messages": [
                    {
                        "id": "u1",
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": format_data_url("image/png", img_bytes)
                                },
                            },
                            {
                                "type": "file",
                                "file": {
                                    "filename": "big.pdf",
                                    "mime_type": "application/pdf",
                                    "file_data": format_data_url(
                                        "application/pdf", doc_bytes
                                    ),
                                },
                            },
                        ],
                    }
                ],
            },
            max_image_bytes=1024,
            max_document_bytes=4,
        )
    assert store.list_chats() == []
    assert list(store.attachments_dir.iterdir()) == []
    conn = sqlite3.connect(store.db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 0
    finally:
        conn.close()


def test_delete_and_clear_remove_orphan_blob_files(tmp_path):
    store = ChatStore(tmp_path)
    chat = store.upsert_chat({"id": "chat_1", "messages": []})
    assert chat["id"] == "chat_1"
    orphan_blob = store.attachments_dir / ("f" * 64)
    orphan_blob.write_bytes(b"orphaned")
    deleted, removed = store.delete_chat("chat_1")
    assert deleted is True
    assert removed == 1
    assert not orphan_blob.exists()

    store.upsert_chat({"id": "chat_2", "messages": []})
    orphan_blob.write_bytes(b"orphaned again")
    assert store.clear_all_chats() == 1
    assert not orphan_blob.exists()


def test_export_hydrates_file_parts_and_tool_images_and_preserves_fallbacks(tmp_path):
    store = ChatStore(tmp_path)
    doc_bytes = b"%PDF-1.4 exportable document"
    tool_bytes = b"\x89PNG\r\n\x1a\ntool-image-bytes"
    missing_tool_bytes = b"\x89PNG\r\n\x1a\nmissing-tool-image"

    doc_data_url = format_data_url("application/pdf", doc_bytes)
    tool_data_url = format_data_url("image/png", tool_bytes)
    missing_tool_data_url = format_data_url("image/png", missing_tool_bytes)

    saved = store.upsert_chat(
        {
            "id": "chat_media",
            "title": "Media",
            "updatedAt": "2026-01-03T00:00:00Z",
            "messages": [
                {
                    "id": "u1",
                    "role": "user",
                    "content": [
                        {
                            "type": "file",
                            "file": {
                                "filename": "notes.pdf",
                                "mime_type": "application/pdf",
                                "file_data": doc_data_url,
                            },
                        },
                        {"type": "text", "text": "Review attached"},
                    ],
                },
                {
                    "id": "t1",
                    "role": "tool",
                    "content": "rendered",
                    "_images": [tool_data_url, "", missing_tool_data_url],
                    "_imagesStripped": True,
                },
            ],
        }
    )

    tool_id = hashlib.sha256(tool_bytes).hexdigest()
    missing_tool_id = hashlib.sha256(missing_tool_bytes).hexdigest()
    missing_tool_url = f"{ATTACHMENT_URL_PREFIX}{missing_tool_id}"

    # Externalization strips empty strings in _images and removes _imagesStripped
    assert saved["messages"][1]["_images"] == [
        f"{ATTACHMENT_URL_PREFIX}{tool_id}",
        missing_tool_url,
    ]
    assert "_imagesStripped" not in saved["messages"][1]

    # Remove one blob from disk to verify silent fallback during export hydration
    (store.attachments_dir / missing_tool_id).unlink()

    exported = store.export_chats(include_attachments=True)
    assert len(exported) == 1
    exported_msgs = exported[0]["messages"]

    exported_file = exported_msgs[0]["content"][0]["file"]
    assert exported_file["filename"] == "notes.pdf"
    assert exported_file["mime_type"] == "application/pdf"
    assert parse_data_url(exported_file["file_data"]) == ("application/pdf", doc_bytes)
    assert exported_msgs[0]["content"][1] == {"type": "text", "text": "Review attached"}

    assert parse_data_url(exported_msgs[1]["_images"][0]) == ("image/png", tool_bytes)
    assert exported_msgs[1]["_images"][1] == missing_tool_url

    # Direct hydration preserves empty strings in _images and leaves _imagesStripped intact
    hydrated = store._hydrate_messages_for_export(
        [
            {
                "id": "t2",
                "role": "tool",
                "content": "rendered",
                "_images": [f"{ATTACHMENT_URL_PREFIX}{tool_id}", "", missing_tool_url],
                "_imagesStripped": True,
            }
        ]
    )
    assert parse_data_url(hydrated[0]["_images"][0]) == ("image/png", tool_bytes)
    assert hydrated[0]["_images"][1] == ""
    assert hydrated[0]["_images"][2] == missing_tool_url
    assert hydrated[0]["_imagesStripped"] is True


def test_upsert_chat_cleans_up_removed_orphan_attachments_respecting_refcount(tmp_path):
    store = ChatStore(tmp_path)
    shared_img = _sample_png_bytes()
    exclusive_doc = b"%PDF-1.4 exclusive document"
    exclusive_tool = b"\x89PNG\r\n\x1a\nexclusive-tool-image"

    shared_id = hashlib.sha256(shared_img).hexdigest()
    doc_id = hashlib.sha256(exclusive_doc).hexdigest()
    tool_id = hashlib.sha256(exclusive_tool).hexdigest()

    chat1 = store.upsert_chat(
        {
            "id": "chat_1",
            "title": "Primary",
            "updatedAt": "2026-01-01T00:00:00Z",
            "messages": [
                {
                    "id": "u1",
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": format_data_url("image/png", shared_img)
                            },
                        },
                        {
                            "type": "file",
                            "file": {
                                "filename": "exclusive.pdf",
                                "mime_type": "application/pdf",
                                "file_data": format_data_url(
                                    "application/pdf", exclusive_doc
                                ),
                            },
                        },
                    ],
                },
                {
                    "id": "t1",
                    "role": "tool",
                    "content": "ok",
                    "_images": [format_data_url("image/png", exclusive_tool)],
                },
            ],
        }
    )

    # Second chat references only the shared image
    store.upsert_chat(
        {
            "id": "chat_2",
            "title": "Secondary",
            "updatedAt": "2026-01-02T00:00:00Z",
            "messages": [
                {
                    "id": "u2",
                    "role": "user",
                    "content": [chat1["messages"][0]["content"][0]],
                }
            ],
        }
    )

    # Updating chat_1 to drop all attachments deletes only unreferenced ones
    store.upsert_chat(
        {
            "id": "chat_1",
            "title": "Primary updated",
            "updatedAt": "2026-01-03T00:00:00Z",
            "messages": [{"id": "u1", "role": "user", "content": "plain text now"}],
        }
    )

    assert (store.attachments_dir / shared_id).is_file()
    assert not (store.attachments_dir / doc_id).exists()
    assert not (store.attachments_dir / tool_id).exists()

    conn = sqlite3.connect(store.db_path)
    try:
        remaining_ids = {
            row[0] for row in conn.execute("SELECT id FROM attachments").fetchall()
        }
    finally:
        conn.close()
    assert remaining_ids == {shared_id}


def _create_v1_chat_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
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
    conn.execute("""
        CREATE TABLE attachments (
            id TEXT PRIMARY KEY,
            mime_type TEXT NOT NULL,
            filename TEXT NOT NULL DEFAULT '',
            size_bytes INTEGER NOT NULL,
            kind TEXT NOT NULL DEFAULT 'image',
            created_at TEXT NOT NULL
        )
        """)
    conn.execute("""
        CREATE TABLE chat_attachments (
            chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            attachment_id TEXT NOT NULL REFERENCES attachments(id),
            PRIMARY KEY (chat_id, attachment_id)
        )
        """)


def test_schema_v1_migrates_to_v3_preserving_chats_attachments_and_profiles(
    tmp_path,
):
    db_path = tmp_path / "chats.sqlite3"
    att_dir = tmp_path / "chat_attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    img_bytes = _sample_png_bytes()
    att_id = hashlib.sha256(img_bytes).hexdigest()
    (att_dir / att_id).write_bytes(img_bytes)

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            _create_v1_chat_schema(conn)
            conn.execute("""
                INSERT INTO chats (id, title, active_profile, messages_json, updated_at)
                VALUES ('chat_v1', 'Legacy Chat', 'Coder', '[]', '2026-01-01T00:00:00Z')
                """)
            conn.execute(
                """
                INSERT INTO attachments (id, mime_type, filename, size_bytes, kind, created_at)
                VALUES (?, 'image/png', 'old.png', ?, 'image', '2026-01-01T00:00:00Z')
                """,
                (att_id, len(img_bytes)),
            )
            conn.execute(
                "INSERT INTO chat_attachments (chat_id, attachment_id) VALUES ('chat_v1', ?)",
                (att_id,),
            )
            conn.execute("PRAGMA user_version=1")
    finally:
        conn.close()

    store = ChatStore(tmp_path)
    conn = sqlite3.connect(store.db_path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='chats_fts'"
            ).fetchone()
            is not None
        )
    finally:
        conn.close()

    chats = store.list_chats()
    assert len(chats) == 1
    assert chats[0]["id"] == "chat_v1"
    assert chats[0]["activeProfile"] == "Coder"
    assert store.get_attachment(att_id) is not None
    profiles = store.list_prompt_profiles()
    assert [p["name"] for p in profiles] == ["System Default"]


def test_schema_v2_migrates_to_v3_adding_prompt_profiles_and_preserving_fts(
    tmp_path,
):
    db_path = tmp_path / "chats.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            _create_v1_chat_schema(conn)
            conn.execute("""
                CREATE VIRTUAL TABLE chats_fts USING fts5(
                    chat_id UNINDEXED,
                    title,
                    body,
                    tokenize='unicode61'
                )
                """)
            conn.execute(
                """
                INSERT INTO chats (id, title, messages_json, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    "legacy_v2",
                    "Legacy V2 Thread",
                    '[{"id":"m1","role":"user","content":"Orbital mechanics notes"}]',
                    "2026-01-01T00:00:00Z",
                ),
            )
            conn.execute(
                "INSERT INTO chats_fts (chat_id, title, body) VALUES (?, ?, ?)",
                (
                    "legacy_v2",
                    "Legacy V2 Thread",
                    "Orbital mechanics notes",
                ),
            )
            conn.execute("PRAGMA user_version=2")
    finally:
        conn.close()

    store = ChatStore(tmp_path)
    conn = sqlite3.connect(store.db_path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
    finally:
        conn.close()

    loaded = store.get_chat("legacy_v2")
    assert loaded is not None
    assert loaded["title"] == "Legacy V2 Thread"
    assert [h["id"] for h in store.search_chats("mechanics")] == ["legacy_v2"]
    profiles = store.list_prompt_profiles()
    assert [p["name"] for p in profiles] == ["System Default"]


def test_schema_v1_to_v3_migration_backfills_fts_and_rejects_future_version(tmp_path):
    db_path = tmp_path / "chats.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        _create_v1_chat_schema(conn)
        conn.execute(
            """
            INSERT INTO chats (id, title, messages_json, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                "legacy_1",
                "Legacy Thread",
                '[{"id":"m1","role":"assistant","content":"Quantum entanglement summary"}]',
                "2026-01-01T00:00:00Z",
            ),
        )
        conn.execute("PRAGMA user_version=1")
        conn.commit()
    finally:
        conn.close()

    store = ChatStore(tmp_path)
    conn = sqlite3.connect(store.db_path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
    finally:
        conn.close()

    # Pre-existing chat is intact and immediately searchable via FTS5 backfill
    loaded = store.get_chat("legacy_1")
    assert loaded is not None
    assert loaded["title"] == "Legacy Thread"

    hits = store.search_chats("entanglement")
    assert [h["id"] for h in hits] == ["legacy_1"]
    assert "entanglement" in str(hits[0]["matchSnippet"]).lower()
    assert "messages" not in hits[0]
    assert [p["name"] for p in store.list_prompt_profiles()] == ["System Default"]

    # Unsupported future schema versions are rejected
    future_dir = tmp_path / "future"
    future_dir.mkdir()
    future_db = future_dir / "chats.sqlite3"
    fconn = sqlite3.connect(future_db)
    try:
        fconn.execute("PRAGMA user_version=99")
        fconn.commit()
    finally:
        fconn.close()
    with pytest.raises(ValueError, match="Unsupported chat store schema version"):
        ChatStore(future_dir)


def test_fts_extraction_excludes_attachments_base64_and_json_keys(tmp_path):
    store = ChatStore(tmp_path)
    img_bytes = _sample_png_bytes()
    img_data_url = format_data_url("image/png", img_bytes)
    img_hash = hashlib.sha256(img_bytes).hexdigest()

    store.upsert_chat(
        {
            "id": "chat_mm",
            "title": "Diagram Review",
            "updatedAt": "2026-01-02T00:00:00Z",
            "messages": [
                {
                    "id": "u1",
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_data_url}},
                        {"type": "text", "text": "Explain this photosynthesis diagram"},
                    ],
                },
                {
                    "id": "a1",
                    "role": "assistant",
                    "content": "Chloroplasts convert sunlight into chemical energy.",
                },
            ],
        }
    )

    assert [c["id"] for c in store.search_chats("photosynthesis")] == ["chat_mm"]
    assert [c["id"] for c in store.search_chats("Chloroplasts")] == ["chat_mm"]
    # Attachment hash, base64 payload, and JSON structural keys must not match
    assert store.search_chats(img_hash[:16]) == []
    assert store.search_chats("iVBORw0KGgo") == []
    assert store.search_chats("image_url") == []
    assert store.search_chats("assistant") == []


def test_fts_stays_in_sync_across_upsert_patch_import_delete_and_clear(tmp_path):
    store = ChatStore(tmp_path)
    store.upsert_chat(
        {
            "id": "c1",
            "title": "Alpha Title",
            "updatedAt": "2026-01-01T00:00:00Z",
            "messages": [
                {"id": "m1", "role": "user", "content": "original zebra token"}
            ],
        }
    )
    assert [c["id"] for c in store.search_chats("zebra")] == ["c1"]

    # Edit via upsert removes stale message text
    store.upsert_chat(
        {
            "id": "c1",
            "title": "Alpha Title",
            "updatedAt": "2026-01-02T00:00:00Z",
            "messages": [
                {"id": "m1", "role": "user", "content": "updated giraffe token"}
            ],
        }
    )
    assert store.search_chats("zebra") == []
    assert [c["id"] for c in store.search_chats("giraffe")] == ["c1"]

    # Rename via patch_chat updates title in FTS5 immediately without losing body
    store.patch_chat("c1", {"title": "Renamed Phoenix"})
    assert store.search_chats("Alpha") == []
    assert [c["id"] for c in store.search_chats("Phoenix")] == ["c1"]
    assert [c["id"] for c in store.search_chats("giraffe")] == ["c1"]

    # Import indexes imported chats
    imported = store.import_chats(
        [
            {
                "id": "c2",
                "title": "Imported Note",
                "updatedAt": "2026-01-03T00:00:00Z",
                "messages": [{"id": "m2", "role": "user", "content": "cobalt nebula"}],
            }
        ]
    )
    assert imported == 1
    assert [c["id"] for c in store.search_chats("nebula")] == ["c2"]

    # Delete removes from FTS5 immediately
    deleted, _ = store.delete_chat("c1")
    assert deleted is True
    assert store.search_chats("Phoenix") == []
    assert store.search_chats("giraffe") == []

    # Clear removes everything from FTS5
    store.clear_all_chats()
    assert store.search_chats("nebula") == []


def test_fts_search_escapes_special_chars_prioritizes_pinned_and_bounds_results(
    tmp_path,
):
    store = ChatStore(tmp_path)
    store.upsert_chat(
        {
            "id": "unpinned_recent",
            "title": "Recent Debug",
            "pinned": False,
            "updatedAt": "2026-02-05T00:00:00Z",
            "messages": [
                {
                    "id": "m1",
                    "role": "assistant",
                    "content": "Calling parse_header(req, opts) raised ERR:404 "
                    + ("x " * 120),
                }
            ],
        }
    )
    store.upsert_chat(
        {
            "id": "pinned_older",
            "title": "Pinned Debug",
            "pinned": True,
            "updatedAt": "2026-01-01T00:00:00Z",
            "messages": [
                {
                    "id": "m2",
                    "role": "assistant",
                    "content": "Remember parse_header(req, opts) and ERR:404 handling.",
                }
            ],
        }
    )

    # Special FTS5 characters and operators never raise errors
    for q in [
        "parse_header(req, opts)",
        "ERR:404",
        '"parse_header"',
        "parse* AND OR NOT",
        "***",
        "():\"'",
        "   ",
    ]:
        results = store.search_chats(q)
        assert isinstance(results, list)

    hits = store.search_chats("ERR:404")
    assert [h["id"] for h in hits] == ["pinned_older", "unpinned_recent"]
    assert all(len(str(h["matchSnippet"])) <= 160 for h in hits)

    limited = store.search_chats("ERR:404", limit=1)
    assert len(limited) == 1
    assert limited[0]["id"] == "pinned_older"


def test_fts_search_latency_under_100ms_for_1000_chats(tmp_path):
    import time

    store = ChatStore(tmp_path)
    conn = store._connect()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            for i in range(1000):
                chat_id = f"chat_{i:04d}"
                title = f"Conversation {i}"
                body = (
                    f"Detailed benchmark note {i} discussing latency and throughput."
                    if i != 777
                    else "Unique needle xylophone_calibration_token inside chat 777."
                )
                messages_json = (
                    f'[{{"id":"m{i}","role":"assistant","content":"{body}"}}]'
                )
                conn.execute(
                    """
                    INSERT INTO chats (id, title, messages_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        chat_id,
                        title,
                        messages_json,
                        f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}Z",
                    ),
                )
                conn.execute(
                    "INSERT INTO chats_fts (chat_id, title, body) VALUES (?, ?, ?)",
                    (chat_id, title, body),
                )
    finally:
        conn.close()

    t0 = time.perf_counter()
    hits = store.search_chats("xylophone_calibration_token")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert [h["id"] for h in hits] == ["chat_0777"]
    assert elapsed_ms < 100.0, f"Expected < 100ms, got {elapsed_ms:.2f}ms"


def test_prompt_profiles_crud_rename_delete_and_chat_references(tmp_path):
    store = ChatStore(tmp_path)

    # Create profile with sampling params and structured output
    created = store.create_prompt_profile(
        {
            "name": "Reviewer",
            "content": "Review code carefully.",
            "params": {"temperature": 0.2, "top_p": 0.9},
            "structuredOutput": {
                "mode": "json_schema",
                "name": "review",
                "schemaText": '{"type":"object"}',
                "strict": True,
            },
        }
    )
    assert created["name"] == "Reviewer"
    assert created["params"] == {"temperature": 0.2, "top_p": 0.9}
    assert created["structuredOutput"]["mode"] == "json_schema"

    with pytest.raises(FileExistsError):
        store.create_prompt_profile({"name": "Reviewer", "content": "dup"})

    # System Default cannot be deleted or renamed
    with pytest.raises(ValueError):
        store.delete_prompt_profile("System Default")
    with pytest.raises(ValueError):
        store.rename_prompt_profile("System Default", "Other")
    with pytest.raises(ValueError):
        store.rename_prompt_profile("Reviewer", "System Default")

    # Link two chats to Reviewer and one to another profile
    store.upsert_chat(
        {
            "id": "c1",
            "title": "Chat 1",
            "activeProfile": "Reviewer",
            "messages": [],
        }
    )
    store.upsert_chat(
        {
            "id": "c2",
            "title": "Chat 2",
            "activeProfile": "System Default",
            "messages": [],
        }
    )

    # Rename updates profile and matching chats.active_profile atomically
    renamed = store.rename_prompt_profile("Reviewer", "Code Reviewer")
    assert renamed["name"] == "Code Reviewer"
    assert store.get_prompt_profile("Reviewer") is None
    assert store.get_prompt_profile("Code Reviewer") is not None
    assert store.get_chat("c1")["activeProfile"] == "Code Reviewer"
    assert store.get_chat("c2")["activeProfile"] == "System Default"

    # Delete removes profile and clears matching chats.active_profile
    assert store.delete_prompt_profile("Code Reviewer") is True
    assert store.delete_prompt_profile("Code Reviewer") is False
    assert store.get_chat("c1")["activeProfile"] is None
    assert store.get_chat("c2")["activeProfile"] == "System Default"


def test_prompt_profiles_export_import_merge_and_limits(tmp_path):
    store = ChatStore(tmp_path)
    store.upsert_prompt_profile(
        {
            "name": "Analyst",
            "content": "v1",
            "params": {"temperature": 0.3},
            "updatedAt": "2026-02-01T10:00:00Z",
        }
    )

    exported = store.export_prompt_profiles()
    assert [p["name"] for p in exported] == ["System Default", "Analyst"]

    # only_missing skips existing profiles and preserves customized System Default
    imported_legacy = store.import_prompt_profiles(
        [
            {"name": "System Default", "content": "Custom default"},
            {"name": "Analyst", "content": "older-or-local", "params": {}},
            {"name": "Writer", "content": "Write well", "params": {"temperature": 0.8}},
        ],
        only_missing=True,
    )
    assert imported_legacy == 2  # blank System Default + missing Writer
    assert store.get_prompt_profile("System Default")["content"] == "Custom default"
    assert store.get_prompt_profile("Analyst")["content"] == "v1"
    assert store.get_prompt_profile("Writer")["content"] == "Write well"

    # Manual import does not overwrite newer entries by default
    skipped_older = store.import_prompt_profiles(
        [
            {
                "name": "Analyst",
                "content": "stale",
                "params": {},
                "updatedAt": "2026-01-01T00:00:00Z",
            }
        ],
        only_missing=False,
    )
    assert skipped_older == 0
    assert store.get_prompt_profile("Analyst")["content"] == "v1"

    # Newer timestamp updates on manual import
    updated_newer = store.import_prompt_profiles(
        [
            {
                "name": "Analyst",
                "content": "v2",
                "params": {"temperature": 0.1},
                "updatedAt": "2026-03-01T00:00:00Z",
            }
        ],
        only_missing=False,
    )
    assert updated_newer == 1
    assert store.get_prompt_profile("Analyst")["content"] == "v2"

    # Invalid schemas and payload limits raise ValueError
    with pytest.raises(ValueError):
        store.import_prompt_profiles("not-a-list")
    with pytest.raises(ValueError):
        store.import_prompt_profiles([{"name": ""}])
    with pytest.raises(ValueError):
        store.import_prompt_profiles([{"name": "Bad", "params": "not-an-object"}])
    with pytest.raises(ValueError):
        store.import_prompt_profiles(
            [{"name": f"P{i}", "content": ""} for i in range(205)]
        )
