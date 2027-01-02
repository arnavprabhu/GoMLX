# SPDX-License-Identifier: Apache-2.0
"""Tests for admin-authenticated chat history and attachment endpoints."""

import base64
import inspect
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.admin import routes as admin_routes
from omlx.admin.auth import require_admin
from omlx.chat_store import ChatStore, format_data_url
from omlx.settings import GlobalSettings


def _sample_png() -> bytes:
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    )


@pytest.fixture
def chat_client(tmp_path, monkeypatch):
    store = ChatStore(tmp_path)
    gs = GlobalSettings(base_path=tmp_path)
    gs.server.max_image_upload_size = "1KB"
    gs.integrations.markitdown_max_file_size_mb = 1
    gs.integrations.markitdown_max_files_per_request = 2

    admin_routes.set_chat_store(store)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)

    app = FastAPI()
    app.include_router(admin_routes.router)
    app.dependency_overrides[require_admin] = lambda: True
    with TestClient(app) as client:
        yield client, store, gs
    admin_routes.set_chat_store(None)


def test_chat_routes_are_sync_to_avoid_blocking_event_loop():
    for fn in (
        admin_routes.list_chats,
        admin_routes.search_chats,
        admin_routes.export_chats,
        admin_routes.import_chats,
        admin_routes.upload_chat_attachment,
        admin_routes.get_chat_attachment,
        admin_routes.clear_all_chats,
        admin_routes.get_chat,
        admin_routes.upsert_chat,
        admin_routes.patch_chat,
        admin_routes.delete_chat,
    ):
        assert not inspect.iscoroutinefunction(fn), f"{fn.__name__} must be sync"


def test_all_chat_routes_require_admin(chat_client):
    client, _, _ = chat_client
    client.app.dependency_overrides.clear()
    with (
        patch("omlx.admin.auth.verify_session", return_value=False),
        patch("omlx.admin.auth._get_global_settings", return_value=None),
    ):
        assert client.get("/admin/api/chats").status_code == 401
        assert client.get("/admin/api/chats/search?q=hello").status_code == 401
        assert client.get("/admin/api/chats/export").status_code == 401
        assert (
            client.post("/admin/api/chats/import", json={"chats": []}).status_code
            == 401
        )
        assert client.get("/admin/api/chats/chat_1").status_code == 401
        assert (
            client.put("/admin/api/chats/chat_1", json={"messages": []}).status_code
            == 401
        )
        assert (
            client.patch("/admin/api/chats/chat_1", json={"pinned": True}).status_code
            == 401
        )
        assert client.delete("/admin/api/chats/chat_1").status_code == 401
        assert client.delete("/admin/api/chats").status_code == 401
        assert (
            client.post(
                "/admin/api/chats/attachments",
                json={"data": format_data_url("image/png", _sample_png())},
            ).status_code
            == 401
        )
        assert client.get("/admin/api/chats/attachments/" + "a" * 64).status_code == 401


def test_attachment_upload_headers_xss_protection_and_size_limits(chat_client):
    client, _, gs = chat_client

    # Raster image served inline with nosniff + sandbox CSP
    png_resp = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": format_data_url("image/png", _sample_png()),
            "filename": "photo.png",
            "kind": "image",
        },
    )
    assert png_resp.status_code == 200
    png_meta = png_resp.json()
    dl_png = client.get(png_meta["url"])
    assert dl_png.status_code == 200
    assert dl_png.headers["x-content-type-options"] == "nosniff"
    assert "sandbox" in dl_png.headers["content-security-policy"]
    assert dl_png.headers["content-disposition"] == "inline"
    assert dl_png.headers["content-type"].startswith("image/png")
    assert dl_png.content == _sample_png()

    # SVG and HTML must never be served inline or with active script MIME type
    svg_bytes = (
        b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
    )
    svg_resp = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": format_data_url("image/svg+xml", svg_bytes),
            "filename": "evil.svg",
            "kind": "image",
        },
    )
    assert svg_resp.status_code == 200
    dl_svg = client.get(svg_resp.json()["url"])
    assert dl_svg.status_code == 200
    assert dl_svg.headers["x-content-type-options"] == "nosniff"
    assert "sandbox" in dl_svg.headers["content-security-policy"]
    assert dl_svg.headers["content-disposition"].startswith("attachment;")
    assert dl_svg.headers["content-type"].startswith("application/octet-stream")

    html_bytes = b"<html><body><script>alert(1)</script></body></html>"
    html_resp = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": format_data_url("text/html", html_bytes),
            "filename": "page.html",
            "kind": "document",
        },
    )
    assert html_resp.status_code == 200
    dl_html = client.get(html_resp.json()["url"])
    assert dl_html.status_code == 200
    assert dl_html.headers["x-content-type-options"] == "nosniff"
    assert dl_html.headers["content-disposition"].startswith("attachment;")
    assert dl_html.headers["content-type"].startswith("application/octet-stream")

    # Exceeding configured max_image_upload_size (1KB in fixture) returns 413
    too_big = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": format_data_url("image/png", b"x" * 2048),
            "kind": "image",
        },
    )
    assert too_big.status_code == 413

    # Path traversal returns 404
    assert (
        client.get("/admin/api/chats/attachments/..%2Fchats.sqlite3").status_code == 404
    )


def test_attachment_upload_rejects_invalid_and_mismatched_mime_types(chat_client):
    client, store, _ = chat_client
    invalid = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": "data:not a mime type;base64,AQID",
            "kind": "document",
        },
    )
    assert invalid.status_code == 400

    wrong_kind = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": format_data_url("text/html", b"<script>alert(1)</script>"),
            "kind": "image",
        },
    )
    assert wrong_kind.status_code == 400

    mismatch = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": format_data_url("text/html", b"<script>alert(1)</script>"),
            "mime_type": "image/png",
            "kind": "image",
        },
    )
    assert mismatch.status_code == 400

    executable = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": format_data_url("application/x-msdownload", b"MZ"),
            "filename": "evil.exe",
            "kind": "document",
        },
    )
    assert executable.status_code == 400
    assert list(store.attachments_dir.iterdir()) == []


def test_chat_crud_branch_gc_export_and_migration_idempotency(chat_client):
    client, store, _ = chat_client

    att = client.post(
        "/admin/api/chats/attachments",
        json={
            "data": format_data_url("image/png", _sample_png()),
            "filename": "img.png",
            "kind": "image",
        },
    ).json()

    chat_body = {
        "title": "Multimodal Chat",
        "manualTitle": True,
        "pinned": False,
        "model": "qwen-vl",
        "messages": [
            {
                "id": "u1",
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": att["url"],
                            "attachment_id": att["id"],
                            "mime_type": "image/png",
                        },
                    },
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ],
        "updatedAt": "2026-02-01T12:00:00Z",
    }

    put_resp = client.put("/admin/api/chats/chat_1", json=chat_body)
    assert put_resp.status_code == 200

    # Sidebar listing omits messages
    list_resp = client.get("/admin/api/chats").json()
    assert len(list_resp["chats"]) == 1
    assert "messages" not in list_resp["chats"][0]

    # Patch metadata (pin + rename)
    patch_resp = client.patch(
        "/admin/api/chats/chat_1",
        json={"pinned": True, "title": "Pinned Multimodal"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["pinned"] is True
    assert patch_resp.json()["title"] == "Pinned Multimodal"

    # Branch shares attachment
    branch_body = {**chat_body, "title": "Branch of Pinned Multimodal"}
    assert (
        client.put("/admin/api/chats/chat_branch", json=branch_body).status_code == 200
    )

    # Delete original -> attachment survives because branch references it
    del_orig = client.delete("/admin/api/chats/chat_1")
    assert del_orig.status_code == 200
    assert del_orig.json()["deleted_attachments"] == 0
    assert client.get(att["url"]).status_code == 200

    # Export includes inline base64 payload
    exported = client.get("/admin/api/chats/export").json()
    assert len(exported) == 1
    assert exported[0]["id"] == "chat_branch"
    assert exported[0]["messages"][0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )

    # Delete branch -> attachment is garbage collected
    del_branch = client.delete("/admin/api/chats/chat_branch")
    assert del_branch.status_code == 200
    assert del_branch.json()["deleted_attachments"] == 1
    assert client.get(att["url"]).status_code == 404

    # Migration import with only_missing is idempotent
    first_import = client.post(
        "/admin/api/chats/import",
        json={"chats": exported, "only_missing": True},
    )
    assert first_import.status_code == 200
    assert first_import.json()["imported"] == 1
    second_import = client.post(
        "/admin/api/chats/import",
        json={"chats": exported, "only_missing": True},
    )
    assert second_import.status_code == 200
    assert second_import.json()["imported"] == 0
    assert len(store.list_chats()) == 1


def test_chat_search_route_precedence_special_chars_and_bounds(chat_client):
    client, _, _ = chat_client

    client.put(
        "/admin/api/chats/chat_a",
        json={
            "title": "Database Notes",
            "pinned": False,
            "updatedAt": "2026-02-02T00:00:00Z",
            "messages": [
                {
                    "id": "m1",
                    "role": "assistant",
                    "content": "Use SQLite FTS5 for sub-100ms search across ERR:404 logs.",
                }
            ],
        },
    )
    client.put(
        "/admin/api/chats/chat_b",
        json={
            "title": "Pinned Ops",
            "pinned": True,
            "updatedAt": "2026-02-01T00:00:00Z",
            "messages": [
                {
                    "id": "m2",
                    "role": "user",
                    "content": "Investigate ERR:404 and parse_header(req) regressions.",
                }
            ],
        },
    )

    # Static /api/chats/search route wins over /api/chats/{chat_id}
    resp = client.get("/admin/api/chats/search", params={"q": "SQLite"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "SQLite"
    assert [c["id"] for c in body["chats"]] == ["chat_a"]
    assert "messages" not in body["chats"][0]
    assert "FTS5" in body["chats"][0]["matchSnippet"]

    # Special FTS5 characters and operators return HTTP 200 without errors
    for q in ("ERR:404", "parse_header(req)", '"SQLite"*', "AND OR NOT", "***", "():"):
        special = client.get("/admin/api/chats/search", params={"q": q})
        assert special.status_code == 200

    # Pinned priority + limit parameter
    pinned_first = client.get(
        "/admin/api/chats/search", params={"q": "ERR:404", "limit": 1}
    )
    assert pinned_first.status_code == 200
    assert [c["id"] for c in pinned_first.json()["chats"]] == ["chat_b"]

    # Empty query returns empty list
    empty = client.get("/admin/api/chats/search", params={"q": "   "})
    assert empty.status_code == 200
    assert empty.json() == {"chats": [], "query": ""}

    # Out-of-bounds limit is rejected by FastAPI validation
    assert (
        client.get(
            "/admin/api/chats/search", params={"q": "ERR", "limit": 201}
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/admin/api/chats/search", params={"q": "ERR", "limit": 0}
        ).status_code
        == 422
    )
    client, store, _ = chat_client

    # Initial list always contains System Default
    initial = client.get("/admin/api/prompt-profiles")
    assert initial.status_code == 200
    assert [p["name"] for p in initial.json()["profiles"]] == ["System Default"]

    # Create a custom profile
    create_resp = client.post(
        "/admin/api/prompt-profiles",
        json={
            "name": "Coding Assistant",
            "content": "Be concise and accurate.",
            "params": {"temperature": 0.2},
            "structuredOutput": {
                "mode": "json_object",
                "name": "response",
                "schemaText": "",
                "strict": True,
            },
        },
    )
    assert create_resp.status_code == 200
    assert create_resp.json()["name"] == "Coding Assistant"

    # Duplicate create returns 409
    dup_resp = client.post(
        "/admin/api/prompt-profiles",
        json={"name": "Coding Assistant", "content": "dup"},
    )
    assert dup_resp.status_code == 409

    # Update via PUT
    put_resp = client.put(
        "/admin/api/prompt-profiles/Coding%20Assistant",
        json={
            "content": "Updated instructions.",
            "params": {"temperature": 0.15},
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["content"] == "Updated instructions."

    # Link a chat to Coding Assistant
    assert (
        client.put(
            "/admin/api/chats/chat_prof_1",
            json={
                "title": "Profile Chat",
                "activeProfile": "Coding Assistant",
                "messages": [],
            },
        ).status_code
        == 200
    )

    # Rename updates profile and linked chat activeProfile
    rename_resp = client.post(
        "/admin/api/prompt-profiles/rename",
        json={"oldName": "Coding Assistant", "newName": "Senior Engineer"},
    )
    assert rename_resp.status_code == 200
    assert rename_resp.json()["profile"]["name"] == "Senior Engineer"
    assert store.get_chat("chat_prof_1")["activeProfile"] == "Senior Engineer"

    # Cannot delete or rename System Default
    assert (
        client.delete("/admin/api/prompt-profiles/System%20Default").status_code == 400
    )
    assert (
        client.post(
            "/admin/api/prompt-profiles/rename",
            json={"oldName": "System Default", "newName": "Renamed Default"},
        ).status_code
        == 400
    )

    # Export returns downloadable JSON bundle
    export_resp = client.get("/admin/api/prompt-profiles/export")
    assert export_resp.status_code == 200
    assert "omlx-prompt-profiles.json" in export_resp.headers["content-disposition"]
    assert export_resp.headers["x-content-type-options"] == "nosniff"
    exported = export_resp.json()
    assert [p["name"] for p in exported] == ["System Default", "Senior Engineer"]

    # Delete clears linked chat activeProfile
    del_resp = client.delete("/admin/api/prompt-profiles/Senior%20Engineer")
    assert del_resp.status_code == 200
    assert store.get_chat("chat_prof_1")["activeProfile"] is None
    assert (
        client.delete("/admin/api/prompt-profiles/Senior%20Engineer").status_code == 404
    )

    # Import restores exported profile cleanly and is idempotent under only_missing
    import_resp = client.post(
        "/admin/api/prompt-profiles/import",
        json={"profiles": exported, "only_missing": True},
    )
    assert import_resp.status_code == 200
    assert import_resp.json()["imported"] == 1

    # Malformed import payloads return HTTP 400
    assert (
        client.post(
            "/admin/api/prompt-profiles/import",
            json={"profiles": "not-a-list"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/admin/api/prompt-profiles/import",
            json={"profiles": [{"name": ""}]},
        ).status_code
        == 400
    )
