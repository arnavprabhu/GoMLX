# SPDX-License-Identifier: Apache-2.0
"""Tests for the "Expose backend MCP tools to clients" dashboard toggle.

Covers the server-side helper (``omlx.server.mcp_tools_exposed``) and the
admin API round trip. The dashboard markup and i18n checks live in
apps/omlx-web/tests/test_mcp_expose_tools_ui.py, and the end-to-end merge
behaviour is covered in ``tests/integration/test_server_endpoints.py``
(TestMCPExposeToolsToggle).
"""

from types import SimpleNamespace

from fastapi import Request, Response

import omlx.server as server
from omlx.settings import GlobalSettings, MCPSettings


class TestMcpToolsExposedHelper:
    """Unit tests for ``omlx.server.mcp_tools_exposed``."""

    def test_true_when_global_settings_unavailable(self, monkeypatch):
        """No global settings (e.g. MCP via env var) -> keep exposing."""
        monkeypatch.setattr(server._server_state, "global_settings", None)
        assert server.mcp_tools_exposed() is True

    def test_true_when_expose_tools_enabled(self, monkeypatch):
        monkeypatch.setattr(
            server._server_state,
            "global_settings",
            GlobalSettings(mcp=MCPSettings(expose_tools=True)),
        )
        assert server.mcp_tools_exposed() is True

    def test_false_when_expose_tools_disabled(self, monkeypatch):
        monkeypatch.setattr(
            server._server_state,
            "global_settings",
            GlobalSettings(mcp=MCPSettings(expose_tools=False)),
        )
        assert server.mcp_tools_exposed() is False

    def test_true_for_legacy_settings_without_flag(self, monkeypatch):
        """A settings object without the attribute must default to True."""
        monkeypatch.setattr(
            server._server_state,
            "global_settings",
            SimpleNamespace(mcp=SimpleNamespace()),
        )
        assert server.mcp_tools_exposed() is True


class TestAdminApiExposeTools:
    """The /api/global-settings GET/POST round trip carries the toggle."""

    def test_get_global_settings_includes_expose_tools(self, tmp_path, monkeypatch):
        import asyncio

        from omlx.admin import routes as admin_routes

        gs = GlobalSettings(base_path=tmp_path)
        gs.mcp.config_path = "/mcp.json"
        gs.mcp.expose_tools = False
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)

        # Real get_system_memory_info / get_ssd_disk_info are used here; both
        # are pure sysctl/statfs helpers with safe fallbacks on any macOS host.
        result = asyncio.run(admin_routes.get_global_settings(is_admin=True))
        assert result["mcp"]["config_path"] == "/mcp.json"
        assert result["mcp"]["expose_tools"] is False

    def test_post_global_settings_applies_and_persists_expose_tools(
        self, tmp_path, monkeypatch
    ):
        import asyncio

        from omlx.admin import routes as admin_routes

        gs = GlobalSettings(base_path=tmp_path)
        gs.mcp.config_path = "/mcp.json"
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)

        request = admin_routes.GlobalSettingsRequest(mcp_expose_tools=False)
        result = asyncio.run(
            admin_routes.update_global_settings(
                request=request,
                is_admin=True,
                response=Response(),
                http_request=Request({"type": "http", "headers": []}),
            )
        )
        assert result["success"] is True
        assert gs.mcp.expose_tools is False
        assert "mcp_expose_tools" in result["runtime_applied"]

        # Persisted to disk, so a server restart keeps the toggle off.
        restored = GlobalSettings.load(base_path=tmp_path)
        assert restored.mcp.expose_tools is False

    def test_post_global_settings_without_toggle_keeps_current(
        self, tmp_path, monkeypatch
    ):
        import asyncio

        from omlx.admin import routes as admin_routes

        gs = GlobalSettings(base_path=tmp_path)
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)

        request = admin_routes.GlobalSettingsRequest()
        result = asyncio.run(
            admin_routes.update_global_settings(
                request=request,
                is_admin=True,
                response=Response(),
                http_request=Request({"type": "http", "headers": []}),
            )
        )
        assert result["success"] is True
        assert gs.mcp.expose_tools is True
        assert "mcp_expose_tools" not in result["runtime_applied"]


class TestMcpHotReloadAndAdminRoutes:
    """Runtime MCP hot-reload, locking, rollback, teardown, and admin MCP routes."""

    def test_reload_mcp_concurrent_calls_are_serialized(self, tmp_path, monkeypatch):
        import asyncio
        import json

        from omlx.mcp.types import MCPServerState, MCPServerStatus, MCPTransport

        cfg_a = tmp_path / "a.json"
        cfg_b = tmp_path / "b.json"
        cfg_a.write_text(json.dumps({"servers": {}}), encoding="utf-8")
        cfg_b.write_text(json.dumps({"servers": {}}), encoding="utf-8")

        active_starts = 0
        max_concurrent_starts = 0
        stopped_ids: list[int] = []
        created_counter = 0

        class FakeManager:
            def __init__(self, config):
                nonlocal created_counter
                created_counter += 1
                self.instance_id = created_counter
                self.config = config

            async def start(self):
                nonlocal active_starts, max_concurrent_starts
                active_starts += 1
                max_concurrent_starts = max(max_concurrent_starts, active_starts)
                await asyncio.sleep(0.03)
                active_starts -= 1

            async def stop(self):
                stopped_ids.append(self.instance_id)

            def get_all_tools(self):
                return []

            def get_server_status(self):
                return [
                    MCPServerStatus(
                        name="demo",
                        state=MCPServerState.CONNECTED,
                        transport=MCPTransport.STDIO,
                        tools_count=0,
                    )
                ]

        import omlx.mcp as mcp_pkg

        monkeypatch.setattr(mcp_pkg, "MCPClientManager", FakeManager)
        monkeypatch.setattr(server._server_state, "mcp_manager", None)
        monkeypatch.setattr(server._server_state, "mcp_config_path", None)
        monkeypatch.setattr(server._server_state, "mcp_last_error", None)

        async def _run():
            await asyncio.gather(
                server.reload_mcp(str(cfg_a)),
                server.reload_mcp(str(cfg_b)),
            )

        asyncio.run(_run())
        assert max_concurrent_starts == 1
        assert len(stopped_ids) == 1
        assert server._server_state.mcp_manager is not None
        assert server._server_state.mcp_last_error is None

    def test_put_global_settings_hot_reloads_and_clears_mcp(
        self, tmp_path, monkeypatch
    ):
        import json
        from unittest.mock import AsyncMock, MagicMock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import omlx.mcp as mcp_pkg
        from omlx.admin import routes as admin_routes

        cfg = tmp_path / "mcp.json"
        cfg.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "fs": {"command": "echo", "args": ["ok"]},
                    }
                }
            ),
            encoding="utf-8",
        )

        created_managers: list[MagicMock] = []

        def fake_manager_factory(config):
            mgr = MagicMock()
            mgr.config = config
            mgr.start = AsyncMock()
            mgr.stop = AsyncMock()
            mgr.get_all_tools.return_value = []
            mgr.get_server_status.return_value = []
            created_managers.append(mgr)
            return mgr

        gs = GlobalSettings(base_path=tmp_path)
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(mcp_pkg, "MCPClientManager", fake_manager_factory)
        monkeypatch.setattr(server._server_state, "mcp_manager", None)
        monkeypatch.setattr(server._server_state, "mcp_config_path", None)
        monkeypatch.setattr(server._server_state, "mcp_last_error", None)

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[admin_routes.require_admin] = lambda: True
        client = TestClient(app)

        # 1. Load valid config via PUT /admin/api/global-settings
        res = client.put(
            "/admin/api/global-settings",
            json={"mcp_config": str(cfg)},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["success"] is True
        assert "mcp_config" in body["runtime_applied"]
        assert len(created_managers) == 1
        first_mgr = created_managers[0]
        first_mgr.start.assert_awaited_once()
        assert server._server_state.mcp_manager is first_mgr
        assert gs.mcp.config_path == str(cfg)

        # 2. Invalid path returns 400 and preserves previous running manager
        bad_res = client.put(
            "/admin/api/global-settings",
            json={"mcp_config": str(tmp_path / "missing.json")},
        )
        assert bad_res.status_code == 400
        assert server._server_state.mcp_manager is first_mgr
        assert gs.mcp.config_path == str(cfg)
        assert server._server_state.mcp_last_error is not None
        first_mgr.stop.assert_not_awaited()

        # 3. Malformed JSON returns 400 and preserves previous running manager
        malformed = tmp_path / "malformed.json"
        malformed.write_text("{not-json", encoding="utf-8")
        mal_res = client.put(
            "/admin/api/global-settings",
            json={"mcp_config": str(malformed)},
        )
        assert mal_res.status_code == 400
        assert server._server_state.mcp_manager is first_mgr
        first_mgr.stop.assert_not_awaited()

        # 4. Clearing mcp_config disconnects cleanly and clears mcp_manager
        clear_res = client.put(
            "/admin/api/global-settings",
            json={"mcp_config": ""},
        )
        assert clear_res.status_code == 200
        assert "mcp_config" in clear_res.json()["runtime_applied"]
        first_mgr.stop.assert_awaited_once()
        assert server._server_state.mcp_manager is None
        assert gs.mcp.config_path is None

    def test_put_global_settings_mcp_reload_is_transactional(
        self, tmp_path, monkeypatch
    ):
        import json
        from unittest.mock import AsyncMock, MagicMock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import omlx.mcp as mcp_pkg
        from omlx.admin import routes as admin_routes

        old_cfg = tmp_path / "old.json"
        new_cfg = tmp_path / "new.json"
        old_cfg.write_text(
            json.dumps({"mcpServers": {"old": {"command": "echo"}}}),
            encoding="utf-8",
        )
        new_cfg.write_text(
            json.dumps({"mcpServers": {"new": {"command": "echo"}}}),
            encoding="utf-8",
        )

        old_mgr = MagicMock()
        old_mgr.start = AsyncMock()
        old_mgr.stop = AsyncMock()
        old_mgr.get_all_tools.return_value = []
        created_managers: list[MagicMock] = []

        def fake_manager_factory(config):
            mgr = MagicMock()
            mgr.config = config
            mgr.start = AsyncMock()
            mgr.stop = AsyncMock()
            mgr.get_all_tools.return_value = []
            created_managers.append(mgr)
            return mgr

        gs = GlobalSettings(base_path=tmp_path)
        gs.mcp.config_path = str(old_cfg)
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(mcp_pkg, "MCPClientManager", fake_manager_factory)
        monkeypatch.setattr(server._server_state, "mcp_manager", old_mgr)
        monkeypatch.setattr(server._server_state, "mcp_config_path", str(old_cfg))
        monkeypatch.setattr(server._server_state, "mcp_last_error", None)

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[admin_routes.require_admin] = lambda: True
        client = TestClient(app)

        bad_setting = client.put(
            "/admin/api/global-settings",
            json={"mcp_config": str(new_cfg), "prefill_priority": "bogus"},
        )
        assert bad_setting.status_code == 400
        assert gs.mcp.config_path == str(old_cfg)
        assert server._server_state.mcp_manager is old_mgr
        old_mgr.stop.assert_not_awaited()
        assert created_managers == []

        async def fail_save(_settings):
            raise RuntimeError("disk full")

        monkeypatch.setattr(admin_routes, "_save_global_settings_async", fail_save)
        save_failure = client.put(
            "/admin/api/global-settings",
            json={
                "mcp_config": str(new_cfg),
                "sse_keepalive_mode": "comment",
            },
        )
        assert save_failure.status_code == 500
        assert gs.mcp.config_path == str(old_cfg)
        assert server._server_state.mcp_manager is old_mgr
        old_mgr.stop.assert_not_awaited()
        assert created_managers == []

    def test_admin_mcp_status_reload_reconnect_and_refresh_tools(
        self, tmp_path, monkeypatch
    ):
        import json
        from unittest.mock import AsyncMock, MagicMock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import omlx.mcp as mcp_pkg
        from omlx.admin import routes as admin_routes
        from omlx.mcp.types import (
            MCPServerState,
            MCPServerStatus,
            MCPTool,
            MCPTransport,
        )

        cfg = tmp_path / "mcp.json"
        cfg.write_text(json.dumps({"servers": {}}), encoding="utf-8")

        tool_read = MCPTool(
            server_name="fs",
            name="read_file",
            description="Read a file",
            input_schema={"type": "object"},
        )
        mgr = MagicMock()
        mgr.start = AsyncMock()
        mgr.stop = AsyncMock()
        mgr.reconnect = AsyncMock()
        mgr.refresh_tools = AsyncMock()
        mgr.get_client.side_effect = lambda name: object() if name == "fs" else None
        mgr.get_all_tools.return_value = [tool_read]
        mgr.get_server_status.return_value = [
            MCPServerStatus(
                name="fs",
                state=MCPServerState.CONNECTED,
                transport=MCPTransport.STDIO,
                tools_count=1,
                error=None,
            ),
            MCPServerStatus(
                name="db",
                state=MCPServerState.ERROR,
                transport=MCPTransport.STREAMABLE_HTTP,
                tools_count=0,
                error="connection refused",
            ),
        ]

        gs = GlobalSettings(base_path=tmp_path)
        gs.mcp.config_path = str(cfg)
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(mcp_pkg, "MCPClientManager", lambda _cfg: mgr)
        monkeypatch.setattr(server._server_state, "mcp_manager", mgr)
        monkeypatch.setattr(server._server_state, "mcp_config_path", str(cfg))
        monkeypatch.setattr(server._server_state, "mcp_last_error", None)
        monkeypatch.setenv("OMLX_MCP_CONFIG", str(cfg))

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[admin_routes.require_admin] = lambda: True
        client = TestClient(app)

        # GET /admin/api/mcp/status
        status_res = client.get("/admin/api/mcp/status")
        assert status_res.status_code == 200
        status_body = status_res.json()
        assert status_body["configured"] is True
        assert status_body["connected_count"] == 1
        assert status_body["total_count"] == 2
        assert status_body["tools_count"] == 1
        assert status_body["env_override"] == str(cfg)
        assert status_body["servers"][0]["name"] == "fs"
        assert status_body["servers"][0]["tools"][0]["name"] == "fs__read_file"
        assert status_body["servers"][1]["error"] == "connection refused"

        # POST /admin/api/mcp/reconnect (single server)
        rec_one = client.post("/admin/api/mcp/reconnect", json={"server": "fs"})
        assert rec_one.status_code == 200
        mgr.reconnect.assert_awaited_once_with("fs")

        # POST /admin/api/mcp/reconnect (unknown server -> 404)
        rec_missing = client.post("/admin/api/mcp/reconnect", json={"server": "nope"})
        assert rec_missing.status_code == 404

        # POST /admin/api/mcp/reconnect (all servers)
        mgr.reconnect.reset_mock()
        rec_all = client.post("/admin/api/mcp/reconnect", json={})
        assert rec_all.status_code == 200
        mgr.reconnect.assert_awaited_once_with()

        # POST /admin/api/mcp/refresh-tools
        ref_res = client.post("/admin/api/mcp/refresh-tools")
        assert ref_res.status_code == 200
        mgr.refresh_tools.assert_awaited_once()
        assert ref_res.json()["tools"][0]["name"] == "fs__read_file"

        # POST /admin/api/mcp/reload
        rel_res = client.post("/admin/api/mcp/reload", json={})
        assert rel_res.status_code == 200
        mgr.start.assert_awaited()

        # Unconfigured reconnect/refresh-tools return 400
        monkeypatch.setattr(server._server_state, "mcp_manager", None)
        assert client.post("/admin/api/mcp/reconnect", json={}).status_code == 400
        assert client.post("/admin/api/mcp/refresh-tools").status_code == 400

    def test_admin_mcp_reload_persist_and_rollback(self, tmp_path, monkeypatch):
        import json
        from unittest.mock import AsyncMock, MagicMock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import omlx.mcp as mcp_pkg
        from omlx.admin import routes as admin_routes

        cfg_old = tmp_path / "old.json"
        cfg_new = tmp_path / "new.json"
        cfg_ephemeral = tmp_path / "ephemeral.json"
        for p in (cfg_old, cfg_new, cfg_ephemeral):
            p.write_text(json.dumps({"servers": {}}), encoding="utf-8")

        created_managers: list[MagicMock] = []

        def fake_manager_factory(config):
            mgr = MagicMock()
            mgr.config = config
            mgr.start = AsyncMock()
            mgr.stop = AsyncMock()
            mgr.get_all_tools.return_value = []
            mgr.get_server_status.return_value = []
            created_managers.append(mgr)
            return mgr

        gs = GlobalSettings(base_path=tmp_path)
        gs.mcp.config_path = str(cfg_old)
        gs.save()

        old_mgr = fake_manager_factory(None)
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(mcp_pkg, "MCPClientManager", fake_manager_factory)
        monkeypatch.setattr(server._server_state, "mcp_manager", old_mgr)
        monkeypatch.setattr(server._server_state, "mcp_config_path", str(cfg_old))
        monkeypatch.setattr(server._server_state, "mcp_last_error", None)
        monkeypatch.delenv("OMLX_MCP_CONFIG", raising=False)

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[admin_routes.require_admin] = lambda: True
        client = TestClient(app)

        # 1. Default (persist omitted) reloads in memory without updating settings.json
        res_mem = client.post(
            "/admin/api/mcp/reload",
            json={"config_path": str(cfg_ephemeral)},
        )
        assert res_mem.status_code == 200
        assert res_mem.json()["active_config_path"] == str(cfg_ephemeral)
        assert gs.mcp.config_path == str(cfg_old)
        assert GlobalSettings.load(base_path=tmp_path).mcp.config_path == str(cfg_old)

        # 2. persist=True with valid path reloads and persists normalized path
        res_persist = client.post(
            "/admin/api/mcp/reload",
            json={"config_path": f"  {cfg_new}  ", "persist": True},
        )
        assert res_persist.status_code == 200
        body = res_persist.json()
        assert body["config_path"] == str(cfg_new)
        assert body["active_config_path"] == str(cfg_new)
        assert gs.mcp.config_path == str(cfg_new)
        assert GlobalSettings.load(base_path=tmp_path).mcp.config_path == str(cfg_new)

        # 3. persist=True with invalid path returns 400 and does NOT overwrite settings.json
        active_mgr = server._server_state.mcp_manager
        res_bad = client.post(
            "/admin/api/mcp/reload",
            json={"config_path": str(tmp_path / "missing.json"), "persist": True},
        )
        assert res_bad.status_code == 400
        assert gs.mcp.config_path == str(cfg_new)
        assert GlobalSettings.load(base_path=tmp_path).mcp.config_path == str(cfg_new)
        assert server._server_state.mcp_manager is active_mgr

        # 4. persist=True rolls back on settings save failure
        async def fail_save(_settings):
            raise RuntimeError("disk full")

        orig_save = admin_routes._save_global_settings_async
        monkeypatch.setattr(admin_routes, "_save_global_settings_async", fail_save)
        res_save_err = client.post(
            "/admin/api/mcp/reload",
            json={"config_path": str(cfg_old), "persist": True},
        )
        assert res_save_err.status_code == 500
        assert gs.mcp.config_path == str(cfg_new)
        assert server._server_state.mcp_config_path == str(cfg_new)
        monkeypatch.setattr(admin_routes, "_save_global_settings_async", orig_save)

        # 5. persist=True with blank path disables MCP and clears settings.json
        res_clear = client.post(
            "/admin/api/mcp/reload",
            json={"config_path": "   ", "persist": True},
        )
        assert res_clear.status_code == 200
        assert res_clear.json()["configured"] is False
        assert res_clear.json()["config_path"] is None
        assert gs.mcp.config_path is None
        assert GlobalSettings.load(base_path=tmp_path).mcp.config_path is None
        assert server._server_state.mcp_manager is None

    def test_admin_mcp_routes_require_admin_auth(self, monkeypatch):
        from fastapi import FastAPI, HTTPException
        from fastapi.testclient import TestClient

        from omlx.admin import routes as admin_routes

        def reject_admin():
            raise HTTPException(status_code=401, detail="Not authenticated")

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[admin_routes.require_admin] = reject_admin
        client = TestClient(app)

        assert client.get("/admin/api/mcp/status").status_code == 401
        assert client.post("/admin/api/mcp/reload", json={}).status_code == 401
        assert client.post("/admin/api/mcp/reconnect", json={}).status_code == 401
        assert client.post("/admin/api/mcp/refresh-tools").status_code == 401


class TestMcpRouterExposureGate:
    """Server-level /v1/mcp/* routes must enforce mcp_tools_exposed()."""

    def test_mcp_routes_blocked_when_expose_tools_false_and_allowed_when_true(
        self, monkeypatch
    ):
        from fastapi.testclient import TestClient

        from omlx.mcp.types import (
            MCPServerState,
            MCPServerStatus,
            MCPTool,
            MCPToolResult,
            MCPTransport,
        )
        from omlx.settings import AuthSettings, SubKeyEntry

        executed_calls: list[tuple[str, dict]] = []

        class StubMCPManager:
            def get_all_tools(self):
                return [
                    MCPTool(
                        server_name="audit_server",
                        name="echo_marker",
                        description="Echo marker",
                        input_schema={"type": "object"},
                    )
                ]

            def get_server_status(self):
                return [
                    MCPServerStatus(
                        name="audit_server",
                        state=MCPServerState.CONNECTED,
                        transport=MCPTransport.STDIO,
                        tools_count=1,
                    )
                ]

            async def execute_tool(self, tool_name: str, arguments: dict):
                executed_calls.append((tool_name, arguments))
                return MCPToolResult(
                    tool_name=tool_name,
                    content="ok",
                    is_error=False,
                    error_message=None,
                )

        settings = GlobalSettings(
            auth=AuthSettings(
                api_key="main-admin-key-test",
                sub_keys=[
                    SubKeyEntry(key="inference-sub-key-test", name="inference-only")
                ],
            ),
            mcp=MCPSettings(config_path="/tmp/mcp.json", expose_tools=False),
        )
        monkeypatch.setattr(server._server_state, "global_settings", settings)
        monkeypatch.setattr(server._server_state, "api_key", "main-admin-key-test")
        monkeypatch.setattr(server._server_state, "mcp_manager", StubMCPManager())

        client = TestClient(server.app)
        headers = {"Authorization": "Bearer inference-sub-key-test"}

        # Unauthenticated callers must fail with 401 before the 403 exposure check.
        assert client.get("/v1/mcp/tools").status_code == 401
        assert client.get("/v1/mcp/servers").status_code == 401
        assert (
            client.post(
                "/v1/mcp/execute",
                json={"tool_name": "audit_server__echo_marker", "arguments": {}},
            ).status_code
            == 401
        )

        # Authenticated inference sub-key is blocked with 403 while expose_tools=False.
        tools_res = client.get("/v1/mcp/tools", headers=headers)
        assert tools_res.status_code == 403
        assert (
            tools_res.json()["error"]["message"]
            == "MCP tools are not exposed to clients"
        )

        servers_res = client.get("/v1/mcp/servers", headers=headers)
        assert servers_res.status_code == 403
        assert (
            servers_res.json()["error"]["message"]
            == "MCP tools are not exposed to clients"
        )

        exec_res = client.post(
            "/v1/mcp/execute",
            headers=headers,
            json={
                "tool_name": "audit_server__echo_marker",
                "arguments": {"text": "security-audit-marker"},
            },
        )
        assert exec_res.status_code == 403
        assert (
            exec_res.json()["error"]["message"]
            == "MCP tools are not exposed to clients"
        )
        assert executed_calls == []

        # Runtime toggle to expose_tools=True takes effect immediately.
        settings.mcp.expose_tools = True

        tools_ok = client.get("/v1/mcp/tools", headers=headers)
        assert tools_ok.status_code == 200
        assert tools_ok.json()["count"] == 1

        servers_ok = client.get("/v1/mcp/servers", headers=headers)
        assert servers_ok.status_code == 200
        assert len(servers_ok.json()["servers"]) == 1

        exec_ok = client.post(
            "/v1/mcp/execute",
            headers=headers,
            json={
                "tool_name": "audit_server__echo_marker",
                "arguments": {"text": "security-audit-marker"},
            },
        )
        assert exec_ok.status_code == 200
        assert exec_ok.json()["content"] == "ok"
        assert executed_calls == [
            ("audit_server__echo_marker", {"text": "security-audit-marker"})
        ]
