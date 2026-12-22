# SPDX-License-Identifier: Apache-2.0
"""Dashboard toggle markup and i18n keys for exposing backend MCP tools."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
I18N_DIR = ROOT / "omlx_web/i18n"
SETTINGS_TEMPLATE = ROOT / "omlx_web/templates/dashboard/_settings.html"
DASHBOARD_JS = ROOT / "omlx_web/static/js/dashboard.js"

REQUIRED_I18N_KEYS = {
    "settings.mcp.expose_tools",
    "settings.mcp.expose_tools_hint",
    "settings.mcp.config_path_hint",
    "settings.mcp.env_override_note",
    "settings.mcp.reload",
    "settings.mcp.save_and_reload",
    "settings.mcp.unsaved_path_hint",
    "settings.mcp.save_reload_success",
    "settings.mcp.loading_status",
    "settings.mcp.status_load_failed",
    "settings.mcp.retry",
    "settings.mcp.servers_heading",
    "settings.mcp.servers_summary",
    "settings.mcp.refresh_tools",
    "settings.mcp.refresh_tools_success",
    "settings.mcp.reconnect",
    "settings.mcp.reconnect_success",
    "settings.mcp.state_connected",
    "settings.mcp.state_error",
}


class TestDashboardToggleMarkup:
    """The Settings > Global Settings > MCP section renders live status and controls."""

    def test_toggle_bound_to_expose_tools(self):
        html = SETTINGS_TEMPLATE.read_text(encoding="utf-8")
        assert "globalSettings.mcp.expose_tools" in html
        assert "settings.mcp.expose_tools" in html
        assert "settings.mcp.expose_tools_hint" in html

    def test_mcp_card_has_live_badge_and_controls(self):
        html = SETTINGS_TEMPLATE.read_text(encoding="utf-8")
        start = html.index('id="settings-mcp"')
        end = html.index('id="settings-usage"', start)
        mcp_section = html[start:end]
        assert "settings.mcp.restart_badge" not in mcp_section
        assert "settings.resource.live_badge" in mcp_section
        assert "reloadMcp()" in mcp_section
        assert "mcpConfigPathDirty" in mcp_section
        assert "settings.mcp.save_and_reload" in mcp_section
        assert "settings.mcp.unsaved_path_hint" in mcp_section
        assert "mcpLoading" in mcp_section
        assert "settings.mcp.loading_status" in mcp_section
        assert "mcpLoadFailed" in mcp_section
        assert "loadMcpStatus()" in mcp_section
        assert "settings.mcp.retry" in mcp_section
        assert "refreshMcpTools()" in mcp_section
        assert "reconnectMcpServer(srv.name)" in mcp_section
        assert "toggleMcpServerTools(srv.name)" in mcp_section
        assert "ui.status_banner('mcpError'" in mcp_section
        assert "ui.status_banner('srv.error'" in mcp_section

    def test_dashboard_state_defaults_expose_tools_true(self):
        javascript = DASHBOARD_JS.read_text(encoding="utf-8")
        assert "mcp: { config_path: '', expose_tools: true }" in javascript
        assert "mcpLoadFailed: false" in javascript
        assert "get mcpConfigPathDirty()" in javascript
        assert "async loadMcpStatus()" in javascript
        assert "async reloadMcp()" in javascript
        assert "async reconnectMcpServer(serverName)" in javascript
        assert "async refreshMcpTools()" in javascript


class TestI18nKeys:
    """The new labels resolve in every locale and sparse catalogs stay valid subsets."""

    def test_expose_tools_keys_present_in_every_locale(self):
        from omlx_web import routes as webui

        for locale_path in sorted(I18N_DIR.glob("*.json")):
            locale = webui._load_locale(locale_path.stem)
            missing = {key for key in REQUIRED_I18N_KEYS if not locale.get(key)}
            assert not missing, f"{locale_path.name}: missing {sorted(missing)}"

    def test_all_locales_natively_translate_every_mcp_key(self):
        en_data = json.loads((I18N_DIR / "en.json").read_text(encoding="utf-8"))
        en_mcp_keys = {k for k in en_data if k.startswith("settings.mcp.")}
        assert len(en_mcp_keys) >= 35

        locale_files = sorted(I18N_DIR.glob("*.json"))
        assert len(locale_files) == 12
        for locale_path in locale_files:
            raw = json.loads(locale_path.read_text(encoding="utf-8"))
            missing = sorted(en_mcp_keys - set(raw.keys()))
            assert not missing, f"{locale_path.name} missing native MCP keys: {missing}"

    def test_locale_key_sets_identical(self):
        from omlx_web import routes as webui

        base = set(json.loads((I18N_DIR / "en.json").read_text(encoding="utf-8")))
        for locale_path in sorted(I18N_DIR.glob("*.json")):
            raw_keys = set(json.loads(locale_path.read_text(encoding="utf-8")))
            assert (
                raw_keys <= base
            ), f"{locale_path.name} has stale keys: {sorted(raw_keys - base)}"
            runtime_keys = set(webui._load_locale(locale_path.stem))
            assert runtime_keys == base, locale_path.name
