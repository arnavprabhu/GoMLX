# SPDX-License-Identifier: Apache-2.0
"""HTTP contract for the browser admin pages and the session flows they use."""

import ast
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from omlx_web import routes as webui

from omlx import server
from omlx._version import __version__
from omlx.admin import auth
from omlx.admin import routes as admin_routes
from omlx.settings import GlobalSettings, SubKeyEntry

MAIN_KEY = "main-key-1234"
SUB_KEY = "sub-key-5678"
HTML = {"Accept": "text/html"}
JSON = {"Accept": "application/json"}


@pytest.fixture
def web(monkeypatch, tmp_path):
    settings = GlobalSettings(base_path=tmp_path)
    settings.server.host = "127.0.0.1"
    settings.auth.api_key = MAIN_KEY
    settings.auth.sub_keys = [SubKeyEntry(key=SUB_KEY, name="sub")]
    monkeypatch.setattr(server._server_state, "global_settings", settings)
    monkeypatch.setattr(server._server_state, "api_key", MAIN_KEY)
    monkeypatch.setattr(server._server_state, "bind_host", "127.0.0.1")
    monkeypatch.setattr(auth, "_get_global_settings", lambda: settings)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
    monkeypatch.setattr(admin_routes, "_get_server_state", lambda: server._server_state)
    return TestClient(server.app, follow_redirects=False), settings


def _login(client, remember=False):
    resp = client.post(
        "/admin/api/login", json={"api_key": MAIN_KEY, "remember": remember}
    )
    assert resp.status_code == 200, resp.text
    return resp


class TestLoginPage:
    @pytest.mark.parametrize("path", ["/admin", "/admin/"])
    def test_login_form_when_key_configured(self, web, path):
        client, _ = web
        resp = client.get(path, headers=HTML)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        assert "loginForm(true)" in resp.text

    def test_setup_form_without_key(self, web):
        client, settings = web
        settings.auth.api_key = None
        resp = client.get("/admin", headers=HTML)
        assert resp.status_code == 200
        assert "loginForm(false)" in resp.text

    def test_session_redirects_to_dashboard(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/admin", headers=HTML)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin/dashboard"

    def test_skip_auth_on_loopback_redirects_to_dashboard(self, web):
        client, settings = web
        settings.auth.skip_api_key_verification = True
        resp = client.get("http://127.0.0.1:8000/admin", headers=HTML)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin/dashboard"

    def test_skip_auth_on_network_bind_shows_login(self, web, monkeypatch):
        client, settings = web
        settings.auth.skip_api_key_verification = True
        monkeypatch.setattr(server._server_state, "bind_host", "0.0.0.0")
        resp = client.get("/admin", headers=HTML)
        assert resp.status_code == 200
        assert "loginForm(true)" in resp.text

    def test_fresh_loopback_setup_shows_keyless_option_and_copy_button(
        self, web, monkeypatch
    ):
        _, settings = web
        settings.auth.api_key = None
        monkeypatch.setattr(server._server_state, "api_key", None)
        local_client = TestClient(
            server.app,
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 50000),
            follow_redirects=False,
        )
        resp = local_client.get("/admin", headers=HTML)
        assert resp.status_code == 200
        assert "Continue without API key (localhost only)" in resp.text
        assert 'id="setup_copy_api_key"' in resp.text
        assert "Copy to clipboard" in resp.text
        assert "Copied!" in resp.text

        setup_resp = local_client.post(
            "/admin/api/setup-keyless-local",
            headers={"Origin": "http://127.0.0.1:8000"},
        )
        assert setup_resp.status_code == 200, setup_resp.text
        assert setup_resp.json()["success"] is True
        assert settings.auth.skip_api_key_verification is True

        redirect_resp = local_client.get("/admin", headers=HTML)
        assert redirect_resp.status_code == 302
        assert redirect_resp.headers["location"] == "/admin/dashboard"

    def test_fresh_network_bind_hides_keyless_option_and_rejects_endpoint(
        self, web, monkeypatch
    ):
        _, settings = web
        settings.auth.api_key = None
        settings.server.host = "0.0.0.0"
        monkeypatch.setattr(server._server_state, "api_key", None)
        monkeypatch.setattr(server._server_state, "bind_host", "0.0.0.0")
        local_client = TestClient(
            server.app,
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 50000),
            follow_redirects=False,
        )
        resp = local_client.get("/admin", headers=HTML)
        assert resp.status_code == 200
        main_html = resp.text.split("<main", 1)[1].split("</main>", 1)[0]
        assert "Continue without API key (localhost only)" not in main_html
        assert 'id="setup_keyless_local"' not in resp.text

        setup_resp = local_client.post(
            "/admin/api/setup-keyless-local",
            headers={"Origin": "http://127.0.0.1:8000"},
        )
        assert setup_resp.status_code == 403
        assert settings.auth.skip_api_key_verification is False


class TestProtectedPages:
    @pytest.mark.parametrize("path", ["/admin/dashboard", "/admin/chat"])
    def test_browser_without_session_redirects_to_login(self, web, path):
        client, _ = web
        resp = client.get(path, headers=HTML)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin"

    @pytest.mark.parametrize("path", ["/admin/dashboard", "/admin/chat"])
    def test_json_without_session_is_401(self, web, path):
        client, _ = web
        resp = client.get(path, headers=JSON)
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Admin authentication required"}

    def test_admin_api_html_without_session_redirects_to_login(self, web):
        client, _ = web
        resp = client.get("/admin/api/global-settings", headers=HTML)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin"

    def test_dashboard_renders_locale_version_and_static_urls(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/admin/dashboard", headers=HTML)
        assert resp.status_code == 200
        assert '<html lang="en">' in resp.text
        assert "window._t = {" in resp.text
        assert "Dashboard - GoMLX Admin" in resp.text
        assert __version__ in resp.text
        assert "/admin/static/js/dashboard.js?v=" in resp.text

    def test_chat_injects_main_key(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/admin/chat", headers=HTML)
        assert resp.status_code == 200
        assert f'const serverApiKey = "{MAIN_KEY}";' in resp.text
        assert "const apiKeyConfigured = true;" in resp.text
        assert "const keylessAllowed = false;" in resp.text

    def test_chat_keyless_loopback_without_api_key(self, web, monkeypatch):
        client, settings = web
        settings.auth.api_key = None
        settings.auth.skip_api_key_verification = True
        monkeypatch.setattr(server._server_state, "api_key", None)
        resp = client.get("http://127.0.0.1:8000/admin/chat", headers=HTML)
        assert resp.status_code == 200
        assert 'const serverApiKey = "";' in resp.text
        assert "const apiKeyConfigured = false;" in resp.text
        assert "const keylessAllowed = true;" in resp.text

    def test_chat_keyless_loopback_with_skip_verification(self, web):
        client, settings = web
        settings.auth.skip_api_key_verification = True
        resp = client.get("http://127.0.0.1:8000/admin/chat", headers=HTML)
        assert resp.status_code == 200
        assert f'const serverApiKey = "{MAIN_KEY}";' in resp.text
        assert "const apiKeyConfigured = true;" in resp.text
        assert "const keylessAllowed = true;" in resp.text

    def test_chat_non_loopback_disables_keyless(self, web, monkeypatch):
        client, settings = web
        settings.auth.skip_api_key_verification = True
        monkeypatch.setattr(server._server_state, "bind_host", "0.0.0.0")
        _login(client)
        resp = client.get("/admin/chat", headers=HTML)
        assert resp.status_code == 200
        assert "const apiKeyConfigured = true;" in resp.text
        assert "const keylessAllowed = false;" in resp.text

    def test_web_ui_host_wires_accepts_keyless_api(self):
        assert webui._host is not None
        assert webui._host.accepts_keyless_api is server._accepts_requests_without_key

    def test_language_change_applies_to_next_render(self, web):
        client, _ = web
        _login(client)
        try:
            resp = client.post("/admin/api/global-settings", json={"ui_language": "ko"})
            assert resp.status_code == 200, resp.text
            page = client.get("/admin/dashboard", headers=HTML).text
            assert '<html lang="ko">' in page
            assert "대시보드 - GoMLX 관리자" in page
        finally:
            client.post("/admin/api/global-settings", json={"ui_language": "en"})
        page = client.get("/admin/dashboard", headers=HTML).text
        assert '<html lang="en">' in page

    @pytest.mark.parametrize(
        "bad_lang", ["../en", "../../etc/passwd", "unknown", "", "EN", "en "]
    )
    def test_invalid_ui_language_rejected_with_400(self, web, bad_lang):
        client, settings = web
        _login(client)
        resp = client.post(
            "/admin/api/global-settings", json={"ui_language": bad_lang}
        )
        assert resp.status_code == 400
        assert settings.ui.language == "en"

    def test_login_page_escapes_html_in_locale_json(self, web, monkeypatch):
        client, _ = web
        payload = "</script><script>alert(1)</script>"
        monkeypatch.setitem(
            webui.templates.env.globals,
            "locale_data",
            {"app.title": payload},
        )
        monkeypatch.setitem(webui.templates.env.globals, "current_lang", "en")
        resp = client.get("/admin", headers=HTML)
        assert resp.status_code == 200
        assert payload not in resp.text
        assert r"\u003c/script\u003e\u003cscript\u003ealert(1)\u003c/script\u003e" in resp.text

    def test_supported_locales_match_bundled_files_and_settings(self):
        from omlx.settings import SUPPORTED_UI_LANGUAGES

        bundled = {p.stem for p in webui._i18n_dir.glob("*.json")}
        assert webui.SUPPORTED_LOCALES == bundled
        assert SUPPORTED_UI_LANGUAGES == bundled


class TestStaticFiles:
    @pytest.mark.parametrize(
        "path,media_type",
        [
            ("js/dashboard.js", "application/javascript"),
            ("css/tailwind.css", "text/css"),
            ("favicon.svg", "image/svg+xml"),
            ("omlx_preset.json", "application/octet-stream"),
        ],
    )
    def test_media_types(self, web, path, media_type):
        client, _ = web
        resp = client.get(f"/admin/static/{path}")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith(media_type)

    @pytest.mark.parametrize(
        "path", ["missing.js", "..%2f..%2fsettings.py", "%2e%2e/routes.py"]
    )
    def test_missing_or_traversal_is_404(self, web, path):
        client, _ = web
        assert client.get(f"/admin/static/{path}").status_code == 404


class TestSessionFlows:

    def _loopback_client(self, base_url="http://127.0.0.1:8000"):
        return TestClient(
            server.app,
            base_url=base_url,
            client=("127.0.0.1", 50000),
            follow_redirects=False,
        )

    def test_login_cookie_attributes(self, web):
        client, _ = web
        cookie = _login(client).headers["set-cookie"]
        assert "omlx_admin_session=" in cookie
        assert "HttpOnly" in cookie
        assert "SameSite=lax" in cookie
        assert "Max-Age=86400" in cookie
        assert "Secure" not in cookie

    def test_login_cookie_sets_secure_over_https_and_forwarded_proto(self, web):
        client, _ = web
        forwarded = client.post(
            "/admin/api/login",
            json={"api_key": MAIN_KEY},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert forwarded.status_code == 200
        assert "Secure" in forwarded.headers["set-cookie"]

        chained = client.post(
            "/admin/api/login",
            json={"api_key": MAIN_KEY},
            headers={"X-Forwarded-Proto": "https, http"},
        )
        assert chained.status_code == 200
        assert "Secure" in chained.headers["set-cookie"]

        direct_https = self._loopback_client(base_url="https://127.0.0.1:8000").post(
            "/admin/api/login",
            json={"api_key": MAIN_KEY},
        )
        assert direct_https.status_code == 200
        assert "Secure" in direct_https.headers["set-cookie"]

    def test_setup_api_key_cookie_sets_secure_over_forwarded_proto(self, web):
        _, settings = web
        settings.auth.api_key = None
        client = self._loopback_client()
        resp = client.post(
            "/admin/api/setup-api-key",
            json={"api_key": MAIN_KEY, "api_key_confirm": MAIN_KEY},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert resp.status_code == 200
        cookie = resp.headers["set-cookie"]
        assert "omlx_admin_session=" in cookie
        assert "HttpOnly" in cookie
        assert "SameSite=lax" in cookie
        assert "Secure" in cookie

    def test_logout_cookie_matches_secure_attribute(self, web):
        client, _ = web
        plain = client.post("/admin/api/logout")
        assert plain.status_code == 200
        assert "Secure" not in plain.headers["set-cookie"]

        proxied = client.post(
            "/admin/api/logout", headers={"X-Forwarded-Proto": "https"}
        )
        assert proxied.status_code == 200
        assert "Secure" in proxied.headers["set-cookie"]

    def test_remember_login_extends_cookie(self, web):
        client, _ = web
        cookie = _login(client, remember=True).headers["set-cookie"]
        assert "Max-Age=2592000" in cookie

    def test_auto_login_with_minted_one_time_code_and_no_replay(self, web):
        client = self._loopback_client()
        mint = client.post(
            "/admin/api/auto-login-code",
            headers={"Authorization": f"Bearer {MAIN_KEY}"},
        )
        assert mint.status_code == 200
        code = mint.json()["code"]
        assert code and code != MAIN_KEY

        resp = client.get(
            "/admin/auto-login",
            params={"code": code, "redirect": "/admin/chat"},
        )
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin/chat"
        assert "omlx_admin_session=" in resp.headers["set-cookie"]
        assert "Secure" not in resp.headers["set-cookie"]

        replay = client.get(
            "/admin/auto-login",
            params={"code": code, "redirect": "/admin/chat"},
        )
        assert replay.status_code == 302
        assert replay.headers["location"] == "/admin"
        assert "set-cookie" not in replay.headers

    def test_auto_login_sets_secure_over_forwarded_https(self, web):
        client = self._loopback_client()
        mint = client.post(
            "/admin/api/auto-login-code",
            headers={"X-API-Key": MAIN_KEY},
        )
        assert mint.status_code == 200
        code = mint.json()["code"]

        resp = client.get(
            "/admin/auto-login",
            params={"code": code, "redirect": "/admin/dashboard"},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin/dashboard"
        assert "Secure" in resp.headers["set-cookie"]

    def test_auto_login_code_endpoint_requires_main_key(self, web):
        non_loopback, _ = web
        remote_resp = non_loopback.post(
            "/admin/api/auto-login-code",
            headers={"Authorization": f"Bearer {MAIN_KEY}"},
        )
        assert remote_resp.status_code == 200

        loopback = self._loopback_client()
        for headers in (
            {},
            {"Authorization": f"Bearer {SUB_KEY}"},
            {"X-API-Key": SUB_KEY},
            {"Authorization": "Bearer wrong-key"},
        ):
            resp = loopback.post("/admin/api/auto-login-code", headers=headers)
            assert resp.status_code == 401

    @pytest.mark.parametrize("key", [MAIN_KEY, SUB_KEY, "wrong-key", ""])
    def test_auto_login_rejects_raw_query_keys(self, web, key):
        client, _ = web
        resp = client.get(
            "/admin/auto-login",
            params={"key": key, "redirect": "/admin/dashboard"},
        )
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin"
        assert "set-cookie" not in resp.headers

    def test_auto_login_rejects_foreign_redirect(self, web):
        client, _ = web
        resp = client.get(
            "/admin/auto-login",
            params={"code": "any-code", "redirect": "https://example.com"},
        )
        assert resp.status_code == 400


def test_root_is_not_routed(web):
    client, _ = web
    assert client.get("/").status_code == 404


def _imports_omlx(module: str) -> bool:
    return module == "omlx" or module.startswith("omlx.")


def test_web_ui_package_does_not_import_omlx():
    for source in Path(webui.__file__).parent.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                # Relative imports must stay inside the package.
                assert node.level <= 1, f"{source.name}: {ast.unparse(node)}"
                if node.level == 0:
                    assert not _imports_omlx(node.module or ""), ast.unparse(node)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not _imports_omlx(alias.name), ast.unparse(node)
