# SPDX-License-Identifier: Apache-2.0
"""Tests for admin authentication."""

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import omlx.admin.auth as admin_auth
import omlx.admin.routes as admin_routes
import omlx.server  # noqa: F401 — ensure server module is imported first
from omlx.settings import GlobalSettings

_LOOPBACK_REQUEST = SimpleNamespace(
    client=SimpleNamespace(host="127.0.0.1"),
    url=SimpleNamespace(hostname="127.0.0.1"),
    headers={},
)


def _mock_global_settings(api_key=None):
    """Create a mock GlobalSettings with the given API key."""
    mock = MagicMock()
    mock.auth.api_key = api_key
    mock.auth.skip_api_key_verification = False
    return mock


def _patch_getter(mock_settings):
    """Replace the module-level _get_global_settings with a lambda returning mock."""
    original = admin_routes._get_global_settings
    admin_routes._get_global_settings = lambda: mock_settings
    return original


def _restore_getter(original):
    """Restore the original _get_global_settings."""
    admin_routes._get_global_settings = original


class TestAutoLogin:
    """Tests for GET /admin/auto-login endpoint."""

    @pytest.fixture(autouse=True)
    def _web_ui_served(self, monkeypatch):
        # Headless servers answer 404 here; the redirects apply with the pages.
        monkeypatch.setattr(admin_auth, "_web_ui_enabled", True)

    def test_auto_login_success_redirects_to_dashboard(self):
        """Valid one-time code should redirect to the specified path with session cookie."""
        mock_settings = _mock_global_settings(api_key="test-key")
        original = _patch_getter(mock_settings)
        code = admin_auth.create_auto_login_code()
        try:
            result = asyncio.run(
                admin_routes.auto_login(
                    _LOOPBACK_REQUEST, code=code, redirect="/admin/dashboard"
                )
            )
            assert result.status_code == 302
            assert result.headers["location"] == "/admin/dashboard"
            cookie_header = result.headers.get("set-cookie", "")
            assert "omlx_admin_session" in cookie_header
            assert "Secure" not in cookie_header

            # Replaying the same code must fail without issuing a session cookie.
            replay = asyncio.run(
                admin_routes.auto_login(
                    _LOOPBACK_REQUEST, code=code, redirect="/admin/dashboard"
                )
            )
            assert replay.status_code == 302
            assert replay.headers["location"] == "/admin"
            assert "omlx_admin_session" not in replay.headers.get("set-cookie", "")
        finally:
            _restore_getter(original)

    def test_auto_login_success_redirects_to_chat(self):
        """Valid one-time code should redirect to chat page."""
        mock_settings = _mock_global_settings(api_key="test-key")
        original = _patch_getter(mock_settings)
        code = admin_auth.create_auto_login_code()
        try:
            result = asyncio.run(
                admin_routes.auto_login(
                    _LOOPBACK_REQUEST, code=code, redirect="/admin/chat"
                )
            )
            assert result.status_code == 302
            assert result.headers["location"] == "/admin/chat"
        finally:
            _restore_getter(original)

    def test_auto_login_expired_code_redirects_to_login(self):
        """Expired one-time code should redirect to login page without session cookie."""
        mock_settings = _mock_global_settings(api_key="correct-key")
        original = _patch_getter(mock_settings)
        code = admin_auth.create_auto_login_code(ttl_seconds=-1)
        try:
            result = asyncio.run(
                admin_routes.auto_login(
                    _LOOPBACK_REQUEST, code=code, redirect="/admin/dashboard"
                )
            )
            assert result.status_code == 302
            assert result.headers["location"] == "/admin"
            cookie_header = result.headers.get("set-cookie", "")
            assert "omlx_admin_session" not in cookie_header
        finally:
            _restore_getter(original)

    def test_auto_login_invalid_code_redirects_to_login(self):
        """Invalid code should redirect to login page without session cookie."""
        mock_settings = _mock_global_settings(api_key="correct-key")
        original = _patch_getter(mock_settings)
        try:
            result = asyncio.run(
                admin_routes.auto_login(
                    _LOOPBACK_REQUEST, code="wrong-code", redirect="/admin/dashboard"
                )
            )
            assert result.status_code == 302
            assert result.headers["location"] == "/admin"
            cookie_header = result.headers.get("set-cookie", "")
            assert "omlx_admin_session" not in cookie_header
        finally:
            _restore_getter(original)

    def test_auto_login_empty_code_redirects_to_login(self):
        """Empty code should redirect to login page."""
        mock_settings = _mock_global_settings(api_key="test-key")
        original = _patch_getter(mock_settings)
        try:
            result = asyncio.run(
                admin_routes.auto_login(
                    _LOOPBACK_REQUEST, code="", redirect="/admin/dashboard"
                )
            )
            assert result.status_code == 302
            assert result.headers["location"] == "/admin"
        finally:
            _restore_getter(original)

    def test_auto_login_no_server_key_redirects_to_login(self):
        """No server API key configured should redirect to login page."""
        mock_settings = _mock_global_settings(api_key=None)
        original = _patch_getter(mock_settings)
        code = admin_auth.create_auto_login_code()
        try:
            result = asyncio.run(
                admin_routes.auto_login(
                    _LOOPBACK_REQUEST, code=code, redirect="/admin/dashboard"
                )
            )
            assert result.status_code == 302
            assert result.headers["location"] == "/admin"
        finally:
            _restore_getter(original)

    def test_auto_login_invalid_redirect_returns_400(self):
        """Redirect path not starting with /admin should return 400."""
        mock_settings = _mock_global_settings(api_key="test-key")
        original = _patch_getter(mock_settings)
        try:
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(
                    admin_routes.auto_login(
                        _LOOPBACK_REQUEST, code="any-code", redirect="https://evil.com"
                    )
                )
            assert exc_info.value.status_code == 400
            assert "Invalid redirect path" in exc_info.value.detail
        finally:
            _restore_getter(original)

    def test_auto_login_redirect_to_admin_root(self):
        """Redirect to /admin (exact match) should be allowed."""
        mock_settings = _mock_global_settings(api_key="test-key")
        original = _patch_getter(mock_settings)
        code = admin_auth.create_auto_login_code()
        try:
            result = asyncio.run(
                admin_routes.auto_login(_LOOPBACK_REQUEST, code=code, redirect="/admin")
            )
            assert result.status_code == 302
            assert result.headers["location"] == "/admin"
        finally:
            _restore_getter(original)

    def test_is_https_request_detection(self):
        """is_https_request detects direct HTTPS and X-Forwarded-Proto."""
        assert admin_auth.is_https_request(
            SimpleNamespace(url=SimpleNamespace(scheme="https"), headers={})
        )
        assert admin_auth.is_https_request(
            SimpleNamespace(
                url=SimpleNamespace(scheme="http"),
                headers={"X-Forwarded-Proto": "https"},
            )
        )
        assert admin_auth.is_https_request(
            SimpleNamespace(
                url=SimpleNamespace(scheme="http"),
                headers={"x-forwarded-proto": "https, http"},
            )
        )
        assert not admin_auth.is_https_request(
            SimpleNamespace(
                url=SimpleNamespace(scheme="http"),
                headers={"X-Forwarded-Proto": "http, https"},
            )
        )
        assert not admin_auth.is_https_request(_LOOPBACK_REQUEST)


class TestSkipAdminAuth:
    """Tests for skipping admin auth when skip_api_key_verification is enabled."""

    def _mock_gs(self, skip=True, host="127.0.0.1"):
        mock = MagicMock()
        mock.auth.skip_api_key_verification = skip
        mock.server.host = host
        return mock

    def test_require_admin_skipped_on_localhost(self):
        """require_admin should pass when skip_api_key_verification=True."""
        gs = self._mock_gs(skip=True, host="127.0.0.1")
        original = admin_auth._get_global_settings
        admin_auth._get_global_settings = lambda: gs
        try:
            mock_request = MagicMock()
            mock_request.url.hostname = "127.0.0.1"
            mock_request.headers = {}
            mock_request.cookies.get.return_value = None  # No session cookie
            result = asyncio.run(admin_auth.require_admin(mock_request))
            assert result is True
        finally:
            admin_auth._get_global_settings = original

    def test_require_admin_not_skipped_on_network_host(self):
        """The no-auth switch must not bypass admin auth on a network bind."""
        gs = self._mock_gs(skip=True, host="0.0.0.0")
        original = admin_auth._get_global_settings
        admin_auth._get_global_settings = lambda: gs
        try:
            mock_request = MagicMock()
            mock_request.cookies.get.return_value = None
            mock_request.headers.get.return_value = "application/json"
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(admin_auth.require_admin(mock_request))
            assert exc_info.value.status_code == 401
        finally:
            admin_auth._get_global_settings = original

    def test_require_admin_not_skipped_when_disabled(self):
        """require_admin should still require auth when skip_api_key_verification=False."""
        gs = self._mock_gs(skip=False, host="127.0.0.1")
        original = admin_auth._get_global_settings
        admin_auth._get_global_settings = lambda: gs
        try:
            mock_request = MagicMock()
            mock_request.cookies.get.return_value = None
            mock_request.headers.get.return_value = "application/json"
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(admin_auth.require_admin(mock_request))
            assert exc_info.value.status_code == 401
        finally:
            admin_auth._get_global_settings = original

    @pytest.mark.parametrize(
        "path",
        [
            "/admin/api/models/nonexistent/load",
            "/admin/api/models/nonexistent/import-mtplx",
        ],
    )
    def test_load_auth_bypass_is_restricted_to_loopback(self, monkeypatch, path):
        from fastapi.testclient import TestClient

        gs = self._mock_gs(skip=True, host="0.0.0.0")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)
        response = TestClient(omlx.server.app, follow_redirects=False).post(path)
        assert response.status_code == 401


class TestUnconfiguredLoopbackAdminApi:
    """Tests for unconfigured loopback /admin/api/* requests."""

    @staticmethod
    def _make_gs(
        *,
        api_key: str | None = None,
        skip: bool = False,
        host: str = "127.0.0.1",
    ):
        gs = GlobalSettings()
        gs.server.host = host
        gs.auth.api_key = api_key
        gs.auth.skip_api_key_verification = skip
        return gs

    @staticmethod
    def _make_request(
        *,
        path: str = "/admin/api/models",
        peer_host: str = "127.0.0.1",
        url_host: str = "127.0.0.1",
        url_netloc: str | None = None,
        headers: dict[str, str] | None = None,
        server_host: str = "127.0.0.1",
    ):
        return SimpleNamespace(
            client=SimpleNamespace(host=peer_host),
            scope={"server": (server_host, 8000)},
            url=SimpleNamespace(
                hostname=url_host,
                netloc=url_netloc or f"{url_host}:8000",
                path=path,
            ),
            headers=headers or {},
            cookies={},
        )

    @pytest.mark.parametrize("web_ui_enabled", [True, False])
    def test_allows_unconfigured_loopback_api_request(
        self, monkeypatch, web_ui_enabled: bool
    ):
        """Local non-HTML /admin/api/* requests succeed when no API key is configured."""
        gs = self._make_gs(api_key=None, skip=False, host="127.0.0.1")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_auth, "_web_ui_enabled", web_ui_enabled)

        req = self._make_request(headers={"accept": "application/json"})
        assert asyncio.run(admin_auth.require_admin(req)) is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"headers": {"origin": "https://evil.example"}},
            {"url_host": "evil.example", "url_netloc": "evil.example:8000"},
            {"peer_host": "192.168.1.50"},
            {"path": "/admin/dashboard"},
        ],
    )
    def test_rejects_foreign_origin_rebound_host_remote_peer_or_non_api_path(
        self, monkeypatch, kwargs: dict
    ):
        """Foreign origins, DNS-rebound hosts, remote peers, and non-API paths get 401."""
        gs = self._make_gs(api_key=None, skip=False, host="127.0.0.1")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)

        req = self._make_request(**kwargs)
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(admin_auth.require_admin(req))
        assert exc_info.value.status_code == 401

    @pytest.mark.parametrize("bind_host", ["0.0.0.0", "::", "192.168.1.10"])
    def test_rejects_non_loopback_server_bind(self, monkeypatch, bind_host: str):
        """Unconfigured servers bound beyond loopback must never bypass require_admin."""
        gs = self._make_gs(api_key=None, skip=False, host=bind_host)
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)

        req = self._make_request()
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(admin_auth.require_admin(req))
        assert exc_info.value.status_code == 401

    def test_html_request_still_redirects_and_is_admin_request_stays_false(
        self, monkeypatch
    ):
        """Browser HTML navigation still hits the setup/login flow on fresh loopback servers."""
        gs = self._make_gs(api_key=None, skip=False, host="127.0.0.1")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_auth, "_web_ui_enabled", True)

        req = self._make_request(
            headers={"accept": "text/html,application/xhtml+xml"},
        )
        assert admin_routes.is_admin_request(req) is False
        with pytest.raises(admin_auth._RedirectToLogin):
            asyncio.run(admin_auth.require_admin(req))

    def test_bearer_token_on_unconfigured_server_returns_specific_401(
        self, monkeypatch
    ):
        """Sending a Bearer token when no server API key is set returns a specific 401 detail."""
        gs = self._make_gs(api_key=None, skip=False, host="127.0.0.1")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)

        req = self._make_request(headers={"authorization": "Bearer stale-key"})
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(admin_auth.require_admin(req))
        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "No server API key is configured"

    def test_configured_api_key_blocks_unauthenticated_loopback_and_sub_keys(
        self, monkeypatch
    ):
        """Setting api_key immediately requires auth on loopback and still rejects sub-keys."""
        from omlx.settings import SubKeyEntry

        gs = self._make_gs(api_key="main-secret-key", skip=False, host="127.0.0.1")
        gs.auth.sub_keys = [SubKeyEntry(key="sub-secret-key", name="inference")]
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)

        unauth_req = self._make_request(headers={"accept": "application/json"})
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(admin_auth.require_admin(unauth_req))
        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Admin authentication required"

        sub_key_req = self._make_request(
            headers={"authorization": "Bearer sub-secret-key"}
        )
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(admin_auth.require_admin(sub_key_req))
        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Invalid API key"

    @pytest.mark.parametrize("api_key", ["", "   ", "\t\n"])
    def test_blank_api_key_is_treated_as_unconfigured(self, monkeypatch, api_key: str):
        """Empty or whitespace-only API keys count as unconfigured."""
        gs = self._make_gs(api_key=api_key, skip=False, host="127.0.0.1")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)

        req = self._make_request(headers={"accept": "application/json"})
        assert asyncio.run(admin_auth.require_admin(req)) is True

        bearer_req = self._make_request(headers={"authorization": "Bearer any-key"})
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(admin_auth.require_admin(bearer_req))
        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "No server API key is configured"


class TestInitAuth:
    """Tests for init_auth() persistent secret key initialization."""

    def test_init_auth_sets_serializer(self):
        """init_auth should update the serializer with the provided key."""
        original_serializer = admin_auth._serializer
        try:
            admin_auth.init_auth("test-persistent-secret-key")
            # Create a token with the new serializer
            token = admin_auth.create_session_token()
            assert admin_auth.verify_session_token(token) is True
        finally:
            admin_auth._serializer = original_serializer

    def test_init_auth_env_var_takes_priority(self):
        """OMLX_SECRET_KEY env var should take priority over provided key."""
        original_serializer = admin_auth._serializer
        original_secret = admin_auth.SECRET_KEY
        try:
            with patch.dict("os.environ", {"OMLX_SECRET_KEY": "env-secret-key"}):
                admin_auth.init_auth("settings-secret-key")
                assert admin_auth.SECRET_KEY == "env-secret-key"
        finally:
            admin_auth._serializer = original_serializer
            admin_auth.SECRET_KEY = original_secret

    def test_init_auth_uses_provided_key_when_no_env(self):
        """Should use provided key when no OMLX_SECRET_KEY env var."""
        original_serializer = admin_auth._serializer
        original_secret = admin_auth.SECRET_KEY
        try:
            with patch.dict("os.environ", {}, clear=True):
                # Remove OMLX_SECRET_KEY if it exists
                import os

                os.environ.pop("OMLX_SECRET_KEY", None)
                admin_auth.init_auth("my-persistent-key")
                assert admin_auth.SECRET_KEY == "my-persistent-key"
        finally:
            admin_auth._serializer = original_serializer
            admin_auth.SECRET_KEY = original_secret

    def test_tokens_survive_reinit_with_same_key(self):
        """Tokens created before re-init should still be valid with same key."""
        original_serializer = admin_auth._serializer
        original_secret = admin_auth.SECRET_KEY
        try:
            key = "persistent-key-for-test"
            admin_auth.init_auth(key)
            token = admin_auth.create_session_token()

            # Re-initialize with same key (simulates server restart)
            admin_auth.init_auth(key)
            assert admin_auth.verify_session_token(token) is True
        finally:
            admin_auth._serializer = original_serializer
            admin_auth.SECRET_KEY = original_secret

    def test_tokens_invalid_after_reinit_with_different_key(self):
        """Tokens should be invalid after re-init with a different key."""
        original_serializer = admin_auth._serializer
        original_secret = admin_auth.SECRET_KEY
        try:
            admin_auth.init_auth("key-one")
            token = admin_auth.create_session_token()

            admin_auth.init_auth("key-two")
            assert admin_auth.verify_session_token(token) is False
        finally:
            admin_auth._serializer = original_serializer
            admin_auth.SECRET_KEY = original_secret


class TestRememberMe:
    """Tests for remember me session token functionality."""

    def test_create_token_default_no_remember(self):
        """Default token should not have remember flag."""
        token = admin_auth.create_session_token()
        # Verify it works with default max_age
        assert admin_auth.verify_session_token(token) is True

    def test_create_token_with_remember(self):
        """Token with remember=True should be valid."""
        token = admin_auth.create_session_token(remember=True)
        assert admin_auth.verify_session_token(token) is True

    def test_remember_token_has_extended_max_age(self):
        """Remember token should use 30-day max_age for verification."""
        token = admin_auth.create_session_token(remember=True)
        # Manually load the payload to check the remember flag
        data = admin_auth._serializer.loads(token, max_age=None)
        assert data["remember"] is True
        assert data["admin"] is True

    def test_non_remember_token_payload(self):
        """Non-remember token should have remember=False in payload."""
        token = admin_auth.create_session_token(remember=False)
        data = admin_auth._serializer.loads(token, max_age=None)
        assert data["remember"] is False
        assert data["admin"] is True

    def test_remember_me_max_age_constant(self):
        """REMEMBER_ME_MAX_AGE should be 30 days."""
        assert admin_auth.REMEMBER_ME_MAX_AGE == 2592000  # 30 * 24 * 60 * 60

    def test_session_max_age_constant(self):
        """SESSION_MAX_AGE should be 24 hours."""
        assert admin_auth.SESSION_MAX_AGE == 86400  # 24 * 60 * 60


class TestSessionApiKeyBinding:
    """Tests binding admin session tokens to the active main API key."""

    def test_token_invalidated_when_api_key_changes_with_same_secret(self, monkeypatch):
        """Changing global_settings.auth.api_key invalidates tokens even with same SECRET_KEY."""
        gs = _mock_global_settings(api_key="initial-key-1234")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_auth, "_serializer", admin_auth._serializer)
        monkeypatch.setattr(admin_auth, "SECRET_KEY", admin_auth.SECRET_KEY)
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        admin_auth.init_auth("fixed-signing-secret")

        short_token = admin_auth.create_session_token(remember=False)
        long_token = admin_auth.create_session_token(remember=True)
        assert admin_auth.verify_session_token(short_token) is True
        assert admin_auth.verify_session_token(long_token) is True

        gs.auth.api_key = "rotated-key-5678"
        assert admin_auth.verify_session_token(short_token) is False
        assert admin_auth.verify_session_token(long_token) is False

    def test_token_invalidated_when_api_key_cleared(self, monkeypatch):
        """Clearing global_settings.auth.api_key invalidates previously issued tokens."""
        gs = _mock_global_settings(api_key="initial-key-1234")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_auth, "_serializer", admin_auth._serializer)
        monkeypatch.setattr(admin_auth, "SECRET_KEY", admin_auth.SECRET_KEY)
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        admin_auth.init_auth("fixed-signing-secret")

        token = admin_auth.create_session_token(remember=True)
        assert admin_auth.verify_session_token(token) is True

        gs.auth.api_key = None
        assert admin_auth.verify_session_token(token) is False

    def test_legacy_token_without_key_tag_is_rejected(self, monkeypatch):
        """Pre-fix tokens omitting key_tag must be rejected."""
        gs = _mock_global_settings(api_key="initial-key-1234")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_auth, "_serializer", admin_auth._serializer)
        monkeypatch.setattr(admin_auth, "SECRET_KEY", admin_auth.SECRET_KEY)
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        admin_auth.init_auth("fixed-signing-secret")

        legacy_token = admin_auth._serializer.dumps({"admin": True, "remember": True})
        assert admin_auth.verify_session_token(legacy_token) is False

    def test_token_with_mismatched_key_tag_is_rejected(self, monkeypatch):
        """Tokens with a wrong key_tag must be rejected."""
        gs = _mock_global_settings(api_key="initial-key-1234")
        monkeypatch.setattr(admin_auth, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_auth, "_serializer", admin_auth._serializer)
        monkeypatch.setattr(admin_auth, "SECRET_KEY", admin_auth.SECRET_KEY)
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        admin_auth.init_auth("fixed-signing-secret")

        bad_token = admin_auth._serializer.dumps(
            {"admin": True, "remember": False, "key_tag": "0" * 64}
        )
        assert admin_auth.verify_session_token(bad_token) is False


class TestApiKeyRotationSessionInvalidation:
    """Route-level tests for session invalidation when rotating the main API key."""

    @staticmethod
    def _build_app(monkeypatch, initial_key: str = "initial-key-1234"):
        gs = GlobalSettings()
        gs.server.host = "127.0.0.1"
        gs.auth.api_key = initial_key
        gs.auth.secret_key = "initial-secret-key-0123456789abcdef"

        monkeypatch.setattr(admin_auth, "_serializer", admin_auth._serializer)
        monkeypatch.setattr(admin_auth, "SECRET_KEY", admin_auth.SECRET_KEY)
        monkeypatch.setattr(
            admin_auth, "_get_global_settings", admin_auth._get_global_settings
        )
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(
            admin_routes, "_save_global_settings_async", _make_async_return(None)
        )
        monkeypatch.setattr(omlx.server._server_state, "api_key", initial_key)
        admin_auth.init_auth(gs.auth.secret_key, lambda: gs)

        app = FastAPI()
        app.include_router(admin_routes.router)
        return app, gs

    @pytest.mark.parametrize("remember", [False, True])
    def test_bearer_rotation_invalidates_prior_session_cookie(
        self, monkeypatch, remember: bool
    ):
        """Rotating API key via Bearer token revokes pre-rotation session cookies."""
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        initial_key = "initial-key-1234"
        rotated_key = "rotated-key-5678"
        app, gs = self._build_app(monkeypatch, initial_key=initial_key)
        initial_secret = gs.auth.secret_key

        client = TestClient(app)
        login_resp = client.post(
            "/admin/api/login",
            json={"api_key": initial_key, "remember": remember},
        )
        assert login_resp.status_code == 200
        old_cookie = login_resp.cookies.get(admin_auth.SESSION_COOKIE_NAME)
        assert old_cookie

        bearer_client = TestClient(app)
        rotate_resp = bearer_client.post(
            "/admin/api/global-settings",
            json={"api_key": rotated_key},
            headers={"Authorization": f"Bearer {initial_key}"},
        )
        assert rotate_resp.status_code == 200
        assert gs.auth.api_key == rotated_key
        assert gs.auth.secret_key != initial_secret
        assert admin_auth.SESSION_COOKIE_NAME not in rotate_resp.cookies

        stale_client = TestClient(app)
        stale_client.cookies.set(admin_auth.SESSION_COOKIE_NAME, old_cookie)
        reveal_resp = stale_client.post("/admin/api/auth/api-key")
        assert reveal_resp.status_code == 401

    @pytest.mark.parametrize("remember", [False, True])
    def test_rotation_invalidates_cookie_even_when_env_secret_pinned(
        self, monkeypatch, remember: bool
    ):
        """Pre-rotation cookies are rejected even when OMLX_SECRET_KEY is pinned."""
        monkeypatch.setenv("OMLX_SECRET_KEY", "pinned-env-secret-key")
        initial_key = "initial-key-1234"
        rotated_key = "rotated-key-5678"
        app, _gs = self._build_app(monkeypatch, initial_key=initial_key)
        assert admin_auth.SECRET_KEY == "pinned-env-secret-key"

        client = TestClient(app)
        login_resp = client.post(
            "/admin/api/login",
            json={"api_key": initial_key, "remember": remember},
        )
        assert login_resp.status_code == 200
        old_cookie = login_resp.cookies.get(admin_auth.SESSION_COOKIE_NAME)
        assert old_cookie

        rotate_resp = client.post(
            "/admin/api/global-settings",
            json={"api_key": rotated_key},
            headers={"Authorization": f"Bearer {initial_key}"},
        )
        assert rotate_resp.status_code == 200
        assert admin_auth.SECRET_KEY == "pinned-env-secret-key"

        stale_client = TestClient(app)
        stale_client.cookies.set(admin_auth.SESSION_COOKIE_NAME, old_cookie)
        reveal_resp = stale_client.post("/admin/api/auth/api-key")
        assert reveal_resp.status_code == 401

    @pytest.mark.parametrize("remember", [False, True])
    def test_cookie_rotation_refreshes_caller_and_revokes_other_sessions(
        self, monkeypatch, remember: bool
    ):
        """Cookie-authenticated rotation issues a fresh cookie to caller and revokes others."""
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        initial_key = "initial-key-1234"
        rotated_key = "rotated-key-5678"
        app, _gs = self._build_app(monkeypatch, initial_key=initial_key)

        admin_a = TestClient(app)
        login_a = admin_a.post(
            "/admin/api/login",
            json={"api_key": initial_key, "remember": remember},
        )
        assert login_a.status_code == 200
        old_cookie_a = login_a.cookies.get(admin_auth.SESSION_COOKIE_NAME)
        assert old_cookie_a

        admin_b = TestClient(app)
        login_b = admin_b.post(
            "/admin/api/login",
            json={"api_key": initial_key, "remember": True},
        )
        assert login_b.status_code == 200
        old_cookie_b = login_b.cookies.get(admin_auth.SESSION_COOKIE_NAME)
        assert old_cookie_b

        rotate_resp = admin_a.post(
            "/admin/api/global-settings",
            json={"api_key": rotated_key},
        )
        assert rotate_resp.status_code == 200

        refreshed_cookie = rotate_resp.cookies.get(admin_auth.SESSION_COOKIE_NAME)
        assert refreshed_cookie
        assert refreshed_cookie != old_cookie_a

        expected_max_age = (
            admin_auth.REMEMBER_ME_MAX_AGE if remember else admin_auth.SESSION_MAX_AGE
        )
        set_cookie_header = rotate_resp.headers.get("set-cookie", "")
        assert f"Max-Age={expected_max_age}" in set_cookie_header

        # Caller's refreshed cookie continues to work
        reveal_a = admin_a.post("/admin/api/auth/api-key")
        assert reveal_a.status_code == 200
        assert reveal_a.json() == {"api_key": rotated_key}

        # Caller's pre-rotation cookie is rejected
        stale_a = TestClient(app)
        stale_a.cookies.set(admin_auth.SESSION_COOKIE_NAME, old_cookie_a)
        assert stale_a.post("/admin/api/auth/api-key").status_code == 401

        # Other admin's pre-rotation cookie is rejected
        assert admin_b.post("/admin/api/auth/api-key").status_code == 401

    def test_save_failure_rolls_back_api_key_and_secret_key(self, monkeypatch):
        """Failed settings save rolls back api_key and secret_key and keeps prior cookies valid."""
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        initial_key = "initial-key-1234"
        rotated_key = "rotated-key-5678"
        app, gs = self._build_app(monkeypatch, initial_key=initial_key)
        initial_secret = gs.auth.secret_key

        client = TestClient(app)
        login_resp = client.post(
            "/admin/api/login",
            json={"api_key": initial_key, "remember": False},
        )
        assert login_resp.status_code == 200

        async def _fail_save(_settings):
            raise OSError("disk full")

        monkeypatch.setattr(admin_routes, "_save_global_settings_async", _fail_save)

        rotate_resp = client.post(
            "/admin/api/global-settings",
            json={"api_key": rotated_key},
        )
        assert rotate_resp.status_code == 500
        assert gs.auth.api_key == initial_key
        assert gs.auth.secret_key == initial_secret
        assert omlx.server._server_state.api_key == initial_key
        assert admin_auth.SESSION_COOKIE_NAME not in rotate_resp.cookies

        reveal_resp = client.post("/admin/api/auth/api-key")
        assert reveal_resp.status_code == 200
        assert reveal_resp.json() == {"api_key": initial_key}

    def test_unchanged_api_key_does_not_invalidate_sessions(self, monkeypatch):
        """Saving the same API key leaves secret_key and existing sessions untouched."""
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        initial_key = "initial-key-1234"
        app, gs = self._build_app(monkeypatch, initial_key=initial_key)
        initial_secret = gs.auth.secret_key

        client = TestClient(app)
        login_resp = client.post(
            "/admin/api/login",
            json={"api_key": initial_key, "remember": False},
        )
        assert login_resp.status_code == 200
        old_cookie = login_resp.cookies.get(admin_auth.SESSION_COOKIE_NAME)
        assert old_cookie

        save_resp = client.post(
            "/admin/api/global-settings",
            json={"api_key": initial_key},
            headers={"Authorization": f"Bearer {initial_key}"},
        )
        assert save_resp.status_code == 200
        assert gs.auth.secret_key == initial_secret

        check_client = TestClient(app)
        check_client.cookies.set(admin_auth.SESSION_COOKIE_NAME, old_cookie)
        reveal_resp = check_client.post("/admin/api/auth/api-key")
        assert reveal_resp.status_code == 200
        assert reveal_resp.json() == {"api_key": initial_key}


# =============================================================================
# Update Check
# =============================================================================


def _make_async_return(value):
    """Create a coroutine function that returns the given value."""

    async def _coro(*args, **kwargs):
        return value

    return _coro


class _FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status_code, json_data):
        self.status_code = status_code
        self._json = json_data

    def json(self):
        return self._json


class TestCheckUpdate:
    """Tests for update-check version filtering."""

    def setup_method(self):
        admin_routes._update_cache = {}
        admin_routes._update_cache_time = {}
        admin_routes._UPDATE_PREFS_PATH = Path(
            "/tmp/omlx-test-missing-update-prefs.json"
        )

    @pytest.fixture(autouse=True)
    def _stable_install(self, monkeypatch):
        monkeypatch.setattr(admin_routes, "_omlx_version", "0.4.0")

    @pytest.mark.asyncio
    async def test_prerelease_not_shown(self):
        """Dev/pre-release GitHub releases should not trigger update notification."""
        fake_resp = _FakeResponse(
            200,
            [
                {
                    "tag_name": "v99.0.0.dev1",
                    "html_url": "https://github.com/arnavprabhu/GoMLX/releases/tag/v99.0.0.dev1",
                }
            ],
        )
        with patch("omlx.admin.routes.asyncio") as mock_asyncio:
            mock_asyncio.to_thread = _make_async_return(fake_resp)
            result = await admin_routes.check_update(is_admin=True)

        assert result["update_available"] is False
        assert result["latest_version"] is None

    @pytest.mark.asyncio
    async def test_stable_version_shown(self):
        """Stable GitHub releases should trigger update notification."""
        fake_resp = _FakeResponse(
            200,
            [
                {
                    "tag_name": "v99.0.0",
                    "html_url": "https://github.com/arnavprabhu/GoMLX/releases/tag/v99.0.0",
                }
            ],
        )
        with patch("omlx.admin.routes.asyncio") as mock_asyncio:
            mock_asyncio.to_thread = _make_async_return(fake_resp)
            result = await admin_routes.check_update(is_admin=True)

        assert result["update_available"] is True
        assert result["latest_version"] == "99.0.0"

    @pytest.mark.asyncio
    async def test_rc_not_shown(self):
        """RC releases should not trigger update notification."""
        fake_resp = _FakeResponse(
            200,
            [
                {
                    "tag_name": "v99.0.0rc1",
                    "html_url": "https://github.com/arnavprabhu/GoMLX/releases/tag/v99.0.0rc1",
                }
            ],
        )
        with patch("omlx.admin.routes.asyncio") as mock_asyncio:
            mock_asyncio.to_thread = _make_async_return(fake_resp)
            result = await admin_routes.check_update(is_admin=True)

        assert result["update_available"] is False
        assert result["latest_version"] is None

    @pytest.mark.asyncio
    async def test_update_check_queries_gomlx_releases_endpoint(self, monkeypatch):
        """Update check polls arnavprabhu/GoMLX by default and honors OMLX_RELEASES_REPO."""
        monkeypatch.delenv("OMLX_RELEASES_REPO", raising=False)
        fake_resp = _FakeResponse(
            200,
            [
                {
                    "tag_name": "v99.0.0",
                    "html_url": "https://github.com/arnavprabhu/GoMLX/releases/tag/v99.0.0",
                }
            ],
        )
        with patch.object(admin_routes.requests, "get", return_value=fake_resp) as get:
            result = await admin_routes.check_update(is_admin=True)

        assert result["update_available"] is True
        assert (
            get.call_args.args[0]
            == "https://api.github.com/repos/arnavprabhu/GoMLX/releases"
        )


class TestSameOriginCsrfValidation:
    """Unit and route-level tests for Origin and Fetch Metadata CSRF validation."""

    @staticmethod
    def _make_request(
        method: str = "POST",
        scheme: str = "http",
        netloc: str = "127.0.0.1:8000",
        headers: dict[str, str] | None = None,
    ):
        return SimpleNamespace(
            method=method,
            url=SimpleNamespace(scheme=scheme, netloc=netloc),
            headers=headers or {},
        )

    @pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS"])
    def test_safe_methods_skip_csrf_check(self, method: str):
        req = self._make_request(
            method=method,
            headers={
                "Origin": "https://evil.example",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        admin_auth.verify_same_origin_request(req)

    @pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
    @pytest.mark.parametrize(
        "headers",
        [
            {"Sec-Fetch-Site": "cross-site"},
            {"Sec-Fetch-Site": "same-site"},
            {"Sec-Fetch-Site": "unknown"},
            {"Origin": "http://127.0.0.1:9999"},
            {"Origin": "https://127.0.0.1:8000"},
            {"Origin": "http://other.example:8000"},
            {"Origin": "null"},
            {"Origin": ""},
            {"Origin": "http://127.0.0.1:8000/extra-path"},
            {"Origin": "not-a-url"},
            {"Referer": "http://127.0.0.1:9999/dashboard"},
            {"Referer": "https://evil.example/page"},
            {"Referer": "not-a-url"},
        ],
    )
    def test_unsafe_methods_reject_cross_origin_and_same_site_headers(
        self, method: str, headers: dict[str, str]
    ):
        req = self._make_request(method=method, headers=headers)
        with pytest.raises(HTTPException) as exc_info:
            admin_auth.verify_same_origin_request(req)
        assert exc_info.value.status_code == 403

    @pytest.mark.parametrize(
        ("scheme", "netloc", "headers"),
        [
            ("http", "127.0.0.1:8000", {}),
            (
                "http",
                "127.0.0.1:8000",
                {
                    "Origin": "http://127.0.0.1:8000",
                    "Sec-Fetch-Site": "same-origin",
                },
            ),
            (
                "http",
                "127.0.0.1:8000",
                {
                    "Origin": "http://127.0.0.1:8000",
                    "Sec-Fetch-Site": "none",
                },
            ),
            (
                "http",
                "127.0.0.1:8000",
                {"Referer": "http://127.0.0.1:8000/admin/dashboard"},
            ),
            (
                "http",
                "example.com:80",
                {"Origin": "http://example.com"},
            ),
            (
                "http",
                "example.com",
                {"Origin": "http://example.com:80"},
            ),
            (
                "https",
                "example.com:443",
                {"Origin": "https://example.com"},
            ),
            (
                "https",
                "example.com",
                {"Origin": "https://example.com:443"},
            ),
            (
                "http",
                "127.0.0.1:8000",
                {
                    "Host": "omlx.example.com",
                    "X-Forwarded-Proto": "https",
                    "Origin": "https://omlx.example.com",
                    "Sec-Fetch-Site": "same-origin",
                },
            ),
            (
                "http",
                "127.0.0.1:8000",
                {
                    "Host": "omlx.example.com:443",
                    "X-Forwarded-Proto": "https, http",
                    "Origin": "https://omlx.example.com",
                },
            ),
            (
                "http",
                "[::1]:8000",
                {
                    "Origin": "http://[::1]:8000",
                    "Sec-Fetch-Site": "same-origin",
                },
            ),
        ],
    )
    def test_unsafe_methods_allow_matching_and_non_browser_requests(
        self, scheme: str, netloc: str, headers: dict[str, str]
    ):
        req = self._make_request(
            method="POST", scheme=scheme, netloc=netloc, headers=headers
        )
        admin_auth.verify_same_origin_request(req)

    def test_ipv6_cross_port_rejected(self):
        req = self._make_request(
            method="POST",
            scheme="http",
            netloc="[::1]:8000",
            headers={"Origin": "http://[::1]:9000"},
        )
        with pytest.raises(HTTPException) as exc_info:
            admin_auth.verify_same_origin_request(req)
        assert exc_info.value.status_code == 403

    @staticmethod
    def _build_csrf_app(monkeypatch, tmp_path: Path, api_key: str = "csrf-main-key"):
        gs = GlobalSettings(base_path=tmp_path)
        gs.server.host = "127.0.0.1"
        gs.auth.api_key = api_key
        gs.auth.secret_key = "csrf-test-secret-0123456789abcdef"

        monkeypatch.setattr(admin_auth, "_serializer", admin_auth._serializer)
        monkeypatch.setattr(admin_auth, "SECRET_KEY", admin_auth.SECRET_KEY)
        monkeypatch.setattr(
            admin_auth, "_get_global_settings", admin_auth._get_global_settings
        )
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: None)
        monkeypatch.setattr(omlx.server._server_state, "api_key", api_key)
        monkeypatch.delenv("OMLX_SECRET_KEY", raising=False)
        admin_auth.init_auth(gs.auth.secret_key, lambda: gs)

        app = FastAPI()
        app.include_router(admin_routes.router)
        return app, gs

    def test_ssd_cache_clear_blocks_cross_port_csrf_and_allows_same_origin_and_bearer(
        self, monkeypatch, tmp_path: Path
    ):
        api_key = "csrf-main-key"
        app, gs = self._build_csrf_app(monkeypatch, tmp_path, api_key=api_key)
        ssd_dir = gs.cache.get_ssd_cache_dir(gs.base_path) / "a"
        ssd_dir.mkdir(parents=True, exist_ok=True)
        canary = ssd_dir / "canary.safetensors"
        canary.write_bytes(b"canary")

        client = TestClient(app, base_url="http://127.0.0.1:8000")
        login_resp = client.post(
            "/admin/api/login",
            json={"api_key": api_key},
            headers={
                "Origin": "http://127.0.0.1:8000",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        assert login_resp.status_code == 200
        session_cookie = login_resp.cookies.get(admin_auth.SESSION_COOKIE_NAME)
        assert session_cookie

        csrf_client = TestClient(app, base_url="http://127.0.0.1:8000")
        csrf_resp = csrf_client.post(
            "/admin/api/ssd-cache/clear",
            headers={
                "Cookie": f"{admin_auth.SESSION_COOKIE_NAME}={session_cookie}",
                "Origin": "http://127.0.0.1:9999",
                "Sec-Fetch-Site": "same-site",
            },
        )
        assert csrf_resp.status_code == 403
        assert canary.exists()

        referer_csrf = csrf_client.post(
            "/admin/api/ssd-cache/clear",
            headers={
                "Cookie": f"{admin_auth.SESSION_COOKIE_NAME}={session_cookie}",
                "Referer": "http://127.0.0.1:9999/evil",
            },
        )
        assert referer_csrf.status_code == 403
        assert canary.exists()

        # Bearer auth without cookies bypasses browser cookie CSRF checks.
        bearer_client = TestClient(app, base_url="http://127.0.0.1:8000")
        bearer_resp = bearer_client.post(
            "/admin/api/ssd-cache/clear",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Origin": "https://other.example",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        assert bearer_resp.status_code == 200
        assert not canary.exists()

        # Re-create canary and verify same-origin cookie request succeeds.
        canary.write_bytes(b"canary")
        same_origin_resp = csrf_client.post(
            "/admin/api/ssd-cache/clear",
            headers={
                "Cookie": f"{admin_auth.SESSION_COOKIE_NAME}={session_cookie}",
                "Origin": "http://127.0.0.1:8000",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        assert same_origin_resp.status_code == 200
        assert not canary.exists()

    def test_logout_and_login_block_cross_origin_csrf(
        self, monkeypatch, tmp_path: Path
    ):
        api_key = "csrf-main-key"
        app, _gs = self._build_csrf_app(monkeypatch, tmp_path, api_key=api_key)
        client = TestClient(app, base_url="http://127.0.0.1:8000")

        csrf_logout = client.post(
            "/admin/api/logout",
            headers={
                "Origin": "http://other.example",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        assert csrf_logout.status_code == 403
        assert "set-cookie" not in csrf_logout.headers

        csrf_login = client.post(
            "/admin/api/login",
            json={"api_key": api_key},
            headers={
                "Origin": "http://other.example",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        assert csrf_login.status_code == 403
        assert "set-cookie" not in csrf_login.headers

        same_origin_logout = client.post(
            "/admin/api/logout",
            headers={
                "Origin": "http://127.0.0.1:8000",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        assert same_origin_logout.status_code == 200
        assert admin_auth.SESSION_COOKIE_NAME in same_origin_logout.headers.get(
            "set-cookie", ""
        )

    def test_cluster_admin_route_inherits_require_admin_csrf_guard(
        self, monkeypatch, tmp_path: Path
    ):
        from omlx.cluster.discovery_routes import discovery_router

        api_key = "csrf-main-key"
        app, _gs = self._build_csrf_app(monkeypatch, tmp_path, api_key=api_key)
        app.include_router(discovery_router)

        session_cookie = admin_auth.create_session_token(api_key=api_key)
        client = TestClient(app, base_url="http://127.0.0.1:8000")
        resp = client.put(
            "/api/cluster/devices/node-1/ssh-user",
            json={"ssh_user": "alice"},
            headers={
                "Cookie": f"{admin_auth.SESSION_COOKIE_NAME}={session_cookie}",
                "Origin": "http://127.0.0.1:9999",
                "Sec-Fetch-Site": "same-site",
            },
        )
        assert resp.status_code == 403

