# SPDX-License-Identifier: Apache-2.0
"""Authentication utilities for the oMLX admin panel.

This module provides session-based authentication using signed tokens
and API key verification for admin panel access.
"""

import hashlib
import hmac
import ipaddress
import logging
import math
import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Optional
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from starlette.requests import HTTPConnection

from ..utils.network import is_loopback_bind, is_loopback_bind_host

logger = logging.getLogger(__name__)

# Session configuration
SESSION_COOKIE_NAME = "omlx_admin_session"
SESSION_MAX_AGE = 86400  # 24 hours in seconds
REMEMBER_ME_MAX_AGE = 2592000  # 30 days in seconds
AUTO_LOGIN_CODE_TTL_SECONDS = 30
_MAX_AUTO_LOGIN_CODES = 128

_auto_login_codes: dict[str, float] = {}
_auto_login_codes_lock = threading.Lock()

# Secret key for signing session tokens
# Use environment variable if set, otherwise generate a random key
# Note: Random key means sessions won't persist across server restarts
# This is a fallback; init_auth() should be called with a persistent key
SECRET_KEY = os.environ.get("OMLX_SECRET_KEY") or secrets.token_hex(32)

# Initialize the serializer for creating and verifying session tokens
_serializer = URLSafeTimedSerializer(SECRET_KEY)

# Global settings getter (set by init_auth)
_get_global_settings = None

# Browser requests are redirected to the login page only while it is served.
_web_ui_enabled = True


def init_auth(secret_key: str, global_settings_getter=None) -> None:
    """Initialize authentication with a persistent secret key.

    Should be called during server startup with the secret key from settings.
    Environment variable OMLX_SECRET_KEY takes priority if set.

    Args:
        secret_key: The secret key from settings.json for signing tokens.
        global_settings_getter: Optional callable that returns GlobalSettings.
    """
    global _serializer, SECRET_KEY, _get_global_settings
    # Environment variable takes priority over settings
    key = os.environ.get("OMLX_SECRET_KEY") or secret_key
    SECRET_KEY = key
    _serializer = URLSafeTimedSerializer(key)
    if global_settings_getter is not None:
        _get_global_settings = global_settings_getter


def set_web_ui_enabled(enabled: bool) -> None:
    """Record whether the server serves the browser admin pages."""
    global _web_ui_enabled
    _web_ui_enabled = enabled


def web_ui_enabled() -> bool:
    """Return whether the server serves the browser admin pages."""
    return _web_ui_enabled


def _current_api_key() -> str:
    """Return the active main API key string, or empty string if unset."""
    if _get_global_settings is None:
        return ""
    gs = _get_global_settings()
    if gs is None:
        return ""
    api_key = getattr(getattr(gs, "auth", None), "api_key", None)
    return api_key if isinstance(api_key, str) else ""


def _api_key_tag(api_key: str) -> str:
    """Derive a non-reversible HMAC-SHA256 tag binding a session to an API key."""
    return hmac.new(
        SECRET_KEY.encode("utf-8", "surrogatepass"),
        api_key.encode("utf-8", "surrogatepass"),
        hashlib.sha256,
    ).hexdigest()


def create_session_token(remember: bool = False, api_key: str | None = None) -> str:
    """Create a signed session token for admin authentication.

    Args:
        remember: If True, the token payload includes a remember flag
                  for extended session duration (30 days).
        api_key: Optional API key to bind the session token to. Defaults to
                 the currently configured main API key.

    Returns:
        A URL-safe signed token string containing admin session data.

    Example:
        >>> token = create_session_token()
        >>> verify_session_token(token)
        True
    """
    active_key = _current_api_key() if api_key is None else api_key
    payload = {
        "admin": True,
        "remember": remember,
        "key_tag": _api_key_tag(active_key),
    }
    return _serializer.dumps(payload)


def _verify_session_token_payload(
    token: str, max_age: int = SESSION_MAX_AGE
) -> dict[str, object] | None:
    """Verify a session token and return its decoded payload, or None if invalid."""
    try:
        # First load without max_age check to read the remember flag
        data = _serializer.loads(token, max_age=None)
        if not isinstance(data, dict) or data.get("admin", False) is not True:
            return None

        # Determine the appropriate max_age based on remember flag
        effective_max_age = (
            REMEMBER_ME_MAX_AGE if data.get("remember", False) else max_age
        )

        # Re-validate with the correct max_age
        data = _serializer.loads(token, max_age=effective_max_age)
        if not isinstance(data, dict) or data.get("admin", False) is not True:
            return None

        token_tag = data.get("key_tag")
        if not isinstance(token_tag, str):
            return None
        expected_tag = _api_key_tag(_current_api_key())
        if not secrets.compare_digest(token_tag, expected_tag):
            return None
        return data
    except (BadSignature, SignatureExpired):
        return None


def verify_session_token(token: str, max_age: int = SESSION_MAX_AGE) -> bool:
    """Verify and decode a session token.

    The max_age is determined by the token's remember flag:
    - remember=True: 30 days
    - remember=False (default): 24 hours

    Args:
        token: The signed session token to verify.
        max_age: Maximum age of the token in seconds. Defaults to 24 hours.
                 This is overridden by the token's remember flag.

    Returns:
        True if the token is valid and not expired, False otherwise.

    Example:
        >>> token = create_session_token()
        >>> verify_session_token(token)
        True
        >>> verify_session_token("invalid_token")
        False
    """
    return _verify_session_token_payload(token, max_age=max_age) is not None


def compare_keys(provided_key: str, expected_key: str) -> bool:
    """Compare two API keys in constant time, tolerating any str input.

    secrets.compare_digest raises TypeError when given str arguments that
    contain non-ASCII characters, which turns a bad client key into an
    unhandled 500 instead of a 401. Comparing UTF-8 bytes accepts any
    input while keeping the constant-time guarantee. surrogatepass covers
    lone surrogates, which json.loads can produce from escape sequences
    and which strict UTF-8 encoding rejects.

    Both arguments must be str; None is the caller's responsibility.

    Args:
        provided_key: The key supplied by the client (untrusted).
        expected_key: The configured key to compare against.

    Returns:
        True if the keys match, False otherwise.
    """
    return secrets.compare_digest(
        provided_key.encode("utf-8", "surrogatepass"),
        expected_key.encode("utf-8", "surrogatepass"),
    )


def fingerprint_key(api_key: str) -> str:
    """Return a short, non-reversible fingerprint of an API key for logging.

    Logging a rejected key verbatim leaks the client's secret into the server
    log. A truncated SHA-256 digest lets operators correlate repeated
    rejections of the same key without exposing the key itself. surrogatepass
    matches compare_keys() so any str the auth path accepts can be
    fingerprinted, including lone surrogates from json escape sequences.

    Args:
        api_key: The (untrusted) key to fingerprint. Empty string is allowed.

    Returns:
        The first 8 hex characters of the SHA-256 digest of the UTF-8 bytes.
    """
    digest = hashlib.sha256(api_key.encode("utf-8", "surrogatepass")).hexdigest()
    return digest[:8]


def verify_api_key(api_key: str, server_api_key: str) -> bool:
    """Verify an API key using constant-time comparison.

    This function uses constant-time comparison to prevent timing attacks
    when comparing the provided API key with the server's API key.

    Args:
        api_key: The API key provided by the client.
        server_api_key: The server's configured API key.

    Returns:
        True if the API keys match, False otherwise.

    Example:
        >>> verify_api_key("secret123", "secret123")
        True
        >>> verify_api_key("wrong", "secret123")
        False
    """
    if not api_key or not server_api_key:
        return False
    return compare_keys(api_key, server_api_key)


def verify_any_api_key(api_key: str, main_key: str, sub_keys: list) -> bool:
    """Verify an API key against the main key and all sub keys.

    Uses constant-time comparison for each key to prevent timing attacks.
    Checks the main key first, then iterates through sub keys.

    Args:
        api_key: The API key provided by the client.
        main_key: The server's main API key.
        sub_keys: List of SubKeyEntry objects with .key attribute.

    Returns:
        True if the API key matches any configured key, False otherwise.
    """
    if not api_key:
        return False
    # Check main key
    if main_key and compare_keys(api_key, main_key):
        return True
    # Check sub keys
    for sk in sub_keys:
        if sk.key and compare_keys(api_key, sk.key):
            return True
    return False


# Wrong API keys allowed per remote client before each lockout.
KEY_FAILURES_PER_LOCKOUT = 8
KEY_FIRST_LOCKOUT_SECONDS = 30
KEY_REPEAT_LOCKOUT_SECONDS = 300
_MAX_TRACKED_CLIENTS = 4096


@dataclass(slots=True)
class _KeyFailures:
    failures: int = 0
    locked_before: bool = False
    locked_until: float = 0.0


# Insertion order is least recently failed first.
_key_failures: dict[str, _KeyFailures] = {}
_key_failures_lock = threading.Lock()


class KeyLockout(HTTPException):
    """Raised while a client is locked out after repeated wrong API keys."""

    def __init__(self, retry_after: int) -> None:
        super().__init__(
            status_code=429,
            detail=f"Too many wrong API keys. Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )


def _server_host(conn: HTTPConnection) -> str | None:
    return (getattr(conn, "scope", {}).get("server") or (None,))[0]


def _client_key(conn: HTTPConnection) -> str | None:
    """Return the failure-budget key for a client, or None for this machine."""
    host = getattr(getattr(conn, "client", None), "host", None)
    if not isinstance(host, str):
        return "unknown"
    if is_loopback_bind_host(host) or host == _server_host(conn):
        return None if is_local_origin(conn) else "cross-site"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    return str(getattr(address, "ipv4_mapped", None) or address)


def check_api_key(conn: HTTPConnection, verify: Callable[[], bool]) -> bool:
    """Run one API key comparison under the client's failure budget.

    Every endpoint that accepts an API key calls this, so all of them share
    one budget per client. A locked-out client gets KeyLockout before the
    key is compared. Clients on this machine are not limited, but pages from
    other sites share one budget.
    """
    client = _client_key(conn)
    if client is None:
        return verify()
    with _key_failures_lock:
        now = time.monotonic()
        state = _key_failures.get(client)
        if state is not None and state.locked_until > now:
            raise KeyLockout(math.ceil(state.locked_until - now))
        if verify():
            _key_failures.pop(client, None)
            return True
        if state is None:
            if len(_key_failures) >= _MAX_TRACKED_CLIENTS:
                oldest = next(
                    (k for k, v in _key_failures.items() if v.locked_until <= now),
                    next(iter(_key_failures)),
                )
                del _key_failures[oldest]
            state = _key_failures[client] = _KeyFailures()
        else:
            _key_failures[client] = _key_failures.pop(client)
        state.failures += 1
        if state.failures >= KEY_FAILURES_PER_LOCKOUT:
            seconds = (
                KEY_REPEAT_LOCKOUT_SECONDS
                if state.locked_before
                else KEY_FIRST_LOCKOUT_SECONDS
            )
            state.failures = 0
            state.locked_before = True
            state.locked_until = now + seconds
            logger.warning(
                "Locked out %s for %ds after %d wrong API keys",
                client,
                seconds,
                KEY_FAILURES_PER_LOCKOUT,
            )
        return False


def validate_api_key(api_key: str) -> tuple[bool, str]:
    """Validate API key format requirements.

    Rules:
    - Minimum 4 characters
    - No whitespace characters (space, tab, newline, etc.)
    - Printable characters only (no control characters)
    - ASCII characters only

    The ASCII-only rule is not cosmetic: HTTP request headers are decoded as
    latin-1 by the ASGI layer, so a client cannot transmit a non-ASCII key
    intact. A configured key such as "café" therefore starts the server
    fine but can never be matched over the wire, yielding silent 401s on every
    authenticated request. Rejecting it at configuration time surfaces the
    misconfiguration immediately instead.

    Args:
        api_key: The API key string to validate.

    Returns:
        Tuple of (is_valid, error_message). Error message is empty if valid.
    """
    if len(api_key) < 4:
        return False, "API key must be at least 4 characters"
    if any(c.isspace() for c in api_key):
        return False, "API key must not contain whitespace"
    if not api_key.isprintable():
        return False, "API key must contain only printable characters"
    if not api_key.isascii():
        return False, "API key must contain only ASCII characters"
    return True, ""


def is_https_request(request: HTTPConnection) -> bool:
    """Return whether a request arrived over HTTPS directly or via proxy."""
    url = getattr(request, "url", None)
    scheme = getattr(url, "scheme", "")
    if isinstance(scheme, str) and scheme.lower() == "https":
        return True
    headers = getattr(request, "headers", None)
    if headers is None:
        return False
    forwarded_proto = headers.get("x-forwarded-proto") or headers.get(
        "X-Forwarded-Proto"
    )
    if isinstance(forwarded_proto, str):
        return forwarded_proto.split(",", 1)[0].strip().lower() == "https"
    return False


def set_session_cookie(
    response: Response,
    token: str,
    request: HTTPConnection,
    *,
    max_age: int = SESSION_MAX_AGE,
) -> None:
    """Set the admin session cookie with consistent security attributes."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        max_age=max_age,
    )


def clear_session_cookie(response: Response, request: HTTPConnection) -> None:
    """Clear the admin session cookie using matching security attributes."""
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
    )


def create_auto_login_code(ttl_seconds: float = AUTO_LOGIN_CODE_TTL_SECONDS) -> str:
    """Issue a short-lived, single-use opaque code for browser auto-login."""
    code = secrets.token_urlsafe(32)
    now = time.monotonic()
    with _auto_login_codes_lock:
        expired = [k for k, exp in _auto_login_codes.items() if exp <= now]
        for k in expired:
            del _auto_login_codes[k]
        if len(_auto_login_codes) >= _MAX_AUTO_LOGIN_CODES:
            oldest = next(iter(_auto_login_codes))
            del _auto_login_codes[oldest]
        _auto_login_codes[code] = now + ttl_seconds
    return code


def consume_auto_login_code(code: str) -> bool:
    """Redeem and immediately invalidate a one-time auto-login code."""
    if not code or not isinstance(code, str):
        return False
    now = time.monotonic()
    with _auto_login_codes_lock:
        expired = [k for k, exp in _auto_login_codes.items() if exp <= now]
        for k in expired:
            del _auto_login_codes[k]
        expires_at = _auto_login_codes.pop(code, None)
    return expires_at is not None and expires_at > now


def get_session_remember(request: Request) -> bool | None:
    """Return the remember flag for a valid admin session cookie, or None."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    payload = _verify_session_token_payload(token)
    if payload is None:
        return None
    return bool(payload.get("remember", False))


def verify_session(request: Request) -> bool:
    """Verify if the request has a valid admin session.

    Checks for a valid session cookie in the request.

    Args:
        request: The FastAPI request object.

    Returns:
        True if the session is valid, False otherwise.
    """
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return False
    return verify_session_token(token)


def _bearer_token(request: Request) -> Optional[str]:
    """Return the Bearer token from the Authorization header, if any."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    return token.strip()


_UNSAFE_HTTP_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_ALLOWED_FETCH_SITES = frozenset({"same-origin", "none"})
_DEFAULT_ORIGIN_PORTS = {"http": 80, "https": 443}


def _get_header(headers: object, name: str) -> str | None:
    if headers is None:
        return None
    if hasattr(headers, "get"):
        value = headers.get(name)
        if isinstance(value, str):
            return value
    if hasattr(headers, "items"):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == name and isinstance(value, str):
                return value
    return None


def _normalize_origin(
    raw: str, *, allow_path: bool = False
) -> tuple[str, str, int | None] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        parsed = urlsplit(stripped)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in _DEFAULT_ORIGIN_PORTS:
        return None
    hostname = parsed.hostname
    if not hostname or parsed.username is not None or parsed.password is not None:
        return None
    if not allow_path and (parsed.path or parsed.query or parsed.fragment):
        return None
    effective_port = _DEFAULT_ORIGIN_PORTS[scheme] if port is None else port
    return (scheme, hostname.lower(), effective_port)


def _request_origin(request: HTTPConnection) -> tuple[str, str, int | None] | None:
    url = getattr(request, "url", None)
    raw_scheme = getattr(url, "scheme", "")
    if is_https_request(request):
        scheme = "https"
    elif isinstance(raw_scheme, str) and raw_scheme:
        scheme = raw_scheme.lower()
    else:
        scheme = "http"

    headers = getattr(request, "headers", None)
    host_header = _get_header(headers, "host")
    netloc = host_header.strip() if host_header and host_header.strip() else ""
    if not netloc:
        raw_netloc = getattr(url, "netloc", "")
        netloc = raw_netloc.strip() if isinstance(raw_netloc, str) else ""
    if not netloc:
        return None
    return _normalize_origin(f"{scheme}://{netloc}")


def verify_same_origin_request(request: Request) -> None:
    """Reject cross-origin unsafe HTTP requests using Fetch Metadata and Origin/Referer.

    Enforces same-origin checks on state-changing HTTP methods (POST, PUT,
    PATCH, DELETE). Non-browser clients that omit Sec-Fetch-Site, Origin,
    and Referer headers are permitted.

    Args:
        request: The incoming FastAPI request object.

    Raises:
        HTTPException: 403 Forbidden if Fetch Metadata, Origin, or Referer
            indicates a cross-origin or same-site cross-port request.
    """
    method = getattr(request, "method", None)
    if not isinstance(method, str) or method.upper() not in _UNSAFE_HTTP_METHODS:
        return

    headers = getattr(request, "headers", None)
    fetch_site = _get_header(headers, "sec-fetch-site")
    if (
        fetch_site is not None
        and fetch_site.strip().lower() not in _ALLOWED_FETCH_SITES
    ):
        raise HTTPException(
            status_code=403,
            detail="Cross-origin request blocked",
        )

    origin = _get_header(headers, "origin")
    if origin is not None:
        expected = _request_origin(request)
        parsed_origin = _normalize_origin(origin)
        if expected is None or parsed_origin is None or parsed_origin != expected:
            raise HTTPException(
                status_code=403,
                detail="Cross-origin request blocked",
            )
        return

    referer = _get_header(headers, "referer")
    if referer is not None:
        expected = _request_origin(request)
        parsed_referer = _normalize_origin(referer, allow_path=True)
        if expected is None or parsed_referer is None or parsed_referer != expected:
            raise HTTPException(
                status_code=403,
                detail="Cross-origin request blocked",
            )


def is_local_origin(conn: HTTPConnection) -> bool:
    """Return whether a request names this server and no other site sent it."""
    url = conn.url
    if not is_loopback_bind_host(url.hostname) and url.hostname != _server_host(conn):
        return False
    origin = conn.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == url.netloc


def is_other_site_page(conn: HTTPConnection) -> bool:
    """Return whether a request carries a cross-site Origin header."""
    headers = getattr(conn, "headers", None)
    return headers is not None and "origin" in headers and not is_local_origin(conn)


def _active_bind_host(gs) -> str:
    from ..server import _server_state

    active_host = gs.server.host
    if getattr(_server_state, "global_settings", None) is gs:
        bind_host = getattr(_server_state, "bind_host", None)
        if isinstance(bind_host, str):
            return bind_host
    return active_host if isinstance(active_host, str) else ""


def _has_configured_api_key(gs) -> bool:
    """Return whether a non-empty main API key is configured."""
    api_key = gs.auth.api_key
    if isinstance(api_key, str):
        return bool(api_key.strip())
    return bool(api_key)


async def require_admin(request: Request) -> bool:
    """FastAPI dependency to require admin authentication.

    This dependency can be used in route definitions to protect
    admin-only endpoints. It accepts a valid session cookie or the main
    API key as a Bearer token.

    Args:
        request: The FastAPI request object (injected by FastAPI).

    Returns:
        True if authentication is successful.

    Raises:
        HTTPException: 401 Unauthorized if not authenticated, or 403 Forbidden
            for cross-origin cookie-authenticated state-changing requests.

    Example:
        >>> from fastapi import Depends
        >>> @app.get("/admin/settings")
        ... async def get_settings(is_admin: bool = Depends(require_admin)):
        ...     return {"settings": "..."}
    """
    gs = _get_global_settings() if _get_global_settings is not None else None
    has_configured_api_key = gs is not None and _has_configured_api_key(gs)
    if (
        gs is not None
        and gs.auth.skip_api_key_verification
        and is_loopback_bind(_active_bind_host(gs))
        and is_local_origin(request)
    ):
        verify_same_origin_request(request)
        return True

    if verify_session(request):
        verify_same_origin_request(request)
        return True

    token = _bearer_token(request)
    if token is not None:
        main_key = (
            gs.auth.api_key if gs is not None and has_configured_api_key else None
        )
        if not main_key:
            logger.warning(
                "Rejected admin API key while no server API key is configured (fp=%s)",
                fingerprint_key(token),
            )
            raise HTTPException(
                status_code=401,
                detail="No server API key is configured",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if check_api_key(request, lambda: verify_api_key(token, main_key)):
            return True
        logger.warning("Rejected admin API key (fp=%s)", fingerprint_key(token))
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    accept = request.headers.get("accept", "")
    is_html_request = "text/html" in accept.lower()
    if not is_html_request and gs is not None and not has_configured_api_key:
        path = getattr(getattr(request, "url", None), "path", "")
        peer_host = getattr(getattr(request, "client", None), "host", None)
        if (
            isinstance(path, str)
            and path.startswith("/admin/api/")
            and is_loopback_bind(_active_bind_host(gs))
            and isinstance(peer_host, str)
            and is_loopback_bind_host(peer_host)
            and is_local_origin(request)
        ):
            verify_same_origin_request(request)
            return True

    if is_html_request and _web_ui_enabled:
        raise _RedirectToLogin()
    raise HTTPException(
        status_code=401,
        detail="Admin authentication required",
        headers={"WWW-Authenticate": "Cookie"},
    )


AdminDep = Annotated[bool, Depends(require_admin)]


class _RedirectToLogin(Exception):
    """Raised to trigger a redirect to the admin login page."""
    pass
