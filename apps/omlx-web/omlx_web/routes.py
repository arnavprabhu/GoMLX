# SPDX-License-Identifier: Apache-2.0
"""Browser admin pages for oMLX.

The pages read and change server state only through the HTTP admin API.
Request-time values come from the WebUIHost that the server sets, so this
module does not import omlx.
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from jinja2 import TemplateRuntimeError


@dataclass(frozen=True)
class WebUIHost:
    """Server callbacks used to render the admin pages."""

    version: str
    require_admin: Callable[[Request], Awaitable[bool]]
    is_admin: Callable[[Request], bool]
    ui_language: Callable[[], str]
    main_api_key: Callable[[], str | None]
    # Saved color token overrides, painted with the first frame of every page.
    custom_theme: Callable[[], dict | None] = lambda: None
    accepts_keyless_api: Callable[[], bool] = lambda: False
    can_setup_keyless_local: Callable[[Request], bool] = lambda request: False
    product_name: str = "GoMLX"
    repo_url: str = "https://github.com/arnavprabhu/GoMLX"
    homebrew_install_command: str = "brew install --HEAD arnavprabhu/GoMLX/omlx"
    homebrew_upgrade_command: str = "brew upgrade --fetch-HEAD arnavprabhu/GoMLX/omlx"
    cuda_helper_image: str = "ghcr.io/arnavprabhu/omlx-cuda-helper"


router = APIRouter(prefix="/admin", tags=["admin"])
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
static_dir = Path(__file__).parent / "static"
_host: WebUIHost | None = None


def _static_version(path: str) -> str:
    """Append file mtime as query string for cache busting."""
    file_path = static_dir / path
    if file_path.is_file():
        mtime = int(file_path.stat().st_mtime)
        return f"/admin/static/{path}?v={mtime}"
    return f"/admin/static/{path}"


templates.env.globals["static"] = _static_version


def _raise_template_error(message: str) -> None:
    raise TemplateRuntimeError(message)


templates.env.globals["raise_template_error"] = _raise_template_error

# i18n defaults (English). _sync_locale() switches them per render.
_i18n_dir = Path(__file__).parent / "i18n"
COMPLETE_COVERAGE_THRESHOLD = 85
SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "en",
    "de",
    "zh",
    "zh-TW",
    "ko",
    "ja",
    "ru",
    "es",
    "fr",
    "pt-BR",
    "cs",
    "it",
)
SUPPORTED_LOCALES: frozenset[str] = frozenset(SUPPORTED_LANGUAGES)
_en_locale: dict = {}
try:
    _en_locale = json.loads((_i18n_dir / "en.json").read_text(encoding="utf-8"))
except Exception:
    pass
_loaded_product_name: str = "GoMLX"
_loaded_homebrew_upgrade_command: str = (
    "brew upgrade --fetch-HEAD arnavprabhu/GoMLX/omlx"
)
templates.env.globals["custom_theme"] = lambda: None
templates.env.globals["version"] = ""
templates.env.globals["current_lang"] = "en"
templates.env.globals["product_name"] = "GoMLX"
templates.env.globals["repo_url"] = "https://github.com/arnavprabhu/GoMLX"
templates.env.globals["homebrew_install_command"] = (
    "brew install --HEAD arnavprabhu/GoMLX/omlx"
)
templates.env.globals["homebrew_upgrade_command"] = (
    "brew upgrade --fetch-HEAD arnavprabhu/GoMLX/omlx"
)
templates.env.globals["cuda_helper_image"] = "ghcr.io/arnavprabhu/omlx-cuda-helper"


def _compute_locale_coverage() -> dict[str, dict]:
    """Compute per-locale translation coverage against _en_locale from _i18n_dir."""
    total = len(_en_locale)
    coverage: dict[str, dict] = {}
    for lang in SUPPORTED_LANGUAGES:
        if lang == "en":
            translated = total
            percent = 100 if total else 0
        else:
            path = _i18n_dir / f"{lang}.json"
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                raw = {}
            translated = sum(1 for key in raw if key in _en_locale)
            percent = round((translated / total) * 100) if total else 0
        coverage[lang] = {
            "code": lang,
            "translated": translated,
            "total": total,
            "percent": percent,
            "complete": percent >= COMPLETE_COVERAGE_THRESHOLD,
        }
    return coverage


def _split_locale_groups(
    coverage: dict[str, dict],
) -> tuple[list[dict], list[dict]]:
    """Split locales into Complete (>= threshold) and Partial (< threshold) groups."""
    complete = [item for item in coverage.values() if item["complete"]]
    partial = [item for item in coverage.values() if not item["complete"]]
    # Keep English first in Complete, then order remaining locales by coverage descending.
    complete.sort(
        key=lambda item: (item["code"] != "en", -item["percent"], item["code"])
    )
    partial.sort(key=lambda item: (-item["percent"], item["code"]))
    return complete, partial


def _refresh_coverage_globals(current_lang: str) -> None:
    """Populate template globals with live coverage metadata for all locales."""
    coverage = _compute_locale_coverage()
    complete, partial = _split_locale_groups(coverage)
    templates.env.globals["locale_coverage"] = coverage
    templates.env.globals["complete_locales"] = complete
    templates.env.globals["partial_locales"] = partial
    templates.env.globals["current_locale_coverage"] = coverage.get(
        current_lang, coverage["en"]
    )


_refresh_coverage_globals("en")


def _active_product_name() -> str:
    """Return the active product name from the host or template globals."""
    if _host is not None:
        return _host.product_name
    return str(templates.env.globals.get("product_name", "GoMLX"))


def _active_homebrew_upgrade_command() -> str:
    """Return the active Homebrew upgrade command from the host or template globals."""
    if _host is not None:
        return _host.homebrew_upgrade_command
    return str(
        templates.env.globals.get(
            "homebrew_upgrade_command",
            "brew upgrade --fetch-HEAD arnavprabhu/GoMLX/omlx",
        )
    )


def _interpolate_product_name(locale: dict, product_name: str) -> dict:
    """Replace branding tokens once across all locale string values."""
    replacements = {
        "{product_name}": product_name,
        "{homebrew_upgrade_command}": _active_homebrew_upgrade_command(),
    }
    out = {}
    for key, value in locale.items():
        if isinstance(value, str):
            for token, replacement in replacements.items():
                value = value.replace(token, replacement)
        out[key] = value
    return out


def _load_locale(language: str, product_name: str | None = None) -> dict:
    """Load locale dict, fill missing keys from English, and interpolate product_name."""
    resolved_product = (
        product_name if product_name is not None else _active_product_name()
    )
    fallback = dict(_en_locale)
    if language not in SUPPORTED_LOCALES or language == "en":
        return _interpolate_product_name(fallback, resolved_product)
    path = _i18n_dir / f"{language}.json"
    if not path.resolve().is_relative_to(_i18n_dir.resolve()):
        return _interpolate_product_name(fallback, resolved_product)
    try:
        locale = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        try:
            raw_en = json.loads((_i18n_dir / "en.json").read_text(encoding="utf-8"))
        except Exception:
            return {}
        return _interpolate_product_name(raw_en, resolved_product)
    if not isinstance(locale, dict):
        return _interpolate_product_name(fallback, resolved_product)
    fallback.update(locale)
    return _interpolate_product_name(fallback, resolved_product)


def _make_t(locale: dict):
    """Return a Jinja2-compatible t() function for the given locale dict."""

    def t(key: str) -> str:
        return locale.get(key, key)

    return t


def _apply_locale_globals(lang: str, product_name: str) -> None:
    """Load and bind locale helpers and metadata into Jinja template globals."""
    global _loaded_product_name, _loaded_homebrew_upgrade_command
    locale = _load_locale(lang, product_name=product_name)
    templates.env.globals["t"] = _make_t(locale)
    templates.env.globals["locale_data"] = locale
    templates.env.globals["current_lang"] = lang
    _loaded_product_name = product_name
    _loaded_homebrew_upgrade_command = _active_homebrew_upgrade_command()
    _refresh_coverage_globals(lang)


_apply_locale_globals("en", _loaded_product_name)


def _sync_locale() -> None:
    """Load the host UI language into the template globals if it changed."""
    lang = _host.ui_language()
    if lang not in SUPPORTED_LOCALES:
        lang = "en"
    product_name = _active_product_name()
    upgrade_cmd = _active_homebrew_upgrade_command()
    if (
        lang == templates.env.globals["current_lang"]
        and product_name == _loaded_product_name
        and upgrade_cmd == _loaded_homebrew_upgrade_command
    ):
        return
    _apply_locale_globals(lang, product_name)


def set_host(host: WebUIHost) -> None:
    """Connect the pages to the running server."""
    global _host
    _host = host
    templates.env.globals["version"] = host.version
    templates.env.globals["custom_theme"] = lambda: _host.custom_theme()
    templates.env.globals["product_name"] = host.product_name
    templates.env.globals["repo_url"] = host.repo_url
    templates.env.globals["homebrew_install_command"] = host.homebrew_install_command
    templates.env.globals["homebrew_upgrade_command"] = host.homebrew_upgrade_command
    templates.env.globals["cuda_helper_image"] = host.cuda_helper_image
    if (
        host.product_name != _loaded_product_name
        or host.homebrew_upgrade_command != _loaded_homebrew_upgrade_command
    ):
        current_lang = str(templates.env.globals.get("current_lang", "en"))
        _apply_locale_globals(current_lang, host.product_name)


async def require_admin(request: Request) -> bool:
    """Apply the host admin dependency to a page."""
    return await _host.require_admin(request)


@router.get("", response_class=HTMLResponse)
@router.get("/", response_class=HTMLResponse)
async def login_page(request: Request):
    """
    Render the admin login page or setup page.

    If no API key is configured, the page will show the initial setup form.
    Otherwise, it shows the standard login form.

    Returns:
        HTML login/setup page.
    """
    assert _host is not None
    if _host.is_admin(request):
        return RedirectResponse(url="/admin/dashboard", status_code=302)

    _sync_locale()
    return templates.TemplateResponse(
        request,
        "login.html",
        {
            "api_key_configured": bool(_host.main_api_key()),
            "can_setup_keyless_local": bool(_host.can_setup_keyless_local(request)),
        },
    )


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(
    request: Request, is_admin: Annotated[bool, Depends(require_admin)]
):
    """
    Render the admin dashboard page.

    Requires admin authentication via session cookie.

    Returns:
        HTML dashboard page with server status and model list.
    """
    _sync_locale()
    return templates.TemplateResponse(request, "dashboard.html", {})


@router.get("/chat", response_class=HTMLResponse)
async def chat_page(
    request: Request, is_admin: Annotated[bool, Depends(require_admin)]
):
    """
    Render the chat page for interacting with models.

    Requires admin authentication via session cookie.
    The API key is injected into the template context so that
    the chat page can auto-set it in localStorage, bypassing
    the manual API key entry modal.

    Returns:
        HTML chat page.
    """
    _sync_locale()
    api_key = _host.main_api_key()
    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "api_key": api_key or "",
            "api_key_configured": bool(api_key),
            "keyless_allowed": bool(_host.accepts_keyless_api()),
        },
    )


@router.get("/static/{path:path}")
async def admin_static(path: str):
    """Serve static files for admin panel (CSS, JS, fonts, logos, etc.)."""
    file_path = static_dir / path
    if not file_path.is_file() or not file_path.resolve().is_relative_to(
        static_dir.resolve()
    ):
        raise HTTPException(status_code=404, detail="File not found")
    media_types = {
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".ico": "image/x-icon",
        ".css": "text/css",
        ".js": "application/javascript",
        ".woff2": "font/woff2",
        ".woff": "font/woff",
        ".ttf": "font/ttf",
    }
    media_type = media_types.get(file_path.suffix, "application/octet-stream")
    return FileResponse(file_path, media_type=media_type)
