# SPDX-License-Identifier: Apache-2.0
"""Playwright accessibility checks for Global Settings and Model Settings search.

Verifies WCAG 2.2 SC 2.4.3 (Focus Order) and SC 4.1.3 (Status Messages):
- Activating inline or empty-state clear buttons with Enter or Space keeps focus
  on `#global-settings-search` or `#ms-settings-search` (never `document.body`).
- Typing matching, zero-match, or auto-tab-switching queries updates the active
  persistent `role="status"` live region after the debounce window.
- Clearing search via user action cancels pending filter announcements and
  announces the cleared state once.
- Opening and closing the Model Settings modal resets search without focusing
  `#ms-settings-search` or emitting spurious status announcements.
"""

from __future__ import annotations

import importlib.util
import socket
import threading
import time
from collections.abc import Generator
from pathlib import Path

import pytest
import uvicorn

sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright


def _load_sibling(name: str, rel_path: str):
    target = Path(__file__).resolve().parent / rel_path
    spec = importlib.util.spec_from_file_location(name, target)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def webui_server_url() -> Generator[str, None, None]:
    reflow_mod = _load_sibling("reflow_stub", "test_target_size_and_reflow.py")
    app = reflow_mod._build_stub_app()

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)

    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


@pytest.fixture(scope="module")
def browser():
    helpers = _load_sibling("pw_helpers", "../playwright_helpers.py")
    with sync_playwright() as p:
        b = helpers.launch_chromium(p)
        yield b
        b.close()


@pytest.mark.integration
def test_global_settings_search_focus_recovery_and_live_status(
    webui_server_url: str, browser
):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    try:
        page.goto(
            f"{webui_server_url}/admin/dashboard?tab=settings&settingsTab=global",
            wait_until="domcontentloaded",
        )
        page.wait_for_selector(
            "#global-settings-search", state="visible", timeout=10000
        )
        page.wait_for_timeout(500)

        search_input = page.locator("#global-settings-search")
        live_region = page.locator("#omlx-sr-polite")

        # 1. Matching query -> debounced polite status announcement
        search_input.fill("port")
        page.wait_for_timeout(500)
        status_text = (live_region.text_content() or "").strip()
        assert "matching setting" in status_text, f"Unexpected status: {status_text!r}"

        # 2. Inline clear button activated via Enter -> focus returns to #global-settings-search
        clear_btn = page.locator("#panel-settings .settings-rail__search-clear")
        clear_btn.focus()
        page.keyboard.press("Enter")
        page.wait_for_timeout(150)
        assert page.evaluate("document.activeElement?.id") == "global-settings-search"
        assert (live_region.text_content() or "").strip() == "Search cleared."

        # 3. Zero-match query -> debounced empty-state announcement + empty-state Clear via Space
        search_input.fill("zzzz-no-such-setting")
        page.wait_for_timeout(500)
        empty_status = (live_region.text_content() or "").strip()
        assert empty_status == 'No matching settings for "zzzz-no-such-setting".'

        empty_clear = page.locator("#panel-settings .settings-search-empty button")
        empty_clear.wait_for(state="visible", timeout=5000)
        empty_clear.focus()
        page.keyboard.press("Space")
        page.wait_for_timeout(150)
        assert page.evaluate("document.activeElement?.id") == "global-settings-search"
        assert (live_region.text_content() or "").strip() == "Search cleared."
    finally:
        context.close()


@pytest.mark.integration
def test_model_settings_modal_search_focus_recovery_tab_switch_and_isolation(
    webui_server_url: str, browser
):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    try:
        page.goto(
            f"{webui_server_url}/admin/dashboard?tab=models",
            wait_until="domcontentloaded",
        )
        page.wait_for_timeout(800)

        # Open Model Settings modal for the first sample model
        settings_btn = page.locator(
            'button[\\@click="openModelSettingsFromManager(model.name)"]'
        ).first
        settings_btn.wait_for(state="visible", timeout=10000)
        settings_btn.click()
        page.wait_for_selector(
            "dialog[open] #ms-settings-search", state="visible", timeout=10000
        )
        page.wait_for_timeout(300)

        # Opening modal must NOT focus #ms-settings-search or emit a search clear announcement
        assert page.evaluate("document.activeElement?.id") != "ms-settings-search"
        modal_live = page.locator("dialog[open] #ms-settings-sr-status")
        assert (modal_live.text_content() or "").strip() == ""

        search_input = page.locator("dialog[open] #ms-settings-search")

        # 1. Query matching Performance tab while on Essentials -> auto tab switch + modal live region update
        search_input.fill("mtp")
        page.wait_for_timeout(500)
        switched_status = (modal_live.text_content() or "").strip()
        assert (
            "Switched to Performance." in switched_status
        ), f"Expected tab-switch announcement, got {switched_status!r}"

        # 2. Inline clear button activated via Enter -> focus stays inside <dialog> on #ms-settings-search
        clear_btn = page.locator("dialog[open] .settings-rail__search-clear")
        clear_btn.focus()
        page.keyboard.press("Enter")
        page.wait_for_timeout(150)
        assert page.evaluate("document.activeElement?.id") == "ms-settings-search"
        assert (modal_live.text_content() or "").strip() == "Search cleared."

        # 3. Zero-match query -> empty-state announcement + empty-state Clear via Space
        search_input.fill("zzzz-no-model-setting")
        page.wait_for_timeout(500)
        assert (
            modal_live.text_content() or ""
        ).strip() == 'No matching settings for "zzzz-no-model-setting".'
        empty_clear = page.locator("dialog[open] .settings-search-empty button")
        empty_clear.wait_for(state="visible", timeout=5000)
        empty_clear.focus()
        page.keyboard.press("Space")
        page.wait_for_timeout(150)
        assert page.evaluate("document.activeElement?.id") == "ms-settings-search"
        assert (modal_live.text_content() or "").strip() == "Search cleared."

        # 4. Closing modal with an active query must NOT focus #ms-settings-search or announce clear
        search_input.fill("mtp")
        page.locator(
            "dialog[open] button[aria-label='Close'], dialog[open] button[aria-label*='Close']"
        ).first.click()
        page.wait_for_timeout(500)
        assert page.locator("dialog[open]").count() == 0
        assert page.evaluate("document.activeElement?.id") != "ms-settings-search"
        assert (page.locator("#omlx-sr-polite").text_content() or "").strip() == ""
    finally:
        context.close()
