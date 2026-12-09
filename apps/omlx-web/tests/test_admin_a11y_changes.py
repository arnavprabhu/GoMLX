# SPDX-License-Identifier: Apache-2.0
"""Dashboard zoom and optional Chrome keyboard regression tests."""

import json
import mimetypes
import re
from pathlib import Path
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADMIN_DIR = ROOT / "omlx_web"
TEMPLATES = ADMIN_DIR / "templates"
I18N = ADMIN_DIR / "i18n"


def test_viewport_does_not_lock_zoom():
    base = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    viewport = re.search(r'<meta\s+name="viewport"\s+content="([^"]+)"', base)
    assert viewport is not None
    assert "maximum-scale" not in viewport.group(1)
    assert "user-scalable=no" not in viewport.group(1)


def test_a11y_i18n_keys_exist_in_every_locale():
    required = ("a11y.skip_to_main", "navbar.primary_nav_label", "chat.sidebar_nav_label")
    for locale_path in sorted(I18N.glob("*.json")):
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        for key in required:
            assert data.get(key, "").strip(), f"{locale_path.name} missing {key}"


def _render_template(template_name, **context):
    from jinja2 import Environment, FileSystemLoader

    locale = json.loads((I18N / "en.json").read_text(encoding="utf-8"))
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: locale.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        custom_theme=lambda: None,
        locale_json=json.dumps(locale),
        current_lang="en",
        version="test",
    )
    return env.get_template(template_name).render(**context)


def _route_static_and_html(html_body):
    def route_request(route):
        path = urlparse(route.request.url).path
        if path.startswith("/admin/static/"):
            asset = ADMIN_DIR / "static" / path.removeprefix("/admin/static/")
            route.fulfill(
                body=asset.read_bytes(),
                content_type=mimetypes.guess_type(asset)[0]
                or "application/octet-stream",
            )
        elif path.startswith("/admin/api/") or path.startswith("/v1/"):
            route.fulfill(json=[] if path.endswith("/parsers") else {})
        else:
            route.fulfill(body=html_body, content_type="text/html")

    return route_request


def _assert_heading_outline(page):
    headings = page.evaluate("""() => {
        return Array.from(document.querySelectorAll('h1, h2, h3, h4, h5, h6'))
            .filter(el => {
                if (el.closest('dialog:not([open])')) return false;
                let node = el;
                while (node && node !== document.body) {
                    const style = getComputedStyle(node);
                    if (style.display === 'none' || style.visibility === 'hidden') return false;
                    node = node.parentElement;
                }
                return el.textContent.trim().length > 0;
            })
            .map(el => ({
                level: Number(el.tagName.slice(1)),
                text: el.textContent.trim(),
            }));
    }""")
    h1s = [h for h in headings if h["level"] == 1]
    assert len(h1s) == 1, f"Expected single h1, got {headings}"
    prev_level = 0
    for h in headings:
        if prev_level:
            assert h["level"] <= prev_level + 1, (
                f"Skipped heading level from h{prev_level} to h{h['level']}: {headings}"
            )
        prev_level = h["level"]
    return headings


@pytest.fixture
def keyboard_page():
    playwright = pytest.importorskip("playwright.sync_api")

    rendered = _render_template("dashboard.html")
    # Keep the real templates and handlers, but avoid server polling and model loads.
    rendered = rendered.replace(
        "</body>",
        """<script>
        const originalDashboard = dashboard;
        dashboard = () => {
            const data = originalDashboard();
            data.init = function() {
                this.applyTheme();
                this.mainTab = 'models';
                this.models = [{id: 'sample-model', settings: {}}];
                this.hfModels = [{name: 'sample-model'}];
                this.modelSettings = this.buildModelSettingsState({}, {});
            };
            return data;
        };
        const originalCluster = clusterWizard;
        clusterWizard = () => {
            const data = originalCluster();
            data.init = () => {};
            return data;
        };
        </script></body>""",
    )

    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", _route_static_and_html(rendered))
        page.goto("http://omlx.test/admin/dashboard")
        playwright.expect(page.locator("#tab-models")).to_have_attribute(
            "aria-selected", "true"
        )
        yield page, playwright.expect
        browser.close()
        assert not errors


@pytest.mark.integration
def test_dashboard_tab_keyboard_navigation(keyboard_page):
    page, expect = keyboard_page
    tabs = page.get_by_role("tablist")
    assert tabs.evaluate("""el => {
        const interactive = Array.from(el.querySelectorAll('a, button'));
        return interactive.length > 0 && interactive.every(node => node.getAttribute('role') === 'tab');
    }""")
    assert tabs.locator('a[href="/admin/chat"]').count() == 0
    assert tabs.locator("#models-dropdown-menu, #settings-dropdown-menu, #bench-dropdown-menu").count() == 0
    page.locator("#tab-status").focus()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#tab-models")).to_be_focused()
    expect(page.locator("#tab-models")).to_have_attribute("aria-selected", "true")
    expect(page.locator("#tab-models")).to_have_attribute("aria-expanded", "false")
    expect(page.locator("#models-dropdown-menu")).not_to_be_visible()
    assert page.evaluate(
        "Alpine.$data(document.querySelector('[x-data=\"dashboard()\"]')).modelsDropdown"
    ) is False
    expect(tabs.locator('[tabindex="0"]')).to_have_count(1)
    page.keyboard.press("ArrowDown")
    expect(page.locator("#models-dropdown-menu")).to_be_visible()
    expect(page.locator("#tab-models")).to_have_attribute("aria-expanded", "true")
    expect(page.locator("#models-dropdown-menu button").first).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator("#models-dropdown-menu")).not_to_be_visible()
    expect(page.locator("#tab-models")).to_be_focused()
    page.keyboard.press("End")
    expect(page.locator("#tab-bench")).to_be_focused()
    expect(page.locator("#bench-dropdown-menu")).not_to_be_visible()
    page.keyboard.press("ArrowRight")
    expect(page.locator("#tab-status")).to_be_focused()
    page.keyboard.press("ArrowLeft")
    expect(page.locator("#tab-bench")).to_be_focused()
    page.keyboard.press("Home")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.getAttribute('role')") != "tab"
    page.keyboard.press("Shift+Tab")
    expect(page.locator("#tab-models")).to_be_focused()
    page.evaluate("""() => {
        Alpine.$data(document.querySelector('[x-data="dashboard()"]'))
            .globalSettings.server.distributed_inference_active = true;
    }""")
    expect(page.locator("#tab-cluster")).to_be_visible()
    page.keyboard.press("Home")
    page.keyboard.press("ArrowRight")
    expect(page.locator("#tab-cluster")).to_be_focused()
    expect(page.locator("#panel-cluster")).to_be_visible()


@pytest.mark.integration
def test_dashboard_skip_link_landmarks_and_headings(keyboard_page):
    page, expect = keyboard_page
    skip = page.locator("a.skip-link")
    skip.focus()
    expect(skip).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("#main-content")).to_be_focused()

    for tab_id, panel_id, expected_h1 in [
        ("tab-status", "panel-status", "Dashboard"),
        ("tab-models", "panel-models", "Models"),
        ("tab-settings", "panel-settings", "Settings"),
        ("tab-logs", "panel-logs", "Logs"),
        ("tab-bench", "panel-bench", "Bench"),
    ]:
        page.locator(f"#{tab_id}").click()
        expect(page.locator(f"#{panel_id}")).to_be_visible()
        headings = _assert_heading_outline(page)
        assert headings[0] == {"level": 1, "text": expected_h1}
        nav_labels = page.evaluate("""() => {
            return Array.from(document.querySelectorAll('nav'))
                .filter(el => {
                    if (el.closest('dialog:not([open])')) return false;
                    let node = el;
                    while (node && node !== document.body) {
                        const style = getComputedStyle(node);
                        if (style.display === 'none' || style.visibility === 'hidden') return false;
                        node = node.parentElement;
                    }
                    return true;
                })
                .map(el => (el.getAttribute('aria-label') || '').trim());
        }""")
        assert all(nav_labels), f"Unlabeled nav on {tab_id}: {nav_labels}"
        assert len(nav_labels) == len(set(nav_labels)), f"Duplicate nav labels on {tab_id}: {nav_labels}"


@pytest.mark.integration
def test_skip_link_landmarks_and_headings_on_chat_and_login():
    playwright = pytest.importorskip("playwright.sync_api")

    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome")

        for configured in (False, True):
            login_html = _render_template("login.html", api_key_configured=configured)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.set_default_timeout(5000)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("**/*", _route_static_and_html(login_html))
            page.goto("http://omlx.test/admin/login")
            skip = page.locator("a.skip-link")
            skip.focus()
            page.keyboard.press("Enter")
            playwright.expect(page.locator("main#main-content")).to_be_focused()
            headings = _assert_heading_outline(page)
            assert headings[0] == {"level": 1, "text": "oMLX"}
            page.close()
            assert not errors

        chat_html = _render_template("chat.html", api_key="test-key")
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", _route_static_and_html(chat_html))
        page.goto("http://127.0.0.1/admin/chat")
        playwright.expect(page.locator("main#main-content")).to_be_visible()
        playwright.expect(page.locator('nav[aria-label="Chat history"]')).to_be_visible()
        skip = page.locator("a.skip-link")
        skip.focus()
        page.keyboard.press("Enter")
        playwright.expect(page.locator("main#main-content")).to_be_focused()
        empty_headings = _assert_heading_outline(page)
        assert empty_headings[0] == {"level": 1, "text": "Chat with oMLX"}

        page.evaluate("""() => {
            const data = Alpine.$data(document.querySelector('[x-data]'));
            data.currentChatId = 'chat-1';
            data.chatHistory = [{ id: 'chat-1', title: 'Accessibility Audit', messages: [] }];
            data.messages = [{ id: 'm1', role: 'user', content: 'Hello', _web: {} }];
        }""")
        playwright.expect(page.locator("h1.sr-only")).to_have_text("Accessibility Audit")
        populated_headings = _assert_heading_outline(page)
        assert populated_headings[0] == {"level": 1, "text": "Accessibility Audit"}
        page.close()
        browser.close()
        assert not errors


@pytest.mark.integration
@pytest.mark.parametrize("viewport", [(1440, 1000), (390, 844)])
def test_dashboard_modal_keyboard_navigation(keyboard_page, viewport):
    page, expect = keyboard_page
    page.set_viewport_size(dict(zip(("width", "height"), viewport)))
    opener = page.locator('button[\\@click="openModelSettingsFromManager(model.name)"]')
    opener.focus()
    page.keyboard.press("Enter")
    model = page.get_by_role("dialog", name="sample-model", exact=True)
    expect(model).to_be_visible()
    expect(page.locator("#model-settings-modal-title")).to_be_focused()
    page.locator("#tab-status").evaluate("el => el.focus()")
    assert model.evaluate("el => el.contains(document.activeElement)")
    page.keyboard.press("Tab")
    page.keyboard.press("Shift+Tab")
    assert model.evaluate("el => el.contains(document.activeElement)")
    first = model.locator("button:visible:enabled").first
    last = model.locator("button:visible:enabled").last
    last.focus()
    page.keyboard.press("Tab")
    expect(first).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(last).to_be_focused()
    model.locator("button[\\@click=\"setScope('preset')\"]").click()
    model.locator('button[\\@click="refreshPresets()"]:visible').hover()
    tooltip = page.locator('[x-ref="floatingTooltip"]')
    expect(tooltip).to_be_visible()
    assert tooltip.evaluate("el => el.closest('dialog').open")
    page.mouse.move(0, 0)
    recipe = model.locator("button[\\@click=\"openSettingsApply('recipe')\"]")
    recipe.focus()
    page.keyboard.press("Enter")
    nested = page.locator('[aria-labelledby="settings-apply-modal-title"]')
    expect(nested).to_be_visible()
    expect(page.locator("#settings-apply-modal-title")).to_be_focused()
    recipe.evaluate("el => el.focus()")
    assert nested.evaluate("el => el.contains(document.activeElement)")
    page.evaluate("""() => {
        Alpine.$data(document.querySelector('[x-data="dashboard()"]'))
            .settingsApply.phase = 'loading';
    }""")
    expect(nested.locator("button:visible:enabled")).to_have_count(0)
    page.keyboard.press("Tab")
    expect(page.locator("#settings-apply-modal-title")).to_be_focused()
    page.keyboard.press("Escape")
    expect(nested).to_be_visible()
    page.evaluate("""() => {
        Alpine.$data(document.querySelector('[x-data="dashboard()"]'))
            .settingsApply.phase = 'input';
    }""")
    expect(nested.locator("textarea:not([readonly])")).to_be_visible()
    page.keyboard.press("Escape")
    expect(nested).not_to_be_visible()
    expect(model).to_be_visible()
    expect(recipe).to_be_focused()
    page.keyboard.press("Escape")
    expect(model).not_to_be_visible()
    expect(opener).to_be_focused()
    page.locator("button[\\@click=\"setModelsTab('downloader')\"]").last.click()
    mirror_opener = page.locator('button[\\@click="openHfMirrorModal()"]')
    expect(mirror_opener).to_be_visible()
    mirror_opener.focus()
    expect(mirror_opener).to_be_focused()
    page.keyboard.press("Enter")
    mirror = page.locator('[aria-labelledby="hf-mirror-modal-title"]')
    expect(mirror).to_be_visible()
    expect(mirror.locator('input[type="text"]')).to_be_focused()
    page.keyboard.press("Shift+Tab")
    page.keyboard.press("Shift+Tab")
    assert mirror.evaluate("el => el.contains(document.activeElement)")
    page.keyboard.press("Escape")
    expect(mirror).not_to_be_visible()
    expect(mirror_opener).to_be_focused()
