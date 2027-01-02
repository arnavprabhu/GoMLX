# SPDX-License-Identifier: Apache-2.0
"""Dashboard zoom and optional Chrome keyboard regression tests."""

import importlib
import json
import mimetypes
import re
from pathlib import Path
from urllib.parse import urlparse

import pytest
from playwright_helpers import launch_chromium, traced_page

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
    required = (
        "a11y.skip_to_main",
        "navbar.primary_nav_label",
        "chat.sidebar_nav_label",
    )
    for locale_path in sorted(I18N.glob("*.json")):
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        for key in required:
            assert data.get(key, "").strip(), f"{locale_path.name} missing {key}"


def test_all_modals_use_native_dialog_macro_and_shared_focus_helper():
    from html.parser import HTMLParser
    from jinja2 import Environment, FileSystemLoader

    base = (TEMPLATES / "base.html").read_text(encoding="utf-8")
    assert "js/dialog_focus.js" in base

    dashboard_js = (ADMIN_DIR / "static/js/dashboard.js").read_text(encoding="utf-8")
    chat_html = (TEMPLATES / "chat.html").read_text(encoding="utf-8")
    assert "trapDialogFocus(" not in dashboard_js
    assert "trapDialogFocus(event)" not in chat_html

    locale = json.loads((I18N / "en.json").read_text(encoding="utf-8"))
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: locale.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        locale_data=locale,
        current_lang="en",
        version="test",
        custom_theme=lambda: {},
        api_key="",
    )

    class _DialogParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.dialogs = []
            self.ids = set()

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            if "id" in attr_map:
                self.ids.add(attr_map["id"])
            if tag == "dialog":
                self.dialogs.append(attr_map)

    for template_name, expected_titles in [
        (
            "dashboard.html",
            {
                "model-settings-modal-title",
                "hf-mirror-modal-title",
                "upload-modal-title",
                "bench-confirm-title",
                "theme-restore-title",
                "global-reset-title",
            },
        ),
        (
            "chat.html",
            {
                "api-key-modal-title",
                "chat-shortcuts-modal-title",
            },
        ),
    ]:
        rendered = env.get_template(template_name).render()
        parser = _DialogParser()
        parser.feed(rendered)
        assert parser.dialogs, f"No <dialog> elements found in {template_name}"
        found_labelledby = set()
        for attrs in parser.dialogs:
            assert "dashboard-dialog" in attrs.get("class", "")
            assert attrs.get("aria-modal") == "true"
            assert attrs.get("tabindex") == "-1"
            if attrs.get("id") != "omlx-confirm-dialog":
                assert "syncModalDialog($el," in attrs.get("x-effect", "")
                assert attrs.get("@keydown.tab") == "trapDialogFocus($event)"
                assert attrs.get("@cancel.prevent")
            labelledby = attrs.get("aria-labelledby")
            label = attrs.get("aria-label")
            assert labelledby or label
            if labelledby:
                assert (
                    labelledby in parser.ids
                ), f"Missing id={labelledby} in {template_name}"
                found_labelledby.add(labelledby)
        assert expected_titles.issubset(found_labelledby)


def _render_template(template_name, **context):
    from jinja2 import Environment, FileSystemLoader

    locale = {
        k: v.replace("{product_name}", "GoMLX") if isinstance(v, str) else v
        for k, v in json.loads((I18N / "en.json").read_text(encoding="utf-8")).items()
    }
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: locale.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        custom_theme=lambda: None,
        locale_data=locale,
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
            assert (
                h["level"] <= prev_level + 1
            ), f"Skipped heading level from h{prev_level} to h{h['level']}: {headings}"
        prev_level = h["level"]
    return headings


@pytest.fixture
def keyboard_page(request):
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
        browser = launch_chromium(driver)
        try:
            with traced_page(
                browser, request=request, viewport={"width": 1440, "height": 1000}
            ) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/*", _route_static_and_html(rendered))
                page.goto("http://omlx.test/admin/dashboard")
                playwright.expect(page.locator("#tab-models")).to_have_attribute(
                    "aria-current", "page"
                )
                yield page, playwright.expect
                assert not errors
        finally:
            browser.close()


@pytest.mark.integration
def test_dashboard_tab_keyboard_navigation(keyboard_page):
    page, expect = keyboard_page
    nav_pill = page.locator("[data-nav-pill]")
    # Zero mixed role="tab" + aria-haspopup conflicts in navbar
    assert page.locator('nav [role="tab"][aria-haspopup]').count() == 0
    assert nav_pill.locator('[role="tablist"]').count() == 0
    assert nav_pill.locator('[role="tab"]').count() == 0

    expect(page.locator("#tab-models")).to_have_attribute("aria-current", "page")
    expect(page.locator("#tab-models")).to_have_attribute(
        "aria-controls", "models-dropdown-menu"
    )
    expect(page.locator("#tab-settings")).to_have_attribute(
        "aria-controls", "settings-dropdown-menu"
    )
    expect(page.locator("#tab-bench")).to_have_attribute(
        "aria-controls", "bench-dropdown-menu"
    )

    # Verify Enter, Space, and ArrowDown open each dropdown, focus first menuitem,
    # ArrowDown/ArrowUp/Home/End navigate, and Escape closes + restores focus.
    for trigger_id, menu_id in (
        ("tab-models", "models-dropdown-menu"),
        ("tab-settings", "settings-dropdown-menu"),
        ("tab-bench", "bench-dropdown-menu"),
    ):
        trigger = page.locator(f"#{trigger_id}")
        menu = page.locator(f"#{menu_id}")
        items = menu.locator('[role="menuitem"]')
        expect(menu).to_have_attribute("role", "menu")
        for key in ("Enter", "Space", "ArrowDown"):
            trigger.focus()
            expect(trigger).to_have_attribute("aria-expanded", "false")
            page.keyboard.press(key)
            expect(menu).to_be_visible()
            expect(trigger).to_have_attribute("aria-expanded", "true")
            expect(items.first).to_be_focused()
            page.keyboard.press("ArrowDown")
            expect(items.nth(1)).to_be_focused()
            page.keyboard.press("End")
            expect(items.last).to_be_focused()
            page.keyboard.press("Home")
            expect(items.first).to_be_focused()
            page.keyboard.press("ArrowUp")
            expect(items.last).to_be_focused()
            page.keyboard.press("Escape")
            expect(menu).not_to_be_visible()
            expect(trigger).to_have_attribute("aria-expanded", "false")
            expect(trigger).to_be_focused()

    # Hover-opened menu dismisses on Escape without moving focus.
    page.locator("#tab-status").focus()
    page.locator("#tab-models").hover()
    expect(page.locator("#models-dropdown-menu")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#models-dropdown-menu")).not_to_be_visible()
    expect(page.locator("#tab-status")).to_be_focused()

    # Theme menu: focus/Tab does not open automatically; click toggles;
    # Enter/Space/ArrowDown open and focus first menuitem; Escape restores focus.
    theme_trigger = page.locator("#dashboard-theme-trigger")
    theme_menu = page.locator("#dashboard-theme-menu")
    theme_trigger.focus()
    expect(theme_menu).not_to_be_visible()
    expect(theme_trigger).to_have_attribute("aria-expanded", "false")

    theme_trigger.click()
    expect(theme_menu).to_be_visible()
    expect(theme_trigger).to_have_attribute("aria-expanded", "true")
    theme_trigger.click()
    expect(theme_menu).not_to_be_visible()

    for key in ("Enter", "Space", "ArrowDown"):
        theme_trigger.focus()
        page.keyboard.press(key)
        expect(theme_menu).to_be_visible()
        radios = theme_menu.locator('[role="menuitemradio"]')
        assert radios.count() == 3
        expect(radios.first).to_be_focused()
        expect(
            theme_menu.locator('[role="menuitemradio"][aria-checked="true"]')
        ).to_have_count(1)
        readability = theme_menu.locator('[role="menuitemcheckbox"]')
        expect(readability).to_have_attribute("aria-checked", "false")
        page.keyboard.press("Escape")
        expect(theme_menu).not_to_be_visible()
        expect(theme_trigger).to_be_focused()

    # Cluster button becomes visible and navigable when distributed inference is active.
    page.evaluate("""() => {
        Alpine.$data(document.querySelector('[x-data="dashboard()"]'))
            .globalSettings.server.distributed_inference_active = true;
    }""")
    expect(page.locator("#tab-cluster")).to_be_visible()
    page.locator("#tab-cluster").click()
    expect(page.locator("#panel-cluster")).to_be_visible()
    expect(page.locator("#tab-cluster")).to_have_attribute("aria-current", "page")


@pytest.mark.integration
def test_dashboard_tooltips_focus_hover_and_escape(keyboard_page):
    page, expect = keyboard_page

    # Navbar version link tooltip opens on focus, is hoverable, and closes on Escape without moving focus.
    version_link = page.locator('nav a[aria-describedby="navbar-version-tooltip"]')
    version_tip = page.locator("#navbar-version-tooltip")
    expect(version_tip).to_have_attribute("role", "tooltip")
    version_link.focus()
    expect(version_tip).to_be_visible()
    version_tip.hover()
    expect(version_tip).to_be_visible()
    page.keyboard.press("Escape")
    expect(version_tip).not_to_be_visible()
    expect(version_link).to_be_focused()

    # Logs level info button tooltip opens on focus and closes on Escape.
    page.locator("#tab-logs").click()
    logs_btn = page.locator('button[aria-describedby="logs-level-tooltip"]')
    logs_tip = page.locator("#logs-level-tooltip")
    expect(logs_tip).to_have_attribute("role", "tooltip")
    logs_btn.focus()
    expect(logs_tip).to_be_visible()
    page.keyboard.press("Escape")
    expect(logs_tip).not_to_be_visible()
    expect(logs_btn).to_be_focused()

    # Floating tooltip in model settings modal: focus opens, pointer hover keeps open,
    # and Escape dismisses tooltip WITHOUT closing the open modal dialog.
    page.locator("#tab-models").click()
    page.locator('button[\\@click="openModelSettingsFromManager(model.name)"]').click()
    model_dialog = page.get_by_role("dialog", name="sample-model", exact=True)
    expect(model_dialog).to_be_visible()
    model_dialog.locator('button[\\@click="togglePresetsDrawer()"]').click()
    drawer = model_dialog.locator("#ms-presets-drawer")
    drawer.locator("button[\\@click=\"setScope('preset')\"]").click()
    refresh_btn = drawer.locator('button[\\@click="refreshPresets()"]:visible')
    refresh_btn.focus()
    floating_tip = page.locator("#dashboard-floating-tooltip")
    expect(floating_tip).to_have_attribute("role", "tooltip")
    expect(floating_tip).to_be_visible()
    expect(refresh_btn).to_have_attribute(
        "aria-describedby", "dashboard-floating-tooltip"
    )
    floating_tip.hover()
    expect(floating_tip).to_be_visible()
    page.keyboard.press("Escape")
    expect(floating_tip).not_to_be_visible()
    expect(drawer).to_be_visible()
    expect(model_dialog).to_be_visible()
    expect(refresh_btn).to_be_focused()
    page.keyboard.press("Escape")
    expect(drawer).not_to_be_visible()
    expect(model_dialog).to_be_visible()
    page.keyboard.press("Escape")
    expect(model_dialog).not_to_be_visible()

    # Settings badges (sym_block_badge, GGUF, helper, hidden, API profile) are keyboard focusable.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.models = [{
            id: 'sample-gguf',
            display_name: 'sample-gguf',
            model_format: 'gguf',
            is_helper: true,
            is_hidden: true,
            sym_block: { bits: 6, group_size: 128, fwht: 128 },
            exposed_profiles: [{ name: 'fast', api_name: 'fast-api', description: 'Fast profile' }],
            settings: {},
        }];
        app.setSettingsTab('models');
    }""")
    gguf_badge = page.locator("#panel-models span.badge", has_text="GGUF").first
    expect(gguf_badge).to_have_attribute("tabindex", "0")
    gguf_badge.focus()
    expect(floating_tip).to_be_visible()
    page.keyboard.press("Escape")
    expect(floating_tip).not_to_be_visible()
    expect(gguf_badge).to_be_focused()


@pytest.mark.integration
def test_chat_tooltips_focus_hover_and_escape(chat_page):
    page, expect = chat_page
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data]'));
        app.apiKeySet = true;
        app.sidebarOpen = true;
    }""")

    # Chat version link tooltip
    version_link = page.locator('a[aria-describedby="chat-version-tooltip"]')
    version_tip = page.locator("#chat-version-tooltip")
    expect(version_tip).to_have_attribute("role", "tooltip")
    version_link.focus()
    expect(version_tip).to_be_visible()
    version_tip.hover()
    expect(version_tip).to_be_visible()
    page.keyboard.press("Escape")
    expect(version_tip).not_to_be_visible()
    expect(version_link).to_be_focused()

    # Chat context capsule tooltip
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data]'));
        app.currentModel = 'sample-model';
        app.messages = [
            { id: 'm1', role: 'user', content: 'Hello world', usage: { prompt_tokens: 120, completion_tokens: 80 } }
        ];
        app.contextTokensUsed = () => 200;
        app.contextWindowForCurrentModel = () => 4096;
        app.contextUsagePercent = () => 5;
    }""")
    ctx_trigger = page.locator('[aria-describedby="chat-context-tooltip"]')
    ctx_tip = page.locator("#chat-context-tooltip")
    expect(ctx_trigger).to_be_visible()
    expect(ctx_trigger).to_have_attribute("tabindex", "0")
    expect(ctx_tip).to_have_attribute("role", "tooltip")
    ctx_trigger.focus()
    expect(ctx_tip).to_be_visible()
    ctx_tip.hover()
    expect(ctx_tip).to_be_visible()
    page.keyboard.press("Escape")
    expect(ctx_tip).not_to_be_visible()
    expect(ctx_trigger).to_be_focused()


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
        assert len(nav_labels) == len(
            set(nav_labels)
        ), f"Duplicate nav labels on {tab_id}: {nav_labels}"


@pytest.mark.integration
def test_skip_link_landmarks_and_headings_on_chat_and_login():
    playwright = pytest.importorskip("playwright.sync_api")

    with playwright.sync_playwright() as driver:
        browser = launch_chromium(driver)
        try:
            for configured in (False, True):
                login_html = _render_template(
                    "login.html", api_key_configured=configured
                )
                with traced_page(
                    browser,
                    name=f"skip_link_login_configured_{configured}",
                    viewport={"width": 1280, "height": 900},
                ) as page:
                    page.set_default_timeout(5000)
                    errors = []
                    page.on(
                        "pageerror",
                        lambda error, _errors=errors: _errors.append(str(error)),
                    )
                    page.route("**/*", _route_static_and_html(login_html))
                    page.goto("http://omlx.test/admin/login")
                    skip = page.locator("a.skip-link")
                    skip.focus()
                    page.keyboard.press("Enter")
                    playwright.expect(page.locator("main#main-content")).to_be_focused()
                    headings = _assert_heading_outline(page)
                    assert headings[0] == {"level": 1, "text": "GoMLX"}
                    assert not errors

            chat_html = _render_template("chat.html", api_key="test-key")
            with traced_page(
                browser,
                name="skip_link_chat",
                viewport={"width": 1440, "height": 1000},
            ) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/*", _route_static_and_html(chat_html))
                page.goto("http://127.0.0.1/admin/chat")
                playwright.expect(page.locator("main#main-content")).to_be_visible()
                playwright.expect(
                    page.locator('nav[aria-label="Chat history"]')
                ).to_be_visible()
                skip = page.locator("a.skip-link")
                skip.focus()
                page.keyboard.press("Enter")
                playwright.expect(page.locator("main#main-content")).to_be_focused()
                empty_headings = _assert_heading_outline(page)
                assert empty_headings[0] == {"level": 1, "text": "Chat with GoMLX"}

                page.evaluate("""() => {
                    const data = Alpine.$data(document.querySelector('[x-data]'));
                    data.currentChatId = 'chat-1';
                    data.chatHistory = [{ id: 'chat-1', title: 'Accessibility Audit', messages: [] }];
                    data.messages = [{ id: 'm1', role: 'user', content: 'Hello', _web: {} }];
                }""")
                playwright.expect(page.locator("h1.sr-only")).to_have_text(
                    "Accessibility Audit"
                )
                populated_headings = _assert_heading_outline(page)
                assert populated_headings[0] == {
                    "level": 1,
                    "text": "Accessibility Audit",
                }
                assert not errors
        finally:
            browser.close()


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
    drawer_toggle = model.locator('button[\\@click="togglePresetsDrawer()"]')
    drawer_toggle.click()
    drawer = model.locator("#ms-presets-drawer")
    expect(drawer).to_be_visible()
    drawer_close = drawer.locator('button[\\@click="closePresetsDrawer()"]')
    expect(drawer_close).to_be_focused()
    body = model.locator('[x-ref="modelSettingsBody"]')
    if viewport[0] <= 900:
        expect(body).to_have_js_property("inert", True)
        expect(drawer).to_have_attribute("role", "dialog")
        expect(drawer).to_have_attribute("aria-modal", "true")
        expect(drawer).to_have_attribute("tabindex", "-1")
        drawer_controls = drawer.locator("button:visible:enabled")
        drawer_first = drawer_controls.first
        drawer_last = drawer_controls.last
        drawer_last.focus()
        page.keyboard.press("Tab")
        expect(drawer_first).to_be_focused()
        page.keyboard.press("Shift+Tab")
        expect(drawer_last).to_be_focused()
    else:
        expect(body).to_have_js_property("inert", False)
        assert drawer.get_attribute("role") is None
        assert drawer.get_attribute("aria-modal") is None
        body_input = body.locator("input:visible:enabled").first
        body_input.focus()
        expect(body_input).to_be_focused()
        page.set_viewport_size({"width": 800, "height": 900})
        expect(body).to_have_js_property("inert", True)
        expect(drawer_close).to_be_focused()
        page.set_viewport_size(dict(zip(("width", "height"), viewport)))
        expect(body).to_have_js_property("inert", False)
    drawer.locator("button[\\@click=\"setScope('preset')\"]").click()
    drawer.locator('button[\\@click="refreshPresets()"]:visible').hover()
    tooltip = page.locator('[x-ref="floatingTooltip"]')
    expect(tooltip).to_be_visible()
    assert tooltip.evaluate("el => el.closest('dialog').open")
    page.mouse.move(0, 0)
    recipe = drawer.locator("button[\\@click=\"openSettingsApply('recipe')\"]")
    recipe.focus()
    page.keyboard.press("Enter")
    flow = drawer.locator("#ms-snapshot-flow")
    expect(flow).to_be_visible()
    expect(flow.locator("textarea:not([readonly])")).to_be_visible()
    page.evaluate("""() => {
        Alpine.$data(document.querySelector('[x-data="dashboard()"]'))
            .settingsApply.phase = 'loading';
    }""")
    page.keyboard.press("Escape")
    expect(flow).to_be_visible()
    page.evaluate("""() => {
        Alpine.$data(document.querySelector('[x-data="dashboard()"]'))
            .settingsApply.phase = 'input';
    }""")
    expect(flow.locator("textarea:not([readonly])")).to_be_visible()
    page.keyboard.press("Escape")
    expect(flow).not_to_be_visible()
    expect(drawer).to_be_visible()
    expect(model).to_be_visible()
    expect(recipe).to_be_focused()
    page.keyboard.press("Escape")
    expect(drawer).not_to_be_visible()
    expect(model).to_be_visible()
    expect(drawer_toggle).to_be_focused()
    assert body.get_attribute("inert") is None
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


def _assert_min_target_size(locator, minimum=24):
    box = locator.bounding_box()
    assert box is not None
    assert round(box["width"], 2) >= minimum, f"width {box['width']} < {minimum}"
    assert round(box["height"], 2) >= minimum, f"height {box['height']} < {minimum}"
    return box


def _assert_non_overlapping_horizontal_gap(left_box, right_box, minimum_gap=8):
    gap = round(right_box["x"] - (left_box["x"] + left_box["width"]), 2)
    assert gap >= minimum_gap, (
        f"Expected horizontal gap >= {minimum_gap}px between adjacent controls, got {gap}px "
        f"(left={left_box}, right={right_box})"
    )


@pytest.mark.integration
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_dashboard_controls_meet_minimum_target_size(keyboard_page, theme):
    page, expect = keyboard_page
    page.evaluate(
        """(theme) => {
            const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
            app.setTheme(theme);
            app.managerSearch = 'sample';
            app.globalSettings.auth.sub_keys = [
                {name: 'CI Key', key: 'sk-omlx-1234567890abcdef', created_at: '2026-01-15T00:00:00Z'}
            ];
            app.globalSettings.server.distributed_inference_active = true;
            app.stats.active_models = {
                memory_pressure: { enabled: false },
                models: [{
                    id: 'sample-model',
                    pinned: false,
                    request_abort: true,
                    active_requests: 1,
                    prefilling: [{
                        request_id: 'req-prefill-12345678',
                        processed: 512,
                        total: 1024,
                        speed: 120,
                        elapsed: 1.2,
                    }],
                    generating: [{
                        request_id: 'req-gen-12345678',
                        generated_tokens: 42,
                        tokens_per_second: 35.5,
                        elapsed_seconds: 1.5,
                        last_activity_age_seconds: 0,
                    }],
                }],
            };
            app.benchQueue = [{ queue_id: 'q-1', model_id: 'sample-model' }];
            app.benchSingleResults = [{
                prompt_tokens: 1024,
                ttft_ms: 12.3,
                tpot_ms: 4.5,
                processing_tps: 100.0,
                gen_tps: 50.0,
                e2e_latency_s: 1.234,
                total_throughput: 80.0,
                peak_memory_bytes: 1073741824,
            }];
            app.benchBatchResults = [{
                batch_size: 4,
                gen_tps: 120.0,
                speedup: 2.4,
                processing_tps: 200.0,
                ttft_ms: 20.0,
                e2e_latency_s: 2.0,
            }];
            app.accQueue = [{ model_id: 'sample-model', benchmarks: ['mmlu'] }];
            app.accAllResults = [{
                benchmark: 'mmlu',
                model_id: 'sample-model',
                accuracy: 0.85,
                correct: 85,
                total: 100,
                time_s: 12.4,
                category_scores: { math: { correct: 10, total: 10, accuracy: 1.0 } },
                _showCategories: false,
            }];
        }""",
        theme,
    )
    expect(page.locator("html")).to_have_attribute("data-theme", theme)

    nav = page.locator("nav")
    brand = nav.locator('a[href="/admin/dashboard"]', has_text="GoMLX")
    version = nav.locator('a[aria-describedby="navbar-version-tooltip"]')
    brand_box = _assert_min_target_size(brand)
    version_box = _assert_min_target_size(version)
    assert version_box["x"] >= brand_box["x"] + brand_box["width"]

    models_panel = page.locator("#panel-models")
    clear_search = models_panel.locator("button[\\@click=\"managerSearch = ''\"]")
    favorite = models_panel.locator('button[\\@click\\.stop*="is_favorite"]').first
    copy_name = models_panel.locator('button[\\@click\\.stop*="apiModelName"]').first
    expect(clear_search).to_be_visible()
    expect(favorite).to_be_visible()
    expect(copy_name).to_be_visible()
    _assert_min_target_size(clear_search)
    _assert_min_target_size(favorite)
    _assert_min_target_size(copy_name)

    page.locator("#tab-settings").click()
    reveal_subkey = page.locator('button[\\@click*="showSubKeys"]').first
    expect(reveal_subkey).to_be_visible()
    _assert_min_target_size(reveal_subkey)

    # Active models stop-request icon buttons (blocks/_active_models.html)
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.mainTab = 'status';
    }""")
    expect(page.locator("#panel-status")).to_be_visible()
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.dashLayout = DashboardLayout.defaultLayout();
        app.ensureDashboardGrid();
    }""")
    stop_buttons = page.locator('button[\\@click*="abortRequest("]:visible')
    expect(stop_buttons.first).to_be_visible()
    assert stop_buttons.count() >= 2
    for idx in range(stop_buttons.count()):
        _assert_min_target_size(stop_buttons.nth(idx))

    # Logs level help tooltip button (_logs.html)
    page.locator("#tab-logs").click()
    logs_tip_btn = page.locator('button[aria-describedby="logs-level-tooltip"]')
    expect(logs_tip_btn).to_be_visible()
    _assert_min_target_size(logs_tip_btn)

    # Throughput benchmark table header tooltip buttons and queue remove (_bench.html)
    page.locator("#tab-bench").click()
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.benchTab = 'throughput';
    }""")
    bench_panel = page.locator("#panel-bench")
    bench_queue_remove = bench_panel.locator(
        'button[\\@click="removeFromBenchQueue(q.queue_id)"]'
    ).first
    expect(bench_queue_remove).to_be_visible()
    _assert_min_target_size(bench_queue_remove)

    bench_th_tips = bench_panel.locator('th button[\\@mouseenter*="showTip("]:visible')
    expect(bench_th_tips.first).to_be_visible()
    assert bench_th_tips.count() == 15
    for idx in range(bench_th_tips.count()):
        _assert_min_target_size(bench_th_tips.nth(idx))

    # Accuracy benchmark compact controls (_bench_accuracy.html)
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.benchTab = 'accuracy';
    }""")
    acc_advanced = bench_panel.locator(
        'button[\\@click="accAdvancedOptionsOpen = !accAdvancedOptionsOpen"]'
    )
    acc_queue_remove = bench_panel.locator(
        'button[\\@click="removeFromAccQueue(idx)"]'
    ).first
    acc_categories = bench_panel.locator(
        'button[\\@click="r._showCategories = !r._showCategories"]'
    ).first
    acc_download = bench_panel.locator('button[id^="acc-download-trigger-"]').first
    for ctrl in (acc_advanced, acc_queue_remove, acc_categories, acc_download):
        expect(ctrl).to_be_visible()
        _assert_min_target_size(ctrl)

    # Cluster pairing and staging compact caption buttons (_cluster.html)
    page.locator("#tab-cluster").click()
    page.evaluate("""() => {
        const cw = Alpine.$data(document.querySelector('[x-data="clusterWizard()"]'));
        cw.devicesLoaded = true;
        cw.devicesUnreachable = false;
        cw.choosingModel = false;
        cw.stage = null;
        cw.join.state = 'error';
        cw.join.error = 'Code expired';
        cw.pairing.target = { node_id: 'peer-1', name: 'Peer Mac' };
    }""")
    join_restart = page.locator("[data-cluster-join-restart]")
    pair_deny = page.locator("[data-cluster-deny]")
    expect(join_restart).to_be_visible()
    expect(pair_deny).to_be_visible()
    _assert_min_target_size(join_restart)
    _assert_min_target_size(pair_deny)

    page.evaluate("""() => {
        const cw = Alpine.$data(document.querySelector('[x-data="clusterWizard()"]'));
        cw.choosingModel = true;
        cw.stage = 'plan';
        cw.plan = {
            strategy: 'pipeline',
            total_layers: 32,
            assignments: [{ rank: 0, node_id: 'self', start_layer: 0, end_layer: 32, layer_count: 32 }],
        };
        cw.stagingJob = { status: 'running', nodes: [] };
    }""")
    staging_dismiss = page.locator("[data-cluster-staging-dismiss]")
    expect(staging_dismiss).to_be_visible()
    _assert_min_target_size(staging_dismiss)

    # Model settings modal templates, profiles, delete confirm, and footer dismiss (_modal_model_settings.html)
    page.locator("#tab-models").click()
    page.locator('button[\\@click="openModelSettingsFromManager(model.name)"]').click()
    model_dialog = page.get_by_role("dialog", name="sample-model", exact=True)
    expect(model_dialog).to_be_visible()
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.presetsDrawerOpen = true;
        app.templates = [{ name: 'tmpl-1', display_name: 'Fast Template', settings: { temperature: 0.2 } }];
        app.templateDeleteConfirm = 'tmpl-1';
        app.profiles = [{ name: 'prof-1', display_name: 'Coding Profile', expose_as_model: true, settings: { temperature: 0.7 } }];
        app.profileDeleteConfirm = 'prof-1';
        app.modelSettingsValidation = { message: '', tab: null };
        app.modelSettingsSaveError = '';
        app.modelSettingsStatusBanner = { visible: true, message: 'Reload required' };
        app.profileScope = 'global';
    }""")
    footer_dismiss = model_dialog.locator(
        'button[\\@click="dismissModelSettingsStatusBanner()"]'
    )
    expect(footer_dismiss).to_be_visible()
    _assert_min_target_size(footer_dismiss)

    tmpl_edit = model_dialog.locator(
        'button[\\@click="editingTemplate = tmpl.name"]'
    ).first
    tmpl_delete = model_dialog.locator(
        'button[\\@click="templateDeleteConfirm = tmpl.name"]'
    ).first
    tmpl_yes = model_dialog.locator(
        'button[\\@click="deleteTemplate(tmpl.name)"]'
    ).first
    tmpl_no = model_dialog.locator(
        'button[\\@click="templateDeleteConfirm = null"]'
    ).first
    for ctrl in (tmpl_edit, tmpl_delete, tmpl_yes, tmpl_no):
        expect(ctrl).to_be_visible()
    tmpl_edit_box = _assert_min_target_size(tmpl_edit)
    tmpl_delete_box = _assert_min_target_size(tmpl_delete)
    tmpl_yes_box = _assert_min_target_size(tmpl_yes)
    tmpl_no_box = _assert_min_target_size(tmpl_no)
    _assert_non_overlapping_horizontal_gap(
        tmpl_edit_box, tmpl_delete_box, minimum_gap=8
    )
    _assert_non_overlapping_horizontal_gap(tmpl_yes_box, tmpl_no_box, minimum_gap=8)

    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.profileScope = 'model';
    }""")
    prof_edit = model_dialog.locator(
        'button[\\@click*="editingProfile = p.name"]'
    ).first
    prof_delete = model_dialog.locator(
        'button[\\@click="profileDeleteConfirm = p.name"]'
    ).first
    prof_yes = model_dialog.locator('button[\\@click="deleteProfile(p.name)"]').first
    prof_no = model_dialog.locator(
        'button[\\@click="profileDeleteConfirm = null"]'
    ).first
    for ctrl in (prof_edit, prof_delete, prof_yes, prof_no):
        expect(ctrl).to_be_visible()
    prof_edit_box = _assert_min_target_size(prof_edit)
    prof_delete_box = _assert_min_target_size(prof_delete)
    prof_yes_box = _assert_min_target_size(prof_yes)
    prof_no_box = _assert_min_target_size(prof_no)
    _assert_non_overlapping_horizontal_gap(
        prof_edit_box, prof_delete_box, minimum_gap=8
    )
    _assert_non_overlapping_horizontal_gap(prof_yes_box, prof_no_box, minimum_gap=8)


@pytest.mark.integration
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_chat_sidebar_controls_meet_minimum_target_size(theme):
    playwright = pytest.importorskip("playwright.sync_api")
    from jinja2 import Environment, FileSystemLoader

    locale = json.loads((I18N / "en.json").read_text())
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: locale.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        custom_theme=lambda: None,
        locale_data=locale,
        current_lang="en",
        version="test",
    )
    rendered = (
        env.get_template("chat.html")
        .render(api_key="")
        .replace(
            "</body>",
            f"""<script>
        const originalChatApp = chatApp;
        chatApp = () => {{
            const data = originalChatApp();
            data.init = function() {{
                this.setTheme({theme!r});
                this.apiKeySet = true;
                this.sidebarOpen = true;
                this.chatSearchQuery = 'benchmark';
                this.chatHistory = [
                    {{id: 'chat-1', title: 'Model quantization notes', pinned: false, updated_at: Date.now()}},
                    {{id: 'chat-2', title: 'KV cache benchmark', pinned: true, updated_at: Date.now() - 1000}}
                ];
                this.currentChatId = 'chat-2';
                this.isChatStreaming = (id) => id === 'chat-1';
                this.filteredChatHistory = () => this.chatHistory;
                this.$nextTick(() => {{ if (window.lucide) lucide.createIcons(); }});
            }};
            return data;
        }};
        </script></body>""",
        )
    )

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
            route.fulfill(json={})
        else:
            route.fulfill(body=rendered, content_type="text/html")

    with playwright.sync_playwright() as driver:
        browser = launch_chromium(driver)
        try:
            with traced_page(browser, viewport={"width": 1440, "height": 1000}) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/*", route_request)
                page.goto("http://omlx.test/admin/chat")
                playwright.expect(page.locator("html")).to_have_attribute(
                    "data-theme", theme
                )

                brand = page.locator(
                    'a[href="/admin/dashboard"]', has_text=locale["chat.brand"]
                )
                version = page.locator('a[aria-describedby="chat-version-tooltip"]')
                brand_box = _assert_min_target_size(brand)
                version_box = _assert_min_target_size(version)
                assert (
                    version_box["x"] >= brand_box["x"] + brand_box["width"]
                    or version_box["y"] >= brand_box["y"] + brand_box["height"]
                )

                clear_search = page.locator("button[\\@click=\"chatSearchQuery = ''\"]")
                stop_streaming = page.locator(
                    'button[\\@click="stopChatStreaming(chat.id)"]'
                ).first
                playwright.expect(clear_search).to_be_visible()
                playwright.expect(stop_streaming).to_be_visible()
                _assert_min_target_size(clear_search)
                _assert_min_target_size(stop_streaming)

                row = page.locator("div.group", has_text="KV cache benchmark")
                row.hover()
                pin_btn = row.locator(
                    'button[\\@click\\.stop="togglePinChat(chat.id)"]'
                )
                more_btn = row.locator(
                    'button[\\@click\\.stop="toggleChatMenu(chat.id, $el)"]'
                )
                pin_box = _assert_min_target_size(pin_btn)
                more_box = _assert_min_target_size(more_btn)
                assert more_box["x"] >= pin_box["x"] + pin_box["width"]

                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.renamingChatId = 'chat-2';
                    app.renameDraft = 'KV cache benchmark';
                }""")
                save_rename = page.locator(
                    'button[\\@click\\.stop="saveRenamedChat(chat.id)"]'
                )
                cancel_rename = page.locator(
                    'button[\\@click\\.stop="cancelRenamingChat()"]'
                )
                playwright.expect(save_rename).to_be_visible()
                playwright.expect(cancel_rename).to_be_visible()
                _assert_min_target_size(save_rename)
                _assert_min_target_size(cancel_rename)
                assert not errors
        finally:
            browser.close()


@pytest.fixture
def chat_page(request):
    playwright = pytest.importorskip("playwright.sync_api")
    from jinja2 import Environment, FileSystemLoader

    locale = json.loads((I18N / "en.json").read_text())
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: locale.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        locale_data=locale,
        current_lang="en",
        version="test",
        custom_theme=lambda: None,
    )
    rendered = env.get_template("chat.html").render(api_key="")

    def route_request(route):
        path = urlparse(route.request.url).path
        if path.startswith("/admin/static/"):
            asset = ADMIN_DIR / "static" / path.removeprefix("/admin/static/")
            route.fulfill(
                body=asset.read_bytes(),
                content_type=mimetypes.guess_type(asset)[0]
                or "application/octet-stream",
            )
        elif path.startswith("/v1/models"):
            route.fulfill(json={"data": [{"id": "sample-model"}]})
        elif path.startswith("/admin/api/") or path.startswith("/v1/"):
            route.fulfill(json={})
        else:
            route.fulfill(body=rendered, content_type="text/html")

    with playwright.sync_playwright() as driver:
        browser = launch_chromium(driver)
        try:
            with traced_page(
                browser, request=request, viewport={"width": 1440, "height": 1000}
            ) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/*", route_request)
                page.goto("http://omlx.test/admin/chat")
                page.wait_for_function(
                    "() => document.querySelectorAll('svg.lucide').length > 0"
                )
                yield page, playwright.expect
                assert not errors
        finally:
            browser.close()


def _assert_rendered_svgs_hidden(page):
    unhidden = page.evaluate("""() => {
        const bad = [];
        for (const svg of document.querySelectorAll('svg')) {
            const informative = (
                svg.getAttribute('role') === 'img'
                || svg.hasAttribute('aria-label')
                || svg.hasAttribute('aria-labelledby')
            );
            if (informative) continue;
            if (
                svg.getAttribute('aria-hidden') !== 'true'
                || svg.getAttribute('focusable') !== 'false'
            ) {
                bad.push(svg.outerHTML.slice(0, 140));
            }
        }
        return bad;
    }""")
    assert not unhidden, f"Decorative SVGs missing aria-hidden/focusable: {unhidden}"


def _assert_visible_icon_buttons_named(page):
    unnamed = page.evaluate("""() => {
        const bad = [];
        for (const btn of document.querySelectorAll('button')) {
            const rect = btn.getBoundingClientRect();
            if (rect.width === 0 && rect.height === 0) continue;
            const style = window.getComputedStyle(btn);
            if (style.display === 'none' || style.visibility === 'hidden') continue;
            const hasIcon = btn.querySelector('svg, i[data-lucide]') !== null;
            if (!hasIcon) continue;
            const text = (btn.innerText || '').trim();
            const ariaLabel = (btn.getAttribute('aria-label') || '').trim();
            const ariaLabelledBy = (btn.getAttribute('aria-labelledby') || '').trim();
            if (!text && !ariaLabel && !ariaLabelledBy) {
                bad.push(btn.outerHTML.slice(0, 160));
            }
        }
        return bad;
    }""")
    assert not unnamed, f"Visible icon-only buttons missing accessible name: {unnamed}"


@pytest.mark.integration
def test_dashboard_rendered_svgs_and_icon_buttons_accessibility(keyboard_page):
    page, expect = keyboard_page
    page.wait_for_function("() => document.querySelectorAll('svg.lucide').length > 0")
    _assert_rendered_svgs_hidden(page)
    _assert_visible_icon_buttons_named(page)

    # Key controls expose non-empty aria-label
    mobile_menu = page.locator('button[\\@click="mobileMenuOpen = !mobileMenuOpen"]')
    expect(mobile_menu).to_have_attribute("aria-label", re.compile(r".+"))

    # Modal close buttons rendered via ui.icon_button expose non-empty aria-label
    opener = page.locator('button[\\@click="openModelSettingsFromManager(model.name)"]')
    opener.click()
    model_dialog = page.get_by_role("dialog", name="sample-model", exact=True)
    expect(model_dialog).to_be_visible()
    close_btn = model_dialog.locator('button[\\@click="closeModelSettings()"]').first
    expect(close_btn).to_have_attribute("aria-label", re.compile(r".+"))
    _assert_rendered_svgs_hidden(page)
    _assert_visible_icon_buttons_named(page)


@pytest.mark.integration
def test_chat_rendered_svgs_and_icon_buttons_accessibility(chat_page):
    page, expect = chat_page
    _assert_rendered_svgs_hidden(page)
    _assert_visible_icon_buttons_named(page)

    # Key chat icon-only controls expose non-empty aria-label
    for selector in (
        'button[\\@click="sendMessage()"]',
        'button[\\@click="stopStreaming()"]',
        'button[\\@click="openLeftDrawer()"]',
    ):
        btn = page.locator(selector).first
        expect(btn).to_have_attribute("aria-label", re.compile(r".+"))


@pytest.mark.integration
def test_auth_credential_inputs_validation_and_focus_recovery():
    playwright = pytest.importorskip("playwright.sync_api")

    with playwright.sync_playwright() as driver:
        browser = launch_chromium(driver)
        try:
            # 1. Setup screen validation and focus recovery
            setup_html = _render_template("login.html", api_key_configured=False)
            with traced_page(
                browser,
                name="auth_credential_setup",
                viewport={"width": 1280, "height": 900},
            ) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))

                def route_setup(route):
                    path = urlparse(route.request.url).path
                    if path == "/admin/api/setup-api-key":
                        route.fulfill(
                            status=400,
                            json={"detail": "Server rejected key"},
                        )
                    else:
                        _route_static_and_html(setup_html)(route)

                page.route("**/*", route_setup)
                page.goto("http://omlx.test/admin/login")

                setup_key = page.locator("#setup_api_key")
                setup_confirm = page.locator("#setup_api_key_confirm")
                setup_error = page.locator("#setup_error")
                submit_btn = page.locator('button[type="submit"]')

                playwright.expect(setup_key).to_have_attribute("autocomplete", "off")
                playwright.expect(setup_confirm).to_have_attribute(
                    "autocomplete", "off"
                )
                playwright.expect(setup_key).to_have_attribute("aria-invalid", "false")
                playwright.expect(setup_confirm).to_have_attribute(
                    "aria-invalid", "false"
                )
                playwright.expect(setup_key).to_have_attribute(
                    "aria-describedby", "setup_api_key_hint"
                )
                playwright.expect(setup_confirm).to_have_attribute(
                    "aria-describedby", "setup_api_key_hint"
                )
                playwright.expect(setup_error).not_to_be_visible()

                # Length error -> focuses #setup_api_key
                setup_key.fill("abc")
                setup_confirm.fill("abc")
                submit_btn.click()
                playwright.expect(setup_error).to_be_visible()
                playwright.expect(setup_key).to_have_attribute("aria-invalid", "true")
                playwright.expect(setup_confirm).to_have_attribute(
                    "aria-invalid", "false"
                )
                playwright.expect(setup_key).to_have_attribute(
                    "aria-describedby", "setup_api_key_hint setup_error"
                )
                playwright.expect(setup_key).to_be_focused()

                # Input clears error state
                setup_key.type("d")
                playwright.expect(setup_error).not_to_be_visible()
                playwright.expect(setup_key).to_have_attribute("aria-invalid", "false")
                playwright.expect(setup_key).to_have_attribute(
                    "aria-describedby", "setup_api_key_hint"
                )

                # Whitespace error -> focuses #setup_api_key
                setup_key.fill("bad key")
                setup_confirm.fill("bad key")
                submit_btn.click()
                playwright.expect(setup_error).to_be_visible()
                playwright.expect(setup_key).to_have_attribute("aria-invalid", "true")
                playwright.expect(setup_confirm).to_have_attribute(
                    "aria-invalid", "false"
                )
                playwright.expect(setup_key).to_be_focused()

                # Confirmation mismatch -> focuses #setup_api_key_confirm
                setup_key.fill("valid-key-1234")
                setup_confirm.fill("different-key-5678")
                submit_btn.click()
                playwright.expect(setup_error).to_be_visible()
                playwright.expect(setup_confirm).to_have_attribute(
                    "aria-invalid", "true"
                )
                playwright.expect(setup_key).to_have_attribute("aria-invalid", "false")
                playwright.expect(setup_confirm).to_have_attribute(
                    "aria-describedby", "setup_api_key_hint setup_error"
                )
                playwright.expect(setup_confirm).to_be_focused()

                # Server error -> focuses #setup_api_key
                setup_confirm.fill("valid-key-1234")
                submit_btn.click()
                playwright.expect(setup_error).to_have_text("Server rejected key")
                playwright.expect(setup_key).to_have_attribute("aria-invalid", "true")
                playwright.expect(setup_key).to_be_focused()
                assert not errors

            # 2. Login screen error binding and focus recovery
            login_html = _render_template("login.html", api_key_configured=True)
            with traced_page(
                browser,
                name="auth_credential_login",
                viewport={"width": 1280, "height": 900},
            ) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))

                def route_login(route):
                    path = urlparse(route.request.url).path
                    if path == "/admin/api/login":
                        route.fulfill(status=401, json={"detail": "Invalid API key"})
                    else:
                        _route_static_and_html(login_html)(route)

                page.route("**/*", route_login)
                page.goto("http://omlx.test/admin/login")

                api_key = page.locator("#api_key")
                login_error = page.locator("#login_error")
                playwright.expect(api_key).to_have_attribute(
                    "autocomplete", "current-password"
                )
                playwright.expect(api_key).to_have_attribute("aria-invalid", "false")
                assert api_key.get_attribute("aria-describedby") is None

                api_key.fill("wrong-key")
                page.locator('button[type="submit"]').click()
                playwright.expect(login_error).to_be_visible()
                playwright.expect(api_key).to_have_attribute("aria-invalid", "true")
                playwright.expect(api_key).to_have_attribute(
                    "aria-describedby", "login_error"
                )
                playwright.expect(api_key).to_be_focused()

                api_key.type("x")
                playwright.expect(login_error).not_to_be_visible()
                playwright.expect(api_key).to_have_attribute("aria-invalid", "false")
                assert api_key.get_attribute("aria-describedby") is None
                assert not errors

            # 3. Chat API key modal HTTP 401 reopening and focus recovery
            chat_html = _render_template("chat.html", api_key="")
            with traced_page(
                browser,
                name="auth_credential_chat_401",
                viewport={"width": 1440, "height": 1000},
            ) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))

                def route_chat_401(route):
                    path = urlparse(route.request.url).path
                    if path == "/v1/models":
                        route.fulfill(status=401, json={"detail": "Unauthorized"})
                    else:
                        _route_static_and_html(chat_html)(route)

                page.route("**/*", route_chat_401)
                page.goto("http://omlx.test/admin/chat")

                dialog = page.locator('dialog[aria-labelledby="api-key-modal-title"]')
                chat_key = page.locator("#chat_api_key")
                chat_error = page.locator("#chat_api_key_error")
                playwright.expect(dialog).to_be_visible()
                playwright.expect(chat_key).to_have_attribute(
                    "autocomplete", "current-password"
                )

                # Dismiss modal, then trigger loadModels() 401 -> must reopen and focus #chat_api_key
                page.keyboard.press("Escape")
                playwright.expect(dialog).not_to_be_visible()
                page.evaluate(
                    "() => Alpine.$data(document.querySelector('[x-data=\"chatApp()\"]')).loadModels()"
                )
                playwright.expect(dialog).to_be_visible()
                playwright.expect(chat_error).to_be_visible()
                assert chat_error.evaluate(
                    "el => el.parentElement.getAttribute('role') === 'alert' "
                    "&& el.parentElement.getAttribute('aria-live') === 'assertive'"
                )
                playwright.expect(chat_key).to_have_attribute("aria-invalid", "true")
                playwright.expect(chat_key).to_have_attribute(
                    "aria-describedby", "chat_api_key_error"
                )
                playwright.expect(chat_key).to_be_focused()

                chat_key.type("k")
                playwright.expect(chat_error).not_to_be_visible()
                playwright.expect(chat_key).to_have_attribute("aria-invalid", "false")
                assert chat_key.get_attribute("aria-describedby") is None
                assert not errors
        finally:
            browser.close()


def test_chat_sidebar_inert_dialog_and_focus_css_contracts():
    chat_html = (TEMPLATES / "chat.html").read_text(encoding="utf-8")

    # Collapsed sidebars use inert + visibility: hidden fallback
    assert ':inert="!sidebarOpen"' in chat_html
    assert ':inert="!rightSidebarOpen"' in chat_html
    assert re.search(r"\.sidebar-hidden\s*\{[^}]*visibility:\s*hidden;", chat_html)
    assert re.search(
        r"\.right-sidebar-hidden\s*\{[^}]*visibility:\s*hidden;", chat_html
    )

    # Mobile left sidebar overlay uses dialog semantics and shared trapDialogFocus
    assert 'x-ref="leftDrawer"' in chat_html
    assert ":role=\"leftDrawerOverlay ? 'dialog' : null\"" in chat_html
    assert ":aria-modal=\"leftDrawerOverlay ? 'true' : null\"" in chat_html
    assert '@keydown.tab="leftDrawerOverlay && trapDialogFocus($event)"' in chat_html
    assert '@click="openLeftDrawer()"' in chat_html

    # Hover-only action rows also reveal on :focus-within
    assert ".code-block-wrapper:focus-within .code-btn-row" in chat_html
    assert ".user-message:focus-within .user-message-actions" in chat_html

    # Composer wrapper keeps :focus-within border without suppressing :focus-visible
    assert re.search(
        r"\.input-container:focus-within\s*\{[^}]*border-color:", chat_html
    )
    assert "outline: none !important" not in chat_html


@pytest.mark.integration
@pytest.mark.parametrize("viewport", [(1440, 1000), (390, 844)])
def test_chat_collapsed_sidebars_skipped_in_tab_order(chat_page, viewport):
    page, expect = chat_page
    page.set_viewport_size(dict(zip(("width", "height"), viewport)))
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
        app.apiKeySet = true;
        app.sidebarOpen = false;
        app.rightSidebarOpen = false;
    }""")
    left = page.locator('[x-ref="leftDrawer"]')
    right = page.locator('[x-ref="rightDrawer"]')
    expect(left).to_have_js_property("inert", True)
    expect(right).to_have_js_property("inert", True)
    page.wait_for_function("""() => {
            const l = document.querySelector('[x-ref="leftDrawer"]');
            const r = document.querySelector('[x-ref="rightDrawer"]');
            return getComputedStyle(l).visibility === 'hidden'
                && getComputedStyle(r).visibility === 'hidden';
        }""")

    page.locator("#main-content").focus()
    for _ in range(15):
        page.keyboard.press("Tab")
        in_hidden_sidebar = page.evaluate("""() => {
            const active = document.activeElement;
            const l = document.querySelector('[x-ref="leftDrawer"]');
            const r = document.querySelector('[x-ref="rightDrawer"]');
            return Boolean(active && (l.contains(active) || r.contains(active)));
        }""")
        assert not in_hidden_sidebar, "Tab focus entered a collapsed sidebar"


@pytest.mark.integration
def test_chat_mobile_left_drawer_dialog_focus_lifecycle(chat_page):
    page, expect = chat_page
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
        app.apiKeySet = true;
        app.leftDrawerOverlay = true;
        app.sidebarOpen = false;
        app.showLeftToggle = true;
        app.chatHistory = [{ id: 'c1', title: 'Focus Test Chat', updatedAt: new Date().toISOString() }];
    }""")

    opener = page.locator('button[\\@click="openLeftDrawer()"]')
    drawer = page.locator('[x-ref="leftDrawer"]')
    expect(opener).to_be_visible()
    expect(drawer).to_have_js_property("inert", True)

    opener.focus()
    expect(opener).to_be_focused()
    page.keyboard.press("Enter")

    expect(drawer).to_have_attribute("role", "dialog")
    expect(drawer).to_have_attribute("aria-modal", "true")
    expect(drawer).to_have_js_property("inert", False)
    page.wait_for_function(
        "() => document.querySelector('[x-ref=\"leftDrawer\"]').contains(document.activeElement)"
    )

    # Tab wraps from last focusable control to first and Shift+Tab wraps back.
    controls = drawer.locator(
        "a[href]:visible, button:visible:enabled, input:visible:enabled"
    )
    first_ctrl = controls.first
    last_ctrl = controls.last
    last_ctrl.focus()
    page.keyboard.press("Tab")
    expect(first_ctrl).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(last_ctrl).to_be_focused()

    # Escape closes mobile left drawer and restores focus to the open-sidebar trigger.
    page.keyboard.press("Escape")
    expect(drawer).to_have_js_property("inert", True)
    expect(opener).to_be_visible()
    expect(opener).to_be_focused()

    # Desktop split-pane preserves non-modal <nav> without role=dialog or Tab trapping.
    page.set_viewport_size({"width": 1440, "height": 1000})
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
        app.leftDrawerOverlay = false;
        app.sidebarOpen = true;
    }""")
    expect(drawer).not_to_have_attribute("role", "dialog")
    expect(drawer).not_to_have_attribute("aria-modal", "true")
    last_ctrl = drawer.locator(
        "a[href]:visible, button:visible:enabled, input:visible:enabled"
    ).last
    last_ctrl.focus()
    page.keyboard.press("Tab")
    assert page.evaluate(
        "() => !document.querySelector('[x-ref=\"leftDrawer\"]').contains(document.activeElement)"
    )


@pytest.mark.integration
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_chat_focus_within_actions_and_composer_focus_visible(chat_page, theme):
    page, expect = chat_page
    page.evaluate(
        """(theme) => {
            const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
            app.setTheme(theme);
            app.apiKeySet = true;
            app.currentModel = 'sample-model';
            app.currentChatId = 'chat-focus';
            app.messages = [
                { id: 'u1', role: 'user', content: 'Show me a code block', _web: {} },
                { id: 'a1', role: 'assistant', content: '```python\\nprint("hello")\\n```', _web: {} },
            ];
            app._adminModelsList = [{ id: 'sample-model', reasoning_levels: ['off', 'low', 'medium', 'high'] }];
            app.$nextTick(() => app.addCodeCopyButtons());
        }""",
        theme,
    )
    expect(page.locator("html")).to_have_attribute("data-theme", theme)

    # Focusing a user-message action button reveals .user-message-actions at opacity 1.
    user_action_btn = page.locator(
        ".user-message .user-message-actions .user-message-action-btn"
    ).first
    user_action_btn.focus()
    expect(user_action_btn).to_be_focused()
    expect(page.locator(".user-message .user-message-actions").first).to_have_css(
        "opacity", "1"
    )

    # Focusing a code block action button reveals .code-btn-row at opacity 1.
    code_wrapper = page.locator(".code-block-wrapper:visible").first
    code_btn = code_wrapper.locator(".code-btn-row button").first
    expect(code_btn).to_be_attached()
    code_btn.focus()
    expect(code_btn).to_be_focused()
    expect(code_wrapper.locator(".code-btn-row")).to_have_css("opacity", "1")

    # Mouse click on a button hides outline via :focus:not(:focus-visible).
    toolbar_btn = page.locator(".composer-toolbar button:enabled").first
    toolbar_btn.click()
    expect(toolbar_btn).to_be_focused()
    assert (
        page.evaluate("() => getComputedStyle(document.activeElement).outlineStyle")
        == "none"
    )


def test_status_indicator_and_rating_meter_macros_fail_fast_without_labels():
    from jinja2 import Environment, FileSystemLoader, UndefinedError

    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)

    with pytest.raises(UndefinedError, match="missing_label_on_status_indicator"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{{ ui.status_indicator(icon='check') }}"
        ).render()

    with pytest.raises(UndefinedError, match="missing_visual_cue_on_status_indicator"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{{ ui.status_indicator(label='Active', show_text=False) }}"
        ).render()

    with pytest.raises(UndefinedError, match="missing_aria_label_on_rating_meter"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{{ ui.rating_meter('item.smarts_level', 'recDots(item.smarts_level)') }}"
        ).render()

    indicator_html = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{{ ui.status_indicator(label='Update', icon='arrow-up-circle', show_expr='updateAvailable') }}"
    ).render()
    assert 'data-lucide="arrow-up-circle"' in indicator_html
    assert 'aria-hidden="true"' in indicator_html
    assert "<span>Update</span>" in indicator_html

    meter_html = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{{ ui.rating_meter('item.smarts_level', 'recDots(item.smarts_level)', aria_label='Smarts') }}"
    ).render()
    assert 'role="meter"' in meter_html
    assert 'aria-valuemin="0"' in meter_html
    assert 'aria-valuemax="5"' in meter_html
    assert ':aria-valuenow="item.smarts_level"' in meter_html
    assert 'aria-label="Smarts"' in meter_html
    assert ":aria-valuetext=" in meter_html
    assert 'aria-hidden="true"' in meter_html


def test_tooltip_button_macro_requires_aria_label():
    from jinja2 import Environment, FileSystemLoader, UndefinedError

    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    with pytest.raises(UndefinedError, match="missing_aria_label_on_tooltip_button"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{{ ui.tooltip_button(icon='info') }}"
        ).render()

    rendered = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{{ ui.tooltip_button(aria_label='Help', describedby='help-tip') }}"
    ).render()
    assert 'type="button"' in rendered
    assert 'aria-label="Help"' in rendered
    assert 'aria-describedby="help-tip"' in rendered
    assert "target-min-24" in rendered
    assert 'aria-hidden="true"' in rendered


def test_rendered_dashboard_and_chat_images_all_have_alt():
    from html.parser import HTMLParser

    class _ImgParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.imgs = []

        def handle_starttag(self, tag, attrs):
            if tag == "img":
                self.imgs.append(dict(attrs))

    for template_name, kwargs in (
        ("dashboard.html", {}),
        ("chat.html", {"api_key": ""}),
    ):
        rendered = _render_template(template_name, **kwargs)
        parser = _ImgParser()
        parser.feed(rendered)
        assert parser.imgs, f"Expected <img> tags in {template_name}"
        missing = [
            attrs for attrs in parser.imgs if "alt" not in attrs and ":alt" not in attrs
        ]
        assert (
            not missing
        ), f"{template_name} has <img> tags without alt/:alt: {missing}"

    chat_rendered = _render_template("chat.html", api_key="")
    assert ':alt="imagePreviewAlt(img, idx)"' in chat_rendered
    assert (
        "const name = typeof file.name === 'string' ? file.name.trim() : '';"
        in chat_rendered
    )


def test_dashboard_meters_usage_bars_and_status_indicators_markup():
    from html.parser import HTMLParser

    rendered = _render_template("dashboard.html")

    class _A11yMarkupParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.meters = []
            self.heat_strips = []
            self.heat_bars = []
            self.color_only_dots = []

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            cls = attr_map.get("class", "")
            if attr_map.get("role") == "meter":
                self.meters.append(attr_map)
            if "heat-strip" in cls.split():
                self.heat_strips.append(attr_map)
            if "heat-strip__bar" in cls.split():
                self.heat_bars.append(attr_map)
            x_show = attr_map.get("x-show", "")
            if (
                tag == "span"
                and "rounded-full" in cls
                and (
                    x_show in {"updateAvailable", "customThemeActive"}
                    or "profilesDrift" in x_show
                )
                and ("w-1.5" in cls or "w-2 h-2" in cls)
            ):
                self.color_only_dots.append(attr_map)

    parser = _A11yMarkupParser()
    parser.feed(rendered)

    assert (
        not parser.color_only_dots
    ), f"Color-only dots remain: {parser.color_only_dots}"

    # Smarts/Speed rating meters (0-5) and memory/pressure meter bars (0-100)
    valuenow_exprs = {m.get(":aria-valuenow", "") for m in parser.meters}
    assert any("smarts_level" in expr for expr in valuenow_exprs), valuenow_exprs
    assert any("speed_level" in expr for expr in valuenow_exprs), valuenow_exprs
    for meter in parser.meters:
        valuenow = meter.get(":aria-valuenow", "")
        assert meter.get("aria-valuemin") == "0"
        if "smarts_level" in valuenow or "speed_level" in valuenow:
            assert meter.get("aria-valuemax") == "5"
        else:
            assert meter.get("aria-valuemax") == "100"
        assert meter.get("aria-label") or meter.get(":aria-label")
        assert meter.get(":aria-valuetext")

    # Hourly usage trend strip and bars in _usage.html
    assert parser.heat_strips, "Missing .heat-strip container"
    for strip in parser.heat_strips:
        assert strip.get("role") == "group"
        assert strip.get("aria-label")
    assert parser.heat_bars, "Missing .heat-strip__bar elements"
    for bar in parser.heat_bars:
        assert bar.get("role") == "img"
        assert "usage.hourly_bar_label" in bar.get(":aria-label", "")

    # Active models staleness, navbar update, custom theme active, and profile drift use non-color cues
    assert "activityStateLabel(activity.last_activity_age_seconds)" in rendered
    assert "activityState(activity.last_activity_age_seconds)" in rendered
    assert 'data-lucide="arrow-up-circle"' in rendered
    assert 'data-lucide="pencil"' in rendered
    assert 'x-show="customThemeActive"' in rendered
    assert "activityDotClass(activity.last_activity_age_seconds)" not in rendered


def test_new_indicator_and_meter_i18n_keys_exist_in_all_12_locales():
    required = (
        "navbar.update_badge",
        "navbar.theme.custom_active",
        "modal.model_settings.profiles.drift_badge",
        "status.active_models.state_active",
        "status.active_models.state_slow",
        "status.active_models.state_stalled",
        "models.recommend.smarts_meter_value",
        "models.recommend.speed_meter_value",
        "chat.image_preview_named",
        "chat.image_preview_numbered",
        "usage.hourly_bar_label",
    )
    locale_files = sorted(I18N.glob("*.json"))
    assert len(locale_files) == 12
    for locale_path in locale_files:
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        for key in required:
            assert data.get(key, "").strip(), f"{locale_path.name} missing {key}"


def test_activity_state_and_image_preview_alt_js_helpers():
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")

    dashboard_js = (ADMIN_DIR / "static/js/dashboard.js").read_text(encoding="utf-8")
    chat_html = (TEMPLATES / "chat.html").read_text(encoding="utf-8")
    en = json.loads((I18N / "en.json").read_text(encoding="utf-8"))

    # Extract activityState / activityStateLabel / activityStateClass block from dashboard.js
    m_act = re.search(
        r"(activityState\(seconds\)\s*\{.*?activityStateClass\(seconds\)\s*\{.*?\n\s*\},)",
        dashboard_js,
        re.S,
    )
    assert m_act is not None, "activityState helpers not found in dashboard.js"

    # Extract imagePreviewAlt method from chat.html
    m_img = re.search(
        r"(imagePreviewAlt\(img,\s*idx\)\s*\{.*?\n\s*\},)", chat_html, re.S
    )
    assert m_img is not None, "imagePreviewAlt helper not found in chat.html"

    script = f"""
    const dict = {json.dumps(en)};
    global.window = {{ t: (k) => dict[k] ?? k }};
    const dash = {{
        {m_act.group(1)}
    }};
    const chat = {{
        {m_img.group(1)}
    }};
    const assert = require('assert');
    assert.strictEqual(dash.activityState(null), 'active');
    assert.strictEqual(dash.activityState(5), 'active');
    assert.strictEqual(dash.activityState(20), 'slow');
    assert.strictEqual(dash.activityState(45), 'stalled');
    assert.strictEqual(dash.activityStateLabel(5), 'Active');
    assert.strictEqual(dash.activityStateLabel(20), 'Slow');
    assert.strictEqual(dash.activityStateLabel(45), 'Stalled');
    assert.notStrictEqual(dash.activityStateClass(5), dash.activityStateClass(20));
    assert.notStrictEqual(dash.activityStateClass(20), dash.activityStateClass(45));
    assert.strictEqual(chat.imagePreviewAlt({{ name: 'chart.png' }}, 0), 'Attached image: chart.png');
    assert.strictEqual(chat.imagePreviewAlt({{ name: '  ' }}, 0), 'Attached image 1');
    assert.strictEqual(chat.imagePreviewAlt({{}}, 2), 'Attached image 3');
    """
    res = subprocess.run([node], input=script, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


@pytest.mark.integration
def test_dashboard_layout_keyboard_editing_accessibility(keyboard_page):
    page, expect = keyboard_page
    page.locator("#tab-status").click()
    expect(page.locator("#panel-status")).to_be_visible()

    # Initialize default layout and enter edit mode on the Status tab.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.dashLayout = DashboardLayout.defaultLayout();
        app.ensureDashboardGrid();
        app.startDashboardEdit();
    }""")
    expect(page.locator(".dash-tray")).to_be_visible()
    page.wait_for_function(
        "() => document.querySelectorAll('.dash-block-actions svg.lucide').length > 0"
    )
    _assert_rendered_svgs_hidden(page)
    _assert_visible_icon_buttons_named(page)

    # Block bodies are inert during edit mode so keyboard focus skips dimmed controls.
    serving_block = page.locator('.dash-block[data-block="serving_stats"]')
    serving_body = serving_block.locator(".dash-block-body")
    assert serving_body.evaluate("el => el.inert") is True
    assert serving_body.get_attribute("inert") is not None

    # Remove Engine Versions block so it appears in the Available blocks tray, then add it back via keyboard.
    live_region = page.locator(
        '#panel-status [role="status"][aria-live="polite"].sr-only'
    )
    engine_block = page.locator('.dash-block[data-block="engine_versions"]')
    engine_block.locator('[data-dash-action="remove"]').click()
    tray_add = page.locator(
        '.dash-tray-pill[data-block="engine_versions"] button.dash-tray-add'
    )
    expect(tray_add).to_be_visible()
    expect(tray_add).to_have_attribute("aria-label", "Add Engine Versions to dashboard")
    expect(tray_add).to_be_focused()
    expect(live_region).to_have_text("Engine Versions removed from dashboard")
    page.keyboard.press("Enter")
    expect(engine_block).to_be_visible()
    expect(tray_add).not_to_be_visible()

    # Resize and move Serving Stats using native buttons.
    expect(serving_block.locator('[data-dash-action="wider"]')).to_be_disabled()
    narrower = serving_block.locator('[data-dash-action="narrower"]')
    narrower.focus()
    page.keyboard.press("Enter")
    expect(serving_block.locator('[data-dash-action="wider"]')).to_be_enabled()
    expect(serving_block.locator('[data-dash-action="move-right"]')).to_be_enabled()

    # Open Customize tiles popover and reorder a tile with keyboard while preserving focus.
    tiles_btn = serving_block.locator(
        'button[\\@click="dashTilePickerOpen = !dashTilePickerOpen"]'
    )
    tiles_btn.click()
    picker = serving_block.locator(".dash-tile-picker")
    expect(picker).to_be_visible()
    _assert_rendered_svgs_hidden(page)
    _assert_visible_icon_buttons_named(page)

    # First tile cannot move up; moving second tile up updates order and keeps focus inside picker.
    expect(picker.locator('[data-dash-tile-move="requests:up"]')).to_be_disabled()
    move_up_prefill = picker.locator('[data-dash-tile-move="prefill_tokens:up"]')
    move_up_prefill.focus()
    expect(move_up_prefill).to_be_focused()
    page.keyboard.press("Enter")
    order = page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        return app.dashDraft.servingTileOrder;
    }""")
    assert order[0] == "prefill_tokens"
    assert order[1] == "requests"
    # Since prefill_tokens is now first, its up button is disabled and focus moves to its down button.
    expect(
        picker.locator('[data-dash-tile-move="prefill_tokens:down"]')
    ).to_be_focused()
    live_text = live_region.inner_text()
    assert "Prefill Tokens" in live_text

    # Pressing Escape inside the tile picker closes it and returns focus to the trigger button.
    page.keyboard.press("Escape")
    expect(picker).to_have_count(0)
    expect(tiles_btn).to_be_focused()

    # Exiting edit mode clears inert on block bodies so normal view controls remain operable.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.cancelDashboardEdit();
    }""")
    expect(page.locator(".dash-tray")).not_to_be_visible()
    assert serving_body.evaluate("el => el.inert") is False
    assert serving_body.get_attribute("inert") is None


@pytest.mark.integration
@pytest.mark.parametrize(
    ("viewport", "expected_scroll_margin"),
    [
        ({"width": 1440, "height": 800}, "104px"),
        ({"width": 390, "height": 844}, "144px"),
    ],
)
def test_settings_sticky_bar_does_not_obscure_keyboard_focus(
    keyboard_page, viewport, expected_scroll_margin
):
    page, expect = keyboard_page
    page.set_viewport_size(viewport)
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.mainTab = 'settings';
        app.activeTab = 'global';
        app.globalSettingsLoaded = true;
        app.globalSettingsSnapshot = JSON.stringify(app.globalSettings);
    }""")
    expect(page.locator("#panel-settings")).to_be_visible()
    expect(page.locator(".settings-layout")).to_be_visible()

    first_input = page.locator("#settings-auth input, #settings-server input").first
    first_input.focus()
    first_input.fill("dirty-settings-check")

    sticky_bar = page.locator(".settings-sticky-bar")
    expect(sticky_bar).to_be_visible()

    checked_controls = 0
    for _ in range(45):
        page.keyboard.press("Tab")
        state = page.evaluate("""() => {
            const el = document.activeElement;
            const bar = document.querySelector('.settings-sticky-bar');
            if (!el || !bar) return null;
            const inBar = bar.contains(el);
            const inLayout = !!el.closest('.settings-layout');
            const rect = el.getBoundingClientRect();
            const barRect = bar.getBoundingClientRect();
            return {
                inBar,
                inLayout,
                id: el.id || el.tagName,
                top: rect.top,
                bottom: rect.bottom,
                barTop: barRect.top,
                barBottom: barRect.bottom,
                scrollMarginBottom: getComputedStyle(el).scrollMarginBottom,
            };
        }""")
        assert state is not None
        if state["inBar"]:
            break
        if not state["inLayout"]:
            continue
        checked_controls += 1
        assert state["scrollMarginBottom"] == expected_scroll_margin
        assert state["bottom"] <= state["barTop"], (
            f"Focused control {state['id']} (bottom={state['bottom']}) "
            f"obscured by .settings-sticky-bar (top={state['barTop']}) "
            f"at viewport {viewport}"
        )

    assert checked_controls >= 15

    sticky_button = sticky_bar.locator("button").first
    sticky_button.focus()
    assert (
        sticky_button.evaluate("el => getComputedStyle(el).scrollMarginBottom")
        == "16px"
    )


@pytest.mark.integration
def test_dashboard_kwargs_and_bench_download_menus_keyboard(keyboard_page):
    page, expect = keyboard_page

    # 1. Model settings kwargs Add menu inside <dialog>: Escape closes ONLY the menu.
    page.locator("#tab-models").click()
    page.locator('button[\\@click="openModelSettingsFromManager(model.name)"]').click()
    model_dialog = page.get_by_role("dialog", name="sample-model", exact=True)
    expect(model_dialog).to_be_visible()
    page.evaluate("""() => {
        Alpine.$data(document.querySelector('[x-data="dashboard()"]')).modelSettingsTab = 'performance';
    }""")

    add_trigger = model_dialog.locator("#mms-add-kwarg-trigger")
    add_menu = model_dialog.locator("#mms-add-kwarg-menu")
    add_trigger.scroll_into_view_if_needed()
    add_trigger.focus()
    expect(add_trigger).to_have_attribute("aria-haspopup", "menu")
    expect(add_trigger).to_have_attribute("aria-expanded", "false")

    page.keyboard.press("ArrowDown")
    expect(add_menu).to_be_visible()
    expect(add_trigger).to_have_attribute("aria-expanded", "true")
    visible_items = add_menu.locator('[role="menuitem"]:visible')
    expect(visible_items.first).to_be_focused()
    page.keyboard.press("End")
    expect(visible_items.last).to_be_focused()
    page.keyboard.press("Escape")
    expect(add_menu).not_to_be_visible()
    expect(add_trigger).to_have_attribute("aria-expanded", "false")
    expect(add_trigger).to_be_focused()
    expect(model_dialog).to_be_visible()

    # Second Escape closes the parent modal dialog.
    page.keyboard.press("Escape")
    expect(model_dialog).not_to_be_visible()

    # 2. Accuracy benchmark Download menu: Enter/ArrowDown/Escape + focus restore.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.mainTab = 'bench';
        app.benchTab = 'accuracy';
        app.accAllResults = [{
            model_id: 'sample-model',
            benchmark: 'mmlu',
            accuracy: 0.75,
            correct: 3,
            total: 4,
            time_s: 1.2,
            timestamp: '2026-01-01T00:00:00Z',
            category_scores: {},
        }];
    }""")
    dl_trigger = page.locator("#acc-download-trigger-0")
    dl_menu = page.locator("#acc-download-menu-0")
    expect(dl_trigger).to_be_visible()
    expect(dl_trigger).to_have_attribute("aria-haspopup", "menu")
    dl_trigger.focus()
    page.keyboard.press("Enter")
    expect(dl_menu).to_be_visible()
    expect(dl_trigger).to_have_attribute("aria-expanded", "true")
    dl_items = dl_menu.locator('[role="menuitem"]')
    expect(dl_items.first).to_be_focused()
    page.keyboard.press("ArrowDown")
    expect(dl_items.nth(1)).to_be_focused()
    page.keyboard.press("Escape")
    expect(dl_menu).not_to_be_visible()
    expect(dl_trigger).to_have_attribute("aria-expanded", "false")
    expect(dl_trigger).to_be_focused()


@pytest.mark.integration
def test_chat_unified_menus_and_composer_popovers_keyboard(chat_page):
    page, expect = chat_page

    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
        app.apiKeySet = true;
        app.availableModels = [
            { id: 'model-a', name: 'Model A', is_favorite: false, has_vision: true },
            { id: 'model-b', name: 'Model B', is_favorite: true, has_vision: false },
        ];
        app._adminModelsList = [
            { id: 'model-a', reasoning_levels: ['off', 'low', 'medium', 'high'] },
            { id: 'model-b', reasoning_levels: [] },
        ];
        app.currentModel = 'model-a';
        app.chatHistory = [{ id: 'chat-1', title: 'Test Chat', updatedAt: new Date().toISOString(), pinned: false, messages: [] }];
        app.currentChatId = 'chat-1';
        app.messages = [
            { id: 'u1', role: 'user', content: 'Hello', _web: {} },
            { id: 'a1', role: 'assistant', content: 'Hi there', model: 'model-a', _web: {} },
        ];
    }""")

    # 1. Chat history More actions menu
    hist_trigger = page.locator("#chat-history-menu-trigger-chat-1")
    hist_menu = page.locator("#chat-history-menu-chat-1")
    hist_trigger.focus()
    expect(hist_trigger).to_have_attribute("aria-haspopup", "menu")
    page.keyboard.press("ArrowDown")
    expect(hist_menu).to_be_visible()
    expect(hist_trigger).to_have_attribute("aria-expanded", "true")
    expect(hist_menu.locator('[role="menuitem"]').first).to_be_focused()
    page.keyboard.press("End")
    expect(hist_menu.locator('[role="menuitem"]').last).to_be_focused()
    page.keyboard.press("Escape")
    expect(hist_menu).not_to_be_visible()
    expect(hist_trigger).to_be_focused()

    # 2. User and assistant message More actions menus
    for trigger_id, menu_id in (
        ("user-msg-menu-trigger-0", "user-msg-menu-0"),
        ("assistant-msg-menu-trigger-1", "assistant-msg-menu-1"),
    ):
        trigger = page.locator(f"#{trigger_id}")
        menu = page.locator(f"#{menu_id}")
        trigger.focus()
        expect(trigger).to_have_attribute("aria-haspopup", "menu")
        page.keyboard.press("Enter")
        expect(menu).to_be_visible()
        expect(trigger).to_have_attribute("aria-expanded", "true")
        items = menu.locator('[role="menuitem"]:visible')
        expect(items.first).to_be_focused()
        page.keyboard.press("ArrowDown")
        expect(items.nth(1)).to_be_focused()
        page.keyboard.press("Escape")
        expect(menu).not_to_be_visible()
        expect(trigger).to_be_focused()

    # 3. Composer Attach menu (menuitem + menuitemcheckbox)
    attach_trigger = page.locator("#chat-attach-trigger")
    attach_menu = page.locator("#chat-attach-menu")
    attach_trigger.focus()
    expect(attach_trigger).to_have_attribute("aria-haspopup", "menu")
    page.keyboard.press("Space")
    expect(attach_menu).to_be_visible()
    expect(attach_trigger).to_have_attribute("aria-expanded", "true")
    expect(attach_menu.locator('[role="menuitem"]:visible').first).to_be_focused()
    web_search = attach_menu.locator('[role="menuitemcheckbox"]')
    expect(web_search).to_have_attribute("aria-checked", "false")
    page.keyboard.press("End")
    expect(web_search).to_be_focused()
    page.keyboard.press("Escape")
    expect(attach_menu).not_to_be_visible()
    expect(attach_trigger).to_be_focused()

    # 4. Composer Model Picker (menuitemradio + aria-checked + focus restore on selection/Escape)
    model_trigger = page.locator("#chat-model-picker-trigger")
    model_menu = page.locator("#chat-model-picker-menu")
    model_trigger.focus()
    expect(model_trigger).to_have_attribute("aria-haspopup", "menu")
    page.keyboard.press("ArrowDown")
    expect(model_menu).to_be_visible()
    radios = model_menu.locator('[role="menuitemradio"]')
    assert radios.count() == 2
    expect(radios.first).to_be_focused()
    expect(radios.nth(0)).to_have_attribute("aria-checked", "true")
    expect(radios.nth(1)).to_have_attribute("aria-checked", "false")
    page.keyboard.press("ArrowDown")
    expect(radios.nth(1)).to_be_focused()
    page.keyboard.press("Enter")
    expect(model_menu).not_to_be_visible()
    expect(model_trigger).to_be_focused()

    # Switch back to model-a so Reasoning popover is visible
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
        app.currentModel = 'model-a';
    }""")

    # 5. Composer Settings popover (role="dialog", native select works, Escape restores focus)
    settings_trigger = page.locator("#chat-settings-popover-trigger")
    settings_popover = page.locator("#chat-settings-popover")
    expect(settings_trigger).to_have_attribute("aria-haspopup", "dialog")
    settings_trigger.click()
    expect(settings_popover).to_be_visible()
    expect(settings_popover).to_have_attribute("role", "dialog")
    expect(settings_trigger).to_have_attribute("aria-expanded", "true")
    edit_profile_btn = settings_popover.get_by_role("button", name="Edit")
    all_settings_btn = settings_popover.get_by_role("button", name="All settings")
    _assert_min_target_size(edit_profile_btn)
    _assert_min_target_size(all_settings_btn)
    try:
        axe_mod = importlib.import_module("axe_playwright_python.sync_playwright")
    except ImportError:
        axe_mod = None
    if axe_mod is not None:
        axe_results = axe_mod.Axe().run(
            page,
            context="#chat-settings-popover",
            options={"runOnly": {"type": "rule", "values": ["target-size"]}},
        )
        assert not axe_results.response.get("violations", [])
    profile_select = settings_popover.locator("#chat-active-profile-select")
    profile_select.focus()
    page.keyboard.press("ArrowDown")
    expect(settings_popover).to_be_visible()
    page.keyboard.press("Escape")
    expect(settings_popover).not_to_be_visible()
    expect(settings_trigger).to_have_attribute("aria-expanded", "false")
    expect(settings_trigger).to_be_focused()

    # 6. Composer Reasoning popover (role="dialog", native range slider arrow keys work, Escape restores focus)
    reasoning_trigger = page.locator("#chat-reasoning-popover-trigger")
    reasoning_popover = page.locator("#chat-reasoning-popover")
    expect(reasoning_trigger).to_have_attribute("aria-haspopup", "dialog")
    reasoning_trigger.click()
    expect(reasoning_popover).to_be_visible()
    expect(reasoning_popover).to_have_attribute("role", "dialog")
    slider = reasoning_popover.locator('input[type="range"]')
    slider.focus()
    before_val = slider.input_value()
    page.keyboard.press("ArrowRight")
    assert slider.input_value() != before_val
    expect(reasoning_popover).to_be_visible()
    page.keyboard.press("Escape")
    expect(reasoning_popover).not_to_be_visible()
    expect(reasoning_trigger).to_have_attribute("aria-expanded", "false")
    expect(reasoning_trigger).to_be_focused()


@pytest.mark.integration
def test_model_manager_row_accessible_names_focus_and_badge_tooltips(keyboard_page):
    page, expect = keyboard_page
    page.locator("#tab-models").click()
    expect(page.locator("#panel-models")).to_be_visible()

    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.modelsTab = 'manager';
        app.models = [{
            id: 'sample-loaded',
            display_name: 'sample-loaded',
            loaded: true,
            is_loading: false,
            virtual: false,
            model_format: 'mlx',
            model_type: 'llm',
            is_helper: true,
            is_hidden: true,
            external_engines: [{ id: 'llama-cpp', label: 'llama.cpp', compatible: true }],
            exposed_profiles: [{ name: 'fast', api_name: 'fast-api', description: 'Fast profile' }],
            settings: {},
        }];
        app.hfModels = [{
            name: 'sample-loaded',
            display_name: 'sample-loaded',
            model_format: 'mlx',
            model_type: 'llm',
            is_helper: true,
            is_hidden: true,
            external_engines: [{ id: 'llama-cpp', label: 'llama.cpp', compatible: true }],
            exposed_profiles: [{ name: 'fast', api_name: 'fast-api', description: 'Fast profile' }],
            settings: {},
        }];
        app.unloadModel = (name) => {
            const target = app.models.find(m => m.id === name);
            if (target) target.loaded = false;
        };
    }""")

    # 1. Loaded-model button exposes unload aria-label, toggles "Unload" on focus,
    # restores "Loaded" on blur, and clears hover state on click.
    loaded_btn = page.locator(
        '#panel-models button[\\@click\\.stop*="unloadModel(model.name)"]'
    ).first
    expect(loaded_btn).to_be_visible()
    expect(loaded_btn).to_have_text("Loaded")
    expect(loaded_btn).to_have_attribute(
        "aria-label", "Loaded — Unload (sample-loaded)"
    )
    loaded_btn.focus()
    expect(loaded_btn).to_be_focused()
    expect(loaded_btn).to_have_text("Unload")
    loaded_btn.blur()
    expect(loaded_btn).to_have_text("Loaded")

    # 2. All four badges open #dashboard-floating-tooltip with aria-describedby on focus
    # and dismiss on Escape without moving focus.
    floating_tip = page.locator("#dashboard-floating-tooltip")
    badge_locators = (
        page.locator("#panel-models span.badge", has_text="llama.cpp").first,
        page.locator("#panel-models span.badge", has_text="helper").first,
        page.locator("#panel-models span.badge", has_text="hidden").first,
        page.locator("#panel-models span.badge", has_text="fast-api").first,
    )
    for badge in badge_locators:
        expect(badge).to_be_visible()
        expect(badge).to_have_attribute("tabindex", "0")
        badge.focus()
        expect(badge).to_be_focused()
        expect(floating_tip).to_be_visible()
        expect(badge).to_have_attribute(
            "aria-describedby", "dashboard-floating-tooltip"
        )
        page.keyboard.press("Escape")
        expect(floating_tip).not_to_be_visible()
        expect(badge).to_be_focused()

    # 3. Clicking the focused loaded-model button resets hover so the unloaded button
    # does not keep stale hover styling.
    loaded_btn.focus()
    expect(loaded_btn).to_have_text("Unload")
    loaded_btn.click()
    load_btn = page.locator(
        '#panel-models button[\\@click\\.stop="loadModel(model.name)"]'
    ).first
    expect(load_btn).to_be_visible()
    expect(load_btn).to_have_class(re.compile(r"\bbg-white\b"))

    # 4. On mobile viewport, the API switch aria-label starts with the visible "API" label
    # in both hidden and listed states.
    page.set_viewport_size({"width": 390, "height": 844})
    mobile_api_btn = page.locator(
        "#panel-models button[role='switch']", has_text="API"
    ).first
    expect(mobile_api_btn).to_be_visible()
    expect(mobile_api_btn).to_have_attribute("aria-checked", "false")
    expect(mobile_api_btn).to_have_attribute(
        "aria-label", re.compile(r"^API: Hidden from /v1/models")
    )

    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.models[0].is_hidden = false;
        app.hfModels[0].is_hidden = false;
    }""")
    expect(mobile_api_btn).to_have_attribute("aria-checked", "true")
    expect(mobile_api_btn).to_have_attribute(
        "aria-label", re.compile(r"^API: Listed in /v1/models")
    )


@pytest.mark.integration
def test_models_manager_retry_preserves_focus_and_live_status(keyboard_page):
    page, expect = keyboard_page

    # 1. Initial loading block lives inside a persistent role="status" live region
    # with aria-hidden="true" on the decorative spinner.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.models = [];
        app.hfModels = [];
        app.managerModelsError = '';
        app.managerModelsLoadState = 'loading';
    }""")
    loading_text = (
        page.locator("#panel-models", has_text="Loading local models...")
        .locator('[role="status"][aria-live="polite"]')
        .filter(has_text="Loading local models...")
        .first
    )
    expect(loading_text).to_be_visible()
    expect(loading_text.locator('[aria-hidden="true"].animate-spin')).to_be_visible()

    # 2. Centered error card: activating Retry with Enter keeps focus on Retry
    # while the request is in flight and if the retry fails with the same error.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.models = [];
        app.hfModels = [];
        app.managerModelsError = 'Server unreachable';
        app.managerModelsLoadState = 'error';
        window.__announcements = [];
        const origAnnounce = window.omlxAnnounce;
        window.omlxAnnounce = (msg, politeness) => {
            window.__announcements.push({ msg, politeness });
            if (typeof origAnnounce === 'function') origAnnounce(msg, politeness);
        };
        window.__nextRetryMode = 'fail';
        app.loadModels = () => new Promise(resolve => {
            window.__resolveModelsLoad = () => {
                if (window.__nextRetryMode === 'fail') {
                    app.hfModels = [];
                    resolve({ ok: false, errorMessage: 'Server unreachable' });
                } else if (window.__nextRetryMode === 'ready') {
                    app.models = [{ id: 'recovered-model', loaded: false, settings: {} }];
                    app.hfModels = [{ name: 'recovered-model', model_format: 'mlx', size_bytes: 1024 }];
                    resolve({ ok: true, data: { models: app.models } });
                } else {
                    app.models = [];
                    app.hfModels = [];
                    resolve({ ok: true, data: { models: [] } });
                }
            };
        });
        app.loadHFModels = async () => ({ ok: true, data: { models: app.hfModels } });
    }""")

    retry_btn = page.locator(
        "#panel-models [role='alert'] button", has_text="Retry"
    ).first
    local_models_card = page.locator("#panel-models [aria-busy]").first
    expect(retry_btn).to_be_visible()
    expect(retry_btn).to_have_attribute("aria-disabled", "false")
    expect(local_models_card).to_have_attribute("aria-busy", "false")

    retry_btn.focus()
    expect(retry_btn).to_be_focused()
    page.keyboard.press("Enter")

    expect(retry_btn).to_be_focused()
    expect(retry_btn).to_have_attribute("aria-disabled", "true")
    expect(local_models_card).to_have_attribute("aria-busy", "true")
    assert page.evaluate("() => document.activeElement !== document.body")

    page.evaluate("() => window.__resolveModelsLoad()")
    expect(retry_btn).to_be_focused()
    expect(retry_btn).to_have_attribute("aria-disabled", "false")
    expect(local_models_card).to_have_attribute("aria-busy", "false")
    announcements = page.evaluate("() => window.__announcements")
    assert any(
        a["politeness"] == "polite" and "Loading local models" in a["msg"]
        for a in announcements
    )
    assert any(
        a["politeness"] == "assertive" and "Server unreachable" in a["msg"]
        for a in announcements
    )

    # 3. Retry with Space recovers with models -> focus moves to search input.
    page.evaluate("() => { window.__nextRetryMode = 'ready'; }")
    page.keyboard.press("Space")
    expect(retry_btn).to_be_focused()
    expect(retry_btn).to_have_attribute("aria-disabled", "true")
    page.evaluate("() => window.__resolveModelsLoad()")
    search_input = page.locator("#models-manager-search")
    expect(search_input).to_be_visible()
    expect(search_input).to_be_focused()

    # 4. Error -> Retry with Enter recovers with zero models -> focus moves to Open Downloader.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.models = [];
        app.hfModels = [];
        app.managerModelsError = 'Temporary outage';
        app.managerModelsLoadState = 'error';
        window.__nextRetryMode = 'empty';
    }""")
    expect(retry_btn).to_be_visible()
    retry_btn.focus()
    page.keyboard.press("Enter")
    expect(retry_btn).to_be_focused()
    expect(retry_btn).to_have_attribute("aria-disabled", "true")
    page.evaluate("() => window.__resolveModelsLoad()")
    open_downloader = page.locator("#models-manager-open-downloader-btn")
    expect(open_downloader).to_be_visible()
    expect(open_downloader).to_be_focused()

def test_mcp_settings_a11y_markup_macro_and_announcements():
    import html

    from jinja2 import Environment, FileSystemLoader

    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals["t"] = lambda k: k
    # Verify ui.disclosure_button supports both static controls and dynamic controls_expr.
    macro_tpl = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{{ ui.disclosure_button('openA', 'openA = !openA', controls='static-panel') }}"
        "{{ ui.disclosure_button('openB', 'openB = !openB', controls_expr=\"window.omlxCommon.domId('p', srv.name)\") }}"
    )
    rendered_macro = html.unescape(macro_tpl.render())
    assert 'aria-controls="static-panel"' in rendered_macro
    assert ":aria-controls=\"window.omlxCommon.domId('p', srv.name)\"" in rendered_macro

    # Verify ui.setting_row emits id on hint paragraph when hint_id is provided.
    row_tpl = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{% call(input_id, label_id) ui.setting_row('lbl', 'hint', input_id='cfg', hint_id='cfg-hint') %}"
        '<input id="{{ input_id }}">'
        "{% endcall %}"
    )
    rendered_row = html.unescape(row_tpl.render(t=lambda k: k))
    assert 'id="cfg-hint"' in rendered_row

    settings_html = (TEMPLATES / "dashboard" / "_settings.html").read_text(
        encoding="utf-8"
    )
    start = settings_html.index('id="settings-mcp"')
    end = settings_html.index('id="settings-usage"', start)
    mcp_section = settings_html[start:end]

    assert "ui.setting_row('settings.mcp.config_path'" in mcp_section
    assert "ui.error_attrs('', 'settings-mcp-env-override'" in mcp_section
    assert mcp_section.count("hint_id='settings-mcp-config-path-hint'") >= 2
    assert 'id="settings-mcp-env-override"' in mcp_section
    assert 'id="settings-mcp-servers-heading"' in mcp_section
    assert 'role="status"' in mcp_section
    assert 'aria-live="polite"' in mcp_section
    assert "<ul " in mcp_section and "<li " in mcp_section
    assert "ui.disclosure_button(" in mcp_section
    assert (
        "controls_expr=\"window.omlxCommon.domId('mcp-server-tools', srv.name)\""
        in mcp_section
    )
    assert ':aria-label="mcpReconnectButtonLabel(srv.name)"' in mcp_section
    assert "ui.status_banner('mcpError', kind='alert'" in mcp_section
    assert "ui.status_banner('srv.error', kind='alert'" in mcp_section
    # Per-server state badges must not declare aria-live directly.
    badge_idx = mcp_section.index("mcpStateLabel(srv.state)")
    badge_snippet = mcp_section[badge_idx - 500 : badge_idx + 100]
    assert "aria-live" not in badge_snippet

    dashboard_js = (ADMIN_DIR / "static/js/dashboard.js").read_text(encoding="utf-8")
    reconnect_idx = dashboard_js.index("async reconnectMcpServer(serverName)")
    refresh_idx = dashboard_js.index("async refreshMcpTools()", reconnect_idx)
    toggle_idx = dashboard_js.index("toggleMcpServerTools(serverName)", refresh_idx)
    assert "this.announceMcpSuccess(" in dashboard_js[reconnect_idx:refresh_idx]
    assert "this.announceMcpSuccess(" in dashboard_js[refresh_idx:toggle_idx]

    en_locale = json.loads((I18N / "en.json").read_text(encoding="utf-8"))
    for key in (
        "settings.mcp.refresh_tools_success",
        "settings.mcp.reconnect_success",
        "settings.mcp.tools_toggle_label",
        "settings.mcp.reconnect_server_label",
        "settings.mcp.reconnecting_server_label",
    ):
        assert en_locale.get(key, "").strip(), f"en.json missing {key}"


@pytest.mark.integration
def test_mcp_settings_accessibility_and_announcements(keyboard_page):
    page, expect = keyboard_page

    def _mcp_payload(tools_count, second_tools):
        return json.dumps(
            {
                "configured": True,
                "env_override": "/etc/omlx/mcp.json",
                "connected_count": 2,
                "total_count": 2,
                "tools_count": tools_count,
                "last_error": None,
                "servers": [
                    {
                        "name": "my.srv",
                        "transport": "stdio",
                        "state": "connected",
                        "tools_count": 2,
                        "tools": [
                            {"name": "search_issues", "description": "Search issues"},
                            {"name": "get_pr", "description": "Fetch PR details"},
                        ],
                        "error": None,
                    },
                    {
                        "name": "my-srv",
                        "transport": "sse",
                        "state": "connected",
                        "tools_count": len(second_tools),
                        "tools": second_tools,
                        "error": None,
                    },
                ],
                "tools": [],
            }
        )

    base_second_tools = [
        {"name": "list_files", "description": "List workspace files"},
    ]
    refreshed_second_tools = [
        *base_second_tools,
        {"name": "read_file", "description": "Read file content"},
    ]

    page.route(
        "**/admin/api/mcp/reconnect",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=_mcp_payload(3, base_second_tools),
        ),
    )
    page.route(
        "**/admin/api/mcp/refresh-tools",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=_mcp_payload(4, refreshed_second_tools),
        ),
    )

    page.evaluate("""() => {
        window.__mcpAnnounceLog = [];
        const origAnnounce = window.omlxAnnounce;
        window.omlxAnnounce = function(msg, opts) {
            window.__mcpAnnounceLog.push({ msg, opts });
            return origAnnounce ? origAnnounce.call(this, msg, opts) : undefined;
        };
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.mainTab = 'settings';
        app.activeTab = 'global';
        app.globalSettingsLoaded = true;
        app.mcpStatus = {
            configured: true,
            config_path: '/tmp/mcp.json',
            active_config_path: '/tmp/mcp.json',
            env_override: null,
            expose_tools: true,
            connected_count: 1,
            total_count: 2,
            tools_count: 3,
            last_error: null,
            servers: [
                {
                    name: 'my.srv',
                    transport: 'stdio',
                    state: 'connected',
                    tools_count: 2,
                    tools: [
                        { name: 'search_issues', description: 'Search issues' },
                        { name: 'get_pr', description: 'Fetch PR details' },
                    ],
                    error: null,
                },
                {
                    name: 'my-srv',
                    transport: 'sse',
                    state: 'disconnected',
                    tools_count: 1,
                    tools: [
                        { name: 'list_files', description: 'List workspace files' },
                    ],
                    error: null,
                },
            ],
            tools: [],
        };
    }""")

    mcp_card = page.locator("#settings-mcp")
    expect(mcp_card).to_be_visible()

    # 1. Config path aria-describedby links hint and conditional env_override notice.
    config_input = mcp_card.locator("#settings-mcp-config-path")
    expect(config_input).to_have_attribute(
        "aria-describedby", "settings-mcp-config-path-hint"
    )
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.mcpStatus.env_override = '/etc/omlx/mcp.json';
    }""")
    expect(mcp_card.locator("#settings-mcp-env-override")).to_be_visible()
    expect(config_input).to_have_attribute(
        "aria-describedby",
        "settings-mcp-config-path-hint settings-mcp-env-override",
    )

    # 2. servers_summary sits in a persistent role="status" polite live region.
    summary = mcp_card.locator("#settings-mcp-servers-heading")
    expect(summary).to_have_attribute("role", "status")
    expect(summary).to_have_attribute("aria-live", "polite")
    expect(summary).to_have_text("Connected Servers · 1 of 2")

    # 3. Semantic ul/li server list with collision-free panel IDs and disclosure controls.
    server_list = mcp_card.locator('ul[aria-labelledby="settings-mcp-servers-heading"]')
    expect(server_list).to_be_visible()
    server_items = server_list.locator("> li")
    expect(server_items).to_have_count(2)

    toggle_dot = server_items.nth(0).locator("button[aria-expanded]")
    toggle_dash = server_items.nth(1).locator("button[aria-expanded]")
    expect(toggle_dot).to_have_attribute("aria-expanded", "false")
    expect(toggle_dot).to_have_attribute("aria-label", "2 tools for my.srv")
    expect(toggle_dash).to_have_attribute("aria-label", "1 tools for my-srv")

    panel_id_dot = toggle_dot.get_attribute("aria-controls")
    panel_id_dash = toggle_dash.get_attribute("aria-controls")
    assert panel_id_dot and panel_id_dash
    assert panel_id_dot != panel_id_dash

    # Expand first server tools panel and verify semantic nested ul/li tool list.
    toggle_dot.click()
    expect(toggle_dot).to_have_attribute("aria-expanded", "true")
    panel_dot = mcp_card.locator(f"#{panel_id_dot}")
    expect(panel_dot).to_be_visible()
    expect(panel_dot.locator("ul > li")).to_have_count(2)

    # 4. Reconnect buttons expose server name in both idle and reconnecting states.
    reconnect_dot = server_items.nth(0).locator(
        'button[\\@click="reconnectMcpServer(srv.name)"]'
    )
    reconnect_dash = server_items.nth(1).locator(
        'button[\\@click="reconnectMcpServer(srv.name)"]'
    )
    expect(reconnect_dot).to_have_attribute("aria-label", "Reconnect my.srv")
    expect(reconnect_dash).to_have_attribute("aria-label", "Reconnect my-srv")

    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.mcpReconnecting = { 'my-srv': true };
    }""")
    expect(reconnect_dash).to_have_attribute("aria-label", "Reconnecting my-srv…")
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.mcpReconnecting = {};
    }""")

    # 5. Reconnect and Refresh Tools announce completion once via polite live region.
    live_polite = page.locator("#omlx-sr-polite")
    reconnect_dash.click()
    expect(summary).to_have_text("Connected Servers · 2 of 2")
    expect(live_polite).to_have_text("Reconnected my-srv (Connected).")
    expect(page.locator("#omlx-toast-stack [data-omlx-toast='success']")).to_have_count(
        1
    )
    # No extra direct window.omlxAnnounce call on top of omlxToast's built-in announcement.
    assert page.evaluate("() => window.__mcpAnnounceLog.length") == 0

    refresh_btn = mcp_card.locator('button[\\@click="refreshMcpTools()"]')
    refresh_btn.click()
    expect(toggle_dash).to_have_attribute("aria-label", "2 tools for my-srv")
    expect(live_polite).to_have_text("MCP tools refreshed (4 tools).")
    expect(page.locator("#omlx-toast-stack [data-omlx-toast='success']")).to_have_count(
        2
    )
    assert page.evaluate("() => window.__mcpAnnounceLog.length") == 0

def test_logs_viewer_uses_shared_ui_primitives_and_localized_labels():
    template_src = (TEMPLATES / "dashboard" / "_logs.html").read_text(encoding="utf-8")
    assert "ui.scrollable_region(" in template_src
    assert "ui.disclosure_button(" in template_src
    assert "ui.status_banner(" in template_src
    assert 'id="logs-detail-panel"' in template_src
    assert (
        "controls='logs-detail-panel'" in template_src
        or 'controls="logs-detail-panel"' in template_src
    )
    assert "clearLogSearch()" in template_src
    assert "@keydown.escape" in template_src

    required_keys = (
        "logs.detail.title",
        "logs.detail.close",
        "logs.detail.body_label",
        "logs.detail.occurrences_label",
        "logs.clear_search",
        "logs.showing_lines",
        "logs.showing_lines_filtered",
        "logs.empty_filtered",
        "logs.empty_file",
    )
    for locale_path in sorted(I18N.glob("*.json")):
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        for key in required_keys:
            if locale_path.name == "en.json" or key in (
                "logs.detail.body_label",
                "logs.detail.occurrences_label",
            ):
                assert data.get(key, "").strip(), f"{locale_path.name} missing {key}"

    rendered = _render_template("dashboard.html")
    assert 'id="logs-detail-panel"' in rendered
    assert 'aria-controls="logs-detail-panel"' in rendered
    assert 'class="log-detail__body"' in rendered
    assert 'class="log-occurrences__list"' in rendered
    assert 'role="region"' in rendered
    assert 'tabindex="0"' in rendered


@pytest.mark.integration
def test_logs_viewer_keyboard_focus_scroll_and_live_announcements(keyboard_page):
    page, expect = keyboard_page

    # Capture omlxAnnounce calls on the live page
    page.evaluate("""() => {
        window.__omlxAnnouncements = [];
        const origAnnounce = window.omlxAnnounce;
        window.omlxAnnounce = function(message, options) {
            window.__omlxAnnouncements.push({ message, options });
            if (typeof origAnnounce === 'function') {
                return origAnnounce(message, options);
            }
        };
    }""")

    # Switch to Logs tab and populate multiline + repeated log rows without server polling
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.stopLogRefresh();
        app.mainTab = 'logs';
        app.logView = 'table';
        const lines = [];
        for (let i = 0; i < 12; i++) {
            lines.push(`2026-10-08 10:00:${String(i).padStart(2, '0')},000 - omlx.server - WARNING - [-] - repeated warning entry`);
        }
        lines.push('2026-10-08 10:01:00,000 - omlx.worker - ERROR - [-] - multiline failure header');
        for (let i = 1; i <= 30; i++) {
            lines.push(`  Traceback line ${i}: stack frame detail for overflow scroll testing`);
        }
        for (let i = 0; i < 40; i++) {
            lines.push(`2026-10-08 10:02:${String(i).padStart(2, '0')},000 - omlx.server - INFO - [-] - info line ${i}`);
        }
        const raw = lines.join('\\n') + '\\n';
        app.logContent = raw;
        app.logTotalLines = lines.length;
        app.ingestLogText(raw, lines.length);
    }""")

    expect(page.locator("#panel-logs")).to_be_visible()
    # Background ingest must not trigger announcements
    assert page.evaluate("() => window.__omlxAnnouncements.length") == 0

    # 1. Open repeated WARNING row via Enter; verify aria-expanded, aria-controls, and focus move
    warning_trigger = page.locator("#panel-logs .log-row__trigger").first
    expect(warning_trigger).to_be_visible()
    expect(warning_trigger).to_have_attribute("aria-controls", "logs-detail-panel")
    expect(warning_trigger).to_have_attribute("aria-expanded", "false")
    warning_trigger.focus()
    page.keyboard.press("Enter")

    detail_panel = page.locator("#logs-detail-panel")
    expect(detail_panel).to_be_visible()
    expect(warning_trigger).to_have_attribute("aria-expanded", "true")
    assert page.evaluate(
        "() => document.getElementById('logs-detail-panel').contains(document.activeElement)"
    )

    # 2. Verify scrollable regions expose tabindex="0", role="region", non-empty aria-label,
    #    and .log-occurrences__list scrolls with keyboard ArrowDown
    body_region = detail_panel.locator(".log-detail__body")
    occ_region = detail_panel.locator(".log-occurrences__list")
    expect(body_region).to_have_attribute("tabindex", "0")
    expect(body_region).to_have_attribute("role", "region")
    expect(body_region).to_have_attribute("aria-label", re.compile(r".+"))
    expect(occ_region).to_have_attribute("tabindex", "0")
    expect(occ_region).to_have_attribute("role", "region")
    expect(occ_region).to_have_attribute("aria-label", re.compile(r".+"))

    # Make occurrences overflow and scroll via keyboard
    page.evaluate("""() => {
        const el = document.querySelector('#logs-detail-panel .log-occurrences__list');
        el.style.maxHeight = '60px';
        el.scrollTop = 0;
    }""")
    occ_region.focus()
    expect(occ_region).to_be_focused()
    page.keyboard.press("ArrowDown")
    page.keyboard.press("ArrowDown")
    page.wait_for_function(
        "() => document.querySelector('#logs-detail-panel .log-occurrences__list').scrollTop > 0"
    )

    # 3. Press Escape inside #logs-detail-panel -> closes panel and restores focus to opener
    page.keyboard.press("Escape")
    expect(detail_panel).not_to_be_visible()
    expect(warning_trigger).to_have_attribute("aria-expanded", "false")
    expect(warning_trigger).to_be_focused()

    # 4. Open multiline ERROR row via Space -> verify .log-detail__body scrolls with keyboard
    error_trigger = page.locator("#panel-logs .log-row__trigger").nth(1)
    error_trigger.focus()
    page.keyboard.press("Space")
    expect(detail_panel).to_be_visible()
    assert page.evaluate(
        "() => document.getElementById('logs-detail-panel').contains(document.activeElement)"
    )
    page.evaluate("""() => {
        const el = document.querySelector('#logs-detail-panel .log-detail__body');
        el.style.maxHeight = '120px';
        el.scrollTop = 0;
    }""")
    body_region.focus()
    expect(body_region).to_be_focused()
    page.keyboard.press("PageDown")
    page.wait_for_function(
        "() => document.querySelector('#logs-detail-panel .log-detail__body').scrollTop > 0"
    )

    # 5. Simulate virtualized opener removal while panel is open, then click Close ->
    #    focus restores to fallback (.log-viewport or #logs-search-input), never document.body
    page.evaluate("""() => {
        const vp = document.querySelector('#panel-logs .log-viewport');
        vp.scrollTop = vp.scrollHeight;
        vp.dispatchEvent(new Event('scroll'));
    }""")
    detail_panel.locator("button", has_text="Close").click()
    expect(detail_panel).not_to_be_visible()
    active_info = page.evaluate("""() => ({
        tag: document.activeElement?.tagName,
        id: document.activeElement?.id || '',
        cls: document.activeElement?.className || '',
    })""")
    assert active_info["tag"] != "BODY"
    assert (
        "log-viewport" in active_info["cls"] or active_info["id"] == "logs-search-input"
    )

    # 6. Search input -> debounced polite announcement, Clear button keeps focus on #logs-search-input,
    #    Escape clears and keeps focus on #logs-search-input, level filter announces immediately
    search_input = page.locator("#logs-search-input")
    search_input.focus()
    search_input.fill("multiline failure")
    page.wait_for_timeout(400)
    announcements = page.evaluate("() => window.__omlxAnnouncements")
    assert len(announcements) >= 1
    assert announcements[-1]["options"] == "polite"
    assert "filtered" in announcements[-1]["message"].lower()

    # Click Clear search button -> clears search, announces, restores focus to #logs-search-input
    clear_btn = page.locator('#panel-logs button[aria-label="Clear search"]')
    expect(clear_btn).to_be_visible()
    clear_btn.click()
    expect(search_input).to_have_value("")
    expect(search_input).to_be_focused()

    # Type a non-matching query -> empty status banner visible, then press Escape to clear
    search_input.fill("zzz_no_match_xyz")
    page.wait_for_timeout(400)
    empty_status = page.locator("#panel-logs .log-empty")
    expect(empty_status).to_be_visible()
    expect(
        page.locator('#panel-logs [role="status"]:has(.log-empty)')
    ).to_have_attribute("aria-live", "polite")
    page.keyboard.press("Escape")
    expect(search_input).to_have_value("")
    expect(search_input).to_be_focused()

    # Level filter change -> immediate polite announcement
    count_before_level = page.evaluate("() => window.__omlxAnnouncements.length")
    page.locator('#panel-logs [role="group"] button', has_text="ERROR").click()
    count_after_level = page.evaluate("() => window.__omlxAnnouncements.length")
    assert count_after_level == count_before_level + 1
    last_ann = page.evaluate("() => window.__omlxAnnouncements.at(-1)")
    assert last_ann["options"] == "polite"


def test_data_table_macro_requires_accessible_name_and_sort_th_emits_scope():
    from jinja2 import Environment, FileSystemLoader, UndefinedError

    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)

    with pytest.raises(UndefinedError, match="missing_name_on_data_table"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{% call ui.data_table(cls='w-full') %}<tbody></tbody>{% endcall %}"
        ).render()

    with pytest.raises(UndefinedError, match="missing_name_on_data_table"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{% call ui.data_table(caption='   ') %}<tbody></tbody>{% endcall %}"
        ).render()

    sr_caption_html = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{% call ui.data_table(caption='Metrics', cls='w-full') %}<tbody></tbody>{% endcall %}"
    ).render()
    assert '<table class="w-full">' in sr_caption_html
    assert '<caption class="sr-only">Metrics</caption>' in sr_caption_html

    visible_caption_html = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{% call ui.data_table(caption='Metrics', visible_caption=True, caption_cls='text-sm') %}<tbody></tbody>{% endcall %}"
    ).render()
    assert '<caption class="text-sm">Metrics</caption>' in visible_caption_html

    labelledby_html = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{% call ui.data_table(aria_labelledby='tbl-heading') %}<tbody></tbody>{% endcall %}"
    ).render()
    assert 'aria-labelledby="tbl-heading"' in labelledby_html
    assert "<caption" not in labelledby_html

    sort_th_html = env.from_string(
        '{% import "components/ui.html" as ui %}' "{{ ui.sort_th('name', 'Name') }}"
    ).render()
    assert '<th scope="col"' in sort_th_html


def test_rendered_dashboard_tables_have_names_column_scopes_and_row_headers():
    from html.parser import HTMLParser

    rendered = _render_template("dashboard.html")

    class _TableParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids = set()
            self.tables = []
            self._table = None
            self._section = None
            self._in_caption = False
            self._caption_text = []
            self._caption_attrs = {}
            self._in_th = False
            self._th_text = []
            self._th_attrs = {}

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            if "id" in attr_map:
                self.ids.add(attr_map["id"])
            if tag == "table":
                self._table = {
                    "attrs": attr_map,
                    "caption": None,
                    "thead_ths": [],
                    "tbody_ths": [],
                }
                self.tables.append(self._table)
            elif self._table is not None:
                if tag in ("thead", "tbody"):
                    self._section = tag
                elif tag == "caption":
                    self._in_caption = True
                    self._caption_text = []
                    self._caption_attrs = attr_map
                elif tag == "th":
                    self._in_th = True
                    self._th_text = []
                    self._th_attrs = attr_map

        def handle_data(self, data):
            if self._in_caption:
                self._caption_text.append(data)
            if self._in_th:
                self._th_text.append(data)

        def handle_endtag(self, tag):
            if self._table is None:
                return
            if tag == "caption" and self._in_caption:
                self._table["caption"] = {
                    "text": "".join(self._caption_text).strip(),
                    "attrs": self._caption_attrs,
                }
                self._in_caption = False
            elif tag == "th" and self._in_th:
                entry = {
                    "text": "".join(self._th_text).strip(),
                    "attrs": self._th_attrs,
                }
                if self._section == "thead":
                    self._table["thead_ths"].append(entry)
                elif self._section == "tbody":
                    self._table["tbody_ths"].append(entry)
                self._in_th = False
            elif tag in ("thead", "tbody"):
                self._section = None
            elif tag == "table":
                self._table = None

    parser = _TableParser()
    parser.feed(rendered)

    assert (
        len(parser.tables) == 10
    ), f"Expected 10 rendered dashboard tables, got {len(parser.tables)}"

    for idx, table in enumerate(parser.tables):
        attrs = table["attrs"]
        caption = table["caption"]
        has_caption = caption is not None and bool(
            caption["text"] or caption["attrs"].get("x-text", "").strip()
        )
        has_aria_label = bool(
            attrs.get("aria-label", "").strip() or attrs.get(":aria-label", "").strip()
        )
        labelledby = attrs.get("aria-labelledby", "").strip()
        has_labelledby = bool(labelledby and labelledby in parser.ids)
        assert (
            has_caption or has_aria_label or has_labelledby
        ), f"Table #{idx} missing accessible name: {table}"

        assert table["thead_ths"], f"Table #{idx} has no <thead> <th> headers"
        for th in table["thead_ths"]:
            assert (
                th["attrs"].get("scope") == "col"
            ), f"Table #{idx} <thead> <th> missing scope='col': {th}"
            assert th["text"], f"Table #{idx} <thead> <th> has empty text: {th}"

        assert table["tbody_ths"], f"Table #{idx} has no <th scope='row'> in <tbody>"
        for th in table["tbody_ths"]:
            assert (
                th["attrs"].get("scope") == "row"
            ), f"Table #{idx} <tbody> <th> missing scope='row': {th}"
            cls_tokens = th["attrs"].get("class", "").split()
            assert (
                "text-left" in cls_tokens
            ), f"Table #{idx} <th scope='row'> missing text-left class: {th}"


def test_data_table_i18n_keys_exist_in_all_12_locales():
    required = (
        "models.table.actions",
        "acc_bench.results.category_breakdown",
    )
    locale_files = sorted(I18N.glob("*.json"))
    assert len(locale_files) == 12
    for locale_path in locale_files:
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        for key in required:
            assert data.get(key, "").strip(), f"{locale_path.name} missing {key}"

@pytest.mark.integration
def test_live_updates_pause_controller_stops_polling_and_persists_across_reloads():
    from playwright.sync_api import expect, sync_playwright

    dashboard_html = _render_template("dashboard.html")
    requests_log: list[str] = []

    def route_request(route):
        path = urlparse(route.request.url).path
        if path.startswith("/admin/static/"):
            asset = ADMIN_DIR / "static" / path.removeprefix("/admin/static/")
            route.fulfill(
                body=asset.read_bytes(),
                content_type=mimetypes.guess_type(asset)[0]
                or "application/octet-stream",
            )
            return
        if (
            path.startswith("/admin/api/")
            or path.startswith("/api/cluster/")
            or path.startswith("/v1/")
        ):
            requests_log.append(path)
            if path == "/admin/api/global-settings":
                route.fulfill(
                    json={
                        "server": {
                            "distributed_inference_active": True,
                        }
                    }
                )
            elif path == "/admin/api/usage":
                route.fulfill(
                    json={
                        "enabled": True,
                        "available": True,
                        "dropped_requests": 0,
                        "models": [],
                        "totals": {
                            "requests": 0,
                            "total_tokens": 0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "cached_tokens": 0,
                        },
                        "heatmap": [],
                    }
                )
            elif path == "/api/cluster/devices":
                route.fulfill(json={"devices": []})
            elif path == "/admin/api/cluster/deployments":
                route.fulfill(json={"deployments": []})
            elif path == "/admin/api/cluster/runtime":
                route.fulfill(json={"state": "idle"})
            elif path.endswith("/parsers"):
                route.fulfill(json=[])
            else:
                route.fulfill(json={})
            return
        route.fulfill(body=dashboard_html, content_type="text/html")

    with sync_playwright() as p:
        browser = launch_chromium(p)
        try:
            with traced_page(browser, viewport={"width": 1280, "height": 900}) as page:
                page.route("http://omlx.test/**", route_request)
                page.goto(
                    "http://omlx.test/admin/dashboard?tab=status",
                    wait_until="domcontentloaded",
                )
                page.wait_for_timeout(800)

                status_toggle = page.locator("#status-live-updates-toggle")
                status_refresh = page.locator("#status-live-updates-refresh")
                expect(status_toggle).to_be_visible()
                expect(status_toggle).not_to_have_attribute(
                    "aria-label", re.compile(".*")
                )
                expect(status_toggle).not_to_have_attribute(
                    "aria-pressed", re.compile(".*")
                )
                expect(status_toggle).to_have_accessible_name("Pause updates")
                expect(status_toggle).to_have_text("Pause updates", use_inner_text=True)
                expect(status_refresh).not_to_be_visible()

                # Keyboard focus and activate pause on Status tab via Enter
                status_toggle.focus()
                expect(status_toggle).to_be_focused()
                page.keyboard.press("Enter")
                expect(status_toggle).to_have_accessible_name("Resume updates")
                expect(status_toggle).to_have_text(
                    "Resume updates", use_inner_text=True
                )
                expect(status_toggle).not_to_have_attribute(
                    "aria-pressed", re.compile(".*")
                )
                expect(status_refresh).to_be_visible()
                expect(page.locator("#omlx-sr-polite")).to_have_text(
                    "Live updates paused."
                )

                # Wait > 1.2s while paused: zero background stats or usage requests
                page.wait_for_timeout(200)
                count_after_pause = len(requests_log)
                page.wait_for_timeout(1200)
                background_paths = [
                    p
                    for p in requests_log[count_after_pause:]
                    if p in ("/admin/api/stats", "/admin/api/usage")
                ]
                assert (
                    background_paths == []
                ), f"Unexpected background requests while paused: {background_paths}"

                # Manual refresh fetches stats and usage once without restarting timers
                before_refresh = len(requests_log)
                status_refresh.click()
                page.wait_for_timeout(300)
                refreshed_paths = requests_log[before_refresh:]
                assert "/admin/api/stats" in refreshed_paths
                assert "/admin/api/usage" in refreshed_paths
                expect(page.locator("#omlx-sr-polite")).to_have_text(
                    "Telemetry refreshed."
                )

                after_refresh = len(requests_log)
                page.wait_for_timeout(1100)
                assert [
                    p
                    for p in requests_log[after_refresh:]
                    if p in ("/admin/api/stats", "/admin/api/usage")
                ] == []

                # Switch to Cluster tab: pause state is shared and 1s tick polling stays paused
                page.locator("#tab-cluster").click()
                page.wait_for_timeout(300)
                cluster_toggle = page.locator("#cluster-live-updates-toggle")
                cluster_refresh = page.locator("#cluster-live-updates-refresh")
                expect(cluster_toggle).to_be_visible()
                expect(cluster_toggle).not_to_have_attribute(
                    "aria-label", re.compile(".*")
                )
                expect(cluster_toggle).not_to_have_attribute(
                    "aria-pressed", re.compile(".*")
                )
                expect(cluster_toggle).to_have_accessible_name("Resume updates")
                expect(cluster_toggle).to_have_text(
                    "Resume updates", use_inner_text=True
                )
                expect(cluster_refresh).to_be_visible()

                after_cluster_open = len(requests_log)
                page.wait_for_timeout(1400)
                cluster_bg = [
                    p
                    for p in requests_log[after_cluster_open:]
                    if p in ("/api/cluster/devices", "/admin/api/cluster/runtime")
                ]
                assert (
                    cluster_bg == []
                ), f"Unexpected cluster polling while paused: {cluster_bg}"

                # Cluster manual refresh fetches one snapshot without restarting 1s timer
                before_cluster_refresh = len(requests_log)
                cluster_refresh.click()
                page.wait_for_timeout(300)
                cluster_refreshed = requests_log[before_cluster_refresh:]
                assert "/api/cluster/devices" in cluster_refreshed
                assert "/admin/api/cluster/runtime" in cluster_refreshed

                # Reload preserves paused state from localStorage and does not start polling
                page.reload(wait_until="domcontentloaded")
                page.wait_for_timeout(600)
                cluster_toggle = page.locator("#cluster-live-updates-toggle")
                expect(cluster_toggle).to_have_accessible_name("Resume updates")
                expect(cluster_toggle).to_have_text(
                    "Resume updates", use_inner_text=True
                )
                after_reload = len(requests_log)
                page.wait_for_timeout(1400)
                assert [
                    p
                    for p in requests_log[after_reload:]
                    if p in ("/api/cluster/devices", "/admin/api/cluster/runtime")
                ] == []

                # Resume via Space restores polling and announces politely
                cluster_toggle.focus()
                expect(cluster_toggle).to_be_focused()
                page.keyboard.press("Space")
                expect(cluster_toggle).to_have_accessible_name("Pause updates")
                expect(cluster_toggle).to_have_text(
                    "Pause updates", use_inner_text=True
                )
                expect(cluster_toggle).not_to_have_attribute(
                    "aria-pressed", re.compile(".*")
                )
                expect(page.locator("#omlx-sr-polite")).to_have_text(
                    "Live updates resumed."
                )
                before_resume_poll = len(requests_log)
                page.wait_for_timeout(1300)
                assert "/api/cluster/devices" in requests_log[before_resume_poll:]

                # Verify axe-core reports zero label-content-name-mismatch violations in light and dark themes
                try:
                    axe_mod = importlib.import_module(
                        "axe_playwright_python.sync_playwright"
                    )
                except ImportError:
                    axe_mod = None
                if axe_mod is not None:
                    page.locator("#tab-status").click()
                    page.wait_for_timeout(200)
                    for theme in ("light", "dark"):
                        page.evaluate(
                            "(t) => document.documentElement.setAttribute('data-theme', t)",
                            theme,
                        )
                        axe_results = axe_mod.Axe().run(
                            page,
                            options={
                                "runOnly": {
                                    "type": "rule",
                                    "values": ["label-content-name-mismatch"],
                                }
                            },
                        )
                        assert not axe_results.response.get(
                            "violations", []
                        ), f"label-content-name-mismatch violations in {theme}: {axe_results.response.get('violations')}"
        finally:
            browser.close()


def test_chat_api_key_modal_and_recovery_banner_focus_recovery():
    """WCAG 2.2 SC 2.4.3: Chat API key verification and banner dismissal never drop focus to body."""
    playwright = pytest.importorskip("playwright.sync_api")
    expect = playwright.expect

    chat_html = _render_template(
        "chat.html",
        api_key="",
        api_key_configured=True,
        keyless_allowed=False,
    )
    models_mode = {"status": 401}

    def route_chat(route):
        path = urlparse(route.request.url).path
        if path == "/v1/models":
            if models_mode["status"] == 401:
                route.fulfill(
                    status=401,
                    json={"error": {"message": "Invalid API key"}},
                )
            else:
                route.fulfill(
                    status=200,
                    json={"data": [{"id": "Qwen3-32B-4bit", "owned_by": "local"}]},
                )
        elif path in ("/v1/models/status", "/admin/api/models"):
            route.fulfill(
                status=200,
                json={"models": [{"id": "Qwen3-32B-4bit", "model_type": "llm"}]},
            )
        elif path == "/admin/api/chats":
            route.fulfill(status=200, json={"chats": []})
        elif path == "/health":
            route.fulfill(status=200, json={"status": "ok"})
        else:
            _route_static_and_html(chat_html)(route)

    with playwright.sync_playwright() as driver:
        browser = launch_chromium(driver)
        try:
            with traced_page(browser, viewport={"width": 1280, "height": 800}) as page:
                page.set_default_timeout(5000)
                errors: list[str] = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.route("**/*", route_chat)
                page.goto("http://omlx.test/admin/chat", wait_until="domcontentloaded")
                page.wait_for_function(
                    "() => !!document.querySelector('[x-data=\"chatApp()\"]')"
                )

                dialog = page.locator('dialog[aria-labelledby="api-key-modal-title"]')
                chat_key = page.locator("#chat_api_key")
                chat_error = page.locator("#chat_api_key_error")
                continue_btn = dialog.locator("button", has_text="Continue")
                expect(dialog).to_be_visible()
                expect(chat_key).to_be_focused()

                # 1. Submitting an invalid key via Enter keeps focus inside the modal during
                # verification (readonly + aria-disabled) and leaves focus on #chat_api_key.
                chat_key.fill("bad-key-1")
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    const origLoad = app.loadModels.bind(app);
                    window._inFlightActiveTag = null;
                    window._inFlightReadonly = null;
                    window._inFlightAriaDisabled = null;
                    app.loadModels = async (opts) => {
                        await new Promise(r => setTimeout(r, 40));
                        const dlg = document.querySelector('dialog[aria-labelledby="api-key-modal-title"]');
                        window._inFlightInModal = dlg.contains(document.activeElement);
                        window._inFlightActiveId = document.activeElement?.id || document.activeElement?.tagName;
                        window._inFlightReadonly = document.getElementById('chat_api_key')?.readOnly;
                        window._inFlightAriaDisabled = dlg.querySelector('button')?.getAttribute('aria-disabled');
                        return origLoad(opts);
                    };
                }""")
                page.keyboard.press("Enter")
                expect(chat_error).to_be_visible()
                assert page.evaluate("() => window._inFlightInModal") is True
                assert page.evaluate("() => window._inFlightReadonly") is True
                assert page.evaluate("() => window._inFlightAriaDisabled") == "true"
                expect(chat_key).to_be_focused()
                expect(chat_key).to_have_attribute("aria-invalid", "true")
                expect(chat_key).to_have_attribute(
                    "aria-describedby", "chat_api_key_error"
                )

                # 2. Activating Continue with Space on a failing key keeps focus inside modal
                # while verifying and returns focus to #chat_api_key once verification fails.
                continue_btn.focus()
                expect(continue_btn).to_be_focused()
                page.keyboard.press("Space")
                expect(chat_error).to_be_visible()
                assert page.evaluate("() => window._inFlightInModal") is True
                expect(chat_key).to_be_focused()

                # 3. Submitting a valid API key closes the modal and moves focus to messageInput.
                models_mode["status"] = 200
                chat_key.fill("valid-key")
                page.keyboard.press("Enter")
                expect(dialog).not_to_be_visible()
                message_input = page.locator('textarea[x-ref="messageInput"]')
                expect(message_input).to_be_enabled()
                expect(message_input).to_be_focused()

                # 4. Dismissing modelsRefreshError via Enter moves focus to #chat-model-picker-trigger.
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.modelsRefreshError = 'Refresh failed';
                }""")
                refresh_banner = page.locator("text=Refresh failed").locator(
                    "xpath=ancestor::div[@x-show][1]"
                )
                expect(refresh_banner).to_be_visible()
                refresh_dismiss = refresh_banner.locator('button[aria-label="Dismiss"]')
                refresh_dismiss.focus()
                expect(refresh_dismiss).to_be_focused()
                page.keyboard.press("Enter")
                expect(refresh_banner).not_to_be_visible()
                expect(page.locator("#chat-model-picker-trigger")).to_be_focused()

                # 5. Dismissing modelSwitchError via Space moves focus to #chat-model-picker-trigger,
                # and falls back to messageInput when earlier triggers are disabled.
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.modelSwitchError = 'Model settings failed';
                }""")
                switch_banner = page.locator("text=Model settings failed").locator(
                    "xpath=ancestor::div[@x-show][1]"
                )
                expect(switch_banner).to_be_visible()
                switch_dismiss = switch_banner.locator('button[aria-label="Dismiss"]')
                switch_dismiss.focus()
                page.keyboard.press("Space")
                expect(switch_banner).not_to_be_visible()
                expect(page.locator("#chat-model-picker-trigger")).to_be_focused()

                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    document.getElementById('chat-model-picker-trigger').disabled = true;
                    document.getElementById('chat-attach-trigger').disabled = true;
                    app.modelSwitchError = 'Model settings failed again';
                }""")
                expect(switch_banner).to_be_visible()
                switch_dismiss.focus()
                page.keyboard.press("Enter")
                expect(switch_banner).not_to_be_visible()
                expect(message_input).to_be_focused()

                assert not errors
        finally:
            browser.close()


@pytest.mark.integration
def test_model_settings_modal_disclosure_keyboard_traversal(keyboard_page):
    page, expect = keyboard_page

    # Enable Qwen ANE backend so Experimental tab renders ANE Tuning Overrides disclosure.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.models = [{
            id: 'sample-model',
            ane_prefill_backend: 'qwen',
            settings: {},
        }];
    }""")

    page.locator('button[\\@click="openModelSettingsFromManager(model.name)"]').click()
    model = page.get_by_role("dialog", name="sample-model", exact=True)
    expect(model).to_be_visible()

    # 1. Performance tab: GPU Power Limit guide <details><summary> traversal.
    model.locator("#ms-tab-performance").click()
    perf_panel = model.locator("#ms-panel-performance")
    expect(perf_panel).to_be_visible()

    gpu_details = perf_panel.locator("details").first
    gpu_summary = gpu_details.locator("summary").first
    expect(gpu_summary).to_be_visible()

    gpu_summary.focus()
    expect(gpu_summary).to_be_focused()
    assert gpu_details.evaluate("el => !el.open")

    # Pressing Tab on the summary advances to the next visible control in DOM order
    # rather than snapping back to the first modal button.
    expected_next = model.evaluate("""(dialog) => {
        const controls = window.getTabbableControls(dialog);
        const idx = controls.indexOf(document.activeElement);
        return {
            idx,
            nextTag: idx >= 0 && idx + 1 < controls.length ? controls[idx + 1].tagName : null,
        };
    }""")
    assert expected_next["idx"] > 0
    assert expected_next["nextTag"] is not None

    page.keyboard.press("Tab")
    after_tab = model.evaluate("""(dialog) => {
        const controls = window.getTabbableControls(dialog);
        const summary = dialog.querySelector('#ms-panel-performance details > summary');
        const summaryIdx = controls.indexOf(summary);
        return {
            activeIdx: controls.indexOf(document.activeElement),
            expectedIdx: summaryIdx + 1,
        };
    }""")
    assert after_tab["activeIdx"] == after_tab["expectedIdx"]

    page.keyboard.press("Shift+Tab")
    expect(gpu_summary).to_be_focused()

    # Pressing Enter expands the disclosure without losing focus on <summary>.
    page.keyboard.press("Enter")
    assert gpu_details.evaluate("el => el.open")
    expect(gpu_summary).to_be_focused()

    # 2. Experimental tab: ANE Tuning Overrides <details><summary> + 6 conditional checkboxes.
    model.locator("#ms-tab-experimental").click()
    exp_panel = model.locator("#ms-panel-experimental")
    expect(exp_panel).to_be_visible()

    ane_details = exp_panel.locator("details").first
    ane_summary = ane_details.locator("summary").first
    expect(ane_summary).to_be_visible()
    assert ane_details.evaluate("el => !el.open")

    # Collapsed disclosure excludes all descendant checkboxes from getTabbableControls.
    collapsed_cb_count = model.evaluate("""(dialog) => {
        const details = dialog.querySelector('#ms-panel-experimental details');
        const controls = window.getTabbableControls(dialog);
        return controls.filter(el => el !== details.querySelector('summary') && details.contains(el)).length;
    }""")
    assert collapsed_cb_count == 0

    # Set allowCpu=false so dependent checkboxes are disabled, then expand via Space.
    page.evaluate("""() => {
        const app = Alpine.$data(document.querySelector('[x-data="dashboard()"]'));
        app.aneTuningOverrides.allowCpu = false;
        app.aneTuningOverrides.allowAneGdn = true;
    }""")
    ane_summary.focus()
    expect(ane_summary).to_be_focused()
    page.keyboard.press("Space")
    assert ane_details.evaluate("el => el.open")
    expect(ane_summary).to_be_focused()

    # Only the 2 enabled checkboxes (allowCpu, allowAneGdn) should be visited by Tab.
    enabled_checkboxes = ane_details.locator('input[type="checkbox"]:enabled')
    disabled_checkboxes = ane_details.locator('input[type="checkbox"]:disabled')
    assert enabled_checkboxes.count() == 2
    assert disabled_checkboxes.count() == 4

    page.keyboard.press("Tab")
    expect(enabled_checkboxes.nth(0)).to_be_focused()
    page.keyboard.press("Tab")
    expect(enabled_checkboxes.nth(1)).to_be_focused()

    # Shift+Tab reverses the exact order back to <summary>.
    page.keyboard.press("Shift+Tab")
    expect(enabled_checkboxes.nth(0)).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(ane_summary).to_be_focused()

    # Enabling allowCpu via keyboard Space unlocks all 6 checkboxes for Tab traversal.
    page.keyboard.press("Tab")
    expect(enabled_checkboxes.nth(0)).to_be_focused()
    page.keyboard.press("Space")
    all_checkboxes = ane_details.locator('input[type="checkbox"]')
    assert ane_details.locator('input[type="checkbox"]:enabled').count() == 6
    for idx in range(1, 6):
        page.keyboard.press("Tab")
        expect(all_checkboxes.nth(idx)).to_be_focused()

    # Collapsing the disclosure again excludes all descendant checkboxes.
    ane_summary.focus()
    page.keyboard.press("Enter")
    assert ane_details.evaluate("el => !el.open")
    recollapsed_cb_count = model.evaluate("""(dialog) => {
        const details = dialog.querySelector('#ms-panel-experimental details');
        const controls = window.getTabbableControls(dialog);
        return controls.filter(el => el !== details.querySelector('summary') && details.contains(el)).length;
    }""")
    assert recollapsed_cb_count == 0


def test_chat_five_workflows_keyboard_focus_restoration():
    """WCAG 2.2 SC 2.4.3: All five dynamic chat workflows restore keyboard focus without dropping to body."""
    playwright = pytest.importorskip("playwright.sync_api")
    expect = playwright.expect

    chat_html = _render_template(
        "chat.html",
        api_key="test-key",
        api_key_configured=True,
        keyless_allowed=False,
    )

    def route_chat(route):
        path = urlparse(route.request.url).path
        if path == "/v1/models":
            route.fulfill(
                status=200,
                json={"data": [{"id": "Qwen3-32B-4bit", "owned_by": "local"}]},
            )
        elif path in ("/v1/models/status", "/admin/api/models"):
            route.fulfill(
                status=200,
                json={"models": [{"id": "Qwen3-32B-4bit", "model_type": "llm"}]},
            )
        elif path == "/admin/api/chats":
            route.fulfill(status=200, json={"chats": []})
        elif path.startswith("/admin/api/chats/"):
            route.fulfill(status=200, json={"success": True})
        elif path == "/health":
            route.fulfill(status=200, json={"status": "ok"})
        else:
            _route_static_and_html(chat_html)(route)

    with playwright.sync_playwright() as driver:
        browser = launch_chromium(driver)
        try:
            with traced_page(browser, viewport={"width": 1280, "height": 800}) as page:
                page.set_default_timeout(5000)
                errors: list[str] = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.route("http://127.0.0.1:8000/**", route_chat)
                page.goto(
                    "http://127.0.0.1:8000/admin/chat", wait_until="domcontentloaded"
                )
                page.wait_for_function(
                    "() => typeof Alpine !== 'undefined' && Boolean(document.querySelector('[x-data=\"chatApp()\"]'))"
                )

                # 1. Dismissing chatLoadError and legacyMigrationError moves focus to #chat-model-picker-trigger.
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.apiKeySet = true;
                    app.currentModel = 'Qwen3-32B-4bit';
                    app.chatLoadError = 'Could not load chat';
                    app.chatLoadFailedId = 'c1';
                    app.legacyMigrationError = 'Could not migrate legacy chats';
                }""")
                load_banner = page.locator("text=Could not load chat").locator(
                    "xpath=ancestor::div[@x-show][1]"
                )
                expect(load_banner).to_be_visible()
                load_dismiss = load_banner.locator('button[aria-label="Dismiss"]')
                load_dismiss.focus()
                page.keyboard.press("Enter")
                expect(load_banner).not_to_be_visible()
                expect(page.locator("#chat-model-picker-trigger")).to_be_focused()

                mig_banner = page.locator(
                    "text=Could not migrate legacy chats"
                ).locator("xpath=ancestor::div[@x-show][1]")
                expect(mig_banner).to_be_visible()
                mig_dismiss = mig_banner.locator('button[aria-label="Dismiss"]')
                mig_dismiss.focus()
                page.keyboard.press("Space")
                expect(mig_banner).not_to_be_visible()
                expect(page.locator("#chat-model-picker-trigger")).to_be_focused()

                # 2. Inline message edit: Escape restores focus to message edit button.
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.currentChatId = 'chat-1';
                    app.chatHistory = [{ id: 'chat-1', title: 'Alpha Chat', manualTitle: false, updatedAt: '' }];
                    app.chatSessions['chat-1'] = {
                        messages: [
                            { id: 'u1', role: 'user', content: 'Hello world', _activeVariantId: 'v1' },
                            { id: 'v1', role: 'assistant', content: 'Reply 1' },
                            { id: 'v2', role: 'assistant', content: 'Reply 2' },
                            { id: 'v3', role: 'assistant', content: 'Reply 3' },
                        ],
                    };
                    app.messages = app.chatSessions['chat-1'].messages;
                }""")
                edit_btn = page.locator(
                    '[data-msg-index="0"] [data-message-edit-trigger]'
                )
                edit_btn.click()
                edit_textarea = page.locator(".inline-edit-textarea")
                expect(edit_textarea).to_be_focused()
                page.keyboard.press("Escape")
                expect(edit_textarea).not_to_be_visible()
                expect(edit_btn).to_be_focused()

                # 3a. Sidebar chat rename: cancel and save restore focus to #chat-history-select-<id>.
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.sidebarOpen = true;
                    app.startRenamingChat(app.chatHistory[0]);
                }""")
                rename_input = page.locator('input[x-ref="renameInput"]')
                expect(rename_input).to_be_focused()
                page.keyboard.press("Escape")
                expect(page.locator("#chat-history-select-chat-1")).to_be_focused()

                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.startRenamingChat(app.chatHistory[0]);
                    app.renameDraft = 'Renamed Chat';
                }""")
                expect(rename_input).to_be_focused()
                page.keyboard.press("Enter")
                expect(page.locator("#chat-history-select-chat-1")).to_be_focused()

                # 3b. Prompt profile rename: focuses input on repeat opens and restores focus to row button.
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.rightSidebarOpen = true;
                    app.rightSidebarTab = 'profile';
                    app.promptProfiles = [
                        { name: 'System Default', content: '' },
                        { name: 'Coder', content: 'Be concise' },
                    ];
                    app.activePromptProfile = 'Coder';
                }""")
                coder_row_btn = page.locator(
                    '[data-prompt-profile-row][data-prompt-profile-name="Coder"] button'
                ).first
                expect(coder_row_btn).to_be_visible()
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.startRenamingPromptProfile();
                }""")
                profile_input = page.locator("[data-prompt-profile-row] input")
                expect(profile_input).to_be_focused()
                page.keyboard.press("Escape")
                expect(coder_row_btn).to_be_focused()

                # Repeat open still focuses input (proving $nextTick works unlike HTML autofocus)
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.startRenamingPromptProfile();
                    app.newProfileNameDraft = 'Reviewer';
                }""")
                expect(profile_input).to_be_focused()
                page.keyboard.press("Enter")
                expect(
                    page.locator(
                        '[data-prompt-profile-row][data-prompt-profile-name="Reviewer"] button'
                    ).first
                ).to_be_focused()

                # 4. Composer attachment chips: removing moves focus to neighbor chip, then #chat-attach-trigger.
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.uploadImages = [
                        { id: 'img1', base64: 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7', name: 'a.gif' },
                        { id: 'img2', base64: 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7', name: 'b.gif' },
                    ];
                    app.uploadDocuments = [
                        { id: 'doc1', filename: 'notes.txt', size: 120, base64: 'YQ==', category: 'text', badge: 'TXT' },
                    ];
                    app.uploadAudio = { id: 'aud1', filename: 'clip.wav', size: 1024 };
                }""")
                img_removes = page.locator('[data-attachment-remove="image"]')
                expect(img_removes).to_have_count(2)
                img_removes.first.focus()
                page.keyboard.press("Enter")
                expect(img_removes).to_have_count(1)
                expect(img_removes.first).to_be_focused()

                page.keyboard.press("Enter")
                expect(
                    page.locator('[data-attachment-remove="document"]').first
                ).to_be_focused()

                page.keyboard.press("Enter")
                expect(
                    page.locator('[data-attachment-remove="audio"]').first
                ).to_be_focused()

                page.keyboard.press("Enter")
                expect(page.locator("#chat-attach-trigger")).to_be_focused()

                # 5. Variant deletion, error card dismissal, and message deletion never drop focus to body.
                del_v1 = page.locator('[data-msg-index="0"] .response-tab-delete').first
                del_v1.focus()
                page.keyboard.press("Enter")
                expect(
                    page.locator('[data-msg-index="0"] [data-variant-tab="v3"]')
                ).to_be_focused()

                # Delete second variant (leaves 1 -> tabs unmount, focus moves to owning user message control)
                del_next = page.locator(
                    '[data-msg-index="0"] .response-tab-delete'
                ).first
                del_next.focus()
                page.keyboard.press("Enter")
                expect(
                    page.locator('[data-msg-index="0"] .response-tabs')
                ).not_to_be_visible()
                page.wait_for_function(
                    "() => document.activeElement !== document.body && Boolean(document.activeElement?.closest('[data-msg-index=\"0\"]'))"
                )

                # Dismiss inline error card moves focus to owning message action control
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.chatSessions['chat-1'].messages.push({
                        id: 'err1',
                        role: 'assistant',
                        content: '',
                        _error: { message: 'Request failed' },
                    });
                    app.chatSessions['chat-1'].messages[0]._activeVariantId = 'err1';
                    app.messages = [...app.chatSessions['chat-1'].messages];
                }""")
                err_dismiss = page.locator(".chat-error-btn-dismiss:visible").first
                expect(err_dismiss).to_be_visible()
                err_dismiss.focus()
                page.keyboard.press("Enter")
                expect(err_dismiss).not_to_be_visible()
                page.wait_for_function(
                    "() => document.activeElement !== document.body && Boolean(document.activeElement?.closest('[data-msg-index=\"0\"]'))"
                )

                # Deleting remaining assistant message keeps focus inside message row (never body)
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.deleteMessage(1);
                }""")
                page.wait_for_function(
                    "() => document.activeElement !== document.body && Boolean(document.activeElement?.closest('[data-msg-index=\"0\"]'))"
                )

                assert not errors
        finally:
            browser.close()
