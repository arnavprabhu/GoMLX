# SPDX-License-Identifier: Apache-2.0
"""Browser regression tests for global toasts, confirm dialogs, stale stats, and chat error cards."""

import json
import mimetypes
from pathlib import Path
from urllib.parse import urlparse

import pytest
from playwright_helpers import launch_chromium, traced_page

ROOT = Path(__file__).resolve().parents[1]
ADMIN_DIR = ROOT / "omlx_web"
TEMPLATES = ADMIN_DIR / "templates"
I18N = ADMIN_DIR / "i18n"


def _render_template(template_name: str, extra_context: dict | None = None) -> str:
    from jinja2 import Environment, FileSystemLoader

    locale = json.loads((I18N / "en.json").read_text(encoding="utf-8"))
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(
        t=lambda key: locale.get(key, key),
        static=lambda path: f"/admin/static/{path}",
        locale_data=locale,
        locale_json=json.dumps(locale),
        custom_theme=lambda: {},
        current_lang="en",
        version="test",
    )
    return env.get_template(template_name).render(**(extra_context or {}))


def _serve_static(route):
    path = urlparse(route.request.url).path
    if path.startswith("/admin/static/"):
        asset = ADMIN_DIR / "static" / path.removeprefix("/admin/static/")
        if asset.exists():
            route.fulfill(
                body=asset.read_bytes(),
                content_type=mimetypes.guess_type(asset)[0]
                or "application/octet-stream",
            )
            return True
    return False


@pytest.mark.integration
def test_global_toast_stack_confirm_dialog_and_stale_metrics():
    playwright = pytest.importorskip("playwright.sync_api")

    rendered = _render_template("dashboard.html")
    rendered = rendered.replace(
        "</body>",
        """<script>
        const _origDash = dashboard;
        dashboard = () => {
            const data = _origDash();
            data.init = function() {
                this.applyTheme();
                this.mainTab = 'status';
                this.stats.active_models = { models: [{ id: 'Qwen2.5-72B', is_loading: false }] };
            };
            return data;
        };
        const _origCluster = clusterWizard;
        clusterWizard = () => {
            const data = _origCluster();
            data.init = () => {};
            return data;
        };
        </script></body>""",
    )

    stats_should_fail = {"fail": True}

    def route_request(route):
        if _serve_static(route):
            return
        path = urlparse(route.request.url).path
        if path == "/admin/api/stats":
            if stats_should_fail["fail"]:
                route.fulfill(status=500, json={"detail": "Backend down"})
            else:
                route.fulfill(
                    status=200,
                    json={"uptime_seconds": 120, "active_models": {"models": []}},
                )
        elif path.startswith("/admin/api/"):
            route.fulfill(status=200, json={})
        else:
            route.fulfill(body=rendered, content_type="text/html")

    with playwright.sync_playwright() as driver:
        browser = launch_chromium(driver)
        try:
            with traced_page(browser, viewport={"width": 1440, "height": 900}) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.route("**/*", route_request)
                page.goto("http://omlx.test/admin/dashboard")
                playwright.expect(page.locator("#omlx-toast-stack")).to_be_attached()
                sr_polite = page.locator("#omlx-sr-polite")
                sr_assertive = page.locator("#omlx-sr-assertive")
                playwright.expect(sr_polite).to_have_attribute("role", "status")
                playwright.expect(sr_polite).to_have_attribute("aria-live", "polite")
                playwright.expect(sr_assertive).to_have_attribute("role", "alert")
                playwright.expect(sr_assertive).to_have_attribute(
                    "aria-live", "assertive"
                )

                # 1. Toast cap (max 4), deduplication, centralized live-region announcements, and manual dismiss
                page.evaluate("""() => {
                    window.omlxToast('info', 'Notice 1', { duration: 0 });
                    window.omlxToast('success', 'Saved settings', { duration: 0 });
                    window.omlxToast('warning', 'Polling timeout', { duration: 0, dedupeKey: 'poll' });
                    window.omlxToast('warning', 'Polling timeout', { duration: 0, dedupeKey: 'poll' });
                    window.omlxToast('error', 'Error 4', { duration: 0 });
                    window.omlxToast('error', 'Error 5', { duration: 0 });
                }""")
                toasts = page.locator("[data-omlx-toast]")
                playwright.expect(toasts).to_have_count(4)
                # Individual toast nodes must not duplicate live-region roles
                for toast_sel in (
                    '[data-omlx-toast="success"]',
                    '[data-omlx-toast="warning"]',
                    '[data-omlx-toast="error"]',
                ):
                    assert page.locator(toast_sel).first.get_attribute("role") is None
                    assert (
                        page.locator(toast_sel).first.get_attribute("aria-live") is None
                    )
                playwright.expect(sr_polite).to_have_text("Saved settings")
                playwright.expect(sr_assertive).to_have_text("Error 5")
                # Manual dismiss removes one toast
                toasts.first.locator("button").click()
                playwright.expect(toasts).to_have_count(3)
                # Escape dismisses the most recent toast
                page.keyboard.press("Escape")
                playwright.expect(toasts).to_have_count(2)
                # Clear remaining persistent toasts
                while toasts.count() > 0:
                    toasts.first.locator("button").click()
                playwright.expect(toasts).to_have_count(0)

                # 1b. Pause on hover and resume remaining time on mouseleave
                page.evaluate("""() => {
                    window.omlxToast('info', 'Hover pausable', { duration: 350 });
                }""")
                hover_toast = page.locator(
                    '[data-omlx-toast="info"]', has_text="Hover pausable"
                )
                playwright.expect(hover_toast).to_be_visible()
                hover_toast.hover()
                page.wait_for_timeout(500)
                playwright.expect(hover_toast).to_be_visible()
                page.mouse.move(0, 0)
                playwright.expect(hover_toast).to_have_count(0, timeout=2000)

                # 1c. Pause on focusin and resume remaining time on focusout
                page.evaluate("""() => {
                    window.omlxToast('success', 'Focus pausable', { duration: 350 });
                }""")
                focus_toast = page.locator(
                    '[data-omlx-toast="success"]', has_text="Focus pausable"
                )
                playwright.expect(focus_toast).to_be_visible()
                focus_toast.locator("button").focus()
                page.wait_for_timeout(500)
                playwright.expect(focus_toast).to_be_visible()
                page.evaluate("() => document.activeElement?.blur()")
                playwright.expect(focus_toast).to_have_count(0, timeout=2000)

                # 2. Stale metrics banner on loadStats failure + recovery on Retry click
                page.evaluate(
                    """() => Alpine.$data(document.querySelector('[x-data="dashboard()"]')).loadStats(false)"""
                )
                banner = page.locator("[data-stale-metrics-banner]")
                playwright.expect(banner).to_be_visible()
                stats_should_fail["fail"] = False
                banner.get_by_role("button", name="Retry").click()
                playwright.expect(banner).to_be_hidden()

                # 3. Accessible confirm dialog focus trapping + Escape cancel + confirm accept
                page.evaluate("""() => {
                    window._confirmResult = null;
                    window.omlxConfirm({
                        title: 'Unload all models',
                        message: 'Unload 1 loaded model?',
                        confirmLabel: 'Unload all',
                        variant: 'danger',
                    }).then(res => { window._confirmResult = res; });
                }""")
                dialog = page.locator("#omlx-confirm-dialog")
                playwright.expect(dialog).to_be_visible()
                # Tab cycles between Cancel and Confirm without escaping dialog
                cancel_btn = dialog.locator("[data-confirm-cancel]")
                confirm_btn = dialog.locator("[data-confirm-accept]")
                playwright.expect(cancel_btn).to_be_focused()
                page.keyboard.press("Tab")
                playwright.expect(confirm_btn).to_be_focused()
                page.keyboard.press("Tab")
                playwright.expect(cancel_btn).to_be_focused()
                # Escape cancels and resolves false
                page.keyboard.press("Escape")
                playwright.expect(dialog).to_be_hidden()
                assert page.evaluate("window._confirmResult") is False

                # Confirming resolves true
                page.evaluate("""() => {
                    window._confirmResult = null;
                    window.omlxConfirm({ title: 'Delete', message: 'Delete item?', variant: 'danger' })
                        .then(res => { window._confirmResult = res; });
                }""")
                playwright.expect(dialog).to_be_visible()
                confirm_btn.click()
                playwright.expect(dialog).to_be_hidden()
                assert page.evaluate("window._confirmResult") is True
                assert not errors
        finally:
            browser.close()


@pytest.mark.integration
def test_chat_structured_error_card_retry_and_toasts():
    playwright = pytest.importorskip("playwright.sync_api")

    rendered = _render_template("chat.html", {"api_key": "test-key"})
    completion_calls = {"count": 0}
    save_chat_should_fail = {"fail": False}

    def route_request(route):
        if _serve_static(route):
            return
        path = urlparse(route.request.url).path
        if path == "/v1/models":
            route.fulfill(
                status=200, json={"data": [{"id": "Qwen2.5-72B-Instruct-4bit"}]}
            )
        elif path == "/admin/api/models":
            route.fulfill(
                status=200,
                json={"models": [{"id": "Qwen2.5-72B-Instruct-4bit", "type": "llm"}]},
            )
        elif path == "/admin/api/cluster/deployments":
            route.fulfill(status=200, json={"deployments": []})
        elif path == "/health":
            route.fulfill(status=200, json={"status": "ok"})
        elif path == "/admin/api/global-settings":
            route.fulfill(status=200, json={})
        elif (
            path.startswith("/admin/api/chats/")
            and route.request.method == "PUT"
            and save_chat_should_fail["fail"]
        ):
            route.fulfill(status=500, json={"detail": "Disk full"})
        elif path == "/v1/chat/completions":
            completion_calls["count"] += 1
            if completion_calls["count"] == 1:
                route.fulfill(
                    status=400,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "error": {
                                "message": "Context length exceeded (32768 tokens max). Reduce prompt length or clear history and try again."
                            }
                        }
                    ),
                )
            else:
                sse = (
                    'data: {"choices":[{"delta":{"content":"Recovered response after retry."},"finish_reason":null}]}\n\n'
                    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                )
                route.fulfill(status=200, content_type="text/event-stream", body=sse)
        elif path == "/admin/api/chats/fail-save" and route.request.method == "PUT":
            route.fulfill(status=500, json={"detail": "disk full"})
        elif path.startswith("/admin/api/") or path.startswith("/v1/"):
            route.fulfill(status=200, json={})
        else:
            route.fulfill(body=rendered, content_type="text/html")

    with playwright.sync_playwright() as driver:
        browser = launch_chromium(driver)
        try:
            with traced_page(browser, viewport={"width": 1440, "height": 900}) as page:
                page.set_default_timeout(5000)
                errors = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.route("**/*", route_request)
                page.goto("http://omlx.test/admin/chat")
                page.wait_for_function(
                    "() => !!document.querySelector('[x-data=\"chatApp()\"]')"
                )

                # Send a message -> triggers 400 JSON error -> renders structured error card
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.currentModel = 'Qwen2.5-72B-Instruct-4bit';
                    app.availableModels = [{ id: 'Qwen2.5-72B-Instruct-4bit', name: 'Qwen2.5-72B-Instruct-4bit' }];
                    app.inputMessage = 'Summarize the attached 40-page architecture document.';
                    app.sendMessage();
                }""")

                error_card = page.locator("[data-chat-error-card]:visible")
                playwright.expect(error_card).to_be_visible()
                playwright.expect(
                    error_card.locator("[data-chat-error-message]")
                ).to_have_text(
                    "Context length exceeded (32768 tokens max). Reduce prompt length or clear history and try again."
                )

                # Toggle Show details -> reveals raw HTTP payload
                details_toggle = error_card.locator("[data-chat-error-details-toggle]")
                details_box = error_card.locator("[data-chat-error-details]")
                playwright.expect(error_card).to_contain_text("HTTP 400")
                playwright.expect(details_box).to_be_hidden()
                details_toggle.click()
                playwright.expect(details_box).to_be_visible()
                playwright.expect(details_box).to_contain_text(
                    "Context length exceeded"
                )

                # Click Retry -> re-runs turn and renders recovered assistant response
                error_card.locator("[data-chat-error-retry]").click()
                playwright.expect(
                    page.locator(
                        ".assistant-message .message-body.markdown-content:visible",
                        has_text="Recovered response after retry.",
                    )
                ).to_be_visible()
                assert completion_calls["count"] == 2

                # Copy message triggers green success toast and polite live-region announcement
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app._copyText = () => Promise.resolve();
                    app.copyMessage('Hello world');
                }""")
                playwright.expect(
                    page.locator(
                        '[data-omlx-toast="success"]', has_text="Copied to clipboard."
                    )
                ).to_be_visible()
                playwright.expect(page.locator("#omlx-sr-polite")).to_have_text(
                    "Copied to clipboard."
                )

                # Code-block copy button triggers polite live-region announcement
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app._copyText = () => Promise.resolve();
                    const host = document.createElement('div');
                    host.className = 'markdown-content';
                    host.innerHTML = '<pre><code>print("hi")</code></pre>';
                    document.body.appendChild(host);
                    app.addCodeCopyButtons(host);
                    host.querySelector('.code-copy-btn').click();
                }""")
                playwright.expect(page.locator("#omlx-sr-polite")).to_have_text(
                    "Copied!"
                )

                # Image paste on non-vision model triggers amber warning toast
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.hasVisionSupport = () => false;
                    app.handlePaste({
                        preventDefault() {},
                        clipboardData: { items: [{ type: 'image/png', getAsFile: () => new File(['x'], 'a.png', { type: 'image/png' }) }] },
                    });
                }""")
                playwright.expect(
                    page.locator(
                        '[data-omlx-toast="warning"]',
                        has_text="Image paste is not supported by the selected model.",
                    )
                ).to_be_visible()

                # Server save failure in persistChatToServer triggers error toast
                page.evaluate("""() => {
                    const app = Alpine.$data(document.querySelector('[x-data="chatApp()"]'));
                    app.chatHistoryPending = false;
                    return app.persistChatToServer({ id: 'fail-save', messages: [] });
                }""")
                playwright.expect(
                    page.locator(
                        '[data-omlx-toast="error"]',
                        has_text="Failed to save chat history",
                    )
                ).to_be_visible()
                assert not errors
        finally:
            browser.close()
