# SPDX-License-Identifier: Apache-2.0
"""Playwright + axe-core WCAG 2.2 SC 1.4.3 color-contrast integration checks.

Covers dark-mode cluster banners (dashboard-cluster:dark), solid semantic controls,
and syntax-highlighted chat code blocks in both light and dark themes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

Axe = pytest.importorskip("axe_playwright_python.sync_playwright").Axe

_HARNESS_PATH = Path(__file__).with_name("test_target_size_and_reflow.py")
_SPEC = importlib.util.spec_from_file_location("_ui_harness", _HARNESS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_HARNESS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_HARNESS)

browser = _HARNESS.browser
webui_server_url = _HARNESS.webui_server_url

AXE_CONTRAST_OPTIONS = {
    "runOnly": {"type": "rule", "values": ["color-contrast"]},
}


def _format_violations(violations: list[dict]) -> str:
    lines = []
    for violation in violations:
        for node in violation.get("nodes", []):
            target = ", ".join(node.get("target", []))
            summary = node.get("failureSummary", "").replace("\n", " ")
            lines.append(f"{violation['id']} on {target}: {summary}")
    return "\n".join(lines)


def _assert_no_contrast_violations(page, context_selector: str | None = None) -> None:
    results = Axe().run(page, context=context_selector, options=AXE_CONTRAST_OPTIONS)
    violations = results.response.get("violations", [])
    assert not violations, _format_violations(violations)


@pytest.mark.integration
def test_dashboard_cluster_dark_has_zero_contrast_violations(
    browser, webui_server_url: str
):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    try:
        page.add_init_script("localStorage.setItem('omlx-chat-theme', 'dark');")
        page.route(
            "**/admin/api/cluster/**",
            lambda route: route.fulfill(
                status=503,
                content_type="application/json",
                body='{"detail":"Connection refused"}',
            ),
        )
        page.goto(f"{webui_server_url}/admin/dashboard", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data]')?._x_dataStack && !!document.querySelector('[data-cluster-wizard]')?._x_dataStack"
        )
        page.evaluate("""() => {
              document.documentElement.setAttribute('data-theme', 'dark');
              const root = document.querySelector('[x-data]')._x_dataStack[0];
              root.mainTab = 'cluster';
              root.dashboardStatusBanner = {
                visible: true,
                tone: 'error',
                message: 'Reload failed for model profile',
              };
              root.prefillLending = { peer_name: 'Mac Studio' };
              const clusterEl = document.querySelector('[data-cluster-wizard]');
              const c = clusterEl._x_dataStack[0];
              c.refreshDevices = async () => {};
              c.devicesLoading = false;
              c.devicesUnreachable = true;
              c.devicesError = 'Connection refused by peer 192.168.1.42:8000';
            }""")
        page.wait_for_selector("[data-cluster-error]", state="visible", timeout=5000)
        assert page.locator("[data-cluster-error]").is_visible()
        _assert_no_contrast_violations(page, "main")
    finally:
        page.close()


@pytest.mark.integration
@pytest.mark.parametrize("theme_mode", ["light", "dark"])
def test_chat_highlighted_code_blocks_meet_contrast(
    browser, webui_server_url: str, theme_mode: str
):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    try:
        page.add_init_script(
            f"localStorage.setItem('omlx-chat-theme', '{theme_mode}');"
        )
        page.goto(f"{webui_server_url}/admin/chat", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data=\"chatApp()\"]')?._x_dataStack"
        )
        page.evaluate(
            """(mode) => {
              document.documentElement.setAttribute('data-theme', mode);
              const lightLink = document.getElementById('hljs-light-theme');
              const darkLink = document.getElementById('hljs-dark-theme');
              if (lightLink) lightLink.disabled = (mode === 'dark');
              if (darkLink) darkLink.disabled = (mode !== 'dark');
              const host = document.createElement('div');
              host.id = 'contrast-probe-code';
              host.className = 'markdown-content p-4';
              host.innerHTML = `
                <pre><code class="hljs language-python"><span class="hljs-comment"># Contrast probe</span>
<span class="hljs-keyword">def</span> <span class="hljs-title function_">greet</span>(name):
    <span class="hljs-built_in">print</span>(<span class="hljs-string">"hello"</span>, name)
<span class="hljs-name">tag</span> <span class="hljs-quote">quote</span> <span class="hljs-section"># Section</span></code></pre>
              `;
              document.body.appendChild(host);
            }""",
            theme_mode,
        )
        page.wait_for_timeout(150)
        _assert_no_contrast_violations(page, "#contrast-probe-code")
    finally:
        page.close()
