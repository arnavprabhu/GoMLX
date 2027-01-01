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


PLACEHOLDER_CONTRAST_JS = """(selector) => {
  const el = document.querySelector(selector);
  if (!el) return { found: false, selector };
  const parseRgb = (str) => {
    const m = str && str.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  };
  const effectiveBg = (node) => {
    let cur = node;
    while (cur && cur.nodeType === 1) {
      const bg = parseRgb(window.getComputedStyle(cur).backgroundColor);
      if (bg && bg[3] > 0) return bg.slice(0, 3);
      cur = cur.parentElement;
    }
    return [255, 255, 255];
  };
  const lum = ([r, g, b]) => {
    const ch = [r, g, b].map((v) => {
      const s = v / 255;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
  };
  const ph = window.getComputedStyle(el, '::placeholder');
  const fg = parseRgb(ph.color);
  const bg = effectiveBg(el);
  const l1 = lum(fg.slice(0, 3));
  const l2 = lum(bg);
  const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  return {
    found: true,
    selector,
    color: ph.color,
    opacity: ph.opacity,
    bg: `rgb(${bg.join(', ')})`,
    ratio: Math.round(ratio * 100) / 100,
  };
}"""


@pytest.mark.integration
@pytest.mark.parametrize("theme_mode", ["light", "dark"])
def test_login_and_setup_placeholders_meet_contrast(
    browser, webui_server_url: str, theme_mode: str
):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    try:
        page.emulate_media(reduced_motion="reduce")
        page.add_init_script(
            f"localStorage.setItem('omlx-chat-theme', '{theme_mode}');"
        )
        page.goto(f"{webui_server_url}/admin/", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data]')?._x_dataStack"
        )
        page.evaluate(
            "(mode) => document.documentElement.setAttribute('data-theme', mode)",
            theme_mode,
        )

        # Login card (#api_key)
        page.evaluate(
            "() => { document.querySelector('[x-data]')._x_dataStack[0].apiKeyConfigured = true; }"
        )
        page.wait_for_selector("#api_key", state="visible", timeout=5000)
        login_res = page.evaluate(PLACEHOLDER_CONTRAST_JS, "#api_key")
        assert login_res["found"] and login_res["opacity"] == "1"
        assert (
            login_res["ratio"] >= 4.5
        ), f"login ({theme_mode}) #api_key placeholder contrast {login_res}"
        _assert_no_contrast_violations(page, "main")

        # Setup card (#setup_api_key, #setup_api_key_confirm)
        page.evaluate(
            "() => { document.querySelector('[x-data]')._x_dataStack[0].apiKeyConfigured = false; }"
        )
        page.wait_for_selector("#setup_api_key", state="visible", timeout=5000)
        for sel in ("#setup_api_key", "#setup_api_key_confirm"):
            res = page.evaluate(PLACEHOLDER_CONTRAST_JS, sel)
            assert res["found"] and res["opacity"] == "1"
            assert (
                res["ratio"] >= 4.5
            ), f"setup ({theme_mode}) {sel} placeholder contrast {res}"
        _assert_no_contrast_violations(page, "main")
    finally:
        page.close()


@pytest.mark.integration
@pytest.mark.parametrize("theme_mode", ["light", "dark"])
def test_dashboard_placeholders_and_overrides_meet_contrast(
    browser, webui_server_url: str, theme_mode: str
):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    try:
        page.add_init_script(
            f"localStorage.setItem('omlx-chat-theme', '{theme_mode}');"
        )
        page.goto(f"{webui_server_url}/admin/dashboard", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data]')?._x_dataStack"
        )
        page.evaluate(
            "(mode) => document.documentElement.setAttribute('data-theme', mode)",
            theme_mode,
        )

        # Models search input (#models-manager-search)
        page.evaluate(
            "() => { document.querySelector('[x-data]')._x_dataStack[0].mainTab = 'models'; }"
        )
        page.wait_for_selector("#models-manager-search", state="visible", timeout=5000)
        models_res = page.evaluate(PLACEHOLDER_CONTRAST_JS, "#models-manager-search")
        assert models_res["found"] and models_res["opacity"] == "1"
        assert models_res["ratio"] >= 4.5, f"models ({theme_mode}): {models_res}"

        # Logs search input (#logs-search-input)
        page.evaluate(
            "() => { document.querySelector('[x-data]')._x_dataStack[0].mainTab = 'logs'; }"
        )
        page.wait_for_selector("#logs-search-input", state="visible", timeout=5000)
        logs_res = page.evaluate(PLACEHOLDER_CONTRAST_JS, "#logs-search-input")
        assert logs_res["found"] and logs_res["opacity"] == "1"
        assert logs_res["ratio"] >= 4.5, f"logs ({theme_mode}): {logs_res}"

        # Settings: theme JSON textarea + Theme Editor hex input override
        page.evaluate("""() => {
              const root = document.querySelector('[x-data]')._x_dataStack[0];
              root.mainTab = 'settings';
              root.settingsSection = 'appearance';
              if (typeof root.initCustomThemeEditor === 'function') {
                root.initCustomThemeEditor();
              }
            }""")
        page.wait_for_selector(
            'textarea[x-ref="customThemeJsonField"]', state="attached", timeout=5000
        )
        page.evaluate("""() => {
              const field = document.querySelector('textarea[x-ref="customThemeJsonField"]');
              const details = field && field.closest('details');
              if (details) details.open = true;
            }""")
        json_res = page.evaluate(
            PLACEHOLDER_CONTRAST_JS, 'textarea[x-ref="customThemeJsonField"]'
        )
        assert json_res["found"] and json_res["opacity"] == "1"
        assert json_res["ratio"] >= 4.5, f"theme JSON ({theme_mode}): {json_res}"

        # Theme Editor hex input still uses --theme-cell-placeholder
        hex_check = page.evaluate("""() => {
              const inp = document.querySelector('.theme-editor .theme-mode-cell .theme-hex-input');
              if (!inp) return { found: false };
              const cell = inp.closest('.theme-mode-cell');
              const probe = document.createElement('span');
              probe.style.color = 'var(--theme-cell-placeholder)';
              cell.appendChild(probe);
              const expected = window.getComputedStyle(probe).color;
              probe.remove();
              const actual = window.getComputedStyle(inp, '::placeholder').color;
              return { found: true, expected, actual };
            }""")
        assert hex_check["found"]
        assert hex_check["actual"] == hex_check["expected"], (
            f"Theme editor hex placeholder mismatch ({theme_mode}): {hex_check}"
        )

        # Enhanced Readability elevates placeholders to --text-primary
        er_check = page.evaluate("""() => {
              document.documentElement.setAttribute('data-enhanced-readability', '');
              const field = document.querySelector('textarea[x-ref="customThemeJsonField"]');
              const probe = document.createElement('span');
              probe.style.color = 'var(--text-primary)';
              document.body.appendChild(probe);
              const expected = window.getComputedStyle(probe).color;
              probe.remove();
              const ph = window.getComputedStyle(field, '::placeholder');
              const actual = ph.color;
              const opacity = ph.opacity;
              document.documentElement.removeAttribute('data-enhanced-readability');
              return { expected, actual, opacity };
            }""")
        assert er_check["actual"] == er_check["expected"]
        assert er_check["opacity"] == "1"
    finally:
        page.close()
