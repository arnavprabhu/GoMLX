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


@pytest.mark.integration
@pytest.mark.parametrize("theme_mode", ["light", "dark"])
def test_dashboard_status_badges_and_black_buttons_meet_contrast(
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

        # 1. Kernel warning banner Copy fix (bg-amber-100 / hover:bg-amber-200)
        #    and Dismiss (text-amber-800 / hover:bg-amber-100) in _status.html.
        page.evaluate(
            """(mode) => {
              document.documentElement.setAttribute('data-theme', mode);
              const root = document.querySelector('[x-data]')._x_dataStack[0];
              root.mainTab = 'status';
              root.kernelWarningDismissed = false;
              root.stats.custom_kernels = {
                all_available: false,
                available_count: 3,
                total_count: 5,
                missing_packages: ['gomlx-nax-kernels'],
                affected_model_families: ['qwen3', 'deepseek'],
                recovery_command: 'uv pip install gomlx-nax-kernels',
              };
            }""",
            theme_mode,
        )
        banner = page.locator("[data-testid='kernel-warning-banner']")
        banner.wait_for(state="visible", timeout=5000)
        _assert_no_contrast_violations(page, "[data-testid='kernel-warning-banner']")

        copy_btn = banner.locator("button.bg-amber-100")
        copy_btn.hover()
        page.wait_for_timeout(100)
        _assert_no_contrast_violations(page, "[data-testid='kernel-warning-banner']")

        dismiss_btn = page.locator("[data-testid='kernel-warning-dismiss']")
        dismiss_btn.hover()
        page.wait_for_timeout(100)
        _assert_no_contrast_violations(page, "[data-testid='kernel-warning-banner']")

        # 2. Model Manager status pills (loading amber-100, hover unload red-100,
        #    hover load green-100) and role="switch" bg-black track preservation.
        page.evaluate(
            """(mode) => {
              document.documentElement.setAttribute('data-theme', mode);
              const root = document.querySelector('[x-data]')._x_dataStack[0];
              root.mainTab = 'models';
              root.modelsTab = 'manager';
              root.managerModels = [
                {
                  name: 'mlx-community/Loading-Model-4bit',
                  model_type: 'llm',
                  model_format: 'mlx',
                  size_bytes: 3_000_000_000,
                  is_default: true,
                  virtual: false,
                },
                {
                  name: 'mlx-community/Loaded-Model-4bit',
                  model_type: 'llm',
                  model_format: 'mlx',
                  size_bytes: 4_500_000_000,
                  is_default: false,
                  virtual: false,
                },
                {
                  name: 'mlx-community/Unloaded-Model-4bit',
                  model_type: 'llm',
                  model_format: 'mlx',
                  size_bytes: 2_100_000_000,
                  is_default: false,
                  virtual: false,
                },
              ];
              root.models = [
                { id: 'mlx-community/Loading-Model-4bit', loaded: false, is_loading: true, virtual: false },
                { id: 'mlx-community/Loaded-Model-4bit', loaded: true, is_loading: false, virtual: false },
                { id: 'mlx-community/Unloaded-Model-4bit', loaded: false, is_loading: false, virtual: false },
              ];
            }""",
            theme_mode,
        )
        page.wait_for_selector(
            "#panel-models .bg-amber-100", state="visible", timeout=5000
        )
        _assert_no_contrast_violations(page, "#panel-models")

        if theme_mode == "dark":
            switch_bg = page.evaluate("""() => {
              const sw = document.querySelector('#panel-models button[role="switch"].bg-black');
              return sw ? getComputedStyle(sw).backgroundColor : null;
            }""")
            assert switch_bg == "rgb(161, 161, 170)"

        # 3. Quantizer precision toggles (button.bg-black.text-white) and
        #    queue badges (bg-{blue,green,red,orange}-100) in _models.html.
        page.evaluate("""() => {
              const root = document.querySelector('[x-data]')._x_dataStack[0];
              root.modelsTab = 'quantizer';
              root.quantFormat = 'oq';
              root.oqAdvancedOpen = true;
              root.oqDtype = 'bfloat16';
              root.oqTasks = [
                { task_id: 't1', output_name: 'Qwen3-8B-oq4', status: 'quantizing', progress: 45, phase: 'Quantizing' },
                { task_id: 't2', output_name: 'Llama-3.2-3B-oq4', status: 'completed', progress: 100 },
                { task_id: 't3', output_name: 'Mistral-7B-oq4', status: 'failed', error: 'Out of memory' },
                { task_id: 't4', output_name: 'Gemma-2-9B-oq4', status: 'cancelled' },
              ];
            }""")
        dtype_btn = page.locator(
            "#panel-models button.bg-black.text-white", has_text="bfloat16"
        )
        dtype_btn.wait_for(state="visible", timeout=5000)
        page.locator("#panel-models .bg-orange-100").wait_for(
            state="visible", timeout=5000
        )
        _assert_no_contrast_violations(page, "#panel-models")

        if theme_mode == "dark":
            dtype_colors = dtype_btn.evaluate(
                "el => ({ bg: getComputedStyle(el).backgroundColor, fg: getComputedStyle(el).color })"
            )
            assert dtype_colors == {
                "bg": "rgb(229, 229, 229)",
                "fg": "rgb(24, 24, 27)",
            }

        # 4. Model Settings modal: experimental tab badge (bg-amber-100 text-amber-800)
        #    and prefill helper action buttons (bg-black text-white hover:bg-neutral-800).
        page.evaluate("""() => {
              const root = document.querySelector('[x-data]')._x_dataStack[0];
              root.selectedModel = {
                id: 'mlx-community/Qwen2.5-7B-Instruct-4bit',
                name: 'mlx-community/Qwen2.5-7B-Instruct-4bit',
                model_type: 'llm',
              };
              root.showModelSettingsModal = true;
              root.modelSettingsTab = 'performance';
              root.modelSettingsSearchActive = true;
              root.modelSettingsSearchCounts = { essentials: 1, performance: 1, experimental: 2, presets: 0 };
              root.globalSettings.server.distributed_inference_active = true;
              root.modelSettings.prefill_helper_supported = true;
              root.modelSettings.prefill_helper_node_id = 'peer-1';
              root.prefillHelper.busy = false;
              root.prefillHelper.status = { state: 'files_missing', name: 'Mac Studio' };
            }""")
        modal = page.locator("[aria-labelledby='model-settings-modal-title']")
        modal.wait_for(state="visible", timeout=5000)
        apply_btn = modal.locator("button.bg-black.text-white").first
        apply_btn.wait_for(state="visible", timeout=5000)
        _assert_no_contrast_violations(
            page, "[aria-labelledby='model-settings-modal-title']"
        )

        apply_btn.hover()
        page.wait_for_timeout(100)
        if theme_mode == "dark":
            hover_colors = apply_btn.evaluate(
                "el => ({ bg: getComputedStyle(el).backgroundColor, fg: getComputedStyle(el).color })"
            )
            assert hover_colors == {
                "bg": "rgb(212, 212, 216)",
                "fg": "rgb(24, 24, 27)",
            }
        _assert_no_contrast_violations(
            page, "[aria-labelledby='model-settings-modal-title']"
        )
    finally:
        page.close()
