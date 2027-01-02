# SPDX-License-Identifier: Apache-2.0
"""Playwright geometry guards for WCAG 2.2 SC 2.5.8 (24px targets) and SC 1.4.10 (320px reflow).

Requires the optional ``playwright`` package with a Chromium browser; the module
skips when Playwright is not installed. Both tests are marked ``integration``
because they start the web UI server and drive a real browser.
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
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from omlx_web import routes as webui

sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

SAMPLE_MODELS = [
    {
        "id": "mlx-community/Qwen2.5-7B-Instruct-4bit-Long-Name-Reflow-Check",
        "model_type": "llm",
        "size_bytes": 4_500_000_000,
        "loaded": True,
        "is_loading": False,
        "pinned": False,
        "is_hidden": False,
        "is_default": True,
        "virtual": False,
    },
    {
        "id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
        "model_type": "llm",
        "size_bytes": 2_100_000_000,
        "loaded": False,
        "is_loading": False,
        "pinned": False,
        "is_hidden": False,
        "is_default": False,
        "virtual": False,
    },
]

AUDIT_TARGETS_JS = """() => {
  const selectors = [
    'button',
    'a[href]',
    'input:not([type=hidden]):not([type=checkbox]):not([type=radio]):not([type=range])',
    'select',
    'textarea',
    'summary',
    '[role=button]',
    '[role=switch]',
    '[role=tab]'
  ].join(', ');
  const undersized = [];
  for (const el of document.querySelectorAll(selectors)) {
    if (el.classList.contains('skip-link')) continue;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) {
      continue;
    }
    // SC 2.5.8 exempts targets that sit inline in a sentence or block of text.
    if (el.tagName === 'A' && style.display === 'inline') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    if (rect.width < 23.5 || rect.height < 23.5) {
      undersized.push({
        tag: el.tagName.toLowerCase(),
        aria: el.getAttribute('aria-label') || el.getAttribute('title') || '',
        text: (el.innerText || '').trim().slice(0, 30),
        cls: (el.className || '').toString().slice(0, 80),
        w: Math.round(rect.width * 10) / 10,
        h: Math.round(rect.height * 10) / 10,
      });
    }
  }
  return {
    innerWidth: window.innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
    undersized,
  };
}"""


_API_KEY_STATE = {"key": "test-key"}

SAMPLE_LOG_LINES = [
    (
        f"2026-12-10 11:00:{i:02d},123 - omlx.server - INFO - "
        f"Loaded model mlx-community/Qwen2.5-7B-Instruct-4bit request #{i + 1}"
    )
    for i in range(30)
]

AUDIT_CLIPPING_JS = """(selector) => {
  const clipped = [];
  for (const el of document.querySelectorAll(selector)) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) {
      continue;
    }
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    if (rect.right > window.innerWidth + 0.5 || rect.left < -0.5) {
      clipped.push({
        reason: 'viewport',
        id: el.id || '',
        tag: el.tagName.toLowerCase(),
        text: (el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 40),
        left: Math.round(rect.left * 10) / 10,
        right: Math.round(rect.right * 10) / 10,
        innerWidth: window.innerWidth,
      });
      continue;
    }
    let anc = el.parentElement;
    while (anc && anc !== document.body && anc !== document.documentElement) {
      const aStyle = window.getComputedStyle(anc);
      if (aStyle.overflowX === 'hidden' || aStyle.overflowX === 'clip') {
        const aRect = anc.getBoundingClientRect();
        if (rect.right > aRect.right + 0.5 || rect.left < aRect.left - 0.5) {
          clipped.push({
            reason: 'overflow-hidden-ancestor',
            id: el.id || '',
            tag: el.tagName.toLowerCase(),
            text: (el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 40),
            left: Math.round(rect.left * 10) / 10,
            right: Math.round(rect.right * 10) / 10,
            ancLeft: Math.round(aRect.left * 10) / 10,
            ancRight: Math.round(aRect.right * 10) / 10,
          });
          break;
        }
      }
      anc = anc.parentElement;
    }
  }
  return clipped;
}"""


def _build_stub_app() -> FastAPI:
    app = FastAPI()

    async def _require_admin(request: Request) -> bool:
        return True

    webui.set_host(
        webui.WebUIHost(
            version="0.9.0-test",
            require_admin=_require_admin,
            is_admin=lambda _req: False,
            ui_language=lambda: "en",
            main_api_key=lambda: _API_KEY_STATE["key"],
            accepts_keyless_api=lambda: True,
        )
    )
    app.include_router(webui.router)

    @app.get("/v1/models")
    async def v1_models():
        return {
            "object": "list",
            "data": [{"id": m["id"], "object": "model"} for m in SAMPLE_MODELS],
        }

    @app.get("/admin/api/models")
    async def admin_models():
        return {"models": SAMPLE_MODELS}

    @app.get("/admin/api/hf/models")
    async def hf_models():
        return {
            "models": [
                {
                    "name": SAMPLE_MODELS[0]["id"],
                    "size_bytes": 4_500_000_000,
                    "size_formatted": "4.5 GB",
                    "model_format": "mlx",
                },
                {
                    "name": SAMPLE_MODELS[1]["id"],
                    "size_bytes": 2_100_000_000,
                    "size_formatted": "2.1 GB",
                    "model_format": "mlx",
                },
            ]
        }

    @app.get("/admin/api/stats")
    async def admin_stats():
        return {
            "total_requests": 1284,
            "active_requests": 1,
            "total_tokens": 512000,
            "avg_prefill_tps": 320.5,
            "avg_generation_tps": 64.2,
            "cache_hit_rate": 0.914,
            "active_models": {"models": [SAMPLE_MODELS[0]], "count": 1},
            "alltime": {
                "total_requests": 48912,
                "avg_prefill_tps": 300.0,
                "avg_generation_tps": 59.8,
            },
            "runtime_cache": {
                "hot_cache_size_bytes": 1_073_741_824,
                "hot_cache_max_bytes": 8_589_934_592,
                "hot_cache_entries": 4,
                "total_size_bytes": 2_147_483_648,
                "disk_max_bytes": 34_359_738_368,
                "total_num_files": 12,
                "base_path": "/tmp/cache",
                "ssd_cache_dir": "/tmp/cache/ssd",
                "response_state_dir": "/tmp/cache/responses",
                "models": [
                    {
                        "model_id": SAMPLE_MODELS[0]["id"],
                        "prefix_hit_rate": 0.9,
                        "ssd_hot_rate": 0.8,
                        "evictions": 0,
                    }
                ],
            },
        }

    @app.get("/admin/api/global-settings")
    async def global_settings():
        return {
            "ui_language": "en",
            "model_dir": "/tmp/models",
            "hot_cache_max_size": "8GB",
            "paged_ssd_cache_max_size": "32GB",
        }

    @app.get("/admin/api/logs")
    async def admin_logs():
        return {
            "logs": "\n".join(SAMPLE_LOG_LINES),
            "total_lines": len(SAMPLE_LOG_LINES),
            "available_files": ["server.log"],
            "entries": [
                {
                    "id": 1,
                    "timestamp": "2026-12-10T11:00:00Z",
                    "level": "INFO",
                    "logger": "omlx.server",
                    "message": "Loaded model mlx-community/Qwen2.5-7B-Instruct-4bit",
                    "count": 3,
                    "details": "Full log detail line",
                }
            ],
            "total": 1,
        }

    @app.get("/admin/api/hf/tasks")
    async def hf_tasks():
        return {
            "tasks": [
                {
                    "task_id": "dl-completed-1",
                    "repo_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
                    "status": "completed",
                    "progress": 100,
                    "total_size": 4_500_000_000,
                }
            ]
        }

    @app.get("/admin/api/upload/tasks")
    async def upload_tasks():
        return {
            "tasks": [
                {
                    "task_id": "t1",
                    "model_name": "demo-oq",
                    "repo_id": "user/demo-oq",
                    "status": "uploading",
                    "progress": 42,
                    "started_at": 1700000000,
                },
                {
                    "task_id": "t2",
                    "model_name": "done-oq",
                    "repo_id": "user/done-oq",
                    "status": "completed",
                    "progress": 100,
                    "started_at": 1700000000,
                },
            ]
        }

    @app.api_route("/admin/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def fallback_admin_api(rest: str):
        return JSONResponse({})

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def fallback_api(rest: str):
        return JSONResponse({})

    return app


def _load_launch_chromium():
    helper_path = Path(__file__).resolve().parents[1] / "playwright_helpers.py"
    spec = importlib.util.spec_from_file_location("playwright_helpers", helper_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.launch_chromium


@pytest.fixture(scope="module")
def webui_server_url() -> Generator[str, None, None]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = uvicorn.Server(
        uvicorn.Config(
            _build_stub_app(), host="127.0.0.1", port=port, log_level="error"
        )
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
    launch_chromium = _load_launch_chromium()
    with sync_playwright() as p:
        b = launch_chromium(p)
        yield b
        b.close()


@pytest.mark.integration
def test_all_views_meet_24px_minimum_target_size(browser, webui_server_url: str):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    try:
        # Login page
        page.goto(f"{webui_server_url}/admin/", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data]')?._x_dataStack"
        )
        login_res = page.evaluate(AUDIT_TARGETS_JS)
        assert not login_res[
            "undersized"
        ], f"login undersized: {login_res['undersized']}"

        # Dashboard tabs
        page.goto(f"{webui_server_url}/admin/dashboard", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data]')?._x_dataStack"
        )

        for tab in ("status", "cluster", "models", "settings", "logs", "bench"):
            page.evaluate(
                f"() => {{ document.querySelector('[x-data]')._x_dataStack[0].mainTab = '{tab}'; }}"
            )
            page.wait_for_timeout(150)
            res = page.evaluate(AUDIT_TARGETS_JS)
            assert not res[
                "undersized"
            ], f"dashboard[{tab}] undersized: {res['undersized']}"

        # Status tab: Runtime Cache Observability triggers + inline confirm/cancel groups
        page.wait_for_function(
            "() => (document.querySelector('[x-data]')._x_dataStack[0].stats?.runtime_cache?.total_num_files || 0) > 0"
        )
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.mainTab = 'status';
              d.showClearHotCacheConfirm = false;
              d.showClearSsdCacheConfirm = false;
              d.showClearStatsConfirm = false;
            }""")
        page.wait_for_function("""() => {
              return Array.from(document.querySelectorAll('[data-inline-confirm-trigger]')).filter(el => {
                const s = window.getComputedStyle(el);
                const r = el.getBoundingClientRect();
                return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
              }).length >= 3;
            }""")
        cache_triggers = page.evaluate("""() => {
              return Array.from(document.querySelectorAll('[data-inline-confirm-trigger]')).filter(el => {
                const s = window.getComputedStyle(el);
                const r = el.getBoundingClientRect();
                return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0;
              }).map(el => {
                const r = el.getBoundingClientRect();
                return { aria: el.getAttribute('aria-label') || el.innerText.trim(), w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10 };
              });
            }""")
        assert (
            len(cache_triggers) >= 3
        ), f"expected cache + stats triggers, got {cache_triggers}"
        for rect in cache_triggers:
            assert (
                rect["w"] >= 24 and rect["h"] >= 24
            ), f"inline_confirm trigger too small: {rect}"

        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.showClearHotCacheConfirm = true;
              d.showClearSsdCacheConfirm = true;
              d.showClearStatsConfirm = true;
            }""")
        page.wait_for_timeout(150)
        confirm_res = page.evaluate(AUDIT_TARGETS_JS)
        assert not confirm_res[
            "undersized"
        ], f"status[inline_confirm open] undersized: {confirm_res['undersized']}"
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.showClearHotCacheConfirm = false;
              d.showClearSsdCacheConfirm = false;
              d.showClearStatsConfirm = false;
            }""")

        # Models -> Downloader subtab (completed download queue copy button: default + copied states)
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.mainTab = 'models';
              d.modelsTab = 'downloader';
              d.downloaderSource = 'hf';
              if (!d.hfTasks || !d.hfTasks.length) {
                d.hfTasks = [
                  {
                    task_id: 'dl-completed-1',
                    repo_id: 'mlx-community/Qwen2.5-7B-Instruct-4bit',
                    status: 'completed',
                    progress: 100,
                    total_size: 4500000000
                  }
                ];
              }
            }""")
        page.wait_for_function(
            "() => (document.querySelector('[x-data]')._x_dataStack[0].hfTasks || []).length > 0"
        )
        page.wait_for_timeout(150)
        downloader_res = page.evaluate(AUDIT_TARGETS_JS)
        assert not downloader_res[
            "undersized"
        ], f"models[downloader] undersized: {downloader_res['undersized']}"
        copy_btn_selector = "button[x-show=\"task.status === 'completed'\"]"
        copy_rect_default = page.evaluate(f"""() => {{
              const btn = Array.from(document.querySelectorAll({copy_btn_selector!r})).find(el => {{
                const s = window.getComputedStyle(el);
                const r = el.getBoundingClientRect();
                return s.display !== 'none' && r.width > 0 && r.height > 0;
              }});
              if (!btn) return null;
              const r = btn.getBoundingClientRect();
              return {{ w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10 }};
            }}""")
        assert (
            copy_rect_default is not None
        ), "expected visible completed-queue copy button"
        assert (
            copy_rect_default["w"] >= 24 and copy_rect_default["h"] >= 24
        ), f"completed-queue copy button too small (default): {copy_rect_default}"
        page.evaluate(f"""() => {{
              const btn = Array.from(document.querySelectorAll({copy_btn_selector!r})).find(el => {{
                const s = window.getComputedStyle(el);
                const r = el.getBoundingClientRect();
                return s.display !== 'none' && r.width > 0 && r.height > 0;
              }});
              if (btn) btn.click();
            }}""")
        page.wait_for_timeout(100)
        copy_rect_copied = page.evaluate(f"""() => {{
              const btn = Array.from(document.querySelectorAll({copy_btn_selector!r})).find(el => {{
                const s = window.getComputedStyle(el);
                const r = el.getBoundingClientRect();
                return s.display !== 'none' && r.width > 0 && r.height > 0;
              }});
              if (!btn) return null;
              const r = btn.getBoundingClientRect();
              return {{ w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10 }};
            }}""")
        assert copy_rect_copied is not None
        assert (
            copy_rect_copied["w"] >= 24 and copy_rect_copied["h"] >= 24
        ), f"completed-queue copy button too small (copied): {copy_rect_copied}"

        # Model Settings modal: Reset to model default button
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.mainTab = 'models';
              d.modelsTab = 'manager';
              d.selectedModel = d.models[0];
              d.modelSettings = Object.assign({}, d.modelSettings || {}, {
                thinking_default: false,
                enable_thinking: true
              });
              d.showModelSettingsModal = true;
            }""")
        page.wait_for_timeout(200)
        modal_res = page.evaluate(AUDIT_TARGETS_JS)
        assert not modal_res[
            "undersized"
        ], f"model_settings modal undersized: {modal_res['undersized']}"
        reset_rect = page.evaluate("""() => {
              const btn = document.querySelector('button[\\\\@click="modelSettings.enable_thinking = null"]');
              if (!btn) return null;
              const r = btn.getBoundingClientRect();
              return { w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10 };
            }""")
        assert (
            reset_rect is not None and reset_rect["h"] >= 24
        ), f"Reset to model default button too small: {reset_rect}"
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.showModelSettingsModal = false;
            }""")
        page.wait_for_timeout(100)

        # Settings -> Models subtab (Default radio, Status, Copy buttons)
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.mainTab = 'settings';
              d.settingsTab = 'models';
            }""")
        page.wait_for_timeout(150)
        settings_models = page.evaluate(AUDIT_TARGETS_JS)
        assert not settings_models[
            "undersized"
        ], f"settings[models] undersized: {settings_models['undersized']}"

        # Models -> Uploader subtab (Cancel & Remove buttons)
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.mainTab = 'models';
              d.modelsSubTab = 'uploader';
              d.uploadTasks = [
                { task_id: 't1', model_name: 'demo', repo_id: 'u/demo', status: 'uploading', progress: 50, started_at: 1700000000 },
                { task_id: 't2', model_name: 'done', repo_id: 'u/done', status: 'completed', progress: 100, started_at: 1700000000 }
              ];
            }""")
        page.wait_for_timeout(150)
        uploader = page.evaluate(AUDIT_TARGETS_JS)
        assert not uploader[
            "undersized"
        ], f"models[uploader] undersized: {uploader['undersized']}"

        # Toast dismiss button
        page.evaluate(
            "() => window.omlxToast('info', 'Target size verification toast', { duration: 30000 })"
        )
        page.wait_for_timeout(100)
        toast_rect = page.evaluate("""() => {
              const btn = document.querySelector('#omlx-toast-stack button');
              if (!btn) return null;
              const r = btn.getBoundingClientRect();
              return { w: r.width, h: r.height };
            }""")
        assert toast_rect is not None
        assert (
            toast_rect["w"] >= 24 and toast_rect["h"] >= 24
        ), f"toast dismiss too small: {toast_rect}"

        # Chat page (timeline dots, attachment remove buttons, profile rename/delete/confirm)
        page.goto(f"{webui_server_url}/admin/chat", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data=\"chatApp()\"]')?._x_dataStack"
        )
        page.evaluate("""() => {
              const d = document.querySelector('[x-data="chatApp()"]')._x_dataStack[0];
              d.messages = [
                { id: 'm1', role: 'user', content: 'Hello world' },
                { id: 'm2', role: 'assistant', content: 'Hi there!' },
              ];
              d.uploadImages = [{ id: 'i1', base64: 'data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=' }];
              d.uploadDocuments = [{ id: 'd1', filename: 'prompt_bench.json', base64: 'abc' }];
              d.uploadAudio = { filename: 'sample.wav', size: 1024 };
              d.rightSidebarOpen = true;
              d.promptProfiles = [{ name: 'System Default' }, { name: 'Coding Helper' }];
              d.activePromptProfile = 'Coding Helper';
              d.profileDeleteConfirm = 'Coding Helper';
              d.chatLoadError = 'Storage temporarily unavailable';
              d.chatLoadFailedId = 'chat-42';
              d.legacyMigrationError = 'Legacy migration failed';
            }""")
        page.wait_for_timeout(150)
        page.evaluate("""() => {
              const d = document.querySelector('[x-data="chatApp()"]')._x_dataStack[0];
              d.computeTimelineDots();
            }""")
        page.wait_for_timeout(100)
        chat_res = page.evaluate(AUDIT_TARGETS_JS)
        assert not chat_res["undersized"], f"chat undersized: {chat_res['undersized']}"

        # Switch right drawer to Chat settings tab and verify .svg-allow-switch toggles >= 24x24
        page.evaluate("""() => {
              const d = document.querySelector('[x-data="chatApp()"]')._x_dataStack[0];
              d.rightSidebarTab = 'chat';
            }""")
        page.wait_for_timeout(150)
        chat_settings_res = page.evaluate(AUDIT_TARGETS_JS)
        assert not chat_settings_res[
            "undersized"
        ], f"chat[settings drawer] undersized: {chat_settings_res['undersized']}"
        switch_rects = page.evaluate(
            """() => Array.from(document.querySelectorAll('button.svg-allow-switch')).map(b => {
              const r = b.getBoundingClientRect();
              return { aria: b.getAttribute('aria-label') || '', w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10 };
            })"""
        )
        assert (
            len(switch_rects) == 2
        ), f"expected 2 chat settings switches, got {switch_rects}"
        for rect in switch_rects:
            assert (
                rect["w"] >= 24 and rect["h"] >= 24
            ), f"chat settings switch too small: {rect}"

        # Verify chatLoadError and legacyMigrationError dismiss buttons >= 24x24 and restore focus
        for err_var in ("chatLoadError", "legacyMigrationError"):
            dismiss_info = page.evaluate(f"""() => {{
                  const banner = document.querySelector('[x-show="{err_var}"]');
                  if (!banner) return null;
                  const btns = Array.from(banner.querySelectorAll('button'));
                  const dismiss = btns[btns.length - 1];
                  if (!dismiss) return null;
                  const r = dismiss.getBoundingClientRect();
                  return {{ w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10 }};
                }}""")
            assert dismiss_info is not None, f"missing dismiss button for {err_var}"
            assert (
                dismiss_info["w"] >= 24 and dismiss_info["h"] >= 24
            ), f"{err_var} dismiss button too small: {dismiss_info}"
            page.evaluate(f"""() => {{
                  const banner = document.querySelector('[x-show="{err_var}"]');
                  const btns = Array.from(banner.querySelectorAll('button'));
                  btns[btns.length - 1].click();
                }}""")
            page.wait_for_timeout(150)
            after_dismiss = page.evaluate(f"""() => {{
                  const d = document.querySelector('[x-data="chatApp()"]')._x_dataStack[0];
                  const active = document.activeElement;
                  return {{
                    val: d[{err_var!r}],
                    activeTag: active ? active.tagName.toLowerCase() : null,
                    activeId: active ? (active.id || '') : '',
                  }};
                }}""")
            assert after_dismiss["val"] == "", f"{err_var} was not cleared on dismiss"
            assert after_dismiss["activeTag"] not in (
                None,
                "body",
                "html",
            ), f"{err_var} dismiss did not restore focus: {after_dismiss}"

        # Verify timeline dot buttons explicitly
        dot_rects = page.evaluate(
            """() => Array.from(document.querySelectorAll('button')).filter(b => b.querySelector('.timeline-dot')).map(b => {
              const r = b.getBoundingClientRect();
              return { w: Math.round(r.width), h: Math.round(r.height) };
            })"""
        )
        assert dot_rects, "expected timeline dot buttons to render"
        for rect in dot_rects:
            assert (
                rect["w"] >= 24 and rect["h"] >= 24
            ), f"timeline dot too small: {rect}"

        # Verify attachment remove buttons (image, document, audio) even when unhovered
        remove_rects = page.evaluate(
            """() => Array.from(document.querySelectorAll('button')).filter(b => {
              const click = b.getAttribute('@click') || '';
              return click.startsWith('removeImage') || click.startsWith('removeDocument') || click.startsWith('removeAudio');
            }).map(b => {
              const r = b.getBoundingClientRect();
              return { click: b.getAttribute('@click'), w: Math.round(r.width), h: Math.round(r.height) };
            })"""
        )
        assert (
            len(remove_rects) == 3
        ), f"expected 3 attachment remove buttons, got {remove_rects}"
        for rect in remove_rects:
            assert (
                rect["w"] >= 24 and rect["h"] >= 24
            ), f"attachment remove too small: {rect}"
    finally:
        page.close()


@pytest.mark.integration
def test_narrow_320px_viewport_has_zero_horizontal_overflow(
    browser, webui_server_url: str
):
    page = browser.new_page(viewport={"width": 320, "height": 568})
    try:
        # 1. /admin/ in setup mode at 320x568
        _API_KEY_STATE["key"] = ""
        try:
            page.goto(f"{webui_server_url}/admin/", wait_until="domcontentloaded")
            page.wait_for_function("() => !!document.querySelector('#setup_api_key')")
            page.wait_for_timeout(150)
            setup_metrics = page.evaluate("""() => {
                  const controls = [
                    document.querySelector('#setup_api_key'),
                    ...Array.from(document.querySelectorAll('#setup_api_key ~ button, #setup_copy_api_key')),
                  ].filter(Boolean);
                  return {
                    innerWidth: window.innerWidth,
                    scrollWidth: document.documentElement.scrollWidth,
                    count: controls.length,
                    rects: controls.map(el => {
                      const r = el.getBoundingClientRect();
                      return {
                        id: el.id || el.getAttribute('aria-label') || el.tagName,
                        left: Math.round(r.left * 10) / 10,
                        right: Math.round(r.right * 10) / 10,
                        w: Math.round(r.width * 10) / 10,
                        h: Math.round(r.height * 10) / 10,
                      };
                    }),
                  };
                }""")
            assert (
                setup_metrics["scrollWidth"] <= setup_metrics["innerWidth"]
            ), f"setup page overflows at 320px: {setup_metrics}"
            assert (
                setup_metrics["count"] == 4
            ), f"expected 4 setup API key controls, got {setup_metrics}"
            for rect in setup_metrics["rects"]:
                assert (
                    rect["right"] <= 320.5 and rect["left"] >= -0.5
                ), f"setup control overflows 320px viewport: {rect}"
                assert (
                    rect["w"] >= 24 and rect["h"] >= 24
                ), f"setup control undersized at 320px: {rect}"
            setup_clipped = page.evaluate(AUDIT_CLIPPING_JS, "main input, main button")
            assert not setup_clipped, f"setup controls clipped: {setup_clipped}"
        finally:
            _API_KEY_STATE["key"] = "test-key"

        # 2. Dashboard tabs at 320x568
        page.goto(f"{webui_server_url}/admin/dashboard", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data]')?._x_dataStack"
        )

        for tab in ("status", "cluster", "models", "settings", "logs", "bench"):
            page.evaluate(
                f"() => {{ document.querySelector('[x-data]')._x_dataStack[0].mainTab = '{tab}'; }}"
            )
            page.wait_for_timeout(150)
            metrics = page.evaluate(
                "() => ({ innerWidth: window.innerWidth, scrollWidth: document.documentElement.scrollWidth })"
            )
            assert (
                metrics["scrollWidth"] <= metrics["innerWidth"]
            ), f"dashboard[{tab}] overflows at 320px: {metrics}"

        # Status tab with cache clear confirms open at 320x568
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.mainTab = 'status';
              d.showClearHotCacheConfirm = true;
              d.showClearSsdCacheConfirm = true;
            }""")
        page.wait_for_timeout(150)
        status_confirm_320 = page.evaluate(AUDIT_TARGETS_JS)
        assert (
            status_confirm_320["scrollWidth"] <= status_confirm_320["innerWidth"]
        ), f"status confirm overflows at 320px: {status_confirm_320}"
        assert not status_confirm_320[
            "undersized"
        ], f"status confirm undersized at 320px: {status_confirm_320['undersized']}"
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.showClearHotCacheConfirm = false;
              d.showClearSsdCacheConfirm = false;
            }""")

        # 3. Settings -> Theme tab (Custom Theme Editor) at 320x568
        page.evaluate("""async () => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              await d.setSettingsTab('theme');
            }""")
        page.wait_for_function(
            "() => document.querySelectorAll('input[id^=\"theme-token-\"]').length >= 46"
        )
        page.wait_for_timeout(150)
        theme_metrics = page.evaluate("""() => {
              const inputs = Array.from(document.querySelectorAll('input[id^="theme-token-"]'));
              const labels = Array.from(document.querySelectorAll('.theme-mode-cell__label'));
              const hiddenHeadCells = Array.from(
                document.querySelectorAll('.theme-token-row--head > .theme-mode-cell')
              ).filter(el => window.getComputedStyle(el).display === 'none');
              return {
                innerWidth: window.innerWidth,
                scrollWidth: document.documentElement.scrollWidth,
                tokenInputCount: inputs.length,
                visibleModeLabels: labels.filter(el => window.getComputedStyle(el).display !== 'none').length,
                hiddenHeadCellsCount: hiddenHeadCells.length,
                maxInputRight: Math.max(...inputs.map(el => el.getBoundingClientRect().right)),
              };
            }""")
        assert (
            theme_metrics["scrollWidth"] <= theme_metrics["innerWidth"]
        ), f"settings[theme] overflows at 320px: {theme_metrics}"
        assert (
            theme_metrics["tokenInputCount"] == 46
        ), f"expected 46 theme token inputs (23 light + 23 dark), got {theme_metrics}"
        assert (
            theme_metrics["visibleModeLabels"] == 46
        ), f"expected 46 visible per-cell mode labels at 320px, got {theme_metrics}"
        assert (
            theme_metrics["hiddenHeadCellsCount"] > 0
        ), f"expected two-column mode headers to hide at 320px: {theme_metrics}"
        assert (
            theme_metrics["maxInputRight"] <= 320.5
        ), f"theme token input exceeds 320px: {theme_metrics}"
        theme_clipped = page.evaluate(
            AUDIT_CLIPPING_JS,
            ".theme-editor button, .theme-editor label.theme-swatch, .theme-editor__aside label, input[id^='theme-token-']",
        )
        assert not theme_clipped, f"theme editor controls clipped: {theme_clipped}"
        theme_targets = page.evaluate(AUDIT_TARGETS_JS)
        visible_undersized = [
            item
            for item in theme_targets["undersized"]
            if "sr-only" not in item["cls"].split()
        ]
        assert (
            not visible_undersized
        ), f"settings[theme] undersized at 320px: {visible_undersized}"

        # 4. Populated Logs tab at 320x568 + virtual scroll + resize sync
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.mainTab = 'logs';
            }""")
        page.wait_for_function("() => document.querySelectorAll('.log-row').length > 0")
        page.wait_for_timeout(200)
        log_metrics = page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              const head = document.querySelector('.log-head');
              const rows = Array.from(document.querySelectorAll('.log-row'));
              const msgs = Array.from(document.querySelectorAll('.log-message'));
              return {
                innerWidth: window.innerWidth,
                scrollWidth: document.documentElement.scrollWidth,
                logRowHeight: d.logRowHeight,
                headScrollWidth: head ? head.scrollWidth : null,
                headClientWidth: head ? head.clientWidth : null,
                rowOverflows: rows
                  .filter(r => r.scrollWidth > r.clientWidth + 1)
                  .map(r => ({ sw: r.scrollWidth, cw: r.clientWidth })),
                minMessageWidth: msgs.length
                  ? Math.min(...msgs.map(m => Math.round(m.getBoundingClientRect().width)))
                  : 0,
              };
            }""")
        assert (
            log_metrics["scrollWidth"] <= log_metrics["innerWidth"]
        ), f"logs overflows at 320px: {log_metrics}"
        assert (
            log_metrics["headScrollWidth"] is not None
            and log_metrics["headScrollWidth"] <= log_metrics["headClientWidth"] + 1
        ), f".log-head overflows at 320px: {log_metrics}"
        assert not log_metrics[
            "rowOverflows"
        ], f".log-row overflows at 320px: {log_metrics}"
        assert (
            log_metrics["minMessageWidth"] >= 120
        ), f".log-message narrower than 120px at 320px: {log_metrics}"
        assert (
            log_metrics["logRowHeight"] == 56
        ), f"expected logRowHeight=56 at 320px, got {log_metrics}"

        # Scroll vertically and confirm no overlapping rows
        overlap_check = page.evaluate("""() => {
              const vp = document.querySelector('.log-viewport');
              vp.scrollTop = 280;
              vp.dispatchEvent(new Event('scroll'));
              return vp.scrollTop;
            }""")
        assert overlap_check >= 200
        page.wait_for_timeout(150)
        row_rects = page.evaluate("""() => {
              return Array.from(document.querySelectorAll('.log-row'))
                .map(r => {
                  const b = r.getBoundingClientRect();
                  return { top: Math.round(b.top * 10) / 10, bottom: Math.round(b.bottom * 10) / 10 };
                })
                .sort((a, b) => a.top - b.top);
            }""")
        assert len(row_rects) >= 4, f"expected >=4 visible log rows, got {row_rects}"
        for prev, curr in zip(row_rects, row_rects[1:]):
            assert (
                prev["bottom"] <= curr["top"] + 0.5
            ), f"overlapping log rows after scroll: {prev} vs {curr}"

        # Resize across 640px breakpoint and confirm logRowHeight adapts
        page.set_viewport_size({"width": 1280, "height": 800})
        page.wait_for_timeout(200)
        desktop_row_height = page.evaluate(
            "() => document.querySelector('[x-data]')._x_dataStack[0].logRowHeight"
        )
        assert (
            desktop_row_height == 30
        ), f"expected logRowHeight=30 after resize to 1280px, got {desktop_row_height}"
        page.set_viewport_size({"width": 320, "height": 568})
        page.wait_for_timeout(200)
        mobile_row_height = page.evaluate(
            "() => document.querySelector('[x-data]')._x_dataStack[0].logRowHeight"
        )
        assert (
            mobile_row_height == 56
        ), f"expected logRowHeight=56 after resize back to 320px, got {mobile_row_height}"

        # Open Model Detail modal at 320x568
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.mainTab = 'models';
              d.hfModelDetail = {
                repo_id: 'mlx-community/Qwen2.5-7B-Instruct-4bit',
                size: 4500000000,
                size_formatted: '4.5 GB',
                downloads: 12000,
                likes: 420,
                files: []
              };
            }""")
        page.wait_for_timeout(200)
        modal_metrics = page.evaluate("""() => {
              const dlg = document.querySelector('dialog[open]');
              const card = dlg ? dlg.querySelector('.max-w-\\\\[800px\\\\]') : null;
              return {
                innerWidth: window.innerWidth,
                scrollWidth: document.documentElement.scrollWidth,
                modalWidth: card ? Math.round(card.getBoundingClientRect().width) : null,
              };
            }""")
        assert (
            modal_metrics["scrollWidth"] <= modal_metrics["innerWidth"]
        ), f"Model Detail modal overflows at 320px: {modal_metrics}"
        assert (
            modal_metrics["modalWidth"] is not None
            and modal_metrics["modalWidth"] <= 320
        ), f"Model Detail modal card exceeds 320px: {modal_metrics}"

        # Chat at 320x568 with open right drawer and populated composer toolbar
        page.goto(f"{webui_server_url}/admin/chat", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data]')?._x_dataStack"
        )
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.messages = [{ role: 'user', content: 'Test narrow reflow' }];
              d.uploadDocuments = [{ id: 'd1', filename: 'prompt_bench.json', base64: 'abc' }];
              d.rightSidebarOpen = true;
              d.rightSidebarTab = 'chat';
              d.promptProfiles = [{ name: 'System Default' }, { name: 'Coding Helper' }];
              d.activePromptProfile = 'Coding Helper';
              d.chatLoadError = 'Storage unavailable';
              d.chatLoadFailedId = 'chat-42';
              d.legacyMigrationError = 'Migration failed';
            }""")
        page.wait_for_timeout(150)
        chat_metrics = page.evaluate(
            "() => ({ innerWidth: window.innerWidth, scrollWidth: document.documentElement.scrollWidth })"
        )
        assert (
            chat_metrics["scrollWidth"] <= chat_metrics["innerWidth"]
        ), f"chat overflows at 320px: {chat_metrics}"

        # Verify chat settings switches remain >= 24x24 at mobile width
        mobile_switch_rects = page.evaluate(
            """() => Array.from(document.querySelectorAll('button.svg-allow-switch')).map(b => {
              const r = b.getBoundingClientRect();
              return { aria: b.getAttribute('aria-label') || '', w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10 };
            })"""
        )
        assert len(mobile_switch_rects) == 2
        for rect in mobile_switch_rects:
            assert (
                rect["w"] >= 24 and rect["h"] >= 24
            ), f"chat settings switch too small at 320px: {rect}"
    finally:
        page.close()
