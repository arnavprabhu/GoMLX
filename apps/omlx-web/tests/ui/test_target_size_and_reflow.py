# SPDX-License-Identifier: Apache-2.0
"""Playwright geometry guards for WCAG 2.2 SC 2.5.8 (24px targets) and SC 1.4.10 (320px reflow).

Requires the optional ``playwright`` package with a Chromium browser; the module
skips when Playwright is not installed. Both tests are marked ``integration``
because they start the web UI server and drive a real browser.
"""

from __future__ import annotations

import shutil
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
            main_api_key=lambda: "test-key",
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


def _find_chromium_executable() -> str | None:
    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    for path in (
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    ):
        if path.is_file():
            return str(path)
    return None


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
    with sync_playwright() as p:
        launch_kwargs: dict = {"headless": True, "args": ["--no-sandbox"]}
        executable = _find_chromium_executable()
        if executable:
            launch_kwargs["executable_path"] = executable
        try:
            b = p.chromium.launch(**launch_kwargs)
        except Exception as exc:
            pytest.skip(f"Chromium unavailable for Playwright UI test: {exc}")
        yield b
        b.close()


@pytest.mark.integration
def test_all_views_meet_24px_minimum_target_size(browser, webui_server_url: str):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    try:
        # Login page
        page.goto(f"{webui_server_url}/admin/", wait_until="networkidle")
        login_res = page.evaluate(AUDIT_TARGETS_JS)
        assert not login_res[
            "undersized"
        ], f"login undersized: {login_res['undersized']}"

        # Dashboard tabs
        page.goto(f"{webui_server_url}/admin/dashboard", wait_until="networkidle")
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
        page.goto(f"{webui_server_url}/admin/chat", wait_until="networkidle")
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
            }""")
        page.wait_for_timeout(150)
        page.evaluate("""() => {
              const d = document.querySelector('[x-data="chatApp()"]')._x_dataStack[0];
              d.computeTimelineDots();
            }""")
        page.wait_for_timeout(100)
        chat_res = page.evaluate(AUDIT_TARGETS_JS)
        assert not chat_res["undersized"], f"chat undersized: {chat_res['undersized']}"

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
        # Dashboard tabs at 320x568
        page.goto(f"{webui_server_url}/admin/dashboard", wait_until="networkidle")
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
        page.goto(f"{webui_server_url}/admin/chat", wait_until="networkidle")
        page.wait_for_function(
            "() => !!document.querySelector('[x-data]')?._x_dataStack"
        )
        page.evaluate("""() => {
              const d = document.querySelector('[x-data]')._x_dataStack[0];
              d.messages = [{ role: 'user', content: 'Test narrow reflow' }];
              d.uploadDocuments = [{ id: 'd1', filename: 'prompt_bench.json', base64: 'abc' }];
              d.rightSidebarOpen = true;
              d.promptProfiles = [{ name: 'System Default' }, { name: 'Coding Helper' }];
              d.activePromptProfile = 'Coding Helper';
            }""")
        page.wait_for_timeout(150)
        chat_metrics = page.evaluate(
            "() => ({ innerWidth: window.innerWidth, scrollWidth: document.documentElement.scrollWidth })"
        )
        assert (
            chat_metrics["scrollWidth"] <= chat_metrics["innerWidth"]
        ), f"chat overflows at 320px: {chat_metrics}"
    finally:
        page.close()
