# SPDX-License-Identifier: Apache-2.0
"""Shared Playwright browser launcher and failure-artifact helper for omlx-web tests."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

# Test-harness-only env var (not a production server flag).
ARTIFACT_DIR_ENV = "OMLX" + "_PW_ARTIFACT_DIR"
_NON_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def launch_chromium(driver: Any) -> Any:
    """Launch Playwright's bundled Chromium with Linux CI-safe flags."""
    launch_kwargs: dict[str, object] = {"headless": True}
    if sys.platform.startswith("linux"):
        launch_kwargs["args"] = ["--no-sandbox", "--disable-gpu"]
    return driver.chromium.launch(**launch_kwargs)


def _artifact_dir() -> Path | None:
    raw = os.environ.get(ARTIFACT_DIR_ENV, "").strip()
    return Path(raw) if raw else None


def _sanitize_stem(raw: str) -> str:
    cleaned = _NON_SAFE_CHARS.sub("_", raw).strip("._-")
    if not cleaned:
        return "playwright_test"
    return cleaned[:160]


def _resolve_artifact_stem(name: str | None, request: Any | None) -> str:
    if name:
        return _sanitize_stem(name)
    if request is not None and getattr(request, "node", None) is not None:
        return _sanitize_stem(str(request.node.nodeid))
    current_test = os.environ.get("PYTEST_CURRENT_TEST", "")
    if current_test:
        return _sanitize_stem(current_test.split(" (", 1)[0])
    return "playwright_test"


def _unique_stem(out_dir: Path, base_stem: str) -> str:
    candidate = base_stem
    counter = 2
    while (out_dir / f"{candidate}.png").exists() or (
        out_dir / f"{candidate}.zip"
    ).exists():
        candidate = f"{base_stem}_{counter}"
        counter += 1
    return candidate


@contextmanager
def traced_page(
    browser: Any,
    *,
    name: str | None = None,
    request: Any | None = None,
    **context_kwargs: Any,
) -> Iterator[Any]:
    """Open a Playwright context/page and save screenshot + trace on failure.

    When ``ARTIFACT_DIR_ENV`` is set in the environment, Playwright tracing is
    started with screenshots, snapshots, and sources enabled. If an exception
    propagates out of the ``with`` block (or if ``request.session.testsfailed``
    increased while yielded from a pytest fixture), a full-page PNG screenshot
    and trace zip are written to that directory. Traces are discarded on
    passing tests.
    """
    out_dir = _artifact_dir()
    failed_before = (
        int(request.session.testsfailed)
        if request is not None and getattr(request, "session", None) is not None
        else None
    )

    context = browser.new_context(**context_kwargs)
    tracing_started = False
    page: Any = None
    exc_occurred = False
    try:
        if out_dir is not None:
            context.tracing.start(screenshots=True, snapshots=True, sources=True)
            tracing_started = True
        page = context.new_page()
        yield page
    except BaseException:
        exc_occurred = True
        raise
    finally:
        fixture_failed = (
            request is not None
            and failed_before is not None
            and int(request.session.testsfailed) > failed_before
        )
        failed = exc_occurred or fixture_failed

        if tracing_started:
            if failed and out_dir is not None:
                try:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    stem = _unique_stem(out_dir, _resolve_artifact_stem(name, request))
                    if page is not None:
                        with suppress(Exception):
                            page.screenshot(
                                path=str(out_dir / f"{stem}.png"), full_page=True
                            )
                    context.tracing.stop(path=str(out_dir / f"{stem}.zip"))
                except Exception:
                    with suppress(Exception):
                        context.tracing.stop()
            else:
                with suppress(Exception):
                    context.tracing.stop()

        if page is not None:
            with suppress(Exception):
                page.close()
        with suppress(Exception):
            context.close()
