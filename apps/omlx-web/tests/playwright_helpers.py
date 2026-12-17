# SPDX-License-Identifier: Apache-2.0
"""Shared Playwright browser launcher for omlx-web integration tests."""

import sys


def launch_chromium(driver):
    """Launch Playwright's bundled Chromium with Linux CI-safe flags."""
    launch_kwargs: dict[str, object] = {"headless": True}
    if sys.platform.startswith("linux"):
        launch_kwargs["args"] = ["--no-sandbox", "--disable-gpu"]
    return driver.chromium.launch(**launch_kwargs)
