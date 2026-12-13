# SPDX-License-Identifier: Apache-2.0
"""Contract tests for Global Settings sticky save bar and transactional integration saves."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_TEMPLATE = ROOT / "omlx_web/templates/dashboard/_settings.html"
APPLICATIONS_TEMPLATE = ROOT / "omlx_web/templates/dashboard/blocks/_applications.html"
EN_JSON = ROOT / "omlx_web/i18n/en.json"

REQUIRED_I18N_KEYS = {
    "settings.save.bar_label",
    "settings.save.discard",
    "settings.save.unsaved_badge",
    "settings.save.unsaved_generic",
    "settings.save.unsaved_one_in",
    "settings.save.unsaved_many_in",
    "settings.save.unsaved_dialog_title",
    "settings.save.unsaved_dialog_message",
    "settings.save.discard_and_leave",
    "settings.save.stay",
}


def test_settings_save_bar_and_integrations_node_ui():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    result = subprocess.run(
        [
            node,
            "--test",
            str(ROOT / "tests/settings_save_bar_and_integrations_ui.test.cjs"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_settings_save_bar_i18n_keys_exist_in_en_catalog():
    translations = json.loads(EN_JSON.read_text(encoding="utf-8"))
    missing = REQUIRED_I18N_KEYS - translations.keys()
    assert not missing, f"en.json is missing {sorted(missing)}"


def test_settings_templates_route_integrations_transactionally_and_batch_idle_timeout():
    settings_html = SETTINGS_TEMPLATE.read_text(encoding="utf-8")
    apps_html = APPLICATIONS_TEMPLATE.read_text(encoding="utf-8")

    assert "saveIntegrationSettings(" not in settings_html
    assert "saveIntegrationSettings(" not in apps_html
    assert settings_html.count("updateIntegrationSetting(") == 17
    assert "updateIntegrationSetting('openclaw_tools_profile'" in apps_html

    idle_start = settings_html.index("<!-- Idle Timeout -->")
    idle_end = settings_html.index("<!-- Cache Section -->")
    assert "saveGlobalSettings(" not in settings_html[idle_start:idle_end]

    assert 'class="settings-sticky-bar"' in settings_html
    assert 'class="settings-rail__dot"' in settings_html
