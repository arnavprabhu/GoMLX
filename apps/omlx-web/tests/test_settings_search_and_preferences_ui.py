# SPDX-License-Identifier: Apache-2.0
"""Contract tests for Global & Model Settings search and immediate preferences separation."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from jinja2.exceptions import UndefinedError

ROOT = Path(__file__).resolve().parents[1]
EN_JSON = ROOT / "omlx_web/i18n/en.json"
TEMPLATES_DIR = ROOT / "omlx_web/templates"

REQUIRED_I18N_KEYS = {
    "settings.save.saves_immediately",
    "settings.search.placeholder",
    "settings.search.aria_label",
    "settings.search.clear",
    "settings.search.empty_title",
    "settings.search.empty_hint",
    "settings.search.status_one",
    "settings.search.status_many",
    "settings.search.status_empty",
    "settings.search.status_switched_tab",
    "settings.search.status_cleared",
    "settings.preferences.heading",
    "settings.preferences.subtitle",
    "settings.preferences.saved_automatically",
    "settings.server_config.heading",
    "modal.model_settings.search.placeholder",
    "modal.model_settings.search.aria_label",
    "modal.model_settings.search.empty_title",
    "modal.model_settings.search.empty_hint",
}


def test_settings_search_and_preferences_node_ui():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    result = subprocess.run(
        [
            node,
            "--test",
            str(ROOT / "tests/settings_search_and_preferences_ui.test.cjs"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_settings_search_and_preferences_i18n_keys_exist_in_en_catalog():
    translations = json.loads(EN_JSON.read_text(encoding="utf-8"))
    missing = REQUIRED_I18N_KEYS - translations.keys()
    assert not missing, f"en.json is missing {sorted(missing)}"


def test_settings_search_ui_macros_render_accessible_markup_and_fail_fast():
    translations = json.loads(EN_JSON.read_text(encoding="utf-8"))
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        undefined=StrictUndefined,
    )
    env.globals["t"] = lambda key: translations.get(key, key)

    rendered = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{{ ui.settings_search_field('test-search', 'q', 'onInput()', 'onClear()', placeholder='Find...', aria_label='Find settings') }}"
        "{{ ui.settings_search_empty('isEmpty', 'None', 'hintExpr', 'onClear()') }}"
    ).render()
    assert 'id="test-search"' in rendered
    assert 'aria-label="Find settings"' in rendered
    assert 'class="settings-rail__search"' in rendered
    assert 'class="settings-rail__search-clear"' in rendered
    assert 'class="settings-search-empty"' in rendered
    assert 'aria-hidden="true"' in rendered

    with pytest.raises(UndefinedError):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{{ ui.settings_search_field('test-search', 'q', 'onInput()', 'onClear()') }}"
        ).render()
