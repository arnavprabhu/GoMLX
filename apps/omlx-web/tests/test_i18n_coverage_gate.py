"""Automated i18n CI gate: sparse catalogs, coverage floors, and template checks."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

from fastapi import Request
from omlx_web import routes as webui

WEB_ROOT = Path(__file__).resolve().parents[1]
I18N_DIR = WEB_ROOT / "omlx_web" / "i18n"
TEMPLATES_DIR = WEB_ROOT / "omlx_web" / "templates"
STATIC_JS_DIR = WEB_ROOT / "omlx_web" / "static" / "js"

# Baseline minimum coverage percentages (integer %) per locale.
# Complete locales must never drop below COMPLETE_COVERAGE_THRESHOLD (85%).
# Partial locales must never drop below their established baseline floor.
COMPLETE_LOCALES = ("en", "zh", "it", "de", "cs")
PARTIAL_LOCALE_FLOORS: dict[str, int] = {
    "ko": 55,
    "zh-TW": 54,
    "ru": 54,
    "pt-BR": 50,
    "es": 48,
    "fr": 47,
    "ja": 47,
}


def _load_normalize_module():
    spec = importlib.util.spec_from_file_location(
        "normalize_i18n", WEB_ROOT / "normalize_i18n.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_json(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_all_supported_locales_have_zero_missing_keys_at_runtime():
    en_data = _read_json(I18N_DIR / "en.json")
    assert len(en_data) >= 2537
    en_keys = set(en_data.keys())

    assert set(webui.SUPPORTED_LANGUAGES) == set(COMPLETE_LOCALES) | set(
        PARTIAL_LOCALE_FLOORS
    )

    for lang in webui.SUPPORTED_LANGUAGES:
        loaded = webui._load_locale(lang)
        missing = en_keys - set(loaded.keys())
        assert not missing, f"Locale {lang!r} missing keys at runtime: {sorted(missing)[:5]}"


def test_non_english_catalogs_are_sparse_and_have_no_english_prose_backfills():
    normalize_mod = _load_normalize_module()
    en_data = _read_json(I18N_DIR / "en.json")
    en_keys = set(en_data.keys())

    for lang in webui.SUPPORTED_LANGUAGES:
        if lang == "en":
            continue
        catalog = _read_json(I18N_DIR / f"{lang}.json")
        stale = set(catalog.keys()) - en_keys
        assert not stale, f"{lang}.json contains stale keys not in en.json: {sorted(stale)[:5]}"

        backfilled = [
            key
            for key, value in catalog.items()
            if normalize_mod.is_verbatim_english_prose(key, value, en_data[key])
        ]
        assert not backfilled, (
            f"{lang}.json contains {len(backfilled)} verbatim English multi-word prose "
            f"entries outside the allowlist (e.g. {backfilled[:5]}). Run normalize_i18n.py."
        )


def test_locale_coverage_meets_complete_threshold_and_baseline_floors():
    coverage = webui._compute_locale_coverage()

    for lang in COMPLETE_LOCALES:
        info = coverage[lang]
        assert info["percent"] >= webui.COMPLETE_COVERAGE_THRESHOLD, (
            f"Complete locale {lang!r} dropped to {info['percent']}% "
            f"(floor {webui.COMPLETE_COVERAGE_THRESHOLD}%)"
        )
        assert info["complete"] is True

    for lang, floor in PARTIAL_LOCALE_FLOORS.items():
        info = coverage[lang]
        assert info["percent"] >= floor, (
            f"Partial locale {lang!r} dropped to {info['percent']}% (floor {floor}%)"
        )
        assert info["complete"] is False


def test_normalize_i18n_keeps_catalogs_sparse_and_prunes_stale_and_english_prose(tmp_path):
    normalize_mod = _load_normalize_module()

    en_payload = {
        "greeting": "Hello world",
        "technical": "OpenAI API",
        "untranslated_prose": "This sentence was never translated",
        "missing_key": "Brand new feature label",
    }
    ja_payload = {
        "greeting": "こんにちは世界",
        "technical": "OpenAI API",
        "untranslated_prose": "This sentence was never translated",
        "stale_removed_key": "古いキー",
    }
    (tmp_path / "en.json").write_text(
        json.dumps(en_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (tmp_path / "ja.json").write_text(
        json.dumps(ja_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary = normalize_mod.normalize(tmp_path)
    result = _read_json(tmp_path / "ja.json")

    assert result == {
        "greeting": "こんにちは世界",
        "technical": "OpenAI API",
    }
    assert "stale_removed_key" not in result
    assert "untranslated_prose" not in result
    assert "missing_key" not in result
    assert summary["ja"]["removed_stale"] == 1
    assert summary["ja"]["pruned_english"] == 1
    assert summary["ja"]["omitted"] == 2


def test_audited_templates_and_scripts_have_no_hardcoded_english_regressions():
    en_data = _read_json(I18N_DIR / "en.json")

    active_models = (TEMPLATES_DIR / "dashboard" / "blocks" / "_active_models.html").read_text(
        encoding="utf-8"
    )
    for forbidden in ("'Loading'", "+ ' left'", "+ ' PP'", "'draft scored '", "'selected '"):
        assert forbidden not in active_models, f"Hardcoded {forbidden!r} in _active_models.html"
    for expected_key in (
        "status.active_models.loading",
        "status.active_models.prefill_short",
        "status.active_models.remaining_approx",
        "status.active_models.remaining",
        "status.active_models.draft_scored",
        "status.active_models.selected_tokens",
        "status.active_models.tok_unit",
        "status.active_models.tok_per_sec",
    ):
        assert expected_key in active_models
        assert expected_key in en_data

    models_html = (TEMPLATES_DIR / "dashboard" / "_models.html").read_text(encoding="utf-8")
    for forbidden in (
        ">W6S — Beats FP8 (GS=128)<",
        ">W8S — Max Quality &amp; Prefill<",
        ">Hybrid W6/W4<",
        ">Hybrid W8/W4<",
        ">MoE W6/W4 (SymSwitchLinear)<",
        ">MoE W8/W4 (SymSwitchLinear)<",
        ">W4S — Fastest Decode<",
        ">Dense W6S (Hybrid MLX MoE)<",
        ">Dense W8S (Hybrid MLX MoE)<",
    ):
        assert forbidden not in models_html, f"Hardcoded {forbidden!r} in _models.html"
    for preset in (
        "w6s",
        "w8s",
        "hybrid_w6_w4",
        "hybrid_w8_w4",
        "moe_w6_w4",
        "moe_w8_w4",
        "w4s",
        "dense_w6s",
        "dense_w8s",
    ):
        key = f"models.oq.sym_preset.{preset}"
        assert key in models_html
        assert key in en_data

    modal_html = (TEMPLATES_DIR / "dashboard" / "_modal_model_settings.html").read_text(
        encoding="utf-8"
    )
    assert "'Fetch latest presets from omlx.ai'" not in modal_html
    assert "modal.model_settings.profiles.refresh_tooltip" in modal_html
    assert "modal.model_settings.profiles.refresh_tooltip" in en_data

    dashboard_js = (STATIC_JS_DIR / "dashboard.js").read_text(encoding="utf-8")
    for forbidden in (
        "'GoMLX W6S (Beats FP8)'",
        "'GoMLX W8S (Max Quality)'",
        "'GoMLX Hybrid W6/W4'",
        "'GoMLX Hybrid W8/W4'",
        "'GoMLX MoE W6/W4 (Switch)'",
        "'GoMLX MoE W8/W4 (Switch)'",
        "'GoMLX W4S (Fastest)'",
        "'GoMLX Dense W6S (Hybrid MoE)'",
        "'GoMLX Dense W8S (Hybrid MoE)'",
    ):
        assert forbidden not in dashboard_js, f"Hardcoded {forbidden!r} in dashboard.js"
    assert "models.oq.sym_preset_short." in dashboard_js
    for preset in (
        "w6s",
        "w8s",
        "hybrid_w6_w4",
        "hybrid_w8_w4",
        "moe_w6_w4",
        "moe_w8_w4",
        "w4s",
        "dense_w6s",
        "dense_w8s",
    ):
        assert f"models.oq.sym_preset_short.{preset}" in en_data

    chat_html = (TEMPLATES_DIR / "chat.html").read_text(encoding="utf-8")
    for forbidden in (
        "let baseName = 'New Profile'",
        "'Transcription stream ended without a result'",
        "'Realtime transcription error'",
        "'Realtime transcription connection closed'",
    ):
        assert forbidden not in chat_html, f"Hardcoded {forbidden!r} in chat.html"
    for expected_key in (
        "chat.profile_new_default",
        "chat.error.transcription_empty_stream",
        "chat.error.realtime_transcription_failed",
        "chat.error.realtime_transcription_closed",
    ):
        assert expected_key in chat_html
        assert expected_key in en_data


def _render_settings_for_locale(lang: str) -> str:
    prev_t = webui.templates.env.globals["t"]
    prev_json = webui.templates.env.globals["locale_json"]
    prev_lang = webui.templates.env.globals["current_lang"]
    try:
        locale = webui._load_locale(lang)
        webui.templates.env.globals["t"] = webui._make_t(locale)
        webui.templates.env.globals["locale_json"] = json.dumps(locale, ensure_ascii=False)
        webui.templates.env.globals["current_lang"] = lang
        webui._refresh_coverage_globals(lang)
        template = webui.templates.get_template("dashboard/_settings.html")
        scope = {"type": "http", "method": "GET", "path": "/admin/dashboard", "headers": []}
        return template.render({"request": Request(scope), "version": "0.0.0-test"})
    finally:
        webui.templates.env.globals["t"] = prev_t
        webui.templates.env.globals["locale_json"] = prev_json
        webui.templates.env.globals["current_lang"] = prev_lang
        webui._refresh_coverage_globals(prev_lang)


def test_settings_language_ui_groups_locales_and_renders_partial_notice():
    en_html = _render_settings_for_locale("en")
    assert '<optgroup label="Complete">' in en_html
    assert '<optgroup label="Partial (Community)">' in en_html
    coverage = webui._compute_locale_coverage()
    assert f"日本語 — {coverage['ja']['percent']}%" in en_html
    assert "Untranslated labels appear in English." not in en_html

    ja_html = _render_settings_for_locale("ja")
    assert '<optgroup label="完全対応">' in ja_html
    assert '<optgroup label="一部翻訳（コミュニティ）">' in ja_html
    assert f"日本語 — {coverage['ja']['percent']}%" in ja_html
    assert f"{coverage['ja']['percent']}%" in ja_html
    assert "未翻訳のラベルは英語で表示されます。" in ja_html


def test_routes_module_remains_decoupled_from_omlx():
    routes_source = (WEB_ROOT / "omlx_web" / "routes.py").read_text(encoding="utf-8")
    tree = ast.parse(routes_source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "omlx" and not alias.name.startswith("omlx.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "omlx" and not node.module.startswith("omlx.")
