"""Automated i18n CI gate: sparse catalogs, coverage floors, and template checks."""

from __future__ import annotations

import ast
import importlib.util
import json
from html.parser import HTMLParser
from pathlib import Path

from fastapi import Request
from markupsafe import Markup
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
    data: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
    return data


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
        assert (
            not missing
        ), f"Locale {lang!r} missing keys at runtime: {sorted(missing)[:5]}"


def test_non_english_catalogs_are_sparse_and_have_no_english_prose_backfills():
    normalize_mod = _load_normalize_module()
    en_data = _read_json(I18N_DIR / "en.json")
    en_keys = set(en_data.keys())

    for lang in webui.SUPPORTED_LANGUAGES:
        if lang == "en":
            continue
        catalog = _read_json(I18N_DIR / f"{lang}.json")
        stale = set(catalog.keys()) - en_keys
        assert (
            not stale
        ), f"{lang}.json contains stale keys not in en.json: {sorted(stale)[:5]}"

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
        assert (
            info["percent"] >= floor
        ), f"Partial locale {lang!r} dropped to {info['percent']}% (floor {floor}%)"
        assert info["complete"] is False


def test_normalize_i18n_keeps_catalogs_sparse_and_prunes_stale_and_english_prose(
    tmp_path,
):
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

    active_models = (
        TEMPLATES_DIR / "dashboard" / "blocks" / "_active_models.html"
    ).read_text(encoding="utf-8")
    for forbidden in (
        "'Loading'",
        "+ ' left'",
        "+ ' PP'",
        "'draft scored '",
        "'selected '",
    ):
        assert (
            forbidden not in active_models
        ), f"Hardcoded {forbidden!r} in _active_models.html"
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

    models_html = (TEMPLATES_DIR / "dashboard" / "_models.html").read_text(
        encoding="utf-8"
    )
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
    assert 'x-for="preset in symPresets"' in models_html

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
    assert "this.symPresetList().find(" in dashboard_js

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


def _render_template_for_locale(
    template_name: str, lang: str, extra_context: dict | None = None
) -> str:
    prev_t = webui.templates.env.globals["t"]
    prev_t_lang = webui.templates.env.globals["t_lang"]
    prev_t_html = webui.templates.env.globals["t_html"]
    prev_data = webui.templates.env.globals["locale_data"]
    prev_fallbacks = webui.templates.env.globals["locale_fallback_keys"]
    prev_lang = webui.templates.env.globals["current_lang"]
    assert isinstance(prev_lang, str)
    try:
        locale, fallback_keys = webui._load_locale_with_fallbacks(lang)
        webui.templates.env.globals["t"] = webui._make_t(locale)
        webui.templates.env.globals["t_lang"] = webui._make_t_lang(lang, fallback_keys)
        webui.templates.env.globals["t_html"] = webui._make_t_html(
            locale, lang, fallback_keys
        )
        webui.templates.env.globals["locale_data"] = locale
        webui.templates.env.globals["locale_fallback_keys"] = sorted(fallback_keys)
        webui.templates.env.globals["current_lang"] = lang
        webui._refresh_coverage_globals(lang)
        template = webui.templates.get_template(template_name)
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/admin/dashboard",
            "headers": [],
        }
        context = {
            "request": Request(scope),
            "version": "0.0.0-test",
            "api_key": "",
            "api_key_configured": True,
            "keyless_allowed": False,
        }
        if extra_context:
            context.update(extra_context)
        return str(template.render(context))
    finally:
        webui.templates.env.globals["t"] = prev_t
        webui.templates.env.globals["t_lang"] = prev_t_lang
        webui.templates.env.globals["t_html"] = prev_t_html
        webui.templates.env.globals["locale_data"] = prev_data
        webui.templates.env.globals["locale_fallback_keys"] = prev_fallbacks
        webui.templates.env.globals["current_lang"] = prev_lang
        webui._refresh_coverage_globals(prev_lang)


def _render_settings_for_locale(lang: str) -> str:
    return _render_template_for_locale("dashboard/_settings.html", lang)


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


def test_fallback_helpers_track_missing_keys_and_escape_html():
    en_locale, en_fallbacks = webui._load_locale_with_fallbacks("en")
    assert en_fallbacks == frozenset()
    en_t_lang = webui._make_t_lang("en", en_fallbacks)
    en_t_html = webui._make_t_html(en_locale, "en", en_fallbacks)
    assert en_t_lang("dashboard.title") is None
    assert en_t_html("dashboard.title") == en_locale["dashboard.title"]

    ja_raw = _read_json(I18N_DIR / "ja.json")
    ja_locale, ja_fallbacks = webui._load_locale_with_fallbacks("ja")
    assert ja_fallbacks == frozenset(k for k in en_locale if k not in ja_raw)
    assert len(ja_fallbacks) > 0

    ja_t = webui._make_t(ja_locale)
    ja_t_lang = webui._make_t_lang("ja", ja_fallbacks)
    ja_t_html = webui._make_t_html(ja_locale, "ja", ja_fallbacks)

    translated_key = next(iter(ja_raw))
    fallback_key = next(iter(ja_fallbacks))
    assert ja_t_lang(translated_key) is None
    assert ja_t_html(translated_key) == ja_locale[translated_key]
    assert not isinstance(ja_t_html(translated_key), Markup)

    assert ja_t_lang(fallback_key) == "en"
    assert ja_t(fallback_key) == en_locale[fallback_key]
    assert "<span" not in ja_t(fallback_key)
    rendered_fallback = ja_t_html(fallback_key)
    assert isinstance(rendered_fallback, Markup)
    assert str(rendered_fallback).startswith('<span lang="en">')
    assert str(rendered_fallback).endswith("</span>")

    # Strict HTML escaping inside t_html prevents XSS
    xss_locale = {"danger": '<script>alert("x")</script> & ok'}
    xss_html = webui._make_t_html(xss_locale, "ja", frozenset({"danger"}))
    assert str(xss_html("danger")) == (
        '<span lang="en">&lt;script&gt;alert(&#34;x&#34;)&lt;/script&gt; &amp; ok</span>'
    )


class _LangAuditParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_language_select = False
        self.in_title = False
        self.language_options: dict[str, str] = {}
        self.title_chunks: list[str] = []
        self.attr_span_leaks: list[str] = []
        self.descendant_en_langs: list[tuple[str, dict[str, str]]] = []
        self.html_lang: str | None = None

    def handle_starttag(self, tag, attrs):
        attr_map = {k: (v or "") for k, v in attrs}
        if tag == "html":
            self.html_lang = attr_map.get("lang")
            return
        if tag == "title":
            self.in_title = True
        if tag == "select" and attr_map.get("id") == "settings-ui-language":
            self.in_language_select = True
        if tag == "option" and self.in_language_select:
            self.language_options[attr_map.get("value", "")] = attr_map.get("lang", "")
        for name, value in attrs:
            val = value or ""
            if "<span lang=" in val or "&lt;span lang=" in val:
                self.attr_span_leaks.append(f"<{tag} {name}={val!r}>")
        if attr_map.get("lang") == "en" and not (
            tag == "option"
            and self.in_language_select
            and attr_map.get("value") == "en"
        ):
            self.descendant_en_langs.append((tag, attr_map))

    def handle_data(self, data):
        if self.in_title:
            self.title_chunks.append(data)

    def handle_endtag(self, tag):
        if tag == "select" and self.in_language_select:
            self.in_language_select = False
        if tag == "title" and self.in_title:
            self.in_title = False


def test_language_picker_options_set_bcp47_lang_across_all_locales():
    expected_codes = set(webui.SUPPORTED_LANGUAGES)
    for lang in webui.SUPPORTED_LANGUAGES:
        html = _render_template_for_locale("dashboard.html", lang)
        parser = _LangAuditParser()
        parser.feed(html)
        assert parser.html_lang == lang
        assert set(parser.language_options.keys()) == expected_codes
        for code, opt_lang in parser.language_options.items():
            assert (
                opt_lang == code
            ), f"Locale {lang!r}: option {code!r} had lang={opt_lang!r}"


def test_english_pages_emit_zero_fallback_lang_markers():
    for template_name in ("dashboard.html", "chat.html", "login.html"):
        html = _render_template_for_locale(template_name, "en")
        parser = _LangAuditParser()
        parser.feed(html)
        assert parser.html_lang == "en"
        assert (
            not parser.descendant_en_langs
        ), f"{template_name} in 'en' emitted unexpected fallback lang='en': {parser.descendant_en_langs[:5]}"
        assert not parser.attr_span_leaks
        title_text = "".join(parser.title_chunks)
        assert "<span" not in title_text and "&lt;span" not in title_text


def test_partial_locales_mark_fallbacks_without_leaking_markup_into_attributes():
    for lang in ("ja", "fr"):
        raw = _read_json(I18N_DIR / f"{lang}.json")
        for template_name in ("dashboard.html", "chat.html", "login.html"):
            html = _render_template_for_locale(template_name, lang)
            parser = _LangAuditParser()
            parser.feed(html)
            assert parser.html_lang == lang
            assert (
                not parser.attr_span_leaks
            ), f"{template_name} ({lang}) leaked span into attrs: {parser.attr_span_leaks[:5]}"
            title_text = "".join(parser.title_chunks)
            assert "<span" not in title_text and "&lt;span" not in title_text
            if template_name in ("dashboard.html", "chat.html"):
                assert (
                    len(parser.descendant_en_langs) > 0
                ), f"{template_name} ({lang}) expected fallback lang='en' markers"

        # Translated strings must not be wrapped in <span lang="en">
        dashboard_html = _render_template_for_locale("dashboard.html", lang)
        translated_heading = raw.get("settings.global.heading")
        if translated_heading:
            assert f'<span lang="en">{translated_heading}</span>' not in dashboard_html
            assert translated_heading in dashboard_html
