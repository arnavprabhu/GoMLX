"""Regression tests for admin chat localization coverage."""

import json
from pathlib import Path

from omlx_web import routes as webui


def _chat_template() -> str:
    root = Path(__file__).resolve().parents[1]
    return (root / "omlx_web/templates/chat.html").read_text()


def test_locale_loader_uses_english_fallback_for_missing_keys(tmp_path, monkeypatch):
    (tmp_path / "en.json").write_text(
        json.dumps(
            {
                "chat.model_tab": "Model",
                "chat.future_key": "English fallback",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "ru.json").write_text(
        json.dumps({"chat.model_tab": "Модель"}),
        encoding="utf-8",
    )

    monkeypatch.setattr(webui, "_i18n_dir", tmp_path)
    monkeypatch.setattr(
        webui,
        "_en_locale",
        {
            "chat.model_tab": "Model",
            "chat.future_key": "English fallback",
        },
    )

    locale = webui._load_locale("ru")

    assert locale["chat.model_tab"] == "Модель"
    assert locale["chat.future_key"] == "English fallback"


def test_load_locale_rejects_traversal_and_unknown_languages(tmp_path, monkeypatch):
    i18n_dir = tmp_path / "i18n"
    i18n_dir.mkdir()
    (i18n_dir / "en.json").write_text(json.dumps({"app.title": "oMLX"}), encoding="utf-8")
    (tmp_path / "secret.json").write_text(
        json.dumps({"app.title": "LEAKED"}), encoding="utf-8"
    )

    monkeypatch.setattr(webui, "_i18n_dir", i18n_dir)
    monkeypatch.setattr(webui, "_en_locale", {"app.title": "oMLX"})

    for bad_lang in ("../secret", "../../etc/passwd", "unknown", ""):
        assert webui._load_locale(bad_lang) == {"app.title": "oMLX"}


def test_load_locale_rejects_symlink_escaping_i18n_dir(tmp_path, monkeypatch):
    i18n_dir = tmp_path / "i18n"
    i18n_dir.mkdir()
    (i18n_dir / "en.json").write_text(json.dumps({"app.title": "oMLX"}), encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"app.title": "LEAKED"}), encoding="utf-8")
    (i18n_dir / "ko.json").symlink_to(outside)

    monkeypatch.setattr(webui, "_i18n_dir", i18n_dir)
    monkeypatch.setattr(webui, "_en_locale", {"app.title": "oMLX"})

    assert webui._load_locale("ko") == {"app.title": "oMLX"}


def test_chat_sidebar_model_settings_use_i18n_keys():
    html = _chat_template()

    expected_keys = [
        "chat.profile_tab",
        "chat.active_profile",
        "chat.composer.attach",
        "chat.composer.settings",
        "chat.reasoning.label",
        "chat.reasoning.budget",
        "modal.model_settings.temperature",
        "modal.model_settings.max_tokens",
        "modal.model_settings.top_p",
        "modal.model_settings.repetition_penalty_short",
        "chat.stats.token_generation",
        "chat.status.prefilling_percent",
        "chat.web_search_on",
        "chat.web_search_off",
        "chat.max_tool_rounds",
        "chat.max_tool_rounds_hint",
        "chat.error.max_tool_rounds",
        "chat.status.searching_web",
        "chat.status.fetching_page",
    ]
    for key in expected_keys:
        assert key in html

    hardcoded = [
        ">MODEL<",
        ">PROFILE<",
        ">Save Setting<",
        ">Active Profile<",
        ">Active Model<",
        ">Temperature<",
        ">Max Tokens<",
        ">Rep Penalty<",
        ">Pres Penalty<",
        ">Thinking tokens<",
        ">Token Gen (t/s)<",
        ">Duration (s)<",
        'placeholder="Enter instructions for this session..."',
        'placeholder="Profile name..."',
    ]
    for literal in hardcoded:
        assert literal not in html


def test_chat_empty_states_and_auth_headers_contract():
    html = _chat_template()
    en = json.loads(
        (Path(__file__).resolve().parents[1] / "omlx_web/i18n/en.json").read_text(
            encoding="utf-8"
        )
    )

    new_keys = [
        "chat.models_empty_title",
        "chat.models_empty_description",
        "chat.models_empty_non_chat_description",
        "chat.models_error_title",
        "chat.models_error_description",
        "chat.models_error_status",
        "chat.models_open_models",
        "chat.models_retry",
        "chat.composer.no_model_loaded",
        "chat.composer.loading_models",
    ]
    for key in new_keys:
        assert key in en
        assert key in html

    assert "alert(window.t('chat.error.incorrect_api_key'))" not in html
    assert "'Authorization': `Bearer ${this.getApiKey()}`" not in html
    assert "/admin/dashboard?tab=models&modelsTab=downloader" in html
