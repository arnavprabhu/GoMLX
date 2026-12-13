import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_TEMPLATE = ROOT / "omlx_web/templates/dashboard/_settings.html"
DASHBOARD_JS = ROOT / "omlx_web/static/js/dashboard.js"

AUDIO_UPLOAD_I18N_KEYS = {
    "settings.advanced.uploads",
    "settings.advanced.max_audio_upload_size",
    "settings.advanced.max_audio_upload_size_hint",
}


def test_settings_template_exposes_audio_upload_limit_under_advanced_uploads():
    template = SETTINGS_TEMPLATE.read_text()

    advanced_start = template.index("<!-- Advanced Settings")
    uploads_start = template.index("settings.advanced.uploads")
    streaming_start = template.index("settings.advanced.streaming")

    assert advanced_start < uploads_start < streaming_start
    assert 'x-model.trim="globalSettings.server.max_audio_upload_size"' in template
    assert 'placeholder="100MB"' in template


def test_dashboard_defaults_and_posts_audio_upload_limit():
    script = DASHBOARD_JS.read_text()
    fields_start = script.index("const GLOBAL_SETTINGS_FIELDS = [")
    fields = script[fields_start:script.index("];", fields_start)]

    assert "max_audio_upload_size: '100MB'" in script
    assert "['settings-advanced', 'server', 'max_audio_upload_size', 'max_audio_upload_size']" in fields
    assert (
        "if (!s.server.max_audio_upload_size) "
        "errors.push(window.t('settings.advanced.max_audio_upload_size'))"
    ) in script


def test_audio_upload_i18n_keys_exist_in_every_locale():
    from omlx_web import routes as webui

    i18n_dir = ROOT / "omlx_web/i18n"

    for locale_path in sorted(i18n_dir.glob("*.json")):
        translations = webui._load_locale(locale_path.stem)
        missing_keys = AUDIO_UPLOAD_I18N_KEYS - translations.keys()
        assert not missing_keys, f"{locale_path.name} is missing {sorted(missing_keys)}"
