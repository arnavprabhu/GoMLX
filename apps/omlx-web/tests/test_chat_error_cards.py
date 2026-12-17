# SPDX-License-Identifier: Apache-2.0
"""Regression tests for structured chat error cards, inline retry, and resend."""

from pathlib import Path

import pytest
from omlx_web import routes as webui

I18N_DIR = Path(__file__).parent.parent / "omlx_web" / "i18n"
CHAT_TEMPLATE = Path(__file__).parent.parent / "omlx_web" / "templates" / "chat.html"
ALL_LOCALES = sorted(p.name for p in I18N_DIR.glob("*.json"))

REQUIRED_ERROR_CARD_KEYS = [
    "chat.error_card.title",
    "chat.error_card.retry",
    "chat.error_card.dismiss",
    "chat.error_card.show_details",
    "chat.error_card.hide_details",
    "chat.error_card.http_badge",
    "chat.error_card.retry_disabled_audio",
    "chat.resend",
    "chat.resend_tooltip",
    "chat.api_key_verifying",
    "chat.recovery.api_key_title",
    "chat.recovery.api_key_description",
    "chat.recovery.enter_api_key",
    "chat.recovery.refresh_failed_title",
    "chat.recovery.model_settings_failed_title",
    "chat.recovery.model_settings_failed_description",
    "chat.recovery.dismiss",
    "chat.composer.retry_models",
]


def test_chat_template_wires_error_card_and_resend_controls():
    html = CHAT_TEMPLATE.read_text(encoding="utf-8")

    for snippet in (
        'class="chat-error-card"',
        "parseStructuredError(",
        "createStructuredError(",
        "extractStructuredError(",
        "retryFailedMessage(index)",
        "dismissErrorMessage(index)",
        "canResendUserMessage(index)",
        "resendUserMessage(index)",
        "var(--danger-soft)",
        "var(--danger-line)",
        "var(--danger-text)",
        "&& !msg._error",
        "!this.isErrorOnlyMessage(m)",
        "openApiKeyModal()",
        "handleUnauthorized(",
        "silentToast",
        "apiKeyVerifying",
        "chat.api_key_verifying",
        "loadModels({ background: true })",
        "modelsRefreshError",
        "modelSwitchError",
        "chat.recovery.api_key_title",
        "chat.recovery.enter_api_key",
        "chat.recovery.refresh_failed_title",
        "chat.recovery.model_settings_failed_title",
        "chat.recovery.model_settings_failed_description",
        "chat.composer.retry_models",
    ):
        assert snippet in html, f"Expected '{snippet}' in chat.html"


@pytest.mark.parametrize("lang_file", ALL_LOCALES)
def test_error_card_i18n_keys_present_in_all_locales(lang_file):
    data = webui._load_locale(Path(lang_file).stem)
    for key in REQUIRED_ERROR_CARD_KEYS:
        assert key in data, f"Missing key '{key}' in {lang_file}"
        assert data[key], f"Empty value for '{key}' in {lang_file}"
