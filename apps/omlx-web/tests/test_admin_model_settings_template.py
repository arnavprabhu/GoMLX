"""Regression tests for admin model-settings UI gates."""

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest


def _model_settings_template() -> str:
    root = Path(__file__).resolve().parents[1]
    return (
        root / "omlx_web/templates/dashboard/_modal_model_settings.html"
    ).read_text()


def _render_model_settings_template() -> str:
    from jinja2 import Environment, FileSystemLoader

    root = Path(__file__).resolve().parents[1]
    env = Environment(loader=FileSystemLoader(root / "omlx_web/templates"))
    env.globals["t"] = lambda key, **kwargs: key
    return str(env.get_template("dashboard/_modal_model_settings.html").render())


def _dashboard_script() -> str:
    root = Path(__file__).resolve().parents[1]
    return (root / "omlx_web/static/js/dashboard.js").read_text()


def _section(html: str, start_marker: str, end_marker: str) -> str:
    after = html.split(start_marker, 1)[1]
    assert end_marker in after, f"{end_marker!r} must follow {start_marker!r}"
    return after.split(end_marker, 1)[0]


def test_lightning_mtp_and_turboquant_are_not_ui_mutexed():
    html = _model_settings_template()

    turboquant = _section(
        html,
        "<!-- KV Cache Compression -->",
        "<!-- Advanced Settings -->",
    )
    lightning_mtp = _section(
        html,
        "<!-- Lightning MTP (built-in MTP head speculative decoding) -->",
        "<!-- DFlash -->",
    )

    assert "modelSettings.mtp_enabled" not in turboquant
    assert "modelSettings.turboquant_kv_enabled" not in lightning_mtp


def test_vlm_mtp_still_conflicts_with_turboquant():
    html = _model_settings_template()
    vlm_mtp = _section(
        html,
        "<!-- VLM MTP",
        "<!-- DeepSeek V4.1 CED Prefill -->",
    )

    assert "modelSettings.turboquant_kv_enabled" in vlm_mtp


def test_kv_compression_dashboard_state_and_profile_serialization():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise dashboard state")
    root = Path(__file__).resolve().parents[1]
    script = (
        """
const assert = require('node:assert/strict');
globalThis.localStorage = {getItem: () => null};
globalThis.window = {t: key => key};
"""
        + _dashboard_script()
        + """
const app = dashboard();
const legacy = app.buildModelSettingsState({}, {turboquant_kv_enabled: true, turboquant_kv_bits: 2.5});
assert.equal(legacy.turboquant_kv_scheme, 'turboquant');
assert.equal(legacy.turboquant_kv_bits, 2.5);
const settings = {turboquant_kv_enabled: true, turboquant_kv_scheme: 'affine4', turboquant_kv_bits: 4};
app.modelSettings = app.buildModelSettingsState({}, settings);
app.profileFields = {universal: [], model_specific: ['turboquant_kv_enabled', 'turboquant_kv_scheme', 'turboquant_kv_bits']};
assert.deepEqual(app.formValuesForProfile(), settings);
for (const model of [{is_paroquant: true}, {config_model_type: 'diffusion_gemma'}]) {
    const state = app.buildModelSettingsState(model, settings);
    assert.equal(state.turboquant_kv_enabled, false);
    assert.equal(state.turboquant_kv_scheme, 'turboquant');
    assert.equal(state.turboquant_kv_bits, 4);
}
// Turning compression off must keep the affine bit width the server validates.
for (const [scheme, bits] of [['affine8', 8], ['affine4', 4], ['turboquant', 4]]) {
    const off = app.buildModelSettingsState({}, {turboquant_kv_enabled: false, turboquant_kv_scheme: scheme, turboquant_kv_bits: 8});
    const payload = app.buildModelSettingsPayload(off);
    assert.equal(payload.turboquant_kv_scheme, scheme);
    assert.equal(payload.turboquant_kv_bits, bits);
}
"""
    )
    result = subprocess.run(
        [node], input=script, cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_skip_vision_encoder_is_sent_only_where_the_toggle_shows():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise dashboard state")
    script = (
        """
const assert = require('node:assert/strict');
globalThis.localStorage = {getItem: () => null};
globalThis.window = {t: key => key};
"""
        + _dashboard_script()
        + """
const app = dashboard();
for (const supported of [true, false]) {
    app.selectedModel = {skip_vision_encoder_supported: supported};
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {skip_vision_encoder: true});
    const payload = app.buildModelSettingsPayload(app.modelSettings);
    assert.equal(payload.skip_vision_encoder, supported ? true : undefined);
}
"""
    )
    result = subprocess.run([node], input=script, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_reasoning_effort_has_presets_and_custom_input():
    """Common strings stay convenient while model-specific values remain usable."""
    html = _model_settings_template()

    marker = "<template x-if=\"entry.type === 'reasoning_effort'\">"
    section = html.split(marker, 2)[2].split(
        "<template x-if=\"entry.type === 'enable_thinking'\">", 1
    )[0]

    assert 'x-show="!entry.custom"' in section
    assert 'x-show="entry.custom"' in section
    assert 'x-model="entry.customValue"' in section
    assert 'x-model="entry.custom"' in section
    assert 'x-model="entry.force"' in section
    assert 'class="flex items-center gap-3"' in section
    assert 'placeholder="0.9"' in section
    assert "<datalist" not in section

    assert 'x-for="value in selectedModel?.reasoning_effort_options || []"' in section
    assert ':value="value" x-text="value"' in section
    # x-model runs before x-for adds the options, so each option binds its own selection.
    assert ':selected="value === entry.value"' in section
    assert (
        ':selected="!selectedModel?.reasoning_effort_options?.includes(entry.value)"'
        in section
    )
    assert "!selectedModel?.reasoning_effort_custom && !entry.custom" in section


def test_reasoning_effort_add_guard_covers_custom_entries():
    """A generic custom row cannot duplicate the dedicated effort key."""
    html = _model_settings_template()

    guard = (
        "e.type === 'reasoning_effort' || "
        "(e.type === 'custom' && e.key && e.key.trim() === 'reasoning_effort')"
    )
    assert guard in html


def test_reasoning_effort_reload_restores_preset_or_custom_editor():
    """Stored values must never fall through to a generic custom kwarg row."""
    script = _dashboard_script()

    branch = script.split("} else if (key === 'reasoning_effort') {", 1)[1].split(
        "} else {", 1
    )[0]
    assert "REASONING_EFFORT_PRESETS.has(value)" in branch
    assert "type: 'reasoning_effort'" in branch
    assert "value: isPreset ? value : 'low'" in branch
    assert "custom: !isPreset" in branch
    assert "customValue: isPreset ? '' : String(value)" in branch


def test_model_settings_feature_labels_use_i18n_keys():
    modal_html = _model_settings_template()

    assert "{{ t('modal.model_settings.reasoning_parser') }}" in modal_html
    assert "{{ t('modal.model_settings.specprefill') }}" in modal_html
    assert "{{ t('modal.model_settings.dflash') }}" in modal_html

    assert ">Reasoning Parser</label>" not in modal_html
    assert ">SpecPrefill</span>" not in modal_html
    assert ">DFlash</span>" not in modal_html


def test_dflash_ui_omits_settings_removed_from_the_admin_api():
    """The settings API forbids unknown fields, so a stale key fails every save."""
    html = _model_settings_template()
    script = _dashboard_script()
    removed = (
        "dflash_draft_quant_activation_bits",
        "dflash_max_ctx",
        "dflash_in_memory_cache",
        "dflash_ssd_cache",
        "dflash_draft_sink_size",
    )

    for field in removed:
        assert field not in html
        assert field not in script
    assert 'value="ddtree"' not in html


def test_model_settings_feature_i18n_keys_exist_in_every_locale():
    root = Path(__file__).resolve().parents[1]
    i18n_dir = root / "omlx_web/i18n"
    keys = {
        "modal.model_settings.reasoning_parser",
        "modal.model_settings.specprefill",
        "modal.model_settings.dflash",
        "modal.model_settings.kv_compression",
        "modal.model_settings.kv_compression_hint",
        "modal.model_settings.kv_compression_format",
        "modal.model_settings.kv_compression_turboquant",
        "modal.model_settings.kv_compression_affine4",
        "modal.model_settings.kv_compression_affine4_hint",
        "modal.model_settings.kv_compression_affine8",
        "modal.model_settings.kv_compression_affine8_hint",
        "modal.model_settings.vlm_mtp_compression_conflict",
        "modal.model_settings.qwen_ane",
        "modal.model_settings.qwen_ane_hint",
        "modal.model_settings.qwen_ane_prompt_block",
        "modal.model_settings.qwen_ane_mlp_fraction",
        "modal.model_settings.qwen_ane_mlp_layers",
        "modal.model_settings.qwen_ane_dual",
        "modal.model_settings.qwen_ane_dual_hint",
        "modal.model_settings.qwen_ane_gdn",
        "modal.model_settings.qwen_ane_gdn_hint",
        "modal.model_settings.qwen_ane_gdn_fraction",
        "modal.model_settings.qwen_ane_gdn_layers",
        "modal.model_settings.qwen_ane_tune",
        "modal.model_settings.qwen_ane_tune_hint",
        "modal.model_settings.qwen_ane_tune_start",
        "modal.model_settings.qwen_ane_tune_again",
        "modal.model_settings.qwen_ane_tune_overrides",
        "modal.model_settings.qwen_ane_tune_allow_cpu",
        "modal.model_settings.qwen_ane_tune_allow_cpu_gate",
        "modal.model_settings.qwen_ane_tune_allow_cpu_down",
        "modal.model_settings.qwen_ane_tune_allow_ane_gdn",
        "modal.model_settings.qwen_ane_tune_allow_cpu_gdn",
        "modal.model_settings.qwen_ane_tune_allow_cpu_scheduler",
        "modal.model_settings.qwen_ane_tune_cancel",
        "modal.model_settings.qwen_ane_tune_apply",
        "modal.model_settings.qwen_ane_tune_applying",
        "modal.model_settings.qwen_ane_tune_applied",
        "modal.model_settings.qwen_ane_tune_preparing",
        "modal.model_settings.qwen_ane_tune_test",
        "modal.model_settings.qwen_ane_tune_throughput",
        "modal.model_settings.qwen_ane_tail_padding",
        "modal.model_settings.skip_vision_encoder",
        "modal.model_settings.skip_vision_encoder_hint",
    }

    from omlx_web import routes as webui

    for locale_path in sorted(i18n_dir.glob("*.json")):
        translations = webui._load_locale(locale_path.stem)
        missing_keys = keys - translations.keys()
        assert not missing_keys, f"{locale_path.name} is missing {sorted(missing_keys)}"


def test_qwen_ane_model_specific_controls_are_fully_wired():
    html = _render_model_settings_template()
    script = _dashboard_script()
    fields = {
        "qwen35_ane_prefill_enabled",
        "qwen35_ane_prefill_sequence_length",
        "qwen35_ane_prefill_tail_padding_min_tokens",
        "qwen35_ane_prefill_fraction",
        "qwen35_ane_prefill_max_layers",
        "qwen35_ane_prefill_dual_ane",
        "qwen35_ane_prefill_gdn",
        "qwen35_ane_prefill_gdn_fraction",
        "qwen35_ane_prefill_gdn_max_layers",
    }

    assert "x-if=\"selectedModel?.ane_prefill_backend === 'qwen'\"" in html
    for field in fields:
        assert f"modelSettings.{field}" in html
        assert f"{field}:" in script

    assert 'x-model.number="modelSettings.qwen35_ane_prefill_fraction"' in html
    assert 'x-model.number="modelSettings.qwen35_ane_prefill_gdn_fraction"' in html
    assert 'min="0.05" max="0.90" step="0.005"' in html
    assert 'placeholder="0.53"' in html
    assert 'placeholder="0.5"' in html
    assert "measured optimum" not in html


def test_qwen_ane_numeric_controls_accept_arbitrary_valid_values():
    html = _render_model_settings_template()
    section = _section(
        html,
        "<!-- Qwen 3.5/3.6/3.8 private ANE/GPU prompt processing -->",
        "<!-- IndexCache (DSA models only) -->",
    )

    for field in (
        "qwen35_ane_prefill_sequence_length",
        "qwen35_ane_prefill_tail_padding_min_tokens",
        "qwen35_ane_prefill_fraction",
        "qwen35_ane_prefill_cpu_fraction",
        "qwen35_ane_prefill_cpu_down_fraction",
        "qwen35_ane_prefill_cpu_gdn_fraction",
        "qwen35_ane_prefill_cpu_threads",
        "qwen35_ane_prefill_gdn_fraction",
    ):
        binding = f'x-model.number="modelSettings.{field}"'
        before, after = section.split(binding, 1)
        assert before.rsplit("<", 1)[-1].startswith("input ")
        assert "</select>" not in after.split(">", 1)[0]

    assert 'min="1024" step="64"' in section
    assert 'min="0" max="64" step="1"' in section


def test_qwen_ane_web_tuner_is_wired_to_transient_benchmark_and_apply():
    html = _model_settings_template()
    script = _dashboard_script()

    assert "startANETuning()" in html
    assert "cancelANETuning()" in html
    assert "applyANETuningRecommendation()" in html
    assert "aneTuningRecommendationText()" in html
    assert "aneTuning.status?.message" in html
    assert "aneTuningProgressPercent()" in html
    assert "aneTuning.status?.termination_reason" in html
    assert "!aneTuning.running && aneTuning.status?.recommendation" in html
    assert 'x-model="aneTuningOverrides.allowCpu"' in html
    assert 'x-model="aneTuningOverrides.allowAneGdn"' in html
    assert 'x-model="aneTuningOverrides.allowCpuGdn"' in html
    assert "'/admin/api/bench/ane-tune/start'" in script
    assert "/admin/api/bench/ane-tune/${encodeURIComponent(tuningId)}/results" in script
    assert "/admin/api/bench/ane-tune/${encodeURIComponent(tuningId)}/cancel" in script
    assert "qwen35_ane_prefill_fraction = Number(recommendation.mlp_fraction)" in script
    assert "qwen35_ane_prefill_gdn_fraction = Number(" in script
    assert "qwen35_ane_prefill_cpu_enabled = !!recommendation.cpu_enabled" in script
    assert "qwen35_ane_prefill_cpu_fraction = Number(" in script
    assert "allow_cpu: this.aneTuningOverrides.allowCpu" in script
    assert "allow_ane_gdn: this.aneTuningOverrides.allowAneGdn" in script
    assert "allow_cpu_gdn: this.aneTuningOverrides.allowCpu" in script
    assert "qwen35_ane_prefill_cpu_down_fraction = Number(" in script
    assert "qwen35_ane_prefill_cpu_gdn_fraction = Number(" in script
    assert "recommendation.cpu_shared_resource" in script


def test_qwen_ane_arbitrary_inputs_are_validated_before_save():
    script = _dashboard_script()

    assert "validateQwenAneSettings()" in script
    # The messages are localised now, so assert the keys the validator returns
    # rather than the English copy.
    assert "window.t('js.error.ane_prompt_block_multiple')" in script
    assert "window.t('js.error.mlp_ane_cpu_total')" in script
    assert "window.t('js.error.gdn_ane_cpu_total')" in script
    assert "window.t('js.error.cpu_workers_range')" in script
    assert "const qwenAneValidationError = this.validateQwenAneSettings()" in script
    assert "qwen35_ane_prefill_fraction: Number(" in script


def test_qwen_ane_web_defaults_match_configured_profile():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise dashboard state")
    dashboard_path = (
        Path(__file__).resolve().parents[1] / "omlx_web/static/js/dashboard.js"
    )
    runner = f"""
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync({json.dumps(str(dashboard_path))}, 'utf8');
const ctx = vm.createContext({{
    localStorage: {{ getItem: () => null }},
    window: {{ t: (key) => key }},
    URLSearchParams,
    console,
}});
vm.runInContext(source, ctx);
const app = vm.runInContext('dashboard()', ctx);
const baseState = app.buildModelSettingsState({{}}, {{}});
const modelDefaultState = app.buildModelSettingsState({{ ane_prefill_default_fraction: 0.42 }}, {{}});
const savedState = app.buildModelSettingsState(
    {{ ane_prefill_default_fraction: 0.42 }},
    {{ qwen35_ane_prefill_fraction: 0.33, qwen35_ane_prefill_dual_ane: false }},
);
console.log(JSON.stringify({{ baseState, modelDefaultState, savedState }}));
"""
    result = subprocess.run([node, "-e", runner], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    state = payload["baseState"]

    assert state["qwen35_ane_prefill_sequence_length"] == 2048
    assert state["qwen35_ane_prefill_fraction"] == 0.53
    assert state["qwen35_ane_prefill_max_layers"] == 64
    assert state["qwen35_ane_prefill_dual_ane"] is True
    assert state["qwen35_ane_prefill_gdn"] is True
    assert state["qwen35_ane_prefill_gdn_fraction"] == 0.5
    assert state["qwen35_ane_prefill_gdn_max_layers"] == 48
    assert state["qwen35_ane_prefill_cpu_enabled"] is False
    assert state["qwen35_ane_prefill_cpu_fraction"] == 0.135
    assert state["qwen35_ane_prefill_cpu_down_fraction"] == 0
    assert state["qwen35_ane_prefill_cpu_gdn_fraction"] == 0
    assert state["qwen35_ane_prefill_cpu_threads"] == 8
    assert state["qwen35_ane_prefill_cpu_shared_resource"] is True

    assert payload["modelDefaultState"]["qwen35_ane_prefill_fraction"] == 0.42
    assert payload["savedState"]["qwen35_ane_prefill_fraction"] == 0.33
    assert payload["savedState"]["qwen35_ane_prefill_dual_ane"] is False


def test_model_settings_defaults_parity_with_backend():
    """Verify MODEL_SETTINGS_DEFAULTS in dashboard.js matches ModelSettings in omlx/model_settings.py."""
    from dataclasses import fields

    from omlx.model_settings import ModelSettings

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise dashboard state")
    dashboard_path = (
        Path(__file__).resolve().parents[1] / "omlx_web/static/js/dashboard.js"
    )
    runner = f"""
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync({json.dumps(str(dashboard_path))}, 'utf8');
const ctx = vm.createContext({{
    localStorage: {{ getItem: () => null }},
    window: {{ t: (key) => key }},
    console,
}});
vm.runInContext(source, ctx);
console.log(JSON.stringify(vm.runInContext('MODEL_SETTINGS_DEFAULTS', ctx)));
"""
    result = subprocess.run([node, "-e", runner], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    js_defaults = json.loads(result.stdout)

    backend_defaults = {f.name: f.default for f in fields(ModelSettings)}

    # Intentional UI representation mappings where backend stores None (unset)
    # and the form binds an empty string or an effective UI control default.
    expected_ui_overrides = {
        # String/select inputs bind '' for None; serialized back to null on save.
        "model_alias": "",
        # List inputs bind [] for None.
        "additional_aliases": [],
        "model_type_override": "",
        "prefill_helper_node_id": "",
        "prefill_helper_layers": "",
        "guided_grammar": "",
        "reasoning_parser": "",
        "specprefill_draft_model": "",
        "dflash_draft_model": "",
        "mtp_adaptive_max_depth": "",
        "vlm_mtp_draft_model": "",
        "lora_adapter": "",
        "external_engine": "",
        # Effective backend defaults when ModelSettings stores None.
        "deepseek_v41_ced_prefill_enabled": True,
        "a8_prefill_enabled": False,
        "qwen35_ane_prefill_fraction": 0.53,
        "specprefill_keep_pct": "0.2",
        "dflash_draft_quant_enabled": True,
        "dflash_draft_quant_weight_bits": 4,
        "dflash_draft_quant_group_size": 64,
        "dflash_verify_mode": "adaptive",
    }

    shared_keys = sorted(set(js_defaults) & set(backend_defaults))
    assert (
        shared_keys
    ), "Expected shared keys between MODEL_SETTINGS_DEFAULTS and ModelSettings"

    mismatches = {}
    for key in shared_keys:
        expected = expected_ui_overrides.get(key, backend_defaults[key])
        actual = js_defaults[key]
        if (
            actual != expected
            or type(actual) is not type(expected)
            and not (
                isinstance(actual, (int, float))
                and isinstance(expected, (int, float))
                and not isinstance(actual, bool)
                and not isinstance(expected, bool)
                and actual == expected
            )
        ):
            mismatches[key] = {
                "js": actual,
                "expected": expected,
                "backend": backend_defaults[key],
            }

    assert (
        mismatches == {}
    ), f"MODEL_SETTINGS_DEFAULTS drifted from ModelSettings: {mismatches}"


def test_js_embedded_translations_escape_apostrophes():
    # A t() value dropped into a single-quoted Alpine JS string breaks the
    # whole expression as soon as a translation contains an apostrophe (or a
    # trailing backslash). Every quoted embed must run the JS-escape replace
    # chain instead of interpolating the raw translation.
    import re

    unsafe = re.findall(r"'\{\{ t\('[a-z_.0-9]+'\) \}\}'", _model_settings_template())
    assert unsafe == []


class _GateFinder(HTMLParser):
    """Collect the x-show gates of the elements around a marker comment."""

    _VOID = {"input", "br", "img", "hr", "meta", "link", "source"}

    def __init__(self, marker: str):
        super().__init__()
        self._marker = marker
        self._stack: list[str] = []
        self.gates: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag not in self._VOID:
            self._stack.append(dict(attrs).get("x-show") or "")

    def handle_endtag(self, tag):
        if tag not in self._VOID:
            self._stack.pop()

    def handle_comment(self, data):
        if self._marker in data:
            self.gates = [gate for gate in self._stack if gate]


def test_embedding_audio_toggle_is_outside_the_llm_only_list():
    """Embedding models hide the LLM list, so the audio toggle has its own gate."""
    html = _model_settings_template()
    finder = _GateFinder("Embedding audio input")
    finder.feed(html)
    assert finder.gates == [
        "{{ ms_llm }} || selectedModel?.embedding_audio_supported"
        " || modelSettings.external_engines.length"
    ]

    section = _section(
        html,
        "<!-- Embedding audio input (EmbeddingGemma 2) -->",
        "<!-- Experimental Features -->",
    )
    assert 'x-show="selectedModel?.embedding_audio_supported"' in section
    assert 'x-show="modelSettings.embedding_audio_enabled"' in section


def test_embedding_context_window_is_in_basic_settings():
    """Embedding requests use max_context_window as their default max_length."""
    basic = _section(
        _model_settings_template(),
        '<section id="ms-basic"',
        "<!-- Generation defaults (LLM/VLM only) -->",
    )
    row = _section(basic, "<!-- Embedding context window -->", "</label>")
    assert "x-show=\"selectedModel?.model_type === 'embedding'\"" in row
    assert 'x-model.number="modelSettings.max_context_window"' in row


def test_a8_prefill_toggle_is_gated_to_supported_models():
    """The kernels only exist for the validated families, so the UI hides them."""
    html = _model_settings_template()
    section = _section(
        html,
        "<!-- INT8-activation (A8) prefill kernels -->",
        "<!-- Memory Saving -->",
    )
    assert 'x-if="showsA8Prefill(selectedModel)"' in section
    assert "modelSettings.a8_prefill_enabled" in section
    assert "modal.model_settings.qwen_oq_a8_quality_badge" in section
    # The detail controls only appear once the feature is on.
    assert 'x-show="modelSettings.a8_prefill_enabled"' in section
    assert "modelSettings.a8_prefill_min_tokens" in section


def test_oq_a8_offers_no_kernel_choice():
    """The tile is not a user-facing choice: the dispatcher picks it per bit
    width from a measured default, so the modal exposes only the toggle and
    the token floor."""
    html = _model_settings_template()
    section = _section(
        html,
        "<!-- INT8-activation (A8) prefill kernels -->",
        "<!-- Memory Saving -->",
    )
    assert "modelSettings.qwen35_oq_a8_variant" not in section


def test_oq_a8_settings_are_registered_in_the_dashboard_script():
    js = _dashboard_script()
    for field in ("a8_prefill_enabled", "a8_prefill_min_tokens"):
        # Profile-field registry, modal defaults, server load, and save payload.
        assert js.count(field) >= 4, field
    assert "validateA8PrefillSettings()" in js
    # The modal has to explain the ANE clash itself rather than let the save
    # come back as a bare 400 with the toggle already flipped.
    validator = js.split("validateA8PrefillSettings()", 1)[1].split("},", 1)[0]
    assert "qwen35_ane_prefill_enabled" in validator
    # The tile must not leak into any of those four places, not even as a
    # hidden default the modal never renders.
    assert "qwen35_oq_a8_variant" not in js


def test_oq_a8_labels_use_i18n_keys():
    html = _model_settings_template()
    assert "{{ t('modal.model_settings.qwen_oq_a8') }}" in html
    assert ">Qwen INT8 Activation Prefill<" not in html


def test_oq_a8_i18n_keys_exist_in_every_locale():
    root = Path(__file__).resolve().parents[1]
    i18n_dir = root / "omlx_web/i18n"
    keys = {
        "modal.model_settings.qwen_oq_a8",
        "modal.model_settings.qwen_oq_a8_hint",
        "modal.model_settings.qwen_oq_a8_min_tokens",
    }
    from omlx_web import routes as webui

    for path in sorted(i18n_dir.glob("*.json")):
        catalog = webui._load_locale(path.stem)
        missing = keys - set(catalog)
        assert not missing, f"{path.name} is missing {sorted(missing)}"


def test_profile_api_toggle_state_uses_i18n_keys():
    """Both expose-as-API toggles localise their ON/OFF state.

    The state was hardcoded before the migration; `API` itself stays a Latin
    literal because it is the product's own acronym for an API-addressable
    model, and this PR leaves acronyms untranslated.
    """
    html = _model_settings_template()

    # New-profile form and the inline edit form share the one key pair.
    assert html.count("t('modal.model_settings.profiles.expose_as_model_on')") == 2
    assert html.count("t('modal.model_settings.profiles.expose_as_model_off')") == 2
    assert "'ON'" not in html
    assert "'OFF'" not in html

    assert [line.strip() for line in html.splitlines()].count("API") == 2


def test_profile_api_toggle_i18n_keys_exist_in_every_locale():
    root = Path(__file__).resolve().parents[1]
    i18n_dir = root / "omlx_web/i18n"
    english = {
        "modal.model_settings.profiles.expose_as_model_on": "ON",
        "modal.model_settings.profiles.expose_as_model_off": "OFF",
    }
    for path in sorted(i18n_dir.glob("*.json")):
        catalog = json.loads(path.read_text())
        missing = set(english) - set(catalog)
        assert not missing, f"{path.name} is missing {sorted(missing)}"
        if path.name == "zh.json":
            # Simplified Chinese carries its own labels; untranslated locales
            # keep the English fallback until their own translation lands.
            assert catalog["modal.model_settings.profiles.expose_as_model_on"] == "开"
            assert catalog["modal.model_settings.profiles.expose_as_model_off"] == "关"
            continue
        if path.name == "cs.json":
            # Czech carries its own labels (ZAP/VYP), same exemption as zh.
            assert catalog["modal.model_settings.profiles.expose_as_model_on"] == "ZAP"
            assert catalog["modal.model_settings.profiles.expose_as_model_off"] == "VYP"
            continue
        if path.name == "de.json":
            assert catalog["modal.model_settings.profiles.expose_as_model_on"] == "EIN"
            assert catalog["modal.model_settings.profiles.expose_as_model_off"] == "AUS"
            continue
        for key, value in english.items():
            assert (
                catalog[key] == value
            ), f"{path.name} {key} is not the English fallback"


def test_moe_expert_offload_toggle_blocks_speculative_decoding():
    """Offload is incompatible with speculative verification paths."""
    html = _model_settings_template()
    section = _section(
        html, "<!-- MoE Expert Offload -->", "<!-- KV Cache Compression -->"
    )
    assert "modelSettings.moe_expert_offload_enabled" in section
    assert "modelSettings.moe_expert_offload_resident_percent" in section
    assert "disabled_expr=" in section
    for key in ("mtp_enabled", "vlm_mtp_enabled", "dflash_enabled"):
        assert f"modelSettings.{key}" in section


def test_profile_editor_behavior():
    """Execute the dashboard methods, including async response and edit races."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const test = require('node:test');

const source = fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8');
// The dashboard resolves its copy through window.t, so feed the component the
// shipped English catalog exactly as base.html does; the assertions below then
// read the strings the app really renders.
const catalog = JSON.parse(fs.readFileSync('omlx_web/i18n/en.json', 'utf8'));
function setup(fetch) {
    const context = {
        localStorage: {getItem: () => null},
        THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
        window: {t: key => (catalog[key] !== undefined ? catalog[key] : key)},
        navigator: {language: 'en'}, document: {}, fetch,
    };
    const state = vm.runInNewContext(source + '\n dashboard;', context)();
    state.selectedModel = {id: 'model-a'};
    state.models = [state.selectedModel];
    state.loadProfilesForModel = async () => {};
    return state;
}

test('Template apply uses server identity and effective settings', async () => {
    const requests = [];
    const state = setup(async (url, options) => {
        requests.push([url, options.method]);
        return {ok: true, json: async () => ({settings: {active_profile_name: 'copy-2', temperature: 0.9}})};
    });
    state.profiles = [{name:'coding', settings:{temperature:0.1}}];
    await state.applyTemplateToForm({name:'coding', settings:{temperature:0.2}});
    assert.deepEqual(requests, [['/admin/api/models/model-a/profile-templates/coding/apply', 'POST']]);
    assert.equal(state.activeProfileName, 'copy-2');
    assert.equal(state.modelSettings.temperature, 0.9);
});

test('Failed template application keeps the form and surfaces the error', async () => {
    const state = setup(async () => ({ok:false, status:400, json:async()=>({detail:'Rejected'})}));
    state.modelSettings.temperature = 0.1;
    await state.applyTemplateToForm({name:'coding'});
    assert.equal(state.profileError, 'Rejected');
    assert.equal(state.modelSettings.temperature, 0.1);
});

test('Save as new invokes the corresponding apply action', async () => {
    for (const global of [false, true]) {
        const state = setup(async (url, options) => ({
            ok: true, json: async () => ({[global ? 'template' : 'profile']: JSON.parse(options.body)}),
        }));
        let applied;
        state.loadTemplates = async () => {};
        const apply = global ? 'applyTemplateToForm' : 'applyProfileToForm';
        state[apply] = async profile => { applied = profile; };
        if (global) {
            state.newTemplate = {display_name:'Coding', description:''};
            await state.createTemplate();
        } else {
            state.newProfile = {display_name:'Coding', api_name:'coding', description:''};
            await state.createProfile();
        }
        assert.equal(applied.display_name, 'Coding');
    }
});

test('Focus refresh updates clean forms and preserves edits made while fetching', async () => {
    const state = setup();
    state.showModelSettingsModal = true;
    state._modelSettingsBaseline = JSON.stringify(state.modelSettings);
    let opened = 0;
    state.openModelSettings = async()=>{opened++;};
    state.loadModels = async()=>{};
    await state.refreshOpenModelSettings();
    assert.equal(opened, 1);
    state.loadModels = async()=>{state.modelSettings.temperature = 0.3;};
    await state.refreshOpenModelSettings();
    assert.equal(opened, 1);
    await state.refreshOpenModelSettings();
    assert.equal(state.modelSettings.temperature, 0.3);
    assert.equal(opened, 1);
});

test('Save sends only fields edited since the modal opened', async () => {
    let body;
    const state = setup(async (url, options) => {
        body = JSON.parse(options.body);
        return {ok: true, json: async () => ({})};
    });
    state.loadModels = async () => {};
    state.modelSettings = state.buildModelSettingsState(state.selectedModel, {
        temperature: 0.5, mtp_enabled: true, mtp_adaptive_max_depth: 5,
        chat_template_kwargs: {enable_thinking: false}, forced_ct_kwargs: ['enable_thinking'],
    });
    state._modelSettingsBaseline = JSON.stringify(state.modelSettings);
    state.modelSettings.temperature = 0.9;
    state.modelSettings.ctKwargEntries = [];
    await state.saveModelSettings();
    assert.deepEqual(body, {
        temperature: 0.9, chat_template_kwargs: null, forced_ct_kwargs: null, mtp_fixed_depth: null,
    });
});

test('Apply response cannot replace another model editor', async () => {
    let resolve;
    const state = setup(() => new Promise(r => {resolve=r;}));
    const pending = state.applyTemplateToForm({name:'coding'});
    state.selectedModel = {id:'model-b'};
    state.modelSettings.temperature = 0.4;
    resolve({ok:true, json:async()=>({settings:{temperature:0.9}})});
    await pending;
    assert.equal(state.modelSettings.temperature, 0.4);
});

test('Only a current linked copy marks a global template active', () => {
    const state = setup();
    state.templates = [{name:'coding',settings:{temperature:0.9}}];
    const independent = {name:'coding',settings:{temperature:0.1}};
    const copy = {name:'copy',source_template:'coding',settings:{temperature:0.9}};
    state.profiles = [independent, copy];
    state.activeProfileName = 'coding';
    assert.equal(state.activeTemplateName, null);
    assert.equal(state.visibleModelProfiles.length, 1);
    state.activeProfileName = 'copy';
    assert.equal(state.activeTemplateName, 'coding');
    copy.settings.temperature = 0.2;
    assert.equal(state.activeTemplateName, null);
    assert.equal(state.visibleModelProfiles.length, 2);
    copy.settings.temperature = 0.9;
    copy.expose_as_model = true;
    assert.equal(state.visibleModelProfiles.length, 2);
    state.templates = [];
    assert.equal(state.visibleModelProfiles.length, 2);
});


test('Template matching ignores nested dictionary ordering', () => {
    const state = setup();
    state.templates = [{name:'coding', settings:{chat_template_kwargs:{enable_thinking:true,custom:1}}}];
    const copy = {name:'copy', source_template:'coding', settings:{chat_template_kwargs:{custom:1,enable_thinking:true}}};
    assert.equal(state.matchingProfileTemplate(copy).name, 'coding');
    copy.settings.chat_template_kwargs.custom = 2;
    assert.equal(state.matchingProfileTemplate(copy), null);
});
"""
    result = subprocess.run(
        [node, "-e", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


DASHBOARD_BLOCK_IDS = (
    "serving_stats",
    "usage_history",
    "active_models",
    "cache_observability",
    "api_endpoints",
    "applications",
    "engine_versions",
)


def test_dashboard_layout_template_contract():
    """Every block renders as a parked GridStack item with a tray pill."""
    from jinja2 import Environment, FileSystemLoader

    root = Path(__file__).resolve().parents[1]
    admin = root / "omlx_web"
    env = Environment(loader=FileSystemLoader(str(admin / "templates")))
    env.globals.update(t=lambda key: key, static=lambda path: path)
    status = env.get_template("dashboard/_status.html").render()
    dashboard = (admin / "templates/dashboard.html").read_text()
    dashboard_js = _dashboard_script()

    for block_id in DASHBOARD_BLOCK_IDS:
        item = (
            f'class="grid-stack-item dash-block dash-block-parked" gs-id="{block_id}"'
        )
        assert status.count(item) == 1, block_id
        assert f"dashRemoveBlock('{block_id}')" in status
        # Alpine directives stay on the wrapper: GridStack clones the pill into
        # <body> while dragging, outside any x-data scope.
        pill = (
            f"""<div class="contents" x-show="!dashPlaced('{block_id}')">\n"""
            '                            <div class="dash-tray-pill grid-stack-item"'
            f' gs-w="12" gs-h="1" gs-min-w="6" data-block="{block_id}">'
        )
        assert pill in status, block_id
        assert f"status.layout.block.{block_id}" in status

    # Only Serving Stats has a tile picker beside its remove button.
    assert status.count('@click="dashTilePickerOpen = !dashTilePickerOpen"') == 1
    serving = status.split('gs-id="serving_stats"', 1)[1].split("dash-block-body")[0]
    assert "dashTilePickerOpen = !dashTilePickerOpen" in serving

    assert "css/gridstack.min.css" in dashboard
    assert "js/gridstack-all.js" in dashboard
    assert "js/dashboard_layout.js" in dashboard
    assert "dashboardWidthClass : 'max-w-7xl'" in dashboard
    assert 'class="max-w-7xl mx-auto px-4' not in dashboard

    assert "ui_dashboard_layout" in dashboard_js
    assert "columnMax: lib.COLUMNS" in dashboard_js

    locales = sorted((admin / "i18n").glob("*.json"))
    assert locales
    keys = [
        "status.layout.customize",
        "status.layout.width_full",
        "status.layout.save",
        "status.layout.tiles",
        "status.layout.announce_removed",
        "status.stat.generated_tokens",
        *[f"status.layout.block.{block_id}" for block_id in DASHBOARD_BLOCK_IDS],
    ]
    from omlx_web import routes as webui

    for locale in locales:
        data = webui._load_locale(locale.stem)
        for key in keys:
            assert key in data, f"{locale.name} missing {key}"


def test_dashboard_layout_normalizer():
    """dashboard_layout.js clamps hand-edited layouts to the grid contract."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard layout tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const source = fs.readFileSync('omlx_web/static/js/dashboard_layout.js', 'utf8');
const context = { window: {} };
vm.runInNewContext(source, context);
const lib = context.window.DashboardLayout;
// Objects built inside the vm realm have a different Object.prototype, so
// strict deepEqual rejects them; compare plain JSON copies instead.
const plain = value => JSON.parse(JSON.stringify(value));

assert.equal(lib.COLUMNS, 24);
assert.equal(lib.MIN_W, 6);
const def = lib.defaultLayout();
assert.equal(def.blocks.length, 7);
assert.ok(def.blocks.every((b, i) => b.x === 0 && b.y === i && b.w === 24));
assert.deepEqual(plain(lib.normalizeLayout(null)), plain(def));
assert.deepEqual(plain(lib.normalizeLayout({ blocks: 'nope' })), plain(def));

const messy = lib.normalizeLayout({
    width: 'huge',
    blocks: [
        { id: 'serving_stats', x: 20, y: '3', w: 12 },   // x clamped to 12
        { id: 'unknown', x: 0, y: 0, w: 24 },            // dropped
        { id: 'serving_stats', x: 0, y: 0, w: 24 },      // duplicate dropped
        { id: 'engine_versions', x: 0, y: -4, w: 2 },    // w -> 6, y -> 0
        { id: 'applications', x: 0, y: 1, w: 99 },       // w -> 24
    ],
});
assert.equal(messy.width, 'default');
assert.deepEqual(plain(messy.blocks), [
    { id: 'serving_stats', x: 12, y: 3, w: 12 },
    { id: 'engine_versions', x: 0, y: 0, w: 6 },
    { id: 'applications', x: 0, y: 1, w: 24 },
]);
assert.deepEqual(plain(lib.normalizeLayout({ width: 'full', blocks: [] }).blocks), []);

const defaultTiles = ['requests', 'prefill_tokens', 'cached_tokens', 'cache_efficiency'];
assert.deepEqual(plain(def.serving_stats_tiles), defaultTiles);
assert.deepEqual(plain(messy.serving_stats_tiles), defaultTiles);
const tiles = raw => plain(lib.normalizeLayout({ blocks: [], serving_stats_tiles: raw }).serving_stats_tiles);
assert.deepEqual(tiles(['generated_tokens', 'bogus', 'requests', 'generated_tokens']),
                 ['generated_tokens', 'requests']);
assert.deepEqual(tiles([...lib.SERVING_TILE_IDS].reverse()),
                 ['generated_tokens', 'cache_efficiency', 'cached_tokens', 'prefill_tokens']);
assert.deepEqual(tiles([]), defaultTiles);
assert.deepEqual(tiles('requests'), defaultTiles);

assert.equal(lib.widthClass('wide'), 'max-w-[90rem]');
assert.equal(lib.widthClass('bogus'), 'max-w-7xl');
"""
    result = subprocess.run(
        [node, "-e", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_serving_tile_picker():
    """The tile picker keeps 1-4 tiles and its drag order drives the stat tiles."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard layout tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const context = {
    localStorage: { getItem: () => null },
    window: { t: key => key },
    document: { documentElement: { lang: 'en' } },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync('omlx_web/static/js/dashboard_layout.js', 'utf8'), context);
context.DashboardLayout = context.window.DashboardLayout;
vm.runInContext(fs.readFileSync('omlx_web/static/js/count_format.js', 'utf8'), context);
vm.runInContext(fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8'), context);
const app = context.dashboard();
const plain = value => JSON.parse(JSON.stringify(value));
const ids = () => plain(app.servingStatTiles.map(tile => tile.id));

app.dashLayout = context.DashboardLayout.defaultLayout();
assert.deepEqual(ids(), ['requests', 'prefill_tokens', 'cached_tokens', 'cache_efficiency']);
assert.equal(app.servingStatGridClass, 'grid-cols-2 lg:grid-cols-4');

app.dashEditing = true;
app.dashDraft = { width: 'default', ...app._dashServingTileDraft(app.dashLayout.serving_stats_tiles) };
assert.deepEqual(plain(app.dashDraft.servingTileOrder),
                 ['requests', 'prefill_tokens', 'cached_tokens', 'cache_efficiency', 'generated_tokens']);

// Four selected: the fifth is locked until one is cleared.
assert.equal(app.dashTileLocked('generated_tokens'), true);
app.toggleDashTile('generated_tokens');
assert.equal(app.dashTileChecked('generated_tokens'), false);
app.toggleDashTile('cached_tokens');
assert.equal(app.servingStatGridClass, 'grid-cols-2 lg:grid-cols-3');
app.toggleDashTile('generated_tokens');
assert.deepEqual(ids(), ['requests', 'prefill_tokens', 'cache_efficiency', 'generated_tokens']);

// Drag generated_tokens to the top, then requests down past cache_efficiency.
app.dashTileDragStart('generated_tokens', {});
app.dashTileDragOver('requests');
app.dashTileDragEnd();
app.dashTileDragStart('requests', {});
app.dashTileDragOver('prefill_tokens');
app.dashTileDragOver('cached_tokens');
app.dashTileDragOver('cache_efficiency');
app.dashTileDragEnd();
assert.deepEqual(plain(app.dashDraft.servingTileOrder),
                 ['generated_tokens', 'prefill_tokens', 'cached_tokens', 'cache_efficiency', 'requests']);
assert.deepEqual(ids(), ['generated_tokens', 'prefill_tokens', 'cache_efficiency', 'requests']);
assert.equal(app.dashTileDragId, null);

// The last selected tile cannot be cleared.
['generated_tokens', 'prefill_tokens', 'cache_efficiency'].forEach(id => app.toggleDashTile(id));
assert.deepEqual(ids(), ['requests']);
assert.equal(app.dashTileLocked('requests'), true);
app.toggleDashTile('requests');
assert.deepEqual(ids(), ['requests']);
assert.equal(app.servingStatGridClass, 'grid-cols-1');

// Values follow the stats scope.
app.toggleDashTile('generated_tokens');
app.toggleDashTile('cache_efficiency');
app.stats = { ...app.stats, total_completion_tokens: 1234, cache_efficiency: 50 };
app.alltimeStats = { ...app.alltimeStats, total_completion_tokens: 104166321 };
const tile = id => app.servingStatTiles.find(t => t.id === id);
assert.equal(tile('generated_tokens').value, app.formatNumber(1234));
assert.equal(tile('generated_tokens').label, 'status.stat.generated_tokens');
assert.equal(tile('cache_efficiency').value, '50.0');
assert.equal(tile('cache_efficiency').unit, '%');
app.statsScope = 'alltime';
assert.equal(tile('generated_tokens').value, app.formatNumber(104166321));

// Exact digits skip every compact unit.
app.statsNumberScale = 'exact';
assert.equal(tile('generated_tokens').value, '104,166,321');
app.statsScope = 'session';
assert.equal(tile('generated_tokens').value, '1,234');
assert.equal(tile('cache_efficiency').value, '50.0');

// The picker persists the choice and reflects it in the segmented control.
app.statsNumberScale = 'compact';
app.setStatsNumberScale('exact');
assert.equal(context.window.omlxCount.scale(), 'exact');
assert.equal(app.statsNumberScale, 'exact');
"""
    result = subprocess.run(
        [node, "-e", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_layout_keyboard_controls_template_and_locales():
    """Layout edit controls expose native buttons, live region, and localized labels."""
    from jinja2 import Environment, FileSystemLoader

    root = Path(__file__).resolve().parents[1]
    admin = root / "omlx_web"
    env = Environment(loader=FileSystemLoader(str(admin / "templates")))
    env.globals.update(t=lambda key: key, static=lambda path: path)
    status = env.get_template("dashboard/_status.html").render()

    # Polite live region via ui.status_banner
    assert (
        'class="sr-only" role="status" aria-live="polite" aria-atomic="true"' in status
    )
    assert 'x-text="dashAnnouncement"' in status

    # Decorative grips are hidden from assistive tech and non-interactive tile grip has no aria-label
    assert 'data-lucide="grip-horizontal" class="w-4 h-4" aria-hidden="true"' in status
    assert (
        'data-lucide="grip-vertical" class="w-3.5 h-3.5" aria-hidden="true"' in status
    )
    tile_grip = status.split('class="dash-tile-grip"', 1)[1].split(">", 1)[0]
    assert "aria-label" not in tile_grip

    # Tray restore button, block move/resize buttons for every block, and tile reorder buttons
    for block_id in DASHBOARD_BLOCK_IDS:
        assert f"dashAddBlock('{block_id}')" in status
        for direction in ("up", "down", "left", "right"):
            assert f"dashMoveBlock('{block_id}', '{direction}')" in status
            assert f"!dashCanMoveBlock('{block_id}', '{direction}')" in status
        assert f"dashResizeBlock('{block_id}', -6)" in status
        assert f"dashResizeBlock('{block_id}', 6)" in status
        assert f"!dashCanResizeBlock('{block_id}', -6)" in status
        assert f"!dashCanResizeBlock('{block_id}', 6)" in status

    assert "dashMoveTile(id, -1)" in status
    assert "dashMoveTile(id, 1)" in status

    required_keys = [
        "status.layout.editing_hint",
        "status.layout.tiles_hint",
        "status.layout.add_block",
        "status.layout.move_up",
        "status.layout.move_down",
        "status.layout.move_left",
        "status.layout.move_right",
        "status.layout.narrower",
        "status.layout.wider",
        "status.layout.tile_move_up",
        "status.layout.tile_move_down",
        "status.layout.dir_up",
        "status.layout.dir_down",
        "status.layout.dir_left",
        "status.layout.dir_right",
        "status.layout.announce_added",
        "status.layout.announce_moved",
        "status.layout.announce_resized",
        "status.layout.announce_tile_moved",
    ]
    locales = sorted((admin / "i18n").glob("*.json"))
    assert len(locales) == 12
    for locale_path in locales:
        data = json.loads(locale_path.read_text(encoding="utf-8"))
        for key in required_keys:
            assert data.get(key, "").strip(), f"{locale_path.name} missing {key}"


def test_dashboard_layout_keyboard_methods():
    """dashAddBlock, dashMoveBlock, dashResizeBlock, and dashMoveTile enforce grid bounds."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard layout tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const focused = [];
function makeEl(id) {
    const classes = new Set(['dash-block', 'dash-block-parked']);
    const buttons = {};
    for (const action of ['move-up', 'move-down', 'move-left', 'move-right', 'narrower', 'wider', 'remove']) {
        buttons[action] = { action, disabled: false, focus() { focused.push(`${id}:${action}`); } };
    }
    return {
        dataset: { block: id },
        gridstackNode: null,
        classList: {
            add: c => classes.add(c),
            remove: c => classes.delete(c),
            contains: c => classes.has(c),
        },
        querySelector(sel) {
            const m = sel.match(/\[data-dash-action="([^"]+)"\]/);
            if (m && buttons[m[1]] && !buttons[m[1]].disabled) return buttons[m[1]];
            return Object.values(buttons).find(b => !b.disabled) || null;
        },
        _buttons: buttons,
    };
}

const blocks = {};
const gridItems = [];
globalThis.self = globalThis;
const RealGridStack = require('./omlx_web/static/js/gridstack-all.js');
const layoutEngine = new (RealGridStack.GridStack || RealGridStack).Engine({ column: 24, float: false });
const mockGrid = {
    getGridItems: () => [...gridItems],
    makeWidget(el, opts) {
        el.gridstackNode = layoutEngine.addNode({
            id: opts.id, x: opts.x, y: opts.y, w: opts.w, h: opts.h || 10,
        });
        if (!gridItems.includes(el)) gridItems.push(el);
    },
    removeWidget(el) {
        if (el.gridstackNode) layoutEngine.removeNode(el.gridstackNode, false);
        const idx = gridItems.indexOf(el);
        if (idx >= 0) gridItems.splice(idx, 1);
        el.gridstackNode = null;
    },
    resizeToContent() {},
    setAnimation() {},
    enable() {},
    disable() {},
    on() {},
    onResize() {},
    update(el, opts) {
        layoutEngine.moveNode(el.gridstackNode, opts);
    },
    compact() {
        layoutEngine.compact();
    },
};

const tileButtons = {};
const pickerEl = {
    querySelector(sel) {
        const m = sel.match(/\[data-dash-tile-move="([^"]+)"\]/);
        return m ? tileButtons[m[1]] || null : null;
    },
};

const context = {
    localStorage: { getItem: () => null },
    window: {
        t: key => key,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: { documentElement: { lang: 'en' } },
    GridStack: {
        init: () => mockGrid,
        setupDragIn() {},
    },
    requestAnimationFrame: fn => { fn(); return 1; },
    setTimeout: () => 1,
    clearTimeout() {},
};
vm.createContext(context);
vm.runInContext(fs.readFileSync('omlx_web/static/js/dashboard_layout.js', 'utf8'), context);
context.DashboardLayout = context.window.DashboardLayout;
vm.runInContext(fs.readFileSync('omlx_web/static/js/count_format.js', 'utf8'), context);
vm.runInContext(fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8'), context);

const app = context.dashboard();
for (const id of context.DashboardLayout.BLOCK_IDS) {
    blocks[id] = makeEl(id);
}
app.$refs = {
    dashGrid: {
        offsetWidth: 1200,
        querySelector(sel) {
            if (sel === '.dash-tile-picker') return pickerEl;
            const m = sel.match(/\.dash-block\[data-block="([^"]+)"\]/);
            return m ? blocks[m[1]] || null : null;
        },
        querySelectorAll: () => [],
    },
};
app.$nextTick = fn => fn();
app.mainTab = 'status';
app.dashLayout = {
    version: 1,
    width: 'default',
    blocks: [
        { id: 'serving_stats', x: 0, y: 0, w: 24 },
        { id: 'usage_history', x: 0, y: 1, w: 12 },
    ],
    serving_stats_tiles: ['requests', 'prefill_tokens', 'cached_tokens', 'cache_efficiency'],
};
app.ensureDashboardGrid();
app.startDashboardEdit();

// Boundary checks
assert.equal(app.dashCanMoveBlock('serving_stats', 'up'), false);
assert.equal(app.dashCanMoveBlock('serving_stats', 'down'), true);
assert.equal(app.dashCanMoveBlock('serving_stats', 'left'), false);
assert.equal(app.dashCanMoveBlock('serving_stats', 'right'), false);
assert.equal(app.dashCanResizeBlock('serving_stats', -6), true);
assert.equal(app.dashCanResizeBlock('serving_stats', 6), false);

// Add parked block and verify duplicate guard
assert.equal(app.dashPlaced('engine_versions'), false);
app.dashAddBlock('engine_versions');
assert.equal(app.dashPlaced('engine_versions'), true);
const countAfterAdd = gridItems.length;
app.dashAddBlock('engine_versions');
assert.equal(gridItems.length, countAfterAdd);
assert.equal(app.dashAnnouncement, 'status.layout.announce_added');

// GridStack's compaction re-packs horizontal moves against the left edge.
assert.equal(app.dashCanMoveBlock('usage_history', 'right'), true);
app.dashMoveBlock('usage_history', 'right');
assert.equal(blocks.usage_history.gridstackNode.x, 0);
app.dashMoveBlock('usage_history', 'right');
assert.equal(blocks.usage_history.gridstackNode.x, 0);
assert.equal(app.dashCanMoveBlock('usage_history', 'right'), true);
app.dashResizeBlock('usage_history', 6);
assert.equal(blocks.usage_history.gridstackNode.w, 18);
assert.equal(blocks.usage_history.gridstackNode.x, 0);
assert.equal(blocks.usage_history.gridstackNode.x + blocks.usage_history.gridstackNode.w, 18);

// Narrow down to MIN_W (6) and verify lower bound
app.dashResizeBlock('usage_history', -6);
app.dashResizeBlock('usage_history', -6);
assert.equal(blocks.usage_history.gridstackNode.w, 6);
assert.equal(app.dashCanResizeBlock('usage_history', -6), false);

// Move engine_versions up above usage_history
const yBeforeUp = blocks.engine_versions.gridstackNode.y;
app.dashMoveBlock('engine_versions', 'up');
assert.ok(blocks.engine_versions.gridstackNode.y < yBeforeUp);

// Move serving_stats down exactly one row; the real engine repacks the row below.
app.dashMoveBlock('serving_stats', 'down');
assert.equal(blocks.serving_stats.gridstackNode.y, 1);
assert.equal(blocks.engine_versions.gridstackNode.y, 0);

// Tile reorder with focus restoration
tileButtons['prefill_tokens:up'] = { focus() { focused.push('tile:prefill_tokens:up'); } };
app.dashMoveTile('prefill_tokens', -1);
assert.deepEqual(
    JSON.parse(JSON.stringify(app.dashDraft.servingTileOrder)),
    ['prefill_tokens', 'requests', 'cached_tokens', 'cache_efficiency', 'generated_tokens'],
);
assert.equal(app.dashAnnouncement, 'status.layout.announce_tile_moved');
assert.ok(focused.includes('tile:prefill_tokens:up'));

// Out-of-bounds tile move is a no-op
app.dashMoveTile('prefill_tokens', -1);
assert.equal(app.dashDraft.servingTileOrder[0], 'prefill_tokens');
"""
    result = subprocess.run(
        [node, "-e", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_model_settings_header_wraps_only_below_sm():
    header = _section(_model_settings_template(), "<!-- Title bar;", "</h4>")
    actions = _section(_model_settings_template(), "</h4>", 'x-ref="modelSettingsBody"')
    assert "max-sm:flex-wrap" in header
    assert "flex-shrink-0 max-sm:flex-shrink" in actions
    assert "max-sm:justify-end max-sm:ml-auto" in actions
    assert "max-sm:absolute max-sm:right-2" in actions


def test_gpu_power_limit_row_follows_thinking_budget():
    html = _render_model_settings_template()
    after_budget = _section(
        html, "<!-- Thinking Budget -->", "<!-- Limit Tool Result Tokens -->"
    )
    row = after_budget.split("<!-- GPU Power Limit -->", 1)[1]
    assert 'x-model.number="modelSettings.gpu_power_limit_w"' in row
    assert 'min="2"' in row
    # Unsupported GPUs can still turn an existing limit off.
    assert (
        ':disabled="!modelSettings.gpu_power_limit_supported'
        ' && !modelSettings.enableGpuPowerLimit"'
    ) in row

    js = _dashboard_script()
    # Profile serialization, preset apply, server load, and save payload.
    assert js.count("gpu_power_limit_w") >= 4
    # Off sends 0, which the server stores as no limit.
    payload = js.split("gpu_power_limit_w: ms.enableGpuPowerLimit", 1)[1]
    assert payload.split("\n", 3)[2].strip() == ": 0,"
    # Out-of-range values get the range message instead of a raw 422 list.
    save = js.split("async saveModelSettings()", 1)[1].split("async ", 1)[0]
    assert "this.validateGpuPowerLimit()" in save


def test_speed_benches_say_the_gpu_power_limit_does_not_apply():
    root = Path(__file__).resolve().parents[1] / "omlx_web/templates/dashboard"
    for name in ("_bench.html", "_bench_context.html"):
        html = (root / name).read_text()
        assert "bench.config.gpu_power_limit_note" in html, name


def test_reranker_context_window_is_in_basic_settings():
    """Reranker requests use max_context_window as their default max_length,
    the same knob embeddings already expose."""
    basic = _section(
        _model_settings_template(),
        '<section id="ms-basic"',
        "<!-- Generation defaults (LLM/VLM only) -->",
    )
    row = _section(basic, "<!-- Reranker context window -->", "</label>")
    assert "x-show=\"selectedModel?.model_type === 'reranker'\"" in row
    assert 'x-model.number="modelSettings.max_context_window"' in row
    assert "t('modal.model_settings.reranker_context_window_hint')" in row


def test_reranker_context_window_i18n_key_exists_in_every_locale():
    root = Path(__file__).resolve().parents[1]
    i18n_dir = root / "omlx_web/i18n"
    key = "modal.model_settings.reranker_context_window_hint"
    for path in sorted(i18n_dir.glob("*.json")):
        catalog = json.loads(path.read_text())
        assert key in catalog, f"{path.name} is missing {key}"


def test_progressive_model_settings_modal_structure_and_i18n():
    root = Path(__file__).resolve().parents[1]
    templates_dir = root / "omlx_web/templates"
    modal_html = _model_settings_template()
    dashboard_html = (templates_dir / "dashboard.html").read_text(encoding="utf-8")
    js = _dashboard_script()

    # 3 top-level tabs and tabpanels
    for tab in ("essentials", "performance", "experimental"):
        assert f'id="ms-tab-{tab}"' in modal_html
        assert f'id="ms-panel-{tab}"' in modal_html
        assert f'aria-controls="ms-panel-{tab}"' in modal_html

    # Experimental opt-in warning banner
    assert "modal.model_settings.experimental_warning_title" in modal_html
    assert "modal.model_settings.experimental_warning_body" in modal_html

    # Inline Presets & Snapshots drawer replaces stacked _modal_settings_apply.html
    assert 'id="ms-presets-drawer"' in modal_html
    assert 'id="ms-snapshot-flow"' in modal_html
    assert not (templates_dir / "dashboard/_modal_settings_apply.html").exists()
    assert "_modal_settings_apply.html" not in dashboard_html

    # Dashboard header reload status banner exists
    assert "dashboardStatusBanner" in dashboard_html

    # No alert() calls remain inside saveModelSettings() or _applySettingsResponse()
    save_fn = js.split("async saveModelSettings()", 1)[1].split("async ", 1)[0]
    assert "alert(" not in save_fn
    apply_fn = js.split("_applySettingsResponse(data)", 1)[1].split(
        "\n            async ", 1
    )[0]
    assert "alert(" not in apply_fn

    # All new i18n keys exist in every locale
    new_keys = (
        "modal.model_settings.tab.essentials",
        "modal.model_settings.tab.performance",
        "modal.model_settings.tab.experimental",
        "modal.model_settings.presets_drawer_button",
        "modal.model_settings.presets_drawer_title",
        "modal.model_settings.presets_drawer_close",
        "modal.model_settings.snapshot_actions_label",
        "modal.model_settings.actions.optimal_subtitle",
        "modal.model_settings.experimental_warning_title",
        "modal.model_settings.experimental_warning_body",
        "modal.model_settings.status.all_validated",
        "modal.model_settings.status.unsaved_changes",
        "modal.model_settings.status.dismiss",
        "modal.model_settings.close_modal",
        "modal.model_settings.unsaved_dialog_title",
        "modal.model_settings.unsaved_dialog_message",
        "modal.model_settings.discard_changes",
        "modal.model_settings.keep_editing",
    )
    assert "modal.model_settings.status.unsaved_changes" in modal_html
    assert "modelSettingsDirty" in modal_html
    from omlx_web import routes as webui

    for path in sorted((root / "omlx_web/i18n").glob("*.json")):
        catalog = webui._load_locale(path.stem)
        for key in new_keys:
            assert key in catalog, f"{path.name} is missing {key}"
