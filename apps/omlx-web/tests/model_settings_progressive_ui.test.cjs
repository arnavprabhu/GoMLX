// SPDX-License-Identifier: Apache-2.0
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');

function loadDashboard() {
    const alertCalls = [];
    const focusedIds = [];
    const elements = new Map();
    const getOrCreateEl = (id) => {
        if (!elements.has(id)) {
            elements.set(id, {
                id,
                focus() { focusedIds.push(id); },
                scrollIntoView() {},
            });
        }
        return elements.get(id);
    };
    const context = {
        localStorage: { getItem: () => null, setItem: () => {} },
        window: {
            t: (k, params) => params ? `${k}:${JSON.stringify(params)}` : k,
            alert: (msg) => alertCalls.push(msg),
            location: { href: '' },
        },
        alert: (msg) => alertCalls.push(msg),
        document: {
            getElementById: (id) => getOrCreateEl(id),
            activeElement: null,
        },
        HTMLElement: function HTMLElement() {},
        console,
        setTimeout,
        clearTimeout,
    };
    vm.createContext(context);
    vm.runInContext(
        fs.readFileSync(path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8'),
        context,
    );
    const app = context.dashboard();
    app.$nextTick = (fn) => fn();
    app.loadModels = async () => {};
    return { app, context, alertCalls, focusedIds };
}

(async () => {
    // 1. Default progressive-disclosure state and active-count badges
    {
        const { app } = loadDashboard();
        assert.equal(app.modelSettingsTab, 'essentials');
        assert.equal(app.presetsDrawerOpen, false);
        assert.equal(app.modelSettingsValidation.message, '');
        assert.equal(app.modelSettingsSaveError, '');
        assert.equal(app.modelSettingsStatusBanner.visible, false);
        assert.equal(app.dashboardStatusBanner.visible, false);

        app.selectedModel = { id: 'qwen-test', model_type: 'llm', config_model_type: 'qwen3_5' };
        app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
        assert.equal(app.modelSettingsPerformanceActiveCount(), 0);
        assert.equal(app.modelSettingsExperimentalActiveCount(), 0);

        app.modelSettings.mtp_enabled = true;
        app.modelSettings.turboquant_kv_enabled = true;
        assert.equal(app.modelSettingsPerformanceActiveCount(), 2);

        app.modelSettings.qwen35_ane_prefill_enabled = true;
        app.modelSettings.specprefill_enabled = true;
        assert.equal(app.modelSettingsExperimentalActiveCount(), 2);
    }

    // 2. Inline field-level validation for GPU power limit (no alert, switches to performance)
    {
        const { app, alertCalls, focusedIds } = loadDashboard();
        app.selectedModel = { id: 'model-a', model_type: 'llm' };
        app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
        app.modelSettings.enableGpuPowerLimit = true;
        app.modelSettings.gpu_power_limit_w = 1; // invalid: < 2W
        app.modelSettingsTab = 'experimental';

        await app.saveModelSettings();
        assert.equal(alertCalls.length, 0, 'saveModelSettings must not call alert() on GPU power limit error');
        assert.equal(app.modelSettingsTab, 'performance');
        assert.equal(app.modelSettingsValidation.field, 'gpu_power_limit_w');
        assert.equal(app.modelSettingsValidation.elementId, 'ms-field-gpu-power-limit-w');
        assert.equal(app.modelSettingsValidation.tab, 'performance');
        assert.ok(app.modelSettingsValidation.message.length > 0);
        assert.equal(focusedIds[focusedIds.length - 1], 'ms-field-gpu-power-limit-w');
    }

    // 3. Inline field-level validation for A8 prefill (no alert, switches to performance)
    {
        const { app, alertCalls, focusedIds } = loadDashboard();
        app.selectedModel = { id: 'model-a', model_type: 'llm', config_model_type: 'qwen3_5', a8_prefill_supported: true };
        app.showsA8Prefill = () => true;
        app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
        app.modelSettings.a8_prefill_enabled = true;
        app.modelSettings.a8_prefill_min_tokens = 0; // invalid: < 1
        app.modelSettingsTab = 'essentials';

        await app.saveModelSettings();
        assert.equal(alertCalls.length, 0, 'saveModelSettings must not call alert() on A8 prefill error');
        assert.equal(app.modelSettingsTab, 'performance');
        assert.equal(app.modelSettingsValidation.field, 'a8_prefill_min_tokens');
        assert.equal(app.modelSettingsValidation.elementId, 'ms-field-a8-prefill-min-tokens');
        assert.equal(app.modelSettingsValidation.tab, 'performance');
        assert.equal(focusedIds[focusedIds.length - 1], 'ms-field-a8-prefill-min-tokens');
    }

    // 4. Inline field-level validation for Qwen ANE (no alert, switches to experimental)
    {
        const { app, alertCalls, focusedIds } = loadDashboard();
        app.selectedModel = { id: 'model-a', model_type: 'llm', config_model_type: 'qwen3_5', ane_prefill_backend: 'qwen' };
        app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
        app.modelSettings.qwen35_ane_prefill_enabled = true;
        app.modelSettings.qwen35_ane_prefill_sequence_length = 500; // invalid: < 1024
        app.modelSettingsTab = 'essentials';

        await app.saveModelSettings();
        assert.equal(alertCalls.length, 0, 'saveModelSettings must not call alert() on Qwen ANE error');
        assert.equal(app.modelSettingsTab, 'experimental');
        assert.equal(app.modelSettingsValidation.tab, 'experimental');
        assert.ok(app.modelSettingsValidation.message.length > 0);
        assert.equal(app.modelSettingsValidation.field, 'qwen35_ane_prefill_sequence_length');
        assert.equal(app.modelSettingsValidation.elementId, 'ms-field-qwen35-ane-seq-len');
        assert.equal(focusedIds[focusedIds.length - 1], 'ms-field-qwen35-ane-seq-len');
    }

    // 5. Save HTTP error sets inline modelSettingsSaveError without alert()
    {
        const { app, context, alertCalls } = loadDashboard();
        app.selectedModel = { id: 'model-a', model_type: 'llm', loaded: true };
        app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
        app._modelSettingsBaseline = JSON.stringify(app.modelSettings);
        app.modelSettings.default_temperature = 0.7;

        context.fetch = async () => ({
            ok: false,
            status: 422,
            json: async () => ({ detail: [{ loc: ['body', 'default_temperature'], msg: 'out of range' }] }),
        });

        await app.saveModelSettings();
        assert.equal(alertCalls.length, 0, 'saveModelSettings must not call alert() on HTTP error');
        assert.equal(app.modelSettingsSaveError, 'default_temperature: out of range');
    }

    // 6. Diff-based PUT payload and non-blocking reload status banners (no alert())
    {
        const { app, context, alertCalls } = loadDashboard();
        app.selectedModel = { id: 'model-a', model_type: 'llm', loaded: true };
        app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
        app._modelSettingsBaseline = JSON.stringify(app.modelSettings);
        app.modelSettings.temperature = 0.42;
        app.showModelSettingsModal = true;

        let capturedPayload = null;
        context.fetch = async (_url, init) => {
            capturedPayload = JSON.parse(init.body);
            return {
                ok: true,
                status: 200,
                json: async () => ({ requires_reload: true, auto_reloaded: true }),
            };
        };

        await app.saveModelSettings();
        assert.equal(alertCalls.length, 0, 'saveModelSettings must not call alert() on reload');
        assert.equal(capturedPayload.temperature, 0.42);
        assert.ok(!('top_p' in capturedPayload), 'unchanged fields must be omitted by diff');
        assert.equal(app.showModelSettingsModal, false);
        assert.equal(app.dashboardStatusBanner.visible, true);
        assert.equal(app.dashboardStatusBanner.message, 'js.info.model_settings_auto_reloaded');

        // Dismiss works
        app.dismissDashboardStatusBanner();
        assert.equal(app.dashboardStatusBanner.visible, false);

        // Deferred reload also uses non-blocking banner
        app.showModelSettingsModal = true;
        app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
        app._modelSettingsBaseline = JSON.stringify(app.modelSettings);
        app.modelSettings.default_temperature = 0.55;
        context.fetch = async () => ({
            ok: true,
            status: 200,
            json: async () => ({ requires_reload: true, reload_deferred: true }),
        });
        await app.saveModelSettings();
        assert.equal(alertCalls.length, 0);
        assert.equal(app.dashboardStatusBanner.visible, true);
        assert.equal(app.dashboardStatusBanner.message, 'js.info.model_settings_reload_deferred');

        // _applySettingsResponse also uses non-blocking banners instead of alert()
        await app._applySettingsResponse({
            settings: { temperature: 0.3 },
            requires_reload: true,
            auto_unloaded: true,
        });
        assert.equal(alertCalls.length, 0);
        assert.equal(app.modelSettingsStatusBanner.visible, true);
        assert.equal(app.modelSettingsStatusBanner.message, 'js.info.model_settings_auto_unloaded');
        assert.equal(app.dashboardStatusBanner.visible, true);
        assert.equal(app.dashboardStatusBanner.message, 'js.info.model_settings_auto_unloaded');
    }

    // 7. Escape key respects loading phase, then closes snapshot flow, then presets drawer, then modal,
    // and drawer open/close manages focus without stealing focus when closing the whole modal
    {
        const { app, context, focusedIds } = loadDashboard();
        assert.equal(app.presetsDrawerOverlay, false, 'presetsDrawerOverlay defaults to false without matchMedia');

        const toggleBtn = { id: 'presets-toggle', isConnected: true, focus() { focusedIds.push(this.id); } };
        const drawerCloseBtn = {
            id: 'presets-drawer-close',
            disabled: false,
            tabIndex: 0,
            matches: () => false,
            getClientRects: () => [{ width: 24, height: 24 }],
            focus() { focusedIds.push(this.id); },
        };
        const drawerEl = context.document.getElementById('ms-presets-drawer');
        drawerEl.querySelectorAll = () => [drawerCloseBtn];
        app.$refs = { presetsDrawerToggle: toggleBtn };

        app.showModelSettingsModal = true;
        context.document.activeElement = toggleBtn;
        app.togglePresetsDrawer();
        assert.equal(app.presetsDrawerOpen, true);
        assert.equal(focusedIds[focusedIds.length - 1], 'presets-drawer-close', 'Opening drawer moves focus into drawer');

        app.settingsApply = { open: true, mode: 'recipe', phase: 'loading', recipeText: '', result: null, candidates: null, error: '' };

        app.handleModelSettingsEscape();
        assert.equal(app.settingsApply.open, true, 'Escape during loading must not dismiss snapshot flow');
        assert.equal(app.presetsDrawerOpen, true);
        assert.equal(app.showModelSettingsModal, true);

        app.settingsApply.phase = 'input';
        app.handleModelSettingsEscape();
        assert.equal(app.settingsApply.open, false, 'First Escape dismisses active snapshot flow');
        assert.equal(app.presetsDrawerOpen, true, 'Drawer stays open after dismissing snapshot flow');
        assert.equal(app.showModelSettingsModal, true, 'Modal stays open after dismissing snapshot flow');

        app.handleModelSettingsEscape();
        assert.equal(app.presetsDrawerOpen, false, 'Second Escape closes presets drawer');
        assert.equal(app.showModelSettingsModal, true, 'Modal stays open after closing presets drawer');
        assert.equal(focusedIds[focusedIds.length - 1], 'presets-toggle', 'Closing drawer restores focus to toggle button');

        app.handleModelSettingsEscape();
        assert.equal(app.showModelSettingsModal, false, 'Third Escape closes modal');

        // Closing the whole modal directly while drawer is open must not steal focus back to drawer toggle
        const countBefore = focusedIds.length;
        app.showModelSettingsModal = true;
        context.document.activeElement = toggleBtn;
        app.togglePresetsDrawer();
        assert.equal(focusedIds.length, countBefore + 1);
        app.closeModelSettings();
        assert.equal(app.presetsDrawerOpen, false);
        assert.equal(app.showModelSettingsModal, false);
        assert.equal(focusedIds.length, countBefore + 1, 'closeModelSettings must not focus drawer toggle');
    }

    console.log('Progressive model settings modal UI checks passed');
})().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
