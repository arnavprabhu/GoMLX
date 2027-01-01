// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const dashboardSource = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/dashboard.js'),
    'utf8',
);
const enJson = JSON.parse(
    fs.readFileSync(path.join(__dirname, '../omlx_web/i18n/en.json'), 'utf8'),
);

function createFixture({ confirmResult = true, fetchImpl } = {}) {
    const confirms = [];
    const listeners = {};
    const fetchCalls = [];
    let currentConfirmResult = confirmResult;
    let currentFetch =
        fetchImpl ||
        (async () => ({
            ok: true,
            status: 200,
            headers: { get: () => null },
            json: async () => ({ status: 'ok', settings: {} }),
        }));

    const win = {
        t: (key) => enJson[key] || key,
        location: { href: 'http://127.0.0.1:8000/admin/dashboard', search: '', hash: '' },
        history: { replaceState() {} },
        addEventListener: (event, fn) => {
            listeners[event] = listeners[event] || [];
            listeners[event].push(fn);
        },
        removeEventListener: () => {},
        omlxConfirm: async (opts) => {
            confirms.push(opts);
            return currentConfirmResult;
        },
        omlxToast: () => {},
        omlxAnnounce: () => {},
        omlxCommon: {
            applyTheme() {},
            checkForUpdate() {},
            startUpdateCheckTimer() {},
        },
    };

    const context = {
        window: win,
        document: {
            hidden: false,
            activeElement: null,
            addEventListener: () => {},
            getElementById: () => null,
            querySelector: () => null,
            querySelectorAll: () => [],
        },
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        fetch: async (url, init) => {
            fetchCalls.push({ url, init });
            return currentFetch(url, init);
        },
        URLSearchParams,
        HTMLElement: function HTMLElement() {},
        console: { ...console, error: () => {} },
        setTimeout,
        clearTimeout,
        setInterval: () => 1,
        clearInterval: () => {},
    };

    vm.createContext(context);
    vm.runInContext(dashboardSource, context);
    const app = context.dashboard();
    app.$nextTick = (fn) => fn();
    app.$watch = () => {};
    app.$refs = {};
    app.loadModels = async () => {};
    app.loadProfilesForModel = async () => {};
    app.loadTemplates = async () => {};
    app.loadLoraAdapters = async () => {};
    app.openPrefillHelper = () => {
        app.prefillHelper = {
            modelId: app.selectedModel?.id || null,
            candidates: [],
            loading: false,
            status: null,
            busy: false,
            original: { prefill_helper_node_id: null, prefill_helper_layers: null },
            applied: false,
        };
    };
    app.reasoningParsers = ['qwen3'];

    const sampleModel = {
        id: 'sample-model',
        name: 'sample-model',
        model_type: 'llm',
        settings: { temperature: 0.7, max_tokens: 2048 },
    };
    app.models = [sampleModel];

    return {
        app,
        win,
        confirms,
        listeners,
        fetchCalls,
        sampleModel,
        setConfirmResult(val) {
            currentConfirmResult = val;
        },
        setFetchImpl(fn) {
            currentFetch = fn;
        },
    };
}

test('modelSettingsDirty tracks edits, reverts, and prefillHelper.applied', async () => {
    const { app, sampleModel, confirms } = createFixture();
    await app.openModelSettings(sampleModel);

    assert.equal(app.showModelSettingsModal, true);
    assert.equal(app.modelSettingsDirty, false);

    // Editing a field marks the form dirty
    app.modelSettings.temperature = '0.9';
    assert.equal(app.modelSettingsDirty, true);

    // Reverting back to baseline restores clean state
    app.modelSettings.temperature = 0.7;
    assert.equal(app.modelSettingsDirty, false);

    // Applying a prefill helper marks the form dirty even without field diffs
    app.prefillHelper.applied = true;
    assert.equal(app.modelSettingsDirty, true);

    app.prefillHelper.applied = false;
    assert.equal(app.modelSettingsDirty, false);

    // Clean close happens immediately with no confirmation prompt
    const closed = await app.closeModelSettings();
    assert.equal(closed, true);
    assert.equal(app.showModelSettingsModal, false);
    assert.equal(confirms.length, 0);
});

test('dirty close prompts with danger omlxConfirm and keeps modal open when cancelled', async () => {
    const { app, sampleModel, confirms, setConfirmResult } = createFixture({
        confirmResult: false,
    });
    await app.openModelSettings(sampleModel);
    app.modelSettings.model_alias = 'my-custom-alias';
    assert.equal(app.modelSettingsDirty, true);

    // Backdrop / Escape / X / Cancel all route through closeModelSettings()
    const escapeResult = await app.handleModelSettingsEscape();
    assert.equal(escapeResult, false);
    assert.equal(app.showModelSettingsModal, true);
    assert.equal(app.modelSettings.model_alias, 'my-custom-alias');
    assert.equal(confirms.length, 1);
    assert.equal(confirms[0].variant, 'danger');
    assert.equal(confirms[0].title, enJson['modal.model_settings.unsaved_dialog_title']);
    assert.equal(confirms[0].message, enJson['modal.model_settings.unsaved_dialog_message']);
    assert.equal(confirms[0].confirmLabel, enJson['modal.model_settings.discard_changes']);
    assert.equal(confirms[0].cancelLabel, enJson['modal.model_settings.keep_editing']);

    // Confirming discard closes the modal
    setConfirmResult(true);
    const closeResult = await app.closeModelSettings();
    assert.equal(closeResult, true);
    assert.equal(app.showModelSettingsModal, false);
    assert.equal(confirms.length, 2);
});

test('handleModelSettingsEscape closes nested overlays before prompting on dirty modal', async () => {
    const { app, sampleModel, confirms } = createFixture({ confirmResult: false });
    await app.openModelSettings(sampleModel);
    app.modelSettings.model_alias = 'edited';
    app.presetsDrawerOpen = true;
    app.modelSettingsSearch = 'temp';
    app.applyModelSettingsSearch();

    // First Escape clears search without prompting
    await app.handleModelSettingsEscape();
    assert.equal(app.modelSettingsSearch, '');
    assert.equal(confirms.length, 0);
    assert.equal(app.showModelSettingsModal, true);

    // Second Escape closes presets drawer without prompting
    await app.handleModelSettingsEscape();
    assert.equal(app.presetsDrawerOpen, false);
    assert.equal(confirms.length, 0);
    assert.equal(app.showModelSettingsModal, true);

    // Third Escape prompts via guarded closeModelSettings
    await app.handleModelSettingsEscape();
    assert.equal(confirms.length, 1);
    assert.equal(app.showModelSettingsModal, true);
});

test('confirming discard with prefillHelper.applied awaits _apiJson rollback and handles errors', async () => {
    const { app, win, sampleModel, fetchCalls, setFetchImpl } = createFixture({
        confirmResult: true,
    });
    await app.openModelSettings(sampleModel);
    app.prefillHelper.original = { prefill_helper_node_id: null, prefill_helper_layers: null };
    app.prefillHelper.applied = true;

    // 1. HTTP 500 surfaces error in modelSettingsSaveError and keeps modal open
    setFetchImpl(async () => ({
        ok: false,
        status: 500,
        headers: { get: () => null },
        json: async () => ({ detail: 'Rollback failed on server' }),
    }));
    const failedHttp = await app.closeModelSettings();
    assert.equal(failedHttp, false);
    assert.equal(app.showModelSettingsModal, true);
    assert.equal(app.prefillHelper.applied, true);
    assert.equal(app.modelSettingsSaveError, 'Rollback failed on server');
    assert.equal(fetchCalls.length, 1);
    assert.equal(fetchCalls[0].url, '/admin/api/models/sample-model/settings');
    assert.equal(fetchCalls[0].init.method, 'PUT');

    // 2. Network error surfaces error in modelSettingsSaveError and keeps modal open
    setFetchImpl(async () => {
        throw new Error('Connection reset');
    });
    const failedNet = await app.closeModelSettings();
    assert.equal(failedNet, false);
    assert.equal(app.showModelSettingsModal, true);
    assert.equal(app.prefillHelper.applied, true);
    assert.match(app.modelSettingsSaveError, /Connection reset/);

    // 3. HTTP 401 redirects to /admin without closing modal
    setFetchImpl(async () => ({
        ok: false,
        status: 401,
        headers: { get: () => null },
        json: async () => ({ detail: 'Unauthorized' }),
    }));
    const redirected = await app.closeModelSettings();
    assert.equal(redirected, false);
    assert.equal(win.location.href, '/admin');
    assert.equal(app.showModelSettingsModal, true);

    // 4. HTTP 200 restores model.settings, clears prefillHelper.applied, and closes modal
    setFetchImpl(async () => ({
        ok: true,
        status: 200,
        headers: { get: () => null },
        json: async () => ({ status: 'ok' }),
    }));
    const succeeded = await app.closeModelSettings();
    assert.equal(succeeded, true);
    assert.equal(app.showModelSettingsModal, false);
    assert.equal(app.prefillHelper.applied, false);
    assert.equal(app.modelSettingsSaveError, '');
    assert.equal(sampleModel.settings.prefill_helper_node_id, null);
    assert.equal(sampleModel.settings.prefill_helper_layers, null);
});

test('beforeunload guards page reload when Model Settings modal is open and dirty', async () => {
    const { app, sampleModel, listeners } = createFixture();
    // Register _handleBeforeUnload by mimicking init()'s listener setup or calling init's handler directly
    // Verify the exact handler bound during init by running the relevant snippet from init
    app._handleBeforeUnload = null;
    app.loadGlobalSettings = async () => {};
    app.loadStats = async () => {};
    app.startStatsRefresh = () => {};
    app.loadServerInfo = async () => {};
    app.loadLogs = async () => {};
    app.startLogRefresh = () => {};
    app.loadOQTasks = async () => {};
    app.startOQRefresh = () => {};
    app.loadUploadTasks = async () => {};
    app.startUploadRefresh = () => {};
    app.pollPrefillLending = async () => {};
    app.loadCustomTheme = async () => {};
    app.applyTabStateFromUrl = () => {};
    app.settingsScrollToHash = () => {};
    await app.init();

    const handler = listeners.beforeunload?.[0];
    assert.equal(typeof handler, 'function');

    await app.openModelSettings(sampleModel);

    // Clean modal: no preventDefault
    let prevented = false;
    const cleanEvent = {
        preventDefault() {
            prevented = true;
        },
        returnValue: undefined,
    };
    handler(cleanEvent);
    assert.equal(prevented, false);

    // Dirty open modal: prevents unload
    app.modelSettings.temperature = '0.2';
    const dirtyEvent = {
        preventDefault() {
            prevented = true;
        },
        returnValue: undefined,
    };
    handler(dirtyEvent);
    assert.equal(prevented, true);
    assert.equal(dirtyEvent.returnValue, '');

    // Closed dirty modal: no preventDefault
    app.showModelSettingsModal = false;
    prevented = false;
    const closedEvent = {
        preventDefault() {
            prevented = true;
        },
        returnValue: undefined,
    };
    handler(closedEvent);
    assert.equal(prevented, false);
});

test('_applySettingsResponse and applyANETuningRecommendation refresh _modelSettingsBaseline', async () => {
    const { app, sampleModel, setFetchImpl } = createFixture();
    await app.openModelSettings(sampleModel);

    // _applySettingsResponse refreshes baseline
    await app._applySettingsResponse({
        settings: { temperature: 0.35, max_tokens: 4096 },
    });
    assert.equal(app.modelSettingsDirty, false);

    // applyANETuningRecommendation refreshes baseline
    app.aneTuning = {
        ...app.aneTuning,
        modelId: sampleModel.id,
        applying: false,
        applied: false,
        error: '',
        status: {
            model_id: sampleModel.id,
            recommendation: {
                backend: 'k2',
                enabled: true,
                sequence_length: 2048,
                mlp_fraction: 0.5,
                shared_fraction: 0.25,
            },
        },
    };
    setFetchImpl(async () => ({
        ok: true,
        status: 200,
        headers: { get: () => null },
        json: async () => ({
            settings: {
                temperature: 0.35,
                max_tokens: 4096,
                qwen35_ane_prefill_enabled: true,
                qwen35_ane_prefill_sequence_length: 2048,
                qwen35_ane_prefill_fraction: 0.5,
                qwen35_ane_prefill_shared_fraction: 0.25,
            },
        }),
    }));
    await app.applyANETuningRecommendation();
    assert.equal(app.aneTuning.applied, true);
    assert.equal(app.modelSettingsDirty, false);
});
