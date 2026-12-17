// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB_DIR = path.join(__dirname, '../omlx_web');
const EN_STRINGS = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'i18n/en.json'), 'utf8'));

function loadDashboard() {
    let alertCalls = 0;
    const context = {
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        window: {
            t: key => EN_STRINGS[key] || key,
            location: { href: '/admin' },
        },
        alert: () => { alertCalls += 1; },
        console,
    };
    vm.createContext(context);
    vm.runInContext(
        fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8'),
        context,
    );
    const app = context.dashboard();
    app.loadModels = async () => {};
    return { app, context, getAlertCalls: () => alertCalls };
}

test('loadModel records inline errors for 507, 409, 500, and network errors without calling alert()', async () => {
    const { app, context, getAlertCalls } = loadDashboard();
    app.models = [{ id: 'llama-70b-w4s', loaded: false, is_loading: false }];

    for (const [status, detail] of [
        [507, 'Insufficient memory (needs 38.2 GB, 24.0 GB available)'],
        [409, 'Model is already loading: llama-70b-w4s'],
        [500, 'Unexpected backend failure'],
    ]) {
        context.fetch = async () => ({
            ok: false,
            status,
            json: async () => ({ detail }),
        });
        await app.loadModel('llama-70b-w4s');
        assert.equal(getAlertCalls(), 0, `alert() must not be called for HTTP ${status}`);
        assert.equal(app.models[0].is_loading, false);
        assert.equal(app.modelActionError('llama-70b-w4s').action, 'load');
        assert.equal(app.modelActionError('llama-70b-w4s').message, detail);
    }

    context.fetch = async () => { throw new TypeError('Failed to fetch'); };
    await app.loadModel('llama-70b-w4s');
    assert.equal(getAlertCalls(), 0, 'alert() must not be called on network error');
    assert.equal(app.models[0].is_loading, false);
    assert.equal(app.modelActionError('llama-70b-w4s').action, 'load');
    assert.match(app.modelActionError('llama-70b-w4s').message, /Failed to load model.*Failed to fetch/);
});

test('unloadModel records inline error without alert(), and dismiss/retry clear it', async () => {
    const { app, context, getAlertCalls } = loadDashboard();
    app.models = [{ id: 'qwen-w6s', loaded: true, is_loading: false }];

    context.fetch = async () => ({
        ok: false,
        status: 409,
        json: async () => ({ detail: 'Model still loading: qwen-w6s' }),
    });
    await app.unloadModel('qwen-w6s');
    assert.equal(getAlertCalls(), 0);
    assert.equal(app.modelActionError('qwen-w6s').action, 'unload');
    assert.equal(app.modelActionError('qwen-w6s').message, 'Model still loading: qwen-w6s');

    // Dismiss clears the error.
    app.clearModelActionError('qwen-w6s');
    assert.equal(app.modelActionError('qwen-w6s'), null);

    // Re-trigger error and retry -> succeeds and clears error.
    await app.unloadModel('qwen-w6s');
    assert.ok(app.modelActionError('qwen-w6s'));
    const calledUrls = [];
    context.fetch = async url => {
        calledUrls.push(url);
        return { ok: true, status: 200, json: async () => ({ status: 'ok' }) };
    };
    await app.retryModelAction('qwen-w6s');
    assert.deepEqual(calledUrls, ['/admin/api/models/qwen-w6s/unload']);
    assert.equal(app.modelActionError('qwen-w6s'), null);
    assert.equal(app.models[0].loaded, false);
    assert.equal(getAlertCalls(), 0);
});

test('SymBlock badge label, Hadamard chip, and kernel tooltip formatting', () => {
    const { app } = loadDashboard();

    const w6s = { preset: 'w6s', hadamard: true, group_size: 128 };
    assert.equal(app.symBlockBadgeLabel(w6s), 'SymBlock W6S');
    assert.equal(app.symBlockHadamardLabel(w6s), 'FWHT-128');
    assert.equal(app.symBlockTooltip(w6s), 'GoMLX SymBlock W6S · FWHT-128 · GS=128 · NAX prefill');

    const hybrid = { preset: 'hybrid_w6_w4', hadamard: false, group_size: 128 };
    assert.equal(app.symBlockBadgeLabel(hybrid), 'SymBlock hybrid_w6_w4');
    assert.equal(app.symBlockHadamardLabel(hybrid), '');
    assert.equal(app.symBlockTooltip(hybrid), 'GoMLX SymBlock hybrid_w6_w4 · GS=128 · NAX prefill');

    assert.equal(app.symBlockBadgeLabel(null), '');
    assert.equal(app.symBlockHadamardLabel(null), '');
    assert.equal(app.symBlockTooltip(null), '');
});

test('templates wire interactive status, LoRA/virtual guards, inline errors, and SymBlock badges', () => {
    const modelsHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_models.html'), 'utf8');
    const settingsHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_settings.html'), 'utf8');
    const activeHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/blocks/_active_models.html'), 'utf8');
    const uiHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/components/ui.html'), 'utf8');

    assert.match(modelsHtml, /@click\.stop="loadModel\(model\.name\)"/);
    assert.match(modelsHtml, /@click\.stop="hover = false; unloadModel\(model\.name\)"/);
    assert.match(modelsHtml, /model\.model_format !== 'lora'/);
    assert.match(modelsHtml, /!managerModelInfo\(model\.name\)\?\.virtual/);
    assert.match(modelsHtml, /ui\.icon_button\('settings-2', 'openModelSettingsFromManager\(model\.name\)'/);
    assert.match(modelsHtml, /ui\.sym_block_badge\('managerModelInfo\(model\.name\)\?\.sym_block'\)/);
    assert.match(modelsHtml, /ui\.model_action_error\('model\.name'\)/);
    assert.match(modelsHtml, /modelSizeLabel\(model\)/);
    assert.match(modelsHtml, /min-h-\[36px\]/);
    assert.match(modelsHtml, /role="switch"/);

    const navbarHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_navbar.html'), 'utf8');
    const modalHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_modal_model_settings.html'), 'utf8');
    assert.doesNotMatch(settingsHtml, /activeTab === 'models'/);
    assert.doesNotMatch(settingsHtml, /settings\.tab\.models/);
    assert.doesNotMatch(navbarHtml, /navbar\.dropdown\.model_settings/);
    assert.match(modalHtml, /id="ms-state"/);
    assert.match(modalHtml, /updateModelSetting\(selectedModel\.id, 'is_favorite'/);
    assert.match(modalHtml, /updateModelSetting\(selectedModel\.id, 'is_pinned'/);
    assert.match(modalHtml, /updateModelSetting\(selectedModel\.id, 'is_hidden'/);
    assert.match(modalHtml, /updateModelSetting\(selectedModel\.id, 'is_default'/);

    assert.match(activeHtml, /ui\.sym_block_badge\('m\.sym_block'\)/);
    assert.match(activeHtml, /ui\.model_action_error\('m\.id'/);

    assert.match(uiHtml, /role="alert"/);
    assert.match(uiHtml, /retryModelAction/);
    assert.match(uiHtml, /clearModelActionError/);
});

test('unifiedManagerModels merges local, HF cache, virtual, and LoRA entries and sorts with favorites first', () => {
    const { app } = loadDashboard();
    app.hfModels = [
        { name: 'qwen-local', model_type: 'llm', model_format: 'mlx', size_bytes: 4000, size_formatted: '4.0 GB', location: 'local' },
        { name: 'gemma-hf', model_type: 'llm', model_format: 'mlx', size_bytes: 8000, size_formatted: '8.0 GB', location: 'hf_cache' },
        { name: 'my-lora', model_type: 'llm', model_format: 'lora', size_bytes: 200, size_formatted: '200 MB', location: 'local' },
    ];
    app.models = [
        { id: 'qwen-local', display_name: 'Qwen Local', settings: { model_alias: 'fast-qwen' }, type: 'llm', loaded: true, is_favorite: false, pinned: true, is_hidden: false, is_default: false, actual_size_formatted: '4.2 GB' },
        { id: 'gemma-hf', display_name: 'Gemma HF', type: 'llm', loaded: false, is_favorite: true, pinned: false, is_hidden: true, is_default: true },
        { id: 'virtual-router', display_name: 'Virtual Router', type: 'llm', virtual: true, loaded: false, is_favorite: false, pinned: false, is_hidden: false, is_default: false },
    ];

    const unified = app.unifiedManagerModels;
    assert.equal(unified.length, 4);
    assert.ok(unified.some(m => m.name === 'qwen-local' && m.has_disk_entry === true));
    assert.ok(unified.some(m => m.name === 'gemma-hf' && m.location === 'hf_cache'));
    assert.ok(unified.some(m => m.name === 'my-lora' && m.model_format === 'lora'));
    assert.ok(unified.some(m => m.name === 'virtual-router' && m.virtual === true && m.has_disk_entry === false));

    // Favorites always come first regardless of sort column.
    app.managerSortBy = 'pinned';
    app.managerSortOrder = 'desc';
    const byPinned = app.sortedManagerModels.map(m => m.name);
    assert.equal(byPinned[0], 'gemma-hf');
    assert.equal(byPinned[1], 'qwen-local');

    // Search filters by alias and display name.
    app.managerSearch = 'fast-qwen';
    assert.deepEqual(Array.from(app.sortedManagerModels, m => m.name), ['qwen-local']);
    app.managerSearch = 'Virtual Router';
    assert.deepEqual(Array.from(app.sortedManagerModels, m => m.name), ['virtual-router']);
});

test('legacy ?tab=settings&settingsTab=models URL and setSettingsTab redirect to Models -> Manager', () => {
    const replacedUrls = [];
    const context = {
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        window: {
            t: key => EN_STRINGS[key] || key,
            location: {
                href: 'http://localhost:8000/admin/dashboard?tab=settings&settingsTab=models',
                pathname: '/admin/dashboard',
                search: '?tab=settings&settingsTab=models',
                hash: '',
            },
            history: {
                replaceState: (_state, _title, url) => replacedUrls.push(url),
            },
        },
        URL,
        URLSearchParams,
        console,
    };
    vm.createContext(context);
    vm.runInContext(
        fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8'),
        context,
    );
    const app = context.dashboard();
    app.applyTabStateFromUrl();

    assert.equal(app.mainTab, 'models');
    assert.equal(app.modelsTab, 'manager');
    assert.equal(String(replacedUrls.at(-1)), 'http://localhost:8000/admin/dashboard?tab=models&modelsTab=manager');

    // Programmatic setSettingsTab('models') also redirects to Models -> Manager.
    app.mainTab = 'settings';
    app.activeTab = 'global';
    app.setSettingsTab('models');
    assert.equal(app.mainTab, 'models');
    assert.equal(app.modelsTab, 'manager');
    assert.equal(String(replacedUrls.at(-1)), 'http://localhost:8000/admin/dashboard?tab=models&modelsTab=manager');
});

test('updateModelSetting syncs both models list and selectedModel', async () => {
    const { app, context } = loadDashboard();
    app.models = [
        { id: 'model-a', is_favorite: false, pinned: false, is_hidden: false, is_default: true },
        { id: 'model-b', is_favorite: false, pinned: false, is_hidden: false, is_default: false },
    ];
    app.selectedModel = { ...app.models[1] };

    context.fetch = async () => ({ ok: true, status: 200, json: async () => ({ status: 'ok' }) });

    await app.updateModelSetting('model-b', 'is_default', true);
    assert.equal(app.models[0].is_default, false);
    assert.equal(app.models[1].is_default, true);
    assert.equal(app.selectedModel.is_default, true);

    await app.updateModelSetting('model-b', 'is_favorite', true);
    assert.equal(app.models[1].is_favorite, true);
    assert.equal(app.selectedModel.is_favorite, true);
});
