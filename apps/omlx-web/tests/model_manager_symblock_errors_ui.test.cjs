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

test('sortedManagerModels preserves sort order across columns, favorite precedence, alias search, and edge cases', () => {
    const { app } = loadDashboard();

    // Edge cases: null/empty models, missing ids, and duplicate ids (first-match semantics).
    app.models = null;
    assert.equal(app.managerModelInfo('anything'), undefined);
    assert.deepEqual(Array.from(app.unifiedManagerModels), []);

    app.models = [
        null,
        { display_name: 'Missing ID' },
        { id: 'dup-model', display_name: 'First Entry', loaded: true, is_favorite: false, model_type: 'vlm' },
        { id: 'dup-model', display_name: 'Second Entry', loaded: false, is_favorite: true, model_type: 'llm' },
    ];
    assert.equal(app.managerModelInfo('dup-model').display_name, 'First Entry');
    assert.equal(app.managerModelStatus('dup-model'), 'loaded');

    app.hfModels = [
        { name: 'zeta-vlm', display_name: 'Zeta VLM', model_type: 'vlm', model_format: 'mlx', size: 2000, location: 'local' },
        { name: 'alpha-llm', display_name: 'Alpha LLM', model_type: 'llm', model_format: 'mlx', size: 9000, location: 'local' },
        { name: 'mid-lora', display_name: 'Mid LoRA', model_type: 'llm', model_format: 'lora', size: 500, location: 'local' },
        { name: 'fav-small', display_name: 'Fav Small', model_type: 'llm', model_format: 'mlx', size: 1000, location: 'hf_cache' },
    ];
    app.models = [
        { id: 'zeta-vlm', loaded: false, is_loading: true, is_favorite: false, pinned: false, is_hidden: true, is_default: false, settings: { model_alias: 'vision-fast' } },
        { id: 'alpha-llm', loaded: true, is_loading: false, is_favorite: false, pinned: true, is_hidden: false, is_default: true, settings: {} },
        { id: 'fav-small', loaded: false, is_loading: false, is_favorite: true, pinned: false, is_hidden: false, is_default: false, settings: { model_alias: 'star-model' } },
    ];

    // Name asc: favorite first, then alphabetical.
    app.managerSortBy = 'name';
    app.managerSortOrder = 'asc';
    app.managerSearch = '';
    assert.deepEqual(
        Array.from(app.sortedManagerModels, m => m.name),
        ['fav-small', 'alpha-llm', 'mid-lora', 'zeta-vlm'],
    );

    // Name desc: favorite still first, non-favorites reverse alphabetical.
    app.managerSortOrder = 'desc';
    assert.deepEqual(
        Array.from(app.sortedManagerModels, m => m.name),
        ['fav-small', 'zeta-vlm', 'mid-lora', 'alpha-llm'],
    );

    // Size asc: favorite first, then size ascending.
    app.managerSortBy = 'size';
    app.managerSortOrder = 'asc';
    assert.deepEqual(
        Array.from(app.sortedManagerModels, m => m.name),
        ['fav-small', 'mid-lora', 'zeta-vlm', 'alpha-llm'],
    );

    // Type asc: favorite first, then llm < lora < vlm.
    app.managerSortBy = 'type';
    app.managerSortOrder = 'asc';
    assert.deepEqual(
        Array.from(app.sortedManagerModels, m => m.name),
        ['fav-small', 'alpha-llm', 'mid-lora', 'zeta-vlm'],
    );

    // Status desc: favorite first, then loaded (2) > loading (1) > unloaded (0) > none (-1).
    app.managerSortBy = 'status';
    app.managerSortOrder = 'desc';
    assert.deepEqual(
        Array.from(app.sortedManagerModels, m => m.name),
        ['fav-small', 'alpha-llm', 'zeta-vlm', 'mid-lora'],
    );

    // is_hidden desc and is_default desc keep favorite first.
    app.managerSortBy = 'is_hidden';
    app.managerSortOrder = 'desc';
    assert.equal(app.sortedManagerModels[0].name, 'fav-small');
    assert.equal(app.sortedManagerModels[1].name, 'zeta-vlm');

    app.managerSortBy = 'is_default';
    app.managerSortOrder = 'desc';
    assert.equal(app.sortedManagerModels[0].name, 'fav-small');
    assert.equal(app.sortedManagerModels[1].name, 'alpha-llm');

    // filterModelsByName falls back to managerModelInfo when item lacks settings.model_alias.
    const rawList = [
        { name: 'zeta-vlm', display_name: 'Zeta VLM' },
        { name: 'alpha-llm', display_name: 'Alpha LLM' },
    ];
    assert.deepEqual(
        Array.from(app.filterModelsByName(rawList, 'vision-fast'), m => m.name),
        ['zeta-vlm'],
    );
});

test('indexed managerModelInfo preserves reactive proxy identity across loadModels, updateModelSetting, loadModel, and unloadModel', async () => {
    const context = {
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        window: {
            t: key => EN_STRINGS[key] || key,
            location: { href: '/admin' },
        },
        alert: () => {},
        console,
    };
    vm.createContext(context);
    vm.runInContext(
        fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8'),
        context,
    );

    const mutations = [];
    const proxyCache = new WeakMap();
    function wrapReactive(obj) {
        if (!obj || typeof obj !== 'object') return obj;
        if (proxyCache.has(obj)) return proxyCache.get(obj);
        const proxy = new Proxy(obj, {
            get(target, prop, receiver) {
                const val = Reflect.get(target, prop, receiver);
                return val && typeof val === 'object' ? wrapReactive(val) : val;
            },
            set(target, prop, value, receiver) {
                if (target && typeof target.id === 'string') {
                    mutations.push(`${target.id}.${String(prop)}=${String(value)}`);
                }
                return Reflect.set(target, prop, value, receiver);
            },
        });
        proxyCache.set(obj, proxy);
        return proxy;
    }

    const app = wrapReactive(context.dashboard());
    let serverModels = [
        { id: 'model-1', loaded: false, is_loading: false, is_favorite: false, pinned: false, is_hidden: false, is_default: false },
        { id: 'model-2', loaded: true, is_loading: false, is_favorite: false, pinned: false, is_hidden: false, is_default: false },
    ];

    context.fetch = async (url) => {
        if (url === '/admin/api/models') {
            return { ok: true, status: 200, json: async () => ({ models: serverModels.map(m => ({ ...m })) }) };
        }
        return { ok: true, status: 200, json: async () => ({ status: 'ok' }) };
    };

    await app.loadModels();
    const info1 = app.managerModelInfo('model-1');
    assert.strictEqual(info1, app.models[0], 'cached entry must be the reactive element proxy');

    // In-place mutation via updateModelSetting must hit the reactive proxy and be immediately visible.
    await app.updateModelSetting('model-1', 'is_favorite', true);
    assert.equal(app.managerModelInfo('model-1').is_favorite, true);
    assert.ok(mutations.includes('model-1.is_favorite=true'));

    // loadModel sets is_loading=true on the reactive proxy, then loadModels refreshes the cache.
    serverModels = [
        { id: 'model-1', loaded: true, is_loading: false, is_favorite: true, pinned: false, is_hidden: false, is_default: false },
        { id: 'model-2', loaded: true, is_loading: false, is_favorite: false, pinned: false, is_hidden: false, is_default: false },
    ];
    await app.loadModel('model-1');
    assert.ok(mutations.includes('model-1.is_loading=true'));
    assert.equal(app.managerModelStatus('model-1'), 'loaded');

    // unloadModel sets loaded=false on the reactive proxy, then loadModels refreshes the cache.
    serverModels = [
        { id: 'model-1', loaded: false, is_loading: false, is_favorite: true, pinned: false, is_hidden: false, is_default: false },
        { id: 'model-2', loaded: true, is_loading: false, is_favorite: false, pinned: false, is_hidden: false, is_default: false },
    ];
    await app.unloadModel('model-1');
    assert.ok(mutations.includes('model-1.loaded=false'));
    assert.equal(app.managerModelStatus('model-1'), 'unloaded');
});

test('Models Manager render pass performs O(N) array element reads at N=100', () => {
    const { app } = loadDashboard();
    const N = 100;
    const hfModels = [];
    const rawModels = [];
    for (let i = 0; i < N; i += 1) {
        const name = `org/model-${String(N - i).padStart(4, '0')}`;
        hfModels.push({
            name,
            display_name: `Model ${String(N - i).padStart(4, '0')}`,
            model_type: i % 4 === 0 ? 'vlm' : 'llm',
            model_format: 'mlx',
            size: (i + 1) * 1024,
            location: 'local',
        });
        rawModels.push({
            id: name,
            display_name: `Model ${String(N - i).padStart(4, '0')}`,
            model_type: i % 4 === 0 ? 'vlm' : 'llm',
            loaded: i % 3 === 0,
            is_loading: i % 11 === 0,
            is_favorite: i % 10 === 0,
            pinned: i % 5 === 0,
            is_hidden: false,
            is_default: i === 0,
            settings: i % 3 === 0 ? { model_alias: `alias-${i}` } : {},
        });
    }

    let elementReads = 0;
    const countingModels = new Proxy(rawModels, {
        get(target, prop, receiver) {
            if (typeof prop === 'string' && /^\d+$/.test(prop)) {
                elementReads += 1;
            }
            return Reflect.get(target, prop, receiver);
        },
    });

    app.hfModels = hfModels;
    app.models = countingModels;
    app.managerSortBy = 'status';
    app.managerSortOrder = 'desc';
    app.managerSearch = 'model';

    const rows = app.sortedManagerModels;
    assert.equal(rows.length, N);

    // Simulate 31 template row bindings per row calling managerModelInfo and managerModelStatus.
    for (const row of rows) {
        for (let b = 0; b < 27; b += 1) {
            app.managerModelInfo(row.name);
        }
        for (let s = 0; s < 4; s += 1) {
            app.managerModelStatus(row.name);
        }
    }

    // One O(N) pass to populate cachedModelsMap + one O(N) pass in unifiedManagerModels for non-disk entries.
    // Linear scans would exceed 100,000 element reads at N=100.
    assert.ok(
        elementReads <= 2 * N + 10,
        `expected O(N) array element reads (<= ${2 * N + 10}), got ${elementReads}`,
    );
});
