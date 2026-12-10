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
    assert.match(modelsHtml, /@click\.stop="unloadModel\(model\.name\)"/);
    assert.match(modelsHtml, /model\.model_format !== 'lora'/);
    assert.match(modelsHtml, /!managerModelInfo\(model\.name\)\?\.virtual/);
    assert.match(modelsHtml, /ui\.icon_button\('settings-2', 'openModelSettingsFromManager\(model\.name\)'/);
    assert.match(modelsHtml, /ui\.sym_block_badge\('managerModelInfo\(model\.name\)\?\.sym_block'\)/);
    assert.match(modelsHtml, /ui\.model_action_error\('model\.name'\)/);

    assert.match(settingsHtml, /ui\.sym_block_badge\('model\.sym_block'\)/);
    assert.match(settingsHtml, /ui\.model_action_error\('model\.id'/);

    assert.match(activeHtml, /ui\.sym_block_badge\('m\.sym_block'\)/);
    assert.match(activeHtml, /ui\.model_action_error\('m\.id'/);

    assert.match(uiHtml, /role="alert"/);
    assert.match(uiHtml, /retryModelAction/);
    assert.match(uiHtml, /clearModelActionError/);
});
