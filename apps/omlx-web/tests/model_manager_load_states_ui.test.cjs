// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB_DIR = path.join(__dirname, '../omlx_web');
const EN_STRINGS = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'i18n/en.json'), 'utf8'));

function loadDashboard() {
    const timers = [];
    const context = {
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        document: { hidden: false },
        window: {
            t: key => EN_STRINGS[key] || key,
            location: { href: '/admin/dashboard' },
        },
        setInterval: (fn, ms) => {
            const handle = { fn, ms, cleared: false };
            timers.push(handle);
            return handle;
        },
        clearInterval: handle => {
            if (handle) handle.cleared = true;
        },
        console,
    };
    vm.createContext(context);
    vm.runInContext(
        fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8'),
        context,
    );
    const app = context.dashboard();
    return { app, context, timers };
}

test('Models Manager starts in loading state and transitions to empty or ready after fetch', async () => {
    const { app, context } = loadDashboard();

    // Startup state suppresses the empty directory message before first fetch finishes.
    assert.equal(app.managerModelsLoadState, 'loading');
    assert.equal(app.managerModelsRefreshing, false);
    assert.equal(app.managerModelsError, '');
    assert.equal('hfModelsLoaded' in app, false);

    // Empty responses transition to explicit empty state.
    context.fetch = async () => ({
        ok: true,
        status: 200,
        json: async () => ({ models: [] }),
    });
    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'empty');
    assert.equal(app.managerModelsError, '');
    assert.equal(app.managerModelsRefreshing, false);

    // Non-empty response transitions to ready state.
    context.fetch = async url => {
        if (url === '/admin/api/models') {
            return {
                ok: true,
                status: 200,
                json: async () => ({ models: [{ id: 'qwen-4b', loaded: false }] }),
            };
        }
        return {
            ok: true,
            status: 200,
            json: async () => ({ models: [{ name: 'qwen-4b', model_format: 'mlx', size_bytes: 1000 }] }),
        };
    };
    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'ready');
    assert.equal(app.managerModelsError, '');
    assert.equal(app.unifiedManagerModels.length, 1);
});

test('failed fetches set error state with detail or fallback and retry clears error on recovery', async () => {
    const { app, context } = loadDashboard();

    // Server error with detail message
    context.fetch = async url => {
        if (url === '/admin/api/models') {
            return { ok: false, status: 500, json: async () => ({ detail: 'Disk scan timed out' }) };
        }
        return { ok: true, status: 200, json: async () => ({ models: [] }) };
    };
    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'error');
    assert.equal(app.managerModelsError, 'Disk scan timed out');
    assert.equal(app.managerModelsRefreshing, false);

    // Network failure falls back to localized error message
    context.fetch = async () => { throw new TypeError('Failed to fetch'); };
    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'error');
    assert.match(app.managerModelsError, /The server could not be reached.*Failed to fetch/);

    // Retry succeeds -> clears error and transitions to empty
    context.fetch = async () => ({ ok: true, status: 200, json: async () => ({ models: [] }) });
    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'empty');
    assert.equal(app.managerModelsError, '');
});

test('partial failure keeps loaded model rows visible while showing inline error', async () => {
    const { app, context } = loadDashboard();

    context.fetch = async url => {
        if (url === '/admin/api/models') {
            return {
                ok: true,
                status: 200,
                json: async () => ({ models: [{ id: 'llama-8b', loaded: true }] }),
            };
        }
        return {
            ok: false,
            status: 503,
            json: async () => ({ detail: 'HF cache unavailable' }),
        };
    };

    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'error');
    assert.equal(app.managerModelsError, 'HF cache unavailable');
    assert.equal(app.unifiedManagerModels.length, 1);
    assert.equal(app.unifiedManagerModels[0].name, 'llama-8b');
});

test('refreshManagerModels disables/spins during manual refresh, while silent polling does not', async () => {
    const { app, context, timers } = loadDashboard();
    app.models = [{ id: 'existing-model', loaded: false }];
    app.hfModels = [{ name: 'existing-model', model_format: 'mlx', size_bytes: 2048 }];
    app.managerModelsLoadState = 'ready';

    let resolveModels;
    let fetchCount = 0;
    context.fetch = async url => {
        fetchCount += 1;
        if (url === '/admin/api/models') {
            return new Promise(resolve => {
                resolveModels = () => resolve({
                    ok: true,
                    status: 200,
                    json: async () => ({ models: [{ id: 'existing-model', loaded: true }] }),
                });
            });
        }
        return {
            ok: true,
            status: 200,
            json: async () => ({ models: [{ name: 'existing-model', model_format: 'mlx', size_bytes: 2048 }] }),
        };
    };

    // Manual refresh sets managerModelsRefreshing = true and blocks concurrent calls
    const pending = app.refreshManagerModels();
    assert.equal(app.managerModelsRefreshing, true);
    assert.equal(app.unifiedManagerModels.length, 1);

    // Re-entrant call while refreshing is ignored
    await app.refreshManagerModels();
    assert.equal(fetchCount, 2);

    resolveModels();
    await pending;
    assert.equal(app.managerModelsRefreshing, false);
    assert.equal(app.managerModelsLoadState, 'ready');

    // Background polling passes silent: true -> does not spin Refresh or clear models on error
    app.mainTab = 'models';
    app.modelsTab = 'manager';
    let silentResolve;
    context.fetch = async url => {
        if (url === '/admin/api/models') {
            return new Promise(resolve => {
                silentResolve = () => resolve({
                    ok: false,
                    status: 502,
                    json: async () => ({ detail: 'Temporary gateway error' }),
                });
            });
        }
        return {
            ok: true,
            status: 200,
            json: async () => ({ models: [{ name: 'existing-model', model_format: 'mlx', size_bytes: 2048 }] }),
        };
    };

    app.startManagerStatusRefresh();
    assert.equal(timers.length, 1);
    timers[0].fn();
    assert.equal(app.managerModelsRefreshing, false);
    assert.equal(app.managerModelsLoadState, 'ready');
    assert.equal(app.unifiedManagerModels.length, 1);

    silentResolve();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(app.managerModelsRefreshing, false);
    assert.equal(app.managerModelsLoadState, 'error');
    assert.equal(app.managerModelsError, 'Temporary gateway error');
    assert.equal(app.unifiedManagerModels.length, 1);
});

test('HTTP 401 redirect skips setting managerModelsError', async () => {
    const { app, context } = loadDashboard();

    context.fetch = async () => ({
        ok: false,
        status: 401,
        json: async () => ({ detail: 'Unauthorized' }),
    });

    await app.refreshManagerModels();
    assert.equal(context.window.location.href, '/admin');
    assert.equal(app.managerModelsError, '');
    assert.notEqual(app.managerModelsLoadState, 'error');
});

test('_models.html wires Refresh disabled/spinner, status_banner alert, loading state, and empty CTAs', () => {
    const modelsHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_models.html'), 'utf8');

    // Refresh button
    assert.match(modelsHtml, /@click="refreshManagerModels\(\)"/);
    assert.match(modelsHtml, /:disabled="managerModelsRefreshing"/);
    assert.match(modelsHtml, /:class="managerModelsRefreshing && 'animate-spin'"/);

    // Inline error banner via ui.status_banner with kind='alert'
    assert.match(modelsHtml, /ui\.status_banner\('managerModelsError', kind='alert'/);
    assert.match(modelsHtml, /models\.manager\.load_error_title/);
    assert.match(modelsHtml, /x-text="managerModelsError"/);

    // Loading state guard
    assert.match(modelsHtml, /managerModelsLoadState === 'loading' && unifiedManagerModels\.length === 0/);
    assert.match(modelsHtml, /models\.manager\.loading/);

    // Empty state strictly gated on managerModelsLoadState === 'empty' with CTAs
    assert.match(modelsHtml, /managerModelsLoadState === 'empty' && unifiedManagerModels\.length === 0/);
    assert.match(modelsHtml, /@click="setModelsTab\('downloader'\)"/);
    assert.match(modelsHtml, /@click="openRecommendations\(\)"/);
    assert.match(modelsHtml, /models\.manager\.open_downloader/);
    assert.match(modelsHtml, /models\.manager\.see_recommended/);

    // All new i18n keys exist in en.json
    for (const key of [
        'models.manager.loading',
        'models.manager.load_error_title',
        'models.manager.load_error_fallback',
        'models.manager.open_downloader',
        'models.manager.see_recommended',
    ]) {
        assert.ok(EN_STRINGS[key], `Missing i18n key in en.json: ${key}`);
    }
});
