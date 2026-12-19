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
    assert.doesNotMatch(modelsHtml, /<template x-if="managerModelsError && unifiedManagerModels\.length === 0">/);
    assert.match(modelsHtml, /<div x-show="unifiedManagerModels\.length === 0" class="px-6 py-10">/);
    assert.equal(
        (modelsHtml.match(/:aria-disabled="managerModelsRefreshing \? 'true' : 'false'"/g) || []).length,
        2,
    );
    assert.match(modelsHtml, /:aria-busy="managerModelsRefreshing \? 'true' : 'false'"/);

    // Loading state guard wrapped in persistent status_banner with aria-hidden spinner
    assert.match(
        modelsHtml,
        /ui\.status_banner\("!managerModelsError && managerModelsLoadState === 'loading' && unifiedManagerModels\.length === 0", kind='status'/,
    );
    assert.match(modelsHtml, /<div aria-hidden="true" class="inline-block w-5 h-5 border-2/);
    assert.match(modelsHtml, /models\.manager\.loading/);

    // Empty state strictly gated on managerModelsLoadState === 'empty' with CTAs
    assert.match(modelsHtml, /managerModelsLoadState === 'empty' && unifiedManagerModels\.length === 0/);
    assert.match(modelsHtml, /id="models-manager-search"/);
    assert.match(modelsHtml, /id="models-manager-open-downloader-btn"/);
    assert.match(modelsHtml, /id="models-manager-refresh-btn"/);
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

test('refreshManagerModels preserves managerModelsError during retry, announces transitions, and restores focus on recovery', async () => {
    const { app, context } = loadDashboard();
    const announcements = [];
    const focusCalls = [];
    context.window.omlxAnnounce = (msg, politeness) => {
        announcements.push({ msg, politeness });
    };
    context.window.omlxCommon = {
        focusFirstVisible(targets) {
            focusCalls.push(JSON.parse(JSON.stringify(targets)));
            return targets[0];
        },
    };

    // 1. First failure: announces loading, does NOT double-announce fresh error (status_banner handles it)
    context.fetch = async url => {
        if (url === '/admin/api/models') {
            return { ok: false, status: 500, json: async () => ({ detail: 'Server offline' }) };
        }
        return { ok: true, status: 200, json: async () => ({ models: [] }) };
    };
    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'error');
    assert.equal(app.managerModelsError, 'Server offline');
    assert.deepEqual(announcements, [
        { msg: EN_STRINGS['models.manager.loading'], politeness: 'polite' },
    ]);
    assert.equal(focusCalls.length, 0);

    // 2. Retry fails with the same error: managerModelsError stays intact while in flight and re-announces assertively
    let resolveRetry;
    context.fetch = async url => {
        if (url === '/admin/api/models') {
            return new Promise(resolve => {
                resolveRetry = () => resolve({
                    ok: false,
                    status: 500,
                    json: async () => ({ detail: 'Server offline' }),
                });
            });
        }
        return { ok: true, status: 200, json: async () => ({ models: [] }) };
    };
    const pendingRetry = app.refreshManagerModels();
    assert.equal(app.managerModelsRefreshing, true);
    assert.equal(app.managerModelsError, 'Server offline');
    assert.equal(app.managerModelsLoadState, 'error');

    resolveRetry();
    await pendingRetry;
    assert.equal(app.managerModelsRefreshing, false);
    assert.equal(app.managerModelsError, 'Server offline');
    assert.deepEqual(announcements.slice(1), [
        { msg: EN_STRINGS['models.manager.loading'], politeness: 'polite' },
        { msg: `${EN_STRINGS['models.manager.load_error_title']}. Server offline`, politeness: 'assertive' },
    ]);
    assert.equal(focusCalls.length, 0);

    // 3. Retry succeeds with models -> announces ready count and moves focus to search input (or Refresh fallback)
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
            json: async () => ({ models: [{ name: 'qwen-4b', model_format: 'mlx', size_bytes: 1024 }] }),
        };
    };
    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'ready');
    assert.equal(app.managerModelsError, '');
    assert.deepEqual(announcements.slice(3), [
        { msg: EN_STRINGS['models.manager.loading'], politeness: 'polite' },
        { msg: EN_STRINGS['models.manager.models_count'].replace('{count}', 1), politeness: 'polite' },
    ]);
    assert.deepEqual(focusCalls, [['#models-manager-search', '#models-manager-refresh-btn']]);

    // 4. Error -> Retry succeeds with zero models -> announces empty and focuses Open Downloader
    app.models = [];
    app.hfModels = [];
    app.managerModelsError = 'Temporary failure';
    app.managerModelsLoadState = 'error';
    context.fetch = async () => ({ ok: true, status: 200, json: async () => ({ models: [] }) });
    await app.refreshManagerModels();
    assert.equal(app.managerModelsLoadState, 'empty');
    assert.equal(app.managerModelsError, '');
    assert.deepEqual(announcements.slice(5), [
        { msg: EN_STRINGS['models.manager.loading'], politeness: 'polite' },
        { msg: EN_STRINGS['models.manager.no_models'], politeness: 'polite' },
    ]);
    assert.deepEqual(focusCalls[1], ['#models-manager-open-downloader-btn', '#models-manager-refresh-btn']);

    // 5. Silent refresh never announces and never moves focus, even when exiting error state
    const countBeforeSilent = announcements.length;
    const focusBeforeSilent = focusCalls.length;
    app.managerModelsError = 'Background error';
    app.managerModelsLoadState = 'error';
    await app.refreshManagerModels({ silent: true });
    assert.equal(app.managerModelsLoadState, 'empty');
    assert.equal(app.managerModelsError, '');
    assert.equal(announcements.length, countBeforeSilent);
    assert.equal(focusCalls.length, focusBeforeSilent);
});
