// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const EN_STRINGS = JSON.parse(
    fs.readFileSync(path.join(__dirname, '../omlx_web/i18n/en.json'), 'utf8'),
);

const source = fs.readFileSync(path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8');
function setup(fetch) {
    const alerts = [];
    const location = { href: '/admin/dashboard' };
    const app = vm.runInNewContext(source + '\n dashboard;', {
        localStorage: { getItem: () => null },
        window: {
            t: (key) => EN_STRINGS[key] || key,
            location,
            omlxToast: (_type, message) => alerts.push(message),
        },
        console: { error() {} },
        URL,
        fetch,
        alert: (message) => alerts.push(message),
    })();
    let refreshes = 0;
    app.loadStats = async () => {
        refreshes++;
    };
    app.showClearSsdCacheConfirm = true;
    app.showClearStatsConfirm = true;
    app.showClearAlltimeConfirm = true;
    app.showClearHotCacheConfirm = true;
    return { app, alerts, location, refreshes: () => refreshes };
}

test('SSD deletion refreshes usage after success', async () => {
    const state = setup(async (url, options) => {
        assert.equal(url, '/admin/api/ssd-cache/clear');
        assert.equal(options.method, 'POST');
        return { ok: true };
    });
    await state.app.clearSsdCache();
    assert.equal(state.refreshes(), 1);
    assert.equal(state.app.showClearSsdCacheConfirm, false);
    assert.deepEqual(state.alerts, []);
});

test('SSD deletion shows the busy or failed-cache message from the API', async () => {
    const detail = 'Model is busy; wait for active requests to finish';
    const state = setup(async () => ({ ok: false, status: 500, json: async () => ({ detail }) }));
    await state.app.clearSsdCache();
    assert.deepEqual(state.alerts, [detail]);
    assert.equal(state.refreshes(), 0);
    assert.equal(state.app.showClearSsdCacheConfirm, false);
});

for (const { method, url, confirmField, fallbackKey } of [
    {
        method: 'clearStats',
        url: '/admin/api/stats/clear',
        confirmField: 'showClearStatsConfirm',
        fallbackKey: 'js.error.clear_stats_failed',
    },
    {
        method: 'clearAlltimeStats',
        url: '/admin/api/stats/clear-alltime',
        confirmField: 'showClearAlltimeConfirm',
        fallbackKey: 'js.error.clear_alltime_stats_failed',
    },
    {
        method: 'clearHotCache',
        url: '/admin/api/hot-cache/clear',
        confirmField: 'showClearHotCacheConfirm',
        fallbackKey: 'js.error.clear_hot_cache_failed',
    },
    {
        method: 'clearSsdCache',
        url: '/admin/api/ssd-cache/clear',
        confirmField: 'showClearSsdCacheConfirm',
        fallbackKey: 'js.error.clear_ssd_cache_failed',
    },
]) {
    test(`${method} surfaces API detail, non-JSON fallback, network error, and 401 redirect`, async () => {
        assert.ok(EN_STRINGS[fallbackKey], `Missing i18n key ${fallbackKey}`);

        // 1. HTTP 500 with detail
        {
            const state = setup(async (reqUrl, options) => {
                assert.equal(reqUrl, url);
                assert.equal(options.method, 'POST');
                return { ok: false, status: 500, json: async () => ({ detail: 'Backend busy' }) };
            });
            await state.app[method]();
            assert.deepEqual(state.alerts, ['Backend busy']);
            assert.equal(state.refreshes(), 0);
            assert.equal(state.app[confirmField], false);
        }

        // 2. HTTP 502 with non-JSON body -> localized fallback toast
        {
            const state = setup(async () => ({
                ok: false,
                status: 502,
                json: async () => {
                    throw new SyntaxError('Unexpected token <');
                },
            }));
            await state.app[method]();
            assert.deepEqual(state.alerts, [EN_STRINGS[fallbackKey]]);
            assert.equal(state.refreshes(), 0);
            assert.equal(state.app[confirmField], false);
        }

        // 3. Network failure -> localized fallback toast
        {
            const state = setup(async () => {
                throw new TypeError('Failed to fetch');
            });
            await state.app[method]();
            assert.deepEqual(state.alerts, [EN_STRINGS[fallbackKey]]);
            assert.equal(state.refreshes(), 0);
            assert.equal(state.app[confirmField], false);
        }

        // 4. HTTP 401 -> redirects to /admin without error toast
        {
            const state = setup(async () => ({
                ok: false,
                status: 401,
                json: async () => ({ detail: 'Unauthorized' }),
            }));
            await state.app[method]();
            assert.equal(state.location.href, '/admin');
            assert.deepEqual(state.alerts, []);
            assert.equal(state.refreshes(), 0);
            assert.equal(state.app[confirmField], false);
        }
    });
}
