// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const source = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/dashboard.js'),
    'utf8',
);

function createHarness(fetchImpl) {
    const timers = new Map();
    let nextTimerId = 1;
    const listeners = {};
    const fetchCalls = [];
    const location = { href: '/admin/dashboard', search: '', pathname: '/admin/dashboard' };

    const doc = {
        hidden: false,
        visibilityState: 'visible',
        addEventListener(event, fn) {
            if (!listeners[event]) listeners[event] = [];
            listeners[event].push(fn);
        },
        querySelector: () => null,
        querySelectorAll: () => [],
        getElementById: () => null,
        documentElement: { classList: { toggle() {}, add() {}, remove() {} } },
    };

    const win = {
        t: (key) => key,
        location,
        addEventListener() {},
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        omlxCount: null,
    };

    const setTimeoutStub = (fn, delay) => {
        const id = nextTimerId++;
        timers.set(id, { fn, delay });
        return id;
    };
    const clearTimeoutStub = (id) => {
        timers.delete(id);
    };

    const fetchStub = (url, opts) => {
        fetchCalls.push({ url, opts });
        return fetchImpl(url, opts);
    };

    const dashboardFactory = vm.runInNewContext(source + '\n dashboard;', {
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        window: win,
        document: doc,
        location,
        console: { error() {}, warn() {}, log() {} },
        URL,
        URLSearchParams,
        fetch: fetchStub,
        setTimeout: setTimeoutStub,
        clearTimeout: clearTimeoutStub,
        setInterval: () => {
            throw new Error('setInterval should not be used for stats/activity polling');
        },
        clearInterval: () => {},
        Date,
    });

    const app = dashboardFactory();
    app.$nextTick = (fn) => fn();
    app.ensureDashboardGrid = () => {};
    app.stopLogRefresh = () => {};
    app.stopManagerStatusRefresh = () => {};
    app.startManagerStatusRefresh = () => {};
    app.loadModels = async () => {};
    app.loadHFModels = async () => {};
    app.loadHFTasks = async () => {};
    app.loadOQTasks = async () => {};

    return {
        app,
        doc,
        win,
        location,
        listeners,
        timers,
        fetchCalls,
        getTimersByDelay(delay) {
            return [...timers.entries()]
                .filter(([, t]) => t.delay === delay)
                .map(([id, t]) => ({ id, ...t }));
        },
    };
}

function okJson(payload) {
    return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => payload,
    });
}

test('startStatsRefresh splits 500ms /admin/api/activity and 4000ms /admin/api/stats loops', async () => {
    const h = createHarness((url) => {
        if (url === '/admin/api/activity') {
            return okJson({
                active_models: {
                    models: [
                        {
                            id: 'qwen-3',
                            generating: [{ tokens_per_second: 64.5 }],
                            prefilling: [{ speed: 512.0 }],
                        },
                    ],
                },
            });
        }
        return okJson({
            total_requests: 10,
            active_models: { models: [] },
        });
    });

    await h.app.startStatsRefresh();

    // Initial activation fires 1 session stats + 1 alltime stats (not 4, and no immediate activity duplicate)
    assert.deepEqual(
        h.fetchCalls.map((c) => c.url),
        ['/admin/api/stats', '/admin/api/stats?scope=alltime'],
    );
    assert.equal(h.getTimersByDelay(500).length, 1);
    assert.equal(h.getTimersByDelay(4000).length, 1);

    // Fire the 500ms activity timer
    const activityTimer = h.getTimersByDelay(500)[0];
    await activityTimer.fn();

    assert.equal(h.fetchCalls[2].url, '/admin/api/activity');
    assert.equal(h.app.stats.active_models.models[0].id, 'qwen-3');
    assert.equal(h.app.avgGenTps, 64.5);
    assert.equal(h.app.avgPrefillTps, 512.0);
    assert.equal(h.getTimersByDelay(500).length, 1);

    // Fire the 4000ms stats timer (session scope only)
    const statsTimer = h.getTimersByDelay(4000)[0];
    await statsTimer.fn();

    assert.equal(h.fetchCalls[3].url, '/admin/api/stats');
    assert.equal(h.fetchCalls.length, 4);
    assert.equal(h.getTimersByDelay(4000).length, 1);

    h.app.stopStatsRefresh();
    assert.equal(h.timers.size, 0);
});

test('in-flight guards prevent overlapping requests on both loops and stopStatsRefresh prevents rescheduling', async () => {
    let resolveActivity;
    let resolveStats;
    const h = createHarness((url) => {
        if (url === '/admin/api/activity') {
            return new Promise((resolve) => {
                resolveActivity = () =>
                    resolve({
                        ok: true,
                        status: 200,
                        json: async () => ({ active_models: { models: [] } }),
                    });
            });
        }
        return new Promise((resolve) => {
            resolveStats = () =>
                resolve({
                    ok: true,
                    status: 200,
                    json: async () => ({ total_requests: 1, active_models: { models: [] } }),
                });
        });
    });

    // Start stats polling (first stats fetch stays pending)
    const initialPromise = h.app.startStatsRefresh();
    assert.equal(h.app._statsPollInFlight, true);
    assert.equal(h.fetchCalls.length, 1);

    // Concurrent _pollStats call while in flight must be ignored
    await h.app._pollStats(false);
    assert.equal(h.fetchCalls.length, 1);

    // Trigger activity poll while stats is in flight: independent loop runs
    const activityPromise = h.app._pollActivity();
    assert.equal(h.app._activityPollInFlight, true);
    assert.equal(h.fetchCalls.length, 2);

    // Concurrent _pollActivity call while in flight must be ignored
    await h.app._pollActivity();
    assert.equal(h.fetchCalls.length, 2);

    // Stop polling while both requests are still in flight
    h.app.stopStatsRefresh();
    assert.equal(h.timers.size, 0);

    // Resolve both in-flight requests: neither loop may reschedule after stop
    resolveActivity();
    await activityPromise;
    resolveStats();
    // Initial loadStats(true) also calls alltime; resolve it if triggered
    await new Promise((r) => setImmediate(r));
    if (h.fetchCalls.length === 3) {
        resolveStats();
    }
    await initialPromise;

    assert.equal(h.app._activityPollInFlight, false);
    assert.equal(h.app._statsPollInFlight, false);
    assert.equal(h.timers.size, 0);
});

test('handleMainTabChange and visibilitychange fire only 1 session + 1 alltime stats call', async () => {
    const h = createHarness(() => okJson({ active_models: { models: [] } }));

    // Simulate switching to the Status tab
    h.app.mainTab = 'status';
    await h.app.handleMainTabChange('status');
    assert.deepEqual(
        h.fetchCalls.map((c) => c.url),
        ['/admin/api/stats', '/admin/api/stats?scope=alltime'],
    );

    // Simulate leaving the Status tab
    h.app.mainTab = 'models';
    await h.app.handleMainTabChange('models');
    assert.equal(h.timers.size, 0);

    // Simulate returning to Status tab again
    h.fetchCalls.length = 0;
    h.app.mainTab = 'status';
    await h.app.handleMainTabChange('status');
    assert.deepEqual(
        h.fetchCalls.map((c) => c.url),
        ['/admin/api/stats', '/admin/api/stats?scope=alltime'],
    );

    // Simulate hiding and unhiding via visibilitychange
    h.doc.hidden = true;
    h.app.stopStatsRefresh();
    assert.equal(h.timers.size, 0);

    h.fetchCalls.length = 0;
    h.doc.hidden = false;
    await h.app.startStatsRefresh();
    assert.deepEqual(
        h.fetchCalls.map((c) => c.url),
        ['/admin/api/stats', '/admin/api/stats?scope=alltime'],
    );

    h.app.stopStatsRefresh();
});

test('401 redirect and stale-metric error banner work on /admin/api/activity', async () => {
    let mode = 'error';
    const h = createHarness((url) => {
        if (url === '/admin/api/activity') {
            if (mode === 'error') {
                return Promise.resolve({ ok: false, status: 500 });
            }
            if (mode === 'network') {
                return Promise.reject(new Error('offline'));
            }
            if (mode === '401') {
                return Promise.resolve({ ok: false, status: 401 });
            }
            return okJson({ active_models: { models: [] } });
        }
        return okJson({ active_models: { models: [] } });
    });

    await h.app.startStatsRefresh();

    // 500 sets stale banner
    await h.app._pollActivity();
    assert.equal(h.app.statsStale, true);
    assert.equal(h.app.statsError, 'status.stale_metrics.message');

    // Network error keeps stale banner
    mode = 'network';
    await h.app._pollActivity();
    assert.equal(h.app.statsStale, true);

    // Recovery clears stale banner
    mode = 'ok';
    await h.app._pollActivity();
    assert.equal(h.app.statsStale, false);
    assert.equal(h.app.statsError, '');

    // 401 redirects to /admin and stops polling
    mode = '401';
    await h.app._pollActivity();
    assert.equal(h.location.href, '/admin');
    assert.equal(h.app._statsPollingActive, false);
    assert.equal(h.timers.size, 0);
});
