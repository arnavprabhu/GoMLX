/* SPDX-License-Identifier: Apache-2.0 */
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const JS_DIR = path.join(__dirname, '..', 'omlx_web', 'static', 'js');
const COMMON_SOURCE = fs.readFileSync(path.join(JS_DIR, 'common.js'), 'utf8');
const CLUSTER_SOURCE = fs.readFileSync(path.join(JS_DIR, 'cluster.js'), 'utf8');
const DASHBOARD_SOURCE = fs.readFileSync(path.join(JS_DIR, 'dashboard.js'), 'utf8');

function createBrowserEnv({ initialPaused = false, fetchImpl } = {}) {
    const storage = new Map();
    if (initialPaused) storage.set('omlx-telemetry-paused', 'true');

    const windowListeners = new Map();
    const docListeners = new Map();
    const announced = [];
    const intervals = [];
    const cleared = [];

    const windowObj = {
        location: { search: '', hash: '', href: 'http://localhost:8000/admin/dashboard' },
        history: { replaceState() {}, pushState() {} },
        matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
        t: (key) => `tr:${key}`,
        omlxAnnounce: (msg, politeness) => announced.push([msg, politeness]),
        addEventListener(type, fn) {
            if (!windowListeners.has(type)) windowListeners.set(type, new Set());
            windowListeners.get(type).add(fn);
        },
        removeEventListener(type, fn) {
            windowListeners.get(type)?.delete(fn);
        },
        dispatchEvent(evt) {
            for (const fn of (windowListeners.get(evt.type) || [])) fn(evt);
            return true;
        },
    };

    const documentObj = {
        hidden: false,
        visibilityState: 'visible',
        documentElement: {
            lang: 'en',
            setAttribute() {},
            getAttribute() { return null; },
        },
        body: { appendChild() {}, removeChild() {} },
        addEventListener(type, fn) {
            if (!docListeners.has(type)) docListeners.set(type, new Set());
            docListeners.get(type).add(fn);
        },
        removeEventListener(type, fn) {
            docListeners.get(type)?.delete(fn);
        },
        dispatchEvent(evt) {
            for (const fn of (docListeners.get(evt.type) || [])) fn(evt);
            return true;
        },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        getElementById() { return null; },
    };

    class FakeCustomEvent {
        constructor(type, init = {}) {
            this.type = type;
            this.detail = init.detail;
        }
    }

    const context = vm.createContext({
        window: windowObj,
        document: documentObj,
        localStorage: {
            getItem: (k) => (storage.has(k) ? storage.get(k) : null),
            setItem: (k, v) => { storage.set(k, String(v)); },
            removeItem: (k) => { storage.delete(k); },
        },
        CustomEvent: FakeCustomEvent,
        AbortController,
        URLSearchParams,
        Intl,
        console,
        fetch: fetchImpl || (async () => ({ ok: true, status: 200, json: async () => ({}) })),
        setInterval: (fn, ms) => {
            const handle = { id: intervals.length + 1, fn, ms, active: true };
            intervals.push(handle);
            return handle;
        },
        clearInterval: (handle) => {
            if (handle) {
                handle.active = false;
                cleared.push(handle.id);
            }
        },
        setTimeout: (fn, ms) => ({ fn, ms }),
        clearTimeout() {},
    });

    vm.runInContext(COMMON_SOURCE, context);
    return { context, storage, announced, intervals, cleared, documentObj, windowObj };
}

test('clusterWizard stops 1s tick polling when paused, supports manual refresh, and keeps stagingTimer intact', async () => {
    const requestedUrls = [];
    const env = createBrowserEnv({
        initialPaused: false,
        fetchImpl: async (url) => {
            requestedUrls.push(url);
            return {
                ok: true,
                status: 200,
                json: async () => {
                    if (url.includes('/devices')) return { devices: [] };
                    if (url.includes('/deployments')) return { deployments: [] };
                    if (url.includes('/runtime')) return { state: 'idle' };
                    return {};
                },
            };
        },
    });
    vm.runInContext(CLUSTER_SOURCE, env.context);

    const wizard = env.context.clusterWizard();
    wizard.mainTab = 'cluster';
    wizard.$watch = () => {};

    // Active polling starts on init
    wizard.init();
    await new Promise(r => setImmediate(r));
    assert.equal(env.intervals.length, 1);
    assert.equal(env.intervals[0].ms, 1000);
    assert.equal(env.intervals[0].active, true);
    const initialCount = requestedUrls.length;
    assert.ok(initialCount > 0);

    // Simulate active stagingTimer before pausing telemetry
    const fakeStagingTimer = { id: 'staging', active: true };
    wizard.stagingTimer = fakeStagingTimer;

    // Pause live updates via shared controller
    wizard.toggleTelemetryPaused();
    assert.equal(wizard.telemetryPaused, true);
    assert.equal(wizard.pollTimer, null);
    assert.equal(env.intervals[0].active, false);
    // stagingTimer must stay intact while telemetry is paused
    assert.equal(wizard.stagingTimer, fakeStagingTimer);
    assert.equal(wizard.stagingTimer.active, true);

    // Calling tick() without force is a no-op while paused
    await wizard.tick();
    assert.equal(requestedUrls.length, initialCount);

    // Manual refresh triggers exactly one snapshot without restarting pollTimer
    await wizard.refreshClusterTelemetry();
    assert.ok(requestedUrls.length > initialCount);
    assert.equal(wizard.pollTimer, null);
    assert.equal(env.intervals.length, 1);
    assert.deepEqual(
        env.announced[env.announced.length - 1],
        ['tr:live_updates.announced.refreshed', 'polite'],
    );

    // Resume restores 1s polling and triggers one immediate snapshot
    const beforeResume = requestedUrls.length;
    wizard.toggleTelemetryPaused();
    await new Promise(r => setImmediate(r));
    assert.equal(wizard.telemetryPaused, false);
    assert.equal(env.intervals.length, 2);
    assert.equal(env.intervals[1].active, true);
    assert.ok(requestedUrls.length > beforeResume);

    wizard.destroy();
});

test('dashboard skips 500ms stats interval when paused, ignores visibilitychange/tab switch, and supports manual refresh', async () => {
    const env = createBrowserEnv({ initialPaused: true });
    vm.runInContext(DASHBOARD_SOURCE, env.context);

    const dash = env.context.dashboard();
    dash.mainTab = 'status';
    dash.$nextTick = (fn) => fn();
    dash.ensureDashboardGrid = () => {};
    dash.stopLogRefresh = () => {};
    dash.loadLogs = async () => {};
    dash.startLogRefresh = () => {};

    let statsLoads = 0;
    dash.loadStats = async () => { statsLoads += 1; };

    const refreshEvents = [];
    env.context.window.omlxCommon.onTelemetryRefresh((scope) => refreshEvents.push(scope));

    // Sync pause listener as init() does
    dash._unsubscribeTelemetryPause = env.context.window.omlxCommon.onTelemetryPauseChange((paused) => {
        dash.syncTelemetryPaused(paused);
    });

    // First Status tab activation while paused: loads one initial snapshot, zero setInterval timers
    await dash.handleMainTabChange('status');
    assert.equal(statsLoads, 1);
    assert.equal(env.intervals.length, 0);
    assert.equal(dash._statsRefreshTimer, null);

    // Switching away and back to Status while paused does not restart polling or refetch
    await dash.handleMainTabChange('cluster');
    await dash.handleMainTabChange('status');
    assert.equal(statsLoads, 1);
    assert.equal(env.intervals.length, 0);

    // Calling startStatsRefresh directly while paused is a no-op
    dash.startStatsRefresh();
    assert.equal(statsLoads, 1);
    assert.equal(env.intervals.length, 0);

    // Manual refresh triggers one stats fetch + broadcasts status refresh for usageHistory + announces
    await dash.refreshStatusTelemetry();
    assert.equal(statsLoads, 2);
    assert.deepEqual(refreshEvents, ['status']);
    assert.equal(env.intervals.length, 0);
    assert.deepEqual(
        env.announced[env.announced.length - 1],
        ['tr:live_updates.announced.refreshed', 'polite'],
    );

    // Resuming starts the 500ms stats interval
    dash.toggleTelemetryPaused();
    assert.equal(dash.telemetryPaused, false);
    assert.equal(env.intervals.length, 1);
    assert.equal(env.intervals[0].ms, 500);
    assert.equal(env.intervals[0].active, true);
    assert.equal(statsLoads, 3);

    // Pausing again clears the 500ms stats interval
    dash.toggleTelemetryPaused();
    assert.equal(dash.telemetryPaused, true);
    assert.equal(dash._statsRefreshTimer, null);
    assert.equal(env.intervals[0].active, false);
});
