// Run with: node --test apps/omlx-web/tests/usage_history_ui.test.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const countSource = fs.readFileSync(path.join(__dirname, '..', 'omlx_web/static/js/count_format.js'), 'utf8');
const source = fs.readFileSync(path.join(__dirname, '..', 'omlx_web/static/js/usage.js'), 'utf8');

function component(fetch, lang = 'en') {
    const context = vm.createContext({fetch, AbortController, URLSearchParams, Intl,
        window: {t: key => key}, document: {hidden: false, documentElement: {lang}}, setInterval, clearInterval});
    vm.runInContext(countSource, context);
    vm.runInContext(source, context);
    return context.usageHistory();
}
const data = {available: true, dropped_requests: 0, models: [{model_id: 'canonical model'}],
    totals: {requests: 1}, heatmap: [{date: '2026-09-08', tokens: [0, 120]}]};

test('range and exact model are encoded; unloaded models and intensity remain usable', async () => {
    const urls = [];
    const view = component(async url => { urls.push(url); return {ok: true, json: async () => data}; });
    await view.load();
    assert.equal(view.modelIds[0], 'canonical model');
    view.range = 'month'; view.model = 'canonical model';
    await view.load();
    assert.equal(urls[1], '/admin/api/usage?range=month&model=canonical+model');
    assert.equal(view.peak, 120);
    assert.equal(view.shade(0), 'rgb(var(--palette-mid-gray) / 0.12)');
    assert.equal(view.speed(null), '—');
});

test('storage failure removes stale values and displays unavailable state', async () => {
    const view = component(async () => ({ok: false}));
    view.data = data;
    await view.load();
    assert.equal(view.data, null);
    assert.equal(view.error, 'usage.unavailable');
    assert.equal(view.loading, false);
});

test('failed background poll preserves loaded data and navigation without toggling loading', async () => {
    const intervals = [];
    let shouldFail = false;
    let resolvePending = null;
    const context = vm.createContext({
        fetch: () => {
            if (!shouldFail) {
                return Promise.resolve({ ok: true, status: 200, json: async () => data });
            }
            return new Promise((resolve) => {
                resolvePending = resolve;
            });
        },
        AbortController,
        URLSearchParams,
        Intl,
        window: { t: (key) => key, location: { href: '/admin/dashboard' } },
        document: { hidden: false, documentElement: { lang: 'en' } },
        setInterval: (fn, ms) => {
            const handle = { fn, ms };
            intervals.push(handle);
            return handle;
        },
        clearInterval: () => {},
    });
    vm.runInContext(countSource, context);
    vm.runInContext(source, context);

    const view = context.usageHistory();
    view.mainTab = 'status';
    await view.load();
    view.activeRow = 0;
    view.activeCol = 1;
    view.activeTrendHour = 5;
    view.inspectCell(0, 1, '2026-09-08', 120);

    view.startPolling();
    assert.equal(intervals.length, 1);

    shouldFail = true;
    intervals[0].fn();
    assert.equal(view.loading, false);

    resolvePending({ ok: false, status: 500 });
    await new Promise((r) => setImmediate(r));

    assert.equal(view.loading, false);
    assert.equal(view.error, 'usage.unavailable');
    assert.deepEqual(view.data, data);
    assert.equal(view.activeRow, 0);
    assert.equal(view.activeCol, 1);
    assert.equal(view.activeTrendHour, 5);
    assert.equal(view.inspected.kind, 'cell');

    // Manual retry recovers and clears the error banner.
    shouldFail = false;
    await view.manualRefresh();
    assert.equal(view.error, '');
    assert.equal(view.loading, false);
    assert.deepEqual(view.data, data);
});

test('filter change clears previous query data on failure', async () => {
    let shouldFail = false;
    const view = component(async () => {
        if (shouldFail) return { ok: false, status: 500 };
        return { ok: true, status: 200, json: async () => data };
    });
    await view.load();
    view.activeCol = 1;
    view.activeTrendHour = 3;

    shouldFail = true;
    view.range = '7d';
    await view.load();
    assert.equal(view.data, null);
    assert.equal(view.activeCol, 0);
    assert.equal(view.activeTrendHour, 0);
    assert.equal(view.error, 'usage.unavailable');
    assert.equal(view.loading, false);
});

test('HTTP 401 redirects to /admin without clearing cached data or flashing error', async () => {
    let status = 200;
    const location = { href: '/admin/dashboard' };
    const context = vm.createContext({
        fetch: async () => ({ ok: status === 200, status, json: async () => data }),
        AbortController,
        URLSearchParams,
        Intl,
        window: { t: (key) => key, location },
        document: { hidden: false, documentElement: { lang: 'en' } },
        setInterval,
        clearInterval,
    });
    vm.runInContext(countSource, context);
    vm.runInContext(source, context);

    const view = context.usageHistory();
    await view.load();
    assert.deepEqual(view.data, data);

    status = 401;
    await view.load({ background: true });
    assert.equal(location.href, '/admin');
    assert.deepEqual(view.data, data);
    assert.equal(view.error, '');
    assert.equal(view.loading, false);
});

test('slower previous selection cannot overwrite newer range', async () => {
    const pending = [];
    const view = component(() => new Promise(resolve => pending.push(resolve)));
    const first = view.load();
    view.range = '7d';
    const second = view.load();
    const newer = {...data, totals: {requests: 7}};
    pending[1]({ok: true, json: async () => newer});
    await second;
    pending[0]({ok: true, json: async () => data});
    await first;
    assert.equal(view.data.totals.requests, 7);
    assert.equal(view.loading, false);
});

test('retry/overflow state stays visible alongside committed history', async () => {
    const view = component(async () => ({ok: true, json: async () => ({...data, dropped_requests: 1})}));
    await view.load();
    assert.equal(view.error, 'usage.delayed');
    assert.equal(view.data.totals.requests, 1);
});

test('recording switched off shows the settings pointer, not the unavailable warning', async () => {
    let payload = {...data, enabled: false, models: [], totals: {requests: 0}, heatmap: []};
    const view = component(async () => ({ok: true, json: async () => payload}));
    view.data = data; view.modelIds = ['canonical model']; view.error = 'usage.delayed';
    await view.load();
    assert.equal(view.disabled, true);
    assert.equal(view.data, null);
    assert.equal(view.error, '');
    assert.equal(view.modelIds.length, 0);
    assert.equal(view.loading, false);
    payload = {...data, enabled: true};
    await view.load();
    assert.equal(view.disabled, false);
    assert.equal(view.data.totals.requests, 1);
    assert.equal(view.modelIds[0], 'canonical model');
});

test('compact numbers follow the UI language, not the runtime locale', () => {
    assert.equal(component(null, 'en').number(33320000), '33.3M');
    assert.equal(component(null, 'ja').number(33320000), '3,332.0万');
    assert.equal(component(null, 'ko').number(33320000), '3,332.0만');
    assert.equal(component(null, 'en_US').number(33320000), '33.3M');
    assert.equal(component(null, 'zh').number(97116000), '9,711.6万');
    assert.equal(component(null, 'zh').number(99999999), '1.0亿');
    assert.equal(component(null, 'zh').number(160000000), '1.6亿');
    assert.equal(component(null, 'ja').number(160000000), '1.6億');
    assert.equal(component(null, 'ko').number(160000000), '1.6억');
});

test('exact scale applies to usage history counts', () => {
    const view = component(null, 'zh');
    view.statsNumberScale = 'exact';  // Stands in for the parent dashboard() scope.
    assert.equal(view.number(160000000), '160,000,000');
    assert.equal(view.number(97116000), '97,116,000');
});

test('number scale survives a page reload', () => {
    const store = new Map();
    const make = () => {
        const context = vm.createContext({
            window: {},
            document: {documentElement: {lang: 'en'}},
            localStorage: {
                getItem: key => store.has(key) ? store.get(key) : null,
                setItem: (key, value) => store.set(key, value),
            },
        });
        vm.runInContext(countSource, context);
        return context.window.omlxCount;
    };
    const first = make();
    assert.equal(first.scale(), 'compact');
    first.setScale('exact');
    assert.equal(store.get('omlx-number-scale'), 'exact');
    assert.equal(make().scale(), 'exact');
});

test('intensityTier and tierLegend map token volumes to discrete tiers 0..4 with range boundaries', async () => {
    const heatmapData = {
        available: true,
        dropped_requests: 0,
        models: [{model_id: 'm1'}],
        totals: {requests: 5},
        heatmap: [
            {date: '2026-09-07', tokens: [0, 20, 50, 75, 100, ...new Array(19).fill(0)]},
            {date: '2026-09-08', tokens: [0, 10, 40, 60, 80, ...new Array(19).fill(0)]},
        ],
    };
    const view = component(async () => ({ok: true, json: async () => heatmapData}));
    await view.load();

    assert.equal(view.peak, 100);
    assert.equal(view.intensityTier(0), 0);
    assert.equal(view.intensityTier(25), 1);
    assert.equal(view.intensityTier(50), 2);
    assert.equal(view.intensityTier(75), 3);
    assert.equal(view.intensityTier(100), 4);

    const legend = view.tierLegend();
    assert.equal(legend.length, 5);
    assert.deepEqual(Array.from(legend, t => t.level), [0, 1, 2, 3, 4]);
    assert.equal(legend[0].rangeText, '0');
    assert.equal(legend[1].rangeText, '1–25');
    assert.equal(legend[2].rangeText, '26–50');
    assert.equal(legend[3].rangeText, '51–75');
    assert.equal(legend[4].rangeText, '76–100');
});

test('roving tabindex grid navigation moves with Arrow/Home/End/Page keys, dismisses on Escape without moving focus, and resets on filter change', async () => {
    const days = Array.from({length: 10}, (_, i) => ({
        date: `2026-09-${String(i + 1).padStart(2, '0')}`,
        tokens: Array.from({length: 24}, (_, h) => (i + 1) * (h + 1) * 10),
    }));
    const payload = {available: true, dropped_requests: 0, models: [{model_id: 'm1'}], totals: {requests: 10}, heatmap: days};
    const view = component(async () => ({ok: true, json: async () => payload}));
    await view.load();

    const focused = [];
    const makeGridEvent = (key, extras = {}) => {
        let prevented = false;
        return {
            key,
            ctrlKey: Boolean(extras.ctrlKey),
            metaKey: Boolean(extras.metaKey),
            preventDefault() { prevented = true; },
            get prevented() { return prevented; },
            currentTarget: {
                closest(sel) {
                    assert.equal(sel, '[role="grid"]');
                    return {
                        querySelector(q) {
                            return { focus() { focused.push(q); } };
                        },
                    };
                },
            },
        };
    };

    view.inspectCell(0, 0, '2026-09-10', 100);
    assert.equal(view.inspected.kind, 'cell');
    assert.equal(view.inspected.tokens, 100);

    const rightEv = makeGridEvent('ArrowRight');
    view.handleGridKeydown(rightEv, 0, 0);
    assert.equal(rightEv.prevented, true);
    assert.equal(view.activeRow, 0);
    assert.equal(view.activeCol, 1);
    assert.equal(focused.at(-1), '[data-heat-row="0"][data-heat-col="1"]');

    view.handleGridKeydown(makeGridEvent('ArrowDown'), 0, 1);
    assert.equal(view.activeRow, 1);
    assert.equal(view.activeCol, 1);

    view.handleGridKeydown(makeGridEvent('PageDown'), 1, 1);
    assert.equal(view.activeRow, 8);

    view.handleGridKeydown(makeGridEvent('End', {ctrlKey: true}), 8, 1);
    assert.equal(view.activeRow, 9);
    assert.equal(view.activeCol, 23);

    // Escape dismisses readout without moving focus
    const prevFocusCount = focused.length;
    const escEv = makeGridEvent('Escape');
    view.handleGridKeydown(escEv, 9, 23);
    assert.equal(escEv.prevented, true);
    assert.equal(view.inspected, null);
    assert.equal(view.tooltipDismissed, true);
    assert.equal(focused.length, prevFocusCount);

    // Trend strip keyboard navigation and Escape
    const trendFocused = [];
    const trendEv = {
        key: 'ArrowRight',
        preventDefault() {},
        currentTarget: {
            closest(sel) {
                assert.equal(sel, '.heat-strip');
                return { querySelector(q) { return { focus() { trendFocused.push(q); } }; } };
            },
        },
    };
    view.inspectTrend(0, 500);
    assert.equal(view.inspected.kind, 'trend');
    view.handleTrendKeydown(trendEv, 0);
    assert.equal(view.activeTrendHour, 1);
    assert.equal(trendFocused[0], '[data-trend-hour="1"]');

    // Changing range resets navigation state safely
    view.range = '30d';
    await view.load();
    assert.equal(view.activeRow, 0);
    assert.equal(view.activeCol, 0);
    assert.equal(view.activeTrendHour, 0);
    assert.equal(view.inspected, null);
});

test('usageHistory respects shared telemetry pause controller and supports manual refresh', async () => {
    const commonSource = fs.readFileSync(
        path.join(__dirname, '..', 'omlx_web/static/js/common.js'),
        'utf8',
    );
    const intervals = [];
    const cleared = [];
    const urls = [];
    const storage = new Map([['omlx-telemetry-paused', 'true']]);
    const listeners = new Map();

    const windowObj = {
        t: key => key,
        omlxAnnounce() {},
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
        },
        removeEventListener(type, fn) {
            listeners.get(type)?.delete(fn);
        },
        dispatchEvent(evt) {
            for (const fn of (listeners.get(evt.type) || [])) fn(evt);
            return true;
        },
    };
    const context = vm.createContext({
        fetch: async (url) => {
            urls.push(url);
            return { ok: true, json: async () => data };
        },
        AbortController,
        URLSearchParams,
        Intl,
        window: windowObj,
        document: { hidden: false, documentElement: { lang: 'en' } },
        localStorage: {
            getItem: k => (storage.has(k) ? storage.get(k) : null),
            setItem: (k, v) => storage.set(k, String(v)),
        },
        CustomEvent: class { constructor(type, init = {}) { this.type = type; this.detail = init.detail; } },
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
    });
    vm.runInContext(commonSource, context);
    vm.runInContext(countSource, context);
    vm.runInContext(source, context);

    const view = context.usageHistory();
    view.mainTab = 'status';
    let watchCb = null;
    view.$watch = (prop, cb) => { if (prop === 'mainTab') watchCb = cb; };

    // Init while paused loads one initial snapshot and creates zero setInterval timers.
    view.init();
    await new Promise(r => setImmediate(r));
    assert.equal(urls.length, 1);
    assert.equal(intervals.length, 0);

    // Switching tabs back to status while paused with data loaded does not restart polling or refetch.
    view.mainTab = 'cluster';
    watchCb('cluster');
    view.mainTab = 'status';
    watchCb('status');
    await new Promise(r => setImmediate(r));
    assert.equal(urls.length, 1);
    assert.equal(intervals.length, 0);

    // Manual refresh via shared controller fetches once without starting a timer.
    context.window.omlxCommon.requestTelemetryRefresh('status');
    await new Promise(r => setImmediate(r));
    assert.equal(urls.length, 2);
    assert.equal(intervals.length, 0);

    // Resuming starts the 15s timer and fetches immediately.
    context.window.omlxCommon.setTelemetryPaused(false);
    await new Promise(r => setImmediate(r));
    assert.equal(urls.length, 3);
    assert.equal(intervals.length, 1);
    assert.equal(intervals[0].ms, 15000);
    assert.equal(intervals[0].active, true);

    // Pausing again clears the timer immediately.
    context.window.omlxCommon.setTelemetryPaused(true);
    assert.equal(intervals[0].active, false);
    assert.deepEqual(cleared, [1]);

    view.destroy();
});
