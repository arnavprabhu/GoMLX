const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { test } = require('node:test');

const WEB_DIR = path.join(__dirname, '../omlx_web');
const dashboardSource = fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8');
const clusterSource = fs.readFileSync(path.join(WEB_DIR, 'static/js/cluster.js'), 'utf8');
const chatSource = fs.readFileSync(path.join(WEB_DIR, 'templates/chat.html'), 'utf8');

function createDashboardFixture(fetchImpl) {
    const toasts = [];
    const confirms = [];
    const win = {
        t: (key) => key,
        location: { reload() {}, href: '' },
        omlxToast: (type, message, opts = {}) => toasts.push({ type, message, opts }),
        omlxConfirm: async (opts) => {
            confirms.push(opts);
            return true;
        },
    };
    const create = vm.runInNewContext(dashboardSource + '\n dashboard;', {
        URL,
        URLSearchParams,
        console: { error() {}, warn() {}, debug() {}, log() {} },
        localStorage: { getItem: () => null, setItem() {} },
        THEME_STORAGE_KEY: 'theme',
        ENHANCED_READABILITY_KEY: 'readability',
        window: win,
        navigator: { language: 'en' },
        document: {},
        setTimeout: () => {},
        clearTimeout: () => {},
        fetch: fetchImpl || (async () => ({ ok: true, status: 200, json: async () => ({}) })),
    });
    const state = create();
    return { state, toasts, confirms, win };
}

test('zero native alert() or confirm() calls remain in dashboard.js and chat.html', () => {
    const pattern = /\b(alert|confirm)\s*\(/g;
    assert.deepEqual(dashboardSource.match(pattern), null, 'dashboard.js still has native alert/confirm');
    assert.deepEqual(chatSource.match(pattern), null, 'chat.html still has native alert/confirm');
});

test('deleteSubKey opens danger confirm dialog and surfaces non-OK and network errors via omlxToast', async () => {
    const { state, toasts, confirms } = createDashboardFixture(async () => ({
        ok: false,
        status: 500,
        json: async () => ({ detail: 'Sub-key store unavailable' }),
    }));
    await state.deleteSubKey('sk-sub-1');
    assert.equal(confirms.length, 1);
    assert.equal(confirms[0].variant, 'danger');
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].type, 'error');
    assert.equal(toasts[0].message, 'Sub-key store unavailable');

    const net = createDashboardFixture(async () => { throw new Error('offline'); });
    await net.state.deleteSubKey('sk-sub-2');
    assert.equal(net.toasts.length, 1);
    assert.equal(net.toasts[0].type, 'error');
    assert.equal(net.toasts[0].message, 'js.error.delete_sub_key_failed');
});

test('saveHfToken, cancelBenchmark, removeFromAccQueue, and recSetAggressive surface network failures', async () => {
    const { state, toasts } = createDashboardFixture(async () => { throw new Error('network down'); });
    state.benchBenchId = 'bench-1';

    await state.saveHfToken('hf_test');
    await state.saveHfMirrorEndpoint();
    await state.cancelBenchmark();
    await state.removeFromAccQueue(0);
    await state.recSetAggressive();

    assert.deepEqual(
        toasts.map((t) => [t.type, t.message]),
        [
            ['error', 'js.error.save_failed'],
            ['error', 'js.error.save_failed'],
            ['error', 'js.error.cancel_benchmark_failed'],
            ['error', 'js.error.remove_queue_failed'],
            ['error', 'models.recommend.error'],
        ],
    );
});

test('loadStats marks metrics stale on failure and clears stale flag on recovery', async () => {
    let shouldFail = true;
    const { state } = createDashboardFixture(async () => {
        if (shouldFail) throw new Error('connection refused');
        return { ok: true, status: 200, json: async () => ({ active_models: { models: [] } }) };
    });

    await state.loadStats(false);
    assert.equal(state.statsStale, true);
    assert.equal(state.statsError, 'status.stale_metrics.message');

    shouldFail = false;
    await state.loadStats(false);
    assert.equal(state.statsStale, false);
    assert.equal(state.statsError, '');
});

test('unloadAllModels and restartServerStart respect omlxConfirm cancellation', async () => {
    let unloaded = 0;
    let fetchCalls = 0;
    const { state, confirms, win } = createDashboardFixture(async () => {
        fetchCalls += 1;
        return { ok: true, status: 200, json: async () => ({}) };
    });
    win.omlxConfirm = async (opts) => { confirms.push(opts); return false; };
    state.stats.active_models = { models: [{ id: 'm1', is_loading: false }] };
    state.unloadModel = async () => { unloaded += 1; };

    await state.unloadAllModels();
    await state.restartServerStart();

    assert.equal(confirms.length, 2);
    assert.equal(confirms[0].variant, 'danger');
    assert.equal(confirms[1].variant, 'danger');
    assert.equal(unloaded, 0);
    assert.equal(fetchCalls, 0);
});

test('cluster notify delegates to global window.omlxToast when available', () => {
    const calls = [];
    const win = {
        t: (key) => key,
        omlxToast: (type, message, opts) => calls.push({ type, message, opts }),
        location: { hostname: '127.0.0.1' },
    };
    const create = vm.runInNewContext(clusterSource + '\n clusterWizard;', {
        window: win,
        document: { hidden: false },
        console: { error() {}, warn() {}, log() {} },
        setTimeout: () => {},
        clearTimeout: () => {},
        setInterval: () => {},
        clearInterval: () => {},
        URL,
    });
    const cluster = create();
    cluster.notify('warning', 'Peer unreachable', 5000);
    assert.equal(calls.length, 1);
    assert.deepEqual(JSON.parse(JSON.stringify(calls[0])), {
        type: 'warning',
        message: 'Peer unreachable',
        opts: { duration: 5000 },
    });
    assert.equal(cluster.toasts.length, 0);
});
