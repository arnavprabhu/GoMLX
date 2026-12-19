// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB_DIR = path.join(__dirname, '../omlx_web');
const EN_STRINGS = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'i18n/en.json'), 'utf8'));

function createFixture(fetchImpl) {
    const toasts = [];
    const announcements = [];
    const eventSources = [];

    class FakeEventSource {
        constructor(url) {
            this.url = url;
            this.closed = false;
            this.onmessage = null;
            this.onerror = null;
            eventSources.push(this);
        }
        close() {
            this.closed = true;
        }
        emit(payload) {
            if (this.onmessage) {
                this.onmessage({ data: JSON.stringify(payload) });
            }
        }
        fail() {
            if (this.onerror) {
                this.onerror(new Error('stream lost'));
            }
        }
    }

    const context = {
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        document: { hidden: false },
        window: {
            t: key => EN_STRINGS[key] || key,
            location: { href: '/admin/dashboard' },
            omlxToast: (type, message) => toasts.push({ type, message }),
            omlxAnnounce: (message, politeness) => announcements.push({ message, politeness }),
        },
        EventSource: FakeEventSource,
        fetch: fetchImpl,
        setInterval: () => ({ cleared: false }),
        clearInterval: () => {},
        setTimeout: () => 0,
        clearTimeout: () => {},
        console: { ...console, error: () => {} },
    };

    vm.createContext(context);
    vm.runInContext(
        fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8'),
        context,
    );
    const app = context.dashboard();
    app.loadModels = async () => {};
    app.loadBenchDeviceInfo = async () => {};
    app._benchFollowQueue = async () => {};
    app.loadAccQueueStatus = async () => {};
    return { app, context, toasts, announcements, eventSources };
}

test('Performance startup abort queues cancel before bench_id resolves and aborts immediately once ID arrives', async () => {
    const calls = [];
    let resolveStart;
    const startPromise = new Promise(resolve => { resolveStart = resolve; });

    const { app, announcements, eventSources } = createFixture(async (url, init) => {
        calls.push({ url, method: init?.method || 'GET' });
        if (url === '/admin/api/bench/start') {
            return startPromise;
        }
        if (url === '/admin/api/bench/bench-early-1/cancel') {
            return { ok: true, status: 200, json: async () => ({ status: 'cancelled', bench_id: 'bench-early-1' }) };
        }
        throw new Error(`Unexpected URL: ${url}`);
    });

    app.benchModelId = 'Qwen3-32B-4bit';
    app.benchQueue = [{ queue_id: 'q1', model_id: 'other-model' }];

    const runPromise = app.startBenchmark();
    assert.equal(app.benchRunning, true);
    assert.equal(app.benchBenchId, null);
    assert.equal(app.benchProgress, null);

    // User clicks Cancel before /start returns bench_id
    await app.cancelBenchmark();
    assert.equal(app.benchCancelPending, true);
    assert.equal(app.benchCancelling, true);
    // Repeated click while pending does not send any extra request
    await app.cancelBenchmark();
    assert.equal(calls.length, 1);

    // Now /start returns bench_id
    resolveStart({ ok: true, status: 200, json: async () => ({ bench_id: 'bench-early-1' }) });
    await runPromise;

    assert.deepEqual(calls, [
        { url: '/admin/api/bench/start', method: 'POST' },
        { url: '/admin/api/bench/bench-early-1/cancel', method: 'POST' },
    ]);
    assert.equal(app.benchCancelPending, false);
    assert.equal(app.benchCancelling, true);
    assert.deepEqual(JSON.parse(JSON.stringify(app.benchQueue)), []);
    assert.equal(announcements.length, 1);
    assert.equal(announcements[0].message, EN_STRINGS['bench.progress.cancelled']);

    // SSE teardown clears running and cancelling state
    assert.equal(eventSources.length, 1);
    eventSources[0].emit({ type: 'error', message: 'Benchmark cancelled' });
    assert.equal(app.benchRunning, false);
    assert.equal(app.benchCancelling, false);
    assert.equal(app.benchProgress, null);
});

test('Context startup abort queues cancel before ctxBenchBenchId resolves and prevents duplicate POSTs', async () => {
    const calls = [];
    let resolveStart;
    const startPromise = new Promise(resolve => { resolveStart = resolve; });

    const { app, announcements, eventSources } = createFixture(async (url, init) => {
        calls.push({ url, method: init?.method || 'GET' });
        if (url === '/admin/api/bench/context/start') {
            return startPromise;
        }
        if (url === '/admin/api/bench/context/ctx-early-1/cancel') {
            return { ok: true, status: 200, json: async () => ({ status: 'cancelled', bench_id: 'ctx-early-1' }) };
        }
        throw new Error(`Unexpected URL: ${url}`);
    });

    app.ctxBenchModelId = 'Qwen3-32B-4bit';
    const runPromise = app.startContextBenchmark();
    assert.equal(app.ctxBenchRunning, true);
    assert.equal(app.ctxBenchBenchId, null);

    await app.cancelContextBenchmark();
    await app.cancelContextBenchmark();
    assert.equal(app.ctxBenchCancelPending, true);
    assert.equal(app.ctxBenchCancelling, true);
    assert.equal(calls.length, 1);

    resolveStart({ ok: true, status: 200, json: async () => ({ bench_id: 'ctx-early-1' }) });
    await runPromise;

    assert.deepEqual(calls, [
        { url: '/admin/api/bench/context/start', method: 'POST' },
        { url: '/admin/api/bench/context/ctx-early-1/cancel', method: 'POST' },
    ]);
    assert.equal(app.ctxBenchCancelling, true);
    assert.equal(announcements.length, 1);
    assert.equal(announcements[0].message, EN_STRINGS['ctx_bench.progress.cancelled']);

    eventSources[0].emit({ type: 'error', message: 'Cancelled' });
    assert.equal(app.ctxBenchRunning, false);
    assert.equal(app.ctxBenchCancelling, false);
});

test('Cancel failures (HTTP 400, 500, and network error) preserve active state, surface inline error + toast, skip announce, and re-enable retry across all three tabs', async () => {
    const scenarios = [
        {
            name: 'HTTP 400',
            fetchImpl: async () => ({ ok: false, status: 400, json: async () => ({ detail: 'Benchmark is not running (status: loading)' }) }),
            expectedError: 'Benchmark is not running (status: loading)',
        },
        {
            name: 'HTTP 500',
            fetchImpl: async () => ({ ok: false, status: 500, json: async () => ({ detail: 'Internal cancel failure' }) }),
            expectedError: 'Internal cancel failure',
        },
        {
            name: 'Network error',
            fetchImpl: async () => { throw new TypeError('Failed to fetch'); },
            expectedErrorPattern: /Failed to cancel benchmark.*Failed to fetch/,
        },
    ];

    for (const scenario of scenarios) {
        // 1. Performance
        {
            const { app, toasts, announcements } = createFixture(scenario.fetchImpl);
            app.benchRunning = true;
            app.benchBenchId = 'bench-1';
            app.benchProgress = { phase: 'single', message: 'Running PP1024', current: 1, total: 3 };
            app.benchQueue = [{ queue_id: 'q1', model_id: 'm2' }];

            await app.cancelBenchmark();
            assert.equal(app.benchRunning, true, `Performance ${scenario.name} must preserve benchRunning`);
            assert.equal(app.benchCancelling, false, `Performance ${scenario.name} must re-enable Cancel`);
            assert.ok(app.benchProgress, `Performance ${scenario.name} must preserve benchProgress`);
            assert.equal(app.benchQueue.length, 1, `Performance ${scenario.name} must preserve benchQueue`);
            assert.equal(announcements.length, 0, `Performance ${scenario.name} must not announce cancellation`);
            assert.equal(toasts.length, 1);
            assert.equal(toasts[0].type, 'error');
            if (scenario.expectedError) {
                assert.equal(app.benchError, scenario.expectedError);
            } else {
                assert.match(app.benchError, scenario.expectedErrorPattern);
            }
        }

        // 2. Context
        {
            const { app, toasts, announcements } = createFixture(scenario.fetchImpl);
            app.ctxBenchRunning = true;
            app.ctxBenchBenchId = 'ctx-1';
            app.ctxBenchProgress = { phase: 'probe', progress: 42, message: 'Probing 64k' };

            await app.cancelContextBenchmark();
            assert.equal(app.ctxBenchRunning, true, `Context ${scenario.name} must preserve ctxBenchRunning`);
            assert.equal(app.ctxBenchCancelling, false, `Context ${scenario.name} must re-enable Cancel`);
            assert.ok(app.ctxBenchProgress, `Context ${scenario.name} must preserve ctxBenchProgress`);
            assert.equal(announcements.length, 0, `Context ${scenario.name} must not announce cancellation`);
            assert.equal(toasts.length, 1);
            assert.equal(toasts[0].type, 'error');
            if (scenario.expectedError) {
                assert.equal(app.ctxBenchError, scenario.expectedError);
            } else {
                assert.match(app.ctxBenchError, scenario.expectedErrorPattern);
            }
        }

        // 3. Intelligence (Accuracy)
        {
            const { app, toasts, announcements } = createFixture(scenario.fetchImpl);
            let esClosed = false;
            app.accRunning = true;
            app.accCurrentModel = 'Qwen3-32B-4bit';
            app.accCurrentBenchId = 'acc-1';
            app.accProgress = { benchmark: 'mmlu', bench_current: 10, bench_total: 100, message: 'Evaluating MMLU' };
            app.accQueue = [{ model_id: 'Llama-3.3-70B', benchmarks: ['mmlu'] }];
            app.accEventSource = { close: () => { esClosed = true; } };

            await app.cancelAccuracyBenchmark();
            assert.equal(app.accRunning, true, `Accuracy ${scenario.name} must preserve accRunning`);
            assert.equal(app.accCancelling, false, `Accuracy ${scenario.name} must re-enable Cancel`);
            assert.equal(app.accCurrentModel, 'Qwen3-32B-4bit');
            assert.ok(app.accProgress);
            assert.equal(app.accQueue.length, 1);
            assert.equal(esClosed, false, `Accuracy ${scenario.name} must not close SSE stream`);
            assert.ok(app.accEventSource);
            assert.equal(announcements.length, 0, `Accuracy ${scenario.name} must not announce cancellation`);
            assert.equal(toasts.length, 1);
            assert.equal(toasts[0].type, 'error');
            if (scenario.expectedError) {
                assert.equal(app.accError, scenario.expectedError);
            } else {
                assert.match(app.accError, scenario.expectedErrorPattern);
            }
        }
    }
});

test('Intelligence cancel disables duplicate clicks while in-flight and clears active state + announces only after success', async () => {
    let calls = 0;
    let resolveCancel;
    const cancelPromise = new Promise(resolve => { resolveCancel = resolve; });

    const { app, announcements } = createFixture(async (url) => {
        assert.equal(url, '/admin/api/bench/accuracy/cancel');
        calls += 1;
        return cancelPromise;
    });

    let esClosed = false;
    app.accRunning = true;
    app.accCurrentModel = 'Qwen3-32B-4bit';
    app.accCurrentBenchId = 'acc-1';
    app.accProgress = { benchmark: 'mmlu', bench_current: 5, bench_total: 50, message: 'Running MMLU' };
    app.accQueue = [{ model_id: 'Llama-3.3-70B', benchmarks: ['gsm8k'] }];
    app.accEventSource = { close: () => { esClosed = true; } };

    const first = app.cancelAccuracyBenchmark();
    assert.equal(app.accCancelling, true);
    // Still active while cancel request is in flight
    assert.equal(app.accRunning, true);
    assert.equal(app.accQueue.length, 1);
    assert.equal(announcements.length, 0);

    // Duplicate click while in flight is ignored
    await app.cancelAccuracyBenchmark();
    assert.equal(calls, 1);

    resolveCancel({ ok: true, status: 200, json: async () => ({ status: 'cancelled' }) });
    await first;

    assert.equal(app.accCancelling, false);
    assert.equal(app.accRunning, false);
    assert.equal(app.accProgress, null);
    assert.deepEqual(JSON.parse(JSON.stringify(app.accQueue)), []);
    assert.equal(app.accCurrentModel, '');
    assert.equal(app.accCurrentBenchId, null);
    assert.equal(esClosed, true);
    assert.equal(app.accEventSource, null);
    assert.equal(announcements.length, 1);
    assert.equal(announcements[0].message, EN_STRINGS['acc_bench.progress.cancelled']);
});

test('Benchmark templates expose unified Performance startup progress card, cancelling busy states, and single Intelligence Cancel button', () => {
    const benchHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_bench.html'), 'utf8');
    const ctxHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_bench_context.html'), 'utf8');
    const accHtml = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_bench_accuracy.html'), 'utf8');

    // Performance tab: single unified x-show="benchRunning" card, no separate !benchProgress card
    assert.match(benchHtml, /x-show="benchRunning"\s+x-cloak/);
    assert.doesNotMatch(benchHtml, /x-show="benchRunning && !benchProgress"/);
    assert.doesNotMatch(benchHtml, /x-show="benchRunning && benchProgress"/);
    assert.match(benchHtml, /:disabled="benchCancelling"/);
    assert.match(benchHtml, /bench\.progress\.cancelling/);
    assert.match(benchHtml, /bench\.progress\.starting_badge/);

    // Context tab: cancelling busy state on Cancel button
    assert.match(ctxHtml, /:disabled="ctxBenchCancelling"/);
    assert.match(ctxHtml, /ctx_bench\.progress\.cancelling/);

    // Intelligence tab: duplicate red Cancel button removed, single Cancel button in progress card with cancelling state
    const accCancelMatches = accHtml.match(/@click="cancelAccuracyBenchmark\(\)"/g) || [];
    assert.equal(accCancelMatches.length, 1, 'Intelligence tab must have exactly one Cancel button');
    assert.doesNotMatch(accHtml, /bg-red-600[^>]*>\s*<i data-lucide="square"/);
    assert.match(accHtml, /:disabled="accCancelling"/);
    assert.match(accHtml, /acc_bench\.progress\.cancelling/);
});
