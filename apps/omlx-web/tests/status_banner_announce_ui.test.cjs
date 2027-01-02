// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB_DIR = path.join(__dirname, '../omlx_web');
const EN_STRINGS = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'i18n/en.json'), 'utf8'));
const CLUSTER_SOURCE = fs.readFileSync(path.join(WEB_DIR, 'static/js/cluster.js'), 'utf8');
const DASHBOARD_SOURCE = fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8');
const FEEDBACK_SOURCE = fs.readFileSync(path.join(WEB_DIR, 'static/js/feedback.js'), 'utf8');

function createClusterFixture(apiFetchImpl) {
    const announcements = [];
    const win = {
        t: (key) => EN_STRINGS[key] || key,
        omlxAnnounce: (message, politeness) => announcements.push({ message, politeness }),
        omlxToast: () => {},
    };
    const context = {
        URL,
        URLSearchParams,
        window: win,
        document: { hidden: false },
        localStorage: { getItem: () => null, setItem: () => {} },
        navigator: { language: 'en' },
        console: { ...console, error: () => {}, warn: () => {} },
        setTimeout: () => 0,
        clearTimeout: () => {},
        setInterval: () => 0,
        clearInterval: () => {},
        fetch: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    };
    vm.createContext(context);
    vm.runInContext(CLUSTER_SOURCE, context);
    const wizard = context.clusterWizard();
    wizard.apiFetch = apiFetchImpl;
    wizard.loadAcceleratorCopies = async () => {};
    wizard.pairedDevices = () => [{ node_id: 'helper-1', name: 'Studio Helper', state: 'online' }];
    return { wizard, announcements };
}

function createDashboardFixture(fetchImpl, { useRealFeedback = false, openDialog = null } = {}) {
    const announcements = [];
    const toasts = [];
    const frames = [];
    const bodyChildren = [];
    const dialogChildren = [];
    const focusTarget = { id: 'initial-focus', focusCalled: false };

    function makeNode(tag) {
        const attrs = new Map();
        return {
            tagName: tag.toUpperCase(),
            id: '',
            className: '',
            textContent: '',
            setAttribute(k, v) {
                attrs.set(k, String(v));
            },
            getAttribute(k) {
                return attrs.has(k) ? attrs.get(k) : null;
            },
        };
    }

    const activeDialog = openDialog
        ? {
              tagName: 'DIALOG',
              children: dialogChildren,
              querySelector(selector) {
                  const match = selector.match(/^\[data-omlx-sr-live="([^"]+)"\]$/);
                  if (!match) return null;
                  return (
                      dialogChildren.find(
                          (el) => el.getAttribute('data-omlx-sr-live') === match[1],
                      ) || null
                  );
              },
              appendChild(el) {
                  dialogChildren.push(el);
                  return el;
              },
          }
        : null;

    const doc = {
        hidden: false,
        activeElement: focusTarget,
        body: {
            children: bodyChildren,
            appendChild(el) {
                bodyChildren.push(el);
                return el;
            },
        },
        createElement: makeNode,
        getElementById(id) {
            return bodyChildren.find((el) => el.id === id) || null;
        },
        querySelectorAll(selector) {
            if (selector === 'dialog[open]') {
                return activeDialog ? [activeDialog] : [];
            }
            return [];
        },
        querySelector(selector) {
            if (selector === 'dialog[open]') {
                return activeDialog;
            }
            return null;
        },
        addEventListener: () => {},
    };

    const win = {
        t: (key) => EN_STRINGS[key] || key,
        location: { href: '/admin/dashboard', reload() {} },
        omlxToast: (type, message) => toasts.push({ type, message }),
        requestAnimationFrame: (cb) => {
            frames.push(cb);
            return frames.length;
        },
        cancelAnimationFrame: () => {},
        setTimeout: (cb) => {
            frames.push(cb);
            return frames.length;
        },
        clearTimeout: () => {},
    };

    if (!useRealFeedback) {
        win.omlxAnnounce = (message, politeness) => announcements.push({ message, politeness });
    }

    const context = {
        URL,
        URLSearchParams,
        window: win,
        document: doc,
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        navigator: { language: 'en' },
        console: { ...console, error: () => {}, warn: () => {} },
        fetch: fetchImpl,
        setTimeout: () => 0,
        clearTimeout: () => {},
        setInterval: () => 0,
        clearInterval: () => {},
    };

    vm.createContext(context);
    if (useRealFeedback) {
        vm.runInContext(FEEDBACK_SOURCE, context);
    }
    vm.runInContext(DASHBOARD_SOURCE, context);

    const app = context.dashboard();
    return {
        app,
        win,
        doc,
        focusTarget,
        announcements,
        toasts,
        dialogChildren,
        bodyChildren,
        flushFrames() {
            while (frames.length) {
                const cb = frames.shift();
                cb();
            }
        },
    };
}

test('startAccelerator announces ready state politely without announcing running or error via omlxAnnounce', async () => {
    const device = { node_id: 'helper-1', name: 'Studio Helper' };

    const ready = createClusterFixture(async () => ({
        name: 'Studio Helper',
        rows: [
            { key: 'control', status: 'pass', detail: '192.168.1.10' },
            { key: 'memory', status: 'pass', bytes: 64 * 1024 ** 3 },
        ],
    }));
    await ready.wizard.startAccelerator(device);
    assert.equal(ready.wizard.accelerator.running, false);
    assert.equal(ready.wizard.accelerator.error, '');
    assert.equal(ready.wizard.acceleratorReady(), true);
    assert.deepEqual(ready.announcements, [
        {
            message: EN_STRINGS['cluster.accelerator.ready'].replaceAll('{name}', 'Studio Helper'),
            politeness: 'polite',
        },
    ]);

    const notReady = createClusterFixture(async () => ({
        name: 'Studio Helper',
        rows: [{ key: 'control', status: 'fail', detail: 'unreachable' }],
    }));
    await notReady.wizard.startAccelerator(device);
    assert.equal(notReady.wizard.acceleratorReady(), false);
    assert.deepEqual(notReady.announcements, []);

    const failed = createClusterFixture(async () => {
        throw new Error('Helper offline');
    });
    await failed.wizard.startAccelerator(device);
    assert.equal(failed.wizard.accelerator.error, 'Helper offline');
    assert.deepEqual(failed.announcements, []);
});

test('ANE tuning lifecycle announces start, cancel, and apply politely inside open dialog without duplicate poll speech or error duplication', async () => {
    let pollCount = 0;
    const { app, doc, focusTarget, dialogChildren, bodyChildren, flushFrames } =
        createDashboardFixture(
            async (url) => {
                if (url === '/admin/api/bench/ane-tune/start') {
                    return {
                        ok: true,
                        status: 200,
                        json: async () => ({ tuning_id: 'tune-1', total: 4 }),
                    };
                }
                if (url === '/admin/api/bench/ane-tune/tune-1/results') {
                    pollCount += 1;
                    return {
                        ok: true,
                        status: 200,
                        json: async () => ({
                            status: 'running',
                            total: 4,
                            completed: pollCount,
                            message: 'Testing split',
                        }),
                    };
                }
                if (url === '/admin/api/bench/ane-tune/tune-1/cancel') {
                    return { ok: true, status: 200, json: async () => ({ ok: true }) };
                }
                if (url === '/admin/api/models/qwen-model/settings') {
                    return {
                        ok: true,
                        status: 200,
                        json: async () => ({ settings: { qwen35_ane_prefill_enabled: true } }),
                    };
                }
                throw new Error(`Unexpected URL: ${url}`);
            },
            { useRealFeedback: true, openDialog: true },
        );

    app.selectedModel = { id: 'qwen-model' };
    app.models = [{ id: 'qwen-model', settings: {} }];

    await app.startANETuning();
    flushFrames();
    assert.equal(
        bodyChildren.length,
        0,
        'announcements inside an open dialog must target the dialog top layer',
    );
    assert.equal(dialogChildren.length, 1);
    const politeRegion = dialogChildren[0];
    assert.equal(politeRegion.getAttribute('role'), 'status');
    assert.equal(politeRegion.getAttribute('aria-live'), 'polite');
    assert.equal(politeRegion.getAttribute('aria-atomic'), 'true');
    assert.equal(
        politeRegion.textContent,
        EN_STRINGS['modal.model_settings.qwen_ane_tune_preparing'],
    );
    assert.equal(doc.activeElement, focusTarget);

    // Repeated pollANETuning ticks must not overwrite or duplicate announcements.
    politeRegion.textContent = '';
    await app.pollANETuning();
    await app.pollANETuning();
    flushFrames();
    assert.equal(politeRegion.textContent, '');

    await app.cancelANETuning();
    flushFrames();
    assert.equal(politeRegion.textContent, EN_STRINGS['bench.progress.cancelling']);
    assert.equal(doc.activeElement, focusTarget);

    app.aneTuning.running = false;
    app.aneTuning.status = {
        status: 'completed',
        recommendation: {
            enabled: true,
            sequence_length: 2048,
            mlp_fraction: 0.5,
        },
    };
    await app.applyANETuningRecommendation();
    flushFrames();
    assert.equal(app.aneTuning.applied, true);
    assert.equal(
        politeRegion.textContent,
        EN_STRINGS['modal.model_settings.qwen_ane_tune_applied'],
    );
    assert.equal(doc.activeElement, focusTarget);
});

test('ANE tuning error paths do not emit duplicate omlxAnnounce calls', async () => {
    const { app, announcements } = createDashboardFixture(async () => ({
        ok: false,
        status: 500,
        json: async () => ({ detail: 'Backend failure' }),
    }));
    app.selectedModel = { id: 'qwen-model' };

    await app.startANETuning();
    assert.equal(app.aneTuning.error, 'Backend failure');
    assert.deepEqual(announcements, []);

    app.aneTuning.running = true;
    app.aneTuning.tuningId = 'tune-err';
    app.aneTuning.error = '';
    await app.cancelANETuning();
    assert.equal(app.aneTuning.error, 'Backend failure');
    assert.deepEqual(announcements, []);

    app.aneTuning.running = false;
    app.aneTuning.modelId = 'qwen-model';
    app.aneTuning.status = {
        recommendation: { enabled: true, sequence_length: 2048, mlp_fraction: 0.5 },
    };
    app.aneTuning.error = '';
    await app.applyANETuningRecommendation();
    assert.equal(app.aneTuning.error, 'Backend failure');
    assert.deepEqual(announcements, []);
});

test('repeated loadStats polling with ssd_cache_unavailable keeps state stable without omlxAnnounce spam', async () => {
    const { app, announcements } = createDashboardFixture(async () => ({
        ok: true,
        status: 200,
        json: async () => ({
            active_models: { models: [] },
            runtime_cache: {
                ssd_cache_unavailable: true,
                ssd_cache_dir: '/Volumes/OfflineSSD/cache',
                models: [],
            },
        }),
    }));

    await app.loadStats(false);
    await app.loadStats(false);
    await app.loadStats(false);

    assert.equal(app.stats.runtime_cache.ssd_cache_unavailable, true);
    assert.equal(app.stats.runtime_cache.ssd_cache_dir, '/Volumes/OfflineSSD/cache');
    assert.deepEqual(announcements, []);
});
