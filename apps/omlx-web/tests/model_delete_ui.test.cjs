// SPDX-License-Identifier: Apache-2.0
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const WEB_DIR = path.join(__dirname, '../omlx_web');
const EN_STRINGS = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'i18n/en.json'), 'utf8'));
const DASHBOARD_SOURCE = fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8');
const MODELS_HTML = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_models.html'), 'utf8');

function setup(fetchImpl) {
    const timers = new Map();
    const clearedTimers = [];
    let nextTimerId = 1;
    const restoreFocusCalls = [];
    const location = { href: '/admin/dashboard' };
    const toasts = [];

    const context = {
        URL,
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        window: {
            t: (key) => EN_STRINGS[key] || key,
            location,
            omlxToast: (type, message) => toasts.push({ type, message }),
            omlxRestoreFocus: (targets, opts) => restoreFocusCalls.push({ targets, opts }),
        },
        setTimeout: (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, { fn, ms, cleared: false });
            return id;
        },
        clearTimeout: (id) => {
            clearedTimers.push(id);
            const entry = timers.get(id);
            if (entry) entry.cleared = true;
            timers.delete(id);
        },
        console: { error() {}, warn() {}, debug() {}, log() {} },
        fetch: fetchImpl || (async () => ({ ok: true, status: 200, json: async () => ({}) })),
    };

    vm.createContext(context);
    vm.runInContext(DASHBOARD_SOURCE, context);
    const app = context.dashboard();
    let refreshCount = 0;
    app.refreshManagerModels = async (opts) => {
        refreshCount += 1;
        return opts;
    };

    return {
        app,
        context,
        location,
        toasts,
        timers,
        clearedTimers,
        restoreFocusCalls,
        getRefreshCount: () => refreshCount,
    };
}

test('deleteHFModel tracks per-model busy state, guards double-clicks, and isolates concurrent deletes', async () => {
    const deferred = {};
    const calls = [];
    const { app, getRefreshCount } = setup((url) => {
        calls.push(url);
        return new Promise((resolve) => {
            deferred[url] = resolve;
        });
    });

    app.hfDeleteConfirm = 'model-a';
    const pA1 = app.deleteHFModel('model-a');
    assert.equal(app.hfDeleteConfirm, null);
    assert.equal(app.deletingModels['model-a'], true);

    // Second click while model-a is still deleting is ignored.
    const pA2 = app.deleteHFModel('model-a');
    await pA2;
    assert.equal(calls.length, 1);

    // Concurrent delete on a different model runs independently.
    const pB = app.deleteHFModel('model-b');
    assert.equal(app.deletingModels['model-a'], true);
    assert.equal(app.deletingModels['model-b'], true);
    assert.equal(calls.length, 2);

    // Finish model-a -> model-b remains busy.
    deferred['/admin/api/hf/models/model-a']({ ok: true, status: 200, json: async () => ({}) });
    await pA1;
    assert.equal(Boolean(app.deletingModels['model-a']), false);
    assert.equal(app.deletingModels['model-b'], true);
    assert.equal(getRefreshCount(), 1);

    // Finish model-b -> both cleared.
    deferred['/admin/api/hf/models/model-b']({ ok: true, status: 200, json: async () => ({}) });
    await pB;
    assert.deepEqual(Object.keys(app.deletingModels), []);
    assert.equal(getRefreshCount(), 2);
});

test('deleteHFModel restores focus to trigger on failure and next row or search input on success', async () => {
    const trigger = { id: 'trigger-btn' };
    const nextRowBtn = { id: 'next-row-btn' };
    let remainingRows = [{ querySelector: () => trigger }, { querySelector: () => nextRowBtn }];
    const listEl = {
        querySelectorAll: () => remainingRows,
    };
    const rowEl = {
        closest: (sel) => (sel === '[data-model-list]' ? listEl : null),
    };
    remainingRows[0] = rowEl;
    const containerEl = {
        querySelector: (sel) => (sel === '[data-inline-confirm-trigger]' ? trigger : null),
    };
    const sourceEl = {
        closest: (sel) => {
            if (sel === '[data-inline-confirm]') return containerEl;
            if (sel === '[data-model-row]') return rowEl;
            return null;
        },
    };

    // Failure -> final focus target resolves to the delete trigger.
    {
        const { app, restoreFocusCalls } = setup(async () => ({
            ok: false,
            status: 500,
            json: async () => ({ detail: 'Failed' }),
        }));
        await app.deleteHFModel('model-a', sourceEl);
        const finalCall = restoreFocusCalls[restoreFocusCalls.length - 1];
        assert.ok(finalCall, 'expected focus restoration call');
        assert.equal(finalCall.targets[0](), trigger);
    }

    // Success -> deleted row removed, fallback target resolves to next row button.
    {
        const { app, restoreFocusCalls } = setup(async () => ({
            ok: true,
            status: 200,
            json: async () => ({}),
        }));
        app.refreshManagerModels = async () => {
            remainingRows = [{ querySelector: () => nextRowBtn }];
        };
        await app.deleteHFModel('model-a', sourceEl);
        const finalCall = restoreFocusCalls[restoreFocusCalls.length - 1];
        assert.ok(finalCall, 'expected focus restoration call');
        assert.equal(finalCall.targets[1](), nextRowBtn);
        assert.equal(finalCall.targets[2], '[data-clearable-search-input]');
    }
});

test('deleteHFModel surfaces HTTP 400, 500, non-JSON 502/503, and network errors via modelActionError instead of hfError', async () => {
    for (const { label, fetchImpl, expectedPattern } of [
        {
            label: 'HTTP 400 with detail',
            fetchImpl: async () => ({
                ok: false,
                status: 400,
                json: async () => ({ detail: 'Cannot delete from read-only store' }),
            }),
            expectedPattern: /^Cannot delete from read-only store$/,
        },
        {
            label: 'HTTP 500 with detail',
            fetchImpl: async () => ({
                ok: false,
                status: 500,
                json: async () => ({ detail: 'Permission denied removing weights' }),
            }),
            expectedPattern: /^Permission denied removing weights$/,
        },
        {
            label: 'HTTP 502 non-JSON body',
            fetchImpl: async () => ({
                ok: false,
                status: 502,
                json: async () => {
                    throw new SyntaxError('Unexpected token <');
                },
            }),
            expectedPattern: new RegExp(`^${EN_STRINGS['js.error.delete_model_failed']}$`),
        },
        {
            label: 'HTTP 503 non-JSON body',
            fetchImpl: async () => ({
                ok: false,
                status: 503,
                json: async () => {
                    throw new SyntaxError('Unexpected end of JSON');
                },
            }),
            expectedPattern: new RegExp(`^${EN_STRINGS['js.error.delete_model_failed']}$`),
        },
        {
            label: 'network failure',
            fetchImpl: async () => {
                throw new TypeError('Failed to fetch');
            },
            expectedPattern: new RegExp(
                `${EN_STRINGS['js.error.delete_model_failed']}.*Failed to fetch`,
            ),
        },
    ]) {
        const { app, getRefreshCount } = setup(fetchImpl);
        await app.deleteHFModel('qwen-4b');
        assert.equal(app.hfError, '', `${label}: must not write to hidden hfError`);
        assert.equal(
            Boolean(app.deletingModels['qwen-4b']),
            false,
            `${label}: busy flag must clear`,
        );
        assert.equal(getRefreshCount(), 0, `${label}: must not refresh on failure`);
        const err = app.modelActionError('qwen-4b');
        assert.ok(err, `${label}: must set per-row modelActionError`);
        assert.equal(err.action, 'delete', `${label}: action must be 'delete'`);
        assert.match(err.message, expectedPattern, `${label}: message mismatch`);
    }
});

test('deleteHFModel redirects on HTTP 401 without setting row error or hfError', async () => {
    const { app, location, getRefreshCount } = setup(async () => ({
        ok: false,
        status: 401,
        json: async () => ({ detail: 'Unauthorized' }),
    }));

    await app.deleteHFModel('qwen-4b');
    assert.equal(location.href, '/admin');
    assert.equal(app.modelActionError('qwen-4b'), null);
    assert.equal(app.hfError, '');
    assert.equal(Boolean(app.deletingModels['qwen-4b']), false);
    assert.equal(getRefreshCount(), 0);
});

test('retryModelAction re-invokes deleteHFModel when action is delete and clears error on success', async () => {
    const calledUrls = [];
    const { app, context, getRefreshCount } = setup(async (url) => {
        calledUrls.push(url);
        return { ok: false, status: 500, json: async () => ({ detail: 'Disk busy' }) };
    });

    await app.deleteHFModel('qwen/4b');
    assert.equal(app.modelActionError('qwen/4b')?.action, 'delete');
    assert.equal(app.modelActionError('qwen/4b')?.message, 'Disk busy');

    context.fetch = async (url, opts) => {
        calledUrls.push(`${opts.method} ${url}`);
        return { ok: true, status: 200, json: async () => ({}) };
    };
    await app.retryModelAction('qwen/4b');
    assert.deepEqual(calledUrls, [
        '/admin/api/hf/models/qwen%2F4b',
        'DELETE /admin/api/hf/models/qwen%2F4b',
    ]);
    assert.equal(app.modelActionError('qwen/4b'), null);
    assert.equal(getRefreshCount(), 1);
});

test('setTimedError replaces prior timer for the same field without affecting other fields', () => {
    const { app, timers, clearedTimers } = setup();

    app.setTimedError('hfError', 'First error');
    assert.equal(app.hfError, 'First error');
    assert.equal(timers.size, 1);
    const firstId = Array.from(timers.keys())[0];

    // Separate field gets its own timer without clearing hfError's timer.
    app.setTimedError('msError', 'MS error');
    assert.equal(app.msError, 'MS error');
    assert.equal(timers.size, 2);
    assert.deepEqual(clearedTimers, []);

    // Newer error on hfError cancels the previous hfError timer.
    app.setTimedError('hfError', 'Second error');
    assert.equal(app.hfError, 'Second error');
    assert.deepEqual(clearedTimers, [firstId]);
    assert.equal(timers.size, 2);

    // Firing the active hfError timer clears hfError while leaving msError intact.
    const remainingIds = Array.from(timers.keys());
    const secondHfTimer = timers.get(remainingIds[1]);
    secondHfTimer.fn();
    assert.equal(app.hfError, '');
    assert.equal(app.msError, 'MS error');
});

test('_models.html wires deletingModels busy spinner and reuses model_action_error banner', () => {
    assert.match(MODELS_HTML, /!deletingModels\[model\.name\] && hfDeleteConfirm === model\.name/);
    assert.match(MODELS_HTML, /!deletingModels\[model\.name\] && hfDeleteConfirm !== model\.name/);
    assert.match(MODELS_HTML, /deletingModels\[model\.name\]/);
    assert.match(MODELS_HTML, /aria-busy="true"/);
    assert.match(MODELS_HTML, /ui\.model_action_error\('model\.name'\)/);
});
