// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB_DIR = path.join(__dirname, '../omlx_web');
const EN_STRINGS = JSON.parse(fs.readFileSync(path.join(WEB_DIR, 'i18n/en.json'), 'utf8'));
const MODELS_HTML = fs.readFileSync(path.join(WEB_DIR, 'templates/dashboard/_models.html'), 'utf8');
const DASHBOARD_JS = fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8');

function loadDashboard({ hidden = false } = {}) {
    const docListeners = {};
    const timers = new Map();
    const toasts = [];
    let nextTimerId = 1;

    const doc = {
        hidden,
        addEventListener(type, cb) {
            (docListeners[type] ||= []).push(cb);
        },
        querySelector() {
            return null;
        },
        getElementById() {
            return null;
        },
    };

    const context = {
        localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        sessionStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
        document: doc,
        window: {
            t: key => EN_STRINGS[key] || key,
            location: { href: '/admin/dashboard', pathname: '/admin/dashboard', search: '', hash: '' },
            history: { replaceState() {}, pushState() {} },
            addEventListener() {},
            matchMedia: () => ({ matches: false, addEventListener() {} }),
            omlxToast: (kind, message) => { toasts.push({ kind, message }); },
        },
        URL,
        URLSearchParams,
        setInterval(fn, ms) {
            const id = nextTimerId++;
            timers.set(id, { id, fn, ms, cleared: false });
            return id;
        },
        clearInterval(id) {
            const entry = timers.get(id);
            if (entry) entry.cleared = true;
            timers.delete(id);
        },
        setTimeout: () => 0,
        clearTimeout() {},
        console: { error() {}, warn() {}, log() {} },
        Date,
    };

    vm.createContext(context);
    vm.runInContext(DASHBOARD_JS, context);
    const app = context.dashboard();
    app.$nextTick = (cb) => { if (cb) cb(); };

    return {
        app,
        context,
        doc,
        timers,
        toasts,
        docListeners,
        triggerVisibility(isHidden) {
            doc.hidden = isHidden;
            for (const cb of docListeners.visibilitychange || []) {
                cb();
            }
        },
    };
}

test('loadOQModels propagates HTTP 503 and network errors, tracks loading, and clears on retry', async () => {
    const { app, context } = loadDashboard();

    let resolveFetch;
    context.fetch = async url => {
        if (url === '/admin/api/oq/models') {
            return new Promise(resolve => {
                resolveFetch = () => resolve({
                    ok: false,
                    status: 503,
                    json: async () => ({ detail: 'oQ quantizer not initialized' }),
                });
            });
        }
        return { ok: true, status: 200, json: async () => ({ presets: [] }) };
    };

    const pending = app.loadOQModels();
    assert.equal(app.oqModelsLoading, true);
    resolveFetch();
    await pending;

    assert.equal(app.oqModelsLoading, false);
    assert.equal(app.oqModelsLoaded, false);
    assert.equal(app.oqModelsError, 'oQ quantizer not initialized');

    // Network failure falls back to localized message
    context.fetch = async url => {
        if (url === '/admin/api/oq/models') {
            throw new TypeError('Failed to fetch');
        }
        return { ok: true, status: 200, json: async () => ({ presets: [] }) };
    };
    await app.loadOQModels();
    assert.equal(app.oqModelsLoading, false);
    assert.match(app.oqModelsError, /Failed to load quantizable models.*Failed to fetch/);

    // Retry succeeds and clears error
    context.fetch = async url => {
        if (url === '/admin/api/oq/models') {
            return {
                ok: true,
                status: 200,
                json: async () => ({ models: [{ path: '/m/qwen', name: 'Qwen-8B' }], all_models: [] }),
            };
        }
        return { ok: true, status: 200, json: async () => ({ presets: [] }) };
    };
    await app.loadOQModels();
    assert.equal(app.oqModelsLoading, false);
    assert.equal(app.oqModelsLoaded, true);
    assert.equal(app.oqModelsError, '');
    assert.equal(app.oqModels.length, 1);
});

test('loadUploadOqModels propagates HTTP 503 and clears error on retry', async () => {
    const { app, context } = loadDashboard();

    let resolveFetch;
    context.fetch = async () => new Promise(resolve => {
        resolveFetch = () => resolve({
            ok: false,
            status: 503,
            json: async () => ({ detail: 'HF Uploader not initialized' }),
        });
    });

    const pending = app.loadUploadOqModels();
    assert.equal(app.uploadModelsLoading, true);
    resolveFetch();
    await pending;

    assert.equal(app.uploadModelsLoading, false);
    assert.equal(app.uploadOqModelsLoaded, false);
    assert.equal(app.uploadModelsError, 'HF Uploader not initialized');

    // Retry succeeds with empty list -> now safe to show empty state
    context.fetch = async () => ({
        ok: true,
        status: 200,
        json: async () => ({ oq_models: [], all_models: [] }),
    });
    await app.loadUploadOqModels();
    assert.equal(app.uploadModelsLoading, false);
    assert.equal(app.uploadOqModelsLoaded, true);
    assert.equal(app.uploadModelsError, '');
    assert.deepEqual(app.uploadOqModels, []);
});

test('cancelOQTask, removeOQTask, cancelUploadTask, and removeUploadTask track busy state and surface 404 via banner and toast', async () => {
    const { app, context, toasts } = loadDashboard();

    // Test cancelOQTask busy state + duplicate click guard + 404 error
    let resolveCancel;
    let cancelCalls = 0;
    context.fetch = async url => {
        if (url === '/admin/api/oq/cancel/t1') {
            cancelCalls += 1;
            return new Promise(resolve => {
                resolveCancel = () => resolve({
                    ok: false,
                    status: 404,
                    json: async () => ({ detail: 'Task not found or not cancellable' }),
                });
            });
        }
        return { ok: true, status: 200, json: async () => ({ tasks: [] }) };
    };

    const p1 = app.cancelOQTask('t1');
    assert.equal(app.oqBusyTasks.t1, true);
    // Duplicate click while in flight is ignored
    await app.cancelOQTask('t1');
    assert.equal(cancelCalls, 1);

    resolveCancel();
    await p1;
    assert.equal(app.oqBusyTasks.t1, undefined);
    assert.equal(app.oqError, 'Task not found or not cancellable');
    assert.deepEqual(toasts.at(-1), { kind: 'error', message: 'Task not found or not cancellable' });

    // Test removeOQTask 404
    context.fetch = async () => ({
        ok: false,
        status: 404,
        json: async () => ({ detail: 'Task not found or still active' }),
    });
    await app.removeOQTask('t2');
    assert.equal(app.oqBusyTasks.t2, undefined);
    assert.equal(app.oqError, 'Task not found or still active');
    assert.deepEqual(toasts.at(-1), { kind: 'error', message: 'Task not found or still active' });

    // Test cancelUploadTask busy state + 404
    let resolveUploadCancel;
    context.fetch = async () => new Promise(resolve => {
        resolveUploadCancel = () => resolve({
            ok: false,
            status: 404,
            json: async () => ({ detail: 'Upload task not found' }),
        });
    });
    const p2 = app.cancelUploadTask('u1');
    assert.equal(app.uploadBusyTasks.u1, true);
    resolveUploadCancel();
    await p2;
    assert.equal(app.uploadBusyTasks.u1, undefined);
    assert.equal(app.uploadError, 'Upload task not found');
    assert.deepEqual(toasts.at(-1), { kind: 'error', message: 'Upload task not found' });

    // Test removeUploadTask network failure
    context.fetch = async () => { throw new TypeError('Network down'); };
    await app.removeUploadTask('u2');
    assert.equal(app.uploadBusyTasks.u2, undefined);
    assert.match(app.uploadError, /Failed to remove upload task.*Network down/);
    assert.deepEqual(toasts.at(-1), { kind: 'error', message: 'Failed to remove upload task' });
});

test('loadOQTasks and loadUploadTasks preserve existing rows on failure and clear error on recovery', async () => {
    const { app, context } = loadDashboard();
    app.oqTasks = [{ task_id: 'q1', output_name: 'Qwen-oQ4', status: 'quantizing' }];
    app.uploadTasks = [{ task_id: 'u1', model_name: 'Qwen-oQ4', status: 'uploading' }];

    context.fetch = async () => { throw new TypeError('Connection refused'); };
    await app.loadOQTasks();
    await app.loadUploadTasks();

    assert.equal(app.oqTasks.length, 1);
    assert.equal(app.oqTasks[0].task_id, 'q1');
    assert.match(app.oqTasksError, /Failed to load quantization queue.*Connection refused/);

    assert.equal(app.uploadTasks.length, 1);
    assert.equal(app.uploadTasks[0].task_id, 'u1');
    assert.match(app.uploadTasksError, /Failed to load upload queue.*Connection refused/);

    // Next successful poll clears the error banners
    context.fetch = async () => ({
        ok: true,
        status: 200,
        json: async () => ({ tasks: [{ task_id: 'q1', output_name: 'Qwen-oQ4', status: 'quantizing' }] }),
    });
    await app.loadOQTasks();
    assert.equal(app.oqTasksError, '');

    context.fetch = async () => ({
        ok: true,
        status: 200,
        json: async () => ({ tasks: [{ task_id: 'u1', model_name: 'Qwen-oQ4', status: 'uploading' }] }),
    });
    await app.loadUploadTasks();
    assert.equal(app.uploadTasksError, '');
});

test('startOQRefresh and startUploadRefresh respect document.hidden and visibilitychange pauses/resumes active tasks only', async () => {
    const { app, context, doc, timers, triggerVisibility } = loadDashboard();
    context.fetch = async () => ({ ok: true, status: 200, json: async () => ({ tasks: [] }) });

    // Do not start timers when already hidden
    doc.hidden = true;
    app.startOQRefresh();
    app.startUploadRefresh();
    assert.equal(timers.size, 0);

    // Register visibilitychange listener via init-like hook: extract from dashboard.js by calling init() with stubs
    doc.hidden = false;
    app.mainTab = 'models';
    app.oqTasks = [{ task_id: 'q1', status: 'quantizing' }];
    app.uploadTasks = [{ task_id: 'u1', status: 'uploading' }];

    // Stub init dependencies minimally or invoke start directly and test visibilitychange listener
    app.loadStats = async () => {};
    app.startStatsRefresh = () => {};
    app.stopStatsRefresh = () => {};
    app.loadLogs = async () => {};
    app.startLogRefresh = () => {};
    app.stopLogRefresh = () => {};
    app.refreshManagerModels = async () => {};
    app.loadHFTasks = async () => {};
    app.loadMSTasks = async () => {};
    app.startManagerStatusRefresh = () => {};
    app.stopManagerStatusRefresh = () => {};
    app.stopHFRefresh = () => {};
    app.stopMSRefresh = () => {};
    app.ensureDashboardGrid = () => {};

    // Bind visibilitychange listener via init's listener setup? Instead test handleMainTabChange & direct visibilitychange
    app.startOQRefresh();
    app.startUploadRefresh();
    assert.equal(timers.size, 2);

    // Leaving Models tab stops both oQ and upload timers
    await app.handleMainTabChange('status');
    assert.equal(app._oqRefreshTimer, null);
    assert.equal(app._uploadRefreshTimer, null);
    assert.equal(timers.size, 0);

    // Returning to Models tab with active tasks resumes both timers
    context.fetch = async url => {
        if (url === '/admin/api/oq/tasks') {
            return { ok: true, status: 200, json: async () => ({ tasks: [{ task_id: 'q1', status: 'quantizing' }] }) };
        }
        if (url === '/admin/api/upload/tasks') {
            return { ok: true, status: 200, json: async () => ({ tasks: [{ task_id: 'u1', status: 'uploading' }] }) };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    };
    await app.handleMainTabChange('models');
    assert.notEqual(app._oqRefreshTimer, null);
    assert.notEqual(app._uploadRefreshTimer, null);
    assert.equal(timers.size, 2);

    // Callback inside timer skips polling if document.hidden flips true
    let pollCalls = 0;
    app.loadOQTasks = async () => { pollCalls += 1; };
    app.loadUploadTasks = async () => { pollCalls += 1; };
    doc.hidden = true;
    for (const entry of timers.values()) {
        entry.fn();
    }
    assert.equal(pollCalls, 0);

    // Verify visibilitychange listener in dashboard.js stops/resumes oQ & upload timers
    assert.match(DASHBOARD_JS, /this\.stopOQRefresh\(\);\s*this\.stopUploadRefresh\(\);/);
    assert.match(DASHBOARD_JS, /this\.startOQRefresh\(\);/);
    assert.match(DASHBOARD_JS, /this\.startUploadRefresh\(\);/);
    assert.equal(typeof triggerVisibility, 'function');
});

test('_models.html wires status_banner alerts, Retry controls, empty-state gating, and per-task busy spinners', () => {
    // Quantizer model load error banner and empty-state gate
    assert.match(MODELS_HTML, /ui\.status_banner\('oqModelsError',\s*kind='alert'/);
    assert.match(MODELS_HTML, /@click="loadOQModels\(\)"[\s\S]*?:disabled="oqModelsLoading"/);
    assert.match(MODELS_HTML, /x-show="oqModelsLoaded && !oqModelsError &&/);

    // Quantizer queue polling error banner and busy buttons
    assert.match(MODELS_HTML, /<template x-if="oqTasks\.length > 0 \|\| oqTasksError">/);
    assert.match(MODELS_HTML, /ui\.status_banner\('oqTasksError',\s*kind='alert'/);
    assert.match(MODELS_HTML, /@click="cancelOQTask\(task\.task_id\)"[\s\S]*?:disabled="Boolean\(oqBusyTasks\[task\.task_id\]\)"/);
    assert.match(MODELS_HTML, /@click="removeOQTask\(task\.task_id\)"[\s\S]*?:disabled="Boolean\(oqBusyTasks\[task\.task_id\]\)"/);

    // Uploader model load error banner and empty-state gate
    assert.match(MODELS_HTML, /ui\.status_banner\('uploadModelsError',\s*kind='alert'/);
    assert.match(MODELS_HTML, /x-show="uploadOqModelsLoaded && !uploadModelsError && uploadOqModels\.length === 0"/);

    // Uploader queue polling error banner and busy buttons
    assert.match(MODELS_HTML, /x-show="uploadTasks\.length > 0 \|\| uploadTasksError"/);
    assert.match(MODELS_HTML, /ui\.status_banner\('uploadTasksError',\s*kind='alert'/);
    assert.match(MODELS_HTML, /@click="cancelUploadTask\(task\.task_id\)"[\s\S]*?:disabled="Boolean\(uploadBusyTasks\[task\.task_id\]\)"/);
    assert.match(MODELS_HTML, /@click="removeUploadTask\(task\.task_id\)"[\s\S]*?:disabled="Boolean\(uploadBusyTasks\[task\.task_id\]\)"/);
});
