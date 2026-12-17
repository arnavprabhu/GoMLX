// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const dashboardSource = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/dashboard.js'),
    'utf8'
);
const logsSource = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/logs.js'),
    'utf8'
);

function makeHeaders(map = {}) {
    const lower = Object.fromEntries(
        Object.entries(map).map(([k, v]) => [k.toLowerCase(), v])
    );
    return {
        get(name) {
            return lower[String(name).toLowerCase()] ?? null;
        },
    };
}

function setup({ fetchImpl, hidden = false } = {}) {
    const docListeners = {};
    const winListeners = {};
    const intervals = new Map();
    let nextIntervalId = 1;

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

    const win = {
        t: (key) => key,
        location: { href: '/admin/dashboard', pathname: '/admin/dashboard', search: '', hash: '' },
        history: { replaceState() {}, pushState() {} },
        addEventListener(type, cb) {
            (winListeners[type] ||= []).push(cb);
        },
        matchMedia: () => ({ matches: false, addEventListener() {} }),
    };

    const context = {
        window: win,
        document: doc,
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        sessionStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        console: { error() {}, warn() {}, log() {} },
        URL,
        URLSearchParams,
        fetch: fetchImpl || (async () => ({ ok: true, status: 200, headers: makeHeaders(), json: async () => ({}) })),
        setInterval(fn, ms) {
            const id = nextIntervalId++;
            intervals.set(id, { fn, ms });
            return id;
        },
        clearInterval(id) {
            intervals.delete(id);
        },
        setTimeout: () => 0,
        clearTimeout() {},
        Date,
    };

    vm.runInNewContext(logsSource, context);
    const dashboardFactory = vm.runInNewContext(dashboardSource + '\n dashboard;', context);
    const app = dashboardFactory();
    app.$refs = { logViewport: { scrollTop: 120, scrollHeight: 1000, clientHeight: 400, querySelector: () => null } };
    app.$nextTick = (cb) => { if (cb) cb(); };

    return {
        app,
        doc,
        intervals,
        triggerVisibility(isHidden) {
            doc.hidden = isHidden;
            for (const cb of docListeners.visibilitychange || []) {
                cb();
            }
        },
    };
}

test('loadLogs sends If-None-Match and skips json() and ingestLogText() on 304', async () => {
    const calls = [];
    let jsonCalls = 0;
    const sampleLine = '2026-10-08 10:00:01,000 - omlx.server - INFO - [-] - boot ok\n';

    const { app } = setup({
        fetchImpl: async (url, options) => {
            calls.push({ url, options });
            if (calls.length === 1) {
                return {
                    ok: true,
                    status: 200,
                    headers: makeHeaders({ ETag: '"etag-v1"' }),
                    json: async () => {
                        jsonCalls++;
                        return {
                            logs: sampleLine,
                            total_lines: 1,
                            log_file: 'server.log',
                            available_files: ['server.log'],
                        };
                    },
                };
            }
            return {
                ok: false,
                status: 304,
                headers: makeHeaders({ ETag: '"etag-v1"' }),
                json: async () => {
                    jsonCalls++;
                    throw new Error('json() must not be called on 304');
                },
            };
        },
    });

    let ingestCalls = 0;
    const origIngest = app.ingestLogText.bind(app);
    app.ingestLogText = (...args) => {
        ingestCalls++;
        return origIngest(...args);
    };

    await app.loadLogs();
    assert.equal(calls.length, 1);
    assert.equal(calls[0].options, undefined);
    assert.equal(jsonCalls, 1);
    assert.equal(ingestCalls, 1);
    assert.equal(app.logRows.length, 1);

    // Select a row and preserve scroll state
    app.logSelectedKey = app.logRows[0].key;
    const prevRows = app.logRows;
    app.$refs.logViewport.scrollTop = 77;
    app.logScrollTop = 77;

    // Second poll sends If-None-Match and receives 304
    await app.loadLogs({ background: true });
    assert.equal(calls.length, 2);
    assert.equal(calls[1].options?.headers?.['If-None-Match'], '"etag-v1"');
    assert.equal(jsonCalls, 1);
    assert.equal(ingestCalls, 1);
    assert.strictEqual(app.logRows, prevRows);
    assert.equal(app.logSelectedKey, prevRows[0].key);
    assert.equal(app.$refs.logViewport.scrollTop, 77);
    assert.equal(app.logError, '');
});

test('loadLogs prevents overlapping background polls and lets manual changes supersede stale responses', async () => {
    const pending = [];
    const { app } = setup({
        fetchImpl: (url, options) => new Promise((resolve) => {
            pending.push({ url, options, resolve });
        }),
    });

    // Start first background poll
    const bg1 = app.loadLogs({ background: true });
    assert.equal(pending.length, 1);

    // Second overlapping background poll is skipped
    await app.loadLogs({ background: true });
    assert.equal(pending.length, 1);

    // Manual file switch supersedes the in-flight background poll
    app.logFile = 'server.log.2026-12-10';
    const manual = app.loadLogs();
    assert.equal(pending.length, 2);
    assert.ok(pending[1].url.includes('file=server.log.2026-12-10'));

    // Resolve the newer manual request first
    pending[1].resolve({
        ok: true,
        status: 200,
        headers: makeHeaders({ ETag: '"etag-rotated"' }),
        json: async () => ({
            logs: '2026-10-08 10:00:02,000 - omlx.server - INFO - [-] - rotated log\n',
            total_lines: 1,
            log_file: 'server.log.2026-12-10',
            available_files: ['server.log', 'server.log.2026-12-10'],
        }),
    });
    await manual;
    assert.ok(app.logContent.includes('rotated log'));
    assert.equal(app._logEtag, '"etag-rotated"');

    // Now resolve the stale background poll — it must NOT overwrite state
    pending[0].resolve({
        ok: true,
        status: 200,
        headers: makeHeaders({ ETag: '"etag-stale"' }),
        json: async () => ({
            logs: '2026-10-08 10:00:01,000 - omlx.server - INFO - [-] - stale log\n',
            total_lines: 99,
            log_file: 'server.log',
            available_files: ['server.log'],
        }),
    });
    await bg1;
    assert.ok(app.logContent.includes('rotated log'));
    assert.equal(app.logTotalLines, 1);
    assert.equal(app._logEtag, '"etag-rotated"');
});

test('loadLogs resets ETag when logFile or logLines changes', async () => {
    const calls = [];
    const { app } = setup({
        fetchImpl: async (url, options) => {
            calls.push({ url, options });
            return {
                ok: true,
                status: 200,
                headers: makeHeaders({ ETag: `"etag-${calls.length}"` }),
                json: async () => ({
                    logs: '2026-10-08 10:00:01,000 - omlx.server - INFO - [-] - ok\n',
                    total_lines: 1,
                    log_file: app.logFile,
                    available_files: ['server.log', 'server.log.2026-12-10'],
                }),
            };
        },
    });

    await app.loadLogs();
    assert.equal(calls[0].options, undefined);

    // Same (logFile, logLines) sends If-None-Match
    await app.loadLogs();
    assert.equal(calls[1].options?.headers?.['If-None-Match'], '"etag-1"');

    // Changing logLines resets ETag so If-None-Match is not sent
    app.logLines = 1000;
    await app.loadLogs();
    assert.equal(calls[2].options, undefined);
    assert.ok(calls[2].url.includes('lines=1000'));

    // Changing logFile via changeLogFile resets ETag
    app.logFile = 'server.log.2026-12-10';
    app.changeLogFile();
    // Wait for async fetch triggered by changeLogFile
    await new Promise((r) => setImmediate(r));
    assert.equal(calls.length, 4);
    assert.equal(calls[3].options, undefined);
    assert.ok(calls[3].url.includes('file=server.log.2026-12-10'));
});

test('visibilitychange pauses log polling when hidden and resumes on visible in logs tab', async () => {
    const { app, intervals, triggerVisibility } = setup();

    // Stub init dependencies so we can register the real visibilitychange listener
    app.applyTheme = () => {};
    app.applyTabStateFromUrl = () => {};
    app.loadGlobalSettings = async () => {};
    app.loadModels = async () => {};
    app.loadServerInfo = async () => {};
    app.loadProfileFields = async () => {};
    app.loadPresets = async () => {};
    app.checkForUpdate = async () => {};
    app.fetchClaudeDesktopStatus = () => {};
    app.startUpdateCheckTimer = () => {};
    app.pollPrefillLending = () => {};
    app.settingsScrollToHash = () => {};
    app.$watch = () => {};
    app.loadStats = async () => {};
    app.startStatsRefresh = () => {};
    app.stopStatsRefresh = () => {};

    let loadLogsCalls = 0;
    app.loadLogs = async () => {
        loadLogsCalls++;
    };

    // Invoke init() to attach visibilitychange listener
    app.mainTab = 'logs';
    await app.init();

    assert.equal(app.logAutoRefresh, true);
    assert.equal(intervals.size, 1);

    // Tab becomes hidden -> log polling stops
    const callsBeforeHide = loadLogsCalls;
    triggerVisibility(true);
    assert.equal(app.logAutoRefresh, false);
    assert.equal(intervals.size, 0);

    // Tab becomes visible again while on logs tab -> immediately loads and restarts polling
    triggerVisibility(false);
    assert.equal(loadLogsCalls, callsBeforeHide + 1);
    assert.equal(app.logAutoRefresh, true);
    assert.equal(intervals.size, 1);

    // Switching away from logs and toggling visibility does not poll logs
    app.mainTab = 'models';
    app.stopLogRefresh();
    const callsOnModels = loadLogsCalls;
    triggerVisibility(true);
    triggerVisibility(false);
    assert.equal(loadLogsCalls, callsOnModels);
    assert.equal(app.logAutoRefresh, false);
});
