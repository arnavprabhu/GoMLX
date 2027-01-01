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
const dialogFocusSource = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/dialog_focus.js'),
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
        win,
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

test('logs search, clear, level filter, and detail panel manage focus and polite announcements without polling noise', async () => {
    const announcements = [];
    const timeouts = new Map();
    let nextTimerId = 1;
    let activeEl = null;

    function makeEl(name, { connected = true, tabIndex = 0 } = {}) {
        return {
            name,
            isConnected: connected,
            tabIndex,
            focusedCount: 0,
            setAttribute() {},
            focus() {
                this.focusedCount += 1;
                activeEl = this;
            },
            getClientRects() {
                return [{}];
            },
        };
    }

    const body = { name: 'body', isConnected: true };
    activeEl = body;
    const searchInput = makeEl('logs-search-input');
    const detailClose = makeEl('log-detail-close');
    const detailPanel = {
        ...makeEl('logs-detail-panel', { tabIndex: -1 }),
        contains(node) {
            return node === this || node === detailClose;
        },
        querySelectorAll() {
            return [detailClose];
        },
    };
    const rowTriggers = new Map();
    const logViewport = {
        ...makeEl('log-viewport', { tabIndex: -1 }),
        scrollTop: 0,
        scrollHeight: 600,
        clientHeight: 400,
        querySelector(sel) {
            const m = sel.match(/data-log-key="([^"]+)"/);
            return m ? (rowTriggers.get(m[1]) || null) : null;
        },
    };

    const doc = {
        hidden: false,
        body,
        get activeElement() { return activeEl; },
        set activeElement(v) { activeEl = v; },
        addEventListener() {},
        querySelector() { return null; },
        getElementById(id) {
            return id === 'logs-search-input' ? searchInput : null;
        },
    };

    const win = {
        t: (key) => ({
            'logs.showing_lines': 'Showing {lines} of {total} lines',
            'logs.showing_lines_filtered': 'Showing {lines} of {total} lines (filtered)',
            'logs.empty_filtered': 'No lines at this level.',
            'logs.empty_file': 'This log file is empty.',
        }[key] || key),
        omlxAnnounce(message, politeness) {
            announcements.push({ message, politeness });
        },
        location: { href: '/admin/dashboard', pathname: '/admin/dashboard', search: '', hash: '' },
        history: { replaceState() {}, pushState() {} },
        addEventListener() {},
        matchMedia: () => ({ matches: false, addEventListener() {} }),
    };

    const sampleLogs = [
        '2026-10-08 10:00:01,000 - omlx.server - INFO - [-] - boot ok',
        '2026-10-08 10:00:02,000 - omlx.server - ERROR - [-] - disk full',
    ].join('\n') + '\n';

    const context = {
        window: win,
        document: doc,
        getComputedStyle: () => ({ visibility: 'visible', display: 'block' }),
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        sessionStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        console: { error() {}, warn() {}, log() {} },
        URL,
        URLSearchParams,
        fetch: async () => ({
            ok: true,
            status: 200,
            headers: makeHeaders({ ETag: '"etag-poll"' }),
            json: async () => ({
                logs: sampleLogs,
                total_lines: 2,
                log_file: 'server.log',
                available_files: ['server.log'],
            }),
        }),
        setInterval: () => 0,
        clearInterval() {},
        setTimeout(fn, ms) {
            const id = nextTimerId++;
            timeouts.set(id, { fn, ms });
            return id;
        },
        clearTimeout(id) {
            timeouts.delete(id);
        },
        Date,
    };

    vm.runInNewContext(dialogFocusSource, context);
    vm.runInNewContext(logsSource, context);
    const dashboardFactory = vm.runInNewContext(dashboardSource + '\n dashboard;', context);
    const app = dashboardFactory();
    app.$refs = { logViewport, logSearchInput: searchInput, logDetailPanel: detailPanel, logDetailClose: detailClose };
    app.$nextTick = (cb) => { if (cb) cb(); };

    // Background poll must emit zero announcements
    await app.loadLogs({ background: true });
    assert.equal(app.logRows.length, 2);
    assert.equal(announcements.length, 0);

    // Search input debounces announcements by 300ms
    app.logSearch = 'disk';
    app.onLogSearchInput();
    assert.equal(announcements.length, 0);
    assert.equal(timeouts.size, 1);
    const [timer] = timeouts.values();
    assert.equal(timer.ms, 300);
    timer.fn();
    assert.equal(announcements.length, 1);
    assert.equal(announcements[0].politeness, 'polite');
    assert.equal(announcements[0].message, 'Showing 1 of 2 lines (filtered)');

    // Clear search announces immediately and restores focus to #logs-search-input
    activeEl = body;
    app.clearLogSearch();
    assert.equal(app.logSearch, '');
    assert.equal(activeEl, searchInput);
    assert.equal(announcements.length, 2);
    assert.equal(announcements[1].message, 'Showing 2 of 2 lines');

    // Level filter announces immediately
    app.setLogMinLevel('ERROR');
    assert.equal(announcements.length, 3);
    assert.equal(announcements[2].message, 'Showing 1 of 2 lines (filtered)');

    // Selecting a row moves focus into detail panel; Escape restores opener
    const row = app.logRows[0];
    const trigger = makeEl('row-trigger');
    rowTriggers.set(row.key, trigger);
    app.selectLogRow(row, trigger);
    assert.equal(app.logSelectedKey, row.key);
    assert.equal(activeEl, detailClose);

    app.handleLogDetailEscape({ key: 'Escape', defaultPrevented: false, preventDefault() {}, stopPropagation() {} });
    assert.equal(app.logSelectedKey, '');
    assert.equal(activeEl, trigger);

    // If opener is virtualized out before close, focus falls back to logViewport (never body)
    app.selectLogRow(row, trigger);
    assert.equal(activeEl, detailClose);
    trigger.isConnected = false;
    rowTriggers.delete(row.key);
    app.closeLogDetail();
    assert.equal(app.logSelectedKey, '');
    assert.equal(activeEl, logViewport);
});

test('background polls do not toggle logLoading while manual refresh toggles and clears on latest reqSeq', async () => {
    const pending = [];
    const { app } = setup({
        fetchImpl: (url, options) =>
            new Promise((resolve) => {
                pending.push({ url, options, resolve });
            }),
    });

    // Background poll leaves logLoading false while in flight
    const bg = app.loadLogs({ background: true });
    assert.equal(pending.length, 1);
    assert.equal(app.logLoading, false);

    // Manual refresh started while background poll is in flight turns logLoading on
    const manual = app.loadLogs();
    assert.equal(pending.length, 2);
    assert.equal(app.logLoading, true);

    // Stale background poll finishing first must NOT clear logLoading
    pending[0].resolve({
        ok: false,
        status: 304,
        headers: makeHeaders({ ETag: '"etag-bg"' }),
    });
    await bg;
    assert.equal(app.logLoading, true);

    // Latest manual request finishing clears logLoading
    pending[1].resolve({
        ok: true,
        status: 200,
        headers: makeHeaders({ ETag: '"etag-manual"' }),
        json: async () => ({
            logs: '2026-10-08 10:00:01,000 - omlx.server - INFO - [-] - ok\n',
            total_lines: 1,
            log_file: 'server.log',
            available_files: ['server.log'],
        }),
    });
    await manual;
    assert.equal(app.logLoading, false);
});

test('logActionError persists across background polls and stays separate from logError', async () => {
    let pollCount = 0;
    const { app } = setup({
        fetchImpl: async (url) => {
            if (url.startsWith('/admin/api/logs/download')) {
                return {
                    ok: false,
                    status: 500,
                    json: async () => ({ detail: 'download failed' }),
                };
            }
            if (url.startsWith('/admin/api/diagnostics/bundle')) {
                throw new Error('bundle offline');
            }
            pollCount++;
            if (pollCount === 1) {
                return {
                    ok: true,
                    status: 200,
                    headers: makeHeaders({ ETag: '"etag-1"' }),
                    json: async () => ({
                        logs: '2026-10-08 10:00:01,000 - omlx.server - INFO - [-] - boot\n',
                        total_lines: 1,
                        log_file: 'server.log',
                        available_files: ['server.log'],
                    }),
                };
            }
            return {
                ok: false,
                status: 304,
                headers: makeHeaders({ ETag: '"etag-1"' }),
            };
        },
    });

    await app.downloadLog();
    assert.equal(app.logActionError, 'download failed');
    assert.equal(app.logError, '');

    // Background 200 poll must not wipe logActionError
    await app.loadLogs({ background: true });
    assert.equal(app.logActionError, 'download failed');
    assert.equal(app.logError, '');

    // Background 304 poll must not wipe logActionError
    await app.loadLogs({ background: true });
    assert.equal(app.logActionError, 'download failed');

    // Manual refresh must also keep logActionError intact until dismissed or retried
    await app.loadLogs();
    assert.equal(app.logActionError, 'download failed');

    // Export failure overwrites logActionError without touching logError
    await app.exportDiagnostics();
    assert.equal(app.logActionError, 'js.error.export_diagnostics_failed');
    assert.equal(app.logError, '');
});

test('logError does not blink during repeated failing background polls and clears on 304, 200, or manual refresh', async () => {
    const pending = [];
    const { app } = setup({
        fetchImpl: () =>
            new Promise((resolve) => {
                pending.push(resolve);
            }),
    });

    // First background poll fails
    const p1 = app.loadLogs({ background: true });
    pending.shift()({
        ok: false,
        status: 503,
        json: async () => ({ detail: 'server unavailable' }),
    });
    await p1;
    assert.equal(app.logError, 'server unavailable');

    // Second background poll in flight must NOT clear logError (no blink)
    const p2 = app.loadLogs({ background: true });
    assert.equal(app.logError, 'server unavailable');
    pending.shift()({
        ok: false,
        status: 503,
        json: async () => ({ detail: 'server unavailable' }),
    });
    await p2;
    assert.equal(app.logError, 'server unavailable');

    // Subsequent 304 clears logError
    const p3 = app.loadLogs({ background: true });
    assert.equal(app.logError, 'server unavailable');
    pending.shift()({
        ok: false,
        status: 304,
        headers: makeHeaders({ ETag: '"etag-ok"' }),
    });
    await p3;
    assert.equal(app.logError, '');

    // Fail again, then verify manual refresh clears logError immediately on start
    const p4 = app.loadLogs({ background: true });
    pending.shift()({
        ok: false,
        status: 502,
        json: async () => ({ detail: 'bad gateway' }),
    });
    await p4;
    assert.equal(app.logError, 'bad gateway');

    const manual = app.loadLogs();
    assert.equal(app.logError, '');
    assert.equal(app.logLoading, true);
    pending.shift()({
        ok: true,
        status: 200,
        headers: makeHeaders({ ETag: '"etag-recovered"' }),
        json: async () => ({
            logs: '2026-10-08 10:00:05,000 - omlx.server - INFO - [-] - recovered\n',
            total_lines: 1,
            log_file: 'server.log',
            available_files: ['server.log'],
        }),
    });
    await manual;
    assert.equal(app.logError, '');
    assert.equal(app.logLoading, false);
});

test('onLogScroll pauses logAutoScroll on scroll-up while programmatic scrollLogToEdge and toggleLogAutoScroll stay guarded', () => {
    const { app } = setup();
    let scrollTopValue = 600;
    const viewport = {
        scrollHeight: 1000,
        clientHeight: 400,
        querySelector: () => null,
        get scrollTop() {
            return scrollTopValue;
        },
        set scrollTop(v) {
            // Clamp like a real DOM element and synchronously fire onLogScroll to test sync guard
            scrollTopValue = Math.max(0, Math.min(v, this.scrollHeight - this.clientHeight));
            app.onLogScroll({ target: this });
        },
    };
    app.$refs.logViewport = viewport;
    app.logAutoScroll = true;

    // Programmatic scrollLogToEdge must not disable logAutoScroll even if scroll event fires synchronously
    app.scrollLogToEdge();
    assert.equal(app.logAutoScroll, true);
    assert.equal(viewport.scrollTop, 600);

    // Async scroll event matching the programmatic scrollTop must not disable logAutoScroll
    app.onLogScroll({ target: { scrollTop: 600, scrollHeight: 1050, clientHeight: 400 } });
    assert.equal(app.logAutoScroll, true);

    // Staying within bottom threshold keeps logAutoScroll enabled
    scrollTopValue = 580;
    app.onLogScroll({ target: viewport });
    assert.equal(app.logAutoScroll, true);

    // Scrolling up above the bottom threshold pauses logAutoScroll
    scrollTopValue = 120;
    app.onLogScroll({ target: viewport });
    assert.equal(app.logAutoScroll, false);

    // Turning Auto-scroll toggle back on scrolls to bottom immediately without tripping the scroll-up guard
    app.toggleLogAutoScroll();
    assert.equal(app.logAutoScroll, true);
    assert.equal(viewport.scrollTop, 600);

    // Turning Auto-scroll toggle off keeps current scroll position
    app.toggleLogAutoScroll();
    assert.equal(app.logAutoScroll, false);
    assert.equal(viewport.scrollTop, 600);
});

test('_logs.html binds line-count reload, auto-scroll toggle, Retry action, and dismissible logActionError', () => {
    const logsTemplate = fs.readFileSync(
        path.join(__dirname, '../omlx_web/templates/dashboard/_logs.html'),
        'utf8',
    );
    assert.match(logsTemplate, /id="logs-lines-input"[\s\S]*?@change="loadLogs\(\)"/);
    assert.match(logsTemplate, /ui\.switch\('logAutoScroll',\s*'toggleLogAutoScroll\(\)'/);
    assert.match(logsTemplate, /ui\.status_banner\('logError'[\s\S]*?@click="loadLogs\(\)"/);
    assert.match(
        logsTemplate,
        /ui\.status_banner\('logActionError'[\s\S]*?dismiss_expr="logActionError = ''"/,
    );
    assert.match(
        logsTemplate,
        /x-text="mainTab !== 'logs' \? '' : \(logIsFiltered \? window\.t\('logs\.showing_lines_filtered'\) : window\.t\('logs\.showing_lines'\)\)\.replace\('\{lines\}', logShownLineCount\)\.replace\('\{total\}', logTotalLines\)"/,
    );
    assert.match(
        logsTemplate,
        /<template\s+x-if="mainTab === 'logs' && logView === 'raw'">[\s\S]*?<textarea[\s\S]*?x-ref="logTextarea"[\s\S]*?:value="filteredLogContent\(\)"[\s\S]*?<\/textarea>[\s\S]*?<\/template>/,
    );
    assert.doesNotMatch(logsTemplate, /x-show="logView === 'raw'"/);
});

test('table view skips filterRawText and raw view memoizes filtered text across reads', async () => {
    const file1Logs = `${[
        '2026-10-08 10:00:01,000 - omlx.server - INFO - [-] - boot ok\r',
        '2026-10-08 10:00:02,000 - omlx.server - ERROR - [-] - disk full\r',
        'Traceback (most recent call last):\r',
        '  File "storage.py", line 42\r',
    ].join('\n')}\n`;
    const file2Logs = `${[
        '2026-10-08 10:05:01,000 - omlx.server - ERROR - [-] - rotated disk full\r',
    ].join('\n')}\n`;

    let currentPayload = {
        logs: file1Logs,
        total_lines: 4,
        log_file: 'server.log',
        available_files: ['server.log', 'server.log.1'],
    };

    const { app, win } = setup({
        fetchImpl: async () => ({
            ok: true,
            status: 200,
            headers: makeHeaders({ ETag: `"etag-${currentPayload.log_file}"` }),
            json: async () => currentPayload,
        }),
    });

    win.t = (key) =>
        ({
            'logs.showing_lines': 'Showing {lines} of {total} lines',
            'logs.showing_lines_filtered': 'Showing {lines} of {total} lines (filtered)',
            'logs.empty_filtered': 'No lines at this level.',
            'logs.empty_file': 'This log file is empty.',
        })[key] || key;

    let filterRawTextCalls = 0;
    const origFilterRawText = win.OmlxLogs.filterRawText;
    win.OmlxLogs.filterRawText = (...args) => {
        filterRawTextCalls += 1;
        return origFilterRawText(...args);
    };

    app.mainTab = 'logs';
    app.logView = 'table';

    // Table view: loadLogs, search input, level filter, and reads must trigger zero filterRawText calls
    await app.loadLogs();
    app.logSearch = 'disk';
    app.onLogSearchInput();
    app.setLogMinLevel('ERROR');
    assert.equal(app.logShownLineCount, 3);
    assert.equal(app.logFilterAnnouncementText(), 'Showing 3 of 4 lines (filtered)');
    assert.equal(filterRawTextCalls, 0);

    // Switching from table view to raw view on Logs tab mounts textarea and scrolls to bottom
    app.logAutoScroll = true;
    const logTextarea = { scrollTop: 0, scrollHeight: 840 };
    app.$nextTick = (cb) => {
        // Simulate Alpine x-if mounting logTextarea before $nextTick runs
        app.$refs.logTextarea = logTextarea;
        if (cb) cb();
    };
    app.setLogView('raw');
    assert.equal(logTextarea.scrollTop, 840);

    const expectedFiltered = `${[
        '2026-10-08 10:00:02,000 - omlx.server - ERROR - [-] - disk full\r',
        'Traceback (most recent call last):\r',
        '  File "storage.py", line 42\r',
    ].join('\n')}\n`;

    assert.equal(app.filteredLogContent(), expectedFiltered);
    assert.equal(app.logShownLineCount, 3);
    assert.equal(app.logFilterAnnouncementText(), 'Showing 3 of 4 lines (filtered)');

    // File switch updates raw output so stale text cannot leak
    currentPayload = {
        logs: file2Logs,
        total_lines: 1,
        log_file: 'server.log.1',
        available_files: ['server.log', 'server.log.1'],
    };
    app.logFile = 'server.log.1';
    app.changeLogFile();
    await new Promise((r) => setImmediate(r));
    assert.equal(app.filteredLogContent(), file2Logs);
    assert.equal(app.logShownLineCount, 1);

    // Auto-scroll disabled scrolls raw textarea to top on view switch
    app.logView = 'table';
    app.logAutoScroll = false;
    logTextarea.scrollTop = 500;
    app.setLogView('raw');
    assert.equal(logTextarea.scrollTop, 0);

    // Verify OmlxLogs.filterRawText memoizes repeated calls for identical inputs without re-scanning
    const logsMod = require('../omlx_web/static/js/logs.js');
    let regexExecCount = 0;
    const origExec = RegExp.prototype.exec;
    RegExp.prototype.exec = function (...args) {
        regexExecCount += 1;
        return origExec.apply(this, args);
    };
    try {
        assert.equal(logsMod.filterRawText(file1Logs, 'ERROR', 'disk'), expectedFiltered);
        const firstPassExecs = regexExecCount;
        assert.ok(firstPassExecs > 0);

        // Repeated calls with same tuple (or equivalent whitespace/case query) hit cache with 0 regex scans
        assert.equal(logsMod.filterRawText(file1Logs, 'ERROR', 'disk'), expectedFiltered);
        assert.equal(logsMod.filterRawText(file1Logs, 'ERROR', '  DISK  '), expectedFiltered);
        assert.equal(regexExecCount, firstPassExecs);

        // Changing query, level, or content invalidates cache
        assert.equal(logsMod.filterRawText(file1Logs, 'ERROR', 'storage.py'), expectedFiltered);
        assert.ok(regexExecCount > firstPassExecs);
        const secondPassExecs = regexExecCount;
        assert.equal(logsMod.filterRawText(file1Logs, 'CRITICAL', 'storage.py'), '');
        assert.ok(regexExecCount > secondPassExecs);
        assert.equal(logsMod.filterRawText('', 'ERROR', 'disk'), '');
        assert.equal(logsMod.filterRawText(file2Logs, 'ERROR', 'disk'), file2Logs);
    } finally {
        RegExp.prototype.exec = origExec;
    }
});
