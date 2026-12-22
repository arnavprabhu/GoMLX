// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/mcp_settings_ui.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const dashboardSource = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
const enJson = JSON.parse(fs.readFileSync(path.join(WEB, 'i18n/en.json'), 'utf8'));

function createMcpFixture(fetchImpl) {
    const toasts = [];
    const fetchCalls = [];
    const windowObj = {
        t: (key) => enJson[key] || key,
        omlxToast: (type, msg, opts) => toasts.push({ type, msg, opts }),
        location: { href: 'http://localhost:8000/admin/dashboard', pathname: '/admin/dashboard', search: '', hash: '' },
        history: { replaceState() {}, pushState() {} },
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        addEventListener() {},
        removeEventListener() {},
        matchMedia: () => ({ matches: false, addEventListener() {} }),
    };
    const sandbox = {
        window: windowObj,
        localStorage: windowObj.localStorage,
        navigator: { language: 'en' },
        URL,
        document: {
            addEventListener() {},
            getElementById: () => null,
            querySelector: () => null,
            querySelectorAll: () => [],
            documentElement: { classList: { add() {}, remove() {}, toggle() {} }, dataset: {} },
            cookie: '',
        },
        console,
        setTimeout,
        clearTimeout,
        setInterval: () => 0,
        clearInterval() {},
        URLSearchParams,
        fetch: async (url, init) => {
            fetchCalls.push({ url, init });
            return fetchImpl(url, init);
        },
    };
    vm.createContext(sandbox);
    vm.runInContext(dashboardSource, sandbox);
    const app = sandbox.window.dashboard ? sandbox.window.dashboard() : sandbox.dashboard();
    app.globalSettings.mcp.config_path = '/etc/omlx/mcp.json';
    app.snapshotGlobalSettings();
    return { app, toasts, fetchCalls };
}

function jsonResponse(status, body) {
    return {
        ok: status >= 200 && status < 300,
        status,
        json: async () => body,
    };
}

test('loadMcpStatus tracks mcpLoading, sets mcpLoadFailed and mcpError on 500, and recovers on retry', async () => {
    let attempt = 0;
    let resolveDeferred;
    const { app } = createMcpFixture(async (url) => {
        assert.equal(url, '/admin/api/mcp/status');
        attempt += 1;
        if (attempt === 1) {
            return new Promise((resolve) => {
                resolveDeferred = () => resolve(jsonResponse(500, { detail: 'Backend unavailable' }));
            });
        }
        return jsonResponse(200, {
            configured: true,
            config_path: '/etc/omlx/mcp.json',
            active_config_path: '/etc/omlx/mcp.json',
            env_override: null,
            expose_tools: true,
            connected_count: 1,
            total_count: 1,
            tools_count: 2,
            last_error: null,
            servers: [{ name: 'fs', state: 'connected', transport: 'stdio', tools_count: 2, error: null, tools: [] }],
            tools: [],
        });
    });

    const firstLoad = app.loadMcpStatus();
    assert.equal(app.mcpLoading, true);
    assert.equal(app.mcpLoadFailed, false);
    resolveDeferred();
    await firstLoad;

    assert.equal(app.mcpLoading, false);
    assert.equal(app.mcpLoadFailed, true);
    assert.equal(app.mcpError, 'Backend unavailable');
    assert.equal(app.mcpStatus.configured, false);

    // Retry succeeds and clears error + loadFailed
    await app.loadMcpStatus();
    assert.equal(app.mcpLoading, false);
    assert.equal(app.mcpLoadFailed, false);
    assert.equal(app.mcpError, '');
    assert.equal(app.mcpStatus.configured, true);
    assert.equal(app.mcpStatus.servers.length, 1);
});

test('loadMcpStatus sets fallback error message and mcpLoadFailed on network error', async () => {
    const { app } = createMcpFixture(async () => {
        throw new Error('Failed to fetch');
    });

    await app.loadMcpStatus();
    assert.equal(app.mcpLoading, false);
    assert.equal(app.mcpLoadFailed, true);
    assert.match(app.mcpError, /Failed to load MCP status/);
});

test('reloadMcp sends {} when Config Path is unchanged and shows reload_success toast', async () => {
    const { app, toasts, fetchCalls } = createMcpFixture(async () =>
        jsonResponse(200, {
            configured: true,
            config_path: '/etc/omlx/mcp.json',
            active_config_path: '/etc/omlx/mcp.json',
            connected_count: 1,
            total_count: 1,
            tools_count: 1,
            last_error: null,
            servers: [],
            tools: [],
        })
    );

    assert.equal(app.mcpConfigPathDirty, false);
    await app.reloadMcp();

    assert.equal(fetchCalls.length, 1);
    assert.equal(fetchCalls[0].url, '/admin/api/mcp/reload');
    assert.deepEqual(JSON.parse(fetchCalls[0].init.body), {});
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].type, 'success');
    assert.equal(toasts[0].msg, enJson['settings.mcp.reload_success']);
});

test('reloadMcp persists edited Config Path, clears MCP dirty state, and preserves unrelated dirty settings', async () => {
    const { app, toasts, fetchCalls } = createMcpFixture(async () =>
        jsonResponse(200, {
            configured: true,
            config_path: '/etc/omlx/mcp-prod.json',
            active_config_path: '/etc/omlx/mcp-prod.json',
            connected_count: 2,
            total_count: 2,
            tools_count: 18,
            last_error: null,
            servers: [],
            tools: [],
        })
    );

    // Edit an unrelated setting too
    app.globalSettings.server.port = 9000;
    app.globalSettings.mcp.config_path = '  /etc/omlx/mcp-prod.json  ';

    assert.equal(app.mcpConfigPathDirty, true);
    assert.equal(app.isSettingsSectionDirty('settings-mcp'), true);
    assert.equal(app.globalSettingsChangedCount, 2);

    await app.reloadMcp();

    assert.equal(fetchCalls.length, 1);
    assert.deepEqual(JSON.parse(fetchCalls[0].init.body), {
        config_path: '/etc/omlx/mcp-prod.json',
        persist: true,
    });
    assert.equal(app.globalSettings.mcp.config_path, '/etc/omlx/mcp-prod.json');
    assert.equal(app.globalSettingsSnapshot.mcp.config_path, '/etc/omlx/mcp-prod.json');
    assert.equal(app.mcpStatus.active_config_path, '/etc/omlx/mcp-prod.json');
    assert.equal(app.mcpConfigPathDirty, false);
    assert.equal(app.isSettingsSectionDirty('settings-mcp'), false);
    // Unrelated setting remains dirty and untouched
    assert.equal(app.globalSettingsChangedCount, 1);
    assert.equal(app.isSettingsSectionDirty('settings-server'), true);
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].type, 'success');
    assert.equal(toasts[0].msg, enJson['settings.mcp.save_reload_success']);
});

test('reloadMcp on invalid Config Path keeps edited input, shows error, and omits success toast', async () => {
    const { app, toasts } = createMcpFixture(async () =>
        jsonResponse(400, { detail: 'Invalid MCP config: file not found' })
    );

    app.globalSettings.mcp.config_path = '/nope/missing.json';
    assert.equal(app.mcpConfigPathDirty, true);

    await app.reloadMcp();

    assert.equal(app.globalSettings.mcp.config_path, '/nope/missing.json');
    assert.equal(app.globalSettingsSnapshot.mcp.config_path, '/etc/omlx/mcp.json');
    assert.equal(app.mcpConfigPathDirty, true);
    assert.equal(app.mcpError, 'Invalid MCP config: file not found');
    assert.equal(toasts.length, 0);
});

test('reconnectMcpServer and refreshMcpTools show success toasts only when HTTP 200 has no last_error', async () => {
    let mode = 'ok';
    const { app, toasts } = createMcpFixture(async () => {
        if (mode === 'ok') {
            return jsonResponse(200, {
                configured: true,
                connected_count: 1,
                total_count: 1,
                tools_count: 4,
                last_error: null,
                servers: [],
                tools: [],
            });
        }
        return jsonResponse(200, {
            configured: true,
            connected_count: 0,
            total_count: 1,
            tools_count: 0,
            last_error: 'server timed out',
            servers: [],
            tools: [],
        });
    });

    await app.reconnectMcpServer('filesystem');
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].type, 'success');
    assert.equal(toasts[0].msg, 'Reconnected MCP server filesystem.');

    await app.refreshMcpTools();
    assert.equal(toasts.length, 2);
    assert.equal(toasts[1].type, 'success');
    assert.equal(toasts[1].msg, enJson['settings.mcp.refresh_tools_success']);

    // When last_error is present, do not show success toast
    mode = 'with_error';
    await app.reconnectMcpServer('filesystem');
    await app.refreshMcpTools();
    assert.equal(toasts.length, 2);
    assert.equal(app.mcpError, 'server timed out');
});
