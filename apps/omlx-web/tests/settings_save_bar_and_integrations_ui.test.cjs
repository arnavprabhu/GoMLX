// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/settings_save_bar_and_integrations_ui.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const dashboardSource = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
const settingsTemplate = fs.readFileSync(path.join(WEB, 'templates/dashboard/_settings.html'), 'utf8');
const applicationsTemplate = fs.readFileSync(path.join(WEB, 'templates/dashboard/blocks/_applications.html'), 'utf8');
const enJson = JSON.parse(fs.readFileSync(path.join(WEB, 'i18n/en.json'), 'utf8'));

function createDashboardFixture(options = {}) {
    const serverPayload = {
        base_path: '/tmp/omlx',
        server: {
            host: '127.0.0.1',
            port: 8000,
            log_level: 'info',
            sse_keepalive_mode: 'chunk',
            burst_decode_mode: 'balanced',
            preserve_mid_system_cache: true,
            gpu_keep_warm_idle_window: 300,
            distributed_inference_enabled: false,
            distributed_inference_active: false,
            max_audio_upload_size: '100MB',
        },
        tls: { enabled: false, port: 8443, cert_file: '', key_file: '' },
        model: {
            model_dirs: ['/tmp/models'],
            model_fallback: false,
            hide_helper_models: false,
            ollama_models_enabled: false,
            ollama_models_path: '/Users/test/.ollama/models',
            ollama_models_exists: true,
            lmstudio_models_enabled: false,
            lmstudio_models_path: '/Users/test/.lmstudio/models',
            lmstudio_models_exists: true,
        },
        memory: { prefill_memory_guard: true, memory_guard_tier: 'balanced', memory_guard_custom_ceiling_gb: 0 },
        scheduler: {
            max_concurrent_requests: 8,
            embedding_batch_size: 32,
            chunked_prefill: false,
            prefill_priority: 'context',
            concurrent_priority: 'balanced',
        },
        cache: {
            enabled: true,
            ssd_cache_dir: '/tmp/cache',
            ssd_cache_unavailable: false,
            ssd_cache_max_size: 'auto',
            hot_cache_max_size: '0',
            hot_cache_write_through: false,
            ane_compile_cache: false,
            initial_cache_blocks: 256,
            hot_cache_only: false,
            gdn_snapshot_storage: 'auto',
            gdn_ssd_split_enabled: true,
            gdn_ssd_pending_max_size: '512MB',
            gdn_sidecar_precision: 'fp32',
        },
        sampling: {
            max_context_window: 32768,
            max_context_window_policy: null,
            max_tokens: 32768,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            repetition_penalty: 1.0,
        },
        mcp: { config_path: '', expose_tools: true },
        usage: { usage_history: true },
        logging: { save_to_disk: true },
        huggingface: { endpoint: '', hf_cache_enabled: true, hf_cache_path: '', token_set: false },
        network: { http_proxy: '', https_proxy: '', no_proxy: '', ca_bundle: '' },
        auth: {
            api_key_set: false,
            api_key: '',
            skip_api_key_verification: false,
            allow_unauthenticated_inference: false,
            sub_keys: [],
        },
        claude_code: { mode: 'cloud', opus_model: null, sonnet_model: null, haiku_model: null, desktop_enabled: false },
        integrations: {
            copilot_model: null,
            codex_model: null,
            opencode_model: null,
            openclaw_model: null,
            hermes_model: null,
            pi_model: null,
            vibe_model: null,
            dsh_model: null,
            openclaw_tools_profile: 'full',
            markitdown_enabled: true,
            markitdown_expose_model: false,
            markitdown_max_file_size_mb: 25,
            markitdown_max_files_per_request: 5,
            markitdown_pdf_processing_engine: 'markitdown',
            macos_say_enabled: false,
            web_search_provider: 'ddgs',
            web_search_brave_api_key: '',
            web_search_searxng_url: '',
            web_search_ddgs_backends: 'duckduckgo,bing',
            web_search_max_results: 3,
            web_search_content_mode: 'snippet',
            web_search_content_truncate: true,
            web_search_content_max_chars: 20000,
            splash_path: null,
            splash_kv_format: 'int8',
            splash_activations: 'bf16',
            splash_max_memory_gb: null,
            splash_ssd_cache_gb: null,
            splash_sparse_kv_memory_gb: null,
            splash_ane_prefill: true,
            splash_max_concurrent_requests: null,
            transformers_engine_enabled: false,
            latest_transformers_enabled: false,
        },
        external_engines: {
            splash: { available: false, path: null, auto_detected: null, version: null, label: null, reason: '', install_hint: '', models: [] },
            transformers: {
                torch_version: null,
                restart_required: false,
                runtime: { state: 'not_installed', version: '', download_bytes: 0, downloaded_bytes: 0, size_bytes: null, error: '', active: false },
                latest: { state: 'not_installed', version: null, packages: [], size_bytes: null, download_bytes: 0, downloaded_bytes: 0, error: '', bundled_version: null, active_version: null, failure: '', restart_required: false },
            },
        },
        ui: { language: 'en', dashboard_layout: null },
        idle_timeout: { idle_timeout_seconds: null },
        system: {
            total_memory_bytes: 64 * 1024 ** 3,
            total_memory: '64 GB',
            auto_model_memory: '48 GB',
            usable_memory_bytes: 48 * 1024 ** 3,
            usable_memory_formatted: '48 GB',
            memory_ceiling_bytes: 48 * 1024 ** 3,
            memory_binding_limit: 'static',
            ssd_total_bytes: 1000 * 1024 ** 3,
            ssd_total: '1 TB',
        },
    };

    const listeners = {};
    const dispatched = [];
    const toasts = [];
    const confirms = [];
    const requests = [];
    let confirmResult = true;

    const win = {
        t: (key) => enJson[key] || key,
        location: { href: 'http://127.0.0.1:8000/admin/dashboard?tab=settings&settingsTab=global', search: '?tab=settings&settingsTab=global', hash: '', reload() {} },
        history: { replaceState() {} },
        addEventListener: (event, fn) => {
            listeners[event] = listeners[event] || [];
            listeners[event].push(fn);
        },
        dispatchEvent: (evt) => {
            dispatched.push(evt.type);
        },
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        omlxConfirm: async (opts) => {
            confirms.push(opts);
            return typeof confirmResult === 'function' ? confirmResult(opts) : confirmResult;
        },
        omlxToast: (type, message, opts) => {
            toasts.push({ type, message, opts });
        },
    };

    const defaultFetch = async (url, reqOpts = {}) => {
        const method = reqOpts.method || 'GET';
        const body = reqOpts.body ? JSON.parse(reqOpts.body) : null;
        requests.push({ url, method, body });
        if (options.fetchHandler) {
            return options.fetchHandler(url, reqOpts, serverPayload);
        }
        if (url === '/admin/api/global-settings/defaults') {
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(serverPayload)) };
        }
        if (url === '/admin/api/global-settings' && method === 'GET') {
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(serverPayload)) };
        }
        if (url === '/admin/api/global-settings' && method === 'POST') {
            return { ok: true, status: 200, json: async () => ({ success: true, message: 'Saved' }) };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    };

    class FakeCustomEvent {
        constructor(type, init = {}) {
            this.type = type;
            this.detail = init.detail;
        }
    }

    const create = vm.runInNewContext(dashboardSource + '\n dashboard;', {
        URL,
        URLSearchParams,
        CustomEvent: FakeCustomEvent,
        console: { error() {}, warn() {}, log() {} },
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        window: win,
        navigator: { language: 'en' },
        document: {
            documentElement: { setAttribute() {}, classList: { toggle() {} } },
            addEventListener() {},
            visibilityState: 'visible',
            hidden: false,
        },
        setTimeout: () => 0,
        clearTimeout: () => {},
        fetch: defaultFetch,
    });

    const state = create();
    state.loadStats = async () => {};
    state.loadModels = async () => { state._loadModelsCalls = (state._loadModelsCalls || 0) + 1; };
    state.mainTab = 'settings';
    state.activeTab = 'global';
    return {
        state,
        win,
        listeners,
        dispatched,
        toasts,
        confirms,
        requests,
        serverPayload,
        setConfirmResult(val) { confirmResult = val; },
    };
}

async function initDashboardFixture(options = {}) {
    const fixture = createDashboardFixture(options);
    const { state, win } = fixture;
    win.omlxCommon = { applyTheme() {}, checkForUpdate() {}, startUpdateCheckTimer() {} };
    state.$watch = () => {};
    state.$nextTick = (fn) => fn?.();
    await state.init();
    return fixture;
}

test('globalSettingsDirty tracks form-managed fields, section IDs, and excludes instant-save/read-only keys', async () => {
    const { state } = createDashboardFixture();
    await state.loadGlobalSettings();

    assert.equal(state.globalSettingsDirty, false);
    assert.equal(state.globalSettingsChangedCount, 0);
    assert.deepEqual(Array.from(state.globalSettingsDirtySections), []);

    // Excluded keys must not mark Global Settings dirty.
    state.globalSettings.ui.language = 'ko';
    state.globalSettings.auth.sub_keys.push({ key: 'omlx-sub-1', name: 'CI' });
    state.globalSettings.system.total_memory_bytes = 128 * 1024 ** 3;
    state.globalSettings.integrations.macos_say_enabled = true;
    state.globalSettings.claude_code.mode = 'local';
    state.globalSettings.external_engines.splash.available = true;
    assert.equal(state.globalSettingsDirty, false);
    assert.equal(state.globalSettingsChangedCount, 0);
    assert.deepEqual(Array.from(state.globalSettingsDirtySections), []);

    // Editing form-managed fields marks the exact sections dirty and counts changes.
    state.globalSettings.server.port = 8080;
    state.globalSettings.cache.enabled = false;
    assert.equal(state.globalSettingsDirty, true);
    assert.equal(state.globalSettingsChangedCount, 2);
    assert.deepEqual(Array.from(state.globalSettingsDirtySections), ['settings-server', 'settings-cache']);
    assert.equal(state.isSettingsSectionDirty('settings-server'), true);
    assert.equal(state.isSettingsSectionDirty('settings-cache'), true);
    assert.equal(state.isSettingsSectionDirty('settings-tls'), false);
    assert.equal(state.globalSettingsDirtySummary, '2 unsaved changes in Server, Cache');

    // Reverting back to snapshot clears dirty state automatically.
    state.globalSettings.server.port = 8000;
    state.globalSettings.cache.enabled = true;
    assert.equal(state.globalSettingsDirty, false);
    assert.equal(state.globalSettingsChangedCount, 0);
});

test('discardGlobalSettings restores all fields, arrays, sliders, and idleTimeoutValue', async () => {
    const { state, dispatched } = createDashboardFixture();
    await state.loadGlobalSettings();

    const initialCachePercent = state.cachePercent;
    const initialHotCachePercent = state.hotCachePercent;
    const initialIdleTimeout = state.idleTimeoutValue;

    state.globalSettings.server.port = 9100;
    state.globalSettings.model.model_dirs.push('/tmp/extra');
    state.globalSettings.cache.ssd_cache_max_size = '50GB';
    state.cachePercent = 5;
    state.globalSettings.cache.hot_cache_max_size = '8GB';
    state.hotCachePercent = 13;
    state.globalSettings.idle_timeout.idle_timeout_seconds = 1800;
    state.idleTimeoutValue = '1800';
    state.saveError = 'Validation error';

    assert.equal(state.globalSettingsDirty, true);
    assert.ok(state.globalSettingsChangedCount >= 5);

    state.discardGlobalSettings();

    assert.equal(state.globalSettingsDirty, false);
    assert.equal(state.globalSettings.server.port, 8000);
    assert.deepEqual(Array.from(state.globalSettings.model.model_dirs), ['/tmp/models']);
    assert.equal(state.globalSettings.cache.ssd_cache_max_size, 'auto');
    assert.equal(state.globalSettings.cache.hot_cache_max_size, '0');
    assert.equal(state.globalSettings.idle_timeout.idle_timeout_seconds, null);
    assert.equal(state.cachePercent, initialCachePercent);
    assert.equal(state.hotCachePercent, initialHotCachePercent);
    assert.equal(state.idleTimeoutValue, initialIdleTimeout);
    assert.equal(state.saveError, '');
    assert.ok(dispatched.includes('global-settings-discarded'));
});

test('resetGlobalSettingsDefaults marks form dirty and Discard restores saved values', async () => {
    const { state } = createDashboardFixture();
    await state.loadGlobalSettings();

    state.globalSettings.server.port = 9090;
    state.snapshotGlobalSettings();
    assert.equal(state.globalSettingsDirty, false);

    await state.resetGlobalSettingsDefaults();
    assert.equal(state.globalDefaultsPending, true);
    assert.equal(state.globalSettings.server.port, 8000);
    assert.equal(state.globalSettingsDirty, true);

    state.discardGlobalSettings();
    assert.equal(state.globalDefaultsPending, false);
    assert.equal(state.globalSettings.server.port, 9090);
    assert.equal(state.globalSettingsDirty, false);
});

test('setMainTab and setSettingsTab prompt with omlxConfirm when dirty and respect cancel/confirm', async () => {
    const { state, confirms, setConfirmResult } = createDashboardFixture();
    await state.loadGlobalSettings();

    // Clean state switches immediately without prompting.
    await state.setSettingsTab('integrations');
    assert.equal(state.activeTab, 'integrations');
    assert.equal(confirms.length, 0);

    await state.setSettingsTab('global');
    state.globalSettings.server.port = 8123;
    assert.equal(state.globalSettingsDirty, true);

    // Cancel keeps user on Global Settings with edits intact.
    setConfirmResult(false);
    await state.setMainTab('status');
    assert.equal(confirms.length, 1);
    assert.equal(state.mainTab, 'settings');
    assert.equal(state.activeTab, 'global');
    assert.equal(state.globalSettings.server.port, 8123);

    await state.setSettingsTab('integrations');
    assert.equal(confirms.length, 2);
    assert.equal(state.activeTab, 'global');
    assert.equal(state.globalSettings.server.port, 8123);

    // Confirm discards edits and switches sub-tab.
    setConfirmResult(true);
    await state.setSettingsTab('integrations');
    assert.equal(confirms.length, 3);
    assert.equal(state.activeTab, 'integrations');
    assert.equal(state.globalSettings.server.port, 8000);
    assert.equal(state.globalSettingsDirty, false);

    // Confirm on legacy models settings tab redirect discards edits and switches to Models -> Manager.
    await state.setSettingsTab('global');
    state.globalSettings.server.port = 8456;
    await state.setSettingsTab('models');
    assert.equal(confirms.length, 4);
    assert.equal(state.mainTab, 'models');
    assert.equal(state.modelsTab, 'manager');
    assert.equal(state.globalSettings.server.port, 8000);
    assert.equal(state.globalSettingsDirty, false);

    // Confirm on main tab switch discards edits and switches main tab.
    await state.setSettingsTab('global');
    state.globalSettings.server.port = 8999;
    await state.setMainTab('logs');
    assert.equal(confirms.length, 5);
    assert.equal(state.mainTab, 'logs');
    assert.equal(state.globalSettings.server.port, 8000);
    assert.equal(state.globalSettingsDirty, false);
});

test('beforeunload listener prompts only when Global Settings has unsaved edits', async () => {
    const { state, listeners } = await initDashboardFixture();
    await state.loadGlobalSettings();

    const [handler] = listeners.beforeunload || [];
    assert.equal(typeof handler, 'function');

    let prevented = false;
    const cleanEvent = {
        preventDefault() { prevented = true; },
        returnValue: undefined,
    };
    handler(cleanEvent);
    assert.equal(prevented, false);
    assert.equal(cleanEvent.returnValue, undefined);

    state.globalSettings.server.port = 8765;
    const dirtyEvent = {
        preventDefault() { prevented = true; },
        returnValue: undefined,
    };
    handler(dirtyEvent);
    assert.equal(prevented, true);
    assert.equal(dirtyEvent.returnValue, '');
});

test('popstate prompts before leaving dirty Global Settings edits', async () => {
    const { state, win, listeners, confirms, setConfirmResult } = await initDashboardFixture();
    await state.loadGlobalSettings();
    state.globalSettings.server.port = 8123;

    win.location.search = '?tab=status';
    win.location.hash = '';
    const [handler] = listeners.popstate || [];
    assert.equal(typeof handler, 'function');

    // Cancel keeps the settings tab and the edits.
    setConfirmResult(false);
    await handler();
    assert.equal(confirms.length, 1);
    assert.equal(state.mainTab, 'settings');
    assert.equal(state.activeTab, 'global');
    assert.equal(state.globalSettings.server.port, 8123);

    // Confirm discards the edits and follows the URL.
    setConfirmResult(true);
    await handler();
    assert.equal(confirms.length, 2);
    assert.equal(state.mainTab, 'status');
    assert.equal(state.globalSettings.server.port, 8000);
    assert.equal(state.globalSettingsDirty, false);
});

test('updateIntegrationSetting rolls back state and DOM target and shows error toast on 500 or network error', async () => {
    let failMode = 'http500';
    const { state, toasts } = createDashboardFixture({
        fetchHandler: async (url, reqOpts, payload) => {
            if (reqOpts.method === 'POST') {
                if (failMode === 'http500') {
                    return { ok: false, status: 500, json: async () => ({ detail: 'Disk full' }) };
                }
                if (failMode === 'network') {
                    throw new Error('Network offline');
                }
                return { ok: true, status: 200, json: async () => ({ success: true }) };
            }
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(payload)) };
        },
    });
    await state.loadGlobalSettings();

    // 500 failure on select rolls back value and targetEl.value + toasts error.
    const selectEl = { value: 'brave' };
    const ok1 = await state.updateIntegrationSetting('web_search_provider', 'brave', { targetEl: selectEl });
    assert.equal(ok1, false);
    assert.equal(state.globalSettings.integrations.web_search_provider, 'ddgs');
    assert.equal(selectEl.value, 'ddgs');
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].type, 'error');
    assert.equal(toasts[0].message, 'Disk full');

    // Network error on toggle rolls back boolean and toasts error.
    failMode = 'network';
    const ok2 = await state.updateIntegrationSetting('macos_say_enabled', true);
    assert.equal(ok2, false);
    assert.equal(state.globalSettings.integrations.macos_say_enabled, false);
    assert.equal(toasts.length, 2);
    assert.match(toasts[1].message, /Network offline/);

    // toggleDdgsBackend rolls back on error and toasts.
    const ok3 = await state.toggleDdgsBackend('google');
    assert.equal(ok3, false);
    assert.equal(state.globalSettings.integrations.web_search_ddgs_backends, 'duckduckgo,bing');
    assert.equal(toasts.length, 3);

    // Success persists and reloads models when requested.
    failMode = 'ok';
    const ok4 = await state.updateIntegrationSetting('markitdown_enabled', false, { reloadModels: true });
    assert.equal(ok4, true);
    assert.equal(state.globalSettings.integrations.markitdown_enabled, false);
    assert.equal(state._loadModelsCalls, 1);
});

test('out-of-order integration auto-save responses do not overwrite newer edits', async () => {
    const resolvers = [];
    const { state, toasts } = createDashboardFixture({
        fetchHandler: async (url, reqOpts, payload) => {
            if (reqOpts.method === 'POST') {
                return new Promise((resolve) => {
                    resolvers.push(resolve);
                });
            }
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(payload)) };
        },
    });
    await state.loadGlobalSettings();

    const p1 = state.updateIntegrationSetting('web_search_provider', 'brave');
    const p2 = state.updateIntegrationSetting('web_search_provider', 'searxng');
    assert.equal(resolvers.length, 2);

    // Resolve newer request first (success).
    resolvers[1]({ ok: true, status: 200, json: async () => ({ success: true }) });
    const ok2 = await p2;
    assert.equal(ok2, true);
    assert.equal(state.globalSettings.integrations.web_search_provider, 'searxng');

    // Now resolve older request with 500 error: must NOT clobber newer 'searxng' state or toast.
    resolvers[0]({ ok: false, status: 500, json: async () => ({ detail: 'Stale error' }) });
    const ok1 = await p1;
    assert.equal(ok1, false);
    assert.equal(state.globalSettings.integrations.web_search_provider, 'searxng');
    assert.equal(toasts.length, 0);
});

test('saveSplashSize and applySplashPath keep inline error banners without duplicate toasts', async () => {
    const { state, toasts } = createDashboardFixture({
        fetchHandler: async (url, reqOpts, payload) => {
            if (reqOpts.method === 'POST') {
                return { ok: false, status: 500, json: async () => ({ detail: 'Splash rejected' }) };
            }
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(payload)) };
        },
    });
    await state.loadGlobalSettings();

    const sizeInput = { value: '16' };
    await state.saveSplashSize('splash_max_memory_gb', sizeInput, 1);
    assert.equal(state.globalSettings.integrations.splash_max_memory_gb, null);
    assert.equal(sizeInput.value, '');
    assert.equal(state.splashOptionsError, 'Splash rejected');
    assert.equal(toasts.length, 0);

    await state.applySplashPath('/bad/path/splash');
    assert.equal(state.globalSettings.integrations.splash_path, null);
    assert.equal(state.splashPath.error, 'Splash rejected');
    assert.equal(toasts.length, 0);
});

test('templates wire sticky save bar, rail dots, Idle Timeout batching, and transactional integration helpers', () => {
    // Idle Timeout no longer calls saveGlobalSettings().
    const idleBlock = settingsTemplate.slice(
        settingsTemplate.indexOf('<!-- Idle Timeout -->'),
        settingsTemplate.indexOf('<!-- Cache Section -->')
    );
    assert.doesNotMatch(idleBlock, /saveGlobalSettings\(/);

    // Sticky bar and rail dirty indicators exist.
    assert.match(settingsTemplate, /class="settings-sticky-bar"/);
    assert.match(settingsTemplate, /x-show="globalSettingsDirty \|\| saveError"/);
    assert.match(settingsTemplate, /@click="discardGlobalSettings\(\)"/);
    assert.match(settingsTemplate, /class="settings-rail__dot"/);
    assert.match(settingsTemplate, /isSettingsSectionDirty\(/);

    // Zero direct saveIntegrationSettings() calls remain in templates.
    assert.doesNotMatch(settingsTemplate, /saveIntegrationSettings\(/);
    assert.doesNotMatch(applicationsTemplate, /saveIntegrationSettings\(/);

    // All 17 _settings.html integration controls route through updateIntegrationSetting.
    const matches = settingsTemplate.match(/updateIntegrationSetting\(/g) || [];
    assert.equal(matches.length, 17);

    // Sticky bar switches Save button label to Retry Save when saveError is set.
    assert.match(
        settingsTemplate,
        /saveError \? window\.t\('settings\.save\.retry'\) : window\.t\('settings\.save\.button'\)/,
    );
    assert.equal(enJson['settings.save.retry'], 'Retry Save');
});

test('saveGlobalSettings preserves edits and dirty state on HTTP 400, HTTP 500, and network errors without reloading', async () => {
    let mode = 'http400';
    const { state, requests } = createDashboardFixture({
        fetchHandler: async (url, reqOpts, payload) => {
            if (url === '/admin/api/global-settings' && reqOpts.method === 'POST') {
                if (mode === 'http400') {
                    return {
                        ok: false,
                        status: 400,
                        json: async () => ({ detail: 'Invalid MCP config: file not found' }),
                    };
                }
                if (mode === 'http500') {
                    return {
                        ok: false,
                        status: 500,
                        json: async () => ({ detail: 'Disk write failed' }),
                    };
                }
                if (mode === 'network') {
                    throw new Error('Network offline');
                }
                return {
                    ok: true,
                    status: 200,
                    json: async () => ({ success: true, message: 'Saved' }),
                };
            }
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(payload)) };
        },
    });
    await state.loadGlobalSettings();
    const initialGets = requests.filter(
        (r) => r.url === '/admin/api/global-settings' && r.method === 'GET',
    ).length;
    assert.equal(initialGets, 1);

    // Edit Server, Cache, and MCP sections.
    state.globalSettings.server.port = 8080;
    state.globalSettings.cache.ssd_cache_max_size = '50GB';
    state.globalSettings.mcp.config_path = '/bad/mcp.json';
    const snapshotBefore = JSON.parse(JSON.stringify(state.globalSettingsSnapshot));

    // HTTP 400 preserves all edits, snapshot, and dirty state without re-fetching GET.
    await state.saveGlobalSettings();
    assert.equal(state.saveError, 'Invalid MCP config: file not found');
    assert.equal(state.globalSettings.server.port, 8080);
    assert.equal(state.globalSettings.cache.ssd_cache_max_size, '50GB');
    assert.equal(state.globalSettings.mcp.config_path, '/bad/mcp.json');
    assert.equal(state.globalSettingsDirty, true);
    assert.deepEqual(JSON.parse(JSON.stringify(state.globalSettingsSnapshot)), snapshotBefore);
    assert.equal(
        requests.filter((r) => r.url === '/admin/api/global-settings' && r.method === 'GET').length,
        1,
    );

    // HTTP 500 preserves all edits and dirty state without re-fetching GET.
    mode = 'http500';
    await state.saveGlobalSettings();
    assert.equal(state.saveError, 'Disk write failed');
    assert.equal(state.globalSettings.server.port, 8080);
    assert.equal(state.globalSettings.cache.ssd_cache_max_size, '50GB');
    assert.equal(state.globalSettings.mcp.config_path, '/bad/mcp.json');
    assert.equal(state.globalSettingsDirty, true);
    assert.equal(
        requests.filter((r) => r.url === '/admin/api/global-settings' && r.method === 'GET').length,
        1,
    );

    // Network error preserves all edits and dirty state without re-fetching GET.
    mode = 'network';
    await state.saveGlobalSettings();
    assert.equal(state.saveError, enJson['js.error.save_settings_failed']);
    assert.equal(state.globalSettings.server.port, 8080);
    assert.equal(state.globalSettings.cache.ssd_cache_max_size, '50GB');
    assert.equal(state.globalSettings.mcp.config_path, '/bad/mcp.json');
    assert.equal(state.globalSettingsDirty, true);
    assert.equal(
        requests.filter((r) => r.url === '/admin/api/global-settings' && r.method === 'GET').length,
        1,
    );
});

test('Retry Save clears stale saveError and persists preserved edits after fixing rejected field', async () => {
    let attempt = 0;
    const postedPayloads = [];
    const { state, serverPayload } = createDashboardFixture({
        fetchHandler: async (url, reqOpts, payload) => {
            if (url === '/admin/api/global-settings' && reqOpts.method === 'POST') {
                const body = JSON.parse(reqOpts.body);
                postedPayloads.push(body);
                attempt += 1;
                if (attempt === 1) {
                    return {
                        ok: false,
                        status: 400,
                        json: async () => ({ detail: 'Invalid MCP config' }),
                    };
                }
                payload.server.port = body.port;
                payload.cache.ssd_cache_max_size = body.ssd_cache_max_size;
                payload.mcp.config_path = body.mcp_config;
                return {
                    ok: true,
                    status: 200,
                    json: async () => ({ success: true, message: 'Saved' }),
                };
            }
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(payload)) };
        },
    });
    await state.loadGlobalSettings();

    state.globalSettings.server.port = 8090;
    state.globalSettings.cache.ssd_cache_max_size = '40GB';
    state.globalSettings.mcp.config_path = '/bad/mcp.json';

    // First attempt fails with 400.
    await state.saveGlobalSettings();
    assert.equal(state.saveError, 'Invalid MCP config');
    assert.equal(state.globalSettingsDirty, true);

    // Fix only the MCP path and retry save; Server and Cache edits are still included.
    state.globalSettings.mcp.config_path = '/good/mcp.json';
    await state.saveGlobalSettings();
    assert.equal(state.saveError, '');
    assert.equal(state.saveSuccess, true);
    assert.equal(state.globalSettingsDirty, false);
    assert.equal(postedPayloads.length, 2);
    assert.equal(postedPayloads[1].port, 8090);
    assert.equal(postedPayloads[1].ssd_cache_max_size, '40GB');
    assert.equal(postedPayloads[1].mcp_config, '/good/mcp.json');
    assert.equal(serverPayload.server.port, 8090);
});

test('Discard after save error restores saved snapshot, clears saveError, and hides sticky bar', async () => {
    const { state } = createDashboardFixture({
        fetchHandler: async (url, reqOpts, payload) => {
            if (url === '/admin/api/global-settings' && reqOpts.method === 'POST') {
                return {
                    ok: false,
                    status: 400,
                    json: async () => ({ detail: 'Invalid MCP config' }),
                };
            }
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(payload)) };
        },
    });
    await state.loadGlobalSettings();

    state.globalSettings.server.port = 8123;
    state.globalSettings.mcp.config_path = '/bad/mcp.json';
    await state.saveGlobalSettings();
    assert.equal(state.saveError, 'Invalid MCP config');
    assert.equal(state.globalSettingsDirty, true);

    state.discardGlobalSettings();
    assert.equal(state.saveError, '');
    assert.equal(state.globalSettingsDirty, false);
    assert.equal(state.globalSettings.server.port, 8000);
    assert.equal(state.globalSettings.mcp.config_path, '');
});

test('createSubKey and deleteSubKey update sub_keys inline without wiping unsaved edits in other sections', async () => {
    const { state, requests, toasts } = createDashboardFixture({
        fetchHandler: async (url, reqOpts, payload) => {
            if (url === '/admin/api/sub-keys' && reqOpts.method === 'POST') {
                const body = JSON.parse(reqOpts.body);
                return {
                    ok: true,
                    status: 200,
                    json: async () => ({
                        success: true,
                        sub_key: {
                            key: body.key,
                            name: body.name || '',
                            created_at: '2027-01-01T00:00:00Z',
                        },
                    }),
                };
            }
            if (url === '/admin/api/sub-keys' && reqOpts.method === 'DELETE') {
                return { ok: true, status: 200, json: async () => ({ success: true }) };
            }
            return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(payload)) };
        },
    });
    await state.loadGlobalSettings();
    assert.equal(
        requests.filter((r) => r.url === '/admin/api/global-settings' && r.method === 'GET').length,
        1,
    );

    // Edit Server and Cache before managing sub-keys.
    state.globalSettings.server.port = 8888;
    state.globalSettings.cache.enabled = false;
    assert.equal(state.globalSettingsDirty, true);
    assert.equal(state.globalSettingsChangedCount, 2);
    assert.deepEqual(Array.from(state.globalSettingsDirtySections), [
        'settings-server',
        'settings-cache',
    ]);

    // Create a sub-key inline.
    state.newSubKeyValue = 'omlx-cirunner1234';
    state.newSubKeyName = 'CI Runner';
    state.showNewSubKeyForm = true;
    await state.createSubKey();

    assert.equal(state.globalSettings.auth.sub_keys.length, 1);
    assert.equal(state.globalSettings.auth.sub_keys[0].key, 'omlx-cirunner1234');
    assert.equal(state.globalSettings.auth.sub_keys[0].name, 'CI Runner');
    assert.equal(state.newSubKeyValue, '');
    assert.equal(state.newSubKeyName, '');
    assert.equal(state.showNewSubKeyForm, false);
    // Unsaved edits in Server and Cache remain intact and no GET reload occurred.
    assert.equal(state.globalSettings.server.port, 8888);
    assert.equal(state.globalSettings.cache.enabled, false);
    assert.equal(state.globalSettingsDirty, true);
    assert.equal(state.globalSettingsChangedCount, 2);
    assert.deepEqual(Array.from(state.globalSettingsDirtySections), [
        'settings-server',
        'settings-cache',
    ]);
    assert.equal(
        requests.filter((r) => r.url === '/admin/api/global-settings' && r.method === 'GET').length,
        1,
    );

    // Create a second sub-key, then delete only the first one.
    state.newSubKeyValue = 'omlx-keepkey5678';
    state.newSubKeyName = 'Keep Me';
    await state.createSubKey();
    assert.equal(state.globalSettings.auth.sub_keys.length, 2);

    state.showSubKeys['omlx-cirunner1234'] = true;
    await state.deleteSubKey('omlx-cirunner1234');

    assert.equal(state.globalSettings.auth.sub_keys.length, 1);
    assert.equal(state.globalSettings.auth.sub_keys[0].key, 'omlx-keepkey5678');
    assert.equal(Object.hasOwn(state.showSubKeys, 'omlx-cirunner1234'), false);
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].type, 'success');
    // Unsaved edits in Server and Cache still remain intact and no GET reload occurred.
    assert.equal(state.globalSettings.server.port, 8888);
    assert.equal(state.globalSettings.cache.enabled, false);
    assert.equal(state.globalSettingsDirty, true);
    assert.equal(state.globalSettingsChangedCount, 2);
    assert.deepEqual(Array.from(state.globalSettingsDirtySections), [
        'settings-server',
        'settings-cache',
    ]);
    assert.equal(
        requests.filter((r) => r.url === '/admin/api/global-settings' && r.method === 'GET').length,
        1,
    );
});
