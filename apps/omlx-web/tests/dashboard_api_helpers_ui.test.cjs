// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/dashboard_api_helpers_ui.test.cjs
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { test } = require('node:test');

const WEB_DIR = path.join(__dirname, '..', 'omlx_web');
const dashboardSource = fs.readFileSync(path.join(WEB_DIR, 'static/js/dashboard.js'), 'utf8');
const commonSource = fs.readFileSync(path.join(WEB_DIR, 'static/js/common.js'), 'utf8');
const customTheme = require(path.join(WEB_DIR, 'static/js/custom_theme.js'));

function makeHeaders(map = {}) {
    const lower = Object.fromEntries(
        Object.entries(map).map(([k, v]) => [k.toLowerCase(), v]),
    );
    return {
        get(name) {
            return lower[String(name).toLowerCase()] ?? null;
        },
    };
}

function createFixture({
    fetchImpl,
    loadCommon = false,
    isSecureContext = true,
    clipboardWriteText = null,
    elementsById = {},
} = {}) {
    const toasts = [];
    const announces = [];
    const confirms = [];
    const downloadedBlobs = [];
    const execCommands = [];
    const timers = [];

    const win = {
        t: (key) => key,
        isSecureContext,
        location: { href: '/admin/dashboard', reload() {} },
        omlxToast: (type, message, opts = {}) => toasts.push({ type, message, opts }),
        omlxAnnounce: (msg, politeness) => announces.push({ msg, politeness }),
        omlxConfirm: async (opts) => {
            confirms.push(opts);
            return true;
        },
        OmlxCustomTheme: customTheme,
    };

    const doc = {
        body: {
            children: [],
            appendChild(el) { this.children.push(el); },
            removeChild(el) {
                const idx = this.children.indexOf(el);
                if (idx >= 0) this.children.splice(idx, 1);
            },
        },
        createElement(tag) {
            return {
                tagName: tag.toUpperCase(),
                value: '',
                href: '',
                download: '',
                style: {},
                clicked: false,
                select() { this.selected = true; },
                click() {
                    this.clicked = true;
                    downloadedBlobs.push({ href: this.href, download: this.download });
                },
                remove() { this.removed = true; },
            };
        },
        getElementById(id) {
            return elementsById[id] || null;
        },
        execCommand(cmd) {
            execCommands.push(cmd);
            return true;
        },
    };

    const nav = {
        language: 'en',
        ...(clipboardWriteText ? { clipboard: { writeText: clipboardWriteText } } : {}),
    };

    let blobCounter = 0;
    const FakeURL = class extends URL {};
    FakeURL.createObjectURL = (blob) => {
        blobCounter += 1;
        return `blob:test-${blobCounter}:${blob?.size ?? 0}`;
    };
    FakeURL.revokeObjectURL = () => {};

    const sandbox = {
        URL: FakeURL,
        URLSearchParams,
        console: { error() {}, warn() {}, debug() {}, log() {} },
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        THEME_STORAGE_KEY: 'theme',
        ENHANCED_READABILITY_KEY: 'readability',
        window: win,
        navigator: nav,
        document: doc,
        setTimeout: (fn, ms) => {
            timers.push({ fn, ms });
            return timers.length;
        },
        clearTimeout: () => {},
        fetch: fetchImpl || (async () => ({ ok: true, status: 200, headers: makeHeaders(), json: async () => ({}) })),
    };

    if (loadCommon) {
        vm.runInNewContext(commonSource, sandbox);
    }
    const create = vm.runInNewContext(dashboardSource + '\n dashboard;', sandbox);
    const state = create();
    state.$nextTick = (cb) => { if (cb) cb(); };
    return {
        state,
        win,
        doc,
        toasts,
        announces,
        confirms,
        downloadedBlobs,
        execCommands,
        timers,
    };
}

test('_apiJson handles 401 redirect, structured formatApiError, non-JSON error bodies, headers, and 304 without calling json()', async () => {
    const calls = [];
    const { state, win } = createFixture({
        fetchImpl: async (url, init) => {
            calls.push({ url, init });
            if (url === '/401') return { ok: false, status: 401, headers: makeHeaders(), json: async () => ({}) };
            if (url === '/422') {
                return {
                    ok: false,
                    status: 422,
                    headers: makeHeaders(),
                    json: async () => ({
                        detail: [{ loc: ['body', 'port'], msg: 'Value error, invalid port' }],
                    }),
                };
            }
            if (url === '/502') {
                return {
                    ok: false,
                    status: 502,
                    headers: makeHeaders(),
                    json: async () => { throw new SyntaxError('Unexpected token <'); },
                };
            }
            if (url === '/304') {
                return {
                    ok: false,
                    status: 304,
                    headers: makeHeaders({ ETag: '"v2"' }),
                    json: async () => { throw new Error('json() must not be called on 304'); },
                };
            }
            return { ok: true, status: 200, headers: makeHeaders({ ETag: '"v1"' }), json: async () => ({ ok: true }) };
        },
    });

    const r401 = await state._apiJson('/401');
    assert.equal(r401.redirected, true);
    assert.equal(r401.status, 401);
    assert.equal(win.location.href, '/admin');

    const r422 = await state._apiJson('/422', { fallbackErrorKey: 'fallback.key' });
    assert.equal(r422.ok, false);
    assert.equal(r422.errorMessage, 'port: invalid port');

    const r502 = await state._apiJson('/502', { fallbackErrorKey: 'fallback.key' });
    assert.equal(r502.ok, false);
    assert.equal(r502.errorMessage, 'fallback.key');

    const r304 = await state._apiJson('/304', {
        headers: { 'If-None-Match': '"v1"' },
        ignoreStatuses: [304],
    });
    assert.equal(r304.status, 304);
    assert.equal(r304.headers.get('ETag'), '"v2"');
    assert.equal(calls[3].init.headers['If-None-Match'], '"v1"');

    const r200 = await state._apiJson('/200');
    assert.equal(r200.ok, true);
    assert.equal(calls[4].init, undefined);
});

test('reloadMcp, reconnectMcpServer, and refreshMcpTools delegate to _mcpAction with busy flags, toast, and 401 handling', async () => {
    const requests = [];
    let mode = 'ok';
    const { state, win, toasts } = createFixture({
        fetchImpl: async (url, init) => {
            requests.push({ url, method: init?.method, body: init?.body ? JSON.parse(init.body) : null });
            if (mode === '401') return { ok: false, status: 401, json: async () => ({}) };
            if (mode === '422') {
                return {
                    ok: false,
                    status: 422,
                    json: async () => ({ detail: [{ loc: ['body', 'server'], msg: 'unknown server' }] }),
                };
            }
            if (mode === 'net') throw new Error('offline');
            return {
                ok: true,
                status: 200,
                json: async () => ({ connected_count: 1, servers: [{ name: 's1' }], tools: null, last_error: '' }),
            };
        },
    });

    await state.reloadMcp();
    assert.equal(state.mcpReloading, false);
    assert.deepEqual(JSON.parse(JSON.stringify(state.mcpStatus.servers)), [{ name: 's1' }]);
    assert.deepEqual(JSON.parse(JSON.stringify(state.mcpStatus.tools)), []);
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].type, 'success');
    assert.equal(toasts[0].message, 'settings.mcp.reload_success');

    mode = '422';
    await state.reconnectMcpServer('s1');
    assert.equal(state.mcpReconnecting.s1, undefined);
    assert.equal(state.mcpError, 'server: unknown server');

    mode = 'net';
    await state.refreshMcpTools();
    assert.equal(state.mcpRefreshingTools, false);
    assert.equal(state.mcpError, 'settings.mcp.refresh_tools_failed');

    mode = '401';
    await state.reloadMcp();
    assert.equal(win.location.href, '/admin');
    assert.deepEqual(
        requests.map((r) => [r.url, r.method]),
        [
            ['/admin/api/mcp/reload', 'POST'],
            ['/admin/api/mcp/reconnect', 'POST'],
            ['/admin/api/mcp/refresh-tools', 'POST'],
            ['/admin/api/mcp/reload', 'POST'],
        ],
    );
});

test('downloadLog and exportDiagnostics share _downloadAdminBlob for download, 401 redirect, structured error, and busy flags', async () => {
    let mode = 'ok';
    const urls = [];
    const { state, win, downloadedBlobs } = createFixture({
        loadCommon: true,
        fetchImpl: async (url) => {
            urls.push(url);
            if (mode === '401') return { ok: false, status: 401, json: async () => ({}) };
            if (mode === 'err') {
                return {
                    ok: false,
                    status: 422,
                    json: async () => ({ detail: [{ loc: ['query', 'file'], msg: 'invalid file' }] }),
                };
            }
            if (mode === 'net') throw new Error('disk offline');
            return {
                ok: true,
                status: 200,
                headers: makeHeaders(url.includes('logs/download')
                    ? { 'Content-Disposition': 'attachment; filename="custom.log"' }
                    : {}),
                blob: async () => ({ size: 42 }),
            };
        },
    });

    state.logFile = 'access.log';
    await state.downloadLog();
    assert.equal(state.logDownloading, false);
    assert.equal(state.logActionError, '');
    assert.equal(state.logError, '');
    assert.equal(urls[0], '/admin/api/logs/download?redact=true&file=access.log');
    assert.equal(downloadedBlobs[0].download, 'custom.log');

    await state.exportDiagnostics();
    assert.equal(state.logExporting, false);
    assert.equal(urls[1], '/admin/api/diagnostics/bundle');
    assert.equal(downloadedBlobs[1].download, 'omlx-diagnostics.zip');

    mode = 'err';
    await state.downloadLog();
    assert.equal(state.logDownloading, false);
    assert.equal(state.logActionError, 'file: invalid file');
    assert.equal(state.logError, '');

    mode = 'net';
    await state.exportDiagnostics();
    assert.equal(state.logExporting, false);
    assert.equal(state.logActionError, 'js.error.export_diagnostics_failed');
    assert.equal(state.logError, '');

    mode = '401';
    await state.exportDiagnostics();
    assert.equal(win.location.href, '/admin');
});

test('copyCustomThemeJson routes through window.omlxCommon.copyText for both secure clipboard and plain-HTTP fallback', async () => {
    const written = [];
    const secure = createFixture({
        loadCommon: true,
        isSecureContext: true,
        clipboardWriteText: async (text) => { written.push(text); },
    });
    const stock = (color) => Object.fromEntries(customTheme.TOKENS.map((t) => [t, color]));
    secure.state.customThemeDefaults = { light: stock('#eeeeee'), dark: stock('#111111') };
    secure.state.fillCustomThemeDraft();

    await secure.state.copyCustomThemeJson();
    assert.equal(written.length, 1);
    assert.equal(secure.state.customThemeJsonCopied, true);
    assert.equal(secure.state.customThemeJsonCopyBlocked, false);
    assert.equal(secure.announces.length, 1);
    assert.equal(secure.announces[0].msg, 'settings.theme.json.copied');
    assert.equal(secure.timers.length, 1);

    let focused = false;
    let selected = false;
    const insecure = createFixture({
        loadCommon: true,
        isSecureContext: false,
    });
    insecure.state.customThemeDefaults = { light: stock('#eeeeee'), dark: stock('#111111') };
    insecure.state.fillCustomThemeDraft();
    insecure.state.$refs = {
        customThemeJsonField: {
            focus() { focused = true; },
            select() { selected = true; },
        },
    };

    await insecure.state.copyCustomThemeJson();
    assert.equal(insecure.state.customThemeJsonCopied, false);
    assert.equal(insecure.state.customThemeJsonCopyBlocked, true);
    assert.equal(focused, true);
    assert.equal(selected, true);
    assert.equal(insecure.announces.length, 0);
});

test('accCopyText copies via window.omlxCommon.copyText and uses #accTextarea fallback when insecure', async () => {
    const written = [];
    const secure = createFixture({
        loadCommon: true,
        isSecureContext: true,
        clipboardWriteText: async (text) => { written.push(text); },
    });
    secure.state.accBuildText = () => 'accuracy report';

    await secure.state.accCopyText();
    assert.deepEqual(written, ['accuracy report']);
    assert.equal(secure.state.accCopied, true);
    assert.equal(secure.announces[0].msg, 'bench.results.text_export.copied');

    let taSelected = false;
    const fallbackOk = createFixture({
        loadCommon: true,
        isSecureContext: false,
        elementsById: {
            accTextarea: { select() { taSelected = true; } },
        },
    });
    fallbackOk.state.accBuildText = () => 'accuracy report';
    await fallbackOk.state.accCopyText();
    assert.equal(taSelected, true);
    assert.deepEqual(fallbackOk.execCommands, ['copy']);
    assert.equal(fallbackOk.state.accCopied, true);
    assert.equal(fallbackOk.announces[0].msg, 'bench.results.text_export.copied');

    const fallbackMissing = createFixture({
        loadCommon: true,
        isSecureContext: false,
    });
    fallbackMissing.state.accBuildText = () => 'accuracy report';
    await fallbackMissing.state.accCopyText();
    assert.equal(fallbackMissing.state.accCopied, false);
    assert.equal(fallbackMissing.announces.length, 0);
});

test('createSubKey validates input, resets form on success, formats errors, and redirects on 401', async () => {
    let mode = 'ok';
    let reloaded = 0;
    const { state, win } = createFixture({
        fetchImpl: async () => {
            if (mode === '401') return { ok: false, status: 401, json: async () => ({}) };
            if (mode === '400') return { ok: false, status: 400, json: async () => ({ detail: 'Duplicate key' }) };
            return { ok: true, status: 200, json: async () => ({}) };
        },
    });
    state.loadGlobalSettings = async () => { reloaded += 1; };

    state.newSubKeyValue = 'abc';
    await state.createSubKey();
    assert.equal(state.subKeyError, 'js.error.api_key_min_length');

    state.newSubKeyValue = 'omlx-valid-key';
    state.newSubKeyName = 'CI';
    state.showNewSubKeyForm = true;
    await state.createSubKey();
    assert.equal(state.newSubKeyValue, '');
    assert.equal(state.showNewSubKeyForm, false);
    assert.equal(reloaded, 0);
    assert.equal(state.globalSettings.auth.sub_keys.length, 1);
    assert.equal(state.globalSettings.auth.sub_keys[0].key, 'omlx-valid-key');
    assert.equal(state.globalSettings.auth.sub_keys[0].name, 'CI');

    mode = '400';
    state.newSubKeyValue = 'omlx-dup-key';
    await state.createSubKey();
    assert.equal(state.subKeyError, 'Duplicate key');

    mode = '401';
    state.newSubKeyValue = 'omlx-401-key';
    await state.createSubKey();
    assert.equal(win.location.href, '/admin');
});

test('applyPrefillHelper and importMtplxSidecar route through _apiJson with toast and busy-flag cleanup', async () => {
    let mode = 'ok';
    const { state, win, toasts } = createFixture({
        fetchImpl: async (url) => {
            if (mode === '401') return { ok: false, status: 401, json: async () => ({}) };
            if (mode === 'err') return { ok: false, status: 400, json: async () => ({ detail: 'Bad setting' }) };
            if (url.endsWith('/import-mtplx')) return { ok: true, status: 200, json: async () => ({ message: 'Imported!' }) };
            return { ok: true, status: 200, json: async () => ({}) };
        },
    });
    state.selectedModel = { id: 'qwen-1', settings: {} };
    state.modelSettings = { prefill_helper_node_id: 'node-1', prefill_helper_layers: '12' };
    state.loadModels = async () => { state.models = [{ id: 'qwen-1' }]; };
    let reopened = 0;
    state.openModelSettings = async () => { reopened += 1; };

    await state.applyPrefillHelper();
    assert.equal(state.prefillHelper.busy, false);
    assert.equal(state.prefillHelper.applied, true);
    assert.equal(state.selectedModel.settings.prefill_helper_layers, 12);

    await state.importMtplxSidecar();
    assert.equal(state.importingMtplx, false);
    assert.equal(reopened, 1);
    assert.equal(toasts[0].type, 'success');
    assert.equal(toasts[0].message, 'Imported!');

    mode = 'err';
    await state.applyPrefillHelper();
    await state.importMtplxSidecar();
    assert.equal(toasts[1].message, 'Bad setting');
    assert.equal(toasts[2].message, 'Bad setting');

    mode = '401';
    await state.importMtplxSidecar();
    assert.equal(win.location.href, '/admin');
});

test('loadGenerationDefaults populates defaults, warns on 404, toasts on error, and redirects on 401', async () => {
    let mode = 'ok';
    const { state, win, toasts } = createFixture({
        fetchImpl: async () => {
            if (mode === '404') return { ok: false, status: 404, json: async () => ({}) };
            if (mode === '500') return { ok: false, status: 500, json: async () => ({ detail: 'Corrupt config' }) };
            if (mode === '401') return { ok: false, status: 401, json: async () => ({}) };
            return {
                ok: true,
                status: 200,
                json: async () => ({ max_context_window: 16384, temperature: 0.7, top_p: 0.9 }),
            };
        },
    });
    state.selectedModel = { id: 'model-a' };

    await state.loadGenerationDefaults();
    assert.equal(state.loadingGenDefaults, false);
    assert.equal(state.modelSettings.max_context_window, 16384);
    assert.equal(state.modelSettings.temperature, 0.7);
    assert.equal(state.activeProfileName, null);

    mode = '404';
    await state.loadGenerationDefaults();
    assert.equal(toasts[0].type, 'warning');
    assert.equal(toasts[0].message, 'js.error.no_config_defaults');

    mode = '500';
    await state.loadGenerationDefaults();
    assert.equal(toasts[1].type, 'error');
    assert.equal(toasts[1].message, 'Corrupt config');

    mode = '401';
    await state.loadGenerationDefaults();
    assert.equal(win.location.href, '/admin');
});

test('loadGenerationDefaults resets all 106 hydrated fields to match buildModelSettingsState(selectedModel, {})', async () => {
    let configPayload = {};
    const { state } = createFixture({
        fetchImpl: async () => ({
            ok: true,
            status: 200,
            json: async () => configPayload,
        }),
    });

    // Initial Alpine state should already match buildModelSettingsState(null, {}).
    const initialExpected = state.buildModelSettingsState(null, {});
    assert.equal(Object.keys(initialExpected).length, 106);
    assert.deepEqual(
        JSON.parse(JSON.stringify(state.modelSettings)),
        JSON.parse(JSON.stringify(initialExpected)),
    );

    const selectedModel = {
        id: 'model-reset-test',
        config_model_type: 'qwen3_5',
        thinking_default: true,
        ane_prefill_default_fraction: 0.42,
        moe_expert_offload_supported: true,
        moe_offload_allows_mtp: true,
        gpu_power_limit_supported: true,
        activation_fp16_supported: true,
        dflash_compatible: false,
        dflash_compatibility_reason: 'unsupported',
        mtp_compatible: true,
        mtp_compatibility_reason: 'native',
        external_engines: ['splash'],
        model_format: 'mlx',
    };
    state.selectedModel = selectedModel;
    const baseline = state.buildModelSettingsState(selectedModel, {});
    assert.equal(Object.keys(baseline).length, 106);

    // Dirty every single field (including previously drifted and omitted fields).
    state.modelSettings = {
        ...baseline,
        model_alias: 'custom-alias',
        additional_aliases: ['alias-1', 'alias-2'],
        model_type_override: 'vlm',
        max_context_window: 32768,
        max_tokens: 4096,
        temperature: 0.9,
        top_p: 0.95,
        top_k: 40,
        repetition_penalty: 1.15,
        min_p: 0.05,
        presence_penalty: 0.4,
        force_sampling: true,
        enable_thinking: true,
        qwen4_ple_ssd_offload: true,
        qwen4_ple_ssd_offload_requested: true,
        prefill_helper_node_id: 'node-1',
        prefill_helper_layers: '12',
        deepseek_v41_ced_prefill_enabled: false,
        activation_fp16_enabled: true,
        deepseek_v41_engram_ssd_offload: true,
        deepseek_v41_engram_ssd_offload_requested: true,
        hy4_engram_ssd_offload: true,
        skip_vision_encoder: true,
        enableThinkingBudget: true,
        thinking_budget_tokens: 2048,
        enableGpuPowerLimit: true,
        gpu_power_limit_w: 45,
        guided_grammar_enabled: true,
        guided_grammar: 'root ::= "ok"',
        enableToolResultLimit: true,
        max_tool_result_tokens: 8192,
        reasoning_parser: 'qwen',
        ttl_seconds: 600,
        enableIndexCache: true,
        index_cache_freq: 4,
        turboquant_kv_enabled: true,
        turboquant_kv_scheme: 'affine8',
        turboquant_kv_bits: 8,
        moe_expert_offload_enabled: true,
        moe_expert_offload_resident_fraction: 0.5,
        moe_expert_offload_resident_percent: 50,
        moe_expert_offload_resident_touched: true,
        a8_prefill_enabled: true,
        a8_prefill_min_tokens: 256,
        qwen35_ane_prefill_enabled: true,
        qwen35_ane_prefill_sequence_length: 4096,
        qwen35_ane_prefill_tail_padding_min_tokens: 64,
        qwen35_ane_prefill_fraction: 0.75,
        qwen35_ane_prefill_fused_down: true,
        qwen35_ane_prefill_max_layers: 32,
        qwen35_ane_prefill_dual_ane: false,
        qwen35_ane_prefill_gdn: false,
        qwen35_ane_prefill_gdn_fraction: 0.25,
        qwen35_ane_prefill_gdn_max_layers: 16,
        qwen35_ane_prefill_cpu_enabled: true,
        qwen35_ane_prefill_cpu_fraction: 0.2,
        qwen35_ane_prefill_cpu_down_fraction: 0.1,
        qwen35_ane_prefill_cpu_gdn_fraction: 0.1,
        qwen35_ane_prefill_cpu_threads: 4,
        qwen35_ane_prefill_cpu_shared_resource: false,
        qwen35_ane_prefill_shared_fraction: 0.5,
        specprefill_enabled: true,
        specprefill_draft_model: 'draft-a',
        specprefill_keep_pct: '0.5',
        specprefill_threshold: 4096,
        dflash_enabled: true,
        dflash_draft_model: 'dflash-a',
        dflash_draft_quant_enabled: false,
        dflash_draft_quant_weight_bits: 8,
        dflash_draft_quant_group_size: 128,
        dflash_draft_window_size: 1024,
        dflash_block_size: 16,
        dflash_verify_mode: 'off',
        mtp_enabled: true,
        mtp_adaptive_max_depth: '6',
        vlm_mtp_enabled: true,
        vlm_mtp_draft_model: 'vlm-draft',
        vlm_mtp_draft_block_size: 8,
        lora_adapter: 'adapter-1',
        loopcd_enabled: true,
        loopcd_skip_thinking: true,
        ctKwargEntries: [{ type: 'custom', key: 'foo', value: 'bar', force: false }],
        external_engine: 'splash',
        trust_remote_code: true,
        embedding_audio_enabled: true,
        embedding_audio_max_seconds: 60,
    };

    // Empty generation_config must reset all 106 fields to match buildModelSettingsState(selectedModel, {}).
    await state.loadGenerationDefaults();
    assert.deepEqual(
        JSON.parse(JSON.stringify(state.modelSettings)),
        JSON.parse(JSON.stringify(baseline)),
    );
    assert.equal(state.modelSettings.additional_aliases.length, 0);
    assert.equal(state.modelSettings.enable_thinking, null);
    assert.equal(state.modelSettings.index_cache_freq, null);
    assert.equal(state.modelSettings.thinking_budget_tokens, null);
    assert.equal(state.modelSettings.max_tool_result_tokens, null);
    assert.equal(state.modelSettings.reasoning_parser, '');
    assert.equal(state.modelSettings.specprefill_draft_model, '');
    assert.equal(state.modelSettings.dflash_draft_model, '');
    assert.equal(state.modelSettings.specprefill_keep_pct, '0.2');

    // Non-empty generation_config overlays only returned generation_config keys.
    configPayload = {
        max_context_window: 16384,
        temperature: 0.6,
        top_p: 0.9,
        top_k: 20,
        repetition_penalty: 1.05,
    };
    state.modelSettings.lora_adapter = 'stale-lora';
    state.modelSettings.moe_expert_offload_enabled = true;
    await state.loadGenerationDefaults();
    assert.deepEqual(
        JSON.parse(JSON.stringify(state.modelSettings)),
        JSON.parse(JSON.stringify({ ...baseline, ...configPayload })),
    );
});

test('_resetPresetApplicableFields uses canonical defaults and preserves non-preset fields', () => {
    const { state } = createFixture({
        fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    });
    state.modelSettings = {
        ...state.buildModelSettingsState({}, {}),
        model_alias: 'keep-alias',
        turboquant_kv_enabled: true,
        temperature: 0.8,
        reasoning_parser: 'qwen',
        enable_thinking: true,
        enableThinkingBudget: true,
        thinking_budget_tokens: 1024,
        enableToolResultLimit: true,
        max_tool_result_tokens: 2048,
        ctKwargEntries: [{ type: 'custom', key: 'k', value: 'v', force: false }],
    };

    state._resetPresetApplicableFields();
    assert.equal(state.modelSettings.temperature, null);
    assert.equal(state.modelSettings.reasoning_parser, '');
    assert.equal(state.modelSettings.enable_thinking, null);
    assert.equal(state.modelSettings.enableThinkingBudget, false);
    assert.equal(state.modelSettings.thinking_budget_tokens, null);
    assert.equal(state.modelSettings.enableToolResultLimit, false);
    assert.equal(state.modelSettings.max_tool_result_tokens, null);
    assert.deepEqual(Array.from(state.modelSettings.ctKwargEntries), []);
    assert.equal(state.modelSettings.model_alias, 'keep-alias');
    assert.equal(state.modelSettings.turboquant_kv_enabled, true);
});

test('buildModelSettingsPayload preserves diffusion wire contract including 0 for disabled limits', () => {
    const { state } = createFixture({
        fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    });
    state.selectedModel = { id: 'diff-1', config_model_type: 'diffusion_gemma' };
    state.modelSettings = {
        ...state.buildModelSettingsState(state.selectedModel, {}),
        top_p: 0.9,
        reasoning_parser: 'qwen',
        enableIndexCache: true,
        index_cache_freq: 4,
        enable_thinking: true,
        enableThinkingBudget: true,
        thinking_budget_tokens: 1024,
        enableToolResultLimit: true,
        max_tool_result_tokens: 4096,
        qwen35_ane_prefill_enabled: true,
        qwen35_ane_prefill_max_layers: 12,
        lora_adapter: 'bad-lora',
    };

    const payload = state.buildModelSettingsPayload(state.modelSettings);
    assert.equal(payload.top_p, null);
    assert.equal(payload.reasoning_parser, null);
    assert.equal(payload.index_cache_freq, 0);
    assert.equal(payload.enable_thinking, null);
    assert.equal(payload.thinking_budget_enabled, false);
    assert.equal(payload.thinking_budget_tokens, 0);
    assert.equal(payload.max_tool_result_tokens, 0);
    assert.equal(payload.qwen35_ane_prefill_enabled, false);
    assert.equal(payload.qwen35_ane_prefill_max_layers, 64);
    assert.equal(payload.qwen35_ane_prefill_fraction, 0.53);
    assert.equal(payload.lora_adapter, null);
});

test('downloadEngineDraft, transformersRuntimeRequest, and loadLatestTransformersPypi handle success, error, network error, and 401', async () => {
    let mode = 'ok';
    let hfLoaded = 0;
    let hfStarted = 0;
    const { state, win, toasts } = createFixture({
        fetchImpl: async (url) => {
            if (mode === '401') return { ok: false, status: 401, json: async () => ({}) };
            if (mode === '500') return { ok: false, status: 500, json: async () => ({ detail: 'Backend error' }) };
            if (mode === 'net') throw new Error('timeout');
            if (url.includes('latest/pypi')) return { ok: true, status: 200, json: async () => ({ version: '5.28.0', newer: true, error: '' }) };
            return { ok: true, status: 200, json: async () => ({ torch_version: '2.7.0', runtime: { state: 'installed' } }) };
        },
    });
    state.externalEngineDraftRepo = () => 'org/draft-model';
    state.loadHFTasks = async () => { hfLoaded += 1; };
    state.startHFRefresh = () => { hfStarted += 1; };

    await state.downloadEngineDraft();
    assert.equal(hfLoaded, 1);
    assert.equal(hfStarted, 1);
    assert.equal(toasts[0].type, 'success');

    await state.transformersRuntimeRequest('GET', '');
    assert.equal(state.globalSettings.external_engines.transformers.torch_version, '2.7.0');

    await state.loadLatestTransformersPypi();
    assert.equal(state.latestTransformersPypi.version, '5.28.0');

    mode = '500';
    await state.downloadEngineDraft();
    assert.equal(toasts[1].message, 'Backend error');
    await state.transformersRuntimeRequest('POST', '/install');
    assert.equal(state.transformersError, 'Backend error');
    state.latestTransformersPypi = null;
    await state.loadLatestTransformersPypi();
    assert.equal(state.latestTransformersPypi.error, 'Backend error');

    mode = 'net';
    await state.downloadEngineDraft();
    assert.equal(toasts[2].message, 'js.error.hf_connect_failed');

    mode = '401';
    await state.transformersRuntimeRequest('GET', '');
    assert.equal(win.location.href, '/admin');
});

test('saveCustomTheme, validateUploadToken, and loadRecommendations handle success, errors, and 401', async () => {
    let mode = 'ok';
    let oqModelsLoaded = 0;
    const { state, win } = createFixture({
        fetchImpl: async (url) => {
            if (mode === '401') return { ok: false, status: 401, json: async () => ({}) };
            if (mode === 'err') return { ok: false, status: 400, json: async () => ({ detail: 'Invalid request' }) };
            if (mode === 'net') throw new Error('offline');
            if (url.includes('validate-token')) {
                return { ok: true, status: 200, json: async () => ({ username: 'alice', orgs: ['org-a'] }) };
            }
            if (url.includes('recommendations')) {
                return { ok: true, status: 200, json: async () => ({ sections: { best: [] } }) };
            }
            return { ok: true, status: 200, json: async () => ({ success: true }) };
        },
    });
    const stock = (color) => Object.fromEntries(customTheme.TOKENS.map((t) => [t, color]));
    state.customThemeDefaults = { light: stock('#eeeeee'), dark: stock('#111111') };
    state.loadUploadOqModels = () => { oqModelsLoaded += 1; };
    win.OmlxCustomTheme = {
        ...customTheme,
        apply: (t) => t,
    };

    const saved = await state.saveCustomTheme({ light: { 'bg-primary': '#ffffff' }, dark: {} });
    assert.equal(saved, true);
    assert.equal(state.customThemeSaving, false);

    await state.validateUploadToken();
    assert.equal(state.uploadHfUsername, 'alice');
    assert.deepEqual(JSON.parse(JSON.stringify(state.uploadHfOrgs)), ['org-a']);
    assert.equal(state.uploadTokenValidated, true);
    assert.equal(oqModelsLoaded, 1);

    await state.loadRecommendations();
    assert.equal(state.recommendationsLoading, false);
    assert.deepEqual(JSON.parse(JSON.stringify(state.recommendations)), { sections: { best: [] } });

    mode = 'err';
    assert.equal(await state.saveCustomTheme({ light: {}, dark: {} }), false);
    assert.equal(state.customThemeError, 'Invalid request');
    await state.validateUploadToken();
    assert.equal(state.uploadTokenValidated, false);
    assert.equal(state.uploadError, 'Invalid request');
    await state.loadRecommendations(true);
    assert.equal(state.recommendationsError, 'Invalid request');

    mode = 'net';
    await state.validateUploadToken();
    assert.equal(state.uploadError, 'js.error.connection_error');

    mode = '401';
    await state.loadRecommendations(true);
    assert.equal(win.location.href, '/admin');
});

test('restartServerStart, loadServerInfo, and testWebSearch preserve intentional per-method semantics', async () => {
    let pollCalls = 0;
    let mode = '202';
    const { state, win, toasts } = createFixture({
        fetchImpl: async (url) => {
            if (url === '/admin/api/server/restart') {
                if (mode === 'net') throw new Error('connection reset');
                if (mode === '503') return { ok: false, status: 503, json: async () => ({ detail: 'Launchd required' }) };
                if (mode === '401') return { ok: false, status: 401, json: async () => ({}) };
                if (mode === '500') return { ok: false, status: 500, json: async () => ({}) };
                return { ok: true, status: 202, json: async () => ({}) };
            }
            if (url === '/admin/api/server-info') {
                throw new Error('offline');
            }
            if (url === '/admin/api/web-search/test') {
                return { ok: true, status: 200, json: async () => ({ ok: false, error: { message: 'Missing Brave key' } }) };
            }
            return { ok: true, status: 200, json: async () => ({}) };
        },
    });
    state._restartServerPoll = () => { pollCalls += 1; };

    await state.restartServerStart();
    assert.equal(state.restartServer.status, 'waiting');
    assert.equal(pollCalls, 1);

    state.restartServer.status = 'idle';
    mode = 'net';
    await state.restartServerStart();
    assert.equal(state.restartServer.status, 'waiting');
    assert.equal(pollCalls, 2);

    state.restartServer.status = 'idle';
    mode = '503';
    await state.restartServerStart();
    assert.equal(state.restartServer.status, 'unsupported');
    assert.equal(state.restartServer.message, 'Launchd required');

    state.restartServer.status = 'idle';
    mode = '500';
    await state.restartServerStart();
    assert.equal(state.restartServer.status, 'error');

    state.restartServer.status = 'idle';
    mode = '401';
    await state.restartServerStart();
    assert.equal(win.location.href, '/admin');

    await state.loadServerInfo();
    assert.equal(toasts[0].type, 'warning');
    assert.equal(toasts[0].opts.dedupeKey, 'load-server-info');

    await state.testWebSearch();
    assert.equal(state.webSearchTest.ok, false);
    assert.equal(state.webSearchTest.message, 'Missing Brave key');
});

test('static regression guard: no non-exempt raw fetch() calls remain in dashboard.js', () => {
    const allowedMethods = new Set([
        '_apiJson',
        '_downloadAdminBlob',
        // Special non-JSON endpoints
        'loadPresets',
        '_restartServerPoll',
        'logout',
        // HF/MS hub helpers (outside scope / PR #384)
        '_submitHubDownload',
        'checkHFUpdates',
        '_fetchHubJson',
        'initMsDownloader',
    ]);

    const lines = dashboardSource.split('\n');
    const methodDefRe = /^\s{12}(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\([^)]*\)\s*\{/;
    let currentMethod = '<top-level>';
    const found = [];

    for (let i = 0; i < lines.length; i += 1) {
        const line = lines[i];
        const m = methodDefRe.exec(line);
        if (m) currentMethod = m[1];
        if (/\bfetch\s*\(/.test(line)) {
            found.push({ line: i + 1, method: currentMethod, text: line.trim() });
        }
    }

    const unexpected = found.filter((entry) => !allowedMethods.has(entry.method));
    assert.deepEqual(
        unexpected,
        [],
        `Found non-exempt raw fetch() calls in dashboard.js: ${JSON.stringify(unexpected)}`,
    );
    assert.equal(found.length, allowedMethods.size);
});
