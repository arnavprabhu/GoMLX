// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const CHAT_HTML = path.join(__dirname, '../omlx_web/templates/chat.html');
const MODELS_HTML = path.join(__dirname, '../omlx_web/templates/dashboard/_models.html');
const EN_JSON = path.join(__dirname, '../omlx_web/i18n/en.json');
const EN_STRINGS = JSON.parse(fs.readFileSync(EN_JSON, 'utf8'));

const JINJA_LITERALS = {
    api_key: '""',
    api_key_configured: 'false',
    keyless_allowed: 'true',
};

function extractChatScript() {
    const html = fs.readFileSync(CHAT_HTML, 'utf8');
    const startIdx = html.lastIndexOf('<script>');
    const endIdx = html.indexOf('</script>', startIdx);
    assert.ok(startIdx > 0 && endIdx > startIdx, 'Could not locate main chatApp script');
    let script = html.slice(startIdx + '<script>'.length, endIdx);
    script = script.replace(/\{\{\s*([a-z_][a-z0-9_]*)[\s\S]*?\}\}/g, (expr, name) => {
        assert.ok(name in JINJA_LITERALS, `Unexpected Jinja expression in chat.html: ${expr}`);
        return JINJA_LITERALS[name];
    });
    assert.equal(script.includes('{{'), false, 'Unsubstituted Jinja expression in chat.html');
    return script;
}

const CHAT_SCRIPT = extractChatScript();

function createChatHarness({ search = '', fetchImpl = null } = {}) {
    const storage = new Map();
    const localStorage = {
        getItem(k) { return storage.has(k) ? storage.get(k) : null; },
        setItem(k, v) { storage.set(k, String(v)); },
        removeItem(k) { storage.delete(k); },
    };
    const windowObj = {
        innerWidth: 1280,
        location: { search },
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        t: (key) => EN_STRINGS[key] || key,
        addEventListener() {},
        removeEventListener() {},
    };
    const documentObj = {
        documentElement: { setAttribute() {}, removeAttribute() {} },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        getElementById() { return null; },
        addEventListener() {},
    };
    const context = {
        console: { log() {}, warn() {}, error() {} },
        localStorage,
        window: windowObj,
        document: documentObj,
        navigator: { clipboard: { writeText: async () => {} } },
        setTimeout: (fn, ms, ...args) => {
            const timer = setTimeout(fn, ms, ...args);
            timer.unref?.();
            return timer;
        },
        clearTimeout,
        setInterval: () => 0,
        clearInterval() {},
        requestAnimationFrame: (cb) => cb(),
        AbortController,
        TextDecoder,
        TextEncoder,
        FormData,
        Blob,
        URL,
        URLSearchParams,
        marked: { use() {}, parse: (s) => s, Renderer: class {} },
        markedHighlight: { markedHighlight: (opts) => opts },
        hljs: { getLanguage: () => null, highlight: (s) => ({ value: s }), highlightAuto: (s) => ({ value: s }) },
        DOMPurify: { sanitize: (s) => s },
        fetch: fetchImpl || (async () => { throw new Error('unexpected fetch'); }),
    };
    vm.createContext(context);
    vm.runInContext(CHAT_SCRIPT, context);
    const app = context.chatApp();
    app.$watch = () => {};
    app.$nextTick = (cb) => cb?.();
    app.applyTheme = () => {};
    app.checkForUpdate = () => {};
    app.startUpdateCheckTimer = () => {};
    app.loadChatHistory = () => {};
    app.fetchMcpTools = () => {};
    app.loadModelCapabilities = async () => {};
    app.setupScrollListener = () => {};
    app.computeTimelineDots = () => {};
    app.computeTimelineActive = () => {};
    return { app, context };
}

test('init() parses ?model query parameter and prioritizes it over defaultModel', async () => {
    const { app } = createChatHarness({
        search: '?model=mlx-community%2FQwen3-8B-4bit',
    });
    app.loadModels = async function () {
        this.availableModels = [
            { id: 'Llama-3.2-3B-Instruct-4bit', name: 'Llama-3.2-3B-Instruct-4bit' },
            { id: 'mlx-community/Qwen3-8B-4bit', name: 'mlx-community/Qwen3-8B-4bit' },
        ];
        this.reconcileCurrentModelAfterLoad('Llama-3.2-3B-Instruct-4bit');
    };

    await app.init();

    assert.equal(app.currentModel, 'mlx-community/Qwen3-8B-4bit');
    assert.equal(app.requestedModelFromUrl, null);
});

test('?model query parameter matches alias names and resolves to gateway id', async () => {
    const { app } = createChatHarness({
        search: '?model=qwen-fast',
    });
    app.aliasToGateway = { 'qwen-fast': 'mlx-community/Qwen3-8B-4bit' };
    app.loadModels = async function () {
        this.availableModels = [
            { id: 'Llama-3.2-3B-Instruct-4bit', name: 'Llama-3.2-3B-Instruct-4bit' },
            { id: 'mlx-community/Qwen3-8B-4bit', name: 'qwen-fast' },
        ];
        this.reconcileCurrentModelAfterLoad('Llama-3.2-3B-Instruct-4bit');
    };

    await app.init();

    assert.equal(app.currentModel, 'mlx-community/Qwen3-8B-4bit');
});

test('?model=unknown-id falls back safely to server defaultModel or first available model', async () => {
    const { app } = createChatHarness({
        search: '?model=unknown-id',
    });
    app.loadModels = async function () {
        this.availableModels = [
            { id: 'first-model', name: 'first-model' },
            { id: 'server-default', name: 'server-default' },
        ];
        this.reconcileCurrentModelAfterLoad('server-default');
    };

    await app.init();
    assert.equal(app.currentModel, 'server-default');

    const { app: appNoDefault } = createChatHarness({
        search: '?model=unknown-id',
    });
    appNoDefault.loadModels = async function () {
        this.availableModels = [
            { id: 'first-model', name: 'first-model' },
            { id: 'second-model', name: 'second-model' },
        ];
        this.reconcileCurrentModelAfterLoad(null);
    };

    await appNoDefault.init();
    assert.equal(appNoDefault.currentModel, 'first-model');
});

test('requestedModelFromUrl is preserved across an initial empty load and applied once models arrive', async () => {
    const { app } = createChatHarness({
        search: '?model=target-model',
    });
    app.loadModels = async function () {
        this.availableModels = [];
        this.reconcileCurrentModelAfterLoad(null);
    };

    await app.init();
    assert.equal(app.currentModel, null);
    assert.equal(app.requestedModelFromUrl, 'target-model');

    app.availableModels = [
        { id: 'other-model', name: 'other-model' },
        { id: 'target-model', name: 'target-model' },
    ];
    app.reconcileCurrentModelAfterLoad('other-model');
    assert.equal(app.currentModel, 'target-model');
    assert.equal(app.requestedModelFromUrl, null);
});

test('_models.html renders a Chat link for chat-capable models only and defines chat_tooltip in en.json', () => {
    const html = fs.readFileSync(MODELS_HTML, 'utf8');
    assert.ok(
        html.includes(`:href="'/admin/chat?model=' + encodeURIComponent(model.name)"`),
        '_models.html must link to /admin/chat?model=<encoded_name>'
    );
    assert.ok(
        html.includes(`!model.virtual && model.model_format !== 'lora' && (!model.model_type || model.model_type === 'llm' || model.model_type === 'vlm')`),
        '_models.html must gate the Chat link to chat-capable non-virtual non-LoRA models'
    );
    assert.equal(EN_STRINGS['models.manager.chat_tooltip'], 'Chat with model');
});
