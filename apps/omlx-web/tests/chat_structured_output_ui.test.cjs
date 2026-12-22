// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const CHAT_HTML_PATH = path.join(__dirname, '../omlx_web/templates/chat.html');
const COMMON_JS_PATH = path.join(__dirname, '../omlx_web/static/js/common.js');
const EN_JSON_PATH = path.join(__dirname, '../omlx_web/i18n/en.json');
const CHAT_HTML = fs.readFileSync(CHAT_HTML_PATH, 'utf8');
const COMMON_JS = fs.readFileSync(COMMON_JS_PATH, 'utf8');
const EN_STRINGS = JSON.parse(fs.readFileSync(EN_JSON_PATH, 'utf8'));

function extractChatScript() {
    const startIdx = CHAT_HTML.lastIndexOf('<script>');
    const endIdx = CHAT_HTML.indexOf('</script>', startIdx);
    assert.ok(startIdx > 0 && endIdx > startIdx, 'Could not locate main chatApp script');
    let script = CHAT_HTML.slice(startIdx + '<script>'.length, endIdx);
    script = script.replace(/\{\{\s*api_key(?:\s*\|\s*default\([^)]*\))?\s*\|\s*tojson\s*\}\}/g, '""');
    script = script.replace(/\{\{\s*api_key_configured(?:\s*\|\s*default\([^)]*\))?\s*\|\s*tojson\s*\}\}/g, 'false');
    script = script.replace(/\{\{\s*keyless_allowed(?:\s*\|\s*default\([^)]*\))?\s*\|\s*tojson\s*\}\}/g, 'false');
    return script;
}

const CHAT_SCRIPT = extractChatScript();

function createChatHarness() {
    const storage = new Map();
    const sanitizeCalls = [];

    const localStorage = {
        getItem(key) { return storage.has(key) ? storage.get(key) : null; },
        setItem(key, value) { storage.set(key, String(value)); },
        removeItem(key) { storage.delete(key); },
        clear() { storage.clear(); },
    };

    const document = {
        documentElement: { classList: { add() {}, remove() {}, contains() { return false; } }, dataset: {}, style: {} },
        head: { appendChild() {} },
        body: { classList: { add() {}, remove() {} } },
        addEventListener() {},
        getElementById() { return null; },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        createElement() { return { className: '', style: {}, appendChild() {}, querySelector() { return null; } }; },
    };

    const window = {
        document,
        localStorage,
        location: { search: '', pathname: '/admin/chat', origin: 'http://localhost:8000', hash: '' },
        history: { replaceState() {} },
        matchMedia() { return { matches: false, addEventListener() {} }; },
        addEventListener() {},
        setTimeout,
        clearTimeout,
        requestAnimationFrame(fn) { fn(); return 1; },
        cancelAnimationFrame() {},
        t(key) { return EN_STRINGS[key] || key; },
        omlxAnnounce() {},
        navigator: { clipboard: { writeText: async () => {} } },
    };
    window.window = window;

    const context = {
        window,
        document,
        localStorage,
        navigator: window.navigator,
        location: window.location,
        history: window.history,
        console,
        setTimeout,
        clearTimeout,
        requestAnimationFrame: window.requestAnimationFrame,
        cancelAnimationFrame: window.cancelAnimationFrame,
        URL,
        URLSearchParams,
        Blob,
        TextEncoder,
        TextDecoder,
        marked: {
            use() {},
            parse(md) { return `<p>${String(md || '')}</p>`; },
        },
        DOMPurify: {
            sanitize(html) {
                sanitizeCalls.push(String(html || ''));
                return String(html || '');
            },
        },
        hljs: {
            getLanguage(lang) { return lang === 'json'; },
            highlight(code) {
                const escaped = String(code)
                    .replace(/&/g, '&amp;')
                    .replace(/</g, '&lt;')
                    .replace(/>/g, '&gt;');
                return { value: `<span class="hljs-json">${escaped}</span>` };
            },
        },
        lucide: { createIcons() {} },
        Alpine: { data() {} },
    };
    context.globalThis = context;
    context.self = context;

    vm.createContext(context);
    vm.runInContext(COMMON_JS, context);
    vm.runInContext(CHAT_SCRIPT, context);

    const app = vm.runInContext('chatApp()', context);
    app.$nextTick = (fn) => { if (typeof fn === 'function') fn(); };
    app.$refs = {};
    app.currentModel = 'test-model';
    app.availableModels = [{ id: 'test-model', name: 'Test Model' }];
    app.apiKeySet = true;
    app.loadPromptProfiles();

    return { app, localStorage, sanitizeCalls };
}

test('default Text mode omits response_format from snapshotGenerationSettings and buildChatCompletionBody', () => {
    const { app } = createChatHarness();
    assert.equal(app.defaultModelSettings().response_format_mode, 'text');
    assert.equal(app.defaultModelSettings().response_format_schema_name, 'response');
    assert.equal(app.buildResponseFormat(), null);
    assert.equal(app.snapshotGenerationSettings(), null);

    const body = app.buildChatCompletionBody(
        [{ role: 'user', content: 'Hello' }],
        { model: 'test-model', systemPrompt: '' }
    );
    assert.equal('response_format' in body, false);
});

test('JSON Object mode attaches response_format: { type: "json_object" }', () => {
    const { app } = createChatHarness();
    app.setStructuredOutputMode('json_object');
    assert.equal(app.isStructuredOutputInvalid(), false);

    const snap = app.snapshotGenerationSettings();
    assert.deepEqual(JSON.parse(JSON.stringify(snap.response_format)), { type: 'json_object' });

    const body = app.buildChatCompletionBody(
        [{ role: 'user', content: 'Return JSON' }],
        { model: 'test-model', systemPrompt: '' }
    );
    assert.deepEqual(JSON.parse(JSON.stringify(body.response_format)), { type: 'json_object' });
});

test('JSON Schema mode attaches full json_schema payload and supports starter templates', () => {
    const { app } = createChatHarness();
    app.setStructuredOutputMode('json_schema');

    // Switching to json_schema from blank pre-populates first starter template cleanly
    assert.equal(app.isStructuredOutputInvalid(), false);
    assert.equal(app.modelSettings.response_format_schema_name, 'response');

    app.applyStructuredOutputTemplate('classification');
    assert.equal(app.structuredOutputTemplateKey, 'classification');
    assert.equal(app.modelSettings.response_format_schema_name, 'classification');
    assert.equal(app.isStructuredOutputInvalid(), false);

    app.modelSettings.response_format_schema_name = 'sentiment_result';
    app.modelSettings.response_format_schema_strict = false;
    app.onStructuredOutputChange();

    const body = app.buildChatCompletionBody(
        [{ role: 'user', content: 'Classify this review' }],
        { model: 'test-model', systemPrompt: '' }
    );
    assert.deepEqual(JSON.parse(JSON.stringify(body.response_format)), {
        type: 'json_schema',
        json_schema: {
            name: 'sentiment_result',
            schema: JSON.parse(app.modelSettings.response_format_schema_text),
            strict: false,
        },
    });
});

test('invalid JSON or non-object root shows error and blocks sendMessage()', async () => {
    const { app } = createChatHarness();
    let streamCalled = false;
    app.streamResponse = async () => { streamCalled = true; };

    app.setStructuredOutputMode('json_schema');

    // Trailing comma syntax error
    app.modelSettings.response_format_schema_text = '{"type": "object",}';
    app.onStructuredOutputChange({ editedSchema: true });
    assert.equal(app.isStructuredOutputInvalid(), true);
    assert.match(app.structuredOutputSchemaError(), /Invalid JSON/i);

    app.inputMessage = 'Extract fields';
    await app.sendMessage();
    assert.equal(streamCalled, false);
    assert.equal(app.inputMessage, 'Extract fields');

    // Array root (non-object)
    app.modelSettings.response_format_schema_text = '["a", "b"]';
    assert.equal(app.isStructuredOutputInvalid(), true);
    assert.equal(app.structuredOutputSchemaError(), EN_STRINGS['chat.structured_output.error_not_object']);

    // Primitive / null root
    app.modelSettings.response_format_schema_text = '"just a string"';
    assert.equal(app.isStructuredOutputInvalid(), true);
    app.modelSettings.response_format_schema_text = 'null';
    assert.equal(app.isStructuredOutputInvalid(), true);

    // Empty schema
    app.modelSettings.response_format_schema_text = '   ';
    assert.equal(app.isStructuredOutputInvalid(), true);
    assert.equal(app.structuredOutputSchemaError(), EN_STRINGS['chat.structured_output.error_empty']);

    // Switching back to Text unblocks submission
    app.setStructuredOutputMode('text');
    assert.equal(app.isStructuredOutputInvalid(), false);
});

test('Prompt Profiles persist and restore structured output mode and schema in localStorage', () => {
    const { app, localStorage } = createChatHarness();
    app.addNewPromptProfile();
    const profileName = app.activePromptProfile;
    app.systemPrompt = 'Extract structured JSON.';
    app.setStructuredOutputMode('json_schema');
    app.applyStructuredOutputTemplate('entity_list');
    app.modelSettings.response_format_schema_name = 'entities_v1';
    app.modelSettings.response_format_schema_strict = true;
    app.onStructuredOutputChange();

    assert.equal(app.promptDirty, true);
    app.savePromptProfile();
    assert.equal(app.promptDirty, false);

    // Verify localStorage contains structuredOutput
    const stored = JSON.parse(localStorage.getItem('omlx_chat_prompt_profiles'));
    const savedProfile = stored.find(p => p.name === profileName);
    assert.ok(savedProfile?.structuredOutput);
    assert.equal(savedProfile.structuredOutput.mode, 'json_schema');
    assert.equal(savedProfile.structuredOutput.name, 'entities_v1');
    assert.equal(savedProfile.structuredOutput.strict, true);

    // Switch back to System Default -> resets to text
    app.selectPromptProfile('System Default');
    assert.equal(app.modelSettings.response_format_mode, 'text');

    // Reselect saved profile -> restores mode, name, schema, strict
    app.selectPromptProfile(profileName);
    assert.equal(app.modelSettings.response_format_mode, 'json_schema');
    assert.equal(app.modelSettings.response_format_schema_name, 'entities_v1');
    assert.equal(app.modelSettings.response_format_schema_strict, true);
    assert.deepEqual(
        JSON.parse(app.modelSettings.response_format_schema_text),
        JSON.parse(JSON.stringify(app.structuredOutputTemplates().find(t => t.key === 'entity_list').schema))
    );
});

test('renderMarkdown pretty-prints valid JSON under json modes, sanitizes via DOMPurify, and preserves thinking blocks', () => {
    const { app, sanitizeCalls } = createChatHarness();
    const rawReply = '<think>Analyzing review</think>{"product_name":"Sony WH-1000XM5","price":349.99,"sentiment":"positive"}';

    const beforeCount = sanitizeCalls.length;
    const html = app.renderMarkdown(rawReply, {
        responseFormat: { type: 'json_schema' },
    });

    assert.ok(sanitizeCalls.length > beforeCount, 'DOMPurify.sanitize must be called');
    assert.match(html, /class="thinking-container"/);
    assert.match(html, /Analyzing review/);
    assert.match(html, /data-structured-json-card/);
    assert.match(html, /data-valid-json-badge/);
    assert.match(html, /Valid JSON/);
    assert.match(html, /data-copy-json/);
    assert.match(html, /Copy JSON/);
    // Pretty-printed with 2-space indentation
    assert.ok(html.includes('  "product_name": "Sony WH-1000XM5"'));

    // In default Text mode, renderMarkdown does NOT wrap raw JSON in structured-json-card
    const textHtml = app.renderMarkdown('{"a":1}');
    assert.doesNotMatch(textHtml, /data-structured-json-card/);
});

test('switching from JSON mode back to Text mid-conversation drops response_format on the next turn', () => {
    const { app } = createChatHarness();
    const priorMessages = [
        { role: 'user', content: 'Turn 1' },
        {
            role: 'assistant',
            content: '{"ok":true}',
            meta: { generation: { response_format: { type: 'json_object' } } },
        },
        { role: 'user', content: 'Turn 2' },
    ];
    app.setStructuredOutputMode('text');
    const body = app.buildChatCompletionBody(priorMessages, { model: 'test-model', systemPrompt: '' });
    assert.equal('response_format' in body, false);
});
