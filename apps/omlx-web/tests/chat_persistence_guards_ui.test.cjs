// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const CHAT_HTML = path.join(__dirname, '../omlx_web/templates/chat.html');
const EN_JSON = path.join(__dirname, '../omlx_web/i18n/en.json');
const EN_STRINGS = JSON.parse(fs.readFileSync(EN_JSON, 'utf8'));

const JINJA_LITERALS = {
    api_key: '""',
    api_key_configured: 'false',
    keyless_allowed: 'false',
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

function createChatHarness(customFetch = null, { initialStorage = {} } = {}) {
    const storage = new Map(Object.entries(initialStorage));
    const localStorage = {
        getItem(k) { return storage.has(k) ? storage.get(k) : null; },
        setItem(k, v) { storage.set(k, String(v)); },
        removeItem(k) { storage.delete(k); },
    };
    const toasts = [];
    const requests = [];

    const fetchWrapper = async (url, opts = {}) => {
        const method = (opts.method || 'GET').toUpperCase();
        requests.push({ method, url, body: opts.body });
        if (customFetch) {
            return await customFetch(url, opts, method);
        }
        return { ok: true, status: 200, json: async () => ({}) };
    };

    const windowObj = {
        innerWidth: 1280,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        t: (key) => EN_STRINGS[key] || key,
        omlxToast: (type, message, options = {}) => {
            toasts.push({ type, message, options });
        },
        omlxConfirm: async () => true,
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
        marked: { use() {}, parse: (s) => s, Renderer: class {} },
        markedHighlight: { markedHighlight: (opts) => opts },
        hljs: { getLanguage: () => null, highlight: (s) => ({ value: s }), highlightAuto: (s) => ({ value: s }) },
        DOMPurify: { sanitize: (s) => s },
        fetch: fetchWrapper,
    };

    vm.createContext(context);
    vm.runInContext(CHAT_SCRIPT, context);
    const app = context.chatApp();
    app.$nextTick = (cb) => { if (typeof cb === 'function') cb(); };
    app.$refs = { messageInput: { focus() {}, style: {} } };
    app.chatHistoryPending = false;
    app.ensureSessionModelSettings = async () => true;
    app.loadModelCapabilities = async () => true;
    app.scheduleEnhanceMessages = () => {};
    app.ensureStatsPollingForCurrentChat = () => {};
    app.stopStatsPollingIfIdle = () => {};
    app.computeTimelineDots = () => {};
    app.computeTimelineActive = () => {};
    return { app, toasts, requests, storage };
}

test('Requirement 1 & 2: failed GET /admin/api/chats/{chatId} keeps active chat intact, never sends PUT, and Retry recovers', async () => {
    let failLoad = true;
    const savedChat = {
        id: 'chat_saved',
        title: 'Saved Chat',
        model: 'Qwen3-32B',
        messages: [{ id: 'm1', role: 'user', content: 'Important message' }],
    };
    const { app, requests } = createChatHarness(async (url, opts, method) => {
        if (url === '/admin/api/chats/chat_saved' && method === 'GET') {
            if (failLoad) {
                return {
                    ok: false,
                    status: 503,
                    json: async () => ({ detail: 'Chat storage unavailable' }),
                };
            }
            return { ok: true, status: 200, json: async () => savedChat };
        }
        if (method === 'PUT') {
            return { ok: true, status: 200, json: async () => JSON.parse(opts.body) };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    // Active hydrated chat currently open
    app.currentChatId = 'chat_active';
    app.chatSessions.chat_active = {
        messages: [{ id: 'a1', role: 'user', content: 'Active turn' }],
        model: 'Qwen3-32B',
        systemPrompt: '',
        activeProfile: null,
        modelSettings: null,
        speculativeEngine: null,
        speculativeDraftModel: null,
        modelSettingsByModel: {},
        hydrated: true,
    };
    app.messages = app.chatSessions.chat_active.messages;
    app.chatHistory = [
        { id: 'chat_active', title: 'Active', model: 'Qwen3-32B', updatedAt: '2026-01-02T00:00:00Z' },
        { id: 'chat_saved', title: 'Saved Chat', model: 'Qwen3-32B', updatedAt: '2026-01-01T00:00:00Z' },
    ];

    const loaded = await app.loadChat('chat_saved');
    assert.equal(loaded, false);
    assert.equal(app.currentChatId, 'chat_active');
    assert.equal(app.messages.length, 1);
    assert.equal(app.messages[0].content, 'Active turn');
    assert.equal(app.chatSessions.chat_saved, undefined);
    assert.equal(app.chatLoadFailedId, 'chat_saved');
    assert.equal(app.chatLoadError, 'Chat storage unavailable');

    // No PUT should ever be sent for chat_saved
    const savedPuts = requests.filter(r => r.method === 'PUT' && r.url.includes('chat_saved'));
    assert.equal(savedPuts.length, 0);

    // Defense-in-depth: even if saveCurrentChat is called for an unhydrated chat, no PUT is sent
    app.saveCurrentChat('chat_saved');
    const unhydratedSession = app.getChatSession('chat_saved', true);
    assert.equal(unhydratedSession.hydrated, false);
    app.saveCurrentChat('chat_saved');
    assert.equal(requests.filter(r => r.method === 'PUT' && r.url.includes('chat_saved')).length, 0);

    // Retry once server recovers
    failLoad = false;
    const retried = await app.retryLoadChat();
    assert.equal(retried, true);
    assert.equal(app.currentChatId, 'chat_saved');
    assert.equal(app.messages.length, 1);
    assert.equal(app.messages[0].content, 'Important message');
    assert.equal(app.chatSessions.chat_saved.hydrated, true);
    assert.equal(app.chatLoadError, '');
    assert.equal(app.chatLoadFailedId, null);
});

test('Requirement 3: failed GET /admin/api/chats sets chatHistoryError and retry clears it', async () => {
    let failHistory = true;
    const { app } = createChatHarness(async (url, opts, method) => {
        if (url === '/admin/api/chats' && method === 'GET') {
            if (failHistory) {
                return {
                    ok: false,
                    status: 503,
                    json: async () => ({ detail: 'Chat storage unavailable' }),
                };
            }
            return {
                ok: true,
                status: 200,
                json: async () => ({
                    chats: [{ id: 'c1', title: 'Restored Chat', updatedAt: '2026-01-01T00:00:00Z' }],
                }),
            };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    await app.loadChatHistory();
    assert.equal(app.chatHistoryError, 'Chat storage unavailable');
    assert.equal(app.chatHistory.length, 0);
    assert.equal(app.chatHistoryLoading, false);

    // Retry succeeds
    failHistory = false;
    await app.loadChatHistory();
    assert.equal(app.chatHistoryError, '');
    assert.equal(app.chatHistory.length, 1);
    assert.equal(app.chatHistory[0].id, 'c1');
});

test('Requirement 4: failed POST /admin/api/chats/import keeps legacy localStorage payload and retry imports it', async () => {
    let failImport = true;
    const legacyChats = [
        { id: 'legacy_1', title: 'Legacy', messages: [{ id: 'm1', role: 'user', content: 'hi' }] },
    ];
    const { app, storage } = createChatHarness(
        async (url, opts, method) => {
            if (url === '/admin/api/chats/import' && method === 'POST') {
                if (failImport) {
                    return {
                        ok: false,
                        status: 503,
                        json: async () => ({ detail: 'Chat storage unavailable' }),
                    };
                }
                return { ok: true, status: 200, json: async () => ({ imported: 1, chats: legacyChats }) };
            }
            if (url === '/admin/api/chats' && method === 'GET') {
                return {
                    ok: true,
                    status: 200,
                    json: async () => ({ chats: failImport ? [] : [{ id: 'legacy_1', title: 'Legacy' }] }),
                };
            }
            return { ok: true, status: 200, json: async () => ({}) };
        },
        { initialStorage: { omlx_chat_history: JSON.stringify(legacyChats) } },
    );

    await app.loadChatHistory();
    assert.equal(app.legacyMigrationError, 'Chat storage unavailable');
    assert.ok(storage.has('omlx_chat_history'), 'legacy payload must remain in localStorage on failure');

    failImport = false;
    await app.retryLegacyMigration();
    assert.equal(app.legacyMigrationError, '');
    assert.equal(storage.has('omlx_chat_history'), false, 'legacy payload removed after successful import');
    assert.equal(app.chatHistory.length, 1);
    assert.equal(app.chatHistory[0].id, 'legacy_1');
});

test('Requirement 5: failed DELETE /admin/api/chats/{chatId} and DELETE /admin/api/chats preserve local state and toast error', async () => {
    const { app, toasts } = createChatHarness(async (url, opts, method) => {
        if (method === 'DELETE') {
            return { ok: false, status: 503, json: async () => ({ detail: 'Chat storage unavailable' }) };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    app.currentChatId = 'c1';
    app.chatSessions.c1 = { messages: [{ id: 'm1', role: 'user', content: 'keep me' }], hydrated: true };
    app.messages = app.chatSessions.c1.messages;
    app.chatHistory = [
        { id: 'c1', title: 'First', updatedAt: '2026-01-02T00:00:00Z' },
        { id: 'c2', title: 'Second', updatedAt: '2026-01-01T00:00:00Z' },
    ];

    const delOk = await app.deleteChat('c1', { skipConfirm: true });
    assert.equal(delOk, false);
    assert.equal(app.chatHistory.length, 2);
    assert.equal(app.currentChatId, 'c1');
    assert.ok(app.chatSessions.c1);
    assert.equal(toasts[toasts.length - 1].type, 'error');
    assert.equal(toasts[toasts.length - 1].message, EN_STRINGS['chat.toast.delete_chat_failed']);

    const clearOk = await app.clearAllHistory();
    assert.equal(clearOk, false);
    assert.equal(app.chatHistory.length, 2);
    assert.equal(app.currentChatId, 'c1');
    assert.ok(app.chatSessions.c1);
    assert.equal(toasts[toasts.length - 1].type, 'error');
    assert.equal(toasts[toasts.length - 1].message, EN_STRINGS['chat.toast.clear_history_failed']);
});

test('Requirement 6: failed PATCH /admin/api/chats/{chatId} rolls back rename, pin, and model settings with error toast', async () => {
    const { app, toasts } = createChatHarness(async (url, opts, method) => {
        if (method === 'PATCH') {
            return { ok: false, status: 503, json: async () => ({ detail: 'Chat storage unavailable' }) };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    app.currentChatId = 'c1';
    app.currentModel = 'Qwen3-32B';
    app.modelSettings = { ...app.defaultModelSettings(), temperature: 0.7 };
    app.chatSessions.c1 = {
        messages: [],
        model: 'Qwen3-32B',
        systemPrompt: 'orig prompt',
        activeProfile: null,
        modelSettings: { ...app.defaultModelSettings(), temperature: 0.7 },
        speculativeEngine: null,
        speculativeDraftModel: null,
        modelSettingsByModel: {},
        hydrated: true,
    };
    app.chatHistory = [
        {
            id: 'c1',
            title: 'Original Title',
            manualTitle: false,
            pinned: false,
            model: 'Qwen3-32B',
            systemPrompt: 'orig prompt',
            activeProfile: null,
            modelSettings: { ...app.defaultModelSettings(), temperature: 0.7 },
            speculativeEngine: null,
            speculativeDraftModel: null,
            modelSettingsByModel: {},
            updatedAt: '2026-01-01T00:00:00Z',
        },
    ];

    // Rename rollback
    app.renameDraft = 'New Title';
    await app.saveRenamedChat('c1');
    assert.equal(app.chatHistory[0].title, 'Original Title');
    assert.equal(app.chatHistory[0].manualTitle, false);
    assert.equal(toasts[toasts.length - 1].message, EN_STRINGS['chat.toast.rename_chat_failed']);

    // Pin rollback
    await app.togglePinChat('c1');
    assert.equal(app.chatHistory[0].pinned, false);
    assert.equal(toasts[toasts.length - 1].message, EN_STRINGS['chat.toast.pin_chat_failed']);

    // Settings rollback
    app.modelSettings.temperature = 1.4;
    await app.persistChatSettingsToHistory('c1');
    assert.equal(app.chatHistory[0].modelSettings.temperature, 0.7);
    assert.equal(app.chatSessions.c1.modelSettings.temperature, 0.7);
    assert.equal(app.modelSettings.temperature, 0.7);
    assert.equal(toasts[toasts.length - 1].message, EN_STRINGS['chat.toast.settings_save_failed']);
});

test('Requirement 7: uploadAttachmentDataUrl and persistChatToServer surface 413/400/503 detail, sanitize paths, and avoid browser storage copy', async () => {
    let attachmentResponse = {
        ok: false,
        status: 413,
        json: async () => ({ detail: 'Attachment exceeds maximum allowed size (10485760 bytes)' }),
    };
    let putResponse = {
        ok: false,
        status: 500,
        json: async () => ({ detail: 'Traceback (most recent call last): File "/app/omlx/chat_store.py"' }),
    };

    const { app, toasts } = createChatHarness(async (url, opts, method) => {
        if (url === '/admin/api/chats/attachments' && method === 'POST') {
            return attachmentResponse;
        }
        if (url.startsWith('/admin/api/chats/') && method === 'PUT') {
            return putResponse;
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    const liveMessages = [
        {
            id: 'u1',
            role: 'user',
            content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }],
        },
    ];

    // 413 attachment size limit detail is surfaced directly
    await app.persistChatToServer({ id: 'c1', messages: [] }, liveMessages);
    assert.equal(toasts[toasts.length - 1].type, 'error');
    assert.equal(
        toasts[toasts.length - 1].message,
        'Attachment exceeds maximum allowed size (10485760 bytes)',
    );
    assert.equal(toasts[toasts.length - 1].message.toLowerCase().includes('browser storage'), false);

    // 400 unsupported MIME type detail is surfaced directly
    attachmentResponse = {
        ok: false,
        status: 400,
        json: async () => ({ detail: 'Attachment MIME type does not match data URL' }),
    };
    await app.persistChatToServer({ id: 'c1', messages: [] }, liveMessages);
    assert.equal(toasts[toasts.length - 1].message, 'Attachment MIME type does not match data URL');

    // 500 or leaked traceback/path falls back to localized server-storage copy
    await app.persistChatToServer({ id: 'c1', messages: [] }, null);
    assert.equal(toasts[toasts.length - 1].message, EN_STRINGS['chat.toast.history_save_failed']);
    assert.equal(EN_STRINGS['chat.toast.history_save_failed'].toLowerCase().includes('browser storage'), false);

    // 400 with internal file path is sanitized away to fallback copy
    putResponse = {
        ok: false,
        status: 400,
        json: async () => ({ detail: 'Failed reading /Users/dev/secret/db.sqlite' }),
    };
    await app.persistChatToServer({ id: 'c1', messages: [] }, null);
    assert.equal(toasts[toasts.length - 1].message, EN_STRINGS['chat.toast.history_save_failed']);
});
