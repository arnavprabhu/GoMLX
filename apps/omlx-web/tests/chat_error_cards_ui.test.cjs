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

function createChatHarness(fetchImpl = null, serverChats = new Map()) {
    const storage = new Map();
    const localStorage = {
        getItem(k) { return storage.has(k) ? storage.get(k) : null; },
        setItem(k, v) { storage.set(k, String(v)); },
        removeItem(k) { storage.delete(k); },
    };
    const wrappedFetch = async (url, opts = {}) => {
        if (typeof url === 'string' && url.startsWith('/admin/api/chats')) {
            const method = (opts.method || 'GET').toUpperCase();
            const okJson = (data) => ({ ok: true, status: 200, json: async () => data });
            if (url === '/admin/api/chats' && method === 'GET') {
                return okJson({
                    chats: [...serverChats.values()].map(({ messages, ...meta }) => meta),
                });
            }
            if (url.startsWith('/admin/api/chats/') && method === 'GET') {
                const id = decodeURIComponent(url.slice('/admin/api/chats/'.length));
                const found = serverChats.get(id);
                return found ? okJson(found) : { ok: false, status: 404, json: async () => ({}) };
            }
            if (url.startsWith('/admin/api/chats/') && method === 'PUT') {
                const id = decodeURIComponent(url.slice('/admin/api/chats/'.length));
                const body = JSON.parse(opts.body || '{}');
                serverChats.set(id, { ...body, id });
                return okJson(serverChats.get(id));
            }
            if (url.startsWith('/admin/api/chats/') && method === 'PATCH') {
                const id = decodeURIComponent(url.slice('/admin/api/chats/'.length));
                const cur = serverChats.get(id);
                if (!cur) return { ok: false, status: 404, json: async () => ({}) };
                const body = JSON.parse(opts.body || '{}');
                serverChats.set(id, { ...cur, ...body });
                return okJson(serverChats.get(id));
            }
            if (url.startsWith('/admin/api/chats/') && method === 'DELETE') {
                const id = decodeURIComponent(url.slice('/admin/api/chats/'.length));
                serverChats.delete(id);
                return okJson({ success: true });
            }
        }
        if (fetchImpl) return fetchImpl(url, opts);
        throw new Error('unexpected fetch: ' + url);
    };
    const windowObj = {
        innerWidth: 1280,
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
        marked: { use() {}, parse: (s) => s, Renderer: class {} },
        markedHighlight: { markedHighlight: (opts) => opts },
        hljs: { getLanguage: () => null, highlight: (s) => ({ value: s }), highlightAuto: (s) => ({ value: s }) },
        DOMPurify: { sanitize: (s) => s },
        fetch: wrappedFetch,
    };
    vm.createContext(context);
    vm.runInContext(CHAT_SCRIPT, context);
    const app = context.chatApp();
    app.chatHistoryPending = false;
    app.availableModels = [{ id: 'Qwen3-32B-4bit', name: 'Qwen3-32B-4bit' }];
    app.currentModel = 'Qwen3-32B-4bit';
    app.currentChatId = 'chat-1';
    app.startPrefillPolling = () => {};
    app.stopPrefillPolling = () => {};
    app.startStatsPolling = () => {};
    app.stopStatsPollingIfIdle = () => {};
    app.ensureStatsPollingForCurrentChat = () => {};
    app.scheduleEnhanceMessages = () => {};
    app.scrollToBottom = () => {};
    app.forceScrollToBottom = () => {};
    app.getApiKey = () => 'test-key';
    return { app, context, storage, serverChats };
}

function makeSseResponse(frames, status = 200) {
    const encoder = new TextEncoder();
    const chunks = frames.map(f => encoder.encode(f));
    let idx = 0;
    return {
        ok: status >= 200 && status < 300,
        status,
        body: {
            getReader() {
                return {
                    async read() {
                        if (idx >= chunks.length) return { done: true, value: undefined };
                        return { done: false, value: chunks[idx++] };
                    },
                    async cancel() {},
                };
            },
        },
        async text() { return frames.join(''); },
    };
}

function toHost(value) {
    return JSON.parse(JSON.stringify(value));
}

function makeErrorResponse(status, body) {
    const text = typeof body === 'string' ? body : JSON.stringify(body);
    return {
        ok: false,
        status,
        async text() { return text; },
    };
}

test('parseStructuredError handles 400/401/404/500 OpenAI, prefill-memory, and FastAPI detail envelopes', () => {
    const { app } = createChatHarness();

    const prefill = app.parseStructuredError(JSON.stringify({
        type: 'error',
        error: {
            message: 'Prompt exceeds memory guard limit (estimated 18.4 GB > 16.0 GB limit).',
            type: 'invalid_request_error',
            param: null,
            code: 'prefill_memory_exceeded',
            omlx_code: 'prefill_memory_exceeded',
            estimated_bytes: 19756849561,
            limit_bytes: 17179869184,
        },
    }), 400);
    assert.equal(prefill.message, 'Prompt exceeds memory guard limit (estimated 18.4 GB > 16.0 GB limit).');
    assert.equal(prefill.status, 400);
    assert.equal(prefill.code, 'prefill_memory_exceeded');
    assert.equal(prefill.omlxCode, 'prefill_memory_exceeded');
    assert.equal(app.errorBadgeLabel(prefill), 'HTTP 400');
    assert.ok(prefill.raw.includes('prefill_memory_exceeded'));

    const unauth = app.parseStructuredError(JSON.stringify({
        error: { message: 'Invalid API key', type: 'authentication_error', code: 'invalid_api_key' },
    }), 401);
    assert.equal(unauth.message, 'Invalid API key');
    assert.equal(unauth.status, 401);
    assert.equal(unauth.code, 'invalid_api_key');

    const notFound = app.parseStructuredError(JSON.stringify({ detail: 'Model not found' }), 404);
    assert.equal(notFound.message, 'Model not found');
    assert.equal(notFound.status, 404);
    assert.equal(app.errorBadgeLabel(notFound), 'HTTP 404');

    const serverErr = app.parseStructuredError(JSON.stringify({
        error: { message: 'Internal engine failure', type: 'server_error' },
    }), 500);
    assert.equal(serverErr.message, 'Internal engine failure');
    assert.equal(serverErr.status, 500);
});

test('HTTP 400 failure stores structured _error without polluting content or subsequent API payloads', async () => {
    const capturedPayloads = [];
    let callCount = 0;
    const { app } = createChatHarness(async (url, init) => {
        if (url !== '/v1/chat/completions') {
            return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
        }
        capturedPayloads.push(JSON.parse(init.body));
        callCount += 1;
        if (callCount === 1) {
            return makeErrorResponse(400, {
                type: 'error',
                error: {
                    message: 'Prompt exceeds memory guard limit (estimated 18.4 GB > 16.0 GB limit).',
                    type: 'invalid_request_error',
                    code: 'prefill_memory_exceeded',
                    omlx_code: 'prefill_memory_exceeded',
                },
            });
        }
        return makeSseResponse([
            'data: {"choices":[{"delta":{"content":"Clean follow-up answer"}}]}\n\n',
            'data: [DONE]\n\n',
        ]);
    });

    const session = app.getChatSession('chat-1', true);
    session.messages.push({ id: 'u1', role: 'user', content: 'Summarize distributed KV cache.' });
    app.messages = session.messages;

    await app.streamResponse({ chatId: 'chat-1', model: 'Qwen3-32B-4bit', systemPrompt: '' }, 0);

    assert.equal(session.messages.length, 2);
    const failed = session.messages[1];
    assert.equal(failed.role, 'assistant');
    assert.equal(failed.content, '');
    assert.equal(failed._error.status, 400);
    assert.equal(failed._error.omlxCode, 'prefill_memory_exceeded');
    assert.equal(failed._error.message, 'Prompt exceeds memory guard limit (estimated 18.4 GB > 16.0 GB limit).');
    assert.equal(app.isErrorOnlyMessage(failed), true);
    assert.equal(app.getTurnVariantsAt(session.messages, 0).length, 0);

    // Follow-up turn must not send the failed assistant entry to /v1/chat/completions
    session.messages.push({ id: 'u2', role: 'user', content: 'Try a shorter summary.' });
    await app.streamResponse({ chatId: 'chat-1', model: 'Qwen3-32B-4bit', systemPrompt: '' }, 0);

    assert.equal(capturedPayloads.length, 2);
    const followUpMessages = capturedPayloads[1].messages;
    assert.deepEqual(
        toHost(followUpMessages.map(m => ({ role: m.role, content: m.content }))),
        [
            { role: 'user', content: 'Summarize distributed KV cache.' },
            { role: 'user', content: 'Try a shorter summary.' },
        ],
    );
});

test('mid-stream SSE error frame keeps partial output separate from _error and Retry replaces failed entry', async () => {
    let callCount = 0;
    const { app } = createChatHarness(async (url) => {
        if (url !== '/v1/chat/completions') {
            return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
        }
        callCount += 1;
        if (callCount === 1) {
            return makeSseResponse([
                'data: {"choices":[{"delta":{"content":"Partial output so far."}}]}\n\n',
                'data: {"type":"error","error":{"message":"Prefill aborted due to memory pressure","omlx_code":"prefill_memory_aborted","code":"prefill_memory_aborted"}}\n\n',
            ]);
        }
        return makeSseResponse([
            'data: {"choices":[{"delta":{"content":"Fresh complete reply."}}]}\n\n',
            'data: [DONE]\n\n',
        ]);
    });

    const session = app.getChatSession('chat-1', true);
    session.messages.push({ id: 'u1', role: 'user', content: 'Explain paged KV blocks.' });
    app.messages = session.messages;

    await app.streamResponse({ chatId: 'chat-1', model: 'Qwen3-32B-4bit', systemPrompt: '' }, 0);

    assert.equal(session.messages.length, 2);
    const failed = session.messages[1];
    assert.equal(failed.content, 'Partial output so far.');
    assert.equal(app.hasPartialAssistantContent(failed), true);
    assert.equal(app.isErrorOnlyMessage(failed), false);
    assert.equal(failed._error.message, 'Prefill aborted due to memory pressure');
    assert.equal(failed._error.omlxCode, 'prefill_memory_aborted');
    assert.equal(failed._error.status, null);
    assert.equal(app.errorBadgeLabel(failed._error), 'prefill_memory_aborted');

    // Retry removes the failed entry and streams a fresh reply
    await app.retryFailedMessage(1);
    assert.equal(session.messages.length, 2);
    assert.equal(session.messages[1].content, 'Fresh complete reply.');
    assert.equal(session.messages[1]._error, undefined);
});

test('dismissErrorMessage removes only the failed entry without deleting earlier valid turns', () => {
    const { app } = createChatHarness();
    const session = app.getChatSession('chat-1', true);
    session.messages.push(
        { id: 'u1', role: 'user', content: 'First question' },
        { id: 'a1', role: 'assistant', content: 'First valid answer', model: 'Qwen3-32B-4bit' },
        { id: 'u2', role: 'user', content: 'Second question' },
        {
            id: 'a2',
            role: 'assistant',
            content: '',
            model: 'Qwen3-32B-4bit',
            _error: { message: 'Server error', status: 500, code: null, omlxCode: null, type: 'server_error', raw: null },
        },
    );
    app.messages = session.messages;

    app.dismissErrorMessage(3);
    assert.deepEqual(
        toHost(session.messages.map(m => m.id)),
        ['u1', 'a1', 'u2'],
    );
    assert.equal(app.canResendUserMessage(2), true);
    assert.equal(app.canResendUserMessage(0), false);
});

test('early abort before first token exposes Resend on user message and resendUserMessage restarts generation', async () => {
    let callCount = 0;
    const { app } = createChatHarness(async (url) => {
        if (url !== '/v1/chat/completions') {
            return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
        }
        callCount += 1;
        if (callCount === 1) {
            const abortErr = new Error('The operation was aborted');
            abortErr.name = 'AbortError';
            throw abortErr;
        }
        return makeSseResponse([
            'data: {"choices":[{"delta":{"content":"Recovered reply"}}]}\n\n',
            'data: [DONE]\n\n',
        ]);
    });

    const session = app.getChatSession('chat-1', true);
    session.messages.push({ id: 'u1', role: 'user', content: 'Hello before abort' });
    app.messages = session.messages;

    await app.streamResponse({ chatId: 'chat-1', model: 'Qwen3-32B-4bit', systemPrompt: '' }, 0);

    assert.equal(session.messages.length, 1);
    assert.equal(app.canResendUserMessage(0), true);

    await app.resendUserMessage(0);
    assert.equal(session.messages.length, 2);
    assert.equal(session.messages[1].content, 'Recovered reply');
    assert.equal(app.canResendUserMessage(0), false);
});

test('failed transcription entries keep _transcription=true and block retryFailedMessage', async () => {
    let fetchCalls = 0;
    const { app } = createChatHarness(async () => {
        fetchCalls += 1;
        return makeErrorResponse(500, { error: { message: 'ASR engine crashed' } });
    });

    const session = app.getChatSession('chat-1', true);
    session.messages.push({
        id: 'u-audio',
        role: 'user',
        content: '[audio] clip.wav',
        _audio: { filename: 'clip.wav', size: 1024 },
    });
    app.messages = session.messages;

    await app.streamTranscription({
        chatId: 'chat-1',
        model: 'whisper-large',
        file: new Blob(['fake']),
        filename: 'clip.wav',
    });

    assert.equal(fetchCalls, 1);
    assert.equal(session.messages.length, 2);
    const failed = session.messages[1];
    assert.equal(failed._transcription, true);
    assert.equal(failed._error.message, 'ASR engine crashed');
    assert.equal(failed._error.status, 500);
    assert.equal(app.canResendUserMessage(0), false);

    // Retrying a failed transcription must be a no-op
    await app.retryFailedMessage(1);
    assert.equal(fetchCalls, 1);
    assert.equal(session.messages.length, 2);
});

test('structured error cards survive server reload without polluting API context', async () => {
    const sharedServerChats = new Map();
    const { app } = createChatHarness(null, sharedServerChats);
    const session = app.getChatSession('chat-1', true);
    session.messages.push(
        { id: 'u1', role: 'user', content: 'Prompt that failed' },
        {
            id: 'e1',
            role: 'assistant',
            content: '',
            model: 'Qwen3-32B-4bit',
            _error: {
                message: 'Out of memory',
                status: 400,
                code: 'prefill_memory_exceeded',
                omlxCode: 'prefill_memory_exceeded',
                type: 'invalid_request_error',
                raw: '{"error":{"message":"Out of memory"}}',
            },
        },
    );
    app.messages = session.messages;
    app.saveCurrentChat('chat-1', session.messages, 'Qwen3-32B-4bit', '');
    await Promise.all(Object.values(app._chatSaveChains));

    // Reload into a fresh app instance sharing the same server store
    const reloaded = createChatHarness(null, sharedServerChats);
    await reloaded.app.loadChatHistory();
    await reloaded.app.loadChat('chat-1');
    const saved = reloaded.app.chatHistory.find(c => c.id === 'chat-1');
    const reloadedSession = reloaded.app.getChatSession('chat-1', false);
    assert.ok(saved, 'Saved chat must exist after reload');
    assert.equal(reloadedSession.messages[1]._error.message, 'Out of memory');
    assert.equal(reloadedSession.messages[1]._error.status, 400);

    // Next turn API payload excludes the persisted _error message
    const apiMessages = reloaded.app.buildMessagesForApi([
        ...reloadedSession.messages,
        { id: 'u2', role: 'user', content: 'Next prompt' },
    ], '');
    assert.deepEqual(
        toHost(apiMessages.map(m => ({ role: m.role, content: m.content }))),
        [
            { role: 'user', content: 'Prompt that failed' },
            { role: 'user', content: 'Next prompt' },
        ],
    );
});

test('attachment classification, size formatting, and UTF-8 prefix sniffing accept code/data and reject binary/xlsx', async () => {
    const { app, context } = createChatHarness();
    const toasts = [];
    context.window.omlxToast = (level, msg) => toasts.push({ level, msg });
    context.FileReader = class {
        readAsDataURL(file) {
            this.result = `data:${file.type || 'text/plain'};base64,ZHVtbXk=`;
            if (this.onload) this.onload({ target: { result: this.result } });
        }
    };

    assert.deepEqual(toHost(app.classifyDocumentAttachment('server.py')), { category: 'code', badge: 'PY' });
    assert.deepEqual(toHost(app.classifyDocumentAttachment('metrics.csv')), { category: 'data', badge: 'CSV' });
    assert.deepEqual(toHost(app.classifyDocumentAttachment('Dockerfile')), { category: 'code', badge: 'TEXT' });
    assert.deepEqual(toHost(app.classifyDocumentAttachment('architecture.pdf')), { category: 'document', badge: 'PDF' });
    assert.equal(app.formatAttachmentSize(512), '512 B');
    assert.equal(app.formatAttachmentSize(14 * 1024), '14 KB');
    assert.equal(app.formatAttachmentSize(1258291), '1.2 MB');

    const makeFakeFile = (name, bytes, type = '') => {
        const buf = bytes instanceof Uint8Array ? bytes : new TextEncoder().encode(bytes);
        return {
            name,
            type,
            size: buf.byteLength,
            slice(start, end) {
                const sub = buf.subarray(start, end);
                return {
                    async arrayBuffer() {
                        return sub.buffer.slice(sub.byteOffset, sub.byteOffset + sub.byteLength);
                    },
                };
            },
        };
    };

    // Valid UTF-8 code, CSV, extensionless Dockerfile, and PDF document
    await app.loadDocumentFile(makeFakeFile('server.py', 'def ok():\n    return 1\n', 'text/x-python'));
    await app.loadDocumentFile(makeFakeFile('metrics.csv', 'a,b\n1,2\n', 'text/csv'));
    await app.loadDocumentFile(makeFakeFile('Dockerfile', 'FROM alpine:3.20\n', ''));
    await app.loadDocumentFile(makeFakeFile('architecture.pdf', new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x00]), 'application/pdf'));

    assert.equal(app.uploadDocuments.length, 4);
    assert.deepEqual(
        toHost(app.uploadDocuments.map(d => ({ filename: d.filename, category: d.category, badge: d.badge }))),
        [
            { filename: 'server.py', category: 'code', badge: 'PY' },
            { filename: 'metrics.csv', category: 'data', badge: 'CSV' },
            { filename: 'Dockerfile', category: 'code', badge: 'TEXT' },
            { filename: 'architecture.pdf', category: 'document', badge: 'PDF' },
        ],
    );

    // Reject spreadsheet (.xlsx) and binary file with NUL bytes / invalid UTF-8
    await app.loadDocumentFile(makeFakeFile('budget.xlsx', '1,2,3', ''));
    await app.loadDocumentFile(makeFakeFile('compiled.bin', new Uint8Array([0x7f, 0x45, 0x4c, 0x46, 0x00, 0x01]), 'application/octet-stream'));
    await app.loadDocumentFile(makeFakeFile('broken.py', new Uint8Array([0xff, 0xfe, 0xfd]), ''));

    assert.equal(app.uploadDocuments.length, 4);
    assert.equal(toasts.length, 3);
    assert.ok(toasts[0].msg.includes('.xlsx'));
    assert.ok(toasts[1].msg.toLowerCase().includes('binary'));
    assert.ok(toasts[2].msg.toLowerCase().includes('binary'));

    // Multibyte UTF-8 character straddling the 8 KiB prefix boundary must still pass
    const emojiPrefix = 'a'.repeat(8190) + '🚀' + 'b'.repeat(50);
    assert.equal(await app.sniffFilePrefixUtf8(makeFakeFile('unicode.txt', emojiPrefix, 'text/plain')), true);

    // A complete 2-, 3- or 4-byte character ending exactly at the 8 KiB boundary is kept
    const boundaryFile = (char, padding) => makeFakeFile('unicode.txt', 'a'.repeat(padding) + char + 'b'.repeat(50), 'text/plain');
    assert.equal(await app.sniffFilePrefixUtf8(boundaryFile('é', 8190)), true);
    assert.equal(await app.sniffFilePrefixUtf8(boundaryFile('€', 8189)), true);
    assert.equal(await app.sniffFilePrefixUtf8(boundaryFile('🚀', 8188)), true);
});

test('openApiKeyModal clears apiKeyDismissed and focuses apiKeyInput', () => {
    const { app } = createChatHarness();
    let focused = false;
    app.apiKeyDismissed = true;
    app.$nextTick = (cb) => cb();
    app.$refs = { apiKeyInput: { focus() { focused = true; } } };

    app.openApiKeyModal();

    assert.equal(app.apiKeyDismissed, false);
    assert.equal(focused, true);
});

test('handleUnauthorized clears key, reopens modal even when apiKeySet is already false, and preserves chat', () => {
    const { app, storage } = createChatHarness();
    storage.set('omlx_chat_api_key', 'expired-key');
    app.apiKeySet = false;
    app.apiKeyDismissed = true;
    app.modelsRefreshError = 'stale warning';
    app.messages = [{ id: 'u1', role: 'user', content: 'Keep this conversation' }];
    app.currentChatId = 'chat-42';

    app.handleUnauthorized('Token expired');

    assert.equal(storage.has('omlx_chat_api_key'), false);
    assert.equal(app.apiKeySet, false);
    assert.equal(app.apiKeyDismissed, false);
    assert.equal(app.apiKeyError, 'Token expired');
    assert.equal(app.modelsRefreshError, '');
    assert.equal(app.currentChatId, 'chat-42');
    assert.equal(app.messages.length, 1);
    assert.equal(app.messages[0].content, 'Keep this conversation');
});

test('HTTP 401 in loadModels, streamResponse, and streamTranscription invokes handleUnauthorized and preserves messages', async () => {
    // 1. loadModels() 401
    {
        const { app, storage } = createChatHarness(async (url) => {
            if (url === '/v1/models') {
                return makeErrorResponse(401, { error: { message: 'Invalid API key' } });
            }
            return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
        });
        storage.set('omlx_chat_api_key', 'bad-key');
        app.apiKeySet = true;
        app.apiKeyDismissed = true;
        app.messages = [{ id: 'u1', role: 'user', content: 'Active chat turn' }];
        app.currentChatId = 'chat-1';

        await app.loadModels();

        assert.equal(storage.has('omlx_chat_api_key'), false);
        assert.equal(app.apiKeySet, false);
        assert.equal(app.apiKeyDismissed, false);
        assert.equal(app.apiKeyError, EN_STRINGS['chat.error.incorrect_api_key']);
        assert.equal(app.currentChatId, 'chat-1');
        assert.equal(app.messages.length, 1);
    }

    // 2. streamResponse() 401
    {
        const { app, storage } = createChatHarness(async (url) => {
            if (url === '/v1/chat/completions') {
                return makeErrorResponse(401, { error: { message: 'Key rotated' } });
            }
            return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
        });
        storage.set('omlx_chat_api_key', 'rotated-key');
        app.apiKeySet = true;
        app.apiKeyDismissed = true;
        const session = app.getChatSession('chat-1', true);
        session.messages.push({ id: 'u1', role: 'user', content: 'Hello after rotation' });
        app.messages = session.messages;

        await app.streamResponse({ chatId: 'chat-1', model: 'Qwen3-32B-4bit', systemPrompt: '' }, 0);

        assert.equal(storage.has('omlx_chat_api_key'), false);
        assert.equal(app.apiKeySet, false);
        assert.equal(app.apiKeyDismissed, false);
        assert.equal(app.apiKeyError, 'Key rotated');
        assert.equal(app.currentChatId, 'chat-1');
        assert.equal(session.messages[0].content, 'Hello after rotation');
    }

    // 3. streamTranscription() 401
    {
        const { app, storage } = createChatHarness(async () => {
            return makeErrorResponse(401, { error: { message: 'Audio key expired' } });
        });
        storage.set('omlx_chat_api_key', 'expired-audio-key');
        app.apiKeySet = true;
        app.apiKeyDismissed = true;
        const session = app.getChatSession('chat-1', true);
        session.messages.push({
            id: 'u-audio',
            role: 'user',
            content: '[audio] clip.wav',
            _audio: { filename: 'clip.wav', size: 512 },
        });
        app.messages = session.messages;

        await app.streamTranscription({
            chatId: 'chat-1',
            model: 'whisper-large',
            file: new Blob(['fake']),
            filename: 'clip.wav',
        });

        assert.equal(storage.has('omlx_chat_api_key'), false);
        assert.equal(app.apiKeySet, false);
        assert.equal(app.apiKeyDismissed, false);
        assert.equal(app.apiKeyError, 'Audio key expired');
        assert.equal(app.currentChatId, 'chat-1');
        assert.equal(session.messages[0].id, 'u-audio');
    }
});

test('background loadModels failure preserves active model and sets modelsRefreshError, and retry clears it', async () => {
    let shouldFail = true;
    const { app } = createChatHarness(async (url) => {
        if (url === '/v1/models') {
            if (shouldFail) {
                throw new Error('Network disconnected');
            }
            return {
                ok: true,
                status: 200,
                json: async () => ({ data: [{ id: 'Qwen3-32B-4bit', owned_by: 'local' }] }),
                text: async () => '{}',
            };
        }
        if (url === '/v1/models/status') {
            return { ok: true, status: 200, json: async () => ({ models: [{ id: 'Qwen3-32B-4bit', model_type: 'llm' }] }) };
        }
        return { ok: true, status: 200, json: async () => ({ models: [], deployments: [], integrations: {} }) };
    });

    app.apiKeySet = true;
    app.modelsLoadState = 'ready';
    app.availableModels = [{ id: 'Qwen3-32B-4bit', name: 'Qwen3-32B-4bit' }];
    app.currentModel = 'Qwen3-32B-4bit';

    await app.loadModels({ background: true });

    assert.equal(app.currentModel, 'Qwen3-32B-4bit');
    assert.equal(app.availableModels.length, 1);
    assert.equal(app.modelsLoadState, 'ready');
    assert.equal(app.modelsRefreshError, 'Network disconnected');

    // Successful background retry clears modelsRefreshError
    shouldFail = false;
    await app.retryLoadModels({ background: true });
    assert.equal(app.modelsRefreshError, '');
    assert.equal(app.modelsLoadState, 'ready');
    assert.equal(app.currentModel, 'Qwen3-32B-4bit');

    // Background failure with no loaded model falls back to foreground error state
    shouldFail = true;
    app.availableModels = [];
    app.currentModel = null;
    await app.loadModels({ background: true });
    assert.equal(app.modelsLoadState, 'error');
    assert.equal(app.modelsLoadError, 'Network disconnected');
    assert.equal(app.modelsRefreshError, '');
});

test('saveApiKey verifies before dismissing modal, blocks concurrent submits, and runs post-auth loads on success', async () => {
    let resolveModels;
    let modelsCalls = 0;
    const { app, storage } = createChatHarness(async (url) => {
        if (url === '/v1/models') {
            modelsCalls += 1;
            return await new Promise((resolve) => {
                resolveModels = () => resolve({
                    ok: true,
                    status: 200,
                    json: async () => ({ data: [{ id: 'Qwen3-32B-4bit', owned_by: 'local' }] }),
                    text: async () => '{}',
                });
            });
        }
        if (url === '/v1/models/status') {
            return { ok: true, status: 200, json: async () => ({ models: [{ id: 'Qwen3-32B-4bit', model_type: 'llm' }] }) };
        }
        if (url === '/admin/api/models') {
            return { ok: true, status: 200, json: async () => ({ models: [{ id: 'Qwen3-32B-4bit', model_type: 'llm', mtp_compatible: false }] }) };
        }
        return { ok: true, status: 200, json: async () => ({ models: [], deployments: [], integrations: {} }) };
    });

    app.getApiKey = () => storage.get('omlx_chat_api_key') || '';
    app.apiKeySet = false;
    app.apiKeyDismissed = false;
    app.apiKeyInput = '  valid-secret-key  ';

    let historyCalls = 0;
    let mcpCalls = 0;
    app.loadChatHistory = () => { historyCalls += 1; };
    app.fetchMcpTools = () => { mcpCalls += 1; };

    const firstSubmit = app.saveApiKey();
    // Modal must remain open, verifying must be true, input preserved while in-flight
    assert.equal(app.apiKeyVerifying, true);
    assert.equal(app.apiKeySet, false);
    assert.equal(app.apiKeyInput, '  valid-secret-key  ');
    assert.equal(storage.get('omlx_chat_api_key'), 'valid-secret-key');

    // Second concurrent submit (e.g. double Enter) must be ignored
    await app.saveApiKey();
    assert.equal(modelsCalls, 1);

    resolveModels();
    await firstSubmit;

    assert.equal(app.apiKeyVerifying, false);
    assert.equal(app.apiKeySet, true);
    assert.equal(app.apiKeyDismissed, false);
    assert.equal(app.apiKeyInput, '');
    assert.equal(app.apiKeyError, '');
    assert.equal(storage.get('omlx_chat_api_key'), 'valid-secret-key');
    assert.equal(historyCalls, 1);
    assert.equal(mcpCalls, 1);
});

test('saveApiKey on 401 keeps modal open with preserved input, skips duplicate toast, and skips post-auth fetches', async () => {
    const { app, context, storage } = createChatHarness(async (url) => {
        if (url === '/v1/models') {
            return makeErrorResponse(401, { error: { message: 'Invalid API key' } });
        }
        return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
    });

    const toasts = [];
    context.window.omlxToast = (level, msg) => toasts.push({ level, msg });
    app.getApiKey = () => storage.get('omlx_chat_api_key') || '';
    app.apiKeySet = false;
    app.apiKeyDismissed = false;
    app.apiKeyInput = 'wrong-key-123';

    let historyCalls = 0;
    let mcpCalls = 0;
    app.loadChatHistory = () => { historyCalls += 1; };
    app.fetchMcpTools = () => { mcpCalls += 1; };

    await app.saveApiKey();

    assert.equal(app.apiKeyVerifying, false);
    assert.equal(app.apiKeySet, false);
    assert.equal(app.apiKeyDismissed, false);
    assert.equal(app.apiKeyInput, 'wrong-key-123');
    assert.equal(app.apiKeyError, EN_STRINGS['chat.error.incorrect_api_key']);
    assert.equal(storage.has('omlx_chat_api_key'), false);
    assert.equal(toasts.length, 0);
    assert.equal(historyCalls, 0);
    assert.equal(mcpCalls, 0);

    // Background 401 from chat streaming must still fire window.omlxToast
    app.handleUnauthorized('Session expired');
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0].level, 'error');
    assert.equal(toasts[0].msg, 'Session expired');
});

test('saveApiKey on non-401 error removes key, keeps modal open with modelsLoadError, preserves input, and skips post-auth fetches', async () => {
    const { app, storage } = createChatHarness(async (url) => {
        if (url === '/v1/models') {
            return makeErrorResponse(503, { error: { message: 'Backend unavailable' } });
        }
        return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
    });

    app.getApiKey = () => storage.get('omlx_chat_api_key') || '';
    app.apiKeySet = false;
    app.apiKeyDismissed = false;
    app.apiKeyInput = 'valid-but-server-down';

    let historyCalls = 0;
    let mcpCalls = 0;
    app.loadChatHistory = () => { historyCalls += 1; };
    app.fetchMcpTools = () => { mcpCalls += 1; };

    await app.saveApiKey();

    assert.equal(app.apiKeyVerifying, false);
    assert.equal(app.apiKeySet, false);
    assert.equal(app.apiKeyDismissed, false);
    assert.equal(app.apiKeyInput, 'valid-but-server-down');
    assert.equal(storage.has('omlx_chat_api_key'), false);
    assert.equal(app.apiKeyError, EN_STRINGS['chat.models_error_status'].replace('{status}', '503'));
    assert.equal(historyCalls, 0);
    assert.equal(mcpCalls, 0);
});

test('selectModel guards failed /admin/api/models loads without saving stale settings and clears error on retry or subsequent switch', async () => {
    let failAdminModels = true;
    const { app } = createChatHarness(async (url) => {
        if (url === '/admin/api/models') {
            if (failAdminModels) {
                return makeErrorResponse(500, { detail: 'Internal error' });
            }
            return {
                ok: true,
                status: 200,
                json: async () => ({
                    models: [
                        { id: 'Model-A', model_type: 'vlm', mtp_compatible: true, settings: { temperature: 0.9 } },
                        { id: 'Model-B', model_type: 'llm', mtp_compatible: false, settings: { temperature: 0.3, top_p: 0.8 } },
                    ],
                }),
            };
        }
        return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
    });

    app.availableModels = [
        { id: 'Model-A', name: 'Model-A' },
        { id: 'Model-B', name: 'Model-B' },
    ];
    app.currentModel = 'Model-A';
    const session = app.getChatSession('chat-1', true);
    session.model = 'Model-A';
    app.isVlm = true;
    app.isMtpCompatible = true;
    app.modelSettings = { ...app.defaultModelSettings(), temperature: 0.9, max_tokens: 4096 };
    app.speculativeEngine = 'mtp';
    app.speculativeDraftModel = 'draft-a';

    // Switch to Model-B while /admin/api/models is failing
    await app.selectModel('Model-B');

    assert.equal(app.currentModel, 'Model-B');
    assert.equal(app.isVlm, false);
    assert.equal(app.isMtpCompatible, false);
    assert.deepEqual(toHost(app.modelSettings), toHost(app.defaultModelSettings()));
    assert.equal(app.speculativeEngine, 'none');
    assert.equal(app.speculativeDraftModel, '');
    // Model-A's settings were saved, but stale settings must NOT be saved under Model-B
    assert.equal(session.modelSettingsByModel['Model-A'].modelSettings.temperature, 0.9);
    assert.equal(session.modelSettingsByModel['Model-B'], undefined);
    assert.equal(
        app.modelSwitchError,
        EN_STRINGS['chat.recovery.model_settings_failed_description'].replace('{model}', 'Model-B'),
    );

    // Retry once /admin/api/models recovers -> loads real Model-B defaults and clears modelSwitchError
    failAdminModels = false;
    await app.selectModel('Model-B');

    assert.equal(app.modelSwitchError, '');
    assert.equal(app.modelSettings.temperature, 0.3);
    assert.equal(app.modelSettings.top_p, 0.8);
    assert.equal(session.modelSettingsByModel['Model-B'].modelSettings.temperature, 0.3);
});

test('saveApiKey restores focus to apiKeyInput on 401/server failure and focuses messageInput on success', async () => {
    const commonSource = fs.readFileSync(
        path.join(__dirname, '..', 'omlx_web', 'static', 'js', 'common.js'),
        'utf8',
    );
    const makeControl = (name, { disabled = false } = {}) => ({
        name,
        isConnected: true,
        disabled,
        focusedCount: 0,
        focus() { this.focusedCount += 1; },
        matches(sel) { return sel === ':disabled' && this.disabled; },
        getAttribute() { return null; },
        closest() { return null; },
        getClientRects() { return [{}]; },
    });

    // 1. 401 failure focuses apiKeyInput on nextTick after apiKeyVerifying clears
    {
        const { app, context, storage } = createChatHarness(async (url) => {
            if (url === '/v1/models') {
                return makeErrorResponse(401, { error: { message: 'Invalid API key' } });
            }
            return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
        });
        vm.runInContext(commonSource, context);
        const apiKeyInput = makeControl('apiKeyInput');
        const messageInput = makeControl('messageInput');
        app.$refs = { apiKeyInput, messageInput };
        app.$nextTick = (cb) => cb();
        app.getApiKey = () => storage.get('omlx_chat_api_key') || '';
        app.apiKeySet = false;
        app.apiKeyDismissed = false;
        app.apiKeyInput = 'bad-key';

        await app.saveApiKey();

        assert.equal(app.apiKeyVerifying, false);
        assert.equal(apiKeyInput.focusedCount, 1);
        assert.equal(messageInput.focusedCount, 0);
    }

    // 2. Non-401 server failure focuses apiKeyInput on nextTick
    {
        const { app, context, storage } = createChatHarness(async (url) => {
            if (url === '/v1/models') {
                return makeErrorResponse(503, { error: { message: 'Unavailable' } });
            }
            return { ok: true, status: 200, json: async () => ({}), text: async () => '{}' };
        });
        vm.runInContext(commonSource, context);
        const apiKeyInput = makeControl('apiKeyInput');
        app.$refs = { apiKeyInput };
        app.$nextTick = (cb) => cb();
        app.getApiKey = () => storage.get('omlx_chat_api_key') || '';
        app.apiKeySet = false;
        app.apiKeyDismissed = false;
        app.apiKeyInput = 'some-key';

        await app.saveApiKey();

        assert.equal(app.apiKeyVerifying, false);
        assert.equal(apiKeyInput.focusedCount, 1);
    }

    // 3. Success focuses messageInput when enabled, and skips it when disabled
    {
        const { app, context, storage } = createChatHarness(async (url) => {
            if (url === '/v1/models') {
                return {
                    ok: true,
                    status: 200,
                    json: async () => ({ data: [{ id: 'Qwen3-32B-4bit', owned_by: 'local' }] }),
                    text: async () => '{}',
                };
            }
            if (url === '/v1/models/status') {
                return { ok: true, status: 200, json: async () => ({ models: [{ id: 'Qwen3-32B-4bit', model_type: 'llm' }] }) };
            }
            return { ok: true, status: 200, json: async () => ({ models: [], deployments: [], integrations: {} }) };
        });
        vm.runInContext(commonSource, context);
        const apiKeyInput = makeControl('apiKeyInput');
        const messageInput = makeControl('messageInput', { disabled: false });
        app.$refs = { apiKeyInput, messageInput };
        app.$nextTick = (cb) => cb();
        app.getApiKey = () => storage.get('omlx_chat_api_key') || '';
        app.apiKeySet = false;
        app.apiKeyDismissed = false;
        app.apiKeyInput = 'good-key';
        app.loadChatHistory = () => {};
        app.fetchMcpTools = () => {};

        await app.saveApiKey();

        assert.equal(app.apiKeySet, true);
        assert.equal(apiKeyInput.focusedCount, 0);
        assert.equal(messageInput.focusedCount, 1);
    }
});
