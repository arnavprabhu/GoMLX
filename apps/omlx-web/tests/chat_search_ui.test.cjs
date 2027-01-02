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

function createChatHarness(customFetch = null) {
    const storage = new Map();
    const localStorage = {
        getItem(k) {
            return storage.has(k) ? storage.get(k) : null;
        },
        setItem(k, v) {
            storage.set(k, String(v));
        },
        removeItem(k) {
            storage.delete(k);
        },
    };
    const requests = [];

    const fetchWrapper = async (url, opts = {}) => {
        const method = (opts.method || 'GET').toUpperCase();
        requests.push({ method, url, signal: opts.signal });
        if (customFetch) {
            return await customFetch(url, opts, method);
        }
        return { ok: true, status: 200, json: async () => ({ chats: [], query: '' }) };
    };

    const windowObj = {
        innerWidth: 1280,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        t: (key) => EN_STRINGS[key] || key,
        omlxToast: () => {},
        omlxConfirm: async () => true,
        addEventListener() {},
        removeEventListener() {},
    };
    const documentObj = {
        documentElement: { setAttribute() {}, removeAttribute() {} },
        querySelector() {
            return null;
        },
        querySelectorAll() {
            return [];
        },
        getElementById() {
            return null;
        },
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
        hljs: {
            getLanguage: () => null,
            highlight: (s) => ({ value: s }),
            highlightAuto: (s) => ({ value: s }),
        },
        DOMPurify: { sanitize: (s) => s },
        fetch: fetchWrapper,
    };

    vm.createContext(context);
    vm.runInContext(CHAT_SCRIPT, context);
    const app = context.chatApp();
    app.$nextTick = (cb) => {
        if (typeof cb === 'function') cb();
    };
    app.$refs = { messageInput: { focus() {}, style: {} } };
    app.chatHistoryPending = false;
    return { app, requests };
}

function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

test('debounces search input by 200ms, merges unopened server hits with active streaming local matches, and prioritizes pinned chats', async () => {
    const { app, requests } = createChatHarness(async (url) => {
        if (url.startsWith('/admin/api/chats/search')) {
            return {
                ok: true,
                status: 200,
                json: async () => ({
                    query: 'quantum',
                    chats: [
                        {
                            id: 'chat_unopened_pinned',
                            title: 'Old Notes',
                            pinned: true,
                            updatedAt: '2026-01-01T00:00:00Z',
                            matchSnippet: '…quantum tunneling in Josephson junctions…',
                        },
                        {
                            id: 'chat_unopened',
                            title: 'Archived Discussion',
                            pinned: false,
                            updatedAt: '2026-01-02T00:00:00Z',
                            matchSnippet: '…quantum error correction code…',
                        },
                    ],
                }),
            };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    // Metadata-only chatHistory after page reload (no messages on unopened chats)
    app.chatHistory = [
        {
            id: 'chat_unopened_pinned',
            title: 'Old Notes',
            pinned: true,
            updatedAt: '2026-01-01T00:00:00Z',
        },
        {
            id: 'chat_streaming',
            title: 'Live Session',
            pinned: false,
            updatedAt: '2026-02-01T00:00:00Z',
        },
        {
            id: 'chat_unopened',
            title: 'Archived Discussion',
            pinned: false,
            updatedAt: '2026-01-02T00:00:00Z',
        },
    ];
    // Unsaved streaming message in memory
    app.chatSessions = {
        chat_streaming: {
            messages: [
                { role: 'assistant', content: 'Streaming reply about quantum computing right now' },
            ],
        },
    };

    app.chatSearchQuery = 'q';
    app.handleChatSearchInput('q');
    await sleep(60);
    app.chatSearchQuery = 'quantum';
    app.handleChatSearchInput('quantum');

    // Still debouncing: no server request fired yet, loading is true
    assert.equal(requests.length, 0);
    assert.equal(app.chatSearchLoading, true);

    await sleep(240);

    assert.equal(requests.length, 1);
    assert.match(requests[0].url, /\/admin\/api\/chats\/search\?q=quantum&limit=50/);
    assert.equal(app.chatSearchLoading, false);
    assert.equal(app.chatSearchError, '');

    const filtered = app.filteredChatHistory();
    assert.deepEqual(
        Array.from(filtered, (c) => c.id),
        ['chat_unopened_pinned', 'chat_unopened', 'chat_streaming'],
    );
    assert.equal(filtered[0].matchSnippet, '…quantum tunneling in Josephson junctions…');
    assert.ok(filtered[2].matchSnippet.includes('quantum computing'));

    // Clearing search resets state cleanly
    app.chatSearchQuery = '';
    app.handleChatSearchInput('');
    assert.equal(app.chatSearchResults, null);
    assert.equal(app.chatSearchLoading, false);
    assert.equal(app.filteredChatHistory().length, 3);
});

test('cancels superseded in-flight requests via AbortController so older responses never overwrite newer results', async () => {
    let firstResolve;
    let firstAborted = false;

    const { app, requests } = createChatHarness(async (url, opts) => {
        if (url.includes('q=first')) {
            return await new Promise((resolve, reject) => {
                firstResolve = resolve;
                opts.signal?.addEventListener('abort', () => {
                    firstAborted = true;
                    const err = new Error('Aborted');
                    err.name = 'AbortError';
                    reject(err);
                });
            });
        }
        return {
            ok: true,
            status: 200,
            json: async () => ({
                query: 'second',
                chats: [
                    {
                        id: 'c_second',
                        title: 'Second Hit',
                        pinned: false,
                        matchSnippet: 'second snippet',
                    },
                ],
            }),
        };
    });

    app.chatHistory = [
        { id: 'c_first', title: 'First Hit', pinned: false },
        { id: 'c_second', title: 'Second Hit', pinned: false },
    ];

    app.chatSearchQuery = 'first';
    app.handleChatSearchInput('first');
    await sleep(230);
    assert.equal(requests.length, 1);

    // User types a new query while first request is still pending
    app.chatSearchQuery = 'second';
    app.handleChatSearchInput('second');
    assert.equal(firstAborted, true);

    await sleep(230);
    assert.equal(requests.length, 2);
    assert.deepEqual(
        Array.from(app.filteredChatHistory(), (c) => c.id),
        ['c_second'],
    );

    // Even if firstResolve were somehow invoked late, it cannot overwrite results
    if (firstResolve) {
        firstResolve({
            ok: true,
            status: 200,
            json: async () => ({
                query: 'first',
                chats: [{ id: 'c_first', title: 'First Hit', pinned: false }],
            }),
        });
    }
    await sleep(20);
    assert.deepEqual(
        Array.from(app.filteredChatHistory(), (c) => c.id),
        ['c_second'],
    );
});

test('falls back to local filtering with a non-blocking status notice when server search fails', async () => {
    const { app } = createChatHarness(async () => ({
        ok: false,
        status: 503,
        json: async () => ({ detail: 'Chat storage unavailable' }),
    }));

    app.chatHistory = [
        { id: 'c_local_title', title: 'Local Rocket Plan', pinned: false },
        { id: 'c_other', title: 'Unrelated Chat', pinned: false },
    ];

    app.chatSearchQuery = 'rocket';
    app.handleChatSearchInput('rocket');
    await sleep(240);

    assert.equal(app.chatSearchLoading, false);
    assert.equal(app.chatSearchResults, null);
    assert.equal(app.chatSearchError, EN_STRINGS['chat.search_fallback_notice']);
    assert.deepEqual(
        Array.from(app.filteredChatHistory(), (c) => c.id),
        ['c_local_title'],
    );
});
