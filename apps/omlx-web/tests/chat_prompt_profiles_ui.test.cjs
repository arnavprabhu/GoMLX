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
    const toasts = [];
    const requests = [];
    const downloads = [];

    const fetchWrapper = async (url, opts = {}) => {
        const method = (opts.method || 'GET').toUpperCase();
        requests.push({ method, url, body: opts.body ? JSON.parse(opts.body) : null });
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
        omlxAnnounce() {},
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

    class MockFileReader {
        readAsText(file) {
            setImmediate(() => {
                if (this.onload) {
                    this.onload({ target: { result: file.textContent } });
                }
            });
        }
    }

    const context = {
        console: { log() {}, warn() {}, error() {} },
        localStorage,
        window: windowObj,
        document: documentObj,
        navigator: { clipboard: { writeText: async () => {} } },
        FileReader: MockFileReader,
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
    app.ensureSessionModelSettings = async () => true;
    app.loadModelCapabilities = async () => true;
    app.scheduleEnhanceMessages = () => {};
    app.ensureStatsPollingForCurrentChat = () => {};
    app.stopStatsPollingIfIdle = () => {};
    app.computeTimelineDots = () => {};
    app.computeTimelineActive = () => {};
    app.downloadBlob = (blob, filename) => {
        downloads.push({ blob, filename });
    };
    return { app, toasts, requests, storage, downloads };
}

test('loads prompt profiles from server and restores activeProfile on a fresh browser', async () => {
    const serverProfiles = [
        { name: 'System Default', content: '', params: {} },
        { name: 'Code Reviewer', content: 'Review thoroughly.', params: { temperature: 0.2 } },
    ];
    const savedChat = {
        id: 'chat_cross_device',
        title: 'Desktop Chat',
        model: 'Qwen3-32B',
        systemPrompt: 'Review thoroughly.',
        activeProfile: 'Code Reviewer',
        messages: [{ id: 'm1', role: 'user', content: 'Check this PR' }],
    };

    const { app } = createChatHarness(async (url, _opts, method) => {
        if (url === '/admin/api/prompt-profiles' && method === 'GET') {
            return { ok: true, status: 200, json: async () => ({ profiles: serverProfiles }) };
        }
        if (url === '/admin/api/chats/chat_cross_device' && method === 'GET') {
            return { ok: true, status: 200, json: async () => savedChat };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    await app.loadPromptProfiles();
    assert.deepEqual(
        app.promptProfiles.map((p) => p.name),
        ['System Default', 'Code Reviewer'],
    );

    app.chatHistory = [
        { id: 'chat_cross_device', title: 'Desktop Chat', activeProfile: 'Code Reviewer' },
    ];
    await app.loadChat('chat_cross_device');
    assert.equal(app.activePromptProfile, 'Code Reviewer');
});

test('one-time legacy localStorage migration keeps local copy on failure and removes it on retry success', async () => {
    const legacyProfiles = [
        { name: 'System Default', content: 'Legacy default' },
        { name: 'Legacy Coder', content: 'Write clean code.', params: { temperature: 0.1 } },
    ];
    let failMigration = true;

    const { app, requests, storage } = createChatHarness(
        async (url, _opts, method) => {
            if (url === '/admin/api/prompt-profiles/import' && method === 'POST') {
                if (failMigration) {
                    return {
                        ok: false,
                        status: 503,
                        json: async () => ({ detail: 'Chat storage unavailable' }),
                    };
                }
                return {
                    ok: true,
                    status: 200,
                    json: async () => ({ imported: 2, profiles: legacyProfiles }),
                };
            }
            if (url === '/admin/api/prompt-profiles' && method === 'GET') {
                return {
                    ok: true,
                    status: 200,
                    json: async () => ({
                        profiles: [{ name: 'System Default', content: '', params: {} }],
                    }),
                };
            }
            return { ok: true, status: 200, json: async () => ({}) };
        },
        { initialStorage: { omlx_chat_prompt_profiles: JSON.stringify(legacyProfiles) } },
    );

    // First attempt fails -> localStorage preserved, recovery error shown
    await app.loadPromptProfiles();
    assert.ok(
        storage.has('omlx_chat_prompt_profiles'),
        'Legacy key must be preserved on migration failure',
    );
    assert.equal(app.profileMigrationError, 'Chat storage unavailable');
    const migrateReq = requests.find((r) => r.url === '/admin/api/prompt-profiles/import');
    assert.equal(migrateReq.body.only_missing, true);

    // Retry succeeds -> localStorage removed and error cleared
    failMigration = false;
    await app.retryPromptProfileMigration();
    assert.equal(
        storage.has('omlx_chat_prompt_profiles'),
        false,
        'Legacy key must be removed after server confirms',
    );
    assert.equal(app.profileMigrationError, '');
    assert.deepEqual(
        app.promptProfiles.map((p) => p.name),
        ['System Default', 'Legacy Coder'],
    );
});

test('create, save, rename, and delete persist to server and sync chat activeProfile references', async () => {
    const { app, requests } = createChatHarness(async (url, opts, method) => {
        if (url === '/admin/api/prompt-profiles' && method === 'POST') {
            return { ok: true, status: 200, json: async () => JSON.parse(opts.body) };
        }
        if (url.startsWith('/admin/api/prompt-profiles/') && method === 'PUT') {
            return { ok: true, status: 200, json: async () => JSON.parse(opts.body) };
        }
        if (url === '/admin/api/prompt-profiles/rename' && method === 'POST') {
            const body = JSON.parse(opts.body);
            return {
                ok: true,
                status: 200,
                json: async () => ({
                    profile: { name: body.newName, updatedAt: '2026-02-01T00:00:00Z' },
                }),
            };
        }
        if (url.startsWith('/admin/api/prompt-profiles/') && method === 'DELETE') {
            return {
                ok: true,
                status: 200,
                json: async () => ({
                    success: true,
                    profiles: [{ name: 'System Default', content: '', params: {} }],
                }),
            };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    app.promptProfiles = [{ name: 'System Default', content: '', params: {} }];
    app.addNewPromptProfile();
    await app._pendingProfileCreate;
    assert.equal(requests[0].method, 'POST');
    assert.equal(requests[0].url, '/admin/api/prompt-profiles');

    const createdName = app.activePromptProfile;
    app.systemPrompt = 'Use TypeScript.';
    await app.savePromptProfile();
    const putReq = requests.find((r) => r.method === 'PUT');
    assert.equal(putReq.url, `/admin/api/prompt-profiles/${encodeURIComponent(createdName)}`);
    assert.equal(putReq.body.content, 'Use TypeScript.');

    app.chatHistory = [{ id: 'c1', activeProfile: createdName }];
    app.chatSessions.c1 = { activeProfile: createdName, messages: [] };
    app.newProfileNameDraft = 'TS Helper';
    await app.commitRenamingPromptProfile();
    const renameReq = requests.find((r) => r.url === '/admin/api/prompt-profiles/rename');
    assert.deepEqual(renameReq.body, { oldName: createdName, newName: 'TS Helper' });
    assert.equal(app.activePromptProfile, 'TS Helper');
    assert.equal(app.chatHistory[0].activeProfile, 'TS Helper');
    assert.equal(app.chatSessions.c1.activeProfile, 'TS Helper');

    await app.deletePromptProfile('TS Helper');
    const delReq = requests.find((r) => r.method === 'DELETE');
    assert.equal(delReq.url, '/admin/api/prompt-profiles/TS%20Helper');
    assert.equal(app.activePromptProfile, null);
    assert.equal(app.chatHistory[0].activeProfile, null);
    assert.equal(app.chatSessions.c1.activeProfile, null);
});

test('export and import handle JSON download, merge success, and validation errors', async () => {
    const exportedBundle = [
        { name: 'System Default', content: '', params: {} },
        { name: 'Shared Preset', content: 'Be helpful.', params: { temperature: 0.4 } },
    ];
    let importStatus = 200;

    const { app, downloads, toasts } = createChatHarness(async (url, _opts, method) => {
        if (url === '/admin/api/prompt-profiles/export' && method === 'GET') {
            return { ok: true, status: 200, json: async () => exportedBundle };
        }
        if (url === '/admin/api/prompt-profiles/import' && method === 'POST') {
            if (importStatus !== 200) {
                return {
                    ok: false,
                    status: importStatus,
                    json: async () => ({ detail: 'Profile name must not be empty' }),
                };
            }
            return {
                ok: true,
                status: 200,
                json: async () => ({ imported: 1, profiles: exportedBundle }),
            };
        }
        return { ok: true, status: 200, json: async () => ({}) };
    });

    await app.exportPromptProfiles();
    assert.equal(downloads.length, 1);
    assert.equal(downloads[0].filename, 'omlx-prompt-profiles.json');

    // Malformed JSON shows inline validation error
    const badEvent = { target: { files: [{ textContent: '{invalid-json' }], value: 'bad.json' } };
    app.importPromptProfiles(badEvent);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(app.profileImportError, EN_STRINGS['chat.profile_import_invalid']);

    // Server 400 validation error shows server detail
    importStatus = 400;
    const schemaErrEvent = {
        target: { files: [{ textContent: JSON.stringify([{ name: '' }]) }], value: 'schema.json' },
    };
    app.importPromptProfiles(schemaErrEvent);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(app.profileImportError, 'Profile name must not be empty');

    // Valid import succeeds and clears error
    importStatus = 200;
    const okEvent = {
        target: { files: [{ textContent: JSON.stringify(exportedBundle) }], value: 'ok.json' },
    };
    app.importPromptProfiles(okEvent);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(app.profileImportError, '');
    assert.deepEqual(
        app.promptProfiles.map((p) => p.name),
        ['System Default', 'Shared Preset'],
    );
    assert.ok(toasts.some((t) => t.type === 'success'));
});
