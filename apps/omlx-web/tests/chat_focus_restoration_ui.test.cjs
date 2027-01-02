// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const CHAT_HTML = path.join(__dirname, '../omlx_web/templates/chat.html');
const DIALOG_FOCUS_JS = path.join(__dirname, '../omlx_web/static/js/dialog_focus.js');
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
const DIALOG_FOCUS_SCRIPT = fs.readFileSync(DIALOG_FOCUS_JS, 'utf8');

function makeFocusable(
    name,
    { tabIndex = 0, disabled = false, visible = true, connected = true, attrs = {} } = {},
) {
    return {
        name,
        tabIndex,
        isConnected: connected,
        disabled,
        focusedCount: 0,
        attrs: { ...attrs },
        getAttribute(attr) {
            return attr in this.attrs ? this.attrs[attr] : null;
        },
        focus() {
            this.focusedCount += 1;
            this._doc.activeElement = this;
        },
        matches(sel) {
            return sel === ':disabled' && this.disabled;
        },
        getClientRects() {
            return this.visible === false ? [] : [{}];
        },
        visible,
    };
}

function createFocusHarness({
    byId = {},
    queryMap = {},
    queryAllMap = {},
    messageInput = null,
    mainContent = null,
} = {}) {
    const body = { name: 'body', isConnected: true };
    const doc = {
        body,
        activeElement: body,
        documentElement: { setAttribute() {}, removeAttribute() {} },
        getElementById(id) {
            if (id === 'main-content' && mainContent) return mainContent;
            return byId[id] || null;
        },
        querySelector(sel) {
            if (sel === '#main-content' && mainContent) return mainContent;
            if (sel.startsWith('#') && byId[sel.slice(1)]) return byId[sel.slice(1)];
            if (sel in queryMap) {
                const v = queryMap[sel];
                return typeof v === 'function' ? v() : v;
            }
            if (sel in queryAllMap) {
                const v = queryAllMap[sel];
                const list = typeof v === 'function' ? v() : v;
                return list[0] || null;
            }
            return null;
        },
        querySelectorAll(sel) {
            if (sel === '#main-content' && mainContent) return [mainContent];
            if (sel.startsWith('#') && byId[sel.slice(1)]) return [byId[sel.slice(1)]];
            if (sel in queryAllMap) {
                const v = queryAllMap[sel];
                return typeof v === 'function' ? v() : v;
            }
            if (sel in queryMap) {
                const v = queryMap[sel];
                const single = typeof v === 'function' ? v() : v;
                return single ? [single] : [];
            }
            return [];
        },
        addEventListener() {},
    };

    const bindDoc = (el) => {
        if (el && typeof el === 'object') el._doc = doc;
        return el;
    };
    if (mainContent) bindDoc(mainContent);
    if (messageInput) bindDoc(messageInput);
    Object.values(byId).forEach(bindDoc);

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

    const nextTickQueue = [];
    const windowObj = {
        innerWidth: 1280,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        t: (key) => EN_STRINGS[key] || key,
        addEventListener() {},
        removeEventListener() {},
        requestAnimationFrame: (cb) => cb(),
        getComputedStyle: () => ({ visibility: 'visible' }),
        document: doc,
    };

    const context = {
        console: { log() {}, warn() {}, error() {} },
        localStorage,
        window: windowObj,
        document: doc,
        getComputedStyle: () => ({ visibility: 'visible' }),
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
        fetch: async () => ({ ok: true, status: 200, json: async () => ({ chats: [] }) }),
    };
    vm.createContext(context);
    vm.runInContext(DIALOG_FOCUS_SCRIPT, context);
    vm.runInContext(CHAT_SCRIPT, context);

    const app = context.chatApp();
    app.$refs = {
        messageInput: messageInput || null,
        chatList: null,
    };
    app.$nextTick = (fn) => {
        nextTickQueue.push(fn);
    };

    function flushNextTicks() {
        while (nextTickQueue.length) {
            const fn = nextTickQueue.shift();
            fn();
        }
    }

    return { app, doc, bindDoc, flushNextTicks };
}

test('cancelEdit restores focus to message edit trigger, then messageInput, then #main-content', () => {
    const mainContent = makeFocusable('main-content', { tabIndex: -1 });
    const messageInput = makeFocusable('messageInput');
    const editBtn = makeFocusable('edit-btn-0');
    let editBtnAvailable = true;

    const { app, doc, bindDoc, flushNextTicks } = createFocusHarness({
        messageInput,
        mainContent,
        queryMap: {
            '[data-msg-index="0"] [data-message-edit-trigger]': () =>
                editBtnAvailable ? editBtn : null,
        },
    });
    bindDoc(editBtn);

    app.editingIndex = 0;
    app.editContent = 'draft';
    app.cancelEdit();
    flushNextTicks();
    assert.equal(doc.activeElement, editBtn);

    // Fallback to messageInput when edit trigger is unavailable
    editBtnAvailable = false;
    doc.activeElement = doc.body;
    app.editingIndex = 0;
    app.cancelEdit();
    flushNextTicks();
    assert.equal(doc.activeElement, messageInput);

    // Fallback to #main-content when messageInput is disabled (e.g. streaming)
    messageInput.disabled = true;
    doc.activeElement = doc.body;
    app.editingIndex = 0;
    app.cancelEdit();
    flushNextTicks();
    assert.equal(doc.activeElement, mainContent);
});

test('saveEdit restores focus to edited message trigger or #main-content when composer is disabled', async () => {
    const mainContent = makeFocusable('main-content', { tabIndex: -1 });
    const messageInput = makeFocusable('messageInput', { disabled: true });
    const editBtn = makeFocusable('edit-btn-0');
    let editBtnAvailable = true;

    const { app, doc, bindDoc, flushNextTicks } = createFocusHarness({
        messageInput,
        mainContent,
        queryMap: {
            '[data-msg-index="0"] [data-message-edit-trigger]': () =>
                editBtnAvailable ? editBtn : null,
        },
    });
    bindDoc(editBtn);

    app.currentChatId = 'chat-1';
    app.chatSessions['chat-1'] = {
        messages: [{ id: 'm1', role: 'user', content: 'hello' }],
    };
    app.messages = app.chatSessions['chat-1'].messages;
    app.editingIndex = 0;
    app.editContent = 'updated prompt';
    app.streamResponse = async () => {};

    await app.saveEdit(0);
    flushNextTicks();
    assert.equal(doc.activeElement, editBtn);

    // When edit button is unavailable and messageInput is disabled, falls back to #main-content
    editBtnAvailable = false;
    doc.activeElement = doc.body;
    app.editingIndex = 0;
    app.editContent = 'updated again';
    await app.saveEdit(0);
    flushNextTicks();
    assert.equal(doc.activeElement, mainContent);
});

test('cancelRenamingChat and saveRenamedChat restore focus to chat select button, menu trigger, or #main-content', () => {
    const mainContent = makeFocusable('main-content', { tabIndex: -1 });
    const selectBtn = makeFocusable('chat-select-c1');
    const menuBtn = makeFocusable('chat-menu-c1');
    const byId = {
        'chat-history-select-c1': selectBtn,
        'chat-history-menu-trigger-c1': menuBtn,
    };

    const { app, doc, flushNextTicks } = createFocusHarness({ byId, mainContent });
    app.chatHistory = [{ id: 'c1', title: 'Old', manualTitle: false, updatedAt: '' }];

    // Cancel focuses select button
    app.renamingChatId = 'c1';
    app.cancelRenamingChat();
    flushNextTicks();
    assert.equal(doc.activeElement, selectBtn);

    // Save focuses select button
    doc.activeElement = doc.body;
    app.renamingChatId = 'c1';
    app.renameDraft = 'Renamed';
    app.saveRenamedChat('c1');
    flushNextTicks();
    assert.equal(doc.activeElement, selectBtn);

    // Falls back to menu trigger when select button is absent
    delete byId['chat-history-select-c1'];
    doc.activeElement = doc.body;
    app.renamingChatId = 'c1';
    app.cancelRenamingChat();
    flushNextTicks();
    assert.equal(doc.activeElement, menuBtn);

    // Falls back to #main-content when row is gone
    delete byId['chat-history-menu-trigger-c1'];
    doc.activeElement = doc.body;
    app.renamingChatId = 'c1';
    app.cancelRenamingChat();
    flushNextTicks();
    assert.equal(doc.activeElement, mainContent);
});

test('commitRenamingPromptProfile and cancelRenamingPromptProfile restore focus to profile row button or #main-content', async () => {
    const mainContent = makeFocusable('main-content', { tabIndex: -1 });
    const renamedBtn = makeFocusable('profile-btn-new');
    const origBtn = makeFocusable('profile-btn-orig');
    let rows = [];
    const listEl = {
        querySelectorAll(sel) {
            return sel === '[data-prompt-profile-row]' ? rows : [];
        },
    };

    const { app, doc, bindDoc, flushNextTicks } = createFocusHarness({
        mainContent,
        queryMap: {
            '[data-prompt-profile-list]': () => listEl,
        },
    });
    bindDoc(renamedBtn);
    bindDoc(origBtn);

    rows = [
        {
            getAttribute: (a) => (a === 'data-prompt-profile-name' ? 'Coder' : null),
            querySelector: (s) => (s === 'button' ? origBtn : null),
        },
    ];
    app.promptProfiles = [
        { name: 'System Default', content: '' },
        { name: 'Coder', content: 'code' },
    ];
    app.activePromptProfile = 'Coder';
    app.editingPromptProfileName = true;
    app.newProfileNameDraft = 'Coder';

    app.cancelRenamingPromptProfile();
    flushNextTicks();
    assert.equal(doc.activeElement, origBtn);

    // Commit rename updates row name and focuses renamed row button
    doc.activeElement = doc.body;
    app.editingPromptProfileName = true;
    app.newProfileNameDraft = 'Reviewer';
    rows = [
        {
            getAttribute: (a) => (a === 'data-prompt-profile-name' ? 'Reviewer' : null),
            querySelector: (s) => (s === 'button' ? renamedBtn : null),
        },
    ];
    await app.commitRenamingPromptProfile();
    flushNextTicks();
    assert.equal(doc.activeElement, renamedBtn);

    // Fallback to #main-content when no profile rows exist
    rows = [];
    doc.activeElement = doc.body;
    app.cancelRenamingPromptProfile();
    flushNextTicks();
    assert.equal(doc.activeElement, mainContent);
});

test('removeImage, removeDocument, and removeAudio move focus to neighbor chip, #chat-attach-trigger, messageInput, or #main-content', () => {
    const mainContent = makeFocusable('main-content', { tabIndex: -1 });
    const messageInput = makeFocusable('messageInput');
    const attachTrigger = makeFocusable('chat-attach-trigger');
    const imgBtn0 = makeFocusable('img-remove-0');
    const imgBtn1 = makeFocusable('img-remove-1');
    const docBtn0 = makeFocusable('doc-remove-0');

    let imageRemoveButtons = [imgBtn0, imgBtn1];
    let docRemoveButtons = [docBtn0];

    const { app, doc, bindDoc, flushNextTicks } = createFocusHarness({
        byId: { 'chat-attach-trigger': attachTrigger },
        messageInput,
        mainContent,
        queryAllMap: {
            '[data-attachment-remove="image"]': () => imageRemoveButtons,
            '[data-attachment-remove="document"]': () => docRemoveButtons,
            '[data-attachment-remove="audio"]': () => [],
            '[data-attachment-remove]': () => [...imageRemoveButtons, ...docRemoveButtons],
        },
    });
    [imgBtn0, imgBtn1, docBtn0].forEach(bindDoc);

    // Removing first of 3 images (2 remain) focuses clamped index 0
    app.uploadImages = [{ id: 'i1' }, { id: 'i2' }, { id: 'i3' }];
    app.removeImage(0);
    flushNextTicks();
    assert.equal(doc.activeElement, imgBtn0);

    // Removing last image when index exceeds remaining focuses last remaining image chip
    doc.activeElement = doc.body;
    app.removeImage(5);
    flushNextTicks();
    assert.equal(doc.activeElement, imgBtn1);

    // When no images remain, falls back to remaining document chip
    imageRemoveButtons = [];
    doc.activeElement = doc.body;
    app.removeImage(0);
    flushNextTicks();
    assert.equal(doc.activeElement, docBtn0);

    // Removing last document focuses #chat-attach-trigger
    docRemoveButtons = [];
    doc.activeElement = doc.body;
    app.uploadDocuments = [{ id: 'd1' }];
    app.removeDocument(0);
    flushNextTicks();
    assert.equal(doc.activeElement, attachTrigger);

    // Removing audio when #chat-attach-trigger is disabled focuses messageInput
    attachTrigger.disabled = true;
    doc.activeElement = doc.body;
    app.uploadAudio = { id: 'a1' };
    app.removeAudio();
    flushNextTicks();
    assert.equal(doc.activeElement, messageInput);

    // When both #chat-attach-trigger and messageInput are disabled, falls back to #main-content
    messageInput.disabled = true;
    doc.activeElement = doc.body;
    app.uploadAudio = { id: 'a2' };
    app.removeAudio();
    flushNextTicks();
    assert.equal(doc.activeElement, mainContent);
});

test('dismissErrorMessage, deleteMessage, and deleteVariant restore focus without dropping to document.body', async () => {
    const mainContent = makeFocusable('main-content', { tabIndex: -1 });
    const messageInput = makeFocusable('messageInput');
    const userActionBtn = makeFocusable('user-action-0');
    const variantTab2 = makeFocusable('variant-tab-v2', { attrs: { 'data-variant-tab': 'v2' } });

    let msg0Buttons = [userActionBtn];
    let variantTabs = [variantTab2];

    const { app, doc, bindDoc, flushNextTicks } = createFocusHarness({
        messageInput,
        mainContent,
        queryAllMap: {
            '[data-msg-index="0"] button': () => msg0Buttons,
            '[data-msg-index="0"] [data-variant-tab]': () => variantTabs,
        },
    });
    bindDoc(userActionBtn);
    bindDoc(variantTab2);

    app.currentChatId = 'chat-err';
    app.chatSessions['chat-err'] = {
        messages: [
            { id: 'u1', role: 'user', content: 'hi' },
            { id: 'e1', role: 'assistant', content: '', _error: { message: 'boom' } },
        ],
    };
    app.messages = app.chatSessions['chat-err'].messages;
    app.saveCurrentChat = () => {};
    app.scheduleEnhanceMessages = () => {};

    // 1. dismissErrorMessage focuses owning user message action button
    app.dismissErrorMessage(1);
    flushNextTicks();
    assert.equal(doc.activeElement, userActionBtn);

    // 2. deleteVariant focuses remaining active variant tab when >1 variants remain
    doc.activeElement = doc.body;
    app.chatSessions['chat-err'].messages = [
        { id: 'u1', role: 'user', content: 'hi', _activeVariantId: 'v1' },
        { id: 'v1', role: 'assistant', content: 'one' },
        { id: 'v2', role: 'assistant', content: 'two' },
        { id: 'v3', role: 'assistant', content: 'three' },
    ];
    app.messages = app.chatSessions['chat-err'].messages;
    variantTabs = [
        makeFocusable('variant-tab-v3', { attrs: { 'data-variant-tab': 'v3' } }),
        variantTab2,
    ];
    variantTabs.forEach(bindDoc);
    app.deleteVariant(0, 'v1');
    flushNextTicks();
    assert.equal(doc.activeElement.getAttribute('data-variant-tab'), 'v3');

    // 3. deleteVariant falls back to owning user message action button when variant tabs unmount
    variantTabs = [];
    doc.activeElement = doc.body;
    app.deleteVariant(0, 'v3');
    flushNextTicks();
    assert.equal(doc.activeElement, userActionBtn);

    // 4. deleteMessage focuses preceding message action button when messages remain
    doc.activeElement = doc.body;
    app.deleteMessage(1);
    flushNextTicks();
    assert.equal(doc.activeElement, userActionBtn);

    // 5. deleteMessage on last message falls back to #main-content when messageInput is disabled
    messageInput.disabled = true;
    msg0Buttons = [];
    doc.activeElement = doc.body;
    app.deleteChat = async () => true;
    app.deleteMessage(0);
    await new Promise((resolve) => setImmediate(resolve));
    flushNextTicks();
    assert.equal(doc.activeElement, mainContent);
});
