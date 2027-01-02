# SPDX-License-Identifier: Apache-2.0
"""Exercise the chat page's "Download chats" export (#4060)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

CHAT_TEMPLATE = Path(__file__).parents[1] / "omlx_web" / "templates" / "chat.html"
COMMON_JS = Path(__file__).parents[1] / "omlx_web" / "static" / "js" / "common.js"

METHODS = [
    "isTemporaryChat",
    "toggleTemporaryChat",
    "discardTemporaryChat",
    "resetStreamSession",
    "createThinkingState",
    "extractAttachmentId",
    "blobToDataUrl",
    "fetchAttachmentDataUrl",
    "hydrateMessagesAttachments",
    "buildContentForApi",
    "uploadAttachmentDataUrl",
    "uploadMessageAttachments",
    "persistChatToServer",
    "patchChatMetadataOnServer",
    "deleteChatFromServer",
    "messageForStorage",
    "saveCurrentChat",
    "sortChatHistory",
    "cloneData",
    "downloadBlob",
    "downloadChats",
    "getApiKey",
    "authHeaders",
    "loadChatHistory",
]


def _sources(methods):
    source = CHAT_TEMPLATE.read_text()
    consts = [
        re.search(r"^ *const " + name + r" = [^\n]*;$", source, re.M).group()
        for name in (
            "CHAT_HISTORY_STORAGE_KEY",
            "CHAT_ATTACHMENT_URL_PREFIX",
            "API_KEY_STORAGE_KEY",
        )
    ]
    method_sources = []
    for name in methods:
        match = re.search(
            r"^( +)(?:async )?" + name + r"\(.*?\) \{.*?^\1\},",
            source,
            re.M | re.S,
        )
        assert match is not None, f"Could not find method {name} in chat.html"
        method_sources.append(match.group())
    return "\n".join(consts), "\n".join(method_sources)


def _run(body: str, methods=METHODS):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise Chat JavaScript")
    consts, method_sources = _sources(methods)
    script = (
        consts
        + """
const resolveChatUntitledLabel = () => 'Untitled Chat';
const store = new Map();
const localStorage = {
    getItem: key => (store.has(key) ? store.get(key) : null),
    setItem(key, value) { store.set(key, String(value)); },
    removeItem(key) { store.delete(key); },
};
const serverChats = new Map();
const serverAttachments = new Map();
const fetchLog = [];
let attCounter = 0;
const fetch = async (url, opts = {}) => {
    const method = (opts.method || 'GET').toUpperCase();
    fetchLog.push({method, url, headers: opts.headers || {}});
    const okJson = (data) => ({ok: true, status: 200, json: async () => data});
    if (url === '/admin/api/chats' && method === 'GET') {
        const chats = [...serverChats.values()].map(({messages, ...meta}) => meta);
        return okJson({chats});
    }
    if (url === '/admin/api/chats/export' && method === 'GET') {
        return okJson([...serverChats.values()]);
    }
    if (url === '/admin/api/chats/import' && method === 'POST') {
        const body = JSON.parse(opts.body || '{}');
        let imported = 0;
        for (const c of (body.chats || [])) {
            if (body.only_missing && serverChats.has(c.id)) continue;
            serverChats.set(c.id, c);
            imported += 1;
        }
        const chats = [...serverChats.values()].map(({messages, ...meta}) => meta);
        return okJson({imported, chats});
    }
    if (url === '/admin/api/chats/attachments' && method === 'POST') {
        const body = JSON.parse(opts.body || '{}');
        attCounter += 1;
        const id = String(attCounter).padStart(64, 'a');
        serverAttachments.set(id, {data: body.data, mime_type: body.mime_type || 'image/png', filename: body.filename || ''});
        return okJson({id, url: CHAT_ATTACHMENT_URL_PREFIX + id, mime_type: body.mime_type || 'image/png', filename: body.filename || ''});
    }
    if (url.startsWith(CHAT_ATTACHMENT_URL_PREFIX) && method === 'GET') {
        const id = url.slice(CHAT_ATTACHMENT_URL_PREFIX.length);
        const att = serverAttachments.get(id);
        if (!att) return {ok: false, status: 404};
        const m = /^data:([^;]+);base64,(.+)$/.exec(att.data);
        const buf = Buffer.from(m[2], 'base64');
        return {
            ok: true,
            status: 200,
            headers: {get: (k) => k.toLowerCase() === 'content-type' ? m[1] : null},
            blob: async () => ({type: m[1], arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)}),
        };
    }
    if (url.startsWith('/admin/api/chats/') && method === 'GET') {
        const id = decodeURIComponent(url.slice('/admin/api/chats/'.length));
        const found = serverChats.get(id);
        return found ? okJson(found) : {ok: false, status: 404};
    }
    if (url.startsWith('/admin/api/chats/') && method === 'PUT') {
        const id = decodeURIComponent(url.slice('/admin/api/chats/'.length));
        const body = JSON.parse(opts.body || '{}');
        serverChats.set(id, {...body, id});
        return okJson(serverChats.get(id));
    }
    if (url.startsWith('/admin/api/chats/') && method === 'PATCH') {
        const id = decodeURIComponent(url.slice('/admin/api/chats/'.length));
        const body = JSON.parse(opts.body || '{}');
        const cur = serverChats.get(id);
        if (!cur) return {ok: false, status: 404};
        serverChats.set(id, {...cur, ...body});
        return okJson(serverChats.get(id));
    }
    if (url.startsWith('/admin/api/chats/') && method === 'DELETE') {
        const id = decodeURIComponent(url.slice('/admin/api/chats/'.length));
        serverChats.delete(id);
        return okJson({success: true});
    }
    return {ok: false, status: 404};
};
const toasts = [];
const downloads = [];
const window = {
    t: key => ({
        'chat.new_chat_title': 'New Chat',
        'chat.no_messages_to_export': 'No messages to export.',
        'chat.error.export_failed': 'Failed to export chat history.',
    }[key] || key),
    omlxToast: (level, message) => toasts.push({level, message}),
};
let exported = null;
const URL = {
    createObjectURL: blob => { exported = blob; return 'blob:download'; },
    revokeObjectURL() {},
};
const document = {
    createElement: () => {
        const el = {
            href: '',
            download: '',
            click() { downloads.push({href: el.href, download: el.download, blob: exported}); },
        };
        return el;
    },
    body: {appendChild() {}, removeChild() {}},
};
console.error = () => {};
console.warn = () => {};
"""
        + COMMON_JS.read_text()
        + "\nconst app = {"
        + method_sources
        + "};\n"
        + """
app.chatHistory = [];
app.chatHistoryPending = false;
app._attachmentDataUrlCache = {};
app._chatSaveChains = {};
app.chatSessions = {};
app.streamSessions = {};
app.getStreamSession = id => app.streamSessions[id] || null;
app.cancelStreamTransport = () => {};
app.currentChatId = 'chat_1';
app.currentModel = 'model';
app.systemPrompt = '';
app.activePromptProfile = null;
app.getChatSession = id => app.chatSessions[id] || null;
app.resolveAutoChatTitle = (messages, existing) => existing?.title || 'Untitled';
app.syncSessionModelSettingsFromUi = () => {};
app.captureSessionModelSettings = () => ({});
app.saveModelSettingsForModel = () => {};
app.resetStreamRenderState = () => {};
app.resolveGatewayModelId = model => model;
app.messages = [];
app.sidebarOpen = true;
app.rightSidebarOpen = false;
app.drawerOverlay = false;
app.showShortcutsHelp = false;
app.newChatCalls = 0;
app.stopStreamingCalls = 0;
app.streaming = false;
app.searchFocused = 0;
app.searchSelected = 0;
app.$refs = {
    chatSearchInput: {
        focus() { app.searchFocused += 1; },
        select() { app.searchSelected += 1; },
    },
};
app.$nextTick = fn => fn();
app.startNewChat = () => { app.newChatCalls += 1; };
app.isCurrentChatStreaming = () => app.streaming;
app.stopStreaming = () => { app.stopStreamingCalls += 1; };
const flushSaves = () => Promise.all(Object.values(app._chatSaveChains));
const exportedChats = async () => {
    await flushSaves();
    exported = null;
    await app.downloadChats();
    return exported ? JSON.parse(await exported.text()) : null;
};
(async () => {
"""
        + body
        + "\n})();\n"
    )
    return json.loads(subprocess.check_output([node, "-e", script], text=True))


def test_server_persistence_keeps_over_100_chats_and_preserves_attachments():
    result = _run("""
for (let i = 0; i < 105; i += 1) {
    const id = 'chat_' + i;
    const msgs = i === 0 ? [
        {
            id: 'u1',
            role: 'user',
            content: [
                {type: 'image_url', image_url: {url: 'data:image/png;base64,AQID'}},
                {type: 'file', file: {filename: 'spec.pdf', mime_type: 'application/pdf', file_data: 'data:application/pdf;base64,JVBERg=='}},
                {type: 'text', text: 'check attachments'},
            ],
        },
        {
            id: 't1',
            role: 'tool',
            content: 'ok',
            _images: ['data:image/png;base64,BAUG'],
        },
    ] : [{id: 'u_' + i, role: 'user', content: 'msg ' + i}];
    app.chatSessions[id] = {messages: msgs, model: 'model', systemPrompt: '', modelSettingsByModel: {}};
    app.saveCurrentChat(id, msgs, 'model', '');
}
await flushSaves();
const saved0 = serverChats.get('chat_0');
// Clear cache to simulate reload, then hydrate on demand for buildContentForApi
app._attachmentDataUrlCache = {};
await app.hydrateMessagesAttachments(saved0.messages);
const apiContent = app.buildContentForApi(saved0.messages[0].content);
console.log(JSON.stringify({
    count: serverChats.size,
    sidebarCount: app.chatHistory.length,
    imgUrl: saved0.messages[0].content[0].image_url.url,
    docHasAttId: Boolean(saved0.messages[0].content[1].file.attachment_id),
    toolImages: saved0.messages[1]._images,
    toolStripped: saved0.messages[1]._imagesStripped || null,
    hydratedImgUrl: apiContent[0].image_url.url,
    hydratedDocData: apiContent[1].file.file_data,
}));
""")
    assert result["count"] == 105
    assert result["sidebarCount"] == 105
    assert result["imgUrl"].startswith("/admin/api/chats/attachments/")
    assert result["docHasAttId"] is True
    assert len(result["toolImages"]) == 1
    assert result["toolImages"][0].startswith("/admin/api/chats/attachments/")
    assert result["toolStripped"] is None
    assert result["hydratedImgUrl"] == "data:image/png;base64,AQID"
    assert result["hydratedDocData"] == "data:application/pdf;base64,JVBERg=="


def test_temporary_chat_stays_out_of_server_and_export():
    """Switching to temporary, saving, and a stream finishing after leaving."""
    result = _run("""
app.chatSessions.chat_old = {messages: [], model: 'model', systemPrompt: '',
                             modelSettingsByModel: {}};
app.saveCurrentChat('chat_old', [{id: 'o1', role: 'user', content: 'kept'}]);
const session = {messages: [], model: 'model', systemPrompt: '',
                 modelSettingsByModel: {}};
app.chatSessions.chat_1 = session;
app.messages = session.messages;
app.saveCurrentChat('chat_1');
await flushSaves();
await app.toggleTemporaryChat();
session.messages.push({
    id: 'u1',
    role: 'user',
    content: [
        {type: 'image_url', image_url: {url: 'data:image/png;base64,AQID'}},
        {type: 'text', text: 'secret'},
    ],
});
app.saveCurrentChat('chat_1');
const stream = {chatId: 'chat_1', isStreaming: true};
app.streamSessions.chat_1 = stream;
app.discardTemporaryChat('chat_1');
app.currentChatId = 'chat_2';
app.saveCurrentChat('chat_1', session.messages, 'model', '');
app.resetStreamSession(stream);
const chats = await exportedChats();
console.log(JSON.stringify({
    stored: [...serverChats.keys()],
    attachments: serverAttachments.size,
    exported: chats.map(c => c.id),
    sessions: Object.keys(app.chatSessions),
}));
""")
    assert result == {
        "stored": ["chat_old"],
        "attachments": 0,
        "exported": ["chat_old"],
        "sessions": ["chat_old"],
    }


def test_localstorage_migration_runs_once_without_duplicates_and_keeps_early_chats():
    """Legacy localStorage chats migrate cleanly and early chats before load are kept."""
    result = _run("""
localStorage.setItem(CHAT_HISTORY_STORAGE_KEY, JSON.stringify([
    {id: 'chat_a', title: 'A', messages: [{id: 'm1', role: 'user', content: 'hi'}], updatedAt: '2026-01-02T00:00:00Z'},
    {id: 'chat_b', title: 'B', messages: [], updatedAt: '2026-01-01T00:00:00Z'},
]));
app.chatHistoryPending = true;
app.chatSessions.chat_1 = {messages: [], model: 'model', systemPrompt: '',
                           modelSettingsByModel: {}};
app.saveCurrentChat('chat_1');
const beforeLoadServerCount = serverChats.size;
await app.loadChatHistory();
await flushSaves();
const afterFirstLoad = [...serverChats.keys()].sort();
const legacyAfterMigrate = localStorage.getItem(CHAT_HISTORY_STORAGE_KEY);
// Reloading again should not duplicate anything
await app.loadChatHistory();
console.log(JSON.stringify({
    beforeLoadServerCount,
    afterFirstLoad,
    legacyAfterMigrate,
    afterSecondLoadCount: app.chatHistory.length,
}));
""")
    assert result == {
        "beforeLoadServerCount": 0,
        "afterFirstLoad": ["chat_1", "chat_a", "chat_b"],
        "legacyAfterMigrate": None,
        "afterSecondLoadCount": 3,
    }


def test_all_chat_admin_fetches_send_api_key_authorization_header():
    result = _run(
        """
localStorage.setItem(API_KEY_STORAGE_KEY, 'secret-key');
localStorage.setItem(CHAT_HISTORY_STORAGE_KEY, JSON.stringify([
    {id: 'legacy_chat', title: 'Legacy', messages: [], updatedAt: '2026-01-01T00:00:00Z'},
]));
app.chatSessions.chat_1 = {messages: [], model: 'model', systemPrompt: '',
                           modelSettingsByModel: {}};
app.saveCurrentChat('chat_1', [{
    id: 'u1',
    role: 'user',
    content: [{type: 'image_url', image_url: {url: 'data:image/png;base64,AQID'}}],
}]);
await flushSaves();
await app.patchChatMetadataOnServer('chat_1', {pinned: true});
await app.downloadChats();
const saved = serverChats.get('chat_1');
app._attachmentDataUrlCache = {};
await app.fetchAttachmentDataUrl(saved.messages[0].content[0].image_url.attachment_id);
await app.loadChatHistory();
delete app.chatSessions.chat_1;
await app.exportChatAsMarkdown({id: 'chat_1'});
await app.deleteChatFromServer('chat_1');
console.log(JSON.stringify(fetchLog));
""",
        [*METHODS, *MARKDOWN_AND_SHORTCUT_METHODS],
    )
    chat_requests = [
        entry for entry in result if entry["url"].startswith("/admin/api/chats")
    ]
    assert chat_requests
    for entry in chat_requests:
        assert entry["headers"].get("Authorization") == "Bearer secret-key", entry
        assert entry["headers"].get("Content-Type") == (
            "application/json" if entry["method"] in ("POST", "PUT", "PATCH") else None
        ), entry


MARKDOWN_AND_SHORTCUT_METHODS = [
    "untitledChatTitle",
    "displayChatTitle",
    "isPlaceholderChatTitle",
    "getTextContent",
    "normalizeCopyText",
    "getCopyableMarkdown",
    "extractThinking",
    "sanitizeMarkdownFilename",
    "formatChatAsMarkdown",
    "downloadBlob",
    "exportChatAsMarkdown",
    "_isTypingTarget",
    "handleGlobalKeydown",
]


def test_format_chat_as_markdown_strips_thinking_and_formats_roles():
    result = _run(
        """
const chat = {
    id: 'chat_1',
    title: 'MLX Quantization Notes',
    messages: [
        {role: 'user', content: [{type: 'text', text: 'How do I quantize?'}]},
        {role: 'assistant', content: '<think>internal reasoning</think>Use 4-bit affine quantization.'},
        {role: 'assistant', content: '<think>only thinking</think>'},
    ],
};
const untitled = {
    id: 'chat_2',
    title: 'chat.untitled_title',
    messages: [{role: 'user', content: 'Hello'}],
};
console.log(JSON.stringify({
    formatted: app.formatChatAsMarkdown(chat),
    untitled: app.formatChatAsMarkdown(untitled),
}));
""",
        MARKDOWN_AND_SHORTCUT_METHODS,
    )
    assert result["formatted"] == (
        "# MLX Quantization Notes\n\n"
        "## User\n\n"
        "How do I quantize?\n\n"
        "## Assistant\n\n"
        "Use 4-bit affine quantization.\n"
    )
    assert result["untitled"] == "# Untitled Chat\n\n## User\n\nHello\n"


def test_sanitize_markdown_filename_strips_unsafe_characters():
    result = _run(
        """
console.log(JSON.stringify({
    normal: app.sanitizeMarkdownFilename('MLX Quantization Notes'),
    unsafe: app.sanitizeMarkdownFilename('../Fix: foo/bar? *baz* <script>|"test"'),
    empty: app.sanitizeMarkdownFilename('??? / :::'),
    unicode: app.sanitizeMarkdownFilename('量化 笔记: v2'),
}));
""",
        MARKDOWN_AND_SHORTCUT_METHODS,
    )
    assert result == {
        "normal": "mlx-quantization-notes.md",
        "unsafe": "fix-foobar-baz-scripttest.md",
        "empty": "chat.md",
        "unicode": "量化-笔记-v2.md",
    }


def test_export_chat_as_markdown_downloads_file_and_handles_empty_chat():
    result = _run(
        """
app.exportChatAsMarkdown({id: 'empty', title: 'Empty', messages: []});
app.exportChatAsMarkdown(null);
app.exportChatAsMarkdown({
    id: 'chat_1',
    title: 'FastAPI Streaming: Fix/v2',
    messages: [
        {role: 'user', content: 'Ping'},
        {role: 'assistant', content: 'Pong'},
    ],
});
const downloadedText = downloads[0] ? await downloads[0].blob.text() : null;
const downloadedType = downloads[0] ? downloads[0].blob.type : null;
console.log(JSON.stringify({
    toasts,
    downloadCount: downloads.length,
    filename: downloads[0]?.download,
    mimeType: downloadedType,
    text: downloadedText,
}));
""",
        MARKDOWN_AND_SHORTCUT_METHODS,
    )
    assert result["toasts"] == [
        {"level": "info", "message": "No messages to export."},
        {"level": "info", "message": "No messages to export."},
    ]
    assert result["downloadCount"] == 1
    assert result["filename"] == "fastapi-streaming-fixv2.md"
    assert result["mimeType"].startswith("text/markdown")
    assert result["text"] == (
        "# FastAPI Streaming: Fix/v2\n\n## User\n\nPing\n\n## Assistant\n\nPong\n"
    )


def test_handle_global_keydown_dispatches_modifier_shortcuts_and_guards_ime():
    result = _run(
        """
const makeEvent = (overrides) => {
    const ev = {
        key: '',
        metaKey: false,
        ctrlKey: false,
        shiftKey: false,
        altKey: false,
        isComposing: false,
        keyCode: 0,
        defaultPrevented: false,
        target: {tagName: 'BODY', isContentEditable: false},
        preventDefault() { this.defaultPrevented = true; },
        ...overrides,
    };
    return ev;
};

// IME composition is ignored
const composing = makeEvent({key: 'k', metaKey: true, isComposing: true});
app.handleGlobalKeydown(composing);

// Cmd+K opens sidebar and focuses search input
app.sidebarOpen = false;
const cmdK = makeEvent({key: 'k', metaKey: true});
app.handleGlobalKeydown(cmdK);
const afterCmdK = {
    prevented: cmdK.defaultPrevented,
    sidebarOpen: app.sidebarOpen,
    searchFocused: app.searchFocused,
    searchSelected: app.searchSelected,
};

// Ctrl+Shift+O starts a new chat
const ctrlShiftO = makeEvent({key: 'O', ctrlKey: true, shiftKey: true});
app.handleGlobalKeydown(ctrlShiftO);

// Cmd+B toggles sidebar
const cmdB = makeEvent({key: 'b', metaKey: true});
app.handleGlobalKeydown(cmdB);
const afterCmdB = {prevented: cmdB.defaultPrevented, sidebarOpen: app.sidebarOpen};

// Cmd+Shift+E exports active chat as Markdown
app.currentChatId = 'chat_active';
app.chatHistory = [{
    id: 'chat_active',
    title: 'Active Chat',
    messages: [{role: 'user', content: 'Hi'}, {role: 'assistant', content: 'Hello'}],
}];
app.messages = app.chatHistory[0].messages;
const cmdShiftE = makeEvent({key: 'E', metaKey: true, shiftKey: true});
app.handleGlobalKeydown(cmdShiftE);

// Bare ? does not open shortcuts help (WCAG 2.1.4)
const question = makeEvent({key: '?'});
app.handleGlobalKeydown(question);
const bareQuestion = {
    prevented: question.defaultPrevented,
    showShortcutsHelp: app.showShortcutsHelp,
};

// Cmd+Shift+/ and Ctrl+Alt+/ do not open shortcuts help
const cmdShiftSlash = makeEvent({key: '?', code: 'Slash', metaKey: true, shiftKey: true});
app.handleGlobalKeydown(cmdShiftSlash);
const ctrlAltSlash = makeEvent({key: '/', code: 'Slash', ctrlKey: true, altKey: true});
app.handleGlobalKeydown(ctrlAltSlash);
const ignoredSlashCombos = {
    shiftPrevented: cmdShiftSlash.defaultPrevented,
    altPrevented: ctrlAltSlash.defaultPrevented,
    showShortcutsHelp: app.showShortcutsHelp,
};

// Cmd/Ctrl + / opens shortcuts help, Escape closes it, and code='Slash' toggles it
const cmdSlash = makeEvent({key: '/', metaKey: true});
app.handleGlobalKeydown(cmdSlash);
const helpOpened = {
    prevented: cmdSlash.defaultPrevented,
    showShortcutsHelp: app.showShortcutsHelp,
};
const esc = makeEvent({key: 'Escape'});
app.handleGlobalKeydown(esc);
const helpClosed = !app.showShortcutsHelp;

const ctrlCodeSlash = makeEvent({key: '-', code: 'Slash', ctrlKey: true});
app.handleGlobalKeydown(ctrlCodeSlash);
const codeSlashOpened = {
    prevented: ctrlCodeSlash.defaultPrevented,
    showShortcutsHelp: app.showShortcutsHelp,
};
const ctrlCodeSlashToggle = makeEvent({key: '-', code: 'Slash', ctrlKey: true});
app.handleGlobalKeydown(ctrlCodeSlashToggle);
const codeSlashToggledClosed = !app.showShortcutsHelp;

console.log(JSON.stringify({
    composingPrevented: composing.defaultPrevented,
    afterCmdK,
    ctrlShiftOPrevented: ctrlShiftO.defaultPrevented,
    newChatCalls: app.newChatCalls,
    afterCmdB,
    cmdShiftEPrevented: cmdShiftE.defaultPrevented,
    exportedFilename: downloads[0]?.download,
    bareQuestion,
    ignoredSlashCombos,
    helpOpened,
    helpClosed,
    codeSlashOpened,
    codeSlashToggledClosed,
}));
""",
        MARKDOWN_AND_SHORTCUT_METHODS,
    )
    assert result == {
        "composingPrevented": False,
        "afterCmdK": {
            "prevented": True,
            "sidebarOpen": True,
            "searchFocused": 1,
            "searchSelected": 1,
        },
        "ctrlShiftOPrevented": True,
        "newChatCalls": 1,
        "afterCmdB": {"prevented": True, "sidebarOpen": False},
        "cmdShiftEPrevented": True,
        "exportedFilename": "active-chat.md",
        "bareQuestion": {"prevented": False, "showShortcutsHelp": False},
        "ignoredSlashCombos": {
            "shiftPrevented": False,
            "altPrevented": False,
            "showShortcutsHelp": False,
        },
        "helpOpened": {"prevented": True, "showShortcutsHelp": True},
        "helpClosed": True,
        "codeSlashOpened": {"prevented": True, "showShortcutsHelp": True},
        "codeSlashToggledClosed": True,
    }
