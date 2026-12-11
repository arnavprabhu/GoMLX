# SPDX-License-Identifier: Apache-2.0
"""Exercise the chat page's "Download chats" export (#4060)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

CHAT_TEMPLATE = Path(__file__).parents[1] / "omlx_web" / "templates" / "chat.html"

METHODS = [
    "isTemporaryChat",
    "toggleTemporaryChat",
    "discardTemporaryChat",
    "resetStreamSession",
    "createThinkingState",
    "messageForStorage",
    "saveCurrentChat",
    "saveChatHistory",
    "sortChatHistory",
    "cloneData",
    "downloadChats",
    "loadChatHistory",
]


def _sources():
    source = CHAT_TEMPLATE.read_text()
    consts = [
        re.search(r"^ *const " + name + r" = [^\n]*;$", source, re.M).group()
        for name in ("MAX_CHAT_HISTORY_SIZE", "CHAT_HISTORY_STORAGE_KEY")
    ]
    methods = [
        re.search(
            r"^( +)(?:async )?" + name + r"\(.*?\) \{.*?^\1\},",
            source,
            re.M | re.S,
        ).group()
        for name in METHODS
    ]
    return "\n".join(consts), "\n".join(methods)


def _run(body: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise Chat JavaScript")
    consts, methods = _sources()
    script = (
        consts
        + """
const store = new Map();
const localStorage = {
    quota: Infinity,
    getItem: key => (store.has(key) ? store.get(key) : null),
    setItem(key, value) {
        if (String(value).length > this.quota) {
            const err = new Error('The quota has been exceeded.');
            err.name = 'QuotaExceededError';
            throw err;
        }
        store.set(key, String(value));
    },
};
let exported = null;
const URL = {createObjectURL: blob => { exported = blob; return 'blob:chats'; },
             revokeObjectURL() {}};
const document = {
    createElement: () => ({click() {}}),
    body: {appendChild() {}, removeChild() {}},
};
console.error = () => {};
console.warn = () => {};
"""
        + "const app = {"
        + methods
        + "};\n"
        + """
app.chatHistory = [];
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
app.resolveGatewayModelId = model => model;
const exportedChats = async () => {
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


def test_export_keeps_messages_that_exceed_the_storage_quota():
    result = _run("""
const systemPrompt = 'context '.repeat(1000);
const session = {messages: [], model: 'model', systemPrompt, modelSettingsByModel: {}};
app.chatSessions.chat_1 = session;
app.systemPrompt = systemPrompt;
app.saveCurrentChat('chat_1');
localStorage.quota = localStorage.getItem(CHAT_HISTORY_STORAGE_KEY).length + 100;
session.messages.push({id: 'u1', role: 'user', content: 'question'});
session.messages.push({id: 'a1', role: 'assistant', content: 'answer',
                       meta: {systemPrompt}});
app.saveCurrentChat('chat_1', session.messages, session.model, systemPrompt);
const stored = JSON.parse(localStorage.getItem(CHAT_HISTORY_STORAGE_KEY));
const chats = await exportedChats();
console.log(JSON.stringify({
    storedMessages: stored[0].messages.length,
    exported: chats.map(c => ({id: c.id, systemPrompt: c.systemPrompt === systemPrompt,
                               messages: c.messages.map(m => [m.role, m.content])})),
}));
""")
    # Storage still holds the snapshot from before the quota hit.
    assert result["storedMessages"] == 0
    assert result["exported"] == [
        {
            "id": "chat_1",
            "systemPrompt": True,
            "messages": [["user", "question"], ["assistant", "answer"]],
        }
    ]


def test_temporary_chat_stays_out_of_history_and_export():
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
await app.toggleTemporaryChat();
session.messages.push({id: 'u1', role: 'user', content: 'secret'});
app.saveCurrentChat('chat_1');
const stream = {chatId: 'chat_1', isStreaming: true};
app.streamSessions.chat_1 = stream;
app.discardTemporaryChat('chat_1');
app.currentChatId = 'chat_2';
app.saveCurrentChat('chat_1', session.messages, 'model', '');
app.resetStreamSession(stream);
const stored = JSON.parse(localStorage.getItem(CHAT_HISTORY_STORAGE_KEY));
const chats = await exportedChats();
console.log(JSON.stringify({stored: stored.map(c => c.id),
                            exported: chats.map(c => c.id),
                            sessions: Object.keys(app.chatSessions)}));
""")
    assert result == {"stored": ["chat_old"], "exported": ["chat_old"],
                      "sessions": ["chat_old"]}


def test_export_keeps_the_current_chat_when_another_chat_is_pinned():
    """Pinned chats sort first, so the quota trim drops the chat in use."""
    result = _run("""
const systemPrompt = 'context '.repeat(1000);
const newSession = () => ({messages: [], model: 'model', systemPrompt, modelSettingsByModel: {}});
const say = (id, text) => {
    const s = app.chatSessions[id];
    s.messages.push({id: id + '_u' + s.messages.length, role: 'user', content: text});
    s.messages.push({id: id + '_a' + s.messages.length, role: 'assistant', content: 're: ' + text,
                     meta: {systemPrompt}});
    app.saveCurrentChat(id, s.messages, s.model, systemPrompt);
};
app.systemPrompt = systemPrompt;
app.chatSessions.chat_old = newSession();
say('chat_old', 'earlier question');
app.chatHistory.find(c => c.id === 'chat_old').pinned = true;
app.sortChatHistory();
app.saveChatHistory();
app.chatSessions.chat_1 = newSession();
app.currentChatId = 'chat_1';
say('chat_1', 'first');
localStorage.quota = localStorage.getItem(CHAT_HISTORY_STORAGE_KEY).length + 100;
say('chat_1', 'second');
const chats = await exportedChats();
console.log(JSON.stringify({chats}));
""")
    assert sorted(
        (c["id"], [m["content"] for m in c["messages"]]) for c in result["chats"]
    ) == [
        ("chat_1", ["first", "re: first", "second", "re: second"]),
        ("chat_old", ["earlier question", "re: earlier question"]),
    ]


def test_chat_started_before_history_loads_keeps_saved_chats():
    """New Chat can save before init() has loaded the history."""
    result = _run("""
localStorage.setItem(CHAT_HISTORY_STORAGE_KEY, JSON.stringify([
    {id: 'chat_a', title: 'A', messages: [], updatedAt: '2026-01-02T00:00:00Z'},
    {id: 'chat_b', title: 'B', messages: [], updatedAt: '2026-01-01T00:00:00Z'},
]));
app.chatHistoryPending = true;
app.chatSessions.chat_1 = {messages: [], model: 'model', systemPrompt: '',
                           modelSettingsByModel: {}};
app.saveCurrentChat('chat_1');
const ids = () => JSON.parse(localStorage.getItem(CHAT_HISTORY_STORAGE_KEY))
    .map(c => c.id);
const beforeLoad = ids();
app.loadChatHistory();
console.log(JSON.stringify({beforeLoad, after: ids()}));
""")
    assert result == {
        "beforeLoad": ["chat_a", "chat_b"],
        "after": ["chat_1", "chat_a", "chat_b"],
    }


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
    "exportChatAsMarkdown",
    "_isTypingTarget",
    "handleGlobalKeydown",
]


def _run_markdown_and_shortcuts(body: str):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise Chat JavaScript")
    assert node is not None
    source = CHAT_TEMPLATE.read_text()
    methods: list[str] = []
    for name in MARKDOWN_AND_SHORTCUT_METHODS:
        match = re.search(
            r"^( +)(?:async )?" + name + r"\(.*?\) \{.*?^\1\},",
            source,
            re.M | re.S,
        )
        assert match is not None, f"Could not find method {name} in chat.html"
        methods.append(match.group())
    script = (
        """
const resolveChatUntitledLabel = () => 'Untitled Chat';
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
let lastBlob = null;
const URL = {
    createObjectURL: blob => { lastBlob = blob; return 'blob:md'; },
    revokeObjectURL() {},
};
const document = {
    createElement: () => {
        const el = {
            href: '',
            download: '',
            click() { downloads.push({href: el.href, download: el.download, blob: lastBlob}); },
        };
        return el;
    },
    body: {appendChild() {}, removeChild() {}},
};
console.error = () => {};
console.warn = () => {};
const app = {
"""
        + "\n".join(methods)
        + """
};
app.chatHistory = [];
app.messages = [];
app.currentChatId = null;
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
(async () => {
"""
        + body
        + "\n})();\n"
    )
    return json.loads(subprocess.check_output([node, "-e", script], text=True))


def test_format_chat_as_markdown_strips_thinking_and_formats_roles():
    result = _run_markdown_and_shortcuts("""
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
""")
    assert result["formatted"] == (
        "# MLX Quantization Notes\n\n"
        "## User\n\n"
        "How do I quantize?\n\n"
        "## Assistant\n\n"
        "Use 4-bit affine quantization.\n"
    )
    assert result["untitled"] == "# Untitled Chat\n\n## User\n\nHello\n"


def test_sanitize_markdown_filename_strips_unsafe_characters():
    result = _run_markdown_and_shortcuts("""
console.log(JSON.stringify({
    normal: app.sanitizeMarkdownFilename('MLX Quantization Notes'),
    unsafe: app.sanitizeMarkdownFilename('../Fix: foo/bar? *baz* <script>|"test"'),
    empty: app.sanitizeMarkdownFilename('??? / :::'),
    unicode: app.sanitizeMarkdownFilename('量化 笔记: v2'),
}));
""")
    assert result == {
        "normal": "mlx-quantization-notes.md",
        "unsafe": "fix-foobar-baz-scripttest.md",
        "empty": "chat.md",
        "unicode": "量化-笔记-v2.md",
    }


def test_export_chat_as_markdown_downloads_file_and_handles_empty_chat():
    result = _run_markdown_and_shortcuts("""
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
""")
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
    result = _run_markdown_and_shortcuts("""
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

// ? still opens shortcuts help when not typing, Escape closes it
const question = makeEvent({key: '?'});
app.handleGlobalKeydown(question);
const helpOpened = app.showShortcutsHelp;
const esc = makeEvent({key: 'Escape'});
app.handleGlobalKeydown(esc);
const helpClosed = !app.showShortcutsHelp;

console.log(JSON.stringify({
    composingPrevented: composing.defaultPrevented,
    afterCmdK,
    ctrlShiftOPrevented: ctrlShiftO.defaultPrevented,
    newChatCalls: app.newChatCalls,
    afterCmdB,
    cmdShiftEPrevented: cmdShiftE.defaultPrevented,
    exportedFilename: downloads[0]?.download,
    helpOpened,
    helpClosed,
}));
""")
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
        "helpOpened": True,
        "helpClosed": True,
    }
