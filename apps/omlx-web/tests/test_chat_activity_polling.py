# SPDX-License-Identifier: Apache-2.0
"""Regression tests for consolidated chat activity polling in chat.html."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

CHAT_TEMPLATE = (
    Path(__file__).parents[1] / "omlx_web" / "templates" / "chat.html"
)


def _extract_method(source: str, signature: str) -> str:
    """Extract a JS method definition starting at signature using brace matching."""
    needle = f"{signature} {{"
    start = source.index(needle)
    brace_start = start + len(needle) - 1
    depth = 0
    in_single = False
    in_double = False
    in_template = False
    escaped = False
    i = brace_start
    while i < len(source):
        ch = source[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and (in_single or in_double or in_template):
            escaped = True
            i += 1
            continue
        if in_single:
            if ch == "'":
                in_single = False
        elif in_double:
            if ch == '"':
                in_double = False
        elif in_template:
            if ch == "`":
                in_template = False
        else:
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "`":
                in_template = True
            elif ch == "/" and i + 1 < len(source) and source[i + 1] == "/":
                nl = source.find("\n", i)
                i = len(source) if nl == -1 else nl + 1
                continue
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[start : i + 1]
        i += 1
    raise ValueError(f"Unmatched braces for method {signature}")


def _extract_visibility_listener(source: str) -> str:
    start = source.index("document.addEventListener('visibilitychange'")
    end = source.index("}, 300);", start)
    close = source.index("});", end) + 3
    return source[start:close]


def _run_node_harness(script: str) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required for JS polling behavior tests")

    source = CHAT_TEMPLATE.read_text(encoding="utf-8")
    methods = [
        _extract_method(source, "ensureStatsPollingForCurrentChat()"),
        _extract_method(source, "startPrefillPolling(chatId)"),
        _extract_method(source, "stopPrefillPolling(chatId)"),
        _extract_method(source, "applyPromptProgress(chatId, progress)"),
        _extract_method(source, "_updatePrefillStatus(chatId, stream, data)"),
        _extract_method(source, "async fetchStats()"),
        _extract_method(
            source,
            "startStatsPolling(chatId = this.currentChatId, { resetRecentStats = true } = {})",
        ),
        _extract_method(source, "stopStatsPolling()"),
    ]
    visibility_snippet = _extract_visibility_listener(source)
    methods_js = ",\n        ".join(methods)

    harness = f"""
const listeners = {{}};
const scheduledTimeouts = new Map();
let nextTimerId = 1;
let fetchCalls = [];
let fetchBehavior = async (url, opts) => ({{
    ok: true,
    json: async () => ({{ active_models: {{ models: [] }} }}),
}});

global.document = {{
    hidden: false,
    visibilityState: 'visible',
    addEventListener(event, fn) {{
        listeners[event] = fn;
    }},
}};

global.window = {{
    t(key) {{
        const map = {{
            'chat.status.loading_model': 'Loading model',
            'chat.status.generating': 'Generating',
            'chat.status.prefilling': 'Prefilling',
            'chat.status.prefilling_percent': 'Prefilling {{percent}}%{{speed}}',
            'chat.stats.tokens_per_second_suffix': 'tok/s',
        }};
        return map[key] || key;
    }},
}};

global.fetch = (url, opts) => {{
    fetchCalls.push({{ url, opts }});
    return fetchBehavior(url, opts);
}};

global.setTimeout = (fn, delay) => {{
    const id = nextTimerId++;
    scheduledTimeouts.set(id, {{ fn, delay }});
    return id;
}};

global.clearTimeout = (id) => {{
    scheduledTimeouts.delete(id);
}};

function createApp() {{
    const app = {{
        currentChatId: 'chat-1',
        currentModel: 'qwen-3',
        apiKeySet: false,
        statsInterval: null,
        _statsPollInFlight: false,
        _statsPollingActive: false,
        _modelsVisibilityTimer: null,
        recentStats: {{ avg_prefill_tps: 0, avg_generation_tps: 0, thinking_time: 0, total_time: 0 }},
        chatSessions: {{
            'chat-1': {{ model: 'qwen-3', messages: [] }},
            'chat-2': {{ model: 'qwen-3', messages: [] }},
        }},
        streamSessions: {{}},
        contextTokensByChat: {{}},
        claimedCalls: 0,
        loadModelsCalls: 0,
        getChatSession(chatId) {{
            return this.chatSessions[chatId] || null;
        }},
        getStreamSession(chatId, create = false) {{
            if (!this.streamSessions[chatId] && create) {{
                this.streamSessions[chatId] = {{
                    isStreaming: false,
                    _prefillPolling: false,
                    engineStatus: null,
                    statusLog: [],
                    _statusStart: Date.now(),
                    _statsRequestId: null,
                    _liveFooterStats: null,
                    _promptProgress: null,
                    sourceModel: 'qwen-3',
                }};
            }}
            return this.streamSessions[chatId] || null;
        }},
        anyChatStreaming() {{
            return Object.values(this.streamSessions).some(s => s?.isStreaming);
        }},
        isCurrentChatStreaming() {{
            return Boolean(this.getStreamSession(this.currentChatId, false)?.isStreaming);
        }},
        resolveGatewayModelId(id) {{
            return id;
        }},
        claimStatsRequests(data) {{
            this.claimedCalls += 1;
        }},
        setEngineStatus(chatId, status) {{
            const stream = this.getStreamSession(chatId, true);
            stream.engineStatus = status;
        }},
        computeLiveFooterStats(chatId, stream, data) {{
            const model = (data.active_models?.models || [])[0];
            const gen = model?.generating?.[0];
            return {{
                avg_prefill_tps: 0,
                avg_generation_tps: gen?.tokens_per_second || 0,
                thinking_time: 0,
                total_time: '0.1',
                prompt_tokens: gen?.prompt_tokens || 10,
                thinking_tokens: 0,
                total_tokens: gen?.generated_tokens || 5,
            }};
        }},
        rememberContextTokens(chatId, count) {{
            this.contextTokensByChat[chatId] = count;
        }},
        async loadModels() {{
            this.loadModelsCalls += 1;
        }},
        async loadModelCapabilities() {{}},
        {methods_js},
    }};
    (function() {{
        {visibility_snippet}
    }}).call(app);
    return app;
}}

(async () => {{
    {script}
}})().then((result) => {{
    process.stdout.write(JSON.stringify(result));
}}).catch((err) => {{
    console.error(err);
    process.exit(1);
}});
"""
    proc = subprocess.run(
        [node, "-e", harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_chat_template_uses_single_activity_poller_without_setinterval():
    source = CHAT_TEMPLATE.read_text(encoding="utf-8")

    assert "/admin/api/stats" not in source
    assert "fetch('/admin/api/activity', { credentials: 'same-origin' })" in source
    assert "_prefillInterval" not in source
    assert "_pollPrefill(" not in source

    for sig in (
        "ensureStatsPollingForCurrentChat()",
        "startPrefillPolling(chatId)",
        "stopPrefillPolling(chatId)",
        "async fetchStats()",
        "startStatsPolling(chatId = this.currentChatId, { resetRecentStats = true } = {})",
        "stopStatsPolling()",
    ):
        method = _extract_method(source, sig)
        assert "setInterval(" not in method

    ensure_method = _extract_method(source, "ensureStatsPollingForCurrentChat()")
    assert "this.startStatsPolling(this.currentChatId, { resetRecentStats: false })" in ensure_method


def test_inflight_guard_and_network_error_recovery():
    result = _run_node_harness(
        """
        const app = createApp();
        const s1 = app.getStreamSession('chat-1', true);
        s1.isStreaming = true;

        let resolveFirst;
        fetchBehavior = () => new Promise((resolve) => {
            resolveFirst = () => resolve({
                ok: true,
                json: async () => ({
                    active_models: {
                        models: [{ id: 'qwen-3', generating: [{ request_id: 'r1', generated_tokens: 12, tokens_per_second: 45, prompt_tokens: 20 }] }]
                    }
                })
            });
        });

        app.startStatsPolling('chat-1');
        // Concurrent calls while first fetch is in flight must not overlap.
        app.ensureStatsPollingForCurrentChat();
        await app.fetchStats();
        const callsWhileInFlight = fetchCalls.length;
        const inFlightFlag = app._statsPollInFlight;

        resolveFirst();
        await new Promise((r) => setImmediate(r));
        const inFlightAfterResolve = app._statsPollInFlight;
        const scheduledAfterResolve = scheduledTimeouts.size;
        const nextDelay = [...scheduledTimeouts.values()][0]?.delay ?? null;

        // Simulate network error on the next tick and confirm recovery.
        const nextTick = [...scheduledTimeouts.values()][0].fn;
        fetchBehavior = async () => { throw new Error('network down'); };
        const origErr = console.error;
        console.error = () => {};
        await nextTick();
        console.error = origErr;

        return {
            urls: fetchCalls.map(c => c.url),
            callsWhileInFlight,
            inFlightFlag,
            inFlightAfterResolve,
            scheduledAfterResolve,
            nextDelay,
            inFlightAfterError: app._statsPollInFlight,
            scheduledAfterError: scheduledTimeouts.size,
            recentGenTps: app.recentStats.avg_generation_tps,
        };
        """
    )

    assert result["urls"] == ["/admin/api/activity", "/admin/api/activity"]
    assert result["callsWhileInFlight"] == 1
    assert result["inFlightFlag"] is True
    assert result["inFlightAfterResolve"] is False
    assert result["scheduledAfterResolve"] == 1
    assert result["nextDelay"] == 200
    assert result["inFlightAfterError"] is False
    assert result["scheduledAfterError"] == 1
    assert result["recentGenTps"] == 45


def test_prefill_status_updates_folded_into_fetch_stats_and_preserves_wrench():
    result = _run_node_harness(
        """
        const app = createApp();
        const s1 = app.getStreamSession('chat-1', true);
        const s2 = app.getStreamSession('chat-2', true);
        s1.isStreaming = true;
        s2.isStreaming = true;
        s2.engineStatus = { text: 'Calling tools', icon: 'wrench' };

        app.startStatsPolling('chat-1');
        app.stopStatsPolling();
        await new Promise((r) => setImmediate(r));

        // Recursive tool round: startPrefillPolling shares the single loop.
        fetchBehavior = async () => ({
            ok: true,
            json: async () => ({
                active_models: {
                    models: [{
                        id: 'qwen-3',
                        prefilling: [{ request_id: 'r1', processed: 50, total: 100, speed: 200 }],
                        generating: [],
                    }]
                }
            })
        });
        fetchCalls = [];
        app.startPrefillPolling('chat-1');
        s2._prefillPolling = true;
        await new Promise((r) => setImmediate(r));

        const statusAfterPrefill = s1.engineStatus?.text;
        const wrenchPreserved = s2.engineStatus;

        // applyPromptProgress clears _prefillPolling so subsequent polls do not overwrite status.
        app.applyPromptProgress('chat-1', { processed: 80, total: 100, cache: 0, time_ms: 100 });
        const prefillFlagAfterProgress = s1._prefillPolling;
        s1.engineStatus = { text: 'Custom after progress' };
        await app.fetchStats();
        const statusAfterFlagCleared = s1.engineStatus?.text;

        return {
            fetchCount: fetchCalls.length,
            statusAfterPrefill,
            wrenchPreserved,
            prefillFlagAfterProgress,
            statusAfterFlagCleared,
            pollingActive: app._statsPollingActive,
        };
        """
    )

    assert result["fetchCount"] == 2
    assert result["statusAfterPrefill"] == "Prefilling 50% · 200 tok/s"
    assert result["wrenchPreserved"] == {"text": "Calling tools", "icon": "wrench"}
    assert result["prefillFlagAfterProgress"] is False
    assert result["statusAfterFlagCleared"] == "Custom after progress"
    assert result["pollingActive"] is True


def test_hidden_tab_pauses_polling_and_visibilitychange_resumes_when_streaming():
    result = _run_node_harness(
        """
        const app = createApp();
        const s1 = app.getStreamSession('chat-1', true);
        s1.isStreaming = true;

        app.startStatsPolling('chat-1');
        await new Promise((r) => setImmediate(r));
        const callsBeforeHide = fetchCalls.length;
        const scheduledBeforeHide = scheduledTimeouts.size;

        // Hide tab: pending timer is cleared and fetchStats becomes a no-op.
        document.hidden = true;
        document.visibilityState = 'hidden';
        listeners.visibilitychange();
        const scheduledWhileHidden = scheduledTimeouts.size;
        await app.fetchStats();
        const callsWhileHidden = fetchCalls.length;

        // Return to visible tab while streaming: immediate refresh and rescheduled timer.
        document.hidden = false;
        document.visibilityState = 'visible';
        listeners.visibilitychange();
        await new Promise((r) => setImmediate(r));
        const callsAfterResume = fetchCalls.length;
        const scheduledAfterResume = scheduledTimeouts.size;

        // Stop streaming and toggle visibility: idle tabs do not start polling.
        s1.isStreaming = false;
        app.stopStatsPolling();
        document.hidden = true;
        document.visibilityState = 'hidden';
        listeners.visibilitychange();
        document.hidden = false;
        document.visibilityState = 'visible';
        listeners.visibilitychange();
        await new Promise((r) => setImmediate(r));

        return {
            callsBeforeHide,
            scheduledBeforeHide,
            scheduledWhileHidden,
            callsWhileHidden,
            callsAfterResume,
            scheduledAfterResume,
            callsWhenIdle: fetchCalls.length,
            scheduledWhenIdle: scheduledTimeouts.size,
        };
        """
    )

    assert result["callsBeforeHide"] == 1
    assert result["scheduledBeforeHide"] == 1
    assert result["scheduledWhileHidden"] == 0
    assert result["callsWhileHidden"] == 1
    assert result["callsAfterResume"] == 2
    assert result["scheduledAfterResume"] == 1
    assert result["callsWhenIdle"] == 2
    assert result["scheduledWhenIdle"] == 0
