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

class FakeClassList {
    constructor(initial = '') {
        this._set = new Set(String(initial || '').split(/\s+/).filter(Boolean));
    }
    add(...cls) { cls.forEach(c => this._set.add(c)); }
    remove(...cls) { cls.forEach(c => this._set.delete(c)); }
    contains(c) { return this._set.has(c); }
    toggle(c) {
        if (this._set.has(c)) {
            this._set.delete(c);
            return false;
        }
        this._set.add(c);
        return true;
    }
    toString() { return [...this._set].join(' '); }
}

class FakeTextNode {
    constructor(data = '') {
        this.nodeType = 3;
        this.data = String(data ?? '');
        this.parentElement = null;
        this.isConnected = false;
        this.children = [];
    }
    get textContent() {
        return this.data;
    }
    set textContent(val) {
        this.data = String(val ?? '');
    }
}

class FakeElement {
    constructor(tagName = 'div') {
        this.tagName = tagName.toUpperCase();
        this.children = [];
        this.parentElement = null;
        this.dataset = {};
        this.attributes = {};
        this.id = '';
        this._classList = new FakeClassList();
        this._innerHTML = '';
        this._textContent = '';
        this.style = {};
        this.isConnected = false;
        this.writeCount = 0;
    }

    get className() { return this._classList.toString(); }
    set className(val) { this._classList = new FakeClassList(val); }
    get classList() { return this._classList; }

    get innerHTML() { return this._innerHTML; }
    set innerHTML(val) {
        this.writeCount += 1;
        this._innerHTML = String(val ?? '');
        this.children = [];
        this._parseMinimalChildren(this._innerHTML);
    }

    get textContent() {
        if (this.children.length > 0) {
            return this.children.map((c) => c.textContent).join('');
        }
        return this._textContent;
    }
    set textContent(val) {
        this.writeCount += 1;
        this._textContent = String(val ?? '');
        this._innerHTML = this._textContent;
        this.children = [];
    }

    _parseMinimalChildren(html) {
        if (!html) return;
        // Parse streaming roots
        if (html.includes('data-streaming-stable-root') && html.includes('data-streaming-tail-root')) {
            const stable = new FakeElement('div');
            stable.attributes['data-streaming-stable-root'] = 'true';
            const tail = new FakeElement('div');
            tail.attributes['data-streaming-tail-root'] = 'true';
            this.appendChild(stable);
            this.appendChild(tail);
            return;
        }
        // Parse active unclosed <think> container in tailRoot
        const contentIdMatch = html.match(/id="(thinking-content-think_\d+)"/);
        const toggleIdMatch = html.match(/id="(thinking-toggle-think_\d+)"/);
        if (contentIdMatch) {
            const container = new FakeElement('div');
            container.className = 'thinking-container';
            container.id = 'streaming-thinking-container';

            const btn = new FakeElement('button');
            btn.className = 'thinking-header';
            btn.attributes['aria-expanded'] = 'false';

            const toggle = new FakeElement('svg');
            toggle.className = 'thinking-toggle collapsed';
            if (toggleIdMatch) toggle.id = toggleIdMatch[1];
            btn.appendChild(toggle);

            const content = new FakeElement('div');
            content.className = 'thinking-content collapsed';
            content.id = contentIdMatch[1];
            const textMatch = html.match(/<div[^>]*id="thinking-content-think_\d+"[^>]*>([\s\S]*?)<\/div>/);
            content._textContent = textMatch ? textMatch[1] : '';

            container.appendChild(btn);
            container.appendChild(content);
            this.appendChild(container);
        }
    }

    setAttribute(name, value) {
        this.attributes[name] = String(value);
        if (name === 'id') this.id = String(value);
        if (name === 'class') this.className = String(value);
    }

    getAttribute(name) {
        if (name === 'id') return this.id || null;
        if (name === 'class') return this.className || null;
        return Object.prototype.hasOwnProperty.call(this.attributes, name)
            ? this.attributes[name]
            : null;
    }

    appendChild(child) {
        if (child.parentElement) {
            const idx = child.parentElement.children.indexOf(child);
            if (idx !== -1) child.parentElement.children.splice(idx, 1);
        }
        child.parentElement = this;
        this._setConnected(child, this.isConnected);
        this.children.push(child);
        return child;
    }

    insertBefore(newNode, referenceNode) {
        if (newNode.parentElement) {
            const oldIdx = newNode.parentElement.children.indexOf(newNode);
            if (oldIdx !== -1) newNode.parentElement.children.splice(oldIdx, 1);
        }
        newNode.parentElement = this;
        this._setConnected(newNode, this.isConnected);
        const refIdx = referenceNode ? this.children.indexOf(referenceNode) : -1;
        if (refIdx === -1) {
            this.children.push(newNode);
        } else {
            this.children.splice(refIdx, 0, newNode);
        }
        return newNode;
    }

    _setConnected(node, connected) {
        node.isConnected = connected;
        for (const ch of node.children) {
            this._setConnected(ch, connected);
        }
    }

    _matches(selector) {
        if (selector.startsWith('#')) {
            return this.id === selector.slice(1);
        }
        if (selector.startsWith('.')) {
            return this.classList.contains(selector.slice(1));
        }
        const attrMatch = selector.match(/^\[([^=\]]+)(?:="([^"]*)")?\]$/);
        if (attrMatch) {
            const [, attrName, attrVal] = attrMatch;
            if (!Object.prototype.hasOwnProperty.call(this.attributes, attrName)) return false;
            return attrVal === undefined ? true : this.attributes[attrName] === attrVal;
        }
        return this.tagName.toLowerCase() === selector.toLowerCase();
    }

    querySelector(selector) {
        for (const child of this.children) {
            if (typeof child._matches !== 'function') continue;
            if (child._matches(selector)) return child;
            const nested = child.querySelector(selector);
            if (nested) return nested;
        }
        return null;
    }

    querySelectorAll(selector) {
        const results = [];
        for (const child of this.children) {
            if (typeof child._matches !== 'function') continue;
            if (child._matches(selector)) results.push(child);
            results.push(...child.querySelectorAll(selector));
        }
        return results;
    }
}

function createStreamingHarness({ manualRaf = false, withKatex = true } = {}) {
    const storage = new Map();
    const localStorage = {
        getItem(k) { return storage.has(k) ? storage.get(k) : null; },
        setItem(k, v) { storage.set(k, String(v)); },
        removeItem(k) { storage.delete(k); },
    };

    const parseCalls = [];
    const sanitizeCalls = [];
    const copyButtonRoots = [];
    const mathRoots = [];
    const mathRenderCalls = [];
    const cancelledRafIds = [];
    let rafSeq = 0;
    const pendingRafs = new Map();
    const scheduledTimeouts = [];

    const streamingOutput = new FakeElement('div');
    streamingOutput.isConnected = true;
    const streamingThinkingOutput = new FakeElement('div');
    streamingThinkingOutput.isConnected = true;

    const documentObj = {
        documentElement: { setAttribute() {}, removeAttribute() {} },
        createElement(tag) {
            return new FakeElement(tag);
        },
        createTextNode(text) {
            return new FakeTextNode(text);
        },
        querySelector() {
            return null;
        },
        querySelectorAll() {
            return [];
        },
        getElementById(id) {
            return streamingOutput.querySelector(`#${id}`)
                || streamingThinkingOutput.querySelector(`#${id}`)
                || null;
        },
        addEventListener() {},
    };

    const windowObj = {
        innerWidth: 1280,
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        t: (key) => EN_STRINGS[key] || key,
        addEventListener() {},
        removeEventListener() {},
    };

    const context = {
        console: { log() {}, warn() {}, error() {} },
        localStorage,
        window: windowObj,
        document: documentObj,
        navigator: { clipboard: { writeText: async () => {} } },
        setTimeout: (fn, ms) => {
            const id = scheduledTimeouts.length + 1;
            scheduledTimeouts.push({ id, fn, ms });
            return id;
        },
        clearTimeout() {},
        setInterval: () => 0,
        clearInterval() {},
        requestAnimationFrame: (cb) => {
            const id = ++rafSeq;
            if (manualRaf) {
                pendingRafs.set(id, cb);
            } else {
                cb();
            }
            return id;
        },
        cancelAnimationFrame: (id) => {
            cancelledRafIds.push(id);
            pendingRafs.delete(id);
        },
        AbortController,
        TextDecoder,
        TextEncoder,
        FormData,
        Blob,
        URL,
        marked: {
            use() {},
            parse(s) {
                const str = String(s);
                parseCalls.push(str);
                return `<p>${str}</p>`;
            },
            Renderer: class {},
        },
        markedHighlight: { markedHighlight: (opts) => opts },
        hljs: {
            getLanguage: () => null,
            highlight: (s) => ({ value: s }),
            highlightAuto: (s) => ({ value: s }),
        },
        DOMPurify: {
            sanitize(html) {
                const str = String(html);
                sanitizeCalls.push(str);
                return str.replace(/<script[\s\S]*?<\/script>/gi, '');
            },
        },
        fetch: async () => { throw new Error('unexpected fetch'); },
    };

    if (withKatex) {
        context.renderMathInElement = (root) => {
            mathRenderCalls.push({ root, connected: root.isConnected });
        };
    }

    vm.createContext(context);
    vm.runInContext(COMMON_JS, context);
    vm.runInContext(CHAT_SCRIPT, context);
    const app = context.chatApp();
    app.$refs = { streamingOutput, streamingThinkingOutput };
    app.$nextTick = (cb) => cb();
    app.currentChatId = 'chat-1';
    app.scrollToBottom = () => {};

    const origAddCodeCopyButtons = app.addCodeCopyButtons.bind(app);
    app.addCodeCopyButtons = (root) => {
        copyButtonRoots.push(root);
        return origAddCodeCopyButtons(root);
    };

    const origRenderMathInRoot = app.renderMathInRoot.bind(app);
    app.renderMathInRoot = (root, retries = 0) => {
        mathRoots.push({ root, retries, connected: Boolean(root?.isConnected) });
        return origRenderMathInRoot(root, retries);
    };

    function flushRafs() {
        const callbacks = [...pendingRafs.entries()];
        pendingRafs.clear();
        for (const [, cb] of callbacks) cb();
    }

    return {
        app,
        context,
        streamingOutput,
        streamingThinkingOutput,
        parseCalls,
        sanitizeCalls,
        copyButtonRoots,
        mathRoots,
        mathRenderCalls,
        cancelledRafIds,
        pendingRafs,
        scheduledTimeouts,
        flushRafs,
    };
}

test('template replaces thinking x-html with x-ref and x-effect while preserving aria-live', () => {
    assert.ok(
        CHAT_HTML.includes('x-ref="streamingThinkingOutput"'),
        'streamingThinkingOutput x-ref should be present'
    );
    assert.ok(
        CHAT_HTML.includes('x-effect="updateStreamingThinkingDOM(currentStream()?.streamingThinking, currentStream()?.streamingThinkingOpen)"'),
        'updateStreamingThinkingDOM x-effect should be wired on streamingThinkingOutput'
    );
    assert.ok(
        !CHAT_HTML.includes('x-html="renderMarkdown(currentStream()?.streamingThinking'),
        'unconditional x-html on streamingThinking must be removed'
    );
    assert.match(
        CHAT_HTML,
        /x-ref="streamingThinkingOutput"[^>]*aria-live="off"/s,
        'streamingThinkingOutput must preserve aria-live="off"'
    );
});

test('collapsed streamingThinking performs zero marked.parse, sanitize, and DOM writes until expanded', () => {
    const h = createStreamingHarness({ manualRaf: true });
    const stream = h.app.getStreamSession('chat-1', true);
    stream.isStreaming = true;
    stream.streamingThinkingOpen = false;

    for (let i = 0; i < 200; i++) {
        stream.streamingThinking += `Reasoning step ${i} with **markdown** and \`code\`.\n\n`;
        h.app.updateStreamingThinkingDOM(stream.streamingThinking, stream.streamingThinkingOpen);
    }
    h.flushRafs();

    assert.equal(h.parseCalls.length, 0, 'collapsed thinking must not call marked.parse');
    assert.equal(h.sanitizeCalls.length, 0, 'collapsed thinking must not call DOMPurify.sanitize');
    assert.equal(h.copyButtonRoots.length, 0, 'collapsed thinking must not run addCodeCopyButtons');
    assert.equal(h.mathRoots.length, 0, 'collapsed thinking must not run renderMathInRoot');
    assert.equal(h.streamingThinkingOutput.writeCount, 0, 'collapsed thinking must not write DOM');
    assert.equal(h.pendingRafs.size, 0, 'collapsed thinking must not queue rAF');

    // Expanding immediately triggers catch-up render without waiting for rAF
    h.app.toggleCurrentStreamThinking();
    assert.equal(stream.streamingThinkingOpen, true);
    assert.ok(h.parseCalls.length > 0, 'expanding thinking must immediately catch up render');
    assert.ok(h.sanitizeCalls.length > 0, 'expanding thinking must sanitize rendered HTML');

    const stableRoot = h.streamingThinkingOutput.querySelector('[data-streaming-stable-root]');
    assert.ok(stableRoot, 'thinking stable root must exist after expand');
    assert.equal(stableRoot.children.length, 1, 'catch-up render mounts a single promoted chunk');
    assert.equal(stableRoot.children[0].className, 'streaming-stable-chunk');
    assert.equal(h.copyButtonRoots.length, 1);
    assert.equal(h.copyButtonRoots[0], stableRoot.children[0]);
    assert.equal(h.mathRoots.length, 1);
    assert.equal(h.mathRoots[0].root, stableRoot.children[0]);

    // Subsequent x-effect tick with unchanged text does not re-parse
    const parsesAfterExpand = h.parseCalls.length;
    h.app.updateStreamingThinkingDOM(stream.streamingThinking, stream.streamingThinkingOpen);
    h.flushRafs();
    assert.equal(h.parseCalls.length, parsesAfterExpand, 'unchanged thinking text must not re-parse');
});

test('expanded streamingThinking coalesces updates via rAF and parses each completed block once', () => {
    const h = createStreamingHarness({ manualRaf: true });
    const stream = h.app.getStreamSession('chat-1', true);
    stream.isStreaming = true;
    stream.streamingThinkingOpen = true;

    const totalParagraphs = 60;
    for (let i = 0; i < totalParagraphs; i++) {
        // Multiple rapid deltas in the same frame coalesce to one rAF render
        stream.streamingThinking += `Step ${i}: `;
        h.app.updateStreamingThinkingDOM(stream.streamingThinking, true);
        stream.streamingThinking += `analyzing token ${i}.\n\n`;
        h.app.updateStreamingThinkingDOM(stream.streamingThinking, true);
        assert.equal(h.pendingRafs.size, 1, 'rapid thinking deltas should coalesce into one rAF');
        h.flushRafs();
    }

    const totalTextLen = stream.streamingThinking.length;
    const totalParsedChars = h.parseCalls.reduce((sum, s) => sum + s.length, 0);
    assert.ok(
        totalParsedChars <= totalTextLen * 2,
        `expected O(N) parsed chars (${totalParsedChars}) vs text length (${totalTextLen})`
    );
    const stableRoot = h.streamingThinkingOutput.querySelector('[data-streaming-stable-root]');
    assert.equal(stableRoot.children.length, totalParagraphs);
    assert.equal(h.copyButtonRoots.length, totalParagraphs);
    assert.equal(h.mathRoots.length, totalParagraphs);
});

test('main stream promotes stable chunks incrementally with single-pass sanitization and post-render helpers', () => {
    const h = createStreamingHarness();
    const stream = h.app.getStreamSession('chat-1', true);
    stream.isStreaming = true;
    assert.equal('stableText' in stream.streamRenderState, false, 'unused stableText must be removed');

    const paragraphCount = 80;
    for (let i = 0; i < paragraphCount; i++) {
        stream.streamingContent += `Paragraph ${i}: incremental markdown body with $x_${i}$ and <script>alert(1)</script>.\n\n`;
        h.app.updateStreamingDOM(stream.streamingContent);
    }

    const stableRoot = h.streamingOutput.querySelector('[data-streaming-stable-root]');
    const tailRoot = h.streamingOutput.querySelector('[data-streaming-tail-root]');
    assert.ok(stableRoot && tailRoot);
    assert.equal(stableRoot.children.length, paragraphCount, 'each promoted paragraph mounts as one chunk');

    for (const chunk of stableRoot.children) {
        assert.equal(chunk.className, 'streaming-stable-chunk');
        assert.ok(!chunk.innerHTML.includes('<script>'), 'DOMPurify must sanitize every promoted chunk');
    }

    // Linear parsed characters for completed blocks: each paragraph is parsed once when
    // promoted (no full-prefix re-parse). An open block stays in the tail and is re-parsed
    // on every frame until it closes.
    const totalChars = stream.streamingContent.length;
    const totalParsedChars = h.parseCalls.reduce((sum, s) => sum + s.length, 0);
    assert.equal(totalParsedChars, totalChars, 'each character should be parsed once across promotions');
    assert.equal(h.sanitizeCalls.length, h.parseCalls.length, 'DOMPurify.sanitize must run on every parsed chunk');

    // addCodeCopyButtons and renderMathInRoot run once per promoted chunkEl, never on stableRoot as a whole
    assert.equal(h.copyButtonRoots.length, paragraphCount);
    assert.equal(h.mathRoots.length, paragraphCount);
    for (let i = 0; i < paragraphCount; i++) {
        assert.equal(h.copyButtonRoots[i], stableRoot.children[i]);
        assert.equal(h.mathRoots[i].root, stableRoot.children[i]);
    }
    assert.equal(tailRoot.innerHTML, '');
});

test('findStableRenderCutoff with startIndex matches full scan and keeps unbalanced syntax in tail', () => {
    const h = createStreamingHarness();
    const parts = [
        'First paragraph.\n\n',
        '```js\nconst a = 1;\n\nconst b = 2;\n```\n\n',
        'Display math:\n$$\na^2 + b^2 = c^2\n$$\n\n',
        'Inline math $x + y$ and \\(u + v\\) and \\[m + n\\].\n\n',
        'Trailing open fence:\n```py\nprint("unfinished")',
    ];

    let text = '';
    let stableIndex = 0;
    for (const part of parts) {
        text += part;
        const fullCutoff = h.app.findStableRenderCutoff(text, 0);
        const incCutoff = h.app.findStableRenderCutoff(text, stableIndex);
        assert.equal(incCutoff, fullCutoff, `incremental cutoff must match full scan at len=${text.length}`);
        stableIndex = incCutoff;
    }

    // Unclosed code fence must stay in tail
    assert.ok(text.slice(stableIndex).includes('```py'));

    // Unclosed math delimiters stay in tail until closed
    const openDisplay = 'Intro.\n\n$$a + b\n\nstill math';
    assert.equal(h.app.findStableRenderCutoff(openDisplay, 0), 'Intro.\n\n'.length);
    const openInline = 'Intro.\n\nvalue $x + y\n\nstill math';
    assert.equal(h.app.findStableRenderCutoff(openInline, 0), 'Intro.\n\n'.length);
    const openBracket = 'Intro.\n\n\\[a + b\n\nstill math';
    assert.equal(h.app.findStableRenderCutoff(openBracket, 0), 'Intro.\n\n'.length);
    const openParen = 'Intro.\n\n\\(a + b\n\nstill math';
    assert.equal(h.app.findStableRenderCutoff(openParen, 0), 'Intro.\n\n'.length);

    // Boundary newline carryover: startIndex ends with '\n', next char is '\n'
    const splitNewline = 'Line one\n\nLine two';
    assert.equal(h.app.findStableRenderCutoff(splitNewline, 'Line one\n'.length), 'Line one\n\n'.length);
});

test('long paragraphs and tables are promoted whole at blank-line boundaries', () => {
    const longParagraph = Array.from(
        { length: 8 },
        (_, i) => `Sentence ${i} keeps the paragraph running well past the old 240 character cutoff.`
    ).join(' ');
    assert.ok(longParagraph.length > 240, 'fixture paragraph must exceed 240 characters');

    const paragraphHarness = createStreamingHarness();
    const paragraphStream = paragraphHarness.app.getStreamSession('chat-1', true);
    paragraphStream.isStreaming = true;
    const paragraphRoot = () => paragraphHarness.streamingOutput.querySelector('[data-streaming-stable-root]');

    for (const sentence of longParagraph.match(/[^.]+\.\s*/g)) {
        paragraphStream.streamingContent += sentence;
        paragraphHarness.app.updateStreamingDOM(paragraphStream.streamingContent);
        assert.equal(paragraphRoot().children.length, 0, 'an unfinished paragraph must stay in the tail');
    }
    paragraphStream.streamingContent += '\n\n';
    paragraphHarness.app.updateStreamingDOM(paragraphStream.streamingContent);
    assert.equal(paragraphRoot().children.length, 1, 'the paragraph is promoted once, whole');
    assert.ok(paragraphRoot().children[0].innerHTML.includes(longParagraph));

    const tableRows = [
        '| model | tokens | latency |',
        '| --- | --- | --- |',
        ...Array.from({ length: 10 }, (_, i) => `| model-${i} | ${1000 + i} | ${12.5 + i}ms |`),
    ];
    const table = tableRows.join('\n');
    assert.ok(table.length > 240, 'fixture table must exceed 240 characters');

    const tableHarness = createStreamingHarness();
    const tableStream = tableHarness.app.getStreamSession('chat-1', true);
    tableStream.isStreaming = true;
    const tableRoot = () => tableHarness.streamingOutput.querySelector('[data-streaming-stable-root]');

    for (const row of tableRows) {
        tableStream.streamingContent += `${row}\n`;
        tableHarness.app.updateStreamingDOM(tableStream.streamingContent);
        assert.equal(tableRoot().children.length, 0, 'a partial table must stay in the tail');
    }
    tableStream.streamingContent += '\n';
    tableHarness.app.updateStreamingDOM(tableStream.streamingContent);
    assert.equal(tableRoot().children.length, 1, 'the table is promoted once, whole');
    for (const row of tableRows) {
        assert.ok(tableRoot().children[0].innerHTML.includes(row));
    }
});

test('inline <think> promotes completed blocks once and preserves unclosed tail expand/collapse state', () => {
    const h = createStreamingHarness();
    const stream = h.app.getStreamSession('chat-1', true);
    stream.isStreaming = true;

    // 1. Open <think> arrives
    stream.streamingContent = '<think>First thought';
    h.app.updateStreamingDOM(stream.streamingContent);

    const stableRoot = h.streamingOutput.querySelector('[data-streaming-stable-root]');
    const tailRoot = h.streamingOutput.querySelector('[data-streaming-tail-root]');
    assert.equal(stableRoot.children.length, 0);

    const activeThinkId = stream.streamRenderState.activeThinkId;
    assert.ok(activeThinkId, 'active unclosed think id must be tracked');
    const contentEl = tailRoot.querySelector(`#thinking-content-${activeThinkId}`);
    assert.ok(contentEl, 'unclosed think content node must exist in tailRoot');
    assert.equal(contentEl.classList.contains('collapsed'), true);

    // Simulate user expanding the active <think> panel
    contentEl.classList.remove('collapsed');
    const tailWritesBefore = tailRoot.writeCount;

    // 2. More tokens arrive inside unclosed <think>
    stream.streamingContent += ' and more reasoning';
    h.app.updateStreamingDOM(stream.streamingContent);

    assert.equal(tailRoot.writeCount, tailWritesBefore, 'tailRoot must not be replaced while <think> is active');
    assert.equal(
        tailRoot.querySelector(`#thinking-content-${activeThinkId}`),
        contentEl,
        'active <think> node identity must be preserved'
    );
    assert.equal(contentEl.classList.contains('collapsed'), false, 'user expanded state must persist across frames');
    assert.equal(contentEl.textContent, 'First thought and more reasoning');

    // 3. Closing </think> promotes the completed block once into stableRoot
    const parsesBeforeClose = h.parseCalls.length;
    stream.streamingContent += '</think>';
    h.app.updateStreamingDOM(stream.streamingContent);

    assert.equal(stableRoot.children.length, 1, 'completed <think> block promoted once to stableRoot');
    assert.equal(stableRoot.children[0].className, 'streaming-stable-chunk');
    assert.ok(stableRoot.children[0].innerHTML.includes('thinking-container'));
    assert.equal(tailRoot.innerHTML, '', 'tailRoot cleared once <think> closes');
    const parsesAfterClose = h.parseCalls.length;
    assert.equal(parsesAfterClose - parsesBeforeClose, 1, 'completed <think> body parsed once');

    // 4. Subsequent answer paragraphs never re-parse the promoted <think> block
    stream.streamingContent += 'Final answer paragraph 1.\n\n';
    h.app.updateStreamingDOM(stream.streamingContent);
    stream.streamingContent += 'Final answer paragraph 2.\n\n';
    h.app.updateStreamingDOM(stream.streamingContent);

    assert.equal(stableRoot.children.length, 3);
    const thinkParses = h.parseCalls.filter(s => s.includes('First thought'));
    assert.equal(thinkParses.length, 1, 'completed <think> block must never be re-parsed');
});

test('chat switching, resetStreamSession, tool-round reset, and delayed KaTeX retry behave safely', () => {
    const h = createStreamingHarness({ manualRaf: true, withKatex: false });

    // Chat 1 streaming both content and expanded thinking
    const stream1 = h.app.getStreamSession('chat-1', true);
    stream1.isStreaming = true;
    stream1.streamingThinkingOpen = true;
    stream1.streamingThinking = 'Chat 1 thinking.\n\n';
    stream1.streamingContent = 'Chat 1 answer with $E=mc^2$.\n\n';
    h.app.updateStreamingThinkingDOM(stream1.streamingThinking, true);
    h.app.updateStreamingDOM(stream1.streamingContent);
    h.flushRafs();

    assert.equal(h.streamingOutput.dataset.streamChatId, 'chat-1');
    assert.equal(h.streamingThinkingOutput.dataset.streamChatId, 'chat-1');

    // Delayed KaTeX retry must target the live connected chunkEl
    assert.ok(h.scheduledTimeouts.length > 0, 'missing KaTeX should schedule retry');
    const chunkEl = h.streamingOutput.querySelector('[data-streaming-stable-root]').children[0];
    assert.equal(chunkEl.isConnected, true);
    const lateMathTargets = [];
    h.context.renderMathInElement = (root) => lateMathTargets.push({ root, connected: root.isConnected });
    h.scheduledTimeouts.forEach(t => t.fn());
    assert.ok(
        lateMathTargets.some(entry => entry.root === chunkEl && entry.connected),
        'delayed KaTeX retry must render into live attached chunkEl'
    );

    // Switch mid-stream to chat-2
    h.app.currentChatId = 'chat-2';
    const stream2 = h.app.getStreamSession('chat-2', true);
    stream2.isStreaming = true;
    stream2.streamingThinkingOpen = true;
    stream2.streamingThinking = 'Chat 2 thinking.\n\n';
    stream2.streamingContent = 'Chat 2 answer.\n\n';
    h.app.updateStreamingThinkingDOM(stream2.streamingThinking, true);
    h.app.updateStreamingDOM(stream2.streamingContent);
    h.flushRafs();

    assert.equal(h.streamingOutput.dataset.streamChatId, 'chat-2');
    assert.equal(h.streamingThinkingOutput.dataset.streamChatId, 'chat-2');
    const chat2Stable = h.streamingOutput.querySelector('[data-streaming-stable-root]');
    assert.equal(chat2Stable.children.length, 1);
    assert.ok(chat2Stable.children[0].innerHTML.includes('Chat 2 answer'));
    assert.ok(!chat2Stable.children[0].innerHTML.includes('Chat 1'));

    // Tool-round reset cancels pending rAFs and resets cursors/epochs for both content and thinking
    stream2.streamingContent += 'More before tool round.\n\n';
    stream2.streamingThinking += 'More thinking.\n\n';
    h.app.updateStreamingDOM(stream2.streamingContent);
    h.app.updateStreamingThinkingDOM(stream2.streamingThinking, true);
    assert.equal(h.pendingRafs.size, 2);

    const prevContentEpoch = stream2.streamRenderState.renderEpoch;
    const prevThinkingEpoch = stream2.thinkingRenderState.renderEpoch;
    h.app.resetStreamRenderState(stream2);
    assert.equal(h.pendingRafs.size, 0, 'resetStreamRenderState must cancel both pending rAFs');
    assert.equal(stream2.streamRenderState.stableIndex, 0);
    assert.equal(stream2.thinkingRenderState.stableIndex, 0);
    assert.equal(stream2.streamRenderState.renderEpoch, prevContentEpoch + 1);
    assert.equal(stream2.thinkingRenderState.renderEpoch, prevThinkingEpoch + 1);

    // Next round on the SAME chat wipes previous round's DOM cleanly
    stream2.streamingContent = 'Round 2 answer.\n\n';
    h.app.updateStreamingDOM(stream2.streamingContent);
    h.flushRafs();
    const round2Stable = h.streamingOutput.querySelector('[data-streaming-stable-root]');
    assert.equal(round2Stable.children.length, 1);
    assert.ok(round2Stable.children[0].innerHTML.includes('Round 2 answer'));
    assert.ok(!round2Stable.children[0].innerHTML.includes('Chat 2 answer'));

    // resetStreamSession cancels pending rAFs and resets thinking state
    stream2.streamingContent += 'Extra\n\n';
    stream2.streamingThinking = 'Round 2 thinking\n\n';
    stream2.streamingThinkingOpen = true;
    h.app.updateStreamingDOM(stream2.streamingContent);
    h.app.updateStreamingThinkingDOM(stream2.streamingThinking, true);
    assert.equal(h.pendingRafs.size, 2);
    h.app.resetStreamSession(stream2);
    assert.equal(h.pendingRafs.size, 0, 'resetStreamSession must cancel both content and thinking rAFs');
    assert.equal(stream2._domUpdateRaf, null);
    assert.equal(stream2._thinkingDomUpdateRaf, null);
    assert.equal(stream2.streamingThinkingOpen, false);
});

test('scrollable regions: thinking builders, addCodeCopyButtons, and idempotent wrapMarkdownTables', () => {
    const h = createStreamingHarness();

    // Thinking builders expose tabindex="0", role="region", and localized aria-label
    const completedHtml = h.app._buildThinkingBlockHtml('t1', 'Thinking', '<p>Step 1</p>');
    assert.ok(completedHtml.includes('tabindex="0"'));
    assert.ok(completedHtml.includes('role="region"'));
    assert.ok(completedHtml.includes(`aria-label="${EN_STRINGS['chat.thinking_region_label']}"`));

    const activeHtml = h.app._buildActiveThinkContainerHtml('t2', 'Live step');
    assert.ok(activeHtml.includes('tabindex="0"'));
    assert.ok(activeHtml.includes('role="region"'));
    assert.ok(activeHtml.includes(`aria-label="${EN_STRINGS['chat.thinking_region_label']}"`));

    // addCodeCopyButtons applies makeScrollableRegion to <pre> code blocks
    const chunk = new FakeElement('div');
    chunk.className = 'streaming-stable-chunk';
    const pre = new FakeElement('pre');
    const code = new FakeElement('code');
    code._textContent = 'const x = 1;';
    pre.appendChild(code);
    chunk.appendChild(pre);
    // Support descendant 'pre code' lookup on this test node
    const origQsa = chunk.querySelectorAll.bind(chunk);
    chunk.querySelectorAll = (sel) => (sel === 'pre code' ? [code] : origQsa(sel));

    h.app.addCodeCopyButtons(chunk);
    assert.equal(pre.getAttribute('tabindex'), '0');
    assert.equal(pre.getAttribute('role'), 'region');
    assert.equal(pre.getAttribute('aria-label'), EN_STRINGS['chat.code_block_region_label']);

    // wrapMarkdownTables wraps tables once per stable chunk and is idempotent on repeat calls
    const tableChunk = new FakeElement('div');
    tableChunk.className = 'streaming-stable-chunk';
    const table = new FakeElement('table');
    tableChunk.appendChild(table);

    h.app.wrapMarkdownTables(tableChunk);
    assert.equal(tableChunk.children.length, 1);
    const wrapper = tableChunk.children[0];
    assert.equal(wrapper.classList.contains('markdown-table-scroll'), true);
    assert.equal(wrapper.getAttribute('tabindex'), '0');
    assert.equal(wrapper.getAttribute('role'), 'region');
    assert.equal(wrapper.getAttribute('aria-label'), EN_STRINGS['chat.table_region_label']);
    assert.equal(wrapper.children[0], table);

    // Calling wrapMarkdownTables again does not double-wrap
    h.app.wrapMarkdownTables(tableChunk);
    assert.equal(tableChunk.children.length, 1);
    assert.equal(tableChunk.children[0], wrapper);
    assert.equal(wrapper.children.length, 1);
    assert.equal(wrapper.children[0], table);

    // _appendStableMarkdownChunk invokes wrapMarkdownTables once per promoted chunk
    const wrappedRoots = [];
    const origWrap = h.app.wrapMarkdownTables.bind(h.app);
    h.app.wrapMarkdownTables = (root) => {
        wrappedRoots.push(root);
        return origWrap(root);
    };
    const stableRoot = new FakeElement('div');
    const promoted = h.app._appendStableMarkdownChunk(
        stableRoot,
        '<table><tr><td>1</td></tr></table>',
    );
    assert.equal(wrappedRoots.length, 1);
    assert.equal(wrappedRoots[0], promoted);
});

test('open fenced code block streams append-only plain text without re-parsing or replacing tailRoot', () => {
    const h = createStreamingHarness();
    const stream = h.app.getStreamSession('chat-1', true);
    stream.isStreaming = true;

    // 1. Intro paragraph promotes to stableRoot, then leading prose + opening fence enter open-block tail
    stream.streamingContent = 'Intro paragraph.\n\nHere is Python:\n```python\n';
    h.app.updateStreamingDOM(stream.streamingContent);

    const stableRoot = h.streamingOutput.querySelector('[data-streaming-stable-root]');
    const tailRoot = h.streamingOutput.querySelector('[data-streaming-tail-root]');
    assert.equal(stableRoot.children.length, 1, 'intro paragraph promoted to stableRoot');

    const openPre = tailRoot.querySelector('[data-streaming-open-block="code"]');
    assert.ok(openPre, 'persistent open code block element must be mounted in tailRoot');
    const openCode = openPre.querySelector('code');
    assert.ok(openCode, 'open code block must contain a <code> element');
    const prefixEl = tailRoot.querySelector('[data-streaming-open-prefix]');
    assert.ok(prefixEl?.innerHTML.includes('Here is Python:'), 'leading prose rendered once');

    const parsesAfterOpen = h.parseCalls.length;
    const sanitizesAfterOpen = h.sanitizeCalls.length;
    const tailWritesAfterOpen = tailRoot.writeCount;
    const expectedCodeLines = [];

    // 2. Stream 50 lines including an HTML/script payload; must append text nodes only
    for (let i = 0; i < 50; i++) {
        const line =
            i === 10
                ? 'payload = "<script>alert(1)</script>"\n'
                : `def fn_${i}(x):\n    return x + ${i}\n`;
        expectedCodeLines.push(line);
        stream.streamingContent += line;
        h.app.updateStreamingDOM(stream.streamingContent);
    }

    assert.equal(
        h.parseCalls.length,
        parsesAfterOpen,
        'open fence must not call marked.parse on subsequent frames',
    );
    assert.equal(
        h.sanitizeCalls.length,
        sanitizesAfterOpen,
        'open fence must not call DOMPurify.sanitize on subsequent frames',
    );
    assert.equal(
        tailRoot.writeCount,
        tailWritesAfterOpen,
        'open fence must not replace tailRoot.innerHTML',
    );
    assert.equal(
        tailRoot.querySelector('[data-streaming-open-block="code"]'),
        openPre,
        'open <pre> node identity must be preserved',
    );
    assert.equal(
        openCode.textContent,
        expectedCodeLines.join(''),
        'appended text nodes must match streamed code body',
    );
    assert.ok(
        openCode.children.every((ch) => ch.nodeType === 3),
        'open code block must only append safe text nodes',
    );
    assert.equal(stream.streamRenderState.scanner.scanIndex, stream.streamingContent.length);

    // 3. Closing fence + blank line promotes once to stableRoot with full post-render helpers
    const copyBeforeClose = h.copyButtonRoots.length;
    const mathBeforeClose = h.mathRoots.length;
    stream.streamingContent += '```\n\n';
    h.app.updateStreamingDOM(stream.streamingContent);

    assert.equal(
        h.parseCalls.length,
        parsesAfterOpen + 1,
        'closing fence parses promoted block exactly once',
    );
    assert.equal(
        h.sanitizeCalls.length,
        sanitizesAfterOpen + 1,
        'closing fence sanitizes promoted block once',
    );
    assert.equal(stableRoot.children.length, 2, 'completed fenced block promoted to stableRoot');
    assert.ok(
        !stableRoot.children[1].innerHTML.includes('<script>'),
        'promoted chunk must be sanitized',
    );
    assert.equal(
        h.copyButtonRoots.length,
        copyBeforeClose + 1,
        'addCodeCopyButtons runs on promoted code chunk',
    );
    assert.equal(
        h.mathRoots.length,
        mathBeforeClose + 1,
        'renderMathInRoot runs on promoted chunk',
    );
    assert.equal(tailRoot.innerHTML, '', 'tailRoot cleared after promotion');
    assert.equal(stream.streamRenderState.openBlockType, null);
});

test('open display math ($$ and \\[) streams append-only in main output and expanded thinking panel', () => {
    const h = createStreamingHarness();
    const stream = h.app.getStreamSession('chat-1', true);
    stream.isStreaming = true;
    stream.streamingThinkingOpen = true;

    // Display math $$ in main output
    stream.streamingContent = 'Derivation:\n\n$$\n';
    h.app.updateStreamingDOM(stream.streamingContent);

    const tailRoot = h.streamingOutput.querySelector('[data-streaming-tail-root]');
    const mathPre = tailRoot.querySelector('[data-streaming-open-block="math"]');
    assert.ok(mathPre, 'open $$ display math must mount persistent math block');
    const parsesAfterMathOpen = h.parseCalls.length;
    const tailWritesAfterMathOpen = tailRoot.writeCount;

    for (let i = 0; i < 15; i++) {
        stream.streamingContent += `x_${i} + y_${i} = z_${i} \\\\\n`;
        h.app.updateStreamingDOM(stream.streamingContent);
    }

    assert.equal(
        h.parseCalls.length,
        parsesAfterMathOpen,
        'open $$ math must not call marked.parse',
    );
    assert.equal(
        tailRoot.writeCount,
        tailWritesAfterMathOpen,
        'open $$ math must not rewrite tailRoot.innerHTML',
    );
    assert.ok(mathPre.querySelector('code').textContent.includes('x_14 + y_14 = z_14'));

    // Close $$ display math -> promotes to stableRoot with KaTeX hook
    const mathCallsBefore = h.mathRoots.length;
    stream.streamingContent += '$$\n\n';
    h.app.updateStreamingDOM(stream.streamingContent);
    assert.equal(h.parseCalls.length, parsesAfterMathOpen + 1);
    assert.equal(h.mathRoots.length, mathCallsBefore + 1);
    assert.equal(tailRoot.innerHTML, '');

    // Bracket display math \[ in expanded thinking panel
    stream.streamingThinking = 'Step 1.\n\n\\[\n';
    h.app.updateStreamingThinkingDOM(stream.streamingThinking, true);

    const thinkTail = h.streamingThinkingOutput.querySelector('[data-streaming-tail-root]');
    const thinkMathPre = thinkTail.querySelector('[data-streaming-open-block="math"]');
    assert.ok(
        thinkMathPre,
        'open \\[ display math in thinking panel must use open-block fast path',
    );
    const parsesAfterThinkOpen = h.parseCalls.length;
    const thinkWritesAfterOpen = thinkTail.writeCount;

    for (let i = 0; i < 10; i++) {
        stream.streamingThinking += `a_${i}^2 + b_${i}^2 = c_${i}^2\n`;
        h.app.updateStreamingThinkingDOM(stream.streamingThinking, true);
    }

    assert.equal(
        h.parseCalls.length,
        parsesAfterThinkOpen,
        'open \\[ math in thinking must not re-parse',
    );
    assert.equal(
        thinkTail.writeCount,
        thinkWritesAfterOpen,
        'open \\[ math in thinking must not rewrite tailRoot',
    );

    stream.streamingThinking += '\\]\n\n';
    h.app.updateStreamingThinkingDOM(stream.streamingThinking, true);
    const thinkStable = h.streamingThinkingOutput.querySelector('[data-streaming-stable-root]');
    assert.equal(thinkStable.children.length, 2, 'completed \\[ math promoted in thinking panel');
    assert.equal(thinkTail.innerHTML, '');
});

test('incremental scanner matches findStableRenderCutoff across split delimiters and escapes', () => {
    const h = createStreamingHarness();
    const chunks = [
        'Start.\n\n',
        '`',
        '``py\n',
        'x = `inline_tick',
        '`\n',
        'y = 2\n',
        '`',
        '``\n',
        '\n',
        'Escaped \\',
        '`not inline code and \\',
        '$not math\n\n',
        'Math ',
        '$',
        '$a + b\n\nstill math\n',
        '$',
        '$\n\n',
        'Bracket \\',
        '[m + n\n\nstill bracket\\',
        ']\n\n',
        'Paren \\',
        '(u + v\n\nstill paren\\',
        ')\n\n',
        'Four ticks ',
        '```',
        '`txt\ninside\n',
        '``',
        '``\n\n',
    ];

    const scanner = h.app._createMarkdownScannerState(0);
    let text = '';
    let stableIndex = 0;
    for (const chunk of chunks) {
        text += chunk;
        const scan = h.app._scanMarkdownIncremental(text, stableIndex, scanner);
        const fullCutoff = h.app.findStableRenderCutoff(text, 0);
        assert.equal(
            scan.lastSafeBoundary,
            fullCutoff,
            `incremental scanner cutoff must match full scan after chunk=${JSON.stringify(chunk)}`,
        );
        if (scan.lastSafeBoundary > stableIndex) {
            stableIndex = scan.lastSafeBoundary;
            scanner.baseIndex = stableIndex;
            if (scanner.lastSafeBoundary < stableIndex) {
                scanner.lastSafeBoundary = stableIndex;
            }
        }
    }
    assert.equal(stableIndex, text.length, 'all balanced blocks must promote by end of stream');
});

test('chat switching, render epoch reset, and thinking reopen mid-fence reset scanner and open-block state cleanly', () => {
    const h = createStreamingHarness();

    // Chat 1 streaming an unclosed fence in both main output and expanded thinking
    const stream1 = h.app.getStreamSession('chat-1', true);
    stream1.isStreaming = true;
    stream1.streamingThinkingOpen = true;
    stream1.streamingContent = '```python\nsecret_chat_1 = 1\n';
    stream1.streamingThinking = '```python\nthink_chat_1 = 1\n';
    h.app.updateStreamingDOM(stream1.streamingContent);
    h.app.updateStreamingThinkingDOM(stream1.streamingThinking, true);

    assert.equal(stream1.streamRenderState.openBlockType, 'fence');
    assert.equal(stream1.thinkingRenderState.openBlockType, 'fence');

    // Switch to chat-2 mid-fence
    h.app.currentChatId = 'chat-2';
    const stream2 = h.app.getStreamSession('chat-2', true);
    stream2.isStreaming = true;
    stream2.streamingContent = 'Clean chat 2 paragraph.\n\n';
    h.app.updateStreamingDOM(stream2.streamingContent);

    const chat2Stable = h.streamingOutput.querySelector('[data-streaming-stable-root]');
    const chat2Tail = h.streamingOutput.querySelector('[data-streaming-tail-root]');
    assert.equal(chat2Stable.children.length, 1);
    assert.ok(chat2Stable.children[0].innerHTML.includes('Clean chat 2 paragraph.'));
    assert.ok(!chat2Stable.children[0].innerHTML.includes('secret_chat_1'));
    assert.equal(chat2Tail.innerHTML, '');
    assert.equal(stream2.streamRenderState.openBlockType, null);

    // Epoch reset mid-fence on chat-2
    stream2.streamingContent += '```js\nconst round1 = true;\n';
    h.app.updateStreamingDOM(stream2.streamingContent);
    assert.equal(stream2.streamRenderState.openBlockType, 'fence');

    h.app.resetStreamRenderState(stream2);
    assert.equal(stream2.streamRenderState.openBlockType, null);
    assert.equal(stream2.streamRenderState.openBlockEl, null);
    assert.equal(stream2.streamRenderState.scanner.inFence, false);
    assert.equal(stream2.streamRenderState.scanner.scanIndex, 0);

    stream2.streamingContent = 'Round 2 clean.\n\n';
    h.app.updateStreamingDOM(stream2.streamingContent);
    const round2Stable = h.streamingOutput.querySelector('[data-streaming-stable-root]');
    assert.equal(round2Stable.children.length, 1);
    assert.ok(round2Stable.children[0].innerHTML.includes('Round 2 clean.'));
    assert.ok(!round2Stable.children[0].innerHTML.includes('round1'));

    // Switch back to chat-1, collapse and reopen thinking mid-fence
    h.app.currentChatId = 'chat-1';
    stream1.streamingThinkingOpen = false;
    stream1.streamingThinking += 'think_chat_1 = 2\n';
    h.app.updateStreamingThinkingDOM(stream1.streamingThinking, false);

    // Reopen thinking panel and close the fence
    h.app.toggleCurrentStreamThinking();
    assert.equal(stream1.streamingThinkingOpen, true);
    const reopenedTail = h.streamingThinkingOutput.querySelector('[data-streaming-tail-root]');
    const reopenedPre = reopenedTail.querySelector('[data-streaming-open-block="code"]');
    const reopenedCode = reopenedPre?.querySelector('code');
    assert.ok(reopenedCode?.textContent.includes('think_chat_1 = 2'));

    stream1.streamingThinking += '```\n\n';
    h.app.updateStreamingThinkingDOM(stream1.streamingThinking, true);
    const reopenedStable = h.streamingThinkingOutput.querySelector('[data-streaming-stable-root]');
    assert.equal(reopenedStable.children.length, 1);
    assert.equal(reopenedTail.innerHTML, '');
});
