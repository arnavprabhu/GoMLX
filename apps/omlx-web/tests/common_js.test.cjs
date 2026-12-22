/* SPDX-License-Identifier: Apache-2.0 */
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const COMMON_SOURCE = fs.readFileSync(
    path.join(__dirname, '..', 'omlx_web', 'static', 'js', 'common.js'),
    'utf8',
);

function loadCommon(overrides = {}) {
    const attrs = {};
    const storage = new Map();
    let mediaMatches = false;
    const listeners = [];

    const mediaQueryList = {
        get matches() { return mediaMatches; },
        addEventListener(type, fn) {
            if (type === 'change') listeners.push(fn);
        },
        removeEventListener(type, fn) {
            const idx = listeners.indexOf(fn);
            if (idx >= 0) listeners.splice(idx, 1);
        },
    };

    const document = {
        activeElement: null,
        documentElement: {
            setAttribute(k, v) { attrs[k] = v; },
            getAttribute(k) { return attrs[k]; },
        },
        body: {
            children: [],
            appendChild(el) { this.children.push(el); },
            removeChild(el) {
                const idx = this.children.indexOf(el);
                if (idx >= 0) this.children.splice(idx, 1);
            },
        },
        createElement(tag) {
            return {
                tagName: tag.toUpperCase(),
                value: '',
                style: {},
                selected: false,
                select() { this.selected = true; },
            };
        },
        execCommand(cmd) {
            document._lastCommand = cmd;
            return true;
        },
    };

    const windowObj = {
        matchMedia: () => mediaQueryList,
    };

    const sandbox = {
        window: windowObj,
        document,
        localStorage: {
            getItem: (k) => (storage.has(k) ? storage.get(k) : null),
            setItem: (k, v) => { storage.set(k, String(v)); },
        },
        getComputedStyle: () => ({ visibility: 'visible' }),
        setInterval: (fn, ms) => ({ fn, ms }),
        fetch: async () => ({ ok: false }),
        console,
        ...overrides,
    };
    sandbox.window = sandbox.window || windowObj;
    vm.runInNewContext(COMMON_SOURCE, sandbox);

    return {
        common: sandbox.window.omlxCommon,
        attrs,
        storage,
        document: sandbox.document,
        listeners,
        setPrefersDark(val) { mediaMatches = val; },
    };
}

test('window.omlxCommon does not export trapDialogFocus', () => {
    const { common } = loadCommon();
    assert.equal(Object.prototype.hasOwnProperty.call(common, 'trapDialogFocus'), false);
});

test('copyText writes via navigator.clipboard in secure contexts and announces translated key', async () => {
    const written = [];
    const announced = [];
    const { common, document } = loadCommon({
        window: {
            isSecureContext: true,
            t: (key) => `tr:${key}`,
            omlxAnnounce: (msg, politeness) => announced.push([msg, politeness]),
        },
        navigator: {
            clipboard: {
                writeText: async (text) => { written.push(text); },
            },
        },
    });

    const ok = await common.copyText('hello-secure', { announceKey: 'cluster.common.copied' });
    assert.equal(ok, true);
    assert.deepEqual(written, ['hello-secure']);
    assert.deepEqual(announced, [['tr:cluster.common.copied', 'polite']]);
    assert.equal(document._lastCommand, undefined);

    const okSilent = await common.copyText('quiet-copy');
    assert.equal(okSilent, true);
    assert.deepEqual(written, ['hello-secure', 'quiet-copy']);
    assert.equal(announced.length, 1);
});

test('copyText falls back to copyFallback when clipboard rejects or is unavailable', async () => {
    const announced = [];
    const rejected = loadCommon({
        window: {
            isSecureContext: true,
            t: (key) => `tr:${key}`,
            omlxAnnounce: (msg, politeness) => announced.push([msg, politeness]),
        },
        navigator: {
            clipboard: {
                writeText: async () => { throw new Error('denied'); },
            },
        },
    });

    const okRejected = await rejected.common.copyText('fallback-after-reject', {
        announceKey: 'cluster.common.copied',
    });
    assert.equal(okRejected, true);
    assert.equal(rejected.document._lastCommand, 'copy');
    assert.equal(rejected.document.body.children.length, 0);
    assert.deepEqual(announced, [['tr:cluster.common.copied', 'polite']]);

    const insecure = loadCommon({
        window: {
            isSecureContext: false,
            t: (key) => `tr:${key}`,
            omlxAnnounce: (msg, politeness) => announced.push([msg, politeness]),
        },
    });

    const okInsecure = await insecure.common.copyText('fallback-insecure', {
        announceKey: 'bench.results.text_export.copied',
    });
    assert.equal(okInsecure, true);
    assert.equal(insecure.document._lastCommand, 'copy');
    assert.equal(insecure.document.body.children.length, 0);
    assert.deepEqual(announced[1], ['tr:bench.results.text_export.copied', 'polite']);
});

test('copyText supports custom fallback callbacks and skips announce when fallback returns false', async () => {
    const announced = [];
    const fallbackArgs = [];
    const { common, document } = loadCommon({
        window: {
            isSecureContext: false,
            t: (key) => `tr:${key}`,
            omlxAnnounce: (msg, politeness) => announced.push([msg, politeness]),
        },
    });

    const okCustom = await common.copyText('custom-ok', {
        announceKey: 'bench.results.text_export.copied',
        fallback: (text) => {
            fallbackArgs.push(text);
            return true;
        },
    });
    assert.equal(okCustom, true);
    assert.deepEqual(fallbackArgs, ['custom-ok']);
    assert.equal(document._lastCommand, undefined);
    assert.deepEqual(announced, [['tr:bench.results.text_export.copied', 'polite']]);

    const okFailed = await common.copyText('custom-missing', {
        announceKey: 'bench.results.text_export.copied',
        fallback: () => false,
    });
    assert.equal(okFailed, false);
    assert.equal(announced.length, 1);
});

test('setTheme and applyTheme handle explicit themes, auto listener, and optional onApply callback', () => {
    const { common, attrs, storage, listeners, setPrefersDark } = loadCommon();
    const applied = [];
    const ctx = {
        theme: 'light',
        activeTheme: 'light',
        systemThemeListener: null,
        applyTheme() {
            common.applyTheme(this, (t) => applied.push(t));
        },
    };

    common.setTheme(ctx, 'dark', 'omlx-chat-theme');
    assert.equal(storage.get('omlx-chat-theme'), 'dark');
    assert.equal(ctx.activeTheme, 'dark');
    assert.equal(attrs['data-theme'], 'dark');
    assert.deepEqual(applied, ['dark']);
    assert.equal(listeners.length, 0);

    setPrefersDark(true);
    common.setTheme(ctx, 'auto', 'omlx-chat-theme');
    assert.equal(ctx.activeTheme, 'dark');
    assert.equal(attrs['data-theme'], 'dark');
    assert.equal(listeners.length, 1);

    // Simulate OS theme change to light
    listeners[0]({ matches: false });
    assert.equal(ctx.activeTheme, 'light');
    assert.equal(attrs['data-theme'], 'light');
    assert.deepEqual(applied, ['dark', 'dark', 'light']);

    // Switching back to explicit theme removes listener
    common.setTheme(ctx, 'light', 'omlx-chat-theme');
    assert.equal(listeners.length, 0);
});

test('checkForUpdate and startUpdateCheckTimer update state and schedule hourly timer', async () => {
    const { common } = loadCommon({
        fetch: async (url) => {
            assert.equal(url, '/admin/api/update-check');
            return {
                ok: true,
                async json() {
                    return { update_available: true, latest_version: '1.2.3', release_url: 'https://example.test/1.2.3' };
                },
            };
        },
    });
    const ctx = {
        updateAvailable: false,
        latestVersion: null,
        releaseUrl: null,
        calls: 0,
        checkForUpdate() { this.calls += 1; },
    };

    await common.checkForUpdate(ctx);
    assert.equal(ctx.updateAvailable, true);
    assert.equal(ctx.latestVersion, '1.2.3');
    assert.equal(ctx.releaseUrl, 'https://example.test/1.2.3');

    common.startUpdateCheckTimer(ctx);
    assert.equal(ctx._updateCheckTimer.ms, 3600000);
    ctx._updateCheckTimer.fn();
    assert.equal(ctx.calls, 1);
});

test('copyFallback copies text via temporary textarea and cleans up DOM', () => {
    const { common, document } = loadCommon();
    common.copyFallback('hello-omlx');
    assert.equal(document._lastCommand, 'copy');
    assert.equal(document.body.children.length, 0);
});

test('makeScrollableRegion applies tabindex, role, and trimmed aria-label idempotently', () => {
    const { common } = loadCommon();
    const attrs = {};
    const el = {
        setAttribute(k, v) { attrs[k] = String(v); },
        getAttribute(k) { return attrs[k] ?? null; },
    };

    const returned = common.makeScrollableRegion(el, '  Code block  ');
    assert.equal(returned, el);
    assert.equal(attrs.tabindex, '0');
    assert.equal(attrs.role, 'region');
    assert.equal(attrs['aria-label'], 'Code block');

    // Supports custom role such as log and ignores empty labels
    common.makeScrollableRegion(el, 'Chat messages', 'log');
    assert.equal(attrs.role, 'log');
    assert.equal(attrs['aria-label'], 'Chat messages');

    // Safe no-op on null or non-element inputs
    assert.equal(common.makeScrollableRegion(null, 'Ignored'), null);
    assert.equal(common.makeScrollableRegion({}, 'Ignored'), null);
});

test('downloadBlob clicks anchor and revokes object URL immediately by default', () => {
    const created = [];
    const revoked = [];
    const clicks = [];
    const scheduled = [];
    const document = {
        body: {
            children: [],
            appendChild(el) { this.children.push(el); },
            removeChild(el) {
                const idx = this.children.indexOf(el);
                if (idx >= 0) this.children.splice(idx, 1);
            },
        },
        createElement(tag) {
            const el = {
                tagName: tag.toUpperCase(),
                href: '',
                download: '',
                click() { clicks.push({ href: this.href, download: this.download }); },
                remove() { document.body.removeChild(el); },
            };
            return el;
        },
    };
    const { common } = loadCommon({
        document,
        URL: {
            createObjectURL(blob) {
                created.push(blob);
                return 'blob:immediate';
            },
            revokeObjectURL(url) { revoked.push(url); },
        },
        setTimeout: (fn, ms) => { scheduled.push({ fn, ms }); },
    });

    const blob = { kind: 'json' };
    common.downloadBlob(blob, 'chats.json');
    assert.deepEqual(created, [blob]);
    assert.deepEqual(clicks, [{ href: 'blob:immediate', download: 'chats.json' }]);
    assert.equal(document.body.children.length, 0);
    assert.deepEqual(revoked, ['blob:immediate']);
    assert.equal(scheduled.length, 0);
});

test('downloadBlob defers object URL revocation when revokeDelayMs is positive', () => {
    const revoked = [];
    const clicks = [];
    const scheduled = [];
    const document = {
        body: {
            children: [],
            appendChild(el) { this.children.push(el); },
            removeChild(el) {
                const idx = this.children.indexOf(el);
                if (idx >= 0) this.children.splice(idx, 1);
            },
        },
        createElement(tag) {
            return {
                tagName: tag.toUpperCase(),
                href: '',
                download: '',
                click() { clicks.push({ href: this.href, download: this.download }); },
            };
        },
    };
    const { common } = loadCommon({
        document,
        URL: {
            createObjectURL: () => 'blob:delayed',
            revokeObjectURL(url) { revoked.push(url); },
        },
        setTimeout: (fn, ms) => { scheduled.push({ fn, ms }); },
    });

    common.downloadBlob({ kind: 'png' }, 'theme.png', { revokeDelayMs: 1000 });
    assert.deepEqual(clicks, [{ href: 'blob:delayed', download: 'theme.png' }]);
    assert.equal(document.body.children.length, 0);
    assert.deepEqual(revoked, []);
    assert.equal(scheduled.length, 1);
    assert.equal(scheduled[0].ms, 1000);
    scheduled[0].fn();
    assert.deepEqual(revoked, ['blob:delayed']);
});

test('focusFirstVisible focuses first visible enabled candidate and skips hidden/disabled/disconnected nodes', () => {
    const focused = [];
    const makeEl = (id, opts = {}) => ({
        id,
        hidden: Boolean(opts.hidden),
        disabled: Boolean(opts.disabled),
        isConnected: opts.isConnected !== undefined ? opts.isConnected : true,
        style: opts.style || {},
        parentElement: opts.parentElement || null,
        getAttribute(name) {
            return name === 'aria-disabled' ? (opts.ariaDisabled || null) : null;
        },
        getClientRects() {
            return opts.zeroRects ? [] : [{ width: 10, height: 10 }];
        },
        focus(arg) {
            focused.push({ id, arg });
        },
    });

    const hiddenParent = { hidden: false, style: { display: 'none' }, parentElement: null };
    const elements = {
        '#hidden': makeEl('hidden', { hidden: true }),
        '#ancestor-hidden': makeEl('ancestor-hidden', { parentElement: hiddenParent }),
        '#disabled': makeEl('disabled', { disabled: true }),
        '#aria-disabled': makeEl('aria-disabled', { ariaDisabled: 'true' }),
        '#disconnected': makeEl('disconnected', { isConnected: false }),
        '#zero-rects': makeEl('zero-rects', { zeroRects: true }),
        '#visible': makeEl('visible'),
    };
    const { common } = loadCommon({
        document: {
            body: {},
            documentElement: {},
            querySelector: (sel) => elements[sel] || null,
        },
    });

    const target = common.focusFirstVisible([
        '#missing',
        '#hidden',
        '#ancestor-hidden',
        '#disabled',
        '#aria-disabled',
        '#disconnected',
        '#zero-rects',
        '#visible',
    ]);
    assert.equal(target, elements['#visible']);
    assert.deepEqual(focused, [{ id: 'visible', arg: undefined }]);

    const directEl = makeEl('direct');
    const directResult = common.focusFirstVisible(() => directEl, { preventScroll: true });
    assert.equal(directResult, directEl);
    assert.deepEqual(JSON.parse(JSON.stringify(focused[1])), { id: 'direct', arg: { preventScroll: true } });

    assert.equal(common.focusFirstVisible(['#missing', '#hidden']), null);
});

test('createDebouncedAnnouncer debounces, cancels, and emits immediately on announceNow', () => {
    const announced = [];
    const timers = new Map();
    let nextTimerId = 1;
    const { common } = loadCommon({
        window: {
            omlxAnnounce: (msg, opts) => announced.push({ msg, opts }),
        },
        setTimeout: (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, { fn, ms });
            return id;
        },
        clearTimeout: (id) => {
            timers.delete(id);
        },
    });

    const announcer = common.createDebouncedAnnouncer({ delayMs: 350, politeness: 'polite' });
    announcer.schedule('1 matching setting.');
    announcer.schedule('3 matching settings.');
    assert.equal(timers.size, 1);
    const [[pendingId, pending]] = Array.from(timers.entries());
    assert.equal(pending.ms, 350);
    assert.equal(announced.length, 0);

    timers.delete(pendingId);
    pending.fn();
    assert.equal(announced.length, 1);
    assert.deepEqual(announced[0], { msg: '3 matching settings.', opts: 'polite' });

    // Cancel prevents scheduled message from firing
    announcer.schedule('Should be cancelled');
    assert.equal(timers.size, 1);
    announcer.cancel();
    assert.equal(timers.size, 0);

    // announceNow cancels pending timer and announces immediately with custom container
    const container = { tagName: 'DIALOG' };
    announcer.schedule('Stale message');
    announcer.announceNow('Search cleared.', { container });
    assert.equal(timers.size, 0);
    assert.equal(announced.length, 2);
    assert.deepEqual(JSON.parse(JSON.stringify(announced[1])), {
        msg: 'Search cleared.',
        opts: { politeness: 'polite', container },
    });
});

test('restoreFocus schedules focus via nextTick, requestAnimationFrame, or setTimeout', () => {
    const events = [];
    const targetEl = {
        focus() { events.push('focus'); },
        select() { events.push('select'); },
    };
    const nextTicks = [];
    const rafs = [];
    const { common } = loadCommon({
        document: {
            getElementById: (id) => (id === 'search-input' ? targetEl : null),
        },
        window: {
            requestAnimationFrame: (cb) => { rafs.push(cb); return 1; },
        },
    });

    common.restoreFocus('search-input', { nextTick: (cb) => nextTicks.push(cb), select: true });
    assert.equal(events.length, 0);
    assert.equal(nextTicks.length, 1);
    nextTicks[0]();
    assert.deepEqual(events, ['focus', 'select']);

    common.restoreFocus(targetEl);
    assert.equal(rafs.length, 1);
    rafs[0]();
    assert.deepEqual(events, ['focus', 'select', 'focus']);
});

test('telemetry pause controller persists state, broadcasts CustomEvent, and announces politely', () => {
    const events = [];
    const announced = [];
    const eventListeners = new Map();
    const windowObj = {
        matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
        t: (key) => `tr:${key}`,
        omlxAnnounce: (msg, politeness) => announced.push([msg, politeness]),
        addEventListener(type, fn) {
            if (!eventListeners.has(type)) eventListeners.set(type, new Set());
            eventListeners.get(type).add(fn);
        },
        removeEventListener(type, fn) {
            eventListeners.get(type)?.delete(fn);
        },
        dispatchEvent(evt) {
            events.push(evt);
            for (const fn of (eventListeners.get(evt.type) || [])) {
                fn(evt);
            }
            return true;
        },
    };
    class FakeCustomEvent {
        constructor(type, init = {}) {
            this.type = type;
            this.detail = init.detail;
        }
    }

    const { common, storage } = loadCommon({
        window: windowObj,
        CustomEvent: FakeCustomEvent,
    });

    assert.equal(common.isTelemetryPaused(), false);
    const observed = [];
    const unsubscribe = common.onTelemetryPauseChange((paused, evt) => {
        observed.push({ paused, source: evt.detail.source });
    });

    assert.equal(common.toggleTelemetryPaused({ source: 'status' }), true);
    assert.equal(common.isTelemetryPaused(), true);
    assert.equal(storage.get('omlx-telemetry-paused'), 'true');
    assert.deepEqual(observed, [{ paused: true, source: 'status' }]);
    assert.deepEqual(announced, [['tr:live_updates.announced.paused', 'polite']]);
    assert.equal(events.length, 1);
    assert.equal(events[0].type, common.TELEMETRY_PAUSE_EVENT);

    // Setting same state is a no-op for events/announcements
    assert.equal(common.setTelemetryPaused(true, { source: 'cluster' }), true);
    assert.equal(observed.length, 1);
    assert.equal(announced.length, 1);

    // Resuming broadcasts and announces
    assert.equal(common.toggleTelemetryPaused({ source: 'cluster' }), false);
    assert.equal(common.isTelemetryPaused(), false);
    assert.equal(storage.get('omlx-telemetry-paused'), 'false');
    assert.deepEqual(observed, [
        { paused: true, source: 'status' },
        { paused: false, source: 'cluster' },
    ]);
    assert.deepEqual(announced[1], ['tr:live_updates.announced.resumed', 'polite']);

    // Unsubscribe stops future callbacks
    unsubscribe();
    common.setTelemetryPaused(true);
    assert.equal(observed.length, 2);

    // Manual refresh event broadcast
    const refreshes = [];
    const unsubRefresh = common.onTelemetryRefresh((scope) => refreshes.push(scope));
    common.requestTelemetryRefresh('status');
    assert.deepEqual(refreshes, ['status']);
    unsubRefresh();
    common.requestTelemetryRefresh('status');
    assert.deepEqual(refreshes, ['status']);
});

test('telemetry pause controller falls back to in-memory state when localStorage throws', () => {
    const { common } = loadCommon({
        localStorage: {
            getItem() { throw new Error('SecurityError'); },
            setItem() { throw new Error('QuotaExceededError'); },
        },
    });

    assert.equal(common.isTelemetryPaused(), false);
    const observed = [];
    const unsubscribe = common.onTelemetryPauseChange((paused) => observed.push(paused));

    assert.equal(common.setTelemetryPaused(true), true);
    assert.equal(common.isTelemetryPaused(), true);
    assert.deepEqual(observed, [true]);

    assert.equal(common.toggleTelemetryPaused(), false);
    assert.equal(common.isTelemetryPaused(), false);
    assert.deepEqual(observed, [true, false]);
    unsubscribe();
});

test('focusFirstAvailable resolves refs, IDs, and selectors and skips unavailable controls', () => {
    const focused = [];
    const makeControl = (name, {
        connected = true,
        hidden = false,
        disabled = false,
        ariaDisabled = null,
        inert = false,
        visibility = 'visible',
        display = 'block',
        rects = [{}],
    } = {}) => ({
        name,
        isConnected: connected,
        hidden,
        disabled,
        _style: { visibility, display },
        focus() { focused.push(name); },
        matches(sel) { return sel === ':disabled' && disabled; },
        getAttribute(attr) { return attr === 'aria-disabled' ? ariaDisabled : null; },
        closest() { return inert ? {} : null; },
        getClientRects() { return rects; },
    });

    const hiddenBtn = makeControl('hiddenBtn', { hidden: true });
    const disabledBtn = makeControl('disabledBtn', { disabled: true });
    const ariaDisabledBtn = makeControl('ariaDisabledBtn', { ariaDisabled: 'true' });
    const disconnectedBtn = makeControl('disconnectedBtn', { connected: false });
    const inertBtn = makeControl('inertBtn', { inert: true });
    const zeroRectBtn = makeControl('zeroRectBtn', { rects: [] });
    const invisibleBtn = makeControl('invisibleBtn', { visibility: 'hidden' });
    const pickerBtn = makeControl('pickerBtn');
    const composerInput = makeControl('composerInput');

    const byId = {
        'hidden-btn': hiddenBtn,
        'chat-model-picker-trigger': pickerBtn,
    };
    const bySelector = {
        '#disabled-btn': disabledBtn,
        '#aria-disabled-btn': ariaDisabledBtn,
        '#chat-model-picker-trigger': pickerBtn,
        '.composer-fallback': composerInput,
    };

    const { common } = loadCommon({
        document: {
            getElementById: (id) => byId[id] || null,
            querySelector: (sel) => bySelector[sel] || null,
        },
        getComputedStyle: (el) => el._style || { visibility: 'visible', display: 'block' },
    });

    const first = common.focusFirstAvailable([
        null,
        'hidden-btn',
        '#disabled-btn',
        '#aria-disabled-btn',
        disconnectedBtn,
        inertBtn,
        zeroRectBtn,
        invisibleBtn,
        '#chat-model-picker-trigger',
        composerInput,
    ]);
    assert.equal(first, pickerBtn);
    assert.deepEqual(focused, ['pickerBtn']);

    // Falls back to selector when earlier target becomes disabled
    pickerBtn.disabled = true;
    const second = common.focusFirstAvailable(['chat-model-picker-trigger', '.composer-fallback']);
    assert.equal(second, composerInput);
    assert.deepEqual(focused, ['pickerBtn', 'composerInput']);

    // Accepts a single non-array target and returns null if nothing is focusable
    pickerBtn.disabled = false;
    assert.equal(common.focusFirstAvailable(pickerBtn), pickerBtn);
    assert.equal(common.focusFirstAvailable(['#missing', disabledBtn]), null);
});

test('domId generates deterministic, valid, collision-resistant HTML IDs', () => {
    const { common } = loadCommon();
    const idDot = common.domId('mcp-server-tools', 'my.srv');
    const idDash = common.domId('mcp-server-tools', 'my-srv');
    const idUpper = common.domId('mcp-server-tools', 'My.Srv');
    const idUnicode = common.domId('mcp-server-tools', '서버/이름');
    const idEmpty = common.domId('mcp-server-tools', '');
    const idPunct = common.domId('mcp-server-tools', '///');

    // Deterministic across calls
    assert.equal(idDot, common.domId('mcp-server-tools', 'my.srv'));
    // Distinct for punctuation, case, and punctuation-only differences
    assert.notEqual(idDot, idDash);
    assert.notEqual(idDot, idUpper);
    assert.notEqual(idEmpty, idPunct);

    // Valid HTML IDs and CSS-selector-safe lowercase ASCII
    for (const id of [idDot, idDash, idUpper, idUnicode, idEmpty, idPunct]) {
        assert.match(id, /^[a-z][a-z0-9-]+$/);
        assert.ok(id.startsWith('mcp-server-tools-'));
    }
});
