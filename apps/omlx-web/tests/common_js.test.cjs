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

function makeControl(id) {
    return {
        id,
        tabIndex: 0,
        focused: false,
        matches: () => false,
        getClientRects: () => [{ width: 10, height: 10 }],
        focus() { this.focused = true; },
    };
}

test('trapDialogFocus wraps forward and backward and supports autofocus and container fallbacks', () => {
    const { common, document } = loadCommon();
    const first = makeControl('first');
    const last = makeControl('last');
    const container = {
        focused: false,
        focus() { this.focused = true; },
        querySelectorAll: () => [first, last],
        querySelector: () => null,
    };

    // Wrap forward from last -> first
    document.activeElement = last;
    let prevented = false;
    common.trapDialogFocus({ currentTarget: container, shiftKey: false, preventDefault() { prevented = true; } });
    assert.equal(prevented, true);
    assert.equal(first.focused, true);

    // Wrap backward from first -> last
    first.focused = false;
    document.activeElement = first;
    prevented = false;
    common.trapDialogFocus({ currentTarget: container, shiftKey: true, preventDefault() { prevented = true; } });
    assert.equal(prevented, true);
    assert.equal(last.focused, true);

    // Fallback to [autofocus] when no focusable controls exist
    const autoEl = makeControl('auto');
    const emptyWithAuto = {
        focused: false,
        focus() { this.focused = true; },
        querySelectorAll: () => [],
        querySelector: (sel) => (sel === '[autofocus]' ? autoEl : null),
    };
    document.activeElement = null;
    common.trapDialogFocus({ currentTarget: emptyWithAuto, shiftKey: false, preventDefault() {} });
    assert.equal(autoEl.focused, true);
    assert.equal(emptyWithAuto.focused, false);

    // Fallback to container when neither controls nor [autofocus] exist
    const emptyPlain = {
        focused: false,
        focus() { this.focused = true; },
        querySelectorAll: () => [],
        querySelector: () => null,
    };
    common.trapDialogFocus({ currentTarget: emptyPlain, shiftKey: false, preventDefault() {} });
    assert.equal(emptyPlain.focused, true);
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
