const test = require('node:test');
const assert = require('node:assert/strict');
const {
    syncModalDialog,
    trapDialogFocus,
    createDisclosureFocusManager,
    restoreFocusToTarget,
    omlxRestoreFocus,
} = require('../omlx_web/static/js/dialog_focus.js');

function makeFocusable(name, { tabIndex = 0, disabled = false, visible = true, connected = true } = {}) {
    const el = {
        name,
        tabIndex,
        isConnected: connected,
        focusedCount: 0,
        focus() {
            this.focusedCount += 1;
            global.document.activeElement = this;
        },
        matches(sel) {
            return sel === ':disabled' && disabled;
        },
        getClientRects() {
            return visible ? [{}] : [];
        },
    };
    return el;
}

function makeDialog(name, { controls = [], autofocus = null } = {}) {
    const dialog = {
        name,
        open: false,
        showCalls: 0,
        closeCalls: 0,
        focusedCount: 0,
        contains(node) {
            return node === this || controls.includes(node) || node === autofocus;
        },
        showModal() {
            this.open = true;
            this.showCalls += 1;
            const target = autofocus || controls[0] || this;
            target.focus();
        },
        close() {
            this.open = false;
            this.closeCalls += 1;
        },
        focus() {
            this.focusedCount += 1;
            global.document.activeElement = this;
        },
        querySelectorAll() {
            return controls;
        },
        querySelector(sel) {
            return sel === '[autofocus]' ? autofocus : null;
        },
    };
    return dialog;
}

function setupDom(initialActive = null) {
    const body = { name: 'body', isConnected: true };
    global.document = {
        body,
        activeElement: initialActive || body,
    };
    global.getComputedStyle = () => ({ visibility: 'visible' });
    return body;
}

test('syncModalDialog saves activeElement on open and restores focus on close', () => {
    const opener = makeFocusable('opener');
    setupDom(opener);
    const firstBtn = makeFocusable('first');
    const dialog = makeDialog('modal', { controls: [firstBtn] });

    syncModalDialog(dialog, true);
    assert.equal(dialog.open, true);
    assert.equal(dialog.showCalls, 1);
    assert.equal(global.document.activeElement, firstBtn);

    // Re-evaluating x-effect while already open must not clobber opener or re-call showModal.
    syncModalDialog(dialog, true);
    assert.equal(dialog.showCalls, 1);

    syncModalDialog(dialog, false);
    assert.equal(dialog.open, false);
    assert.equal(dialog.closeCalls, 1);
    assert.equal(global.document.activeElement, opener);
});

test('syncModalDialog restores nested dialog focus in LIFO order', () => {
    const pageTrigger = makeFocusable('pageTrigger');
    setupDom(pageTrigger);
    const nestedTrigger = makeFocusable('nestedTrigger');
    const outerDialog = makeDialog('outer', { controls: [nestedTrigger] });
    const innerHeading = makeFocusable('innerHeading', { tabIndex: -1 });
    const innerDialog = makeDialog('inner', { controls: [], autofocus: innerHeading });

    syncModalDialog(outerDialog, true);
    nestedTrigger.focus();
    syncModalDialog(innerDialog, true);
    assert.equal(global.document.activeElement, innerHeading);

    syncModalDialog(innerDialog, false);
    assert.equal(innerDialog.open, false);
    assert.equal(global.document.activeElement, nestedTrigger);

    syncModalDialog(outerDialog, false);
    assert.equal(outerDialog.open, false);
    assert.equal(global.document.activeElement, pageTrigger);
});

test('syncModalDialog skips restoring focus when opener is disconnected', () => {
    const opener = makeFocusable('opener', { connected: true });
    setupDom(opener);
    const dialog = makeDialog('modal', { controls: [makeFocusable('btn')] });

    syncModalDialog(dialog, true);
    opener.isConnected = false;
    syncModalDialog(dialog, false);
    assert.equal(opener.focusedCount, 0);
});

test('trapDialogFocus wraps forward and backward across tabbable controls', () => {
    setupDom();
    const first = makeFocusable('first');
    const last = makeFocusable('last');
    const dialog = makeDialog('modal', { controls: [first, last] });

    last.focus();
    let prevented = false;
    trapDialogFocus({ currentTarget: dialog, shiftKey: false, preventDefault() { prevented = true; } });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, first);

    prevented = false;
    trapDialogFocus({ currentTarget: dialog, shiftKey: true, preventDefault() { prevented = true; } });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, last);
});

test('trapDialogFocus preserves [autofocus] heading when no tabbable controls exist', () => {
    setupDom();
    const heading = makeFocusable('heading', { tabIndex: -1 });
    const dialog = makeDialog('loading-modal', { controls: [], autofocus: heading });

    let prevented = false;
    trapDialogFocus({ currentTarget: dialog, shiftKey: false, preventDefault() { prevented = true; } });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, heading);
});

test('trapDialogFocus falls back to dialog container without throwing when no controls or autofocus exist', () => {
    setupDom();
    const dialog = makeDialog('empty-loading-modal', { controls: [], autofocus: null });

    let prevented = false;
    trapDialogFocus({ currentTarget: dialog, shiftKey: false, preventDefault() { prevented = true; } });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, dialog);
});

test('omlxRestoreFocus skips disconnected, disabled, and hidden candidates and focuses first eligible fallback', () => {
    setupDom();
    const disconnected = makeFocusable('disconnected', { connected: false });
    const disabled = makeFocusable('disabled', { disabled: true });
    const hiddenRects = makeFocusable('hiddenRects', { visible: false });
    const hiddenVisibility = makeFocusable('hiddenVisibility', { visible: true });
    const landmark = makeFocusable('main-content', { tabIndex: -1, visible: true });

    global.getComputedStyle = (el) => ({
        visibility: el === hiddenVisibility ? 'hidden' : 'visible',
        display: 'block',
    });

    const focused = omlxRestoreFocus(
        [null, disconnected, disabled, hiddenRects, hiddenVisibility, landmark],
        { immediate: true }
    );
    assert.equal(focused, landmark);
    assert.equal(global.document.activeElement, landmark);
    assert.equal(disconnected.focusedCount, 0);
    assert.equal(disabled.focusedCount, 0);
    assert.equal(hiddenRects.focusedCount, 0);
    assert.equal(hiddenVisibility.focusedCount, 0);
    assert.equal(landmark.focusedCount, 1);
});

test('omlxRestoreFocus resolves selector strings via querySelectorAll and skips hidden responsive duplicates', () => {
    setupDom();
    const mobileHidden = makeFocusable('mobile-cancel', { visible: false });
    const desktopVisible = makeFocusable('desktop-cancel', { visible: true });
    const root = {
        querySelectorAll(sel) {
            return sel === '[data-inline-confirm-cancel]' ? [mobileHidden, desktopVisible] : [];
        },
    };

    const focused = omlxRestoreFocus(['[data-inline-confirm-cancel]'], { root, immediate: true });
    assert.equal(focused, desktopVisible);
    assert.equal(global.document.activeElement, desktopVisible);
    assert.equal(mobileHidden.focusedCount, 0);
});

test('omlxRestoreFocus tolerates throwing getter functions and waits for nextTick or requestAnimationFrame', () => {
    const body = setupDom();
    const target = makeFocusable('target');
    const scheduled = [];

    omlxRestoreFocus(
        [
            () => { throw new Error('stale closure'); },
            () => target,
        ],
        { nextTick: (fn) => scheduled.push(fn) }
    );
    assert.equal(global.document.activeElement, body);
    assert.equal(scheduled.length, 1);
    scheduled[0]();
    assert.equal(global.document.activeElement, target);

    const rafTarget = makeFocusable('rafTarget');
    const rafQueue = [];
    const prevRaf = global.requestAnimationFrame;
    global.requestAnimationFrame = (fn) => rafQueue.push(fn);
    try {
        omlxRestoreFocus([rafTarget]);
        assert.equal(global.document.activeElement, target);
        assert.equal(rafQueue.length, 1);
        rafQueue[0]();
        assert.equal(global.document.activeElement, rafTarget);
    } finally {
        global.requestAnimationFrame = prevRaf;
    }
});

test('createDisclosureFocusManager records opener, focuses preferred panel control, and restores opener on close', () => {
    const opener = makeFocusable('row-trigger');
    setupDom(opener);
    const closeBtn = makeFocusable('close-btn');
    const panel = makeDialog('detail-panel', { controls: [closeBtn] });

    const mgr = createDisclosureFocusManager();
    mgr.recordOpener(opener, 'L42');
    mgr.focusPanel(panel, closeBtn);
    assert.equal(global.document.activeElement, closeBtn);

    mgr.restoreFocus();
    assert.equal(global.document.activeElement, opener);
});

test('createDisclosureFocusManager resolves re-mounted trigger by key and falls back when virtualized out', () => {
    const detachedOpener = makeFocusable('detached-trigger', { connected: true });
    setupDom(detachedOpener);
    const remountedTrigger = makeFocusable('remounted-trigger');
    const fallbackViewport = makeFocusable('log-viewport', { tabIndex: -1 });
    let lookupResult = remountedTrigger;

    const mgr = createDisclosureFocusManager({
        resolveTrigger: (key) => (key === 'L99' ? lookupResult : null),
        resolveFallback: () => [fallbackViewport],
    });

    // Opener detaches but remounted trigger with matching key exists
    mgr.recordOpener(detachedOpener, 'L99');
    detachedOpener.isConnected = false;
    mgr.restoreFocus();
    assert.equal(global.document.activeElement, remountedTrigger);

    // Opener detaches and row was virtualized out -> falls back to viewport
    const secondOpener = makeFocusable('detached-2', { connected: true });
    mgr.recordOpener(secondOpener, 'L99');
    secondOpener.isConnected = false;
    lookupResult = null;
    mgr.restoreFocus();
    assert.equal(global.document.activeElement, fallbackViewport);
});

test('createDisclosureFocusManager.handleEscape prevents default, stops propagation, and invokes onClose', () => {
    setupDom();
    const mgr = createDisclosureFocusManager();
    let prevented = false;
    let stopped = false;
    let closed = 0;

    const handled = mgr.handleEscape(
        {
            key: 'Escape',
            defaultPrevented: false,
            preventDefault() { prevented = true; },
            stopPropagation() { stopped = true; },
        },
        () => { closed += 1; }
    );
    assert.equal(handled, true);
    assert.equal(prevented, true);
    assert.equal(stopped, true);
    assert.equal(closed, 1);

    // Non-Escape key is ignored
    assert.equal(mgr.handleEscape({ key: 'Enter', defaultPrevented: false }, () => { closed += 1; }), false);
    assert.equal(closed, 1);
});

test('restoreFocusToTarget focuses primary target or fallback when primary is detached', () => {
    const body = setupDom();
    const primary = makeFocusable('search-input');
    const fallback = makeFocusable('fallback-btn');

    restoreFocusToTarget(primary, fallback);
    assert.equal(global.document.activeElement, primary);

    primary.isConnected = false;
    global.document.activeElement = body;
    restoreFocusToTarget(primary, fallback);
    assert.equal(global.document.activeElement, fallback);
});
