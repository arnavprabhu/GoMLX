const test = require('node:test');
const assert = require('node:assert/strict');
const {
    syncModalDialog,
    trapDialogFocus,
    getTabbableControls,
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

function makeDetails(name, { open = false, parentElement = null, children = [] } = {}) {
    const details = {
        name,
        tagName: 'DETAILS',
        open,
        parentElement,
        children,
        closest(sel) {
            if (sel === 'details:not([open])') {
                if (!this.open) return this;
                return this.parentElement && typeof this.parentElement.closest === 'function'
                    ? this.parentElement.closest(sel)
                    : null;
            }
            return null;
        },
    };
    return details;
}

function makeRichControl(
    name,
    {
        tagName = 'BUTTON',
        tabIndex = 0,
        disabled = false,
        disabledProp = false,
        inert = false,
        visible = true,
        connected = true,
        parentElement = null,
        docOrder = 0,
    } = {},
) {
    const el = {
        name,
        tagName,
        tabIndex,
        disabled: disabledProp,
        isConnected: connected,
        parentElement,
        docOrder,
        focusedCount: 0,
        focus() {
            this.focusedCount += 1;
            global.document.activeElement = this;
        },
        matches(sel) {
            return sel === ':disabled' && disabled;
        },
        closest(sel) {
            if (sel === '[inert]') return inert ? {} : null;
            if (sel === 'details:not([open])') {
                let node = this.parentElement;
                while (node) {
                    if (node.tagName === 'DETAILS' && !node.open) return node;
                    node = node.parentElement;
                }
                return null;
            }
            return null;
        },
        getClientRects() {
            return visible ? [{}] : [];
        },
        compareDocumentPosition(other) {
            if (!other || this === other) return 0;
            return this.docOrder < other.docOrder ? 4 : 2;
        },
    };
    return el;
}

test('getTabbableControls includes details > summary:first-of-type and filters closed details, disabled, inert, and hidden controls', () => {
    setupDom();
    const closedDetails = makeDetails('closed-guide', { open: false });
    const firstSummary = makeRichControl('first-summary', {
        tagName: 'SUMMARY',
        parentElement: closedDetails,
    });
    const secondSummary = makeRichControl('second-summary', {
        tagName: 'SUMMARY',
        parentElement: closedDetails,
    });
    const closedChildInput = makeRichControl('closed-checkbox', {
        tagName: 'INPUT',
        parentElement: closedDetails,
    });
    const nestedDetails = makeDetails('nested-details', {
        open: false,
        parentElement: closedDetails,
    });
    const nestedSummary = makeRichControl('nested-summary', {
        tagName: 'SUMMARY',
        parentElement: nestedDetails,
    });
    nestedDetails.children = [nestedSummary];
    closedDetails.children = [firstSummary, secondSummary, closedChildInput, nestedDetails];

    const openDetails = makeDetails('open-overrides', { open: true });
    const openSummary = makeRichControl('open-summary', {
        tagName: 'SUMMARY',
        parentElement: openDetails,
    });
    const enabledCheckbox = makeRichControl('enabled-checkbox', {
        tagName: 'INPUT',
        parentElement: openDetails,
    });
    const disabledAttrCheckbox = makeRichControl('disabled-attr-checkbox', {
        tagName: 'INPUT',
        disabled: true,
        parentElement: openDetails,
    });
    const disabledPropCheckbox = makeRichControl('disabled-prop-checkbox', {
        tagName: 'INPUT',
        disabledProp: true,
        parentElement: openDetails,
    });
    openDetails.children = [
        openSummary,
        enabledCheckbox,
        disabledAttrCheckbox,
        disabledPropCheckbox,
    ];

    const inertBtn = makeRichControl('inert-btn', { inert: true });
    const negTabBtn = makeRichControl('neg-tab-btn', { tabIndex: -1 });
    const hiddenRectBtn = makeRichControl('hidden-rect-btn', { visible: false });
    const displayNoneBtn = makeRichControl('display-none-btn');
    const visibilityHiddenBtn = makeRichControl('visibility-hidden-btn');
    const visibleBtn = makeRichControl('visible-btn');

    global.getComputedStyle = (el) => ({
        visibility: el === visibilityHiddenBtn ? 'hidden' : 'visible',
        display: el === displayNoneBtn ? 'none' : 'block',
    });

    let queriedSelector = '';
    const container = {
        querySelectorAll(sel) {
            queriedSelector = sel;
            return [
                firstSummary,
                secondSummary,
                closedChildInput,
                nestedSummary,
                openSummary,
                enabledCheckbox,
                disabledAttrCheckbox,
                disabledPropCheckbox,
                inertBtn,
                negTabBtn,
                hiddenRectBtn,
                displayNoneBtn,
                visibilityHiddenBtn,
                visibleBtn,
            ];
        },
    };

    const controls = getTabbableControls(container);
    assert.ok(queriedSelector.includes('details > summary:first-of-type'));
    assert.ok(queriedSelector.includes('input:not([type="hidden"])'));
    assert.ok(queriedSelector.includes('area[href]'));
    assert.ok(queriedSelector.includes('audio[controls]'));
    assert.ok(queriedSelector.includes('video[controls]'));
    assert.ok(queriedSelector.includes('[contenteditable]:not([contenteditable="false"])'));
    assert.deepEqual(controls, [firstSummary, openSummary, enabledCheckbox, visibleBtn]);

    // Toggling closedDetails open exposes its child input, while keeping second summary excluded when closed again.
    closedDetails.open = true;
    assert.deepEqual(getTabbableControls(container), [
        firstSummary,
        secondSummary,
        closedChildInput,
        nestedSummary,
        openSummary,
        enabledCheckbox,
        visibleBtn,
    ]);
    closedDetails.open = false;
    assert.deepEqual(getTabbableControls(container), [
        firstSummary,
        openSummary,
        enabledCheckbox,
        visibleBtn,
    ]);
});

test('trapDialogFocus allows Tab past summary disclosures and traverses open checkboxes while skipping disabled ones', () => {
    setupDom();
    const firstBtn = makeRichControl('close-btn', { docOrder: 1 });
    const details = makeDetails('ane-overrides', { open: false });
    const summary = makeRichControl('overrides-summary', {
        tagName: 'SUMMARY',
        parentElement: details,
        docOrder: 2,
    });
    const cbAllowCpu = makeRichControl('allow-cpu', {
        tagName: 'INPUT',
        parentElement: details,
        docOrder: 3,
    });
    const cbCpuGate = makeRichControl('allow-cpu-gate', {
        tagName: 'INPUT',
        disabled: true,
        disabledProp: true,
        parentElement: details,
        docOrder: 4,
    });
    const cbAllowAneGdn = makeRichControl('allow-ane-gdn', {
        tagName: 'INPUT',
        parentElement: details,
        docOrder: 5,
    });
    details.children = [summary, cbAllowCpu, cbCpuGate, cbAllowAneGdn];
    const saveBtn = makeRichControl('save-btn', { docOrder: 6 });

    const allNodes = [firstBtn, summary, cbAllowCpu, cbCpuGate, cbAllowAneGdn, saveBtn];
    const dialog = makeDialog('model-settings', { controls: allNodes });

    // Collapsed: Tab and Shift+Tab on summary are not hijacked.
    summary.focus();
    let prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: false,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, false);
    assert.equal(global.document.activeElement, summary);

    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: true,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, false);
    assert.equal(global.document.activeElement, summary);

    // Expanded: enabled checkboxes are included, disabled checkbox is excluded.
    details.open = true;
    assert.deepEqual(getTabbableControls(dialog), [
        firstBtn,
        summary,
        cbAllowCpu,
        cbAllowAneGdn,
        saveBtn,
    ]);

    cbAllowCpu.focus();
    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: false,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, false);
    assert.equal(global.document.activeElement, cbAllowCpu);

    // Wrapping still works at dialog boundaries.
    saveBtn.focus();
    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: false,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, firstBtn);
});

test('trapDialogFocus hardens boundary checks when activeElement is inside container but absent from controls', () => {
    const body = setupDom();
    const heading = makeRichControl('modal-title', { tagName: 'H2', tabIndex: -1, docOrder: 1 });
    const first = makeRichControl('first-btn', { docOrder: 2 });
    const customWidget = makeRichControl('custom-widget', {
        tagName: 'DIV',
        tabIndex: -1,
        docOrder: 3,
    });
    const last = makeRichControl('last-btn', { docOrder: 4 });
    const footerNote = makeRichControl('footer-note', {
        tagName: 'DIV',
        tabIndex: -1,
        docOrder: 5,
    });

    const containedNodes = [heading, first, customWidget, last, footerNote];
    const dialog = {
        ...makeDialog('modal', { controls: [first, last] }),
        contains(node) {
            return node === this || containedNodes.includes(node);
        },
    };

    // Focus inside container between first and last: neither Tab nor Shift+Tab snaps focus.
    customWidget.focus();
    let prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: false,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, false);
    assert.equal(global.document.activeElement, customWidget);

    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: true,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, false);
    assert.equal(global.document.activeElement, customWidget);

    // Focus inside container BEFORE first control: Shift+Tab wraps to last, Tab lets native advance.
    heading.focus();
    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: false,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, false);
    assert.equal(global.document.activeElement, heading);

    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: true,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, last);

    // Focus inside container AFTER last control: Tab wraps to first, Shift+Tab lets native retreat.
    footerNote.focus();
    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: true,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, false);
    assert.equal(global.document.activeElement, footerNote);

    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: false,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, first);

    // Focus outside container: snaps to first on Tab and last on Shift+Tab.
    global.document.activeElement = body;
    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: false,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, first);

    global.document.activeElement = body;
    prevented = false;
    trapDialogFocus({
        currentTarget: dialog,
        shiftKey: true,
        preventDefault() {
            prevented = true;
        },
    });
    assert.equal(prevented, true);
    assert.equal(global.document.activeElement, last);
});

test('createDisclosureFocusManager.focusPanel reuses getTabbableControls for summaries and skips closed or disabled children', () => {
    setupDom();
    const closedDetails = makeDetails('panel-details', { open: false });
    const hiddenChild = makeRichControl('hidden-child', {
        tagName: 'INPUT',
        parentElement: closedDetails,
    });
    const disabledBtn = makeRichControl('disabled-btn', { disabled: true, disabledProp: true });
    const summary = makeRichControl('panel-summary', {
        tagName: 'SUMMARY',
        parentElement: closedDetails,
    });
    closedDetails.children = [summary, hiddenChild];

    const panel = makeDialog('disclosure-panel', {
        controls: [disabledBtn, hiddenChild, summary],
    });
    const mgr = createDisclosureFocusManager();
    const focused = mgr.focusPanel(panel);
    assert.equal(focused, summary);
    assert.equal(global.document.activeElement, summary);

    // Falls back to panel with tabindex="-1" when all controls are ineligible.
    const attrs = {};
    const emptyPanel = {
        ...makeDialog('empty-panel', { controls: [disabledBtn, hiddenChild] }),
        setAttribute(k, v) {
            attrs[k] = v;
        },
    };
    const fallbackFocused = mgr.focusPanel(emptyPanel);
    assert.equal(fallbackFocused, emptyPanel);
    assert.equal(attrs.tabindex, '-1');
    assert.equal(global.document.activeElement, emptyPanel);
});
