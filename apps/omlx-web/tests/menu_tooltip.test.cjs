const test = require('node:test');
const assert = require('node:assert/strict');
const controller = require('../omlx_web/static/js/menu_tooltip.js');

function makeElement(name, { role = 'menuitem', disabled = false, visible = true, attrs = {} } = {}) {
    const store = new Map(Object.entries(attrs));
    if (role) store.set('role', role);
    return {
        name,
        disabled,
        focusedCount: 0,
        focus() {
            this.focusedCount += 1;
            global.document.activeElement = this;
        },
        matches(sel) {
            return sel === ':disabled' && this.disabled;
        },
        getClientRects() {
            return visible ? [{}] : [];
        },
        getAttribute(k) {
            return store.has(k) ? store.get(k) : null;
        },
        setAttribute(k, v) {
            store.set(k, String(v));
        },
        removeAttribute(k) {
            store.delete(k);
        },
    };
}

function makeMenu(items) {
    return {
        querySelectorAll() {
            return items;
        },
        contains(node) {
            return node === this || items.includes(node);
        },
    };
}

function setupDom(elementsById = {}, active = null) {
    const body = makeElement('body', { role: null });
    const listeners = {};
    global.document = {
        body,
        activeElement: active || body,
        getElementById(id) {
            return elementsById[id] || null;
        },
        addEventListener(type, fn) {
            listeners[type] = listeners[type] || [];
            listeners[type].push(fn);
        },
    };
    global.getComputedStyle = () => ({ display: 'block', visibility: 'visible' });
    return { body, listeners };
}

test('handleMenuTriggerKeydown opens menu on Enter, Space, ArrowDown, and ArrowUp', () => {
    setupDom();
    const opened = [];
    const options = {
        isOpen: () => false,
        open: (pos) => opened.push(pos),
        close: () => {},
    };

    for (const [key, expected] of [
        ['Enter', 'first'],
        [' ', 'first'],
        ['ArrowDown', 'first'],
        ['ArrowUp', 'last'],
    ]) {
        let prevented = false;
        const handled = controller.handleMenuTriggerKeydown(
            { key, preventDefault() { prevented = true; } },
            options
        );
        assert.equal(handled, true);
        assert.equal(prevented, true);
        assert.equal(opened.at(-1), expected);
    }
});

test('handleMenuKeydown navigates ArrowDown, ArrowUp, Home, End, Escape, and Tab', () => {
    const trigger = makeElement('trigger', { role: null });
    const item1 = makeElement('item1', { role: 'menuitem' });
    const item2 = makeElement('item2', { role: 'menuitemcheckbox' });
    const item3 = makeElement('item3', { role: 'menuitem' });
    const hidden = makeElement('hidden', { role: 'menuitem', visible: false });
    const menu = makeMenu([item1, hidden, item2, item3]);
    setupDom({ 'trigger-btn': trigger }, item1);

    let closedCount = 0;
    const closeFn = () => { closedCount += 1; };

    const press = (key) => {
        let prevented = false;
        let stopped = false;
        controller.handleMenuKeydown(
            {
                key,
                currentTarget: menu,
                preventDefault() { prevented = true; },
                stopPropagation() { stopped = true; },
            },
            closeFn,
            'trigger-btn'
        );
        return { prevented, stopped };
    };

    assert.equal(press('ArrowDown').prevented, true);
    assert.equal(global.document.activeElement, item2);

    assert.equal(press('End').prevented, true);
    assert.equal(global.document.activeElement, item3);

    assert.equal(press('ArrowDown').prevented, true);
    assert.equal(global.document.activeElement, item1);

    assert.equal(press('ArrowUp').prevented, true);
    assert.equal(global.document.activeElement, item3);

    assert.equal(press('Home').prevented, true);
    assert.equal(global.document.activeElement, item1);

    const esc = press('Escape');
    assert.equal(esc.prevented, true);
    assert.equal(esc.stopped, true);
    assert.equal(closedCount, 1);
    assert.equal(global.document.activeElement, trigger);

    item2.focus();
    const tab = press('Tab');
    assert.equal(tab.prevented, false);
    assert.equal(closedCount, 2);
});

test('omlxTooltip supports hover bridge delay, cancelHide, and global Escape without moving focus', async () => {
    const trigger = makeElement('trigger', { role: null });
    setupDom({}, trigger);
    const tip = controller.omlxTooltip('test-tip', 30);
    tip.init();

    tip.show();
    assert.equal(tip.open, true);

    tip.scheduleHide();
    tip.cancelHide();
    await new Promise((resolve) => setTimeout(resolve, 45));
    assert.equal(tip.open, true);

    let prevented = false;
    controller.handleDocumentEscape({
        key: 'Escape',
        defaultPrevented: false,
        preventDefault() { prevented = true; },
    });
    assert.equal(prevented, true);
    assert.equal(tip.open, false);
    assert.equal(global.document.activeElement, trigger);

    // Pressing Escape when nothing is open does not preventDefault (preserves modal Escape).
    let preventedAgain = false;
    controller.handleDocumentEscape({
        key: 'Escape',
        defaultPrevented: false,
        preventDefault() { preventedAgain = true; },
    });
    assert.equal(preventedAgain, false);

    tip.destroy();
});

test('linkDescribedBy and unlinkDescribedBy preserve existing tokens', () => {
    const el = makeElement('badge', { role: null, attrs: { 'aria-describedby': 'existing-id' } });
    controller.linkDescribedBy(el, 'dashboard-floating-tooltip');
    assert.equal(el.getAttribute('aria-describedby'), 'existing-id dashboard-floating-tooltip');

    controller.unlinkDescribedBy(el, 'dashboard-floating-tooltip');
    assert.equal(el.getAttribute('aria-describedby'), 'existing-id');

    controller.unlinkDescribedBy(el, 'existing-id');
    assert.equal(el.getAttribute('aria-describedby'), null);
});

test('omlxMenu manages open state, trigger/panel keyboard navigation, and focus return', () => {
    const trigger = makeElement('trigger', { role: null });
    const item1 = makeElement('item1', { role: 'menuitemradio' });
    const item2 = makeElement('item2', { role: 'menuitemradio' });
    const panel = makeMenu([item1, item2]);
    setupDom({}, trigger);

    const menu = controller.omlxMenu();
    menu.$refs = { trigger, panel };
    menu.$nextTick = (cb) => cb();

    assert.equal(menu.open, false);
    menu.toggle();
    assert.equal(menu.open, true);
    menu.toggle();
    assert.equal(menu.open, false);

    // ArrowDown opens and focuses first item
    let prevented = false;
    assert.equal(
        menu.onTriggerKeydown({ key: 'ArrowDown', preventDefault() { prevented = true; } }),
        true
    );
    assert.equal(prevented, true);
    assert.equal(menu.open, true);
    assert.equal(global.document.activeElement, item1);

    // ArrowDown inside panel moves to second item
    menu.onPanelKeydown({
        key: 'ArrowDown',
        currentTarget: panel,
        preventDefault() {},
        stopPropagation() {},
    });
    assert.equal(global.document.activeElement, item2);

    // Escape closes menu, stops propagation, and restores focus to trigger
    let escPrevented = false;
    let escStopped = false;
    menu.onPanelKeydown({
        key: 'Escape',
        currentTarget: panel,
        preventDefault() { escPrevented = true; },
        stopPropagation() { escStopped = true; },
    });
    assert.equal(escPrevented, true);
    assert.equal(escStopped, true);
    assert.equal(menu.open, false);
    assert.equal(global.document.activeElement, trigger);

    // ArrowUp opens and focuses last item; closeMenu(true) restores trigger focus
    menu.onTriggerKeydown({ key: 'ArrowUp', preventDefault() {} });
    assert.equal(menu.open, true);
    assert.equal(global.document.activeElement, item2);
    menu.closeMenu(true);
    assert.equal(menu.open, false);
    assert.equal(global.document.activeElement, trigger);
});

test('handlePopoverKeydown and omlxPopover dismiss on Escape without intercepting arrow keys', () => {
    const trigger = makeElement('popover-trigger', { role: null });
    const slider = makeElement('slider', { role: null });
    const wrapper = makeMenu([trigger, slider]);
    setupDom({}, slider);

    const popover = controller.omlxPopover();
    popover.$refs = { trigger };

    // Escape while closed does not preventDefault or stopPropagation
    let closedPrevented = false;
    let closedStopped = false;
    assert.equal(
        popover.onKeydown({
            key: 'Escape',
            currentTarget: wrapper,
            preventDefault() { closedPrevented = true; },
            stopPropagation() { closedStopped = true; },
        }),
        false
    );
    assert.equal(closedPrevented, false);
    assert.equal(closedStopped, false);

    popover.openPopover();
    assert.equal(popover.open, true);

    // Arrow keys, Home, End, and Tab pass through untouched for native form controls
    for (const key of ['ArrowDown', 'ArrowUp', 'ArrowLeft', 'ArrowRight', 'Home', 'End', 'Tab']) {
        let keyPrevented = false;
        assert.equal(
            popover.onKeydown({
                key,
                currentTarget: wrapper,
                preventDefault() { keyPrevented = true; },
                stopPropagation() {},
            }),
            false
        );
        assert.equal(keyPrevented, false);
    }
    assert.equal(popover.open, true);
    assert.equal(global.document.activeElement, slider);

    // Escape prevents default, stops propagation, closes popover, and restores trigger focus
    let escPrevented = false;
    let escStopped = false;
    assert.equal(
        popover.onKeydown({
            key: 'Escape',
            currentTarget: wrapper,
            preventDefault() { escPrevented = true; },
            stopPropagation() { escStopped = true; },
        }),
        true
    );
    assert.equal(escPrevented, true);
    assert.equal(escStopped, true);
    assert.equal(popover.open, false);
    assert.equal(global.document.activeElement, trigger);
});
