// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/row_removal_focus_ui.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const dashboardSource = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
const dialogFocusSource = fs.readFileSync(path.join(WEB, 'static/js/dialog_focus.js'), 'utf8');

function makeFocusable(name, { disabled = false, visible = true, connected = true } = {}) {
    const el = {
        name,
        disabled,
        isConnected: connected,
        focusedCount: 0,
        _closestMap: {},
        focus() {
            this.focusedCount += 1;
            this._doc.activeElement = this;
        },
        matches(sel) {
            return sel === ':disabled' && Boolean(this.disabled);
        },
        getClientRects() {
            return visible ? [{}] : [];
        },
        closest(sel) {
            return this._closestMap[sel] || null;
        },
    };
    return el;
}

function createHarness() {
    const body = { name: 'body', isConnected: true };
    const doc = {
        body,
        activeElement: body,
        documentElement: { setAttribute() {}, classList: { toggle() {} } },
        addEventListener() {},
        querySelector(sel) {
            return doc._selectors[sel] || null;
        },
        querySelectorAll(sel) {
            const val = doc._selectors[sel];
            if (!val) return [];
            return Array.isArray(val) ? val : [val];
        },
        _selectors: {},
    };

    const nextTickQueue = [];
    const rafQueue = [];

    const win = {
        t: (k) => k,
        location: {
            href: 'http://127.0.0.1:8000/admin/dashboard',
            search: '',
            hash: '',
            reload() {},
        },
        history: { replaceState() {} },
        addEventListener() {},
        dispatchEvent() {},
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        requestAnimationFrame: (fn) => rafQueue.push(fn),
        getComputedStyle: () => ({ visibility: 'visible', display: 'block' }),
    };

    const sandbox = {
        URL,
        URLSearchParams,
        console: { error() {}, warn() {}, log() {} },
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        window: win,
        self: win,
        navigator: { language: 'en' },
        document: doc,
        requestAnimationFrame: win.requestAnimationFrame,
        getComputedStyle: win.getComputedStyle,
        setTimeout,
        clearTimeout,
        setInterval: () => 0,
        clearInterval() {},
        fetch: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    };

    vm.runInNewContext(dialogFocusSource, sandbox);
    assert.equal(typeof win.omlxRestoreFocus, 'function');

    const createDashboard = vm.runInNewContext(`${dashboardSource}\ndashboard;`, sandbox);
    const component = createDashboard();
    component.$nextTick = (fn) => nextTickQueue.push(fn);

    function flushFocus() {
        while (nextTickQueue.length) {
            const fn = nextTickQueue.shift();
            fn();
        }
        while (rafQueue.length) {
            const fn = rafQueue.shift();
            fn();
        }
    }

    function bindEl(el) {
        el._doc = doc;
        return el;
    }

    return { component, doc, body, flushFocus, bindEl };
}

test('removeModelDir focuses adjacent remove button, then remaining input when one row remains, and is a no-op at length 1', () => {
    const { component, doc, flushFocus, bindEl } = createHarness();
    component.globalSettings.model.model_dirs = ['/dir/a', '/dir/b', '/dir/c'];

    const addBtn = bindEl(makeFocusable('add-dir'));
    const mainContent = bindEl(makeFocusable('main-content'));
    doc._selectors['[data-model-dir-add]'] = addBtn;
    doc._selectors['#main-content'] = mainContent;

    const listEl = {
        _rows: [],
        querySelectorAll(sel) {
            return sel === '[data-model-dir-row]' ? this._rows : [];
        },
    };
    doc._selectors['[data-model-dir-list]'] = listEl;

    function rebuildRows() {
        const dirs = component.globalSettings.model.model_dirs;
        const disableRemove = dirs.length <= 1;
        listEl._rows = dirs.map((dir, i) => {
            const input = bindEl(makeFocusable(`input-${dir}`));
            const removeBtn = bindEl(makeFocusable(`remove-${dir}`, { disabled: disableRemove }));
            const row = {
                dir,
                index: i,
                closest(sel) {
                    return sel === '[data-model-dir-list]' ? listEl : null;
                },
                querySelector(sel) {
                    if (sel === '[data-model-dir-remove]') return removeBtn;
                    if (sel === 'input[type="text"], input') return input;
                    return null;
                },
            };
            removeBtn._closestMap['[data-model-dir-row]'] = row;
            return row;
        });
    }

    rebuildRows();

    // 1. Remove middle row (index 1: '/dir/b') -> adjacent row at index 1 ('/dir/c') remove button gets focus
    const middleRemoveBtn = listEl._rows[1].querySelector('[data-model-dir-remove]');
    middleRemoveBtn.focus();
    component.removeModelDir(1, middleRemoveBtn);
    assert.deepEqual(component.globalSettings.model.model_dirs, ['/dir/a', '/dir/c']);
    rebuildRows();
    flushFocus();
    assert.equal(doc.activeElement.name, 'remove-/dir/c');

    // 2. Remove last row (index 1: '/dir/c') -> only 1 row remains, its remove button is disabled,
    //    so omlxRestoreFocus skips it and focuses the remaining text input ('/dir/a')
    const lastRemoveBtn = listEl._rows[1].querySelector('[data-model-dir-remove]');
    lastRemoveBtn.focus();
    component.removeModelDir(1, lastRemoveBtn);
    assert.deepEqual(component.globalSettings.model.model_dirs, ['/dir/a']);
    rebuildRows();
    assert.equal(listEl._rows[0].querySelector('[data-model-dir-remove]').disabled, true);
    flushFocus();
    assert.equal(doc.activeElement.name, 'input-/dir/a');

    // 3. Removing when only 1 row remains is a no-op
    component.removeModelDir(0, listEl._rows[0].querySelector('[data-model-dir-remove]'));
    assert.deepEqual(component.globalSettings.model.model_dirs, ['/dir/a']);
});

test('removeCtKwargEntry focuses adjacent remove button and falls back to #mms-add-kwarg-trigger when empty', () => {
    const { component, doc, flushFocus, bindEl } = createHarness();
    component.modelSettings.ctKwargEntries = [
        { type: 'enable_thinking', value: 'true', force: false },
        { type: 'custom', key: 'foo', value: 'bar', force: false },
    ];

    const addTrigger = bindEl(makeFocusable('mms-add-kwarg-trigger'));
    const mainContent = bindEl(makeFocusable('main-content'));
    doc._selectors['#mms-add-kwarg-trigger'] = addTrigger;
    doc._selectors['#main-content'] = mainContent;

    const parentEl = {
        _rows: [],
        querySelectorAll(sel) {
            return sel === '[data-ct-kwarg-row]' ? this._rows : [];
        },
    };

    function rebuildRows() {
        parentEl._rows = component.modelSettings.ctKwargEntries.map((entry, i) => {
            const removeBtn = bindEl(makeFocusable(`remove-kwarg-${entry.type}-${i}`));
            const row = {
                parentElement: parentEl,
                querySelector(sel) {
                    return sel === '[data-ct-kwarg-remove]' ? removeBtn : null;
                },
            };
            removeBtn._closestMap['[data-ct-kwarg-row]'] = row;
            return row;
        });
    }

    rebuildRows();

    // 1. Remove first kwarg row -> focuses remaining row's remove button
    const firstRemove = parentEl._rows[0].querySelector('[data-ct-kwarg-remove]');
    firstRemove.focus();
    component.removeCtKwargEntry(0, firstRemove);
    assert.equal(component.modelSettings.ctKwargEntries.length, 1);
    rebuildRows();
    flushFocus();
    assert.equal(doc.activeElement.name, 'remove-kwarg-custom-0');

    // 2. Remove last kwarg row -> focuses #mms-add-kwarg-trigger (never #main-content)
    const lastRemove = parentEl._rows[0].querySelector('[data-ct-kwarg-remove]');
    lastRemove.focus();
    component.removeCtKwargEntry(0, lastRemove);
    assert.equal(component.modelSettings.ctKwargEntries.length, 0);
    rebuildRows();
    flushFocus();
    assert.equal(doc.activeElement, addTrigger);
    assert.equal(mainContent.focusedCount, 0);
});
