// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/settings_search_and_preferences_ui.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const commonSource = fs.readFileSync(path.join(WEB, 'static/js/common.js'), 'utf8');
const feedbackSource = fs.readFileSync(path.join(WEB, 'static/js/feedback.js'), 'utf8');
const dashboardSource = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
const settingsTemplate = fs.readFileSync(path.join(WEB, 'templates/dashboard/_settings.html'), 'utf8');
const modelSettingsModalTemplate = fs.readFileSync(path.join(WEB, 'templates/dashboard/_modal_model_settings.html'), 'utf8');
const uiMacrosTemplate = fs.readFileSync(path.join(WEB, 'templates/components/ui.html'), 'utf8');
const enJson = JSON.parse(fs.readFileSync(path.join(WEB, 'i18n/en.json'), 'utf8'));

function createDashboardFixture(options = {}) {
    const docListeners = {};
    const focused = [];
    const announced = [];
    const timers = new Map();
    let nextTimerId = 1;
    const elementsById = options.elementsById || {};
    const translations = options.translations || enJson;

    const win = {
        t: (key) => translations[key] || enJson[key] || key,
        location: {
            href: 'http://127.0.0.1:8000/admin/dashboard?tab=settings&settingsTab=global',
            search: '?tab=settings&settingsTab=global',
            hash: '',
            reload() {},
        },
        history: { replaceState() {} },
        addEventListener() {},
        dispatchEvent() {},
        matchMedia: () => ({ matches: false, addEventListener() {} }),
        omlxConfirm: async () => true,
        omlxToast: () => {},
        omlxAnnounce: (msg, opts) => announced.push({ msg, opts }),
    };

    const doc = {
        documentElement: { setAttribute() {}, classList: { toggle() {} } },
        addEventListener(event, fn) {
            docListeners[event] = docListeners[event] || [];
            docListeners[event].push(fn);
        },
        getElementById(id) {
            return elementsById[id] || null;
        },
        querySelector() {
            return null;
        },
        visibilityState: 'visible',
        hidden: false,
    };

    const makeFocusableInput = (id) => ({
        id,
        focused: false,
        selected: false,
        focus() {
            this.focused = true;
            focused.push(id);
        },
        select() {
            this.selected = true;
        },
    });

    if (!elementsById['global-settings-search']) {
        elementsById['global-settings-search'] = makeFocusableInput('global-settings-search');
    }
    if (!elementsById['ms-settings-search']) {
        elementsById['ms-settings-search'] = makeFocusableInput('ms-settings-search');
    }

    const sandbox = {
        URL,
        URLSearchParams,
        CustomEvent: class FakeCustomEvent {
            constructor(type, init = {}) {
                this.type = type;
                this.detail = init.detail;
            }
        },
        console: { error() {}, warn() {}, log() {} },
        localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
        window: win,
        navigator: { language: 'en' },
        document: doc,
        setTimeout: (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, { fn, ms });
            return id;
        },
        clearTimeout: (id) => {
            timers.delete(id);
        },
        fetch: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    };
    vm.runInNewContext(commonSource, sandbox);
    const create = vm.runInNewContext(dashboardSource + '\n dashboard;', sandbox);

    const state = create();
    state.mainTab = 'settings';
    state.activeTab = 'global';
    state.$refs = {};
    state.$nextTick = (fn) => fn?.();
    const flushTimers = () => {
        const entries = Array.from(timers.entries());
        timers.clear();
        for (const [, entry] of entries) {
            entry.fn();
        }
    };
    return { state, docListeners, focused, announced, timers, flushTimers, elementsById };
}

test('Global Settings search matches localized labels, English fallback labels, helper text, and aliases', () => {
    // Simulate a non-English locale to verify English fallback labels still match.
    const { state } = createDashboardFixture({
        translations: {
            'settings.server.port': '服务器端口',
            'settings.cache.gdn_snapshot_storage': 'GDN 快照存储',
            'chat.theme_label': '界面主题',
        },
    });

    // Localized match
    const zhPort = state.searchGlobalSettingsIndex('服务器端口');
    assert.ok(zhPort.some((e) => e.section === 'settings-server' && e.id === 'settings-server-port'));

    // English fallback match under non-English UI
    const enPort = state.searchGlobalSettingsIndex('port');
    assert.ok(enPort.some((e) => e.section === 'settings-server' && e.id === 'settings-server-port'));

    // Keyword alias match for GDN / snapshot in Advanced
    const gdn = state.searchGlobalSettingsIndex('gdn');
    assert.ok(gdn.length >= 3);
    assert.ok(gdn.every((e) => e.section === 'settings-advanced'));

    const snapshot = state.searchGlobalSettingsIndex('snapshot');
    assert.ok(snapshot.some((e) => e.section === 'settings-advanced'));

    // Alias match for dark mode in Browser & UI Preferences
    const dark = state.searchGlobalSettingsIndex('dark');
    assert.ok(dark.some((e) => e.section === 'settings-appearance'));

    // Non-matching query returns empty list
    assert.equal(state.searchGlobalSettingsIndex('zzzz-no-such-setting-xyz').length, 0);
});

test('Global Settings search auto-expands settings-advanced on match and restores prior state on clear', () => {
    const { state } = createDashboardFixture();

    // Case 1: Advanced starts collapsed -> expands on match -> collapses back on clear
    state.settingsAdvancedOpen = false;
    state.globalSettingsSearch = 'gdn';
    state.applyGlobalSettingsSearch();

    assert.equal(state.globalSettingsSearchActive, true);
    assert.ok((state.globalSettingsSearchMatches['settings-advanced'] || 0) > 0);
    assert.equal(state.settingsAdvancedOpen, true);
    assert.equal(state.isGlobalSettingsSectionVisible('settings-advanced'), true);
    assert.equal(state.isGlobalSettingsSectionVisible('settings-language'), false);

    state.clearGlobalSettingsSearch();
    assert.equal(state.globalSettingsSearchActive, false);
    assert.equal(state.settingsAdvancedOpen, false);
    assert.equal(state.isGlobalSettingsSectionVisible('settings-language'), true);

    // Case 2: Advanced starts expanded -> stays expanded after clear
    state.settingsAdvancedOpen = true;
    state.globalSettingsSearch = 'sse';
    state.applyGlobalSettingsSearch();
    assert.equal(state.settingsAdvancedOpen, true);

    state.clearGlobalSettingsSearch();
    assert.equal(state.settingsAdvancedOpen, true);
});

test('Model Settings search computes per-tab counts across Essentials, Performance, Experimental, and Presets', () => {
    const { state } = createDashboardFixture();
    state.showModelSettingsModal = true;
    state.modelSettingsTab = 'essentials';

    // Query matching Performance (MTP) when currently on Essentials -> auto-switches to Performance
    state.modelSettingsSearch = 'mtp';
    state.applyModelSettingsSearch();
    assert.equal(state.modelSettingsSearchActive, true);
    assert.ok(state.modelSettingsSearchCounts.performance > 0);
    assert.equal(state.modelSettingsSearchCounts.essentials, 0);
    assert.equal(state.modelSettingsTab, 'performance');

    // Query matching KV cache across Performance / Experimental
    state.modelSettingsSearch = 'kv';
    state.applyModelSettingsSearch();
    assert.ok(state.modelSettingsSearchCounts.performance > 0);
    assert.ok(state.modelSettingsSearchTotalMatches >= state.modelSettingsSearchCounts.performance);

    // Query matching Presets drawer
    state.modelSettingsSearch = 'preset';
    state.applyModelSettingsSearch();
    assert.ok(state.modelSettingsSearchCounts.presets > 0);

    // Clearing search resets all counts
    state.clearModelSettingsSearch();
    assert.equal(state.modelSettingsSearchActive, false);
    assert.equal(state.modelSettingsSearchTotalMatches, 0);
    assert.deepEqual({ ...state.modelSettingsSearchCounts }, {
        essentials: 0,
        performance: 0,
        experimental: 0,
        presets: 0,
    });
});

test('Keyboard shortcuts focus active settings search on / and clear before closing modal on Escape', () => {
    const { state, focused } = createDashboardFixture();

    let prevented = false;
    const slashEvent = {
        key: '/',
        metaKey: false,
        ctrlKey: false,
        altKey: false,
        target: { tagName: 'DIV', isContentEditable: false },
        preventDefault() { prevented = true; },
    };

    // On Global Settings, "/" focuses #global-settings-search
    state.handleSettingsSearchKeydown(slashEvent);
    assert.equal(prevented, true);
    assert.deepEqual(focused, ['global-settings-search']);

    // Typing "/" inside an input must not hijack focus
    prevented = false;
    state.handleSettingsSearchKeydown({
        ...slashEvent,
        target: { tagName: 'INPUT', isContentEditable: false },
    });
    assert.equal(prevented, false);
    assert.deepEqual(focused, ['global-settings-search']);

    // Escape clears active Global Settings search
    state.globalSettingsSearch = 'cache';
    state.applyGlobalSettingsSearch();
    let escPrevented = false;
    state.handleSettingsSearchKeydown({
        key: 'Escape',
        metaKey: false,
        ctrlKey: false,
        altKey: false,
        target: { tagName: 'INPUT', isContentEditable: false },
        preventDefault() { escPrevented = true; },
    });
    assert.equal(escPrevented, true);
    assert.equal(state.globalSettingsSearch, '');

    // When Model Settings modal is open, "/" focuses #ms-settings-search
    state.showModelSettingsModal = true;
    prevented = false;
    state.handleSettingsSearchKeydown(slashEvent);
    assert.equal(prevented, true);
    assert.deepEqual(focused, ['global-settings-search', 'global-settings-search', 'ms-settings-search']);

    // First Escape clears Model Settings search without closing modal; second Escape closes modal
    state.modelSettingsSearch = 'temperature';
    state.applyModelSettingsSearch();
    state.handleModelSettingsEscape();
    assert.equal(state.modelSettingsSearch, '');
    assert.equal(state.showModelSettingsModal, true);
    assert.deepEqual(focused, ['global-settings-search', 'global-settings-search', 'ms-settings-search', 'ms-settings-search']);

    state.handleModelSettingsEscape();
    assert.equal(state.showModelSettingsModal, false);
});

test('Settings search schedules debounced status announcements and cancels on clear or tab switch', async () => {
    const { state, focused, announced, timers, flushTimers } = createDashboardFixture();

    // Global Settings matching query announces after debounce
    state.globalSettingsSearch = 'gdn';
    state.applyGlobalSettingsSearch();
    assert.equal(announced.length, 0);
    assert.equal(timers.size, 1);
    flushTimers();
    assert.equal(announced.length, 1);
    assert.match(announced[0].msg, /^\d+ matching settings\.$/);

    // Zero-match query announces localized empty state
    state.globalSettingsSearch = 'zzzz-no-such-setting';
    state.applyGlobalSettingsSearch();
    flushTimers();
    assert.equal(announced.length, 2);
    assert.equal(announced[1].msg, 'No matching settings for "zzzz-no-such-setting".');

    // User-initiated clear cancels pending timer, announces cleared once, and restores focus
    state.globalSettingsSearch = 'port';
    state.applyGlobalSettingsSearch();
    assert.equal(timers.size, 1);
    state.clearGlobalSettingsSearch({ restoreFocus: true, announce: true });
    assert.equal(timers.size, 0);
    assert.equal(announced.length, 3);
    assert.equal(announced[2].msg, 'Search cleared.');
    assert.deepEqual(focused, ['global-settings-search']);

    // Switching settings tabs cancels any pending global search announcement
    state.globalSettingsSearch = 'port';
    state.applyGlobalSettingsSearch();
    assert.equal(timers.size, 1);
    await state.setSettingsTab('integrations');
    assert.equal(timers.size, 0);
    flushTimers();
    assert.equal(announced.length, 3);
});

test('Model Settings search announces tab switches and keeps open/close resets silent without stealing focus', () => {
    const { state, focused, announced, timers, flushTimers } = createDashboardFixture();
    state.showModelSettingsModal = true;
    state.modelSettingsTab = 'essentials';

    // Query matching Performance from Essentials triggers auto tab switch + announcement
    state.modelSettingsSearch = 'mtp';
    state.applyModelSettingsSearch();
    assert.equal(state.modelSettingsTab, 'performance');
    assert.equal(announced.length, 0);
    flushTimers();
    assert.equal(announced.length, 1);
    assert.match(announced[0].msg, /matching setting(s)?\. Switched to Performance\.$/);

    // User-initiated clear cancels pending filter announcement, announces cleared, and refocuses #ms-settings-search
    state.modelSettingsSearch = 'kv';
    state.applyModelSettingsSearch();
    assert.equal(timers.size, 1);
    state.clearModelSettingsSearch({ restoreFocus: true, announce: true });
    assert.equal(timers.size, 0);
    assert.equal(announced.length, 2);
    assert.equal(announced[1].msg, 'Search cleared.');
    assert.deepEqual(focused, ['ms-settings-search']);

    // Switching Model Settings tab cancels pending search announcement
    state.modelSettingsSearch = 'kv';
    state.applyModelSettingsSearch();
    assert.equal(timers.size, 1);
    state.setModelSettingsTab('essentials');
    assert.equal(timers.size, 0);

    // Closing Model Settings clears search silently without focusing #ms-settings-search or announcing
    state.modelSettingsSearch = 'temperature';
    state.applyModelSettingsSearch();
    assert.equal(timers.size, 1);
    state.closeModelSettings();
    assert.equal(state.modelSettingsSearch, '');
    assert.equal(timers.size, 0);
    flushTimers();
    assert.equal(announced.length, 2);
    assert.deepEqual(focused, ['ms-settings-search']);

    // Programmatic clear (used by openModelSettings) does not focus or announce
    state.modelSettingsSearch = 'cache';
    state.clearModelSettingsSearch();
    assert.equal(state.modelSettingsSearch, '');
    assert.equal(announced.length, 2);
    assert.deepEqual(focused, ['ms-settings-search']);
});

test('feedback.js omlxAnnounce routes announcements to active dialog[open] live region when modal is open', () => {
    const bodyRegion = { id: 'omlx-sr-polite', textContent: '' };
    const dialogRegion = { id: 'ms-settings-sr-status', textContent: '' };
    const openDialog = {
        querySelector(sel) {
            return sel === '[data-omlx-sr-live="polite"]' ? dialogRegion : null;
        },
    };
    let activeDialogs = [openDialog];
    const frames = [];
    const win = {
        requestAnimationFrame(cb) {
            frames.push(cb);
            return frames.length;
        },
        cancelAnimationFrame() {},
    };
    const doc = {
        body: { appendChild() {} },
        getElementById(id) {
            return id === 'omlx-sr-polite' ? bodyRegion : null;
        },
        querySelectorAll(sel) {
            return sel === 'dialog[open]' ? activeDialogs : [];
        },
        addEventListener() {},
    };
    vm.runInNewContext(feedbackSource, { window: win, document: doc, setTimeout, clearTimeout });

    win.omlxAnnounce('2 matching settings. Switched to Performance.', 'polite');
    assert.equal(frames.length, 1);
    frames.shift()();
    assert.equal(dialogRegion.textContent, '2 matching settings. Switched to Performance.');
    assert.equal(bodyRegion.textContent, '');

    // When no dialog is open, announcements fall back to #omlx-sr-polite on document.body
    activeDialogs = [];
    win.omlxAnnounce('Search cleared.', 'polite');
    assert.equal(frames.length, 1);
    frames.shift()();
    assert.equal(bodyRegion.textContent, 'Search cleared.');
});

test('Templates separate immediate preferences, remove duplicate Save Settings button, and wire search UI macros', () => {
    // Shared macros defined in components/ui.html
    assert.match(uiMacrosTemplate, /macro settings_search_field\(/);
    assert.match(uiMacrosTemplate, /macro settings_search_empty\(/);

    // Global Settings search bar & empty state via shared macros
    assert.match(settingsTemplate, /ui\.settings_search_field\(/);
    assert.match(settingsTemplate, /'global-settings-search'/);
    assert.match(settingsTemplate, /applyGlobalSettingsSearch\(\)/);
    assert.match(settingsTemplate, /clearGlobalSettingsSearch\(\{\s*restoreFocus:\s*true,\s*announce:\s*true\s*\}\)/);
    assert.match(settingsTemplate, /ui\.settings_search_empty\(/);
    assert.match(settingsTemplate, /settings\.search\.empty_title/);

    // Browser & UI Preferences group with Saved automatically badge, separated from Server Configuration
    assert.match(settingsTemplate, /settings\.preferences\.heading/);
    assert.match(settingsTemplate, /settings\.preferences\.saved_automatically/);
    assert.match(settingsTemplate, /settings\.server_config\.heading/);
    assert.ok(
        settingsTemplate.indexOf('settings.preferences.heading') < settingsTemplate.indexOf('id="settings-language"'),
        'Browser & UI Preferences heading should precede settings-language'
    );
    assert.ok(
        settingsTemplate.indexOf('id="settings-appearance"') < settingsTemplate.indexOf('settings.server_config.heading'),
        'Server Configuration heading should appear after settings-appearance'
    );

    // Inline "Saves immediately" badges on Sub Keys and HF Token
    const immediateBadges = settingsTemplate.match(/settings\.save\.saves_immediately/g) || [];
    assert.equal(immediateBadges.length, 2, 'Expected 2 inline Saves immediately badges (Sub Keys and HF Token)');

    // Advanced section wired to parent settingsAdvancedOpen with all 6 subsections
    assert.doesNotMatch(settingsTemplate, /x-data="\{\s*advancedOpen:\s*false\s*\}"/);
    assert.match(settingsTemplate, /settingsAdvancedOpen = !settingsAdvancedOpen/);
    const subsections = settingsTemplate.match(/class="settings-advanced-subsection"/g) || [];
    assert.equal(subsections.length, 6, 'Expected 6 .settings-advanced-subsection wrappers');

    // Duplicate bottom Save Settings button removed; only sticky save bar triggers saveGlobalSettings
    const saveCalls = settingsTemplate.match(/saveGlobalSettings\(\)/g) || [];
    assert.equal(saveCalls.length, 1, 'Expected only one saveGlobalSettings() trigger (the sticky save bar)');
    assert.match(settingsTemplate, /restartServerStart\(\)/, 'Restart server button must remain in footer');

    // Model Settings modal search bar, persistent modal live region, per-tab count badges, and empty state
    assert.match(modelSettingsModalTemplate, /ui\.settings_search_field\(/);
    assert.match(modelSettingsModalTemplate, /'ms-settings-search'/);
    assert.match(modelSettingsModalTemplate, /applyModelSettingsSearch\(\)/);
    assert.match(modelSettingsModalTemplate, /clearModelSettingsSearch\(\{\s*restoreFocus:\s*true,\s*announce:\s*true\s*\}\)/);
    assert.match(modelSettingsModalTemplate, /data-omlx-sr-live="polite"/);
    assert.match(modelSettingsModalTemplate, /ui\.settings_search_empty\(/);
    assert.match(modelSettingsModalTemplate, /modelSettingsSearchCounts\.essentials/);
    assert.match(modelSettingsModalTemplate, /modelSettingsSearchCounts\.performance/);
    assert.match(modelSettingsModalTemplate, /modelSettingsSearchCounts\.experimental/);
    assert.match(modelSettingsModalTemplate, /modelSettingsSearchCounts\.presets/);
    assert.match(modelSettingsModalTemplate, /modal\.model_settings\.search\.empty_title/);
});
