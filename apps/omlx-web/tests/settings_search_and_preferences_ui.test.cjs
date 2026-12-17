// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/settings_search_and_preferences_ui.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const dashboardSource = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
const settingsTemplate = fs.readFileSync(path.join(WEB, 'templates/dashboard/_settings.html'), 'utf8');
const modelSettingsModalTemplate = fs.readFileSync(path.join(WEB, 'templates/dashboard/_modal_model_settings.html'), 'utf8');
const enJson = JSON.parse(fs.readFileSync(path.join(WEB, 'i18n/en.json'), 'utf8'));

function createDashboardFixture(options = {}) {
    const docListeners = {};
    const focused = [];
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
        omlxCommon: { applyTheme() {}, checkForUpdate() {}, startUpdateCheckTimer() {} },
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

    const create = vm.runInNewContext(dashboardSource + '\n dashboard;', {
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
        setTimeout: () => 0,
        clearTimeout: () => {},
        fetch: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    });

    const state = create();
    state.mainTab = 'settings';
    state.activeTab = 'global';
    state.$nextTick = (fn) => fn?.();
    return { state, docListeners, focused, elementsById };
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
    assert.deepEqual(focused, ['global-settings-search', 'ms-settings-search']);

    // First Escape clears Model Settings search without closing modal; second Escape closes modal
    state.modelSettingsSearch = 'temperature';
    state.applyModelSettingsSearch();
    state.handleModelSettingsEscape();
    assert.equal(state.modelSettingsSearch, '');
    assert.equal(state.showModelSettingsModal, true);

    state.handleModelSettingsEscape();
    assert.equal(state.showModelSettingsModal, false);
});

test('Templates separate immediate preferences, remove duplicate Save Settings button, and wire search UI', () => {
    // Global Settings search bar & empty state
    assert.match(settingsTemplate, /id="global-settings-search"/);
    assert.match(settingsTemplate, /applyGlobalSettingsSearch\(\)/);
    assert.match(settingsTemplate, /clearGlobalSettingsSearch\(\)/);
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

    // Model Settings modal search bar, per-tab count badges, and empty state
    assert.match(modelSettingsModalTemplate, /id="ms-settings-search"/);
    assert.match(modelSettingsModalTemplate, /applyModelSettingsSearch\(\)/);
    assert.match(modelSettingsModalTemplate, /clearModelSettingsSearch\(\)/);
    assert.match(modelSettingsModalTemplate, /modelSettingsSearchCounts\.essentials/);
    assert.match(modelSettingsModalTemplate, /modelSettingsSearchCounts\.performance/);
    assert.match(modelSettingsModalTemplate, /modelSettingsSearchCounts\.experimental/);
    assert.match(modelSettingsModalTemplate, /modelSettingsSearchCounts\.presets/);
    assert.match(modelSettingsModalTemplate, /modal\.model_settings\.search\.empty_title/);
});
