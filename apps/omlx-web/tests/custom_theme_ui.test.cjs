// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/custom_theme_ui.test.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const theme = require(path.join(WEB, 'static/js/custom_theme.js'));
const themeCss = fs.readFileSync(path.join(WEB, 'static/css/theme.css'), 'utf8');

function declared(selector) {
    const start = themeCss.indexOf(`${selector} {`);
    const block = themeCss.slice(start, themeCss.indexOf('}', start));
    return new Set([...block.matchAll(/--([a-z-]+):/g)].map(m => m[1]));
}

test('every editable token is a theme.css token in both themes', () => {
    const light = declared(':root');
    const dark = declared('[data-theme="dark"]');
    for (const token of theme.TOKENS) assert.ok(light.has(token) && dark.has(token), token);
});

test('only known tokens with opaque colors reach the stylesheet', () => {
    const clean = theme.sanitize({
        light: {'bg-primary': 'FFF', 'not-a-token': '#000000', 'text-primary': 'oops'},
        dark: {'link-color': '#ef44441a'},
    });
    assert.deepEqual(JSON.parse(JSON.stringify(clean)), {light: {'bg-primary': '#ffffff'}, dark: {}});
    const css = theme.css(clean);
    assert.match(css, /:root\[data-theme="light"\] \{\n {4}--bg-primary: #ffffff;/);
    assert.doesNotMatch(css, /dark/);
});

test('muted leaves text-neutral-400 on the tertiary channel', () => {
    assert.doesNotMatch(theme.css({light: {'text-muted': '#94a3b9'}, dark: {}}), /--text-scale-400/);
    assert.match(theme.css({light: {'text-tertiary': '#555555'}, dark: {}}), /--text-scale-400: 85 85 85;/);
});

// The stock tokens as opaque hex, flattened onto the page like the editor does.
function stockColors(mode) {
    const palette = Object.fromEntries([...themeCss.matchAll(/--(palette-[\w-]+):\s*([\d ]+);/g)]
        .map(m => [m[1], m[2].trim().split(/\s+/).map(Number)]));
    const block = selector => {
        const start = themeCss.indexOf(`${selector} {`);
        return Object.fromEntries([...themeCss.slice(start, themeCss.indexOf('\n}', start)).matchAll(/--([\w-]+):\s*([^;]+);/g)]
            .map(m => [m[1], m[2].trim()]));
    };
    const values = { ...block(':root'), ...(mode === 'dark' ? block('[data-theme="dark"]') : {}) };
    const css = token => {
        const m = /^rgb\(var\(--(palette-[\w-]+)\)(?:\s*\/\s*([\d.]+))?\)$/.exec(values[token]);
        return `rgba(${palette[m[1]].join(', ')}, ${m[2] ?? 1})`;
    };
    const colors = Object.fromEntries(theme.TOKENS.map(token => [token, theme.flatten(css(token), '#000000')]));
    for (const token of theme.DERIVED) colors[token] = theme.flatten(css(token), colors['bg-primary']);
    return colors;
}

test('the stock theme meets every contrast floor', () => {
    for (const mode of theme.MODES) {
        assert.deepEqual(theme.contrastChecks(stockColors(mode)).filter(check => !check.ok), [], mode);
    }
});

test('contrast checks flag every pair below its floor', () => {
    const colors = {
        ...stockColors('light'),
        'link-color': '#777777',
        'border-control': '#cccccc',
        'focus-ring-color': '#bbbbbb',
    };
    const failed = theme.contrastChecks(colors).filter(check => !check.ok);
    assert.deepEqual(failed.map(check => [check.foreground, check.floor]), [
        ...Array(3).fill(['link-color', 4.5]),
        ...Array(3).fill(['border-control', 3]),
        ...Array(3).fill(['focus-ring-color', 3]),
    ]);
});

// Checks a generated dark palette the way the editor does: an unchanged status
// keeps its stock badge, a changed one gets the tints it paints.
function passes(colors) {
    const stock = stockColors('dark');
    const all = {...colors};
    for (const status of theme.STATUS) {
        const badge = colors[status] === stock[status]
            ? {soft: theme.flatten(stock[`${status}-soft`], colors['bg-primary']), text: stock[`${status}-text`]}
            : theme.badgeColors('dark', colors[status], colors['bg-primary']);
        all[`${status}-soft`] = badge.soft;
        all[`${status}-text`] = badge.text;
    }
    return theme.contrastChecks(all).every(check => check.ok);
}

test('the stock light palette generates an Apply-able dark close to stock dark', () => {
    const light = stockColors('light');
    const dark = stockColors('dark');
    const generated = theme.darkFromLight(light);
    assert.deepEqual(Object.keys(generated), theme.TOKENS);
    for (const token of theme.TOKENS) {
        assert.equal(theme.normalizeHex(generated[token]), generated[token], token);
        const [a, b] = [generated[token], dark[token]].map(hex => {
            const [L, C, h] = theme.oklch(hex);
            return [L, C * Math.cos(h), C * Math.sin(h)];
        });
        assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 0.07, `${token}: ${generated[token]} vs ${dark[token]}`);
    }
    assert.ok(passes(generated));
});

test('a low-contrast generated foreground is nudged until it passes', () => {
    const light = {
        ...stockColors('light'),
        'bg-primary': '#bbbbbb', 'bg-secondary': '#b5b5b5', 'bg-tertiary': '#afafaf',
        'text-secondary': '#666666', 'link-color': '#3366aa',
    };
    assert.ok(passes(theme.darkFromLight(light)));
});

test('loading partial JSON keeps the other draft colors', () => {
    const source = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
    const state = vm.runInNewContext(source + '\n dashboard;', {
        localStorage: {getItem: () => null},
        THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
        window: {t: key => key, OmlxCustomTheme: theme}, navigator: {language: 'en'}, document: {},
    })();
    const stock = color => Object.fromEntries(theme.TOKENS.map(token => [token, color]));
    state.customThemeDefaults = {light: stock('#eeeeee'), dark: stock('#111111')};
    state.fillCustomThemeDraft();
    state.customThemeDraft.light['bg-primary'] = '#fafafa';
    state.customThemeDraft.dark['link-color'] = '#88aaff';
    state.customThemeJson = JSON.stringify({light: {'text-primary': '#222222'}});
    state.importCustomThemeJson();
    assert.equal(state.customThemeDraft.light['text-primary'], '#222222');
    assert.equal(state.customThemeDraft.light['bg-primary'], '#fafafa');
    assert.equal(state.customThemeDraft.dark['link-color'], '#88aaff');
    assert.equal(state.customThemeDraft.dark['text-primary'], '#111111');
});

test('custom dark themes mix fg-800 and fg-900 toward white for AA contrast', () => {
    const dark = stockColors('dark');
    const customCss = theme.css({
        light: {danger: '#ef4444'},
        dark: {danger: '#ef4444', info: '#3b82f6', success: '#22c55e', warning: '#f59e0b'},
    });
    assert.match(customCss, /:root\[data-theme="light"\][\s\S]*--danger-fg-800: color-mix\(in srgb, var\(--danger-text\), black 18%\);/);
    assert.match(customCss, /:root\[data-theme="light"\][\s\S]*--danger-fg-900: color-mix\(in srgb, var\(--danger-text\), black 30%\);/);
    assert.match(customCss, /:root\[data-theme="dark"\][\s\S]*--danger-fg-800: color-mix\(in srgb, var\(--danger-text\), white 18%\);/);
    assert.match(customCss, /:root\[data-theme="dark"\][\s\S]*--danger-fg-900: color-mix\(in srgb, var\(--danger-text\), white 30%\);/);
    assert.doesNotMatch(customCss, /:root\[data-theme="dark"\][\s\S]*--danger-fg-(?:800|900): color-mix\([^;]*#000/);

    const mix = (hex, pct, target) => {
        const channels = [0, 2, 4].map(i => parseInt(hex.slice(1 + i, 3 + i), 16));
        const rgb = channels.map((c, i) => Math.round(c * (1 - pct) + target[i] * pct));
        return '#' + rgb.map(n => n.toString(16).padStart(2, '0')).join('');
    };
    for (const status of theme.STATUS) {
        const badge = theme.badgeColors('dark', dark[status], dark['bg-primary']);
        for (const pct of [0.18, 0.3]) {
            const stepped = mix(badge.text, pct, [255, 255, 255]);
            const ratio = theme.contrast(stepped, badge.soft);
            assert.ok(ratio >= 4.5, `${status} dark fg step (${pct}) on soft = ${ratio.toFixed(2)}:1`);
        }
    }
});

test('custom light themes keep warning-fg-400 and success-fg-500 above 3:1 on surfaces', () => {
    const light = stockColors('light');
    const dark = stockColors('dark');
    const customCss = theme.css({
        light: {success: '#22c55e', warning: '#f59e0b'},
        dark: {success: '#22c55e', warning: '#f59e0b'},
    });
    assert.match(customCss, /:root\[data-theme="light"\][\s\S]*--warning-fg-400: var\(--warning-text\);/);
    assert.match(customCss, /:root\[data-theme="light"\][\s\S]*--success-fg-500: var\(--success-text\);/);
    assert.match(
        customCss,
        /:root\[data-theme="light"\][\s\S]*--success-fg-400: color-mix\(in srgb, var\(--success-text\), #22c55e 70%\);/,
    );
    assert.match(
        customCss,
        /:root\[data-theme="dark"\][\s\S]*--warning-fg-400: color-mix\(in srgb, var\(--warning-text\), #f59e0b 70%\);/,
    );
    assert.match(
        customCss,
        /:root\[data-theme="dark"\][\s\S]*--success-fg-500: color-mix\(in srgb, var\(--success-text\), #22c55e 45%\);/,
    );

    const surfaces = ['bg-primary', 'bg-secondary', 'bg-tertiary'];
    for (const status of ['success', 'warning']) {
        const badge = theme.badgeColors('light', light[status], light['bg-primary']);
        for (const surface of surfaces) {
            const ratio = theme.contrast(badge.text, light[surface]);
            assert.ok(ratio >= 3, `${status} light fg on ${surface} = ${ratio.toFixed(2)}:1`);
        }
    }

    const mix = (hex1, hex2, weight2) => {
        const a = [0, 2, 4].map(i => parseInt(hex1.slice(1 + i, 3 + i), 16));
        const b = [0, 2, 4].map(i => parseInt(hex2.slice(1 + i, 3 + i), 16));
        return '#' + a.map((c, i) => Math.round(c * (1 - weight2) + b[i] * weight2).toString(16).padStart(2, '0')).join('');
    };
    for (const [status, weight] of [['warning', 0.7], ['success', 0.45]]) {
        const badge = theme.badgeColors('dark', dark[status], dark['bg-primary']);
        const fg = mix(badge.text, dark[status], weight);
        for (const surface of surfaces) {
            const ratio = theme.contrast(fg, dark[surface]);
            assert.ok(ratio >= 3, `${status} dark fg (${weight}) on ${surface} = ${ratio.toFixed(2)}:1`);
        }
    }
});
