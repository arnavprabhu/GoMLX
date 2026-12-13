// SPDX-License-Identifier: Apache-2.0
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const LOGIN_HTML = path.join(__dirname, '../omlx_web/templates/login.html');
const EN_JSON = path.join(__dirname, '../omlx_web/i18n/en.json');
const EN_STRINGS = JSON.parse(fs.readFileSync(EN_JSON, 'utf8'));

function extractLoginScript() {
    const html = fs.readFileSync(LOGIN_HTML, 'utf8');
    const marker = html.indexOf('function loginForm(');
    assert.ok(marker > 0, 'Could not locate loginForm in login.html');
    const start = html.lastIndexOf('<script>', marker);
    const end = html.indexOf('</script>', marker);
    assert.ok(start > 0 && end > start, 'Could not locate loginForm script block');
    const script = html.slice(start + '<script>'.length, end);
    assert.equal(script.includes('{{'), false, 'Unstripped Jinja expression in login script');
    return script;
}

const LOGIN_SCRIPT = extractLoginScript();

function createLoginHarness(fetchImpl = null) {
    const focusedIds = [];
    const documentObj = {
        getElementById(id) {
            return { focus() { focusedIds.push(id); } };
        },
    };
    const windowObj = {
        t: (key) => EN_STRINGS[key] || key,
        location: { href: '' },
    };
    const context = {
        console: { log() {}, warn() {}, error() {} },
        window: windowObj,
        document: documentObj,
        crypto: globalThis.crypto,
        fetch: fetchImpl || (async () => { throw new Error('unexpected fetch'); }),
    };
    vm.createContext(context);
    vm.runInContext(LOGIN_SCRIPT, context);
    const app = context.loginForm(false);
    app.$nextTick = (cb) => cb();
    return { app, focusedIds, windowObj };
}

test('setup validation focuses the offending field and sets errorField', async () => {
    const { app, focusedIds } = createLoginHarness();

    app.apiKey = 'abc';
    await app.setup();
    assert.equal(app.error, EN_STRINGS['login.error.min_length']);
    assert.equal(app.errorField, 'setup_api_key');
    assert.deepEqual(focusedIds, ['setup_api_key']);

    app.apiKey = 'ab cd';
    app.apiKeyConfirm = 'ab cd';
    await app.setup();
    assert.equal(app.error, EN_STRINGS['login.error.no_whitespace']);
    assert.equal(app.errorField, 'setup_api_key');
    assert.deepEqual(focusedIds, ['setup_api_key', 'setup_api_key']);

    app.apiKey = 'abcd';
    app.apiKeyConfirm = 'abce';
    await app.setup();
    assert.equal(app.error, EN_STRINGS['login.error.mismatch']);
    assert.equal(app.errorField, 'setup_api_key_confirm');
    assert.deepEqual(focusedIds, ['setup_api_key', 'setup_api_key', 'setup_api_key_confirm']);
});

test('setup server rejection focuses the primary field after the request', async () => {
    const { app, focusedIds } = createLoginHarness(async () => ({
        ok: false,
        json: async () => ({ detail: 'key rejected' }),
    }));
    app.apiKey = 'abcd';
    app.apiKeyConfirm = 'abcd';
    await app.setup();
    assert.equal(app.error, 'key rejected');
    assert.equal(app.errorField, 'setup_api_key');
    assert.equal(app.loading, false);
    assert.deepEqual(focusedIds, ['setup_api_key']);
});

test('login rejection focuses the api key field after the request', async () => {
    const { app, focusedIds } = createLoginHarness(async () => ({
        ok: false,
        json: async () => ({ detail: 'invalid key' }),
    }));
    app.apiKey = 'wrong';
    await app.login();
    assert.equal(app.error, 'invalid key');
    assert.equal(app.errorField, 'api_key');
    assert.equal(app.loading, false);
    assert.deepEqual(focusedIds, ['api_key']);
});

test('successful setup redirects without moving focus', async () => {
    const { app, focusedIds, windowObj } = createLoginHarness(async () => ({
        ok: true,
        json: async () => ({ success: true }),
    }));
    app.apiKey = 'abcd';
    app.apiKeyConfirm = 'abcd';
    await app.setup();
    assert.equal(windowObj.location.href, '/admin/dashboard');
    assert.equal(app.error, '');
    assert.deepEqual(focusedIds, []);
});

test('generateRandomKey fills both fields and clears a previous error', () => {
    const { app } = createLoginHarness();
    app.error = 'stale';
    app.errorField = 'setup_api_key';
    app.generateRandomKey();
    assert.match(app.apiKey, /^omlx-[a-z0-9]{16}$/);
    assert.equal(app.apiKeyConfirm, app.apiKey);
    assert.equal(app.showSetupKey, true);
    assert.equal(app.error, '');
    assert.equal(app.errorField, '');
});
