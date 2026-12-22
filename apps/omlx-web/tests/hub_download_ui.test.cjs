// SPDX-License-Identifier: Apache-2.0
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.join(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8');

function createHarness(fetchImpl) {
    const redirected = [];
    const context = {
        localStorage: { getItem: () => null, setItem: () => {} },
        window: {
            t: (key) => key === 'js.success.download_started' ? 'Started {repo_id}' : key,
            location: {
                set href(val) { redirected.push(val); },
                get href() { return redirected[redirected.length - 1] || '/'; },
            },
        },
        console: { ...console, error: () => {} },
        URL,
        AbortController,
        setTimeout: (fn, ms) => (ms >= 5000 ? 0 : setTimeout(fn, ms)),
        clearTimeout,
        fetch: fetchImpl,
        alert: (message) => { throw new Error(message); },
    };
    const app = vm.runInNewContext(source + '\n dashboard;', context)();
    return { app, redirected };
}

test('submitHFDownload delegates to _submitHubDownload on success', async () => {
    const calls = [];
    const { app } = createHarness(async (url, opts) => {
        calls.push({ url, opts });
        return { ok: true, status: 200, json: async () => ({ task_id: 'hf-1' }) };
    });
    let refreshed = false;
    let loadedKind = null;
    let detailClosed = false;
    app._loadHubTasks = async (kind) => { loadedKind = kind; };
    app.startHFRefresh = () => { refreshed = true; };
    app.closeModelDetail = () => { detailClosed = true; };
    app.hfModelDetail = { repo_id: 'mlx-community/Llama-3-8B-4bit' };
    app.hfRepoId = 'mlx-community/Llama-3-8B-4bit';
    app.hfToken = ' hf_secret ';
    app.hfUpdates = { 'mlx-community/llama-3-8b-4bit': { available: true }, 'other/repo': { available: true } };

    await app.submitHFDownload(['config.json']);

    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, '/admin/api/hf/download');
    assert.deepEqual(JSON.parse(calls[0].opts.body), {
        repo_id: 'mlx-community/Llama-3-8B-4bit',
        hf_token: 'hf_secret',
        files: ['config.json'],
    });
    assert.equal(app.hfDownloading, false);
    assert.equal(app.hfError, '');
    assert.equal(app.hfSuccess, 'Started mlx-community/Llama-3-8B-4bit');
    assert.equal(app.hfRepoId, '');
    assert.deepEqual(JSON.parse(JSON.stringify(app.hfUpdates)), { 'other/repo': { available: true } });
    assert.equal(detailClosed, true);
    assert.equal(loadedKind, 'hf');
    assert.equal(refreshed, true);
});

test('startMSDownload delegates to _submitHubDownload on success', async () => {
    const calls = [];
    const { app } = createHarness(async (url, opts) => {
        calls.push({ url, opts });
        return { ok: true, status: 200, json: async () => ({ task_id: 'ms-1' }) };
    });
    let refreshed = false;
    let loadedKind = null;
    app._loadHubTasks = async (kind) => { loadedKind = kind; };
    app.startMSRefresh = () => { refreshed = true; };
    app.msRepoId = 'Qwen2.5-7B';
    app.msToken = 'ms_tok';

    await app.startMSDownload();

    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, '/admin/api/ms/download');
    assert.deepEqual(JSON.parse(calls[0].opts.body), {
        model_id: 'mlx-community/Qwen2.5-7B',
        ms_token: 'ms_tok',
    });
    assert.equal(app.msDownloading, false);
    assert.equal(app.msError, '');
    assert.equal(app.msSuccess, 'Started mlx-community/Qwen2.5-7B');
    assert.equal(app.msRepoId, '');
    assert.equal(loadedKind, 'ms');
    assert.equal(refreshed, true);
});

test('_submitHubDownload redirects to /admin on 401', async () => {
    const { app, redirected } = createHarness(async () => ({
        ok: false,
        status: 401,
        json: async () => ({ detail: 'Unauthorized' }),
    }));
    app.msRepoId = 'Qwen/Qwen2.5-7B';
    await app.startMSDownload();
    assert.deepEqual(redirected, ['/admin']);
    assert.equal(app.msDownloading, false);
});

test('_submitHubDownload handles HTTP error detail and AbortError timeout', async () => {
    const { app: errApp } = createHarness(async () => ({
        ok: false,
        status: 400,
        json: async () => ({ detail: 'Repo not found' }),
    }));
    errApp.hfModelDetail = { repo_id: 'bad/repo' };
    await errApp.submitHFDownload();
    assert.equal(errApp.hfError, 'Repo not found');
    assert.equal(errApp.hfDownloading, false);

    const { app: timeoutApp } = createHarness(async () => {
        const e = new Error('aborted');
        e.name = 'AbortError';
        throw e;
    });
    timeoutApp.msRepoId = 'slow/repo';
    await timeoutApp.startMSDownload();
    assert.equal(timeoutApp.msError, 'js.error.ms_timeout');
    assert.equal(timeoutApp.msDownloading, false);
});

test('pause and resume helpers call HF and MS pause/resume endpoints', async () => {
    const calls = [];
    const { app } = createHarness(async (url, opts) => {
        calls.push({ url, opts });
        return { ok: true, status: 200, json: async () => ({ success: true, tasks: [] }) };
    });
    let hfRefreshed = false;
    let msRefreshed = false;
    app._loadHubTasks = async () => {};
    app.startHFRefresh = () => { hfRefreshed = true; };
    app.startMSRefresh = () => { msRefreshed = true; };
    app.hfToken = 'hf_tok';
    app.msToken = 'ms_tok';

    await app.pauseHFDownload('hf-1');
    await app.resumeHFDownload('hf-1');
    await app.pauseMSDownload('ms-1');
    await app.resumeMSDownload('ms-1');

    assert.deepEqual(
        calls.map(c => [c.opts.method, c.url]),
        [
            ['POST', '/admin/api/hf/pause/hf-1'],
            ['POST', '/admin/api/hf/resume/hf-1'],
            ['POST', '/admin/api/ms/pause/ms-1'],
            ['POST', '/admin/api/ms/resume/ms-1'],
        ],
    );
    assert.deepEqual(JSON.parse(calls[1].opts.body), { hf_token: 'hf_tok' });
    assert.deepEqual(JSON.parse(calls[3].opts.body), { ms_token: 'ms_tok' });
    assert.equal(hfRefreshed, true);
    assert.equal(msRefreshed, true);
});

test('_models.html wires paused badge, frozen progress bar, and pause/resume controls for HF and MS', () => {
    const modelsHtml = fs.readFileSync(
        path.join(root, 'omlx_web/templates/dashboard/_models.html'),
        'utf8',
    );
    assert.match(modelsHtml, /bg-amber-50 text-amber-700 border border-amber-200.*task\.status === 'paused'/);
    assert.match(modelsHtml, /task\.status === 'downloading' \|\| task\.status === 'paused'/);
    assert.match(modelsHtml, /'pauseHFDownload', 'resumeHFDownload', 'cancelHFDownload'/);
    assert.match(modelsHtml, /'pauseMSDownload', 'resumeMSDownload', 'cancelMSDownload'/);
});
