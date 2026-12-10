// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const root = path.join(__dirname, '..');
const dashboardSource = fs.readFileSync(
    path.join(root, 'omlx_web/static/js/dashboard.js'),
    'utf8',
);
const modelsTemplate = fs.readFileSync(
    path.join(root, 'omlx_web/templates/dashboard/_models.html'),
    'utf8',
);

function makeDashboard(fetchImpl) {
    const context = {
        localStorage: { getItem: () => null, setItem: () => {} },
        window: { t: (key) => key, location: { href: '/admin/dashboard' } },
        console,
        URL,
        URLSearchParams,
        AbortController,
        setTimeout,
        clearTimeout,
        fetch: fetchImpl,
        alert: (message) => { throw new Error(message); },
    };
    return vm.runInNewContext(dashboardSource + '\n dashboard;', context)();
}

test('openModelDetail sends x-hf-token header and marks gated on 403 for any tab', async () => {
    const calls = [];
    const app = makeDashboard(async (url, opts) => {
        calls.push({ url, opts });
        return {
            ok: false,
            status: 403,
            json: async () => ({
                detail: "Repository 'meta-llama/Llama-3.1-8B-Instruct' is gated. Please provide a valid HuggingFace token with access.",
            }),
        };
    });

    app.hfToken = '  hf_test_123  ';
    await app.openModelDetail('meta-llama/Llama-3.1-8B-Instruct', 'card');

    assert.equal(calls.length, 1);
    assert.equal(calls[0].opts.headers['x-hf-token'], 'hf_test_123');
    assert.equal(app.hfDetailTab, 'files');
    assert.equal(app.hfModelDetail.gated, true);
    assert.equal(app.hfModelDetail.repo_id, 'meta-llama/Llama-3.1-8B-Instruct');
    assert.equal(app.hfModelDetail.files.length, 0);
    assert.match(app.hfModelDetail.unavailable, /is gated/);
});

test('retryGatedModelDetail keeps gated state on 403 and saves token only on success', async () => {
    let attempt = 0;
    const savedTokens = [];
    const app = makeDashboard(async (_url, opts) => {
        attempt += 1;
        if (attempt === 1) {
            return {
                ok: false,
                status: 403,
                json: async () => ({ detail: 'Still missing repo approval' }),
            };
        }
        assert.equal(opts.headers['x-hf-token'], 'hf_valid_token');
        return {
            ok: true,
            status: 200,
            json: async () => ({
                repo_id: 'meta-llama/Llama-3.1-8B-Instruct',
                files: [{ name: 'config.json', size: 128, required: true, preselected: true }],
                tags: ['llama'],
                layout: 'safetensors',
                downloads: 100,
                likes: 10,
                download_all_size: 128,
            }),
        };
    });
    app.saveHfToken = async (token) => { savedTokens.push(token); };

    app.hfModelDetail = {
        repo_id: 'meta-llama/Llama-3.1-8B-Instruct',
        files: [],
        gated: true,
        unavailable: 'Initial gated error',
    };
    app.hfToken = 'hf_bad_token';
    app.hfSaveTokenToSettings = true;

    // First retry fails with 403: stays gated, shows new server error, does not save token.
    await app.retryGatedModelDetail();
    assert.equal(app.hfModelDetail.gated, true);
    assert.equal(app.hfModelDetail.unavailable, 'Still missing repo approval');
    assert.deepEqual(savedTokens, []);

    // Second retry succeeds: clears gated state and saves token to Settings.
    app.hfToken = 'hf_valid_token';
    await app.retryGatedModelDetail();
    assert.equal(app.hfModelDetail.gated, undefined);
    assert.equal(app.hfModelDetail.files.length, 1);
    assert.deepEqual(savedTokens, ['hf_valid_token']);
    assert.equal(app.hfSaveTokenToSettings, false);
});

test('retryGatedModelDetail does not save token on 404/unavailable retry', async () => {
    const savedTokens = [];
    const app = makeDashboard(async (_url, opts) => {
        assert.equal(opts.headers['x-hf-token'], 'hf_unverified_token');
        return {
            ok: false,
            status: 404,
            json: async () => ({ detail: 'Repository not found' }),
        };
    });
    app.saveHfToken = async (token) => { savedTokens.push(token); };

    app.hfModelDetail = {
        repo_id: 'meta-llama/Llama-3.1-8B-Instruct',
        files: [],
        gated: true,
        unavailable: 'Initial gated error',
    };
    app.hfToken = 'hf_unverified_token';
    app.hfSaveTokenToSettings = true;

    await app.retryGatedModelDetail();
    assert.equal(app.hfModelDetail.gated, undefined);
    assert.equal(app.hfModelDetail.unavailable, 'Repository not found');
    assert.deepEqual(savedTokens, []);
    assert.equal(app.hfSaveTokenToSettings, true);
});

test('submitHFDownload forwards hf_token in request body', async () => {
    const requests = [];
    const app = makeDashboard(async (url, opts) => {
        requests.push({ url, body: JSON.parse(opts.body) });
        return { ok: true, status: 200, json: async () => ({}) };
    });
    app.loadHFTasks = async () => {};
    app.startHFRefresh = () => {};
    app.hfModelDetail = { repo_id: 'meta-llama/Llama-3.1-8B-Instruct' };
    app.hfToken = '  hf_download_tok  ';

    await app.submitHFDownload(null);

    assert.equal(requests.length, 1);
    assert.equal(requests[0].url, '/admin/api/hf/download');
    assert.deepEqual(requests[0].body, {
        repo_id: 'meta-llama/Llama-3.1-8B-Instruct',
        hf_token: 'hf_download_tok',
        files: null,
    });
});

test('_models.html disables Download All on unavailable/empty files and renders gated prompt and HF token input', () => {
    assert.match(modelsTemplate, /x-model="hfToken"/);
    assert.match(modelsTemplate, /x-show="hfModelDetail\.gated"/);
    assert.match(modelsTemplate, /retryGatedModelDetail\(\)/);
    assert.match(modelsTemplate, /x-model="hfSaveTokenToSettings"/);
    assert.match(
        modelsTemplate,
        /:disabled="hfDownloading \|\| !hfFitsDisk\(hfDownloadAllSize\(\)\) \|\| !!hfModelDetail\.unavailable \|\| !hfModelDetail\.files \|\| !hfModelDetail\.files\.length"/,
    );
});
