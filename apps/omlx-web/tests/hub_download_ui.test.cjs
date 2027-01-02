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

function createParityHarness(fetchImpl = async () => ({ ok: true, status: 200, json: async () => ({}) })) {
    const storage = new Map();
    let nextTimerId = 1;
    const timeouts = new Map();
    const intervals = new Map();
    const context = {
        localStorage: {
            getItem: (k) => (storage.has(k) ? storage.get(k) : null),
            setItem: (k, v) => { storage.set(k, String(v)); },
        },
        window: {
            t: (key) => key,
            location: { href: '/admin/dashboard' },
        },
        console: { ...console, error: () => {} },
        URL,
        URLSearchParams,
        AbortController,
        setTimeout: (fn, ms) => {
            const id = nextTimerId++;
            timeouts.set(id, { fn, ms });
            return id;
        },
        clearTimeout: (id) => { timeouts.delete(id); },
        setInterval: (fn, ms) => {
            const id = nextTimerId++;
            intervals.set(id, { fn, ms });
            return id;
        },
        clearInterval: (id) => { intervals.delete(id); },
        fetch: fetchImpl,
        alert: (message) => { throw new Error(message); },
    };
    const app = vm.runInNewContext(source + '\n dashboard;', context)();
    return { app, storage, timeouts, intervals };
}

test('HF and MS refresh timers share 500ms start/restart/stop lifecycle', () => {
    const { app, intervals } = createParityHarness();
    let hfLoads = 0;
    let msLoads = 0;
    app.loadHFTasks = () => { hfLoads += 1; };
    app.loadMSTasks = () => { msLoads += 1; };

    app.startHFRefresh();
    const firstHfId = app._hfRefreshTimer;
    assert.equal(intervals.get(firstHfId).ms, 500);
    intervals.get(firstHfId).fn();
    assert.equal(hfLoads, 1);

    app.startHFRefresh();
    assert.equal(intervals.has(firstHfId), false);
    assert.notEqual(app._hfRefreshTimer, firstHfId);
    app.stopHFRefresh();
    assert.equal(app._hfRefreshTimer, null);
    assert.equal(intervals.size, 0);

    app.startMSRefresh();
    const firstMsId = app._msRefreshTimer;
    assert.equal(intervals.get(firstMsId).ms, 500);
    intervals.get(firstMsId).fn();
    assert.equal(msLoads, 1);

    app.stopMSRefresh();
    assert.equal(app._msRefreshTimer, null);
    assert.equal(intervals.size, 0);
});

test('_resetHubBrowseFilter resets state, reloads recommended, and re-searches only when query is non-blank', () => {
    for (const [kind, loadFn, searchFn] of [
        ['hf', 'loadRecommendedModels', 'searchHFModels'],
        ['ms', 'loadMsRecommendedModels', 'searchMSModels'],
    ]) {
        const { app } = createParityHarness();
        let loads = 0;
        let searches = 0;
        app[loadFn] = () => { loads += 1; };
        app[searchFn] = () => { searches += 1; };

        app[`${kind}Recommended`] = { trending: [{ repo_id: 'a/b' }], popular: [{ repo_id: 'c/d' }] };
        app[`${kind}RecommendedLoaded`] = true;
        app[`${kind}SearchResults`] = [{ repo_id: 'e/f' }];
        app[`${kind}SearchLoaded`] = true;
        app[`${kind}SearchQuery`] = '   ';

        app._resetHubBrowseFilter(kind);
        assert.deepEqual(JSON.parse(JSON.stringify(app[`${kind}Recommended`])), { trending: [], popular: [] });
        assert.equal(app[`${kind}RecommendedLoaded`], false);
        assert.deepEqual(JSON.parse(JSON.stringify(app[`${kind}SearchResults`])), []);
        assert.equal(app[`${kind}SearchLoaded`], false);
        assert.equal(loads, 1);
        assert.equal(searches, 0);

        app[`${kind}SearchQuery`] = 'qwen';
        app._resetHubBrowseFilter(kind);
        assert.equal(loads, 2);
        assert.equal(searches, 1);
    }
});

test('loadRecommendedModels and loadMsRecommendedModels share loader lifecycle with hub-specific hooks', async () => {
    const urls = [];
    const { app } = createParityHarness(async (url) => {
        urls.push(url);
        if (url.startsWith('/admin/api/hf/recommended')) {
            return {
                ok: true,
                status: 200,
                json: async () => ({
                    hf_token_invalid: true,
                    trending: [{ repo_id: 'a/t1' }, { repo_id: 'a/t2' }],
                    popular: [{ repo_id: 'a/p1' }],
                }),
            };
        }
        return {
            ok: true,
            status: 200,
            json: async () => ({
                trending: [{ repo_id: 'ms/t1' }],
                popular: [{ repo_id: 'ms/p1' }],
            }),
        };
    });

    app.hfModelFormat = 'gguf';
    app.hfPage.trending = 3;
    app.hfPage.popular = 2;
    app.hfTableSort = 'likes';
    app.hfTableSortDir = 'desc';
    await app.loadRecommendedModels();

    assert.equal(urls[0], '/admin/api/hf/recommended?model_format=gguf');
    assert.equal(app.hfRecommendedLoading, false);
    assert.equal(app.hfRecommendedLoaded, true);
    assert.equal(app.hfTokenInvalid, true);
    assert.equal(app.hfRecommended.trending[0].rank, 1);
    assert.equal(app.hfRecommended.trending[1].rank, 2);
    assert.equal(app.hfRecommended.popular[0].rank, 1);
    assert.equal(app.hfPage.trending, 1);
    assert.equal(app.hfPage.popular, 1);
    assert.equal(app.hfTableSort, 'rank');
    assert.equal(app.hfTableSortDir, 'asc');

    app.msMlxOnly = false;
    app.msPage.trending = 4;
    app.msPage.popular = 3;
    await app.loadMsRecommendedModels();

    assert.equal(urls[1], '/admin/api/ms/recommended?mlx_only=false');
    assert.equal(app.msRecommendedLoading, false);
    assert.equal(app.msRecommendedLoaded, true);
    assert.equal(app.msRecommended.trending[0].repo_id, 'ms/t1');
    assert.equal(app.msPage.trending, 1);
    assert.equal(app.msPage.popular, 1);
});

test('HF and MS pagination helpers share slicing and max-page caps while HF preserves sorting', () => {
    const { app } = createParityHarness();
    const makeItems = (n) => Array.from({ length: n }, (_, i) => ({
        repo_id: `org/m-${String(i).padStart(3, '0')}`,
        downloads: i,
        rank: n - i,
    }));

    app.hfPageSize = 10;
    app.hfTableSort = 'downloads';
    app.hfTableSortDir = 'desc';
    app.hfRecommended = { trending: makeItems(60), popular: makeItems(25) };
    app.hfSearchResults = makeItems(120);

    assert.equal(app.getTotalPages('trending'), 5);
    assert.equal(app.getTotalPages('popular'), 3);
    assert.equal(app.getTotalPages('search'), 10);
    app.setPage('trending', 2);
    assert.equal(app.hfPage.trending, 2);
    const hfPage2 = app.getPagedModels('trending');
    assert.equal(hfPage2.length, 10);
    assert.equal(hfPage2[0].downloads, 49);

    app.msPageSize = 10;
    app.msRecommended = { trending: makeItems(60), popular: makeItems(25) };
    app.msSearchResults = makeItems(120);

    assert.equal(app.getMsTotalPages('trending'), 5);
    assert.equal(app.getMsTotalPages('popular'), 3);
    assert.equal(app.getMsTotalPages('search'), 10);
    app.setMsPage('trending', 2);
    assert.equal(app.msPage.trending, 2);
    const msPage2 = app.getMsPagedModels('trending');
    assert.equal(msPage2.length, 10);
    assert.equal(msPage2[0].downloads, 10);
});

test('HF and MS search, debounce, and history share identical parity behavior', async () => {
    for (const cfg of [
        {
            kind: 'hf',
            debounceFn: 'debounceSearch',
            immediateFn: 'immediateSearch',
            searchFn: 'searchHFModels',
            selectFn: 'selectSearchHistory',
            closeFn: 'closeSearchHistory',
        },
        {
            kind: 'ms',
            debounceFn: 'msDebounceSearch',
            immediateFn: 'mImmediateSearch',
            searchFn: 'searchMSModels',
            selectFn: 'selectMsSearchHistory',
            closeFn: 'closeMsSearchHistory',
        },
    ]) {
        let shouldFail = false;
        const requestedUrls = [];
        const { app, storage, timeouts } = createParityHarness(async (url) => {
            requestedUrls.push(url);
            if (shouldFail) {
                return { ok: false, status: 500, json: async () => ({ detail: 'boom' }) };
            }
            return { ok: true, status: 200, json: async () => ({ models: [{ repo_id: 'org/model' }] }) };
        });

        // 1. Blank input skips scheduling debounce timer
        app[`${cfg.kind}SearchQuery`] = '   ';
        app[cfg.debounceFn]();
        assert.equal(timeouts.size, 0);

        // 2. Non-blank debounce schedules 500ms timer; immediate search clears it and closes history
        app[`${cfg.kind}SearchQuery`] = 'qwen';
        app[`${cfg.kind}SearchHistoryOpen`] = true;
        app[cfg.debounceFn]();
        const pendingId = app[`${cfg.kind}SearchDebounceTimer`];
        assert.equal(timeouts.get(pendingId).ms, 500);

        shouldFail = true;
        app[cfg.immediateFn]();
        assert.equal(timeouts.has(pendingId), false);
        assert.equal(app[`${cfg.kind}SearchHistoryOpen`], false);
        // Wait for failed search microtasks: history must NOT be recorded on failed search
        await new Promise((r) => setImmediate(r));
        assert.deepEqual(JSON.parse(JSON.stringify(app[`${cfg.kind}SearchHistory`])), []);

        // 3. Debounced search records history after successful response
        shouldFail = false;
        app[cfg.debounceFn]();
        const debouncedId = app[`${cfg.kind}SearchDebounceTimer`];
        await timeouts.get(debouncedId).fn();
        assert.deepEqual(JSON.parse(JSON.stringify(app[`${cfg.kind}SearchHistory`])), ['qwen']);

        // 4. Shared 5-item history cap persisted to localStorage
        for (const q of ['llama', 'gemma', 'deepseek', 'mistral', 'phi']) {
            app[`${cfg.kind}SearchQuery`] = q;
            await app[cfg.searchFn]();
        }
        assert.deepEqual(
            JSON.parse(JSON.stringify(app[`${cfg.kind}SearchHistory`])),
            ['phi', 'mistral', 'deepseek', 'gemma', 'llama'],
        );
        assert.deepEqual(
            JSON.parse(storage.get(`${cfg.kind}SearchHistory`)),
            ['phi', 'mistral', 'deepseek', 'gemma', 'llama'],
        );

        // 5. Shared 150ms blur close delay
        app[`${cfg.kind}SearchHistoryOpen`] = true;
        const beforeCloseCount = timeouts.size;
        app[cfg.closeFn]();
        assert.equal(timeouts.size, beforeCloseCount + 1);
        const closeEntry = [...timeouts.values()].pop();
        assert.equal(closeEntry.ms, 150);
        closeEntry.fn();
        assert.equal(app[`${cfg.kind}SearchHistoryOpen`], false);

        // 6. Selecting from history updates query, clears pending debounce, and triggers search
        app[`${cfg.kind}SearchQuery`] = 'draft';
        app[cfg.debounceFn]();
        const staleId = app[`${cfg.kind}SearchDebounceTimer`];
        const prevCount = requestedUrls.length;
        app[cfg.selectFn]('llama');
        assert.equal(timeouts.has(staleId), false);
        assert.equal(app[`${cfg.kind}SearchQuery`], 'llama');
        await new Promise((r) => setImmediate(r));
        assert.equal(requestedUrls.length, prevCount + 1);
    }
});

test('openModelDetail and openMsModelDetail share loader flow with hub-specific params and hooks', async () => {
    const calls = [];
    const { app } = createParityHarness(async (url, opts) => {
        calls.push({ url, opts });
        return {
            ok: true,
            status: 200,
            json: async () => ({ repo_id: 'org/demo', files: [{ name: 'config.json', required: true }] }),
        };
    });

    let resetCalled = 0;
    app.resetHfSelection = () => { resetCalled += 1; };
    app.hfToken = ' hf_abc ';
    await app.openModelDetail('org/demo', 'files');
    assert.equal(calls[0].url, '/admin/api/hf/model-info?repo_id=org%2Fdemo');
    assert.equal(calls[0].opts.headers['x-hf-token'], 'hf_abc');
    assert.equal(app.hfDetailTab, 'files');
    assert.equal(app.hfModelDetail.repo_id, 'org/demo');
    assert.equal(app.hfModelDetailLoading, false);
    assert.equal(resetCalled, 1);

    await app.openMsModelDetail('org/ms-demo');
    assert.equal(calls[1].url, '/admin/api/ms/model-info?model_id=org%2Fms-demo');
    assert.equal(calls[1].opts.headers, undefined);
    assert.equal(app.msModelDetail.repo_id, 'org/demo');
    assert.equal(app.msModelDetailLoading, false);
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

test('HF capability chips toggle state, debounce search, send capabilities param, and reset on clearHFSearchFilters', async () => {
    const calls = [];
    const { app, timeouts } = createParityHarness(async (url) => {
        calls.push(url);
        return { ok: true, status: 200, json: async () => ({ models: [], total: 0 }) };
    });
    app.syncTableSortToDropdown = () => {};
    app.hfSearchQuery = 'qwen';

    assert.equal(app.hfSearchFiltersActive, false);
    app.toggleHFSearchCapability('vision');
    assert.deepEqual(Array.from(app.hfSearchCapabilities), ['vision']);
    assert.equal(app.hfSearchFiltersActive, true);
    assert.equal(timeouts.size, 1);

    app.toggleHFSearchCapability('tools');
    assert.deepEqual(Array.from(app.hfSearchCapabilities), ['vision', 'tools']);

    await app.searchHFModels();
    assert.equal(calls.length, 1);
    const parsedUrl = new URL(calls[0], 'http://localhost');
    assert.equal(parsedUrl.pathname, '/admin/api/hf/search');
    assert.equal(parsedUrl.searchParams.get('capabilities'), 'vision,tools');

    app.hfSearchMaxSize = '4';
    app.clearHFSearchFilters();
    assert.deepEqual(Array.from(app.hfSearchCapabilities), []);
    assert.equal(app.hfSearchMaxSize, '');
    assert.equal(app.hfSearchFiltersActive, false);
});

test('MS capability chips toggle state, send capabilities param, and reset on clearMSSearchFilters', async () => {
    const calls = [];
    const { app, timeouts } = createParityHarness(async (url) => {
        calls.push(url);
        return { ok: true, status: 200, json: async () => ({ models: [], total: 0 }) };
    });
    app.msSearchQuery = 'qwen';

    app.toggleMSSearchCapability('reasoning');
    assert.deepEqual(Array.from(app.msSearchCapabilities), ['reasoning']);
    assert.equal(timeouts.size, 1);

    await app.searchMSModels();
    assert.equal(calls.length, 1);
    const parsedUrl = new URL(calls[0], 'http://localhost');
    assert.equal(parsedUrl.pathname, '/admin/api/ms/search');
    assert.equal(parsedUrl.searchParams.get('capabilities'), 'reasoning');

    app.clearMSSearchFilters();
    assert.deepEqual(Array.from(app.msSearchCapabilities), []);
});

test('_models.html wires inline capability filter chips and result badges for HF and MS', () => {
    const modelsHtml = fs.readFileSync(
        path.join(root, 'omlx_web/templates/dashboard/_models.html'),
        'utf8',
    );
    assert.match(modelsHtml, /toggleHFSearchCapability\(/);
    assert.match(modelsHtml, /toggleMSSearchCapability\(/);
    assert.match(modelsHtml, /capabilityBadgeClass\(cap\)/);
    assert.match(modelsHtml, /capabilityLabel\(cap\)/);
    assert.match(modelsHtml, /x-show="hfSearchFiltersActive"/);
});
