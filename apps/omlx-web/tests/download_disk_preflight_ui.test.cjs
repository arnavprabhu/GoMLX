'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const ROOT = path.resolve(__dirname, '..');
const DASHBOARD_JS = fs.readFileSync(
    path.join(ROOT, 'omlx_web/static/js/dashboard.js'),
    'utf8',
);
const MODELS_HTML = execFileSync(
    process.env.PYTHON || 'python3',
    [
        '-c',
        [
            'import jinja2, sys',
            'env = jinja2.Environment(loader=jinja2.FileSystemLoader(sys.argv[1]))',
            'env.globals["t"] = lambda k, **kw: k',
            'sys.stdout.write(env.get_template("dashboard/_models.html").render())',
        ].join('; '),
        path.join(ROOT, 'omlx_web/templates'),
    ],
    { encoding: 'utf8' },
);

function extractMethod(name) {
    const start = DASHBOARD_JS.indexOf(`            ${name}(`);
    assert.notEqual(start, -1, `Method ${name} not found in dashboard.js`);
    let brace = DASHBOARD_JS.indexOf('{', start);
    let depth = 0;
    for (let i = brace; i < DASHBOARD_JS.length; i++) {
        if (DASHBOARD_JS[i] === '{') depth++;
        else if (DASHBOARD_JS[i] === '}') {
            depth--;
            if (depth === 0) {
                return DASHBOARD_JS.slice(start, i + 1);
            }
        }
    }
    throw new Error(`Unclosed method ${name}`);
}

function buildContext(state = {}) {
    const methods = [
        'fitsDisk',
        'hfFitsDisk',
        'msFitsDisk',
        'formatFileSize',
        'formatQueueDiskSummary',
    ].map(extractMethod).join(',\n');
    const ctx = {
        window: {
            t: (key) => ({
                'models.queue.disk_free': '{size} free',
                'models.queue.disk_reserved': '{size} reserved',
            }[key] || ''),
        },
        Math,
    };
    const obj = vm.runInNewContext(`({ ${methods} })`, ctx);
    return Object.assign(obj, state);
}

test('hfFitsDisk and msFitsDisk apply the 5% safety buffer', () => {
    const tenGB = 10 * 1024 ** 3;
    const ctx = buildContext({
        hfModelDetail: { disk_free: tenGB },
        msModelDetail: { disk_free: tenGB },
    });

    // Exact free space fails because 10 GB * 1.05 = 10.5 GB > 10 GB
    assert.equal(ctx.hfFitsDisk(tenGB), false);
    assert.equal(ctx.msFitsDisk(tenGB), false);

    // 9.5 GB * 1.05 = 9.975 GB <= 10 GB
    assert.equal(ctx.hfFitsDisk(Math.floor(9.5 * 1024 ** 3)), true);
    assert.equal(ctx.msFitsDisk(Math.floor(9.5 * 1024 ** 3)), true);

    // Unknown (null) disk_free allows download; 0 free blocks non-zero download
    ctx.hfModelDetail.disk_free = null;
    assert.equal(ctx.hfFitsDisk(tenGB), true);
    ctx.msModelDetail.disk_free = 0;
    assert.equal(ctx.msFitsDisk(1024), false);
});

test('formatQueueDiskSummary formats free and reserved totals', () => {
    const ctx = buildContext();
    const gb = 1024 ** 3;
    assert.equal(ctx.formatQueueDiskSummary(null, 0), '');
    assert.equal(ctx.formatQueueDiskSummary(38.4 * gb, 0), '38.4 GB free');
    assert.equal(
        ctx.formatQueueDiskSummary(38.4 * gb, 18.2 * gb),
        '38.4 GB free \u00b7 18.2 GB reserved',
    );
});

test('_models.html wires partial disk usage, remove popover, and MS modal disk fit', () => {
    assert.match(MODELS_HTML, /task\.partial_bytes_on_disk > 0/);
    assert.match(MODELS_HTML, /models\.queue\.partial_on_disk/);
    assert.match(MODELS_HTML, /models\.queue\.remove_keep_subtitle/);
    assert.match(MODELS_HTML, /models\.queue\.remove_and_delete/);
    assert.match(MODELS_HTML, /role="menu"/);
    assert.match(MODELS_HTML, /hfModelDetail\.disk_free != null/);
    assert.match(MODELS_HTML, /msModelDetail\.disk_free != null/);
    assert.match(MODELS_HTML, /!msFitsDisk\(msModelDetail\.size\)/);
    assert.match(MODELS_HTML, /:disabled="msDownloading \|\| !msFitsDisk\(msModelDetail\.size\)"/);
});
