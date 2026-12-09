// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const webRoot = path.join(__dirname, '../omlx_web');
const dashboardJs = fs.readFileSync(path.join(webRoot, 'static/js/dashboard.js'), 'utf8');
const statusTemplate = fs.readFileSync(path.join(webRoot, 'templates/dashboard/_status.html'), 'utf8');
const engineTemplate = fs.readFileSync(path.join(webRoot, 'templates/dashboard/blocks/_engine_versions.html'), 'utf8');
const enI18n = JSON.parse(fs.readFileSync(path.join(webRoot, 'i18n/en.json'), 'utf8'));

function makeApp() {
    return vm.runInNewContext(dashboardJs + '\n dashboard;', {
        localStorage: { getItem: () => null },
        window: { t: key => enI18n[key] || key },
        console: { error() {} },
        URL,
    })();
}

test('hides banner and kernel summary when custom_kernels is absent (older server)', () => {
    const app = makeApp();
    assert.equal(app.stats.custom_kernels, null);
    assert.equal(app.kernelStatusSummary(), null);
    assert.equal(app.showKernelWarningBanner(), false);
    assert.equal(app.kernelWarningTitle(), '');
    assert.equal(app.kernelWarningMissingText(), '');
    assert.equal(app.kernelActiveCountText(), '');
});

test('hides banner and reports 5/5 active when all native kernels are available', () => {
    const app = makeApp();
    app.stats.custom_kernels = {
        attention: { available: true, import_error: null },
        lowbit: { available: true, import_error: null },
        oqh: { available: true, import_error: null },
        quant_matmul: { available: true, import_error: null },
        sparse_index: { available: true, import_error: null },
    };
    const summary = app.kernelStatusSummary();
    assert.deepEqual(JSON.parse(JSON.stringify(summary)), {
        active: 5,
        total: 5,
        missing: [],
        hasMissing: false,
    });
    assert.equal(app.showKernelWarningBanner(), false);
    assert.equal(app.kernelActiveCountText(), '5/5 active');
});

test('shows dismissible warning banner and missing list when native kernels are missing', () => {
    const app = makeApp();
    app.stats.custom_kernels = {
        attention: { available: false, import_error: 'No module named _ext' },
        lowbit: { available: false, import_error: 'No module named _ext' },
        oqh: { available: true, import_error: null },
        quant_matmul: { available: false, import_error: 'No module named _ext' },
        sparse_index: { available: false, import_error: 'No module named _ext' },
    };
    const summary = app.kernelStatusSummary();
    assert.deepEqual(JSON.parse(JSON.stringify(summary)), {
        active: 1,
        total: 5,
        missing: ['attention', 'lowbit', 'quant_matmul', 'sparse_index'],
        hasMissing: true,
    });
    assert.equal(app.showKernelWarningBanner(), true);
    assert.equal(app.kernelWarningTitle(), 'Native Metal kernels missing (1/5 active)');
    assert.equal(
        app.kernelWarningMissingText(),
        'Missing: attention, lowbit, quant_matmul, sparse_index'
    );
    assert.equal(app.kernelActiveCountText(), '1/5 active');

    app.kernelWarningDismissed = true;
    assert.equal(app.showKernelWarningBanner(), false);
});

test('templates and en.json wire banner, recovery commands, and Engine Versions row', () => {
    assert.match(statusTemplate, /id="kernel-warning-banner"/);
    assert.match(statusTemplate, /showKernelWarningBanner\(\)/);
    assert.match(statusTemplate, /omlx diagnose kernels/);
    assert.match(statusTemplate, /make kernels/);
    assert.match(statusTemplate, /kernelWarningDismissed = true/);
    assert.match(engineTemplate, /kernelStatusSummary\(\)/);
    assert.match(engineTemplate, /kernelActiveCountText\(\)/);
    assert.equal(enI18n['status.engines.native_kernels'], 'Native Kernels');
    assert.equal(enI18n['status.engines.native_kernels_active'], '{active}/{total} active');
});
