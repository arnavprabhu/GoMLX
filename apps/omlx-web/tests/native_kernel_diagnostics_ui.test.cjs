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
    let copied = null;
    const app = vm.runInNewContext(dashboardJs + '\n dashboard;', {
        localStorage: { getItem: () => null },
        window: { t: key => enI18n[key] || key },
        console: { error() {} },
        setTimeout: () => 0,
        URL,
    })();
    app.copyToClipboard = (text) => { copied = text; };
    app._getCopied = () => copied;
    return app;
}

test('initializes custom_kernels as null and banner undismissed for older servers', () => {
    const app = makeApp();
    assert.equal(app.stats.custom_kernels, null);
    assert.equal(app.kernelWarningDismissed, false);
    assert.equal(app.kernelFixCopied, false);
});

test('copyKernelRecoveryCommand copies recovery_command and flips kernelFixCopied', () => {
    const app = makeApp();
    app.stats.custom_kernels = {
        status: 'unavailable',
        all_available: false,
        available_count: 0,
        total_count: 5,
        missing_packages: ['attention', 'lowbit', 'oqh', 'quant_matmul', 'sparse_index'],
        affected_model_families: ['GLM-5.2', 'MiniMax M3', 'Qwen3.5'],
        recovery_command: 'OMLX_WITH_CUSTOM_KERNEL=1 pip install --no-build-isolation -e .',
        packages: {
            attention: { available: false, import_error: 'No module named _ext' },
        },
    };

    app.copyKernelRecoveryCommand();
    assert.equal(
        app._getCopied(),
        'OMLX_WITH_CUSTOM_KERNEL=1 pip install --no-build-isolation -e .'
    );
    assert.equal(app.kernelFixCopied, true);

    app.kernelWarningDismissed = true;
    assert.equal(app.kernelWarningDismissed, true);
});

test('templates and en.json wire banner, copyable recovery command, and Engine Versions section', () => {
    assert.match(statusTemplate, /data-testid="kernel-warning-banner"/);
    assert.match(statusTemplate, /stats\.custom_kernels && !stats\.custom_kernels\.all_available && !kernelWarningDismissed/);
    assert.match(statusTemplate, /copyKernelRecoveryCommand\(\)/);
    assert.match(statusTemplate, /kernelWarningDismissed = true/);
    assert.match(engineTemplate, /data-testid="engine-native-kernels"/);
    assert.match(engineTemplate, /stats\.custom_kernels\.packages/);
    assert.equal(enI18n['status.kernels.section_label'], 'Native Metal Kernels');
    assert.equal(enI18n['status.kernels.active_count'], '{available}/{total} active');
});
