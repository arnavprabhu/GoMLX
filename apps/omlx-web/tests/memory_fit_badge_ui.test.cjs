// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const root = path.join(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8');
const en = JSON.parse(fs.readFileSync(path.join(root, 'omlx_web/i18n/en.json'), 'utf8'));

function createApp() {
    const context = {
        localStorage: { getItem: () => null },
        window: { t: (key) => en[key] ?? key },
        navigator: { language: 'en' },
        document: {},
        console,
        URL,
    };
    return vm.runInNewContext(source + '\n dashboard;', context)();
}

const GiB = 1024 ** 3;
const MiB = 1024 ** 2;

// 1. Unknown/zero/missing sizes never return 'safe'.
{
    const app = createApp();
    app.globalSettings.system.total_memory_bytes = 32 * GiB;
    app.globalSettings.system.usable_memory_bytes = 21 * GiB;
    for (const bad of [0, -1, null, undefined, NaN]) {
        assert.equal(app.getMemoryFitStatus(bad), 'unknown', `size=${bad}`);
        assert.equal(app.getMemoryFitTooltip(bad), '', `tooltip for size=${bad}`);
    }
    // Missing memory info also returns 'unknown'.
    app.globalSettings.system.total_memory_bytes = 0;
    app.globalSettings.system.usable_memory_bytes = 0;
    assert.equal(app.getMemoryFitStatus(4 * GiB), 'unknown');
}

// 2. Boundary thresholds against usable_memory_bytes (<= 0.80 safe, 0.81..1.00 warning, > 1.00 danger).
{
    const app = createApp();
    const usable = 20 * GiB;
    app.globalSettings.system.total_memory_bytes = 32 * GiB;
    app.globalSettings.system.usable_memory_bytes = usable;
    const kvAllowance = 512 * MiB;

    // Exact 0.80 boundary: estimated = size * 1.05 + 512 MiB == 16 GiB -> safe.
    const sizeAt80 = Math.floor((usable * 0.80 - kvAllowance) / 1.05);
    assert.equal(app.getMemoryFitStatus(sizeAt80), 'safe');

    // Just above 0.80 (0.81) -> warning.
    const sizeAt81 = Math.ceil((usable * 0.81 - kvAllowance) / 1.05);
    assert.equal(app.getMemoryFitStatus(sizeAt81), 'warning');

    // Exact 1.00 boundary -> warning.
    const sizeAt100 = Math.floor((usable * 1.00 - kvAllowance) / 1.05);
    assert.equal(app.getMemoryFitStatus(sizeAt100), 'warning');

    // Just above 1.00 -> danger.
    const sizeOver100 = Math.ceil((usable * 1.01 - kvAllowance) / 1.05);
    assert.equal(app.getMemoryFitStatus(sizeOver100), 'danger');
}

// 3. Model sized at 75% of total RAM on a 32 GB Mac with a 75% Metal wired cap is not 'safe'.
{
    const app = createApp();
    const total = 32 * GiB;
    const metalCap = 24 * GiB;
    // Matches model_recommender.budget_for balanced tier: int(24 GiB * 0.92) - 512 MiB
    const usable = Math.floor(metalCap * 0.92) - 512 * MiB;
    app.globalSettings.system.total_memory_bytes = total;
    app.globalSettings.system.usable_memory_bytes = usable;
    app.globalSettings.system.memory_binding_limit = 'metal';

    const status = app.getMemoryFitStatus(0.75 * total);
    assert.ok(status === 'warning' || status === 'danger', `expected warning/danger, got ${status}`);
    assert.equal(status, 'danger');
}

// 4. Fallback to total_memory_bytes * 0.75 when usable_memory_bytes is 0 or missing.
{
    const app = createApp();
    app.globalSettings.system.total_memory_bytes = 32 * GiB;
    app.globalSettings.system.usable_memory_bytes = 0;

    assert.equal(app.getUsableMemoryBudgetBytes(), Math.floor(32 * GiB * 0.75));
    // 16 GiB * 1.05 + 0.5 GiB = 17.3 GiB / 24 GiB = 0.72 -> safe
    assert.equal(app.getMemoryFitStatus(16 * GiB), 'safe');
    // 20 GiB * 1.05 + 0.5 GiB = 21.5 GiB / 24 GiB = 0.896 -> warning
    assert.equal(app.getMemoryFitStatus(20 * GiB), 'warning');
    // 24 GiB * 1.05 + 0.5 GiB = 25.7 GiB / 24 GiB = 1.07 -> danger
    assert.equal(app.getMemoryFitStatus(24 * GiB), 'danger');
}

// 5. Tooltip notes Metal cap vs active memory guard tier, and browse header formats usable/total.
{
    const app = createApp();
    app.globalSettings.system.total_memory_bytes = 32 * GiB;
    app.globalSettings.system.total_memory = '32.00 GB';
    app.globalSettings.system.usable_memory_bytes = 21 * GiB;
    app.globalSettings.system.usable_memory_formatted = '21.00 GB';
    app.globalSettings.system.memory_binding_limit = 'metal';

    const metalTip = app.getMemoryFitTooltip(14 * GiB);
    assert.match(metalTip, /21\.0 GB/);
    assert.match(metalTip, /Metal wired limit/);

    app.globalSettings.system.memory_binding_limit = 'static';
    app.globalSettings.memory.memory_guard_tier = 'safe';
    const guardTip = app.getMemoryFitTooltip(14 * GiB);
    assert.match(guardTip, /Memory guard: safe/);

    assert.equal(app.getBrowseMemoryLabel(), '21.00 GB usable of 32.00 GB');

    // Fallback browse header when usable_memory_bytes is unavailable
    app.globalSettings.system.usable_memory_bytes = 0;
    app.globalSettings.system.usable_memory_formatted = '';
    assert.equal(app.getBrowseMemoryLabel(), 'for 32.00 GB system');
}

// 6. Reactive re-evaluation when usable_memory_bytes updates (e.g. changing memory guard tier).
{
    const app = createApp();
    app.globalSettings.system.total_memory_bytes = 32 * GiB;
    app.globalSettings.system.usable_memory_bytes = 20 * GiB;
    assert.equal(app.getMemoryFitStatus(18 * GiB), 'warning');

    // Switching to safe tier lowers usable memory -> same model becomes danger.
    app.globalSettings.system.usable_memory_bytes = 17 * GiB;
    assert.equal(app.getMemoryFitStatus(18 * GiB), 'danger');
}
