const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const template = fs.readFileSync(
    path.join(__dirname, '../omlx_web/templates/dashboard/_models.html'), 'utf8'
);
const source = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8'
);

// _models.html renders grouped presets dynamically from symPresetGroups() without hardcoded jargon.
assert.ok(template.includes('x-for="group in symPresetGroups()"'));
assert.ok(template.includes('x-for="preset in group.presets"'));
assert.ok(template.includes('symPresetIsVq()'));
assert.ok(!template.includes('GS=128'));
assert.ok(!template.includes('SymSwitchLinear'));

const catalog = [
    { id: 'w8s', label: 'W8S - Max Quality (8-bit)', description: '8-bit', target_model_type: 'general', requires_calibration: false },
    { id: 'w6s', label: 'W6S - Balanced (6-bit)', description: '6-bit', target_model_type: 'general', requires_calibration: false },
    { id: 'w4s', label: 'W4S - Compact & Fast (4-bit)', description: '4-bit', target_model_type: 'general', requires_calibration: false },
    { id: 'hybrid_w6_w4', label: 'Hybrid W6/W4 (6b Attn, 4b MLP)', description: 'hybrid', target_model_type: 'general', requires_calibration: false },
    { id: 'hybrid_w8_w4', label: 'Hybrid W8/W4 (8b Attn, 4b MLP)', description: 'hybrid', target_model_type: 'general', requires_calibration: false },
    { id: 'moe_w6_w4', label: 'MoE W6/W4 (6b Shared, 4b Experts)', description: 'moe', target_model_type: 'moe', requires_calibration: false },
    { id: 'moe_w8_w4', label: 'MoE W8/W4 (8b Shared, 4b Experts)', description: 'moe', target_model_type: 'moe', requires_calibration: false },
    { id: 'dense_w6s', label: 'Dense W6S (MLX MoE)', description: 'dense', target_model_type: 'mlx_moe', requires_calibration: false },
    { id: 'dense_w8s', label: 'Dense W8S (MLX MoE)', description: 'dense', target_model_type: 'mlx_moe', requires_calibration: false },
    { id: 'auto_45', label: 'Auto 4.5 bpw (Calibrated)', description: 'auto 4.5', target_model_type: 'general', requires_calibration: true },
    { id: 'auto_50', label: 'Auto 5.0 bpw (Calibrated)', description: 'auto 5.0', target_model_type: 'general', requires_calibration: true },
    { id: 'auto_60', label: 'Auto 6.0 bpw (Calibrated)', description: 'auto 6.0', target_model_type: 'general', requires_calibration: true },
];

const context = {
    localStorage: { getItem: () => null },
    THEME_STORAGE_KEY: 'theme',
    ENHANCED_READABILITY_KEY: 'readability',
    window: { t: key => key },
    navigator: { language: 'en' },
    document: {},
};
const create = vm.runInNewContext(source + '\n dashboard;', context);

(async () => {
    const app = create();
    const fetchedUrls = [];
    app._apiJson = async (url) => {
        fetchedUrls.push(url);
        if (url === '/admin/api/oq/presets') {
            return { ok: true, data: { presets: catalog } };
        }
        if (url === '/admin/api/oq/models') {
            return { ok: true, data: { models: [], all_models: [] } };
        }
        return { ok: false, data: {} };
    };

    await app.loadOQModels();
    assert.ok(fetchedUrls.includes('/admin/api/oq/presets'));
    assert.equal(app.symPresets.length, 12);
    assert.equal(app.symPreset, 'w6s');
    assert.equal(app.symPresetLabel('w6s'), 'W6S - Balanced (6-bit)');
    assert.equal(app.symPresetLabel('auto_45'), 'Auto 4.5 bpw (Calibrated)');
    assert.equal(app.symPresetLabel('auto_50'), 'Auto 5.0 bpw (Calibrated)');
    assert.equal(app.symPresetLabel('auto_60'), 'Auto 6.0 bpw (Calibrated)');
    console.log('GoMLX SymBlock preset catalog UI checks passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
