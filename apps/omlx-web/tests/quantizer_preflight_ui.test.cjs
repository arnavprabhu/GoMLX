const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const jsSource = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8'
);
const htmlSource = fs.readFileSync(
    path.join(__dirname, '../omlx_web/templates/dashboard/_models.html'), 'utf8'
);
const enJson = JSON.parse(
    fs.readFileSync(path.join(__dirname, '../omlx_web/i18n/en.json'), 'utf8')
);

const context = {
    localStorage: { getItem: () => null },
    THEME_STORAGE_KEY: 'theme',
    ENHANCED_READABILITY_KEY: 'readability',
    window: { t: key => enJson[key] || key },
    navigator: { language: 'en' },
    document: {},
    URLSearchParams,
    setTimeout,
    clearTimeout,
};
const create = vm.runInNewContext(jsSource + '\n dashboard;', context);
const state = create();

// 1. oqOutputOptions includes sym_hessian_refine and locks experts on moe_* presets.
state.quantFormat = 'gomlx_sym';
state.oqSelectedModelPath = '/models/Dense-8B';
state.symPreset = 'w6s';
state.symHessianRefine = true;
state.symQuantizeExperts = false;

let opts = state.oqOutputOptions();
assert.equal(opts.sym_hessian_refine, true);
assert.equal(opts.sym_quantize_experts, false);
assert.equal(state.symExpertsLockedOn(), false);

state.symPreset = 'moe_w6_w4';
opts = state.oqOutputOptions();
assert.equal(state.symExpertsLockedOn(), true);
assert.equal(opts.sym_quantize_experts, true);

state.symPreset = 'moe_w8_w4';
assert.equal(state.symExpertsLockedOn(), true);

// 2. symSelectedModelHasExperts distinguishes dense vs MoE models.
state.oqModels = [
    { path: '/models/Dense-8B', name: 'Dense-8B', num_experts: 0 },
    { path: '/models/MoE-30B', name: 'MoE-30B', num_experts: 64 },
];
state.oqSelectedModelPath = '/models/Dense-8B';
assert.equal(state.symSelectedModelHasExperts(), false);
state.oqSelectedModelPath = '/models/MoE-30B';
assert.equal(state.symSelectedModelHasExperts(), true);

// 3. Hardware fit checks gate Start button: disk is hard block, RAM is soft guardrail.
state.oqEstimate = {
    fits_disk: false,
    fits_ram: true,
    memory_mode: 'streaming',
    disk_free_bytes: 1_000_000,
    disk_required_bytes: 5_000_000,
};
assert.equal(state.oqFitsDisk(), false);
assert.equal(state.oqCanStart(), false);
state.oqAllowLowMemory = true;
assert.equal(state.oqCanStart(), false, 'disk check must stay a hard block');

state.oqAllowLowMemory = false;
state.oqEstimate = {
    fits_disk: true,
    fits_ram: false,
    memory_mode: 'full_model',
    ram_required_formatted: '22.5 GB',
};
assert.equal(state.oqFitsDisk(), true);
assert.equal(state.oqFitsRam(), false);
assert.equal(state.oqMemoryModeLabel(), enJson['models.oq.memory_mode_full']);
assert.equal(state.oqCanStart(), false, 'tight RAM requires explicit confirmation');

state.oqAllowLowMemory = true;
assert.equal(state.oqCanStart(), true, 'user confirmation unlocks Start on tight RAM');

// 4. Template wires symHessianRefine into x-effect, gates Start, hides/locks MoE switch,
//    and documents all 9 SymBlock presets + Hessian RAM impact in About panel.
assert.match(htmlSource, /x-effect="[^"]*symHessianRefine[^"]*oqRefreshEstimate\(\)"/);
assert.match(htmlSource, /:disabled="!oqCanStart\(\)"/);
assert.match(htmlSource, /symSelectedModelHasExperts\(\)/);
assert.match(htmlSource, /symExpertsLockedOn\(\)/);

for (const preset of [
    'w8s', 'w6s', 'w4s', 'hybrid_w6_w4', 'hybrid_w8_w4',
    'moe_w6_w4', 'moe_w8_w4', 'dense_w6s', 'dense_w8s',
]) {
    assert.ok(enJson[`models.oq.about_sym_${preset}_name`], `Missing About name for ${preset}`);
    assert.ok(enJson[`models.oq.about_sym_${preset}_use`], `Missing About trade-off for ${preset}`);
}
assert.ok(enJson['models.oq.about_sym_hessian_note'].includes('Hessian'));

// 5. startOQQuantization sends allow_low_memory in POST payload.
(async () => {
    const app = create();
    app.quantFormat = 'gomlx_sym';
    app.oqModels = [{ path: '/models/MoE-30B', name: 'MoE-30B', num_experts: 64 }];
    app.oqSelectedModelPath = '/models/MoE-30B';
    app.symPreset = 'moe_w6_w4';
    app.symHessianRefine = true;
    app.oqEstimate = { fits_disk: true, fits_ram: false, memory_mode: 'full_model' };
    app.oqAllowLowMemory = true;
    app.loadOQTasks = async () => {};
    app.startOQRefresh = () => {};

    let capturedBody = null;
    app._apiJson = async (_url, opts) => {
        capturedBody = opts.body;
        return { ok: true, data: {} };
    };
    await app.startOQQuantization();
    assert.equal(capturedBody.sym_hessian_refine, true);
    assert.equal(capturedBody.sym_quantize_experts, true);
    assert.equal(capturedBody.allow_low_memory, true);
    assert.equal(app.oqAllowLowMemory, false);
    console.log('Quantizer preflight guardrails UI tests passed');
})().catch(err => {
    console.error(err);
    process.exitCode = 1;
});
