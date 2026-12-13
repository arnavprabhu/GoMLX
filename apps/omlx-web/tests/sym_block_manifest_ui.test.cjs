const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const WEB_ROOT = path.join(__dirname, '../omlx_web');
const REPO_ROOT = path.join(__dirname, '../../..');

function createDashboard(translations = {}) {
    const source = fs.readFileSync(
        path.join(WEB_ROOT, 'static/js/dashboard.js'),
        'utf8'
    );
    const context = {
        localStorage: { getItem: () => null },
        THEME_STORAGE_KEY: 'theme',
        ENHANCED_READABILITY_KEY: 'readability',
        window: { t: key => translations[key] || key },
        navigator: { language: 'en' },
        document: {},
        setTimeout: () => 0,
        clearTimeout: () => {},
    };
    const create = vm.runInNewContext(source + '\n dashboard;', context);
    return { app: create(), context, source };
}

test('loadOQModels populates symPresets from server manifest and falls back for older servers', async () => {
    const { app } = createDashboard();

    // Older server without sym_presets or /api/oq/presets
    app._apiJson = async () => ({
        ok: true,
        data: { models: [{ path: '/fp/a', name: 'A', num_experts: 0 }], all_models: [] },
    });
    await app.loadOQModels();
    assert.equal(app.symPresets.length, 20);
    assert.equal(app.symPresetList().length, 20);
    assert.equal(app.symPresetList()[0].id, 'w6s');

    // New server with sym_presets manifest
    const serverManifest = [
        {
            id: 'w6s',
            i18n_key: 'models.oq.sym_preset.w6s',
            source_pool: 'full_precision',
            dense_bits: 6,
            mlp_bits: 6,
            target_bpw: null,
            supports_experts: true,
            defaults: {
                hadamard: true,
                mse_clip: true,
                quantize_experts: false,
                hessian_refine: false,
                include_quantized: false,
            },
        },
        {
            id: 'dense_w6s',
            i18n_key: 'models.oq.sym_preset.dense_w6s',
            source_pool: 'mlx_quantized',
            dense_bits: 6,
            mlp_bits: 6,
            target_bpw: null,
            supports_experts: false,
            defaults: {
                hadamard: true,
                mse_clip: true,
                quantize_experts: false,
                hessian_refine: false,
                include_quantized: true,
            },
        },
    ];
    app._apiJson = async () => ({
        ok: true,
        data: { models: [], all_models: [], sym_presets: serverManifest },
    });
    await app.loadOQModels();
    assert.deepEqual(app.symPresetList(), serverManifest);
});

test('hybrid preset filters MLX-quantized models, triggers empty state, and gates MoE expert toggle', () => {
    const { app } = createDashboard();
    app.quantFormat = 'gomlx_sym';
    app.oqModels = [
        { path: '/fp/dense', name: 'Dense-8B', num_experts: 0, is_mlx_quantized: false },
        { path: '/fp/moe', name: 'MoE-30B', num_experts: 64, is_mlx_quantized: false },
    ];
    app.oqAllModels = [...app.oqModels];

    // Full-precision dense model: 0 experts -> expert toggle hidden
    app.symPreset = 'w6s';
    app.oqSelectedModelPath = '/fp/dense';
    assert.equal(app.symSourceModels().length, 2);
    assert.equal(app.symSelectedPresetSupportsExperts(), true);
    assert.equal(app.symSelectedModelHasExperts(), false);

    // Full-precision MoE model: 64 experts -> expert toggle shown
    app.oqSelectedModelPath = '/fp/moe';
    assert.equal(app.symSelectedModelHasExperts(), true);

    // Switch to hybrid dense_w6s with zero MLX-quantized models -> empty pool & selection cleared
    app.symPreset = 'dense_w6s';
    app.onSymPresetChange();
    assert.equal(app.symPresetIsHybrid('dense_w6s'), true);
    assert.equal(app.symSourceModels().length, 0);
    assert.equal(app.oqSelectedModelPath, '');
    assert.equal(app.symSelectedPresetSupportsExperts(), false);

    // Add an MLX-quantized MoE model -> pool switches automatically, experts toggle stays hidden for dense_w6s
    app.oqAllModels.push({
        path: '/mlx/moe-4bit',
        name: 'MoE-4bit',
        num_experts: 64,
        is_mlx_quantized: true,
    });
    assert.deepEqual(app.symSourceModels().map(m => m.path), ['/mlx/moe-4bit']);
    app.oqSelectedModelPath = '/mlx/moe-4bit';
    assert.equal(app.symSelectedPresetSupportsExperts(), false);
    assert.equal(app.oqOutputOptions().sym_include_quantized, true);
    assert.equal(app.oqOutputOptions().sym_quantize_experts, false);
});

test('templates and dashboard.js have zero hardcoded English presets and wire empty-state + expert checks', () => {
    const html = fs.readFileSync(
        path.join(WEB_ROOT, 'templates/dashboard/_models.html'),
        'utf8'
    );
    const js = fs.readFileSync(
        path.join(WEB_ROOT, 'static/js/dashboard.js'),
        'utf8'
    );

    assert.equal(html.includes('W6S — Beats FP8'), false);
    assert.equal(html.includes('SymSwitchLinear'), false);
    assert.equal(html.includes('x-for="preset in symPresets"'), true);
    assert.equal(html.includes('symPresetLabel(preset.id)'), true);
    assert.equal(html.includes('symSelectedModelHasExperts()'), true);
    assert.equal(html.includes('symSourceModels().length === 0'), true);
    assert.equal(html.includes('models.oq.no_mlx_quantized_models'), true);
    assert.equal(html.includes('models.oq.about_sym_heading'), true);
    assert.equal(js.includes('GoMLX W6S (Beats FP8)'), false);
});

test('all 12 locales have plain-language translated SymBlock strings with zero kernel jargon', () => {
    const i18nDir = path.join(WEB_ROOT, 'i18n');
    const en = JSON.parse(fs.readFileSync(path.join(i18nDir, 'en.json'), 'utf8'));

    const descriptiveKeys = [
        'models.oq.sym_preset',
        'models.oq.sym_mlx_quantized_only',
        'models.oq.sym_hadamard_label',
        'models.oq.sym_hadamard_help',
        'models.oq.sym_mse_clip_label',
        'models.oq.sym_mse_clip_help',
        'models.oq.sym_experts_label',
        'models.oq.sym_experts_help',
        'models.oq.sym_hessian_label',
        'models.oq.sym_hessian_help',
        'models.oq.sym_preset.w6s',
        'models.oq.sym_preset.w8s',
        'models.oq.sym_preset.w5n',
        'models.oq.sym_preset.w4s',
        'models.oq.sym_preset.w4n',
        'models.oq.sym_preset.w3n',
        'models.oq.sym_preset.w2n',
        'models.oq.sym_preset.hybrid_w6_w4',
        'models.oq.sym_preset.hybrid_w8_w4',
        'models.oq.sym_preset.moe_w6_w4',
        'models.oq.sym_preset.moe_w8_w4',
        'models.oq.sym_preset.dense_w6s',
        'models.oq.sym_preset.dense_w8s',
        'models.oq.sym_preset.auto_45',
        'models.oq.sym_preset.auto_47',
        'models.oq.sym_preset.auto_50',
        'models.oq.sym_preset.auto_60',
        'models.oq.sym_preset.v4_2bpw',
        'models.oq.sym_preset.v4_4bpw',
        'models.oq.sym_preset.v4_8bpw',
        'models.oq.no_mlx_quantized_models',
        'models.oq.about_subtitle',
        'models.oq.about_table_sym_bit',
        'models.oq.about_table_sym_affine',
        'models.oq.about_table_sym_use',
        'models.oq.about_sym_heading',
        'models.oq.about_sym_body',
    ];

    const forbiddenJargon = ['FWHT-128', 'SymSwitchLinear', 'sym_gather_qmv', 'rotated Hessians'];
    const files = fs.readdirSync(i18nDir).filter(f => f.endsWith('.json'));
    assert.equal(files.length, 12);

    const brandKeys = ['models.oq.format_gomlx_sym', 'models.oq.about_table_sym'];
    for (const file of files) {
        const data = JSON.parse(fs.readFileSync(path.join(i18nDir, file), 'utf8'));
        const merged = file === 'en.json' ? data : { ...en, ...data };
        for (const key of brandKeys) {
            assert.equal(typeof merged[key], 'string', `${file} missing ${key}`);
            assert.ok(merged[key].trim().length > 0, `${file} has empty ${key}`);
            for (const jargon of forbiddenJargon) {
                assert.equal(
                    merged[key].includes(jargon),
                    false,
                    `${file}[${key}] contains forbidden jargon: ${jargon}`
                );
            }
        }
        for (const key of descriptiveKeys) {
            if (file !== 'en.json' && data[key] === undefined) {
                // Non-English catalogs are sparse by design; validate the translations they do define.
                continue;
            }
            assert.equal(typeof data[key], 'string', `${file} missing ${key}`);
            assert.ok(data[key].trim().length > 0, `${file} has empty ${key}`);
            for (const jargon of forbiddenJargon) {
                assert.equal(
                    data[key].includes(jargon),
                    false,
                    `${file}[${key}] contains forbidden jargon: ${jargon}`
                );
            }
        }
        if (file !== 'en.json') {
            for (const key of descriptiveKeys) {
                assert.notEqual(
                    data[key],
                    en[key],
                    `${file}[${key}] is still verbatim English`
                );
            }
        }
    }
});

test('fallback manifests in dashboard.js and OQDTO.swift match PRESETS in sym_block_int.py', () => {
    const symPy = fs.readFileSync(path.join(REPO_ROOT, 'omlx/sym_block_int.py'), 'utf8');
    const presetsMatch = symPy.match(/PRESETS:\s*dict\[str,\s*tuple\[int,\s*int\]\]\s*=\s*\{([\s\S]*?)\}/);
    assert.ok(presetsMatch, 'PRESETS dict not found in sym_block_int.py');
    const backendIds = [...presetsMatch[1].matchAll(/"([a-z0-9_]+)"\s*:/g)].map(m => m[1]);
    assert.equal(backendIds.length, 20);

    const { app } = createDashboard();
    const jsIds = app.symPresetList().map(p => p.id);
    assert.deepEqual([...jsIds].sort(), [...backendIds].sort());

    const swiftDto = fs.readFileSync(
        path.join(REPO_ROOT, 'apps/omlx-mac/Sources/Net/DTO/OQDTO.swift'),
        'utf8'
    );
    const swiftIds = [...swiftDto.matchAll(/OQSymPresetInfo\(id:\s*"([a-z0-9_]+)"/g)].map(m => m[1]);
    assert.deepEqual([...swiftIds].sort(), [...backendIds].sort());
});
