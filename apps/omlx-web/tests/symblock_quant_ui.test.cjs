const { describe, it } = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const source = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/dashboard.js'),
    'utf8',
);

function createDashboardApp() {
    const context = {
        localStorage: { getItem: () => null, setItem: () => {} },
        THEME_STORAGE_KEY: 'theme',
        ENHANCED_READABILITY_KEY: 'readability',
        window: { t: key => key },
        navigator: { language: 'en' },
        document: {},
        setTimeout: () => 0,
        clearTimeout: () => {},
    };
    const create = vm.runInNewContext(source + '\n dashboard;', context);
    return create();
}

describe('GoMLX SymBlock quantization UI and upstream dashboard helpers', () => {
    it('builds gomlx_sym payload and submits through this._apiJson', async () => {
        const app = createDashboardApp();
        app.quantFormat = 'gomlx_sym';
        app.oqSelectedModelPath = '/models/Qwen3-30B-A3B';
        app.oqModels = [
            { path: '/models/Qwen3-30B-A3B', name: 'Qwen3-30B-A3B', num_experts: 128 },
        ];
        app.symPreset = 'moe_w6_w4';
        app.symHadamard = true;
        app.symMseClip = false;
        app.symQuantizeExperts = false;
        app.symHessianRefine = true;

        const apiCalls = [];
        app._apiJson = async (url, opts) => {
            apiCalls.push({ url, opts });
            return { ok: true, data: { success: true } };
        };
        app.loadOQTasks = async () => {};
        app.startOQRefresh = () => {};

        await app.startOQQuantization();

        assert.equal(apiCalls.length, 1);
        assert.equal(apiCalls[0].url, '/admin/api/oq/start');
        assert.equal(apiCalls[0].opts.method, 'POST');
        assert.equal(apiCalls[0].opts.errorField, 'oqError');
        assert.equal(
            apiCalls[0].opts.fallbackErrorKey,
            'js.error.start_quantization_failed',
        );
        assert.equal(apiCalls[0].opts.redirectOn401, false);

        const body = apiCalls[0].opts.body;
        assert.equal(body.quant_format, 'gomlx_sym');
        assert.equal(body.model_path, '/models/Qwen3-30B-A3B');
        assert.equal(body.sym_preset, 'moe_w6_w4');
        assert.equal(body.sym_quantize_experts, true);
        assert.equal(body.sym_include_quantized, false);
        assert.equal(body.hadamard, true);
        assert.equal(body.sym_mse_clip, false);
        assert.equal(body.sym_hessian_refine, true);
    });

    it('supports Qwen4 PLE and DeepSeek V4.1 Engram preservation checks', () => {
        const app = createDashboardApp();
        app.oqModels = [
            { path: '/m/v41', model_type: 'deepseek_v41' },
            { path: '/m/q4', model_type: 'qwen4_moe' },
            { path: '/m/q4exp', model_type: 'Qwen4-Exp-Text' },
            { path: '/m/llama', model_type: 'llama' },
        ];
        app.oqPreserveNgram = true;

        for (const p of ['/m/v41', '/m/q4', '/m/q4exp']) {
            app.oqSelectedModelPath = p;
            assert.equal(app.oqSelectedModelHasNgramTable(), true);
            assert.equal(app.oqPreservesNgram(), true);
        }
        app.oqSelectedModelPath = '/m/llama';
        assert.equal(app.oqSelectedModelHasNgramTable(), false);
        assert.equal(app.oqPreservesNgram(), false);
    });

    it('defaults DFlash draft quantization to enabled unless explicitly false', () => {
        const app = createDashboardApp();
        assert.equal(app.buildModelSettingsState({}, {}).dflash_draft_quant_enabled, true);
        assert.equal(
            app.buildModelSettingsState({}, { dflash_draft_quant_enabled: false })
                .dflash_draft_quant_enabled,
            false,
        );
        assert.equal(app.globalSettings.model.single_model_mode, false);
        assert.equal(app.globalSettings.integrations.splash_strict_thinking, false);
    });
});
