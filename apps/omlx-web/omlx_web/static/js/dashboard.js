    // OCR model types that require temperature=0.0 (deterministic output)
    const OCR_CONFIG_MODEL_TYPES = new Set([
        'deepseekocr', 'deepseekocr_2', 'dots_ocr', 'glm_ocr',
    ]);
    const DSA_MODEL_TYPES = new Set([
        'deepseek_v32', 'glm_moe_dsa',
    ]);
    const DIFFUSION_CONFIG_MODEL_TYPES = new Set([
        'diffusion_gemma',
    ]);
    // The API accepts fractions outside the UI range.
    const MOE_EXPERT_OFFLOAD_MIN_PERCENT = 5;
    const MOE_EXPERT_OFFLOAD_MAX_PERCENT = 95;
    const DIFFUSION_UNSUPPORTED_PROFILE_FIELDS = new Set([
        'top_p',
        'top_k',
        'min_p',
        'repetition_penalty',
        'presence_penalty',
        'force_sampling',
        'enable_thinking',
        'preserve_thinking',
        'thinking_budget_enabled',
        'thinking_budget_tokens',
        'reasoning_parser',
        'guided_grammar_enabled',
        'guided_grammar',
        'max_tool_result_tokens',
        'index_cache_freq',
        'turboquant_kv_enabled',
        'turboquant_kv_scheme',
        'turboquant_kv_bits',
        'turboquant_skip_last',
        'qwen35_ane_prefill_enabled',
        'qwen35_ane_prefill_sequence_length',
        'qwen35_ane_prefill_tail_padding_min_tokens',
        'qwen35_ane_prefill_fraction',
        'qwen35_ane_prefill_fused_down',
        'qwen35_ane_prefill_max_layers',
        'qwen35_ane_prefill_dual_ane',
        'qwen35_ane_prefill_gdn',
        'qwen35_ane_prefill_gdn_fraction',
        'qwen35_ane_prefill_gdn_max_layers',
        'qwen35_ane_prefill_cpu_enabled',
        'qwen35_ane_prefill_cpu_fraction',
        'qwen35_ane_prefill_cpu_down_fraction',
        'qwen35_ane_prefill_cpu_gdn_fraction',
        'qwen35_ane_prefill_cpu_threads',
        'qwen35_ane_prefill_cpu_shared_resource',
        'moe_expert_offload_enabled',
        'moe_expert_offload_resident_fraction',
        'a8_prefill_enabled',
        'a8_prefill_min_tokens',
        'specprefill_enabled',
        'specprefill_draft_model',
        'specprefill_keep_pct',
        'specprefill_threshold',
        'dflash_enabled',
        'dflash_draft_model',
        'dflash_draft_quant_enabled',
        'dflash_draft_quant_weight_bits',
        'dflash_draft_quant_group_size',
        'dflash_draft_window_size',
        'dflash_block_size',
        'dflash_verify_mode',
        'mtp_enabled',
        'mtp_adaptive_max_depth',
        'mtp_fixed_depth',
        'qwen35_ane_prefill_shared_fraction',
        'vlm_mtp_enabled',
        'vlm_mtp_draft_model',
        'vlm_mtp_draft_block_size',
        'lora_adapter',
    ]);
    const DIFFUSION_UNSUPPORTED_CT_KWARGS = new Set([
        'enable_thinking',
        'reasoning_effort',
        'preserve_thinking',
    ]);
    const REASONING_EFFORT_PRESETS = new Set([
        'low', 'medium', 'high', 'xhigh', 'max',
    ]);
    const VLM_MTP_DRAFTER_CONFIG_MODEL_TYPES = new Set([
        'gemma4_assistant',
        'gemma4_unified_assistant',
        'qwen3_5_mtp',
    ]);
    // DFlash drafters that carry no "dflash" name token. Meta ships the Muse
    // Glimmer DFlash drafter as "-assistant", which oMLX's name heuristics
    // would otherwise route to the MTP/spec-prefill buckets.
    const DFLASH_DRAFTER_CONFIG_MODEL_TYPES = new Set([
        'muse_glimmer_assistant',
    ]);
    const DASHBOARD_MAIN_TABS = new Set(['status', 'cluster', 'settings', 'models', 'logs', 'bench']);
    const DASHBOARD_SETTINGS_TABS = new Set(['global', 'integrations', 'theme']);
    const DASHBOARD_MODELS_TABS = new Set(['manager', 'downloader', 'quantizer', 'uploader']);
    const DASHBOARD_BENCH_TABS = new Set(['throughput', 'accuracy', 'context']);
    const DASHBOARD_DOWNLOADER_SOURCES = new Set(['hf', 'ms', 'recommended']);
    const THEME_STORAGE_KEY = 'omlx-chat-theme';
    const ENHANCED_READABILITY_KEY = 'omlx-enhanced-readability';

    // Default sort for the manager model table. Also the target state for the "reset sort" action.
    const MANAGER_SORT_DEFAULT = { by: 'name', order: 'asc' };
    // A global settings section anchor, e.g. `settings-server`.
    const SETTINGS_SECTION_ID = /^settings-[a-z][a-z-]*$/;
    const GLOBAL_SETTINGS_SECTION_LABEL_KEYS = {
        'settings-auth': 'settings.auth.section_label',
        'settings-server': 'settings.server.section_label',
        'settings-tls': 'settings.tls.section_label',
        'settings-model': 'settings.model.section_label',
        'settings-resource': 'settings.resource.section_label',
        'settings-cache': 'settings.cache.section_label',
        'settings-generation': 'settings.generation.section_label',
        'settings-mcp': 'settings.mcp.section_label',
        'settings-usage': 'settings.usage.section_label',
        'settings-network': 'settings.network.section_label',
        'settings-advanced': 'settings.advanced.section_label',
    };
    // Global Settings fields: rail section, settings group/key and POST field.
    // Dirty tracking, discard and the save payload all read this one table.
    const GLOBAL_SETTINGS_FIELDS = [
        ['settings-auth', 'auth', 'api_key', 'api_key'],
        ['settings-auth', 'auth', 'skip_api_key_verification', 'skip_api_key_verification'],
        ['settings-auth', 'auth', 'allow_unauthenticated_inference', 'allow_unauthenticated_inference'],
        ['settings-server', 'server', 'host', 'host'],
        ['settings-server', 'server', 'port', 'port'],
        ['settings-server', 'server', 'log_level', 'log_level'],
        ['settings-server', 'logging', 'save_to_disk', 'save_logs_to_disk'],
        ['settings-tls', 'tls', 'enabled', 'tls_enabled'],
        ['settings-tls', 'tls', 'port', 'tls_port'],
        ['settings-tls', 'tls', 'cert_file', 'tls_cert_file'],
        ['settings-tls', 'tls', 'key_file', 'tls_key_file'],
        ['settings-model', 'model', 'model_fallback', 'model_fallback'],
        ['settings-model', 'model', 'hide_helper_models', 'hide_helper_models'],
        ['settings-model', 'model', 'model_dirs', 'model_dirs'],
        ['settings-model', 'huggingface', 'hf_cache_enabled', 'hf_cache_enabled'],
        ['settings-model', 'model', 'ollama_models_enabled', 'ollama_models_enabled'],
        ['settings-model', 'model', 'lmstudio_models_enabled', 'lmstudio_models_enabled'],
        ['settings-resource', 'memory', 'prefill_memory_guard', 'memory_prefill_memory_guard'],
        ['settings-resource', 'memory', 'memory_guard_tier', 'memory_guard_tier'],
        ['settings-resource', 'memory', 'memory_guard_custom_ceiling_gb', 'memory_guard_custom_ceiling_gb'],
        ['settings-resource', 'cache', 'hot_cache_max_size', 'hot_cache_max_size'],
        ['settings-resource', 'cache', 'ssd_cache_max_size', 'ssd_cache_max_size'],
        ['settings-resource', 'scheduler', 'max_concurrent_requests', 'max_concurrent_requests'],
        ['settings-resource', 'scheduler', 'embedding_batch_size', 'embedding_batch_size'],
        ['settings-resource', 'scheduler', 'chunked_prefill', 'chunked_prefill'],
        ['settings-resource', 'scheduler', 'concurrent_priority', 'concurrent_priority'],
        ['settings-resource', 'scheduler', 'prefill_priority', 'prefill_priority'],
        ['settings-resource', 'idle_timeout', 'idle_timeout_seconds', 'idle_timeout_seconds'],
        ['settings-cache', 'cache', 'enabled', 'cache_enabled'],
        ['settings-cache', 'cache', 'hot_cache_only', 'hot_cache_only'],
        ['settings-cache', 'cache', 'ssd_cache_dir', 'ssd_cache_dir'],
        ['settings-generation', 'sampling', 'max_context_window_policy', 'sampling_max_context_window_policy'],
        ['settings-generation', 'sampling', 'max_context_window', 'sampling_max_context_window'],
        ['settings-generation', 'sampling', 'max_tokens', 'sampling_max_tokens'],
        ['settings-generation', 'sampling', 'temperature', 'sampling_temperature'],
        ['settings-generation', 'sampling', 'top_p', 'sampling_top_p'],
        ['settings-generation', 'sampling', 'top_k', 'sampling_top_k'],
        ['settings-generation', 'sampling', 'repetition_penalty', 'sampling_repetition_penalty'],
        ['settings-mcp', 'mcp', 'config_path', 'mcp_config'],
        ['settings-mcp', 'mcp', 'expose_tools', 'mcp_expose_tools'],
        ['settings-usage', 'usage', 'usage_history', 'usage_history'],
        ['settings-network', 'network', 'http_proxy', 'network_http_proxy'],
        ['settings-network', 'network', 'https_proxy', 'network_https_proxy'],
        ['settings-network', 'network', 'no_proxy', 'network_no_proxy'],
        ['settings-network', 'network', 'ca_bundle', 'network_ca_bundle'],
        ['settings-advanced', 'server', 'distributed_inference_enabled', 'distributed_inference_enabled'],
        ['settings-advanced', 'server', 'burst_decode_mode', 'burst_decode_mode'],
        ['settings-advanced', 'server', 'preserve_mid_system_cache', 'preserve_mid_system_cache'],
        ['settings-advanced', 'server', 'gpu_keep_warm_idle_window', 'gpu_keep_warm_idle_window'],
        ['settings-advanced', 'cache', 'initial_cache_blocks', 'initial_cache_blocks'],
        ['settings-advanced', 'cache', 'hot_cache_write_through', 'hot_cache_write_through'],
        ['settings-advanced', 'cache', 'ane_compile_cache', 'ane_compile_cache'],
        ['settings-advanced', 'cache', 'gdn_snapshot_storage', 'gdn_snapshot_storage'],
        ['settings-advanced', 'cache', 'gdn_ssd_pending_max_size', 'gdn_ssd_pending_max_size'],
        ['settings-advanced', 'cache', 'gdn_sidecar_precision', 'gdn_sidecar_precision'],
        ['settings-advanced', 'server', 'max_audio_upload_size', 'max_audio_upload_size'],
        ['settings-advanced', 'server', 'sse_keepalive_mode', 'sse_keepalive_mode'],
    ];

    const ALL_GLOBAL_SETTINGS_SECTIONS = [
        'settings-language',
        'settings-appearance',
        'settings-auth',
        'settings-server',
        'settings-tls',
        'settings-model',
        'settings-resource',
        'settings-cache',
        'settings-generation',
        'settings-mcp',
        'settings-usage',
        'settings-network',
        'settings-advanced',
    ];

    const ALL_GLOBAL_SETTINGS_SECTION_LABELS = {
        'settings-language': 'settings.language.section_label',
        'settings-appearance': 'settings.sections.appearance',
        ...GLOBAL_SETTINGS_SECTION_LABEL_KEYS,
    };

    // Modeled on apps/omlx-mac/Sources/AppView/SettingsSearch.swift:
    // matches localized labels, helper text, English fallback labels, and keyword aliases.
    function normalizeSettingsSearchText(str) {
        if (str == null) return '';
        return String(str)
            .normalize('NFD')
            .replace(/[\u0300-\u036f]/g, '')
            .toLowerCase();
    }

    function tokenizeSettingsSearchQuery(query) {
        const normalized = normalizeSettingsSearchText(query).trim();
        return normalized ? normalized.split(/\s+/).filter(Boolean) : [];
    }

    function matchesSettingsSearchTerms(haystack, terms) {
        if (!terms.length) return true;
        const norm = normalizeSettingsSearchText(haystack);
        return terms.every((term) => norm.includes(term));
    }

    function buildSearchEntryText(entry, sectionLabelKey) {
        const t = typeof window !== 'undefined' && typeof window.t === 'function' ? window.t : (k) => k;
        const parts = [];
        if (sectionLabelKey) parts.push(t(sectionLabelKey));
        for (const key of entry.labelKeys || []) parts.push(t(key));
        for (const key of entry.hintKeys || []) parts.push(t(key));
        if (entry.en) parts.push(entry.en);
        if (entry.aliases) parts.push(entry.aliases);
        return parts.join(' ');
    }

    const GLOBAL_SETTINGS_SEARCH_INDEX = [
        // Browser & UI Preferences (immediate-save)
        { section: 'settings-language', id: 'settings-ui-language', labelKeys: ['settings.language.label'], en: 'Language UI locale', aliases: 'i18n translation locale chinese english japanese korean german' },
        { section: 'settings-appearance', id: 'settings-appearance-theme', labelKeys: ['chat.theme_label'], en: 'Theme appearance light dark auto', aliases: 'dark mode light mode color scheme ui browser' },
        { section: 'settings-appearance', id: 'settings-appearance-number-scale', labelKeys: ['settings.appearance.number_scale'], en: 'Number format compact exact', aliases: 'digits units count scale statistics' },
        { section: 'settings-appearance', id: 'settings-enhanced-readability', labelKeys: ['chat.enhanced_readability'], hintKeys: ['chat.enhanced_readability_desc'], en: 'Enhanced readability', aliases: 'contrast accessibility text font high contrast' },
        // Auth
        { section: 'settings-auth', id: 'settings-auth-base-path', labelKeys: ['settings.auth.base_path'], hintKeys: ['settings.auth.base_path_hint'], en: 'Base path data directory', aliases: 'folder storage settings logs ~/.omlx' },
        { section: 'settings-auth', id: 'settings-auth-api-key', labelKeys: ['settings.auth.api_key'], hintKeys: ['settings.auth.api_key_hint'], en: 'API Key authentication', aliases: 'token credential secret bearer auth security' },
        { section: 'settings-auth', id: 'settings-auth-skip-verification', labelKeys: ['settings.auth.skip_verification'], hintKeys: ['settings.auth.skip_verification_hint'], en: 'Skip API key verification', aliases: 'disable auth localhost loopback' },
        { section: 'settings-auth', id: 'settings-auth-keyless-inference', labelKeys: ['settings.auth.keyless_inference'], hintKeys: ['settings.auth.keyless_inference_hint'], en: 'Allow unauthenticated inference', aliases: 'public keyless open api' },
        { section: 'settings-auth', id: 'settings-auth-sub-keys', labelKeys: ['settings.auth.sub_keys_label'], hintKeys: ['settings.auth.sub_keys_hint'], en: 'Sub keys scoped API keys', aliases: 'manage revoke create delete token immediate' },
        // Server
        { section: 'settings-server', id: 'settings-server-host-mode', labelKeys: ['settings.server.host'], en: 'Listen address host bind', aliases: 'localhost 127.0.0.1 0.0.0.0 ipv4 ipv6 lan network' },
        { section: 'settings-server', id: 'settings-server-port', labelKeys: ['settings.server.port'], en: 'Server port', aliases: 'tcp http listen 8000' },
        { section: 'settings-server', id: 'setting-settings-server-log_level', labelKeys: ['settings.server.log_level'], en: 'Log level', aliases: 'debug trace info warning error verbosity logging' },
        { section: 'settings-server', id: 'setting-settings-server-save_logs', labelKeys: ['settings.server.save_logs'], hintKeys: ['settings.server.save_logs_hint'], en: 'Save logs to disk', aliases: 'logging file privacy persist' },
        // TLS
        { section: 'settings-tls', id: 'setting-settings-tls-enabled', labelKeys: ['settings.tls.enabled'], hintKeys: ['settings.tls.enabled_hint'], en: 'Enable HTTPS TLS', aliases: 'ssl security encryption certificate' },
        { section: 'settings-tls', id: 'setting-settings-tls-port', labelKeys: ['settings.tls.port'], hintKeys: ['settings.tls.port_hint'], en: 'HTTPS TLS port', aliases: 'ssl 8443' },
        { section: 'settings-tls', id: 'setting-settings-tls-cert_file', labelKeys: ['settings.tls.cert_file'], hintKeys: ['settings.tls.cert_file_hint'], en: 'TLS certificate file', aliases: 'ssl pem cert x509' },
        { section: 'settings-tls', id: 'setting-settings-tls-key_file', labelKeys: ['settings.tls.key_file'], hintKeys: ['settings.tls.key_file_hint'], en: 'TLS private key file', aliases: 'ssl key pem' },
        // Model
        { section: 'settings-model', id: 'setting-settings-model-model_fallback', labelKeys: ['settings.model.model_fallback'], hintKeys: ['settings.model.model_fallback_desc'], en: 'Model fallback', aliases: 'default model missing unknown' },
        { section: 'settings-model', id: 'setting-settings-model-hide_helper_models', labelKeys: ['settings.model.hide_helper_models'], hintKeys: ['settings.model.hide_helper_models_desc'], en: 'Hide helper models', aliases: 'draft assistant dflash speculative api' },
        { section: 'settings-model', id: 'settings-model-dirs', labelKeys: ['settings.model.model_directories'], en: 'Model directories', aliases: 'folder storage path models' },
        { section: 'settings-model', id: 'settings-model-hf-cache', labelKeys: ['settings.model.hf_cache'], hintKeys: ['settings.model.hf_cache_desc'], en: 'HuggingFace cache discovery', aliases: 'hf hub local cache' },
        { section: 'settings-model', id: 'settings-model-ollama', labelKeys: ['settings.model.ollama_models'], hintKeys: ['settings.model.ollama_models_desc'], en: 'Ollama model store discovery', aliases: 'ollama gguf blobs manifests external store' },
        { section: 'settings-model', id: 'settings-model-lmstudio', labelKeys: ['settings.model.lmstudio_models'], hintKeys: ['settings.model.lmstudio_models_desc'], en: 'LM Studio model store discovery', aliases: 'lm studio lmstudio gguf external store' },
        { section: 'settings-model', id: 'settings-model-hf-token', labelKeys: ['settings.model.hf_token'], hintKeys: ['settings.model.hf_token_hint'], en: 'HuggingFace token', aliases: 'hf hub gated private download upload immediate' },
        // Resource Management
        { section: 'settings-resource', id: 'settings-prefill-memory-guard', labelKeys: ['settings.resource.prefill_memory_guard'], hintKeys: ['settings.resource.prefill_memory_guard_description'], en: 'Prefill memory guard tier ceiling', aliases: 'ram oom admission limit safe balanced aggressive custom wired memory' },
        { section: 'settings-resource', id: 'settings-hot-cache-slider', labelKeys: ['settings.resource.hot_cache_limit'], hintKeys: ['settings.resource.hot_cache_description'], en: 'Hot cache limit RAM', aliases: 'memory kv prefix cache ram gb' },
        { section: 'settings-resource', id: 'settings-cold-cache-slider', labelKeys: ['settings.resource.cold_cache_limit'], hintKeys: ['settings.resource.cold_cache_description'], en: 'SSD cache limit cold cache', aliases: 'disk storage kv prefix cache gb auto fixed' },
        { section: 'settings-resource', id: 'settings-max-concurrent-requests', labelKeys: ['settings.resource.max_concurrent_requests'], hintKeys: ['settings.resource.max_concurrent_requests_hint'], en: 'Max concurrent requests', aliases: 'parallel batch concurrency scheduler' },
        { section: 'settings-resource', id: 'setting-settings-resource-embedding_batch_size', labelKeys: ['settings.resource.embedding_batch_size'], hintKeys: ['settings.resource.embedding_batch_size_hint'], en: 'Embedding batch size', aliases: 'embeddings batch scheduler' },
        { section: 'settings-resource', id: 'setting-settings-resource-chunked_prefill', labelKeys: ['settings.resource.chunked_prefill'], hintKeys: ['settings.resource.chunked_prefill_description'], en: 'Chunked prefill', aliases: 'prompt processing chunk size scheduler' },
        { section: 'settings-resource', id: 'setting-settings-resource-concurrent_priority-label', labelKeys: ['settings.resource.concurrent_priority.label'], hintKeys: ['settings.resource.concurrent_priority.description'], en: 'Concurrent request priority', aliases: 'prefill decode balanced scheduler' },
        { section: 'settings-resource', id: 'setting-settings-resource-prefill_priority-label', labelKeys: ['settings.resource.prefill_priority.label'], hintKeys: ['settings.resource.prefill_priority.description'], en: 'Prefill priority', aliases: 'max context speed prompt processing' },
        { section: 'settings-resource', id: 'setting-settings-model-idle_timeout', labelKeys: ['settings.model.idle_timeout'], hintKeys: ['settings.model.idle_timeout_desc'], en: 'Idle timeout', aliases: 'unload ttl eviction seconds memory' },
        // Cache
        { section: 'settings-cache', id: 'setting-settings-cache-enabled', labelKeys: ['settings.cache.enabled'], en: 'Enable KV cache', aliases: 'kv prefix caching prompt cache' },
        { section: 'settings-cache', id: 'settings-hot-cache-only', labelKeys: ['settings.cache.hot_cache_only'], hintKeys: ['settings.cache.hot_cache_only_hint'], en: 'Hot cache only', aliases: 'ram memory ssd spillover disk' },
        { section: 'settings-cache', id: 'settings-ssd-cache-dir', labelKeys: ['settings.cache.ssd_directory'], en: 'SSD cache directory', aliases: 'disk folder path storage kv cache' },
        // Sampling Defaults (Generation)
        { section: 'settings-generation', id: 'setting-settings-generation-max_context_window_policy', labelKeys: ['settings.generation.max_context_window_policy'], hintKeys: ['settings.generation.max_context_window_policy_hint'], en: 'Max context window policy', aliases: 'context length cap tokens limit' },
        { section: 'settings-generation', id: 'setting-settings-generation-max_context_window', labelKeys: ['settings.generation.max_context_window'], hintKeys: ['settings.generation.max_context_window_hint'], en: 'Max context window', aliases: 'context length tokens sampling' },
        { section: 'settings-generation', id: 'setting-settings-generation-max_tokens', labelKeys: ['settings.generation.max_tokens'], en: 'Max tokens', aliases: 'output length response sampling' },
        { section: 'settings-generation', id: 'setting-settings-generation-temperature', labelKeys: ['settings.generation.temperature'], hintKeys: ['settings.generation.temperature_hint'], en: 'Temperature', aliases: 'sampling randomness creativity' },
        { section: 'settings-generation', id: 'setting-settings-generation-top_p', labelKeys: ['settings.generation.top_p'], hintKeys: ['settings.generation.top_p_hint'], en: 'Top P', aliases: 'sampling nucleus probability' },
        { section: 'settings-generation', id: 'setting-settings-generation-top_k', labelKeys: ['settings.generation.top_k'], hintKeys: ['settings.generation.top_k_hint'], en: 'Top K', aliases: 'sampling tokens' },
        { section: 'settings-generation', id: 'setting-settings-generation-repetition_penalty', labelKeys: ['settings.generation.repetition_penalty'], hintKeys: ['settings.generation.repetition_penalty_hint'], en: 'Repetition penalty', aliases: 'sampling repeat penalty' },
        // MCP
        { section: 'settings-mcp', id: 'setting-settings-mcp-config_path', labelKeys: ['settings.mcp.config_path'], en: 'MCP config path', aliases: 'model context protocol configuration file json tools' },
        { section: 'settings-mcp', id: 'setting-settings-mcp-expose_tools', labelKeys: ['settings.mcp.expose_tools'], hintKeys: ['settings.mcp.expose_tools_hint'], en: 'Expose MCP tools', aliases: 'model context protocol functions tools' },
        // Usage
        { section: 'settings-usage', id: 'setting-settings-usage-history', labelKeys: ['settings.usage.history'], hintKeys: ['settings.usage.history_hint'], en: 'Usage history', aliases: 'statistics metrics requests analytics' },
        // Network
        { section: 'settings-network', id: 'settings-network-http_proxy', labelKeys: ['settings.network.http_proxy'], en: 'HTTP proxy', aliases: 'proxy connection endpoint network' },
        { section: 'settings-network', id: 'settings-network-https_proxy', labelKeys: ['settings.network.https_proxy'], en: 'HTTPS proxy', aliases: 'proxy ssl connection endpoint network' },
        { section: 'settings-network', id: 'setting-settings-network-no_proxy', labelKeys: ['settings.network.no_proxy'], hintKeys: ['settings.network.no_proxy_hint'], en: 'No proxy', aliases: 'bypass exclusions hosts network' },
        { section: 'settings-network', id: 'setting-settings-network-ca_bundle', labelKeys: ['settings.network.ca_bundle'], hintKeys: ['settings.network.ca_bundle_hint'], en: 'CA bundle', aliases: 'ssl tls certificate trust root' },
        // Advanced (6 subsections)
        { section: 'settings-advanced', subsection: 'distributed_inference', id: 'settings-distributed-inference', labelKeys: ['settings.advanced.distributed_inference_enabled', 'settings.advanced.distributed_inference'], hintKeys: ['settings.advanced.distributed_inference_hint'], en: 'Distributed inference cluster', aliases: 'cluster multi-mac tensor parallel pipeline' },
        { section: 'settings-advanced', subsection: 'performance', id: 'settings-burst-decode-mode', labelKeys: ['settings.advanced.burst_decode', 'settings.advanced.performance'], hintKeys: ['settings.advanced.burst_decode_hint'], en: 'Burst decode mode', aliases: 'performance decode speed throughput' },
        { section: 'settings-advanced', subsection: 'performance', id: 'setting-settings-advanced-preserve_mid_system_cache', labelKeys: ['settings.advanced.preserve_mid_system_cache', 'settings.advanced.performance'], hintKeys: ['settings.advanced.preserve_mid_system_cache_hint'], en: 'Preserve mid-system cache', aliases: 'prompt cache system message prefix' },
        { section: 'settings-advanced', subsection: 'performance', id: 'settings-gpu-keep-warm-window', labelKeys: ['settings.advanced.gpu_keep_warm_idle_window', 'settings.advanced.performance'], hintKeys: ['settings.advanced.gpu_keep_warm_idle_window_hint'], en: 'GPU keep warm idle window', aliases: 'metal gpu warm latency cold start' },
        { section: 'settings-advanced', subsection: 'cache', id: 'setting-settings-advanced-initial_cache_blocks', labelKeys: ['settings.advanced.initial_cache_blocks', 'settings.advanced.cache'], hintKeys: ['settings.advanced.initial_cache_blocks_hint'], en: 'Initial cache blocks', aliases: 'preallocation startup kv cache blocks' },
        { section: 'settings-advanced', subsection: 'cache', id: 'setting-settings-advanced-hot_cache_write_through', labelKeys: ['settings.advanced.hot_cache_write_through', 'settings.advanced.cache'], hintKeys: ['settings.advanced.hot_cache_write_through_hint'], en: 'Hot cache write-through', aliases: 'ssd persist kv blocks cache' },
        { section: 'settings-advanced', subsection: 'cache', id: 'setting-settings-advanced-ane_compile_cache', labelKeys: ['settings.advanced.ane_compile_cache', 'settings.advanced.cache'], hintKeys: ['settings.advanced.ane_compile_cache_hint'], en: 'ANE compile cache', aliases: 'neural engine apple silicon cache' },
        { section: 'settings-advanced', subsection: 'gdn_cache_policy', id: 'settings-gdn-snapshot-storage', labelKeys: ['settings.advanced.gdn_snapshot_storage', 'settings.advanced.gdn_cache_policy'], hintKeys: ['settings.advanced.gdn_snapshot_storage_hint'], en: 'GDN snapshot storage', aliases: 'gated delta network sidecar embedded ssd cache snapshot' },
        { section: 'settings-advanced', subsection: 'gdn_cache_policy', id: 'settings-gdn-pending-write-limit', labelKeys: ['settings.advanced.gdn_pending_write_limit', 'settings.advanced.gdn_cache_policy'], hintKeys: ['settings.advanced.gdn_pending_write_limit_hint'], en: 'GDN pending write limit', aliases: 'gated delta network ssd queue cache' },
        { section: 'settings-advanced', subsection: 'gdn_cache_policy', id: 'settings-gdn-sidecar-precision', labelKeys: ['settings.advanced.gdn_sidecar_state_precision', 'settings.advanced.gdn_cache_policy'], hintKeys: ['settings.advanced.gdn_sidecar_state_precision_hint'], en: 'GDN sidecar state precision', aliases: 'gated delta network fp32 bf16 int8 rht quantization cache' },
        { section: 'settings-advanced', subsection: 'uploads', id: 'settings-max-audio-upload-size', labelKeys: ['settings.advanced.max_audio_upload_size', 'settings.advanced.uploads'], hintKeys: ['settings.advanced.max_audio_upload_size_hint'], en: 'Max audio upload size', aliases: 'file limit mb speech whisper stt' },
        { section: 'settings-advanced', subsection: 'streaming', id: 'settings-sse-keepalive-mode', labelKeys: ['settings.advanced.sse_keepalive_mode', 'settings.advanced.streaming'], hintKeys: ['settings.advanced.sse_keepalive_mode_hint'], en: 'SSE keepalive mode', aliases: 'streaming heartbeat timeout server sent events' },
    ];

    const MODEL_SETTINGS_SEARCH_INDEX = [
        // Essentials
        { tab: 'essentials', section: 'ms-basic', labelKeys: ['modal.model_settings.model_alias'], hintKeys: ['modal.model_settings.model_alias_hint'], en: 'Model alias', aliases: 'name api id nickname' },
        { tab: 'essentials', section: 'ms-basic', labelKeys: ['modal.model_settings.model_type'], en: 'Model type override', aliases: 'llm vlm embedding reranker audio stt tts' },
        { tab: 'essentials', section: 'ms-basic', labelKeys: ['modal.model_settings.max_context_window'], hintKeys: ['modal.model_settings.embedding_context_window_hint'], en: 'Max context window', aliases: 'context length tokens' },
        { tab: 'essentials', section: 'ms-basic', labelKeys: ['modal.model_settings.ttl_seconds'], hintKeys: ['modal.model_settings.ttl_seconds_hint'], en: 'Idle timeout TTL seconds', aliases: 'unload eviction memory' },
        { tab: 'essentials', section: 'ms-basic', labelKeys: ['modal.model_settings.enable_thinking'], hintKeys: ['modal.model_settings.enable_thinking_hint'], en: 'Enable thinking reasoning', aliases: 'chain of thought cot think' },
        { tab: 'essentials', section: 'ms-state', labelKeys: ['modal.model_settings.state_favorite'], hintKeys: ['modal.model_settings.state_favorite_hint'], en: 'Favorite model', aliases: 'star bookmark' },
        { tab: 'essentials', section: 'ms-state', labelKeys: ['modal.model_settings.state_pin'], hintKeys: ['modal.model_settings.state_pin_hint'], en: 'Pin model', aliases: 'preload keep loaded memory' },
        { tab: 'essentials', section: 'ms-state', labelKeys: ['modal.model_settings.state_default'], hintKeys: ['modal.model_settings.state_default_hint'], en: 'Set as default model', aliases: 'fallback api default' },
        { tab: 'essentials', section: 'ms-generation', labelKeys: ['modal.model_settings.default_temperature'], en: 'Temperature', aliases: 'sampling randomness' },
        { tab: 'essentials', section: 'ms-generation', labelKeys: ['modal.model_settings.default_top_p'], en: 'Top P', aliases: 'sampling nucleus' },
        { tab: 'essentials', section: 'ms-generation', labelKeys: ['modal.model_settings.default_top_k'], en: 'Top K', aliases: 'sampling' },
        { tab: 'essentials', section: 'ms-generation', labelKeys: ['modal.model_settings.default_min_p'], en: 'Min P', aliases: 'sampling' },
        { tab: 'essentials', section: 'ms-generation', labelKeys: ['modal.model_settings.default_repetition_penalty'], en: 'Repetition penalty', aliases: 'sampling repeat' },
        { tab: 'essentials', section: 'ms-generation', labelKeys: ['modal.model_settings.default_presence_penalty'], en: 'Presence penalty', aliases: 'sampling penalty' },
        { tab: 'essentials', section: 'ms-generation', labelKeys: ['modal.model_settings.default_max_tokens'], en: 'Max tokens', aliases: 'output length response' },
        // Performance
        { tab: 'performance', section: 'ms-acceleration', labelKeys: ['modal.model_settings.mtp_enabled'], en: 'MTP multi-token prediction', aliases: 'speculative decoding draft speed' },
        { tab: 'performance', section: 'ms-acceleration', labelKeys: ['modal.model_settings.dflash_enabled'], en: 'DFlash speculative decoding', aliases: 'draft assistant helper speed' },
        { tab: 'performance', section: 'ms-acceleration', labelKeys: ['modal.model_settings.a8_prefill_enabled'], en: 'A8 prefill quantization', aliases: 'int8 activation prompt speed' },
        { tab: 'performance', section: 'ms-acceleration', labelKeys: ['modal.model_settings.prefill_helper_label'], en: 'Prefill accelerator helper', aliases: 'distributed cluster lan node' },
        { tab: 'performance', section: 'ms-memory', labelKeys: ['modal.model_settings.kv_cache_quantization'], en: 'KV cache quantization bits', aliases: 'kv cache fp8 int8 q8 q4 memory compression' },
        { tab: 'performance', section: 'ms-memory', labelKeys: ['modal.model_settings.turboquant_kv_enabled'], en: 'TurboQuant KV cache', aliases: 'kv cache quantization polar compression memory' },
        { tab: 'performance', section: 'ms-memory', labelKeys: ['modal.model_settings.moe_expert_offload_enabled'], en: 'MoE expert offload', aliases: 'mixture of experts ssd disk ram memory' },
        { tab: 'performance', section: 'ms-memory', labelKeys: ['modal.model_settings.gpu_power_limit'], en: 'GPU power limit watts', aliases: 'energy battery thermal cap' },
        { tab: 'performance', section: 'ms-advanced', labelKeys: ['modal.model_settings.chat_template'], en: 'Chat template', aliases: 'jinja prompt format' },
        { tab: 'performance', section: 'ms-advanced', labelKeys: ['modal.model_settings.reasoning_parser'], en: 'Reasoning parser', aliases: 'thinking parser think tags' },
        { tab: 'performance', section: 'ms-advanced', labelKeys: ['modal.model_settings.tool_call_parser'], en: 'Tool call parser', aliases: 'function calling tools' },
        { tab: 'performance', section: 'ms-advanced', labelKeys: ['modal.model_settings.lora_adapter'], en: 'LoRA adapter', aliases: 'fine-tune adapter weights' },
        { tab: 'performance', section: 'ms-advanced', labelKeys: ['modal.model_settings.external_engine'], en: 'External engine Splash Transformers', aliases: 'backend engine' },
        { tab: 'performance', section: 'ms-advanced', labelKeys: ['modal.model_settings.embedding_audio'], en: 'Embedding audio input', aliases: 'speech audio gemma' },
        // Experimental
        { tab: 'experimental', section: 'ms-experimental', labelKeys: ['modal.model_settings.qwen35_ane_prefill'], en: 'ANE prefill neural engine', aliases: 'apple neural engine qwen k2 experimental' },
        { tab: 'experimental', section: 'ms-experimental', labelKeys: ['modal.model_settings.specprefill_enabled'], en: 'SpecPrefill sparse prefill', aliases: 'kv sparse context acceleration experimental' },
        { tab: 'experimental', section: 'ms-experimental', labelKeys: ['modal.model_settings.kv_cache_pruning'], en: 'KV cache pruning eviction', aliases: 'kv memory compression experimental' },
        // Presets Drawer
        { tab: 'presets', section: 'ms-presets-drawer', labelKeys: ['modal.model_settings.profiles.section_label'], en: 'Presets templates profiles', aliases: 'preset template profile scope' },
        { tab: 'presets', section: 'ms-presets-drawer', labelKeys: ['modal.model_settings.actions.optimal'], hintKeys: ['modal.model_settings.actions.optimal_subtitle'], en: 'Apply optimal settings benchmark', aliases: 'preset benchmark optimal snapshot' },
        { tab: 'presets', section: 'ms-presets-drawer', labelKeys: ['modal.model_settings.actions.recipe'], en: 'Apply recipe JSON', aliases: 'import recipe snapshot preset' },
        { tab: 'presets', section: 'ms-presets-drawer', labelKeys: ['modal.model_settings.actions.reset'], en: 'Reset defaults', aliases: 'restore clear model settings' },
    ];
    // Log rows mounted above and below the visible ones.
    const LOG_OVERSCAN = 8;
    // Serving Stats tiles by id (see DashboardLayout.SERVING_TILE_IDS).
    const SERVING_STAT_TILES = {
        requests: { label: 'status.kpi.requests', field: 'total_requests' },
        prefill_tokens: { label: 'status.stat.total_tokens', field: 'total_prompt_tokens' },
        cached_tokens: { label: 'status.stat.cached_tokens', field: 'total_cached_tokens' },
        cache_efficiency: { label: 'status.stat.cache_efficiency', field: 'cache_efficiency', unit: '%' },
        generated_tokens: { label: 'status.stat.generated_tokens', field: 'total_completion_tokens' },
    };
    // Static class strings so Tailwind keeps them; indexed by tile count.
    // Phones pair the tiles two per row; wider screens step up to three or four.
    const SERVING_STAT_GRID_CLASSES = ['', 'grid-cols-1', 'grid-cols-2', 'grid-cols-2 lg:grid-cols-3', 'grid-cols-2 lg:grid-cols-4'];
    // Accuracy bench presets: benchmark -> samples, where 0 is the full
    // dataset. `standard` is the default selection; `full` is built from the
    // catalogue.
    const ACC_PRESETS = {
        quick: { mmlu: 100, arc_challenge: 100, gsm8k: 100 },
        standard: { mmlu: 1000, truthfulqa: 0, humaneval: 0 },
    };
    const ACC_PRESET_NAMES = ['quick', 'standard', 'full'];

    function dashboard() {
        // GridStack instance and helpers stay outside the reactive Alpine state.
        let dashGrid = null;
        let dashObserver = null;
        let dashRefitFrame = null;
        let dashRefitTimer = null;
        // Cached id->model index stays outside Alpine state while storing reactive elements.
        let cachedModelsRef = null;
        let cachedModelsLen = -1;
        let cachedModelsMap = new Map();
        const getModelsById = (models) => {
            if (!Array.isArray(models) || models.length === 0) {
                if (cachedModelsRef !== models || cachedModelsLen !== 0) {
                    cachedModelsRef = models;
                    cachedModelsLen = 0;
                    cachedModelsMap = new Map();
                }
                return cachedModelsMap;
            }
            if (models !== cachedModelsRef || models.length !== cachedModelsLen) {
                const map = new Map();
                for (let i = 0; i < models.length; i += 1) {
                    const m = models[i];
                    if (m && m.id && !map.has(m.id)) {
                        map.set(m.id, m);
                    }
                }
                cachedModelsRef = models;
                cachedModelsLen = models.length;
                cachedModelsMap = map;
            }
            return cachedModelsMap;
        };
        return {
            // Theme
            theme: localStorage.getItem(THEME_STORAGE_KEY) || 'auto',
            activeTheme: 'light', // Will be updated by applyTheme
            systemThemeListener: null,
            enhancedReadability: localStorage.getItem(ENHANCED_READABILITY_KEY) === 'on',
            // Script tests load this file without custom_theme.js, hence the fallbacks.
            customThemeGroups: window.OmlxCustomTheme?.GROUPS ?? [],
            customThemeStored: window.OmlxCustomTheme?.sanitize(window._customTheme) ?? { light: {}, dark: {} },
            customThemeDefaults: { light: {}, dark: {} },
            customThemeDraft: { light: {}, dark: {} },
            customThemeSaving: false,
            customThemeSaved: false,
            customThemeError: '',
            customThemeJson: '',
            customThemeJsonError: '',
            themeImageError: '',
            themeImageBusy: false,
            customThemeJsonCopied: false,
            customThemeJsonCopyBlocked: false,
            showCustomThemeRestoreConfirm: false,
            _customThemeSavedTimer: null,
            _customThemeJsonCopiedTimer: null,
            _customThemeReady: false,

            // Global settings section rail & live search
            settingsActiveSection: 'settings-language',
            settingsCopiedAnchor: null,
            settingsAdvancedOpen: false,
            _settingsAdvancedOpenBeforeSearch: null,
            globalSettingsSearch: '',
            globalSettingsSearchMatches: {},
            globalSettingsSearchTotalMatches: 0,
            _settingsSyncPausedUntil: 0,
            _settingsScrollWatched: false,
            _settingsKeyboardBound: false,
            // Model settings modal navigation, search, drawer, validation, and banners
            modelSettingsTab: 'essentials',
            modelSettingsSearch: '',
            modelSettingsSearchCounts: { essentials: 0, performance: 0, experimental: 0, presets: 0 },
            modelSettingsSearchTotalMatches: 0,
            presetsDrawerOpen: false,
            presetsDrawerOverlay: typeof window !== 'undefined' && typeof window.matchMedia === 'function'
                ? window.matchMedia('(max-width: 900px)').matches
                : false,
            _presetsDrawerOpener: null,
            _presetsDrawerMediaBound: false,
            modelSettingsValidation: { tab: null, field: null, message: '', elementId: null },
            modelSettingsSaveError: '',
            modelSettingsStatusBanner: { visible: false, tone: 'info', message: '' },
            dashboardStatusBanner: { visible: false, tone: 'info', message: '' },

            // Mobile menu
            mobileMenuOpen: false,

            // Main tab state (Status, Settings, or Logs)
            mainTab: 'status',

            activeTab: 'global',
            settingsDropdown: false,
            themeDropdown: false,
            tabDropdownLeft: { models: 0, settings: 0, bench: 0 },
            _tabDropdownCloseTimer: null,

            // Global settings
            mcpStatus: {
                configured: false,
                config_path: null,
                active_config_path: null,
                env_override: null,
                expose_tools: true,
                connected_count: 0,
                total_count: 0,
                tools_count: 0,
                last_error: null,
                servers: [],
                tools: [],
            },
            mcpLoading: false,
            mcpLoadFailed: false,
            mcpReloading: false,
            mcpRefreshingTools: false,
            mcpReconnecting: {},
            mcpExpandedServers: {},
            mcpError: '',
            globalSettings: {
                base_path: '',
                server: { host: '127.0.0.1', port: 8000, log_level: 'info', sse_keepalive_mode: 'chunk', burst_decode_mode: 'balanced', preserve_mid_system_cache: true, gpu_keep_warm_idle_window: 300, distributed_inference_enabled: false, distributed_inference_active: false, max_audio_upload_size: '100MB' },
                tls: { enabled: false, port: 8443, cert_file: '', key_file: '' },
                model: { model_dirs: [''], model_fallback: false, hide_helper_models: false, ollama_models_enabled: false, ollama_models_path: '', ollama_models_exists: false, lmstudio_models_enabled: false, lmstudio_models_path: '', lmstudio_models_exists: false },
                memory: { prefill_memory_guard: true, memory_guard_tier: 'balanced', memory_guard_custom_ceiling_gb: 0 },
                scheduler: { max_concurrent_requests: 8, embedding_batch_size: 32, chunked_prefill: false, prefill_priority: 'context', concurrent_priority: 'balanced' },
                cache: { enabled: true, ssd_cache_dir: '', ssd_cache_unavailable: false, ssd_cache_max_size: 'auto', hot_cache_max_size: '0', hot_cache_write_through: false, ane_compile_cache: false, initial_cache_blocks: 256, hot_cache_only: false, gdn_snapshot_storage: 'auto', gdn_ssd_split_enabled: true, gdn_ssd_pending_max_size: '512MB', gdn_sidecar_precision: 'fp32' },
                sampling: { max_context_window: 32768, max_context_window_policy: null, max_tokens: 32768, temperature: 1.0, top_p: 0.95, top_k: 0, repetition_penalty: 1.0 },
                mcp: { config_path: '', expose_tools: true },
                usage: { usage_history: true },
                logging: { save_to_disk: true },
                huggingface: { endpoint: '', hf_cache_enabled: true, hf_cache_path: '', token_set: false },
                network: { http_proxy: '', https_proxy: '', no_proxy: '', ca_bundle: '' },
                auth: { api_key_set: false, api_key: '', skip_api_key_verification: false, allow_unauthenticated_inference: false, sub_keys: [] },
                claude_code: { mode: 'cloud', opus_model: null, sonnet_model: null, haiku_model: null, desktop_enabled: false },
                integrations: {
                    copilot_model: null,
                    codex_model: null,
                    opencode_model: null,
                    openclaw_model: null,
                    hermes_model: null,
                    pi_model: null,
                    vibe_model: null,
                    dsh_model: null,
                    openclaw_tools_profile: 'full',
                    markitdown_enabled: true,
                    markitdown_expose_model: false,
                    markitdown_max_file_size_mb: 25,
                    markitdown_max_files_per_request: 5,
                    markitdown_pdf_processing_engine: 'markitdown',
                    macos_say_enabled: false,
                    web_search_provider: 'ddgs',
                    web_search_brave_api_key: '',
                    web_search_searxng_url: '',
                    web_search_ddgs_backends: '',
                    web_search_max_results: 3,
                    web_search_content_mode: 'snippet',
                    web_search_content_truncate: true,
                    web_search_content_max_chars: 20000,
                    splash_path: null,
                    splash_kv_format: 'int8',
                    splash_activations: 'bf16',
                    splash_max_memory_gb: null,
                    splash_ssd_cache_gb: null,
                    splash_sparse_kv_memory_gb: null,
                    splash_ane_prefill: true,
                    splash_max_concurrent_requests: null,
                    transformers_engine_enabled: false,
                    latest_transformers_enabled: false,
                },
                external_engines: {
                    splash: { available: false, path: null, auto_detected: null, version: null, label: null, reason: '', install_hint: '', models: [] },
                    transformers: {
                        torch_version: null,
                        restart_required: false,
                        runtime: { state: 'not_installed', version: '', download_bytes: 0, downloaded_bytes: 0, size_bytes: null, error: '', active: false },
                        latest: { state: 'not_installed', version: null, packages: [], size_bytes: null, download_bytes: 0, downloaded_bytes: 0, error: '', bundled_version: null, active_version: null, failure: '', restart_required: false },
                    },
                },
                ui: { language: 'en', dashboard_layout: null },
                idle_timeout: { idle_timeout_seconds: null },
                system: { total_memory_bytes: 0, total_memory: '', auto_model_memory: '', usable_memory_bytes: 0, usable_memory_formatted: '', memory_ceiling_bytes: 0, memory_binding_limit: 'static', ssd_total_bytes: 0, ssd_total: '' },
            },

            // Web search "Test search" button state
            webSearchTest: { running: false, ok: null, message: '' },
            // Splash launcher path row: manual entry when not detected or changed
            splashPath: { editing: false, draft: '', error: '', saving: false },
            splashOptionsError: '',
            transformersError: '',
            transformersPolling: false,
            latestTransformersPypi: null,
            // Claude Desktop gateway profile state (macOS auto-config)
            claudeDesktop: { configured: false, working: false, message: '' },
            // Engines selectable for the DDGS Custom provider (ddgs 9.14.1 text registry)
            ddgsBackendList: ['brave', 'duckduckgo', 'grokipedia', 'mojeek', 'wikipedia', 'yahoo', 'yandex'],

            // Cache slider (0-100%)
            cachePercent: 10,
            editingCache: false,
            // Hot cache slider (0-50%)
            hotCachePercent: 0,
            // Editing state for direct GB input
            editingHotCache: false,

            // Idle timeout string value for select binding (null ↔ '')
            idleTimeoutValue: '',

            // Models
            models: [],
            modelActionErrors: {},
            reloading: false,
            managerModelsLoadState: 'loading',
            managerModelsRefreshing: false,
            _managerModelsInFlight: false,
            _managerStatusRefreshing: false,
            managerModelsError: '',
            _managerRefreshSeq: 0,
            // Manager tab (Models > Manager) sort + search state.
            managerSortBy: localStorage.getItem('omlx_manager_sort_by') || MANAGER_SORT_DEFAULT.by,
            managerSortOrder: localStorage.getItem('omlx_manager_sort_order') || MANAGER_SORT_DEFAULT.order,
            managerSearch: '',

            showApiKey: false,
            revealedStoredApiKey: '',
            // Sub key management
            newSubKeyValue: '',
            newSubKeyName: '',
            showNewSubKeyForm: false,
            showNewSubKey: false,
            subKeyError: '',
            showSubKeys: {},

            // Saving state
            saving: false,
            saveSuccess: false,
            saveMessage: '',
            saveError: '',

            // Model settings modal
            showModelSettingsModal: false,
            _modelSettingsBaseline: null,
            _closingModelSettings: false,
            selectedModel: null,
            moeOffloadFit: null,
            moeOffloadFitUrl: null,
            modelSettings: {
                model_alias: '',
                additional_aliases: [],
                model_type_override: '',
                max_context_window: null,
                max_tokens: null,
                temperature: null,
                top_p: null,
                top_k: null,
                repetition_penalty: null,
                min_p: null,
                presence_penalty: null,
                force_sampling: false,
                enableToolResultLimit: false,
                max_tool_result_tokens: null,
                ctKwargEntries: [],
                is_diffusion_model: false,
                qwen35_ane_prefill_enabled: false,
                qwen35_ane_prefill_sequence_length: 2048,
                qwen35_ane_prefill_tail_padding_min_tokens: 0,
                qwen35_ane_prefill_fraction: 0.53,
                qwen35_ane_prefill_fused_down: false,
                qwen35_ane_prefill_max_layers: 64,
                qwen35_ane_prefill_dual_ane: true,
                qwen35_ane_prefill_gdn: true,
                qwen35_ane_prefill_gdn_fraction: 0.5,
                qwen35_ane_prefill_gdn_max_layers: 48,
                qwen35_ane_prefill_cpu_enabled: false,
                qwen35_ane_prefill_cpu_fraction: 0.135,
                qwen35_ane_prefill_cpu_down_fraction: 0,
                qwen35_ane_prefill_cpu_gdn_fraction: 0,
                qwen35_ane_prefill_cpu_threads: 8,
                qwen35_ane_prefill_cpu_shared_resource: true,
                moe_expert_offload_enabled: false,
                moe_expert_offload_resident_fraction: 0.25,
                a8_prefill_enabled: false,
                a8_prefill_min_tokens: 128,
                external_engine: '',
                external_engines: [],
                model_format: null,
                trust_remote_code: false,
                embedding_audio_enabled: false,
                embedding_audio_max_seconds: null,
            },
            savingModelSettings: false,
            settingsApply: { open: false, mode: 'optimal', phase: 'input', recipeText: '', result: null, candidates: null, error: '' },
            importingMtplx: false,
            loadingGenDefaults: false,
            reasoningParsers: [],
            loraAdapters: [],
            aneTuning: {
                tuningId: null,
                modelId: null,
                running: false,
                cancelling: false,
                applying: false,
                applied: false,
                total: 0,
                status: null,
                error: '',
            },
            aneTuningOverrides: {
                allowCpu: true,
                allowCpuGate: true,
                allowCpuDown: true,
                allowAneGdn: true,
                allowCpuGdn: true,
                allowCpuSharedResource: true,
            },
            _aneTuningPollTimer: null,
            // Prefill Accelerator: paired Macs that can help the open model,
            // and its helper status (polled while the modal is open).
            prefillHelper: { modelId: null, candidates: [], loading: false, status: null, busy: false, original: null, applied: false },
            _prefillHelperPollTimer: null,
            // Set while this Mac runs another Mac's prefill helper.
            prefillLending: null,

            // Profile / template / preset state
            profiles: [],                // per-model profiles for selectedModel
            templates: [],               // global templates
            presets: [],                 // curated presets (bundled + remote refresh)
            profileFields: { universal: [], model_specific: [] },  // loaded from /api/profile-fields
            profileScope: 'model',       // 'preset' | 'global' | 'model'
            refreshingPresets: false,
            activeProfileName: null,     // currently-active profile for the form
            profilesDrift: false,        // true if form values differ from active profile
            _applySeq: 0,               // monotonic counter for apply race guard
            profileError: '',
            showNewProfileForm: false,
            newProfile: { display_name: '', api_name: '', api_name_touched: false, description: '', also_as_template: false },
            showNewTemplateForm: false,
            newTemplate: { name: '', display_name: '', description: '' },
            editingProfile: null,        // profile name being edited inline
            editingTemplate: null,       // template name being edited inline
            profileDeleteConfirm: null,
            templateDeleteConfirm: null,

            // Status tab state
            stats: {
                total_prompt_tokens: 0,
                total_completion_tokens: 0,
                total_cached_tokens: 0,
                cache_efficiency: 0.0,
                avg_prefill_tps: 0.0,
                avg_generation_tps: 0.0,
                total_requests: 0,
                scheme: 'http',
                host: '127.0.0.1',
                port: 8000,
                api_key_set: false,
                engines: {},
                custom_kernels: null,
                active_models: {
                    models: [],
                    model_memory_used: 0,
                    model_memory_max: 0,
                    memory_pressure: {
                        enabled: false,
                        current_bytes: 0,
                        soft_bytes: 0,
                        hard_bytes: 0,
                        pressure_level: 'ok',
                    },
                    total_active_requests: 0,
                    total_waiting_requests: 0,
                },
                runtime_cache: {
                    base_path: '',
                    ssd_cache_dir: '',
                    ssd_cache_unavailable: false,
                    response_state_dir: '',
                    models: [],
                    total_num_files: 0,
                    total_size_bytes: 0,
                    effective_block_sizes: [],
                    hot_cache_size_bytes: 0,
                    hot_cache_entries: 0,
                    hot_cache_max_bytes: 0,
                    disk_max_bytes: 0,
                },
            },
            alltimeStats: {
                total_prompt_tokens: 0,
                total_completion_tokens: 0,
                total_cached_tokens: 0,
                cache_efficiency: 0.0,
                avg_prefill_tps: 0.0,
                avg_generation_tps: 0.0,
                total_requests: 0,
            },
            statsStale: false,
            statsError: '',
            // Server connectivity info (from /admin/api/server-info)
            serverAliases: [],
            selectedAlias: '',

            // Server-restart state machine (driven by Settings > Server > Restart).
            // status transitions: idle → restarting → waiting → idle (success)
            //                   |                   |
            //                   |                   └─→ error (timeout / non-200)
            //                   └─→ unsupported (no menubar supervisor)
            //                   └─→ error (POST failed)
            restartServer: {
                status: 'idle',
                message: '',
            },

            statsScope: 'session',
            statsNumberScale: window.omlxCount?.scale?.() || 'compact',
            // Dashboard block layout (see dashboard_layout.js)
            dashLayout: null,
            dashDraft: null,
            dashEditing: false,
            dashSaving: false,
            dashSaveError: '',
            dashPlacedIds: [],
            dashEditAvailable: true,
            dashTilePickerOpen: false,
            dashTileDragId: null,
            dashLayoutRevision: 0,
            dashAnnouncement: '',
            selectedStatsModel: '',
            showClearStatsConfirm: false,
            showClearAlltimeConfirm: false,
            showClearSsdCacheConfirm: false,
            showClearHotCacheConfirm: false,
            _statsRefreshTimer: null,

            // Log viewer state
            logContent: '',
            logView: 'table',        // 'table' (records) or 'raw' (the text as served)
            logRows: [],
            logSelectedKey: '',
            logScrollTop: 0,
            logViewportHeight: 600,
            logRowHeight: 30,
            _logRecords: [],
            logLines: 500,
            logRefreshInterval: 5,  // seconds, 0 = disabled
            logAutoRefresh: false,
            logAutoScroll: true,
            logLoading: false,
            logError: '',
            logActionError: '',
            logFile: 'server.log',
            logAvailableFiles: ['server.log'],
            logTotalLines: 0,
            logLastUpdated: '',
            logMinLevel: 'TRACE',
            logSearch: '',
            logDownloading: false,
            logExporting: false,
            _logRefreshTimer: null,
            _logInFlight: false,
            _logRequestSeq: 0,
            _logEtag: null,
            _logEtagKey: '',
            _logAnnounceTimer: null,
            _logDetailFocus: null,
            _logProgrammaticScroll: false,
            _logProgrammaticScrollTop: null,

            // Models sub-tab state
            modelsTab: 'manager',
            modelsDropdown: false,

            // HF Mirror settings modal
            showHfMirrorModal: false,
            hfMirrorEndpoint: '',
            hfMirrorSaving: false,
            hfTokenInput: '',

            // Update check state
            updateAvailable: false,
            latestVersion: null,
            releaseUrl: null,
            _updateCheckTimer: null,

            // HF Downloader state
            hfRepoId: '',
            hfToken: '',
            hfDownloading: false,
            hfTasks: [],
            hfDiskFree: null,
            hfDiskReserved: 0,
            queueRemoveMenuTaskId: null,
            hfModels: [],
            hfError: '',
            hfSuccess: '',
            hfTokenInvalid: false,
            _hfRefreshTimer: null,
            hfDeleteConfirm: null,
            deletingModels: {},
            _timedErrorTimers: {},
            // Lowercased repo ID -> {files, size} from the last update check.
            hfUpdates: {},
            hfUpdatesChecking: false,
            hfUpdatesStatus: '',

            // Recommended models state
            hfRecommended: { trending: [], popular: [] },
            hfRecommendedLoaded: false,
            hfRecommendedLoading: false,
            hfRecommendedTab: 'trending',
            // Downloader repo filter: 'mlx', 'gguf' or 'all'.
            hfModelFormat: ['mlx', 'gguf', 'all'].includes(localStorage.getItem('hfModelFormat'))
                ? localStorage.getItem('hfModelFormat') : 'mlx',

            // Pagination state
            hfPage: { trending: 1, popular: 1, search: 1 },
            hfPageSize: 10,

            // Search state
            hfSearchQuery: '',
            hfSearchSort: 'downloads',
            hfSearchResults: [],
            hfSearchLoading: false,
            hfSearchLoaded: false,
            hfSearchDebounceTimer: null,
            // Search filters
            hfSearchFiltersOpen: false,
            hfSearchMinParams: '',
            hfSearchMaxParams: '',
            hfSearchMaxSize: '',
            hfSearchMinSize: '',
            hfSearchCapabilities: [],
            // Table sort state for Browse Models
            hfTableSort: 'downloads',
            hfTableSortDir: 'desc',

            // Computed: check if any filters are active
            get hfSearchFiltersActive() {
                return Boolean(this.hfSearchMinParams || this.hfSearchMaxParams || this.hfSearchMaxSize || this.hfSearchMinSize || this.hfSearchCapabilities.length > 0);
            },

            // Search history
            hfSearchHistory: JSON.parse(localStorage.getItem('hfSearchHistory') || '[]'),
            hfSearchHistoryOpen: false,

            // Model detail modal
            hfModelDetail: null,
            hfModelDetailLoading: false,
            hfDetailTab: 'card',
            hfSaveTokenToSettings: false,
            // File name -> picked for download, for the detail modal's Files tab.
            hfSelectedFiles: {},

            // Recommended (hardware-aware oQ picks) state
            recommendations: null,
            recommendationsLoading: false,
            recommendationsError: '',
            recommendationsApplying: false,
            // null follows the default: open unless the Mac has 16 GB or less.
            recommendationsUnlockOpen: null,

            // First-run banner. Only shown when the first model list was empty;
            // dismissing hides it until the next page load.
            onboardingStartedEmpty: false,
            onboardingDismissed: false,
            onboardingReadyDismissed: false,

            // Native Metal kernel warning banner (dismissible per session).
            kernelWarningDismissed: false,
            kernelFixCopied: false,

            // ModelScope Downloader state
            downloaderSource: 'hf',
            msAvailable: null,
            msRepoId: '',
            msToken: '',
            msDownloading: false,
            msTasks: [],
            msDiskFree: null,
            msDiskReserved: 0,
            msError: '',
            msSuccess: '',
            _msRefreshTimer: null,

            // MS Recommended models state
            msRecommended: { trending: [], popular: [] },
            msRecommendedLoaded: false,
            msRecommendedLoading: false,
            msRecommendedTab: 'trending',
            msMlxOnly: true,

            // MS Pagination state
            msPage: { trending: 1, popular: 1, search: 1 },
            msPageSize: 10,

            // MS Search state
            msSearchQuery: '',
            msSearchSort: 'trending',
            msSearchResults: [],
            msSearchLoading: false,
            msSearchLoaded: false,
            msSearchCapabilities: [],
            msSearchHistory: JSON.parse(localStorage.getItem('msSearchHistory') || '[]'),
            msSearchHistoryOpen: false,
            msSearchDebounceTimer: null,

            // MS Model detail modal
            msModelDetail: null,
            msModelDetailLoading: false,

            // oQ / GoMLX Quantizer state
            quantFormat: 'oq',
            symPreset: 'w6s',
            symPresets: [],
            symHadamard: true,
            symMseClip: true,
            symQuantizeExperts: false,
            symHessianRefine: false,
            oqModels: [],
            oqAllModels: [],
            oqModelsLoaded: false,
            oqModelsLoading: false,
            oqModelsError: '',
            oqSelectedModelPath: '',
            oqLevel: 4,
            oqStarting: false,
            oqAllowLowMemory: false,
            oqTasks: [],
            oqTasksError: '',
            oqBusyTasks: {},
            oqError: '',
            oqSuccess: '',
            _oqRefreshTimer: null,
            // oQ Advanced Settings
            oqAdvancedOpen: false,
            oqTextOnly: false,
            oqDtype: 'bfloat16',
            oqSensitivityModelPath: '',
            oqPreserveMtp: false,
            oqPreserveNgram: false,
            oqMtpAssistantPath: '',
            oqEnhanced: false,
            oqHadamard: false,
            oqeReuseImatrixCache: true,
            oqeImatrixCachePath: '',
            oqeStrictImatrix: false,

            // oQ Uploader state
            uploadHfUsername: '',
            uploadHfOrgs: [],
            uploadHfNamespace: '',
            uploadTokenValidated: false,
            uploadOqModels: [],
            uploadAllModels: [],
            uploadOqModelsLoaded: false,
            uploadModelsLoading: false,
            uploadModelsError: '',
            uploadTasks: [],
            uploadTasksError: '',
            uploadBusyTasks: {},
            uploadError: '',
            uploadSuccess: '',
            _uploadRefreshTimer: null,
            // Upload modal
            uploadModalOpen: false,
            uploadModalModelPath: '',
            uploadModalModelName: '',
            uploadModalRepoId: '',
            uploadReadmeSource: '',
            uploadAutoReadme: true,
            uploadRedownloadNotice: false,
            uploadPrivate: false,
            uploadStarting: false,

            // Benchmark state
            benchModelId: '',
            benchContextProfile: 'code_python',
            benchAlignPromptToAne: false,
            benchPromptLengths: { 1024: true, 4096: true, 8192: false, 16384: false, 32768: false, 65536: false, 131072: false, 200000: false },
            benchBatchSizes: { 2: true, 4: true, 8: false },
            benchForceLmEngine: false,
            benchAdvancedOptionsOpen: false,
            benchExternalEnabled: false,
            // Shared external endpoint settings (persisted in localStorage,
            // used by both the throughput and accuracy bench tabs)
            externalBaseUrl: localStorage.getItem('omlx_bench_external_base_url') || '',
            externalApiKey: localStorage.getItem('omlx_bench_external_api_key') || '',
            externalModel: localStorage.getItem('omlx_bench_external_model') || '',
            // { base_url, model } snapshot of the current run when external
            // (no API key — used for the text export header)
            benchRunExternal: null,
            benchRunning: false,
            benchBenchId: null,
            benchCancelling: false,
            benchCancelPending: false,
            benchProgress: null,
            benchSingleResults: [],
            benchBatchResults: [],
            benchError: '',
            benchEventSource: null,
            benchShowMetrics: false,
            benchShowText: false,
            benchCopied: false,
            benchTip: null,
            benchDeviceInfo: null,
            benchUploadResults: [],
            benchUploadDone: null,
            benchUploading: false,
            benchUploadSkipped: null,  // { reason, features } from the upload_skipped event
            benchUploadFlags: [],      // [{key, label}] acceleration active during the run
            benchDrafter: null,
            benchUnattached: [],
            // { bench_id, model_id } when the server reports a running bench
            // that is NOT the one this tab is displaying. Drives the "another
            // bench is running" banner.
            benchOtherActive: null,
            benchQueue: [],
            // One follow loop at a time; a second would double-poll.
            benchFollowing: false,
            // Config of the run on screen; the form may already describe a queued one.
            benchRun: null,
            benchCompleted: [],
            throughputWindowMs: 5 * 60 * 1000,
            avgGenTps: 0,
            avgPrefillTps: 0,

            // Bench sub-tab & dropdown
            benchTab: 'throughput',
            benchDropdown: false,

            // Context benchmark state
            ctxBenchModelId: '',
            ctxBenchTarget: 131072,
            ctxBenchRunning: false,
            ctxBenchBenchId: null,
            ctxBenchCancelling: false,
            ctxBenchCancelPending: false,
            ctxBenchProgress: null,   // { phase, progress, message }
            ctxBenchResult: null,
            ctxBenchError: '',
            ctxBenchEventSource: null,

            // Accuracy benchmark state
            accModelId: '',
            accBenchmarks: { mmlu: true, mmlu_pro: false, kmmlu: false, cmmlu: false, jmmlu: false, hellaswag: false, truthfulqa: true, arc_challenge: false, winogrande: false, gsm8k: false, mathqa: false, humaneval: true, mbpp: false, livecodebench: false, bbq: false, safetybench: false },
            accSampleSizes: { mmlu: 1000, mmlu_pro: 300, kmmlu: 300, cmmlu: 300, jmmlu: 300, hellaswag: 200, truthfulqa: 0, arc_challenge: 300, winogrande: 300, gsm8k: 100, mathqa: 300, humaneval: 0, mbpp: 200, livecodebench: 100, bbq: 300, safetybench: 300 },
            accBenchmarkGroups: [
                {
                    key: 'knowledge',
                    name: window.t('acc_bench.benchmarks.group_knowledge'),
                    desc: window.t('acc_bench.benchmarks.group_knowledge_desc'),
                    benchmarks: [
                        { key: 'mmlu', label: 'MMLU', desc: window.t('acc_bench.benchmarks.mmlu_desc'), fullSize: 14042, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'mmlu_pro', label: 'MMLU-Pro', desc: window.t('acc_bench.benchmarks.mmlu_pro_desc'), fullSize: 12032, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'kmmlu', label: 'KMMLU', desc: '한국어 지식 · 45 과목', fullSize: 35030, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'cmmlu', label: 'CMMLU', desc: '中文知识 · 67 科目', fullSize: 11582, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'jmmlu', label: 'JMMLU', desc: '日本語知識 · 112 科目', fullSize: 7536, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                    ],
                },
                {
                    key: 'commonsense',
                    name: window.t('acc_bench.benchmarks.group_commonsense'),
                    desc: window.t('acc_bench.benchmarks.group_commonsense_desc'),
                    benchmarks: [
                        { key: 'hellaswag', label: 'HellaSwag', desc: window.t('acc_bench.benchmarks.hellaswag_desc'), fullSize: 10042, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'arc_challenge', label: 'ARC-C', desc: window.t('acc_bench.benchmarks.arc_desc'), fullSize: 1172, sizes: [30, 50, 100, 200, 300] },
                        { key: 'winogrande', label: 'Winogrande', desc: window.t('acc_bench.benchmarks.winogrande_desc'), fullSize: 1267, sizes: [30, 50, 100, 200, 300] },
                        { key: 'truthfulqa', label: 'TruthfulQA', desc: window.t('acc_bench.benchmarks.truthfulqa_desc'), fullSize: 817, sizes: [30, 50, 100, 200, 300] },
                    ],
                },
                {
                    key: 'math',
                    name: window.t('acc_bench.benchmarks.group_math'),
                    desc: window.t('acc_bench.benchmarks.group_math_desc'),
                    benchmarks: [
                        { key: 'gsm8k', label: 'GSM8K', desc: window.t('acc_bench.benchmarks.gsm8k_desc'), fullSize: 1319, sizes: [30, 50, 100, 200, 300] },
                        { key: 'mathqa', label: 'MathQA', desc: window.t('acc_bench.benchmarks.mathqa_desc'), fullSize: 2985, sizes: [30, 50, 100, 200, 300, 500, 1000] },
                    ],
                },
                {
                    key: 'coding',
                    name: window.t('acc_bench.benchmarks.group_coding'),
                    desc: window.t('acc_bench.benchmarks.group_coding_desc'),
                    benchmarks: [
                        { key: 'humaneval', label: 'HumanEval', desc: window.t('acc_bench.benchmarks.humaneval_desc'), fullSize: 164, sizes: [30, 50, 100] },
                        { key: 'mbpp', label: 'MBPP', desc: window.t('acc_bench.benchmarks.mbpp_desc'), fullSize: 500, sizes: [30, 50, 100, 200, 300] },
                        { key: 'livecodebench', label: 'LiveCodeBench', desc: window.t('acc_bench.benchmarks.livecodebench_desc'), fullSize: 1055, sizes: [30, 50, 100, 200, 300] },
                    ],
                },
                {
                    key: 'safety',
                    name: window.t('acc_bench.benchmarks.group_safety'),
                    desc: window.t('acc_bench.benchmarks.group_safety_desc'),
                    benchmarks: [
                        { key: 'bbq', label: 'BBQ', desc: window.t('acc_bench.benchmarks.bbq_desc'), fullSize: 10864, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'safetybench', label: 'SafetyBench', desc: window.t('acc_bench.benchmarks.safetybench_desc'), fullSize: 11435, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                    ],
                },
            ],
            accBatchSize: 1,
            accEnableThinking: false,
            accSamplingProfile: 'deterministic',
            accAdvancedOptionsOpen: false,
            accExternalEnabled: false,
            // Provider-specific JSON is intentionally session-only.
            accExternalExtraBody: '',
            // Accuracy-only max_tokens floor; persisted like the shared
            // endpoint settings because it is a simple number the user sets
            // once per endpoint (thinking models need a larger budget).
            accExternalMaxTokens: localStorage.getItem('omlx_acc_external_max_tokens') || '',
            // Local runs: session-only, since a larger limit makes runs much longer.
            accMaxTokens: '',
            accRunning: false,
            accCancelling: false,
            _managerStatusTimer: null,
            benchConfirm: null,      // 'throughput' | 'accuracy' | 'context' while asking
            accCurrentModel: '',
            accCurrentBenchId: null,
            accProgress: null,
            accAllResults: [],   // accumulated across all models
            accQueue: [],        // server queue mirror
            accError: '',
            accEventSource: null,
            accShowText: false,
            accCopied: false,
            telemetryPaused: window.omlxCommon?.isTelemetryPaused?.() || false,
            telemetryRefreshing: false,
            _statsLoadedOnce: false,
            _unsubscribeTelemetryPause: null,

            async init() {
                // Apply theme
                this.applyTheme();
                this.applyTabStateFromUrl();
                localStorage.removeItem('omlx-hf-upload-token');

                this.telemetryPaused = window.omlxCommon?.isTelemetryPaused?.() || false;
                if (!this._unsubscribeTelemetryPause && window.omlxCommon?.onTelemetryPauseChange) {
                    this._unsubscribeTelemetryPause = window.omlxCommon.onTelemetryPauseChange((paused) => {
                        this.syncTelemetryPaused(paused);
                    });
                }

                await Promise.all([
                    this.loadGlobalSettings(),
                    this.loadModels(),
                    this.loadServerInfo(),
                    this.loadProfileFields(),
                    this.loadPresets(),
                    this.checkForUpdate()
                ]);

                this.fetchClaudeDesktopStatus();

                this.startUpdateCheckTimer();
                this.pollPrefillLending();

                this.onboardingStartedEmpty = !this.hasUserModels;
                if (this.onboardingStartedEmpty
                    && !new URLSearchParams(window.location.search).has('source')) {
                    this.downloaderSource = 'recommended';
                }

                await this.handleMainTabChange(this.mainTab);
                this.settingsScrollToHash();
                this.bindSettingsSearchShortcuts();

                // Watch for main tab changes to manage refresh timers
                this.$watch('mainTab', (value) => {
                    this.handleMainTabChange(value);
                });

                this.$watch('globalSettings.server.host', (value) => {
                    if (!this.isLoopbackBindHost(value)) {
                        this.globalSettings.auth.skip_api_key_verification = false;
                    }
                });

                // When the user returns to this browser tab after looking
                // elsewhere, re-check whether a different bench just started
                // in another tab. Fires the banner without requiring an
                // in-app tab switch.
                document.addEventListener('visibilitychange', () => {
                    if (document.visibilityState !== 'visible') return;
                    if (this.mainTab === 'bench' && this.benchTab === 'throughput') {
                        this.loadBenchState();
                    }
                });

                this.$watch('hfModelFormat', (value) => {
                    localStorage.setItem('hfModelFormat', value);
                    this._resetHubBrowseFilter('hf');
                });

                this.$watch('msMlxOnly', () => this._resetHubBrowseFilter('ms'));

                window.addEventListener('popstate', async () => {
                    const target = this.tabTargetFromUrl(new URLSearchParams(window.location.search));
                    const staysOnGlobalSettings = target.mainTab === 'settings' && target.activeTab === 'global';
                    if (!staysOnGlobalSettings && !(await this.confirmLeaveGlobalSettings())) {
                        this.syncTabStateToUrl();
                        return;
                    }
                    this.applyTabStateFromUrl();
                    this.settingsScrollToHash();
                });

                window.addEventListener('focus', () => this.refreshOpenModelSettings());

                this._handleBeforeUnload = (event) => {
                    if (!this.globalSettingsDirty && !(this.showModelSettingsModal && this.modelSettingsDirty)) return;
                    event.preventDefault();
                    event.returnValue = '';
                };
                window.addEventListener('beforeunload', this._handleBeforeUnload);

                // Pause polling when tab is hidden to reduce server load
                document.addEventListener('visibilitychange', () => {
                    if (document.hidden) {
                        this.stopStatsRefresh();
                        this.stopLogRefresh();
                        this.stopOQRefresh();
                        this.stopUploadRefresh();
                    } else if (this.mainTab === 'status') {
                        if (!this.isTelemetryPaused()) {
                            this.loadStats();
                            this.startStatsRefresh();
                        }
                    } else if (this.mainTab === 'logs') {
                        this.loadLogs();
                        this.startLogRefresh();
                    } else if (this.mainTab === 'models') {
                        if (this.oqTasks.some(t => ['pending', 'loading', 'quantizing', 'saving'].includes(t.status))) {
                            this.loadOQTasks();
                            this.startOQRefresh();
                        }
                        if (this.uploadTasks.some(t => ['pending', 'uploading'].includes(t.status))) {
                            this.loadUploadTasks();
                            this.startUploadRefresh();
                        }
                    }
                });
            },

            async handleMainTabChange(value) {
                if (value === 'status') {
                    if (!this.isTelemetryPaused() || !this._statsLoadedOnce) {
                        await this.loadStats();
                        this._statsLoadedOnce = true;
                    }
                    if (!this.isTelemetryPaused()) {
                        this.startStatsRefresh();
                    }
                    this.$nextTick(() => this.ensureDashboardGrid());
                } else {
                    this.stopStatsRefresh();
                }
                if (value === 'logs') {
                    await this.loadLogs();
                    this.startLogRefresh();
                } else {
                    this.stopLogRefresh();
                }
                if (value === 'models') {
                    const loads = [
                        this.refreshManagerModels({ silent: this.unifiedManagerModels.length > 0 }),
                        this.loadHFTasks(),
                        this.loadOQTasks(),
                    ];
                    this.startManagerStatusRefresh();
                    if (this.modelsTab === 'downloader' && !this.hfRecommendedLoaded) {
                        loads.push(this.loadRecommendedModels());
                    }
                    if (this.modelsTab === 'downloader' && this.downloaderSource === 'recommended') {
                        loads.push(this.loadRecommendations());
                    }
                    if (this.modelsTab === 'quantizer') {
                        loads.push(this.loadOQModels());
                    }
                    if (this.modelsTab === 'uploader' && !this.uploadTokenValidated) {
                        loads.push(this.validateUploadToken());
                    }
                    if (this.modelsTab === 'uploader' || this.uploadTasks.some(t => ['pending', 'uploading'].includes(t.status))) {
                        loads.push(this.loadUploadTasks());
                    }
                    loads.push(this.msAvailable ? this.loadMSTasks() : this.initMsDownloader());
                    await Promise.all(loads);
                    const hasActive = this.hfTasks.some(t =>
                        t.status === 'pending' || t.status === 'downloading');
                    if (hasActive) this.startHFRefresh();
                    const hasMsActive = this.msTasks.some(t =>
                        t.status === 'pending' || t.status === 'downloading');
                    if (hasMsActive) this.startMSRefresh();
                    const hasOqActive = this.oqTasks.some(t =>
                        ['pending', 'loading', 'quantizing', 'saving'].includes(t.status));
                    if (hasOqActive) this.startOQRefresh();
                    const hasUploadActive = this.uploadTasks.some(t =>
                        ['pending', 'uploading'].includes(t.status));
                    if (hasUploadActive) this.startUploadRefresh();
                } else {
                    this.stopHFRefresh();
                    this.stopMSRefresh();
                    this.stopOQRefresh();
                    this.stopUploadRefresh();
                    this.stopManagerStatusRefresh();
                }
                if (value === 'bench') {
                    if (!this.benchDeviceInfo) await this.loadBenchDeviceInfo();
                    await this.loadBenchState();
                    await this.loadAccState();
                    await this.loadCtxBenchState();
                }
                // The first-run banner shows download progress on the dashboard.
                if (value === 'status' && this.onboardingStartedEmpty) {
                    await this.loadHFTasks();
                    if (this.onboardingTask) this.startHFRefresh();
                }
            },

            tabTargetFromUrl(params) {
                const mainTab = params.get('tab');
                const settingsTab = params.get('settingsTab');
                const section = window.location.hash.slice(1);
                if (settingsTab === 'models' && (!mainTab || mainTab === 'settings')) {
                    return {
                        mainTab: 'models',
                        activeTab: 'global',
                        section: '',
                        legacySettingsModels: true,
                    };
                }
                // A section anchor opens global settings unless the URL names another tab.
                if (SETTINGS_SECTION_ID.test(section) && (!mainTab || mainTab === 'settings')) {
                    return {
                        mainTab: 'settings',
                        activeTab: 'global',
                        section,
                        legacySettingsModels: false,
                    };
                }
                return {
                    mainTab: DASHBOARD_MAIN_TABS.has(mainTab) ? mainTab : 'status',
                    activeTab: DASHBOARD_SETTINGS_TABS.has(settingsTab) ? settingsTab : 'global',
                    section: '',
                    legacySettingsModels: false,
                };
            },

            applyTabStateFromUrl() {
                const params = new URLSearchParams(window.location.search);
                const target = this.tabTargetFromUrl(params);
                const modelsTab = params.get('modelsTab');
                const benchTab = params.get('benchTab');

                this.mainTab = target.mainTab;
                this.activeTab = target.activeTab;
                if (target.section) this.settingsActiveSection = target.section;
                if (target.legacySettingsModels) {
                    this.modelsTab = 'manager';
                    this.benchTab = DASHBOARD_BENCH_TABS.has(benchTab) ? benchTab : 'throughput';
                    const source = params.get('source');
                    if (DASHBOARD_DOWNLOADER_SOURCES.has(source)) this.downloaderSource = source;
                    this.syncTabStateToUrl();
                    return;
                }
                if (this.activeTab === 'theme') this.initCustomThemeEditor();
                this.modelsTab = DASHBOARD_MODELS_TABS.has(modelsTab) ? modelsTab : 'manager';
                this.benchTab = DASHBOARD_BENCH_TABS.has(benchTab) ? benchTab : 'throughput';
                const source = params.get('source');
                if (DASHBOARD_DOWNLOADER_SOURCES.has(source)) this.downloaderSource = source;
            },

            syncTabStateToUrl() {
                const url = new URL(window.location.href);
                url.searchParams.set('tab', this.mainTab);

                if (this.mainTab === 'settings') {
                    url.searchParams.set('settingsTab', this.activeTab);
                } else {
                    url.searchParams.delete('settingsTab');
                }

                if (this.mainTab === 'models') {
                    url.searchParams.set('modelsTab', this.modelsTab);
                } else {
                    url.searchParams.delete('modelsTab');
                }

                if (this.mainTab === 'models' && this.modelsTab === 'downloader') {
                    url.searchParams.set('source', this.downloaderSource);
                } else {
                    url.searchParams.delete('source');
                }

                if (this.mainTab === 'bench') {
                    url.searchParams.set('benchTab', this.benchTab);
                } else {
                    url.searchParams.delete('benchTab');
                }

                // A section anchor outlives a tab change otherwise, and a reload
                // would then jump back to settings.
                if (!(this.mainTab === 'settings' && this.activeTab === 'global'
                    && SETTINGS_SECTION_ID.test(url.hash.slice(1)))) {
                    url.hash = '';
                }

                window.history.replaceState({}, '', url);
            },

            async setMainTab(tab) {
                if (!DASHBOARD_MAIN_TABS.has(tab)) return;
                if (tab === 'cluster' && !this.globalSettings.server.distributed_inference_active) return;
                if (tab === this.mainTab) return;
                if (this.mainTab === 'settings' && this.activeTab === 'global' && this.globalSettingsDirty) {
                    if (!(await this.confirmLeaveGlobalSettings())) return;
                }
                this.mainTab = tab;
                this.syncTabStateToUrl();
            },

            activeMainTabTitle() {
                const keys = {
                    status: 'navbar.tab.status',
                    cluster: 'navbar.tab.cluster',
                    models: 'navbar.tab.models',
                    settings: 'navbar.tab.settings',
                    logs: 'navbar.tab.logs',
                    bench: 'navbar.tab.bench',
                };
                return window.t(keys[this.mainTab] || 'navbar.tab.status');
            },

            ensureOverlayDismissible() {
                if (this._overlayEscapeRegistered || !window.omlxMenuTooltip) return;
                this._overlayEscapeRegistered = true;
                window.omlxMenuTooltip.registerDismissible(() => {
                    let dismissed = false;
                    if (this.tip.visible) {
                        this.hideTip(true);
                        dismissed = true;
                    }
                    if (this.benchTip) {
                        this.benchTip = null;
                        dismissed = true;
                    }
                    if (this.modelsDropdown || this.settingsDropdown || this.benchDropdown) {
                        this.closeTabDropdowns(false);
                        dismissed = true;
                    }
                    if (this.themeDropdown) {
                        this.closeThemeDropdown(false);
                        dismissed = true;
                    }
                    return dismissed;
                });
            },

            openTabDropdown(name, triggerEl, focusPos = false) {
                this.ensureOverlayDismissible();
                this.cancelCloseTabDropdown();
                const pill = triggerEl?.closest('[data-nav-pill]');
                if (pill && triggerEl) {
                    const pillRect = pill.getBoundingClientRect();
                    const triggerRect = triggerEl.getBoundingClientRect();
                    this.tabDropdownLeft[name] = triggerRect.left - pillRect.left + triggerRect.width / 2;
                }
                this.modelsDropdown = name === 'models';
                this.settingsDropdown = name === 'settings';
                this.benchDropdown = name === 'bench';
                if (focusPos) {
                    const position = focusPos === 'last' ? 'last' : 'first';
                    this.$nextTick(() => {
                        window.omlxMenuTooltip?.focusMenuItem(`${name}-dropdown-menu`, position);
                    });
                }
            },

            scheduleCloseTabDropdown(name) {
                this.cancelCloseTabDropdown();
                this._tabDropdownCloseTimer = setTimeout(() => {
                    this[`${name}Dropdown`] = false;
                }, 150);
            },

            cancelCloseTabDropdown() {
                if (this._tabDropdownCloseTimer) {
                    clearTimeout(this._tabDropdownCloseTimer);
                    this._tabDropdownCloseTimer = null;
                }
            },

            closeTabDropdowns(restoreFocus = false) {
                this.cancelCloseTabDropdown();
                const openName = this.modelsDropdown ? 'models'
                    : this.settingsDropdown ? 'settings'
                    : this.benchDropdown ? 'bench' : null;
                this.modelsDropdown = this.settingsDropdown = this.benchDropdown = false;
                if (restoreFocus && openName) {
                    const trigger = document.getElementById(`tab-${openName}`);
                    if (trigger) trigger.focus();
                }
            },

            handleNavMenuTriggerKeydown(event, name) {
                window.omlxMenuTooltip?.handleMenuTriggerKeydown(event, {
                    isOpen: () => Boolean(this[`${name}Dropdown`]),
                    open: (focusPos) => this.openTabDropdown(name, event.currentTarget, focusPos),
                    close: (restoreFocus) => this.closeTabDropdowns(restoreFocus),
                });
            },

            openThemeDropdown(focusPos = false) {
                this.ensureOverlayDismissible();
                this.cancelCloseThemeDropdown();
                this.themeDropdown = true;
                if (focusPos) {
                    const position = focusPos === 'last' ? 'last' : 'first';
                    this.$nextTick(() => {
                        window.omlxMenuTooltip?.focusMenuItem('dashboard-theme-menu', position);
                    });
                }
            },

            toggleThemeDropdown() {
                if (this.themeDropdown) {
                    this.closeThemeDropdown(false);
                } else {
                    this.openThemeDropdown(false);
                }
            },

            cancelCloseThemeDropdown() {
                if (this._themeDropdownCloseTimer) {
                    clearTimeout(this._themeDropdownCloseTimer);
                    this._themeDropdownCloseTimer = null;
                }
            },

            closeThemeDropdown(restoreFocus = false) {
                this.cancelCloseThemeDropdown();
                const wasOpen = this.themeDropdown;
                this.themeDropdown = false;
                if (restoreFocus && wasOpen) {
                    const trigger = document.getElementById('dashboard-theme-trigger');
                    if (trigger) trigger.focus();
                }
            },

            handleThemeMenuTriggerKeydown(event) {
                window.omlxMenuTooltip?.handleMenuTriggerKeydown(event, {
                    isOpen: () => Boolean(this.themeDropdown),
                    open: (focusPos) => this.openThemeDropdown(focusPos),
                    close: (restoreFocus) => this.closeThemeDropdown(restoreFocus),
                });
            },

            handleMainTabKeydown(event) {
                if (!event.target.matches('button')
                    || event.altKey || event.ctrlKey || event.metaKey) return;
                if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
                const buttons = Array.from(event.currentTarget.querySelectorAll('button'))
                    .filter(btn => !btn.disabled && btn.getClientRects().length);
                const index = buttons.indexOf(event.target);
                if (index < 0) return;
                event.preventDefault();
                let next;
                if (event.key === 'Home') next = 0;
                else if (event.key === 'End') next = buttons.length - 1;
                else next = (index + (event.key === 'ArrowRight' ? 1 : -1) + buttons.length) % buttons.length;
                this.closeTabDropdowns(false);
                buttons[next].focus();
            },

            async setSettingsTab(tab) {
                if (tab === 'models') {
                    if (this.mainTab === 'settings' && this.activeTab === 'global' && this.globalSettingsDirty) {
                        if (!(await this.confirmLeaveGlobalSettings())) return;
                    }
                    this.setModelsTab('manager');
                    return;
                }
                if (!DASHBOARD_SETTINGS_TABS.has(tab)) return;
                if (this.mainTab === 'settings' && this.activeTab === tab) return;
                if (tab !== 'global' && this.mainTab === 'settings' && this.activeTab === 'global' && this.globalSettingsDirty) {
                    if (!(await this.confirmLeaveGlobalSettings())) return;
                }
                if (tab !== 'global') {
                    this._globalSettingsSearchAnnouncer?.cancel?.();
                }
                this.activeTab = tab;
                this.mainTab = 'settings';
                if (tab === 'theme') this.initCustomThemeEditor();
                this.syncTabStateToUrl();
            },

            settingsGoToSection(id) {
                this.settingsActiveSection = id;
                // Smooth scrolling passes other sections; keep the clicked one marked.
                this._settingsSyncPausedUntil = Date.now() + 1000;
                window.dispatchEvent(new CustomEvent('settings-open-section', { detail: id }));
                this.$nextTick(() => this.settingsScrollTo(id, true));
                const url = new URL(window.location.href);
                url.hash = id;
                window.history.replaceState({}, '', url);
            },

            settingsScrollTo(id, smooth) {
                const target = document.getElementById(id);
                if (!target || !target.getClientRects().length) return;
                const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
                target.scrollIntoView({ behavior: smooth && !reduce ? 'smooth' : 'auto', block: 'start' });
            },

            settingsScrollToHash() {
                const id = window.location.hash.slice(1);
                if (this.mainTab !== 'settings' || !SETTINGS_SECTION_ID.test(id)) return;
                this._settingsSyncPausedUntil = Date.now() + 1000;
                window.dispatchEvent(new CustomEvent('settings-open-section', { detail: id }));
                this.$nextTick(() => this.settingsScrollTo(id, false));
            },

            settingsSyncActiveSection() {
                if (this.mainTab !== 'settings' || this.activeTab !== 'global') return;
                if (Date.now() < this._settingsSyncPausedUntil) return;
                const sections = Array.from(document.querySelectorAll('#panel-settings .settings-section'))
                    .filter((el) => el.getClientRects().length);
                if (!sections.length) return;
                const doc = document.documentElement;
                const atBottom = window.scrollY > 0 && window.scrollY + window.innerHeight >= doc.scrollHeight - 2;
                this.settingsActiveSection = this._currentSectionId(
                    sections, atBottom, (el) => parseFloat(getComputedStyle(el).scrollMarginTop) || 0);
            },

            _currentSectionId(sections, atBottom, lineOf) {
                // At the bottom the last sections cannot reach the line.
                if (atBottom) return sections[sections.length - 1].id;
                // A section is current once its top passes the line it scrolls to.
                let current = sections[0].id;
                for (const el of sections) {
                    if (el.getBoundingClientRect().top > lineOf(el) + 1) break;
                    current = el.id;
                }
                return current;
            },

            settingsWatchScroll() {
                if (this._settingsScrollWatched) return;
                this._settingsScrollWatched = true;
                let frame = 0;
                const onScroll = () => {
                    if (frame) return;
                    frame = requestAnimationFrame(() => {
                        frame = 0;
                        this.settingsSyncActiveSection();
                    });
                };
                window.addEventListener('scroll', onScroll, { passive: true });
                window.addEventListener('resize', onScroll);
            },

            setModelSettingsTab(tab) {
                if (!['essentials', 'performance', 'experimental'].includes(tab)) return;
                this._modelSettingsSearchAnnouncer?.cancel?.();
                this.modelSettingsTab = tab;
                this.$nextTick(() => {
                    if (this.$refs.modelSettingsBody) this.$refs.modelSettingsBody.scrollTop = 0;
                });
            },

            handleModelSettingsTabKeydown(event) {
                const keys = ['ArrowLeft', 'ArrowRight', 'Home', 'End'];
                if (!keys.includes(event.key)) return;
                const tabs = Array.from(event.currentTarget.querySelectorAll('[role="tab"]'))
                    .filter(el => el.getClientRects().length);
                const index = tabs.indexOf(document.activeElement);
                if (index < 0 || !tabs.length) return;
                event.preventDefault();
                let next = index;
                if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
                else if (event.key === 'ArrowLeft') next = (index - 1 + tabs.length) % tabs.length;
                else if (event.key === 'Home') next = 0;
                else if (event.key === 'End') next = tabs.length - 1;
                tabs[next].focus();
                tabs[next].click();
            },

            initPresetsDrawerOverlay() {
                if (this._presetsDrawerMediaBound || typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
                this._presetsDrawerMediaBound = true;
                const mql = window.matchMedia('(max-width: 900px)');
                const sync = () => {
                    this.presetsDrawerOverlay = mql.matches;
                    if (mql.matches && this.presetsDrawerOpen) {
                        const body = this.$refs?.modelSettingsBody;
                        const active = typeof document !== 'undefined' ? document.activeElement : null;
                        if (body && active && typeof body.contains === 'function' && body.contains(active)) {
                            this._focusPresetsDrawer();
                        }
                    }
                };
                mql.addEventListener('change', sync);
                sync();
            },

            _focusPresetsDrawer() {
                if (typeof this.$nextTick !== 'function') return;
                this.$nextTick(() => {
                    const drawer = typeof document !== 'undefined' ? document.getElementById('ms-presets-drawer') : null;
                    if (!drawer) return;
                    let target = null;
                    if (typeof drawer.querySelectorAll === 'function') {
                        const controls = Array.from(drawer.querySelectorAll(
                            'button, a[href], input, select, textarea, [tabindex]'
                        )).filter(el => !el.disabled
                            && el.tabIndex !== -1
                            && (typeof el.matches !== 'function' || !el.matches(':disabled'))
                            && (typeof el.getClientRects !== 'function' || el.getClientRects().length > 0)
                            && (typeof getComputedStyle !== 'function' || getComputedStyle(el).visibility !== 'hidden'));
                        target = controls[0] || null;
                    }
                    if (!target && typeof drawer.focus === 'function') {
                        target = drawer;
                    }
                    if (target && typeof target.focus === 'function') {
                        target.focus();
                    }
                });
            },

            togglePresetsDrawer() {
                if (this.presetsDrawerOpen) {
                    this.closePresetsDrawer();
                    return;
                }
                const active = typeof document !== 'undefined' ? document.activeElement : null;
                const validActive = active && active !== document.body && typeof active.focus === 'function'
                    ? active
                    : null;
                this._presetsDrawerOpener = validActive || this.$refs?.presetsDrawerToggle || null;
                this.presetsDrawerOpen = true;
                this._focusPresetsDrawer();
            },

            closePresetsDrawer() {
                if (this.settingsApply.open && this.settingsApply.phase === 'loading') return;
                this.settingsApply.open = false;
                this._settingsApplyOpener = null;
                this.presetsDrawerOpen = false;
                const opener = this._presetsDrawerOpener || this.$refs?.presetsDrawerToggle || null;
                this._presetsDrawerOpener = null;
                if (this.showModelSettingsModal && opener && typeof this.$nextTick === 'function') {
                    this.$nextTick(() => {
                        if (this.showModelSettingsModal && opener.isConnected !== false && typeof opener.focus === 'function') {
                            opener.focus();
                        }
                    });
                }
            },

            get globalSettingsSearchActive() {
                return tokenizeSettingsSearchQuery(this.globalSettingsSearch).length > 0;
            },

            get modelSettingsSearchActive() {
                return tokenizeSettingsSearchQuery(this.modelSettingsSearch).length > 0;
            },

            bindSettingsSearchShortcuts() {
                if (this._settingsKeyboardBound || typeof window === 'undefined' || typeof window.addEventListener !== 'function') return;
                this._settingsKeyboardBound = true;
                window.addEventListener('keydown', (event) => {
                    this.handleSettingsSearchKeydown(event);
                });
            },

            handleSettingsSearchKeydown(event) {
                if (!event) return;
                if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey) {
                    const target = event.target;
                    const tag = target && target.tagName ? String(target.tagName).toLowerCase() : '';
                    const isEditable = tag === 'input' || tag === 'textarea' || tag === 'select' || Boolean(target && target.isContentEditable);
                    if (isEditable) return;
                    if (this.showModelSettingsModal) {
                        event.preventDefault?.();
                        const input = typeof document !== 'undefined' ? document.getElementById('ms-settings-search') : null;
                        input?.focus?.();
                        input?.select?.();
                        return;
                    }
                    if (this.mainTab === 'settings' && this.activeTab === 'global') {
                        event.preventDefault?.();
                        const input = typeof document !== 'undefined' ? document.getElementById('global-settings-search') : null;
                        input?.focus?.();
                        input?.select?.();
                        return;
                    }
                }
                if (event.key === 'Escape' && !this.showModelSettingsModal) {
                    if (this.mainTab === 'settings' && this.activeTab === 'global' && this.globalSettingsSearchActive) {
                        event.preventDefault?.();
                        this.clearGlobalSettingsSearch({ restoreFocus: true, announce: true });
                    }
                }
            },

            searchGlobalSettingsIndex(query) {
                const terms = tokenizeSettingsSearchQuery(query);
                if (!terms.length) return GLOBAL_SETTINGS_SEARCH_INDEX.slice();
                return GLOBAL_SETTINGS_SEARCH_INDEX.filter((entry) => {
                    const text = buildSearchEntryText(entry, ALL_GLOBAL_SETTINGS_SECTION_LABELS[entry.section]);
                    return matchesSettingsSearchTerms(text, terms);
                });
            },

            searchModelSettingsIndex(query) {
                const terms = tokenizeSettingsSearchQuery(query);
                if (!terms.length) return MODEL_SETTINGS_SEARCH_INDEX.slice();
                return MODEL_SETTINGS_SEARCH_INDEX.filter((entry) => {
                    const text = buildSearchEntryText(entry, null);
                    return matchesSettingsSearchTerms(text, terms);
                });
            },

            isGlobalSettingsSectionVisible(sectionId) {
                if (!this.globalSettingsSearchActive) return true;
                return (this.globalSettingsSearchMatches[sectionId] || 0) > 0;
            },

            get hasVisiblePreferencesGroup() {
                return this.isGlobalSettingsSectionVisible('settings-language')
                    || this.isGlobalSettingsSectionVisible('settings-appearance');
            },

            get hasVisibleServerConfigGroup() {
                if (!this.globalSettingsSearchActive) return true;
                return ALL_GLOBAL_SETTINGS_SECTIONS.some(
                    (sid) => sid !== 'settings-language' && sid !== 'settings-appearance' && (this.globalSettingsSearchMatches[sid] || 0) > 0
                );
            },

            globalSettingsSectionMatchCount(sectionId) {
                return this.globalSettingsSearchMatches[sectionId] || 0;
            },

            _isElementHiddenByAlpine(el, stopAt) {
                let node = el;
                while (node && node !== stopAt) {
                    if (node.style && node.style.display === 'none') return true;
                    node = node.parentElement;
                }
                return false;
            },

            _globalSettingsRowMetadata(sectionId, rowEl) {
                const entries = GLOBAL_SETTINGS_SEARCH_INDEX.filter((e) => e.section === sectionId);
                const matched = [];
                for (const entry of entries) {
                    if (entry.id && typeof rowEl.querySelector === 'function') {
                        if (rowEl.id === entry.id || rowEl.querySelector('#' + entry.id) || rowEl.querySelector(`[for="${entry.id}"]`)) {
                            matched.push(entry);
                        }
                    }
                }
                if (matched.length) {
                    return matched.map((e) => buildSearchEntryText(e, ALL_GLOBAL_SETTINGS_SECTION_LABELS[sectionId])).join(' ');
                }
                // Fallback for rows without an explicit control id (e.g. appearance segmented rows, sub-keys, model dirs)
                const rowNorm = normalizeSettingsSearchText(rowEl.textContent || '');
                const t = typeof window !== 'undefined' && typeof window.t === 'function' ? window.t : (k) => k;
                const extra = [];
                for (const entry of entries) {
                    const primaryLabel = entry.labelKeys && entry.labelKeys[0] ? normalizeSettingsSearchText(t(entry.labelKeys[0])) : '';
                    if (primaryLabel && rowNorm.includes(primaryLabel)) {
                        extra.push(buildSearchEntryText(entry, ALL_GLOBAL_SETTINGS_SECTION_LABELS[sectionId]));
                    }
                }
                return extra.join(' ');
            },

            _translateSearchStatus(key, fallback) {
                if (typeof window !== 'undefined' && typeof window.t === 'function') {
                    const value = window.t(key);
                    if (value && value !== key) return value;
                }
                return fallback;
            },

            _getSettingsSearchAnnouncer(scope) {
                const prop = scope === 'model' ? '_modelSettingsSearchAnnouncer' : '_globalSettingsSearchAnnouncer';
                if (!this[prop]) {
                    if (typeof window !== 'undefined' && typeof window.omlxCommon?.createDebouncedAnnouncer === 'function') {
                        this[prop] = window.omlxCommon.createDebouncedAnnouncer({ delayMs: 350, politeness: 'polite' });
                    } else {
                        let timer = null;
                        const cancel = () => {
                            if (timer !== null) {
                                clearTimeout(timer);
                                timer = null;
                            }
                        };
                        const emit = (msg) => {
                            const text = msg == null ? '' : String(msg).trim();
                            if (text && typeof window !== 'undefined' && typeof window.omlxAnnounce === 'function') {
                                window.omlxAnnounce(text, 'polite');
                            }
                        };
                        this[prop] = {
                            cancel,
                            schedule(msg) {
                                cancel();
                                const text = msg == null ? '' : String(msg).trim();
                                if (!text) return;
                                timer = setTimeout(() => {
                                    timer = null;
                                    emit(text);
                                }, 350);
                            },
                            announceNow(msg) {
                                cancel();
                                emit(msg);
                            },
                        };
                    }
                }
                return this[prop];
            },

            _restoreSettingsSearchFocus(inputId) {
                const nextTick = typeof this.$nextTick === 'function' ? (fn) => this.$nextTick(fn) : null;
                if (typeof window !== 'undefined' && typeof window.omlxCommon?.restoreFocus === 'function') {
                    window.omlxCommon.restoreFocus(inputId, { nextTick });
                    return;
                }
                const run = () => {
                    const el = typeof document !== 'undefined' && typeof document.getElementById === 'function'
                        ? document.getElementById(inputId)
                        : null;
                    el?.focus?.();
                };
                if (nextTick) {
                    nextTick(run);
                } else {
                    setTimeout(run, 0);
                }
            },

            _formatSettingsSearchStatus(total, query, switchedTab = null) {
                if (total === 0) {
                    return this._translateSearchStatus(
                        'settings.search.status_empty',
                        'No matching settings for "{query}".',
                    ).replace('{query}', query);
                }
                const countMsg = total === 1
                    ? this._translateSearchStatus('settings.search.status_one', '{count} matching setting.').replace('{count}', '1')
                    : this._translateSearchStatus('settings.search.status_many', '{count} matching settings.').replace('{count}', String(total));
                if (switchedTab) {
                    const tabLabel = this._translateSearchStatus('modal.model_settings.tab.' + switchedTab, switchedTab);
                    const tabMsg = this._translateSearchStatus('settings.search.status_switched_tab', 'Switched to {tab}.').replace('{tab}', tabLabel);
                    return `${countMsg} ${tabMsg}`;
                }
                return countMsg;
            },

            applyGlobalSettingsSearch() {
                const terms = tokenizeSettingsSearchQuery(this.globalSettingsSearch);
                const hasDom = typeof document !== 'undefined' && typeof document.getElementById === 'function' && Boolean(document.getElementById('settings-server'));

                if (!terms.length) {
                    this._getSettingsSearchAnnouncer('global').cancel();
                    this.globalSettingsSearchMatches = {};
                    this.globalSettingsSearchTotalMatches = 0;
                    if (this._settingsAdvancedOpenBeforeSearch !== null) {
                        this.settingsAdvancedOpen = this._settingsAdvancedOpenBeforeSearch;
                        this._settingsAdvancedOpenBeforeSearch = null;
                    }
                    if (hasDom) {
                        for (const sid of ALL_GLOBAL_SETTINGS_SECTIONS) {
                            const sec = document.getElementById(sid);
                            if (!sec) continue;
                            sec.classList?.remove('settings-search-hidden');
                            sec.querySelectorAll?.('.settings-search-hidden').forEach((el) => el?.classList?.remove('settings-search-hidden'));
                        }
                    }
                    return;
                }

                if (this._settingsAdvancedOpenBeforeSearch === null) {
                    this._settingsAdvancedOpenBeforeSearch = Boolean(this.settingsAdvancedOpen);
                }

                const counts = {};
                let total = 0;

                if (hasDom) {
                    const t = typeof window !== 'undefined' && typeof window.t === 'function' ? window.t : (k) => k;
                    for (const sid of ALL_GLOBAL_SETTINGS_SECTIONS) {
                        const sec = document.getElementById(sid);
                        if (!sec) continue;
                        const sectionTitle = t(ALL_GLOBAL_SETTINGS_SECTION_LABELS[sid] || '');
                        let secMatches = 0;

                        if (sid === 'settings-advanced') {
                            const subsections = Array.from(sec.querySelectorAll?.('.settings-advanced-subsection') || []);
                            for (const sub of subsections) {
                                const subName = sub.getAttribute?.('data-subsection') || '';
                                const subHeaderText = sub.firstElementChild ? (sub.firstElementChild.textContent || '') : '';
                                const rowsContainer = sub.querySelector?.('.divide-y');
                                const rows = rowsContainer ? Array.from(rowsContainer.children || []) : [];
                                let subMatches = 0;
                                for (const row of rows) {
                                    const meta = this._globalSettingsRowMetadata(sid, row);
                                    const haystack = `${sectionTitle} ${subName} ${subHeaderText} ${row.textContent || ''} ${meta}`;
                                    const ok = matchesSettingsSearchTerms(haystack, terms);
                                    row.classList?.toggle('settings-search-hidden', !ok);
                                    if (ok) subMatches++;
                                }
                                sub.classList?.toggle('settings-search-hidden', subMatches === 0);
                                secMatches += subMatches;
                            }
                        } else {
                            const rowsContainer = sec.querySelector?.('.divide-y');
                            const rows = rowsContainer ? Array.from(rowsContainer.children || []) : [];
                            for (const row of rows) {
                                const meta = this._globalSettingsRowMetadata(sid, row);
                                const haystack = `${sectionTitle} ${row.textContent || ''} ${meta}`;
                                const ok = matchesSettingsSearchTerms(haystack, terms);
                                row.classList?.toggle('settings-search-hidden', !ok);
                                if (ok) secMatches++;
                            }
                        }

                        sec.classList?.toggle('settings-search-hidden', secMatches === 0);
                        counts[sid] = secMatches;
                        total += secMatches;
                    }
                } else {
                    const matchedEntries = this.searchGlobalSettingsIndex(this.globalSettingsSearch);
                    for (const entry of matchedEntries) {
                        counts[entry.section] = (counts[entry.section] || 0) + 1;
                        total++;
                    }
                }

                this.globalSettingsSearchMatches = counts;
                this.globalSettingsSearchTotalMatches = total;
                if ((counts['settings-advanced'] || 0) > 0) {
                    this.settingsAdvancedOpen = true;
                }
                if (total > 0 && !this.isGlobalSettingsSectionVisible(this.settingsActiveSection)) {
                    const firstVisible = ALL_GLOBAL_SETTINGS_SECTIONS.find((sid) => (counts[sid] || 0) > 0);
                    if (firstVisible) this.settingsActiveSection = firstVisible;
                }
                this._getSettingsSearchAnnouncer('global').schedule(
                    this._formatSettingsSearchStatus(total, this.globalSettingsSearch.trim()),
                );
            },

            clearGlobalSettingsSearch(options = {}) {
                const { restoreFocus = false, announce = false } = options || {};
                this._getSettingsSearchAnnouncer('global').cancel();
                this.globalSettingsSearch = '';
                this.applyGlobalSettingsSearch();
                if (announce) {
                    this._getSettingsSearchAnnouncer('global').announceNow(
                        this._translateSearchStatus('settings.search.status_cleared', 'Search cleared.'),
                    );
                }
                if (restoreFocus) {
                    this._restoreSettingsSearchFocus('global-settings-search');
                }
            },

            _modelSettingsRowMetadata(tab, sectionId, rowEl) {
                const entries = MODEL_SETTINGS_SEARCH_INDEX.filter((e) => e.tab === tab && (!sectionId || e.section === sectionId));
                const rowNorm = normalizeSettingsSearchText(rowEl.textContent || '');
                const t = typeof window !== 'undefined' && typeof window.t === 'function' ? window.t : (k) => k;
                const extra = [];
                for (const entry of entries) {
                    const matchedLabel = (entry.labelKeys || []).some((k) => {
                        const localized = normalizeSettingsSearchText(t(k));
                        return localized && rowNorm.includes(localized);
                    });
                    const matchedEn = entry.en && normalizeSettingsSearchText(entry.en).split(/\s+/).slice(0, 2).every((w) => w.length > 2 && rowNorm.includes(w));
                    if (matchedLabel || matchedEn) {
                        extra.push(buildSearchEntryText(entry, null));
                    }
                }
                return extra.join(' ');
            },

            applyModelSettingsSearch() {
                const terms = tokenizeSettingsSearchQuery(this.modelSettingsSearch);
                const essentialsPanel = typeof document !== 'undefined' && typeof document.getElementById === 'function'
                    ? document.getElementById('ms-panel-essentials')
                    : null;
                const hasDom = Boolean(essentialsPanel && essentialsPanel.classList && typeof essentialsPanel.querySelectorAll === 'function');
                const tabs = ['essentials', 'performance', 'experimental'];

                if (!terms.length) {
                    this._getSettingsSearchAnnouncer('model').cancel();
                    this.modelSettingsSearchCounts = { essentials: 0, performance: 0, experimental: 0, presets: 0 };
                    this.modelSettingsSearchTotalMatches = 0;
                    if (hasDom) {
                        for (const tab of tabs) {
                            const panel = document.getElementById('ms-panel-' + tab);
                            panel?.querySelectorAll?.('.settings-search-hidden').forEach((el) => el?.classList?.remove('settings-search-hidden'));
                        }
                        const drawer = document.getElementById('ms-presets-drawer');
                        drawer?.querySelectorAll?.('.settings-search-hidden').forEach((el) => el?.classList?.remove('settings-search-hidden'));
                    }
                    return;
                }

                const counts = { essentials: 0, performance: 0, experimental: 0, presets: 0 };

                if (hasDom) {
                    for (const tab of tabs) {
                        const panel = document.getElementById('ms-panel-' + tab);
                        if (!panel) continue;
                        const sections = Array.from(panel.querySelectorAll('section.model-settings-section'));
                        let tabMatches = 0;
                        for (const sec of sections) {
                            if (this._isElementHiddenByAlpine(sec, panel)) continue;
                            const secHeading = sec.querySelector('h3')?.textContent || '';
                            const rowContainers = Array.from(sec.querySelectorAll('.settings-rows'));
                            let secMatches = 0;
                            for (const container of rowContainers) {
                                if (this._isElementHiddenByAlpine(container, panel)) continue;
                                const rows = Array.from(container.children).filter((child) => child.tagName !== 'TEMPLATE');
                                let containerMatches = 0;
                                for (const row of rows) {
                                    if (this._isElementHiddenByAlpine(row, panel)) continue;
                                    const meta = this._modelSettingsRowMetadata(tab, sec.id, row);
                                    const visibleText = (typeof row.innerText === 'string' && row.innerText.trim()) ? row.innerText : (row.textContent || '');
                                    const haystack = `${secHeading} ${visibleText} ${meta}`;
                                    const ok = matchesSettingsSearchTerms(haystack, terms);
                                    row.classList?.toggle('settings-search-hidden', !ok);
                                    if (ok) containerMatches++;
                                }
                                container.classList?.toggle('settings-search-hidden', containerMatches === 0);
                                secMatches += containerMatches;
                            }
                            sec.classList?.toggle('settings-search-hidden', secMatches === 0);
                            tabMatches += secMatches;
                        }
                        counts[tab] = tabMatches;
                    }

                    const drawer = document.getElementById('ms-presets-drawer');
                    if (drawer) {
                        let presetMatches = 0;
                        const presetItems = Array.from(drawer.querySelectorAll?.('[data-ms-preset-item]') || []);
                        for (const item of presetItems) {
                            const haystack = `preset template profile ${item.textContent || ''}`;
                            const ok = matchesSettingsSearchTerms(haystack, terms);
                            item.classList?.toggle('settings-search-hidden', !ok);
                            if (ok) presetMatches++;
                        }
                        const actionItems = Array.from(drawer.querySelectorAll?.('[data-ms-snapshot-action]') || []);
                        for (const item of actionItems) {
                            const actionName = item.getAttribute?.('data-ms-snapshot-action') || '';
                            const haystack = `preset snapshot action ${actionName} ${item.textContent || ''}`;
                            const ok = matchesSettingsSearchTerms(haystack, terms);
                            item.classList?.toggle('settings-search-hidden', !ok);
                            if (ok) presetMatches++;
                        }
                        counts.presets = presetMatches;
                    }
                } else {
                    const matchedEntries = this.searchModelSettingsIndex(this.modelSettingsSearch);
                    for (const entry of matchedEntries) {
                        if (entry.tab in counts) counts[entry.tab]++;
                    }
                }

                this.modelSettingsSearchCounts = counts;
                this.modelSettingsSearchTotalMatches = counts.essentials + counts.performance + counts.experimental + counts.presets;

                // If the active tab has 0 matches, switch to the first visible tab with matches.
                let switchedTab = null;
                if (counts[this.modelSettingsTab] === 0) {
                    const firstMatchingTab = tabs.find((tab) => {
                        if (counts[tab] <= 0) return false;
                        if (hasDom) {
                            const tabBtn = document.getElementById('ms-tab-' + tab);
                            if (tabBtn && tabBtn.style && tabBtn.style.display === 'none') return false;
                        }
                        return true;
                    });
                    if (firstMatchingTab) {
                        this.modelSettingsTab = firstMatchingTab;
                        switchedTab = firstMatchingTab;
                    }
                }
                this._getSettingsSearchAnnouncer('model').schedule(
                    this._formatSettingsSearchStatus(
                        this.modelSettingsSearchTotalMatches,
                        this.modelSettingsSearch.trim(),
                        switchedTab,
                    ),
                );
            },

            clearModelSettingsSearch(options = {}) {
                const { restoreFocus = false, announce = false } = options || {};
                this._getSettingsSearchAnnouncer('model').cancel();
                this.modelSettingsSearch = '';
                this.applyModelSettingsSearch();
                if (announce) {
                    this._getSettingsSearchAnnouncer('model').announceNow(
                        this._translateSearchStatus('settings.search.status_cleared', 'Search cleared.'),
                    );
                }
                if (restoreFocus) {
                    this._restoreSettingsSearchFocus('ms-settings-search');
                }
            },

            handleModelSettingsEscape() {
                if (this.tip?.visible) {
                    this.hideTip(true);
                    return;
                }
                if (this.settingsApply.open) {
                    if (this.settingsApply.phase === 'loading') return;
                    this.closeSettingsApply();
                    return;
                }
                if (this.modelSettingsSearchActive) {
                    this.clearModelSettingsSearch({ restoreFocus: true, announce: true });
                    return;
                }
                if (this.presetsDrawerOpen) {
                    this.closePresetsDrawer();
                    return;
                }
                return this.closeModelSettings();
            },

            modelSettingsPerformanceActiveCount() {
                const ms = this.modelSettings || {};
                let count = 0;
                if (ms.mtp_enabled) count++;
                if (ms.dflash_enabled) count++;
                if (ms.vlm_mtp_enabled) count++;
                if (ms.deepseek_v41_ced_prefill_supported && ms.deepseek_v41_ced_prefill_enabled === false) count++;
                if (ms.a8_prefill_enabled) count++;
                if (ms.prefill_helper_node_id) count++;
                const ngramKey = this.ssdNgramOffloadKey();
                if (ngramKey && ms[ngramKey] && !ms[ngramKey + '_forced']) count++;
                if (ms.moe_expert_offload_enabled) count++;
                if (ms.turboquant_kv_enabled) count++;
                if (ms.external_engine) count++;
                if (ms.trust_remote_code) count++;
                if (ms.enableThinkingBudget) count++;
                if (ms.enableGpuPowerLimit) count++;
                if (ms.activation_fp16_enabled) count++;
                if (ms.enableToolResultLimit) count++;
                if (ms.guided_grammar_enabled) count++;
                if (ms.reasoning_parser) count++;
                if (Array.isArray(ms.ctKwargEntries) && ms.ctKwargEntries.length > 0) count++;
                if (ms.lora_adapter) count++;
                if (ms.embedding_audio_enabled) count++;
                return count;
            },

            modelSettingsExperimentalActiveCount() {
                const ms = this.modelSettings || {};
                let count = 0;
                if (ms.qwen35_ane_prefill_enabled) count++;
                if (ms.enableIndexCache) count++;
                if (ms.loopcd_enabled) count++;
                if (ms.specprefill_enabled) count++;
                return count;
            },

            clearModelSettingsValidation() {
                if (this.modelSettingsValidation.message) {
                    this.modelSettingsValidation = { tab: null, field: null, message: '', elementId: null };
                }
                if (this.modelSettingsSaveError) {
                    this.modelSettingsSaveError = '';
                }
            },

            focusModelSettingsValidationField(elementId) {
                const id = elementId || this.modelSettingsValidation.elementId;
                if (!id || typeof document === 'undefined' || typeof document.getElementById !== 'function') return;
                const focusTarget = () => {
                    const el = document.getElementById(id);
                    if (!el) return;
                    if (typeof el.scrollIntoView === 'function') {
                        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    }
                    if (typeof el.focus === 'function') el.focus();
                };
                if (typeof this.$nextTick === 'function') {
                    this.$nextTick(focusTarget);
                } else {
                    focusTarget();
                }
            },

            setModelSettingsValidationError(tab, field, message, elementId) {
                this.modelSettingsValidation = { tab, field, message, elementId };
                this.modelSettingsSaveError = '';
                this.modelSettingsTab = tab;
                this.focusModelSettingsValidationField(elementId);
            },

            _reloadOutcomeMessage(data) {
                if (data.auto_reloaded) return window.t('js.info.model_settings_auto_reloaded');
                if (data.auto_unloaded) return window.t('js.info.model_settings_auto_unloaded');
                if (data.reload_deferred) return window.t('js.info.model_settings_reload_deferred');
                return window.t('js.info.model_type_reload_required');
            },

            notifyModelReloadStatus(data, { inModal = false } = {}) {
                if (!data || !data.requires_reload) return;
                const message = this._reloadOutcomeMessage(data);
                this.dashboardStatusBanner = { visible: true, tone: 'info', message };
                if (inModal) {
                    this.modelSettingsStatusBanner = { visible: true, tone: 'info', message };
                }
            },

            dismissDashboardStatusBanner() {
                this.dashboardStatusBanner = { visible: false, tone: 'info', message: '' };
                window.omlxRestoreFocus?.(['#main-content'], {
                    nextTick: typeof this.$nextTick === 'function' ? fn => this.$nextTick(fn) : undefined,
                });
            },

            dismissModelSettingsStatusBanner() {
                this.modelSettingsStatusBanner = { visible: false, tone: 'info', message: '' };
            },

            settingsCopyAnchor(id) {
                this.copyToClipboard(window.location.origin + window.location.pathname + '#' + id);
                this.settingsCopiedAnchor = id;
                setTimeout(() => {
                    if (this.settingsCopiedAnchor === id) this.settingsCopiedAnchor = null;
                }, 2000);
            },

            setModelsTab(tab) {
                if (!DASHBOARD_MODELS_TABS.has(tab)) return;
                this.modelsTab = tab;
                this.mainTab = 'models';
                this.syncTabStateToUrl();
                if (tab === 'quantizer') {
                    this.loadOQModels();
                }
                if (tab === 'uploader') {
                    if (!this.uploadTokenValidated) this.validateUploadToken();
                    if (!this.uploadOqModelsLoaded) this.loadUploadOqModels();
                    this.loadUploadTasks().then(() => {
                        if (this.mainTab === 'models' && this.uploadTasks.some(t => ['pending', 'uploading'].includes(t.status))) {
                            this.startUploadRefresh();
                        }
                    });
                }
                if (tab === 'downloader' && this.downloaderSource === 'recommended') {
                    this.loadRecommendations();
                }
            },

            setDownloaderSource(source) {
                if (!DASHBOARD_DOWNLOADER_SOURCES.has(source)) return;
                this.downloaderSource = source;
                this.syncTabStateToUrl();
                if (source === 'ms') this.initMsDownloader();
                if (source === 'recommended') this.loadRecommendations();
            },

            openRecommendations() {
                this.downloaderSource = 'recommended';
                this.setModelsTab('downloader');
            },

            checkForUpdate() {
                return window.omlxCommon.checkForUpdate(this);
            },

            startUpdateCheckTimer() {
                window.omlxCommon.startUpdateCheckTimer(this);
            },

            loadingGlobalSettings: false,
            resettingGlobalSettings: false,
            showGlobalResetNotice: false,
            globalResetSnapshot: null,
            globalDefaultsPending: false,
            globalSettingsSnapshot: null,
            _savedUiLanguage: 'en',
            _integrationsSavedSnapshot: null,
            _integrationSaveSeq: 0,

            _normalizeTrackedSettingValue(group, key, value) {
                if (group === 'cache' && key === 'hot_cache_max_size') {
                    return this.normalizeHotCacheMaxSize(value);
                }
                if (group === 'model' && key === 'model_dirs') {
                    return Array.isArray(value) ? [...value] : [''];
                }
                if (group === 'sampling' && key === 'max_context_window_policy') {
                    return value === '' || value == null || Number.isNaN(value) ? null : Number(value);
                }
                if (group === 'idle_timeout' && key === 'idle_timeout_seconds') {
                    return value === '' || value == null || Number.isNaN(value) ? null : Number(value);
                }
                if (group === 'memory' && key === 'memory_guard_custom_ceiling_gb') {
                    return value === '' || value == null || Number.isNaN(value) ? 0 : Number(value);
                }
                if (group === 'mcp' && key === 'config_path') {
                    return typeof value === 'string' ? value.trim() : '';
                }
                return value;
            },

            globalSettingsPayload() {
                const payload = {};
                for (const [, group, key, field] of GLOBAL_SETTINGS_FIELDS) {
                    payload[field] = this.globalSettings[group]?.[key];
                }
                payload.model_dirs = (payload.model_dirs || []).filter(d => d.trim());
                payload.hot_cache_max_size = this.normalizeHotCacheMaxSize(payload.hot_cache_max_size);
                payload.sampling_max_context_window_policy = payload.sampling_max_context_window_policy || null;
                payload.idle_timeout_seconds = payload.idle_timeout_seconds ?? null;
                if (!payload.api_key) delete payload.api_key;
                if (this.globalDefaultsPending) payload.ui_language = this.globalSettings.ui.language;
                return payload;
            },

            snapshotGlobalSettings() {
                const snapshot = {};
                for (const [, group, key] of GLOBAL_SETTINGS_FIELDS) {
                    if (!snapshot[group]) snapshot[group] = {};
                    const raw = this.globalSettings[group]?.[key];
                    snapshot[group][key] = this._normalizeTrackedSettingValue(group, key, raw);
                }
                this.globalSettingsSnapshot = snapshot;
                this._savedUiLanguage = this.globalSettings.ui?.language || 'en';
                this._integrationsSavedSnapshot = JSON.parse(JSON.stringify(this.globalSettings.integrations || {}));
            },

            get globalSettingsChangedCount() {
                if (!this.globalSettingsSnapshot) return 0;
                let count = 0;
                for (const [, group, key] of GLOBAL_SETTINGS_FIELDS) {
                    const current = this._normalizeTrackedSettingValue(group, key, this.globalSettings[group]?.[key]);
                    const saved = this.globalSettingsSnapshot[group]?.[key];
                    if (JSON.stringify(current) !== JSON.stringify(saved)) {
                        count += 1;
                    }
                }
                return count;
            },

            get globalSettingsDirtySections() {
                if (!this.globalSettingsSnapshot) return [];
                const sections = [];
                const seen = new Set();
                for (const [section, group, key] of GLOBAL_SETTINGS_FIELDS) {
                    if (seen.has(section)) continue;
                    const current = this._normalizeTrackedSettingValue(group, key, this.globalSettings[group]?.[key]);
                    const saved = this.globalSettingsSnapshot[group]?.[key];
                    if (JSON.stringify(current) !== JSON.stringify(saved)) {
                        seen.add(section);
                        sections.push(section);
                    }
                }
                return sections;
            },

            get globalSettingsDirty() {
                return this.globalSettingsChangedCount > 0 || this.globalDefaultsPending;
            },

            isSettingsSectionDirty(sectionId) {
                return this.globalSettingsDirtySections.includes(sectionId);
            },

            get globalSettingsDirtySummary() {
                const count = this.globalSettingsChangedCount;
                const sections = this.globalSettingsDirtySections
                    .map(id => window.t(GLOBAL_SETTINGS_SECTION_LABEL_KEYS[id] || id));
                if (count === 0 || sections.length === 0) {
                    return window.t('settings.save.unsaved_generic');
                }
                const key = count === 1 ? 'settings.save.unsaved_one_in' : 'settings.save.unsaved_many_in';
                return window.t(key)
                    .replace('{count}', String(count))
                    .replace('{sections}', sections.join(', '));
            },

            discardGlobalSettings() {
                if (this.globalSettingsSnapshot) {
                    for (const [, group, key] of GLOBAL_SETTINGS_FIELDS) {
                        const saved = this.globalSettingsSnapshot[group]?.[key];
                        this.globalSettings[group][key] = Array.isArray(saved) ? [...saved] : saved;
                    }
                }
                if (this.globalDefaultsPending && this.globalSettings.ui) {
                    this.globalSettings.ui.language = this._savedUiLanguage;
                }
                this.idleTimeoutValue = this.globalSettings.idle_timeout?.idle_timeout_seconds != null
                    ? String(this.globalSettings.idle_timeout.idle_timeout_seconds)
                    : '';
                this.cachePercent = this.parseCacheToPercent(
                    this.globalSettings.cache.ssd_cache_max_size,
                    this.globalSettings.system.ssd_total_bytes
                );
                this.hotCachePercent = this.parseHotCacheToPercent(
                    this.globalSettings.cache.hot_cache_max_size,
                    this.globalSettings.system.total_memory_bytes
                );
                this.showApiKey = false;
                this.revealedStoredApiKey = '';
                this.saveError = '';
                this.saveSuccess = false;
                this.globalDefaultsPending = false;
                this.globalResetSnapshot = null;
                this.showGlobalResetNotice = false;
                if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
                    window.dispatchEvent(new CustomEvent('global-settings-discarded'));
                }
            },

            async confirmDiscardGlobalSettings() {
                if (typeof window.omlxConfirm !== 'function') return true;
                return Boolean(await window.omlxConfirm({
                    title: window.t('settings.save.unsaved_dialog_title'),
                    message: window.t('settings.save.unsaved_dialog_message'),
                    confirmLabel: window.t('settings.save.discard_and_leave'),
                    cancelLabel: window.t('settings.save.stay'),
                    variant: 'danger',
                }));
            },

            async confirmLeaveGlobalSettings() {
                if (this.mainTab !== 'settings' || this.activeTab !== 'global' || !this.globalSettingsDirty) return true;
                const confirmed = await this.confirmDiscardGlobalSettings();
                if (!confirmed) return false;
                this.discardGlobalSettings();
                return true;
            },

            async resetGlobalSettingsDefaults() {
                if (this.saving || this.loadingGlobalSettings || this.resettingGlobalSettings || this.showGlobalResetNotice) return;
                const previous = {
                    globalSettings: JSON.parse(JSON.stringify(this.globalSettings)),
                    globalDefaultsPending: this.globalDefaultsPending,
                    idleTimeoutValue: this.idleTimeoutValue,
                    cachePercent: this.cachePercent,
                    hotCachePercent: this.hotCachePercent,
                    saveSuccess: this.saveSuccess,
                    saveError: this.saveError,
                };
                this.resettingGlobalSettings = true;
                this.saveSuccess = false;
                this.saveError = '';
                try {
                    const res = await this._apiJson('/admin/api/global-settings/defaults', {
                        fallbackErrorKey: 'settings.global.reset_failed',
                    });
                    if (res.redirected) return;
                    if (!res.ok) {
                        this.saveError = res.error ? window.t('settings.global.reset_failed') : res.errorMessage;
                        return;
                    }
                    const defaults = res.data;
                    this.globalResetSnapshot = previous;
                    const s = this.globalSettings;
                    for (const section of ['server', 'model', 'memory', 'scheduler', 'cache',
                        'sampling', 'mcp', 'usage', 'huggingface', 'network', 'auth', 'idle_timeout',
                        'logging']) {
                        for (const key of Object.keys(s[section])) {
                            if (['base_path', 'model_dirs', 'model_dir', 'effective_model_dirs',
                                'ollama_models_path', 'ollama_models_exists',
                                'lmstudio_models_path', 'lmstudio_models_exists',
                                'ssd_cache_dir', 'config_path', 'hf_cache_path', 'ca_bundle',
                                'api_key', 'api_key_set', 'sub_keys', 'endpoint',
                                'distributed_inference_active'].includes(key)) continue;
                            if (Object.hasOwn(defaults[section], key)) {
                                s[section][key] = defaults[section][key];
                            }
                        }
                    }
                    this.idleTimeoutValue = s.idle_timeout.idle_timeout_seconds == null
                        ? '' : String(s.idle_timeout.idle_timeout_seconds);
                    this.cachePercent = this.parseCacheToPercent(
                        s.cache.ssd_cache_max_size, s.system.ssd_total_bytes);
                    this.hotCachePercent = this.parseHotCacheToPercent(
                        s.cache.hot_cache_max_size, s.system.total_memory_bytes);
                    s.ui.language = defaults.ui.language;
                    this.globalDefaultsPending = true;
                    this.showGlobalResetNotice = true;
                } catch (err) {
                    this.saveError = window.t('settings.global.reset_failed');
                } finally {
                    this.resettingGlobalSettings = false;
                }
            },

            cancelGlobalSettingsReset() {
                if (this.globalResetSnapshot) Object.assign(this, this.globalResetSnapshot);
                this.confirmGlobalSettingsReset();
            },

            confirmGlobalSettingsReset() {
                this.globalResetSnapshot = null;
                this.showGlobalResetNotice = false;
            },

        removeModelDir(index, sourceEl = null) {
            const dirs = this.globalSettings?.model?.model_dirs;
            if (!Array.isArray(dirs) || dirs.length <= 1 || index < 0 || index >= dirs.length)
                return;
            const row = sourceEl?.closest?.('[data-model-dir-row]') || null;
            const listEl =
                row?.closest?.('[data-model-dir-list]') ||
                (typeof document !== 'undefined' && typeof document.querySelector === 'function'
                    ? document.querySelector('[data-model-dir-list]')
                    : null);
            dirs.splice(index, 1);
            const nextTick =
                typeof this.$nextTick === 'function' ? (fn) => this.$nextTick(fn) : undefined;
            const getTargetRow = () => {
                if (!listEl || typeof listEl.querySelectorAll !== 'function') return null;
                const rows = Array.from(listEl.querySelectorAll('[data-model-dir-row]'));
                if (!rows.length) return null;
                return rows[Math.max(0, Math.min(index, rows.length - 1))] || null;
            };
            window.omlxRestoreFocus?.(
                [
                    () => getTargetRow()?.querySelector('[data-model-dir-remove]'),
                    () => getTargetRow()?.querySelector('input[type="text"], input'),
                    '[data-model-dir-add]',
                    '#main-content',
                ],
                { nextTick },
            );
        },

            async loadGlobalSettings() {
                this.loadingGlobalSettings = true;
                try {
                    const res = await this._apiJson('/admin/api/global-settings');
                    if (res.ok) {
                        const data = res.data;
                        // Deep merge to preserve defaults for missing fields
                        // Handle model_dirs: prefer list, fallback to single model_dir
                        const modelDirs = data.model?.model_dirs?.length
                            ? data.model.model_dirs
                            : (data.model?.model_dir ? [data.model.model_dir] : ['']);
                        this.globalSettings = {
                            ...this.globalSettings,
                            ...data,
                            server: { ...this.globalSettings.server, ...data.server },
                            tls: { ...this.globalSettings.tls, ...data.tls },
                            model: { ...this.globalSettings.model, ...data.model, model_dirs: modelDirs },
                            memory: { ...this.globalSettings.memory, ...data.memory },
                            scheduler: { ...this.globalSettings.scheduler, ...data.scheduler },
                            cache: { ...this.globalSettings.cache, ...data.cache },
                            sampling: { ...this.globalSettings.sampling, ...data.sampling },
                            mcp: { ...this.globalSettings.mcp, ...data.mcp },
                            usage: { ...this.globalSettings.usage, ...data.usage },
                            logging: { ...this.globalSettings.logging, ...data.logging },
                            huggingface: { ...this.globalSettings.huggingface, ...data.huggingface },
                            network: { ...this.globalSettings.network, ...data.network },
                            auth: { ...this.globalSettings.auth, ...data.auth, api_key: '' },
                            claude_code: { ...this.globalSettings.claude_code, ...data.claude_code },
                            integrations: { ...this.globalSettings.integrations, ...data.integrations },
                            external_engines: { ...this.globalSettings.external_engines, ...data.external_engines },
                            idle_timeout: { ...this.globalSettings.idle_timeout, ...data.idle_timeout },
                            system: { ...this.globalSettings.system, ...data.system },
                        };
                        this.globalSettings.ui = { language: 'en', dashboard_layout: null, ...(data.ui || {}) };
                        this.showApiKey = false;
                        this.revealedStoredApiKey = '';
                        const layoutLib = this._dashLayoutLib();
                        this.dashLayout = layoutLib
                            ? layoutLib.normalizeLayout(this.globalSettings.ui.dashboard_layout)
                            : null;
                        if (dashGrid && !this.dashEditing) this.applyDashboardLayout(this.dashLayout);
                        if (
                            !this.globalSettings.server.distributed_inference_active
                            && this.mainTab === 'cluster'
                        ) {
                            this.mainTab = 'status';
                            this.syncTabStateToUrl();
                        }

                        // Sync idle timeout select value
                        this.idleTimeoutValue = this.globalSettings.idle_timeout?.idle_timeout_seconds != null
                            ? String(this.globalSettings.idle_timeout.idle_timeout_seconds)
                            : '';

                        // Normalize memory guard tier to one of the known values.
                        const validTiers = ['safe', 'balanced', 'aggressive', 'custom'];
                        if (!validTiers.includes(this.globalSettings.memory.memory_guard_tier)) {
                            this.globalSettings.memory.memory_guard_tier = 'balanced';
                        }

                        // Calculate cache percent from stored value (based on total capacity)
                        this.cachePercent = this.parseCacheToPercent(
                            this.globalSettings.cache.ssd_cache_max_size,
                            this.globalSettings.system.ssd_total_bytes
                        );

                        // Calculate hot cache percent from stored value
                        this.globalSettings.cache.hot_cache_max_size = this.normalizeHotCacheMaxSize(
                            this.globalSettings.cache.hot_cache_max_size
                        );
                        this.hotCachePercent = this.parseHotCacheToPercent(
                            this.globalSettings.cache.hot_cache_max_size,
                            this.globalSettings.system.total_memory_bytes
                        );
                        this.snapshotGlobalSettings();
                        this.loadMcpStatus();
                    } else if (res.error) {
                        console.error('Failed to load global settings:', res.error);
                        window.omlxToast?.('error', window.t('js.error.load_settings_failed'), { dedupeKey: 'load-global-settings' });
                    }
                } catch (err) {
                    console.error('Failed to load global settings:', err);
                    window.omlxToast?.('error', window.t('js.error.load_settings_failed'), { dedupeKey: 'load-global-settings' });
                } finally {
                    this.loadingGlobalSettings = false;
                }
            },

            get mcpConfigPathDirty() {
                if (!this.globalSettingsSnapshot) return false;
                const current = this._normalizeTrackedSettingValue('mcp', 'config_path', this.globalSettings.mcp?.config_path);
                const saved = this._normalizeTrackedSettingValue('mcp', 'config_path', this.globalSettingsSnapshot.mcp?.config_path);
                return current !== saved;
            },

            async loadMcpStatus() {
                this.mcpLoading = true;
                this.mcpLoadFailed = false;
                this.mcpError = '';
                try {
                    const res = await this._apiJson('/admin/api/mcp/status', {
                        errorField: 'mcpError',
                        fallbackErrorKey: 'settings.mcp.status_load_failed',
                        formatError: true,
                    });
                    if (res.ok && res.data) {
                        this.mcpStatus = {
                            configured: Boolean(res.data.configured),
                            config_path: res.data.config_path ?? null,
                            active_config_path: res.data.active_config_path ?? null,
                            env_override: res.data.env_override ?? null,
                            expose_tools: res.data.expose_tools !== false,
                            connected_count: Number(res.data.connected_count || 0),
                            total_count: Number(res.data.total_count || 0),
                            tools_count: Number(res.data.tools_count || 0),
                            last_error: res.data.last_error || null,
                            servers: Array.isArray(res.data.servers) ? res.data.servers : [],
                            tools: Array.isArray(res.data.tools) ? res.data.tools : [],
                        };
                        this.mcpError = this.mcpStatus.last_error || '';
                        this.mcpLoadFailed = false;
                    } else if (!res.redirected) {
                        this.mcpLoadFailed = true;
                    }
                } finally {
                    this.mcpLoading = false;
                }
            },

            async _mcpAction(url, { body, fallbackErrorKey, successToastKey, successToastMessage, onSuccess } = {}) {
                this.mcpError = '';
                const res = await this._apiJson(url, {
                    method: 'POST',
                    ...(body !== undefined ? { body } : {}),
                    fallbackErrorKey,
                });
                if (res.redirected) return false;
                if (res.ok) {
                    const data = res.data;
                    this.mcpStatus = {
                        ...this.mcpStatus,
                        ...data,
                        servers: Array.isArray(data.servers) ? data.servers : [],
                        tools: Array.isArray(data.tools) ? data.tools : [],
                    };
                    this.mcpError = data.last_error || '';
                    this.mcpLoadFailed = false;
                    if (onSuccess) onSuccess(data);
                    if (!data.last_error) {
                        const toastMsg = successToastMessage
                            || (successToastKey ? window.t(successToastKey) : '');
                        if (toastMsg) window.omlxToast?.('success', toastMsg);
                    }
                    return true;
                }
                if (res.error) console.error(`MCP action failed (${url}):`, res.error);
                this.mcpError = res.error ? window.t(fallbackErrorKey) : res.errorMessage;
                return false;
            },

            async reloadMcp() {
                if (this.mcpReloading) return;
                this.mcpReloading = true;
                const currentPath = this._normalizeTrackedSettingValue('mcp', 'config_path', this.globalSettings.mcp?.config_path);
                const savedPath = this.globalSettingsSnapshot
                    ? this._normalizeTrackedSettingValue('mcp', 'config_path', this.globalSettingsSnapshot.mcp?.config_path)
                    : currentPath;
                const shouldPersist = Boolean(this.globalSettingsSnapshot) && currentPath !== savedPath;
                const body = shouldPersist ? { config_path: currentPath, persist: true } : {};
                try {
                    await this._mcpAction('/admin/api/mcp/reload', {
                        body,
                        fallbackErrorKey: 'settings.mcp.reload_failed',
                        successToastKey: shouldPersist ? 'settings.mcp.save_reload_success' : 'settings.mcp.reload_success',
                        onSuccess: (data) => {
                            if (shouldPersist) {
                                const persistedPath = typeof data.config_path === 'string'
                                    ? data.config_path.trim()
                                    : currentPath;
                                if (this.globalSettings.mcp) {
                                    this.globalSettings.mcp.config_path = persistedPath;
                                }
                                if (this.globalSettingsSnapshot?.mcp) {
                                    this.globalSettingsSnapshot.mcp.config_path = persistedPath;
                                }
                            }
                        },
                    });
                } finally {
                    this.mcpReloading = false;
                }
            },

            announceMcpSuccess(message) {
                const text = String(message ?? '').trim();
                if (!text) return;
                if (typeof window.omlxToast === 'function') {
                    window.omlxToast('success', text);
                } else {
                    window.omlxAnnounce?.(text, 'polite');
                }
            },

            mcpToolsToggleLabel(srv) {
                const count = Number(srv?.tools_count || 0);
                const name = srv?.name || '';
                const template = window.t?.('settings.mcp.tools_toggle_label');
                if (template && template !== 'settings.mcp.tools_toggle_label') {
                    return template.replace('{count}', count).replace('{server}', name);
                }
                return `${count} tools for ${name}`;
            },

            mcpReconnectButtonLabel(serverName) {
                const name = serverName || '';
                if (this.mcpReconnecting[name]) {
                    const template = window.t?.('settings.mcp.reconnecting_server_label');
                    if (template && template !== 'settings.mcp.reconnecting_server_label') {
                        return template.replace('{server}', name);
                    }
                    return `Reconnecting ${name}…`;
                }
                const template = window.t?.('settings.mcp.reconnect_server_label');
                if (template && template !== 'settings.mcp.reconnect_server_label') {
                    return template.replace('{server}', name);
                }
                return `Reconnect ${name}`;
            },

            async reconnectMcpServer(serverName) {
                if (!serverName || this.mcpReconnecting[serverName]) return;
                this.mcpReconnecting = { ...this.mcpReconnecting, [serverName]: true };
                try {
                    const ok = await this._mcpAction('/admin/api/mcp/reconnect', {
                        body: { server: serverName },
                        fallbackErrorKey: 'settings.mcp.reconnect_failed',
                    });
                    if (ok) {
                        const updated = this.mcpStatus.servers.find((s) => s.name === serverName);
                        if (!this.mcpError && (!updated || (!updated.error && updated.state !== 'error'))) {
                            const stateLabel = this.mcpStateLabel(updated?.state || 'connected');
                            const template = window.t?.('settings.mcp.reconnect_success');
                            const msg = (template && template !== 'settings.mcp.reconnect_success')
                                ? template.replace('{server}', serverName).replace('{state}', stateLabel)
                                : `Reconnected ${serverName} (${stateLabel}).`;
                            this.announceMcpSuccess(msg);
                        }
                    }
                } finally {
                    const next = { ...this.mcpReconnecting };
                    delete next[serverName];
                    this.mcpReconnecting = next;
                }
            },

            async refreshMcpTools() {
                if (this.mcpRefreshingTools) return;
                this.mcpRefreshingTools = true;
                try {
                    const ok = await this._mcpAction('/admin/api/mcp/refresh-tools', {
                        fallbackErrorKey: 'settings.mcp.refresh_tools_failed',
                    });
                    if (ok && !this.mcpError) {
                        const count = Number(this.mcpStatus.tools_count ?? this.mcpStatus.tools.length ?? 0);
                        const template = window.t?.('settings.mcp.refresh_tools_success');
                        const msg = (template && template !== 'settings.mcp.refresh_tools_success')
                            ? template.replace('{count}', count)
                            : `MCP tools refreshed (${count} tools).`;
                        this.announceMcpSuccess(msg);
                    }
                } finally {
                    this.mcpRefreshingTools = false;
                }
            },

            toggleMcpServerTools(serverName) {
                this.mcpExpandedServers = {
                    ...this.mcpExpandedServers,
                    [serverName]: !this.mcpExpandedServers[serverName],
                };
            },

            mcpStateLabel(state) {
                if (state === 'connected') return window.t('settings.mcp.state_connected');
                if (state === 'connecting') return window.t('settings.mcp.state_connecting');
                if (state === 'error') return window.t('settings.mcp.state_error');
                return window.t('settings.mcp.state_disconnected');
            },

            async toggleUnauthenticatedInference() {
                const auth = this.globalSettings.auth;
                if (!auth.allow_unauthenticated_inference) {
                    const confirmed = await window.omlxConfirm({
                        title: window.t('feedback.confirm.danger_title'),
                        message: window.t('settings.auth.keyless_inference_confirm'),
                        variant: 'danger',
                    });
                    if (!confirmed) return;
                }
                auth.allow_unauthenticated_inference = !auth.allow_unauthenticated_inference;
            },

            isLoopbackBindHost(value) {
                const hosts = String(value || '')
                    .split(',')
                    .map(host => host.trim().toLowerCase())
                    .filter(Boolean);
                if (hosts.length === 0) return false;
                return hosts.every(host => {
                    if (host.replace(/\.+$/, '') === 'localhost') return true;
                    if (!host.includes(':')) {
                        const parts = host.split('.');
                        return parts.length === 4 && parts[0] === '127'
                            && parts.every(part => /^(0|[1-9]\d{0,2})$/.test(part)
                                && Number(part) <= 255);
                    }
                    // Normalize IPv6, including expanded and IPv4-mapped forms.
                    // A scope ID does not change whether an address is loopback.
                    const [address, scope, extra] = host.split('%');
                    if (extra !== undefined || scope === '') return false;
                    if (!/^[0-9a-f:.]+$/.test(address)) return false;
                    try {
                        const normalized = new URL(`http://[${address}]/`).hostname;
                        return normalized === '[::1]'
                            || /^\[::ffff:7f[0-9a-f]{2}:[0-9a-f]{1,4}\]$/.test(normalized);
                    } catch {
                        return false;
                    }
                });
            },

            async saveGlobalSettings() {
                if (this.saving || this.resettingGlobalSettings) return;
                this.saving = true;
                this.saveSuccess = false;
                this.saveError = '';

                // Validate required fields
                const errors = [];
                const s = this.globalSettings;
                if (!s.server.host) errors.push(window.t('settings.server.host'));
                if (!s.server.port) errors.push(window.t('settings.server.port'));
                if (!s.server.max_audio_upload_size) errors.push(window.t('settings.advanced.max_audio_upload_size'));
                if (!s.model.model_dirs || !s.model.model_dirs.some(d => d.trim())) errors.push(window.t('js.error.model_directory'));
                if (!s.scheduler.max_concurrent_requests) errors.push(window.t('settings.resource.max_concurrent_requests'));
                if (!s.scheduler.embedding_batch_size) errors.push(window.t('settings.resource.embedding_batch_size'));
                if (!s.cache.ssd_cache_max_size) errors.push(window.t('js.error.max_cache_size'));
                if (!s.sampling.max_context_window) errors.push(window.t('js.error.max_context_window'));
                if (!s.sampling.max_tokens) errors.push(window.t('settings.generation.max_tokens'));
                if (s.cache.gdn_snapshot_storage === 'ssd_sidecar' && s.cache.hot_cache_only) {
                    errors.push(window.t('js.error.gdn_sidecar_hot_cache_conflict'));
                }

                if (errors.length > 0) {
                    this.saveError = window.t('js.error.required_fields').replace('{fields}', errors.join(', '));
                    this.saving = false;
                    return;
                }

                if (!this.isLoopbackBindHost(s.server.host)) {
                    s.auth.skip_api_key_verification = false;
                    if (!s.auth.api_key && !s.auth.api_key_set) {
                        this.saveError = window.t('js.error.api_key_required_network');
                        this.saving = false;
                        return;
                    }
                }

                // Validate API key if provided
                if (s.auth.api_key) {
                    if (s.auth.api_key.length < 4) {
                        this.saveError = window.t('js.error.api_key_min_length');
                        this.saving = false;
                        return;
                    }
                    if (/\s/.test(s.auth.api_key)) {
                        this.saveError = window.t('js.error.api_key_no_whitespace');
                        this.saving = false;
                        return;
                    }
                }

                try {
                    const res = await this._postGlobalSetting(this.globalSettingsPayload(), {
                        redirectOn401: true,
                        fallbackErrorKey: 'js.error.save_settings_failed',
                    });
                    if (res.redirected) return;
                    if (res.ok) {
                        this.saveSuccess = true;
                        this.saveMessage = res.data.message || window.t('js.success.settings_saved');
                        // Refresh settings, stats and model list (cache changes unload models)
                        await this.loadGlobalSettings();
                        this.snapshotGlobalSettings();
                        await this.loadStats();
                        await this.loadModels();
                        setTimeout(() => { this.saveSuccess = false; }, 5000);
                        if (this.globalDefaultsPending) {
                            this.globalDefaultsPending = false;
                            window.location.reload();
                        }
                    } else {
                        if (res.error) console.error('Failed to save global settings:', res.error);
                        this.saveError = res.error ? window.t('js.error.save_settings_failed') : res.errorMessage;
                    }
                } finally {
                    this.saving = false;
                }
            },

            // Sub key management
            generateSubKey() {
                const chars = 'abcdefghijklmnopqrstuvwxyz0123456789';
                const rand = Array.from(crypto.getRandomValues(new Uint8Array(16)))
                    .map(b => chars[b % chars.length]).join('');
                this.newSubKeyValue = 'omlx-' + rand;
                this.showNewSubKey = true;
            },

            async createSubKey() {
                this.subKeyError = '';
                if (!this.newSubKeyValue || this.newSubKeyValue.length < 4) {
                    this.subKeyError = window.t('js.error.api_key_min_length');
                    return;
                }
                if (/\s/.test(this.newSubKeyValue)) {
                    this.subKeyError = window.t('js.error.api_key_no_whitespace');
                    return;
                }
                const keyVal = this.newSubKeyValue;
                const keyName = this.newSubKeyName;
                const res = await this._apiJson('/admin/api/sub-keys', {
                    method: 'POST',
                    body: { key: keyVal, name: keyName },
                    fallbackErrorKey: 'js.error.save_settings_failed',
                });
                if (res.redirected) return;
                if (res.ok) {
                    const createdSubKey = res.data?.sub_key || {
                        key: keyVal,
                        name: keyName || '',
                        created_at: new Date().toISOString(),
                    };
                    const currentKeys = Array.isArray(this.globalSettings.auth.sub_keys)
                        ? this.globalSettings.auth.sub_keys
                        : [];
                    this.globalSettings.auth.sub_keys = [...currentKeys, createdSubKey];
                    this.newSubKeyValue = '';
                    this.newSubKeyName = '';
                    this.showNewSubKeyForm = false;
                    this.showNewSubKey = false;
                } else {
                    this.subKeyError = res.error ? window.t('js.error.save_settings_failed') : res.errorMessage;
                }
            },

            async deleteSubKey(key) {
                const confirmed = await window.omlxConfirm({
                    title: window.t('feedback.confirm.danger_title'),
                    message: window.t('settings.auth.sub_keys_delete_confirm'),
                    variant: 'danger',
                });
                if (!confirmed) return;
                const res = await this._apiJson('/admin/api/sub-keys', {
                    method: 'DELETE',
                    body: { key },
                    fallbackErrorKey: 'js.error.delete_sub_key_failed',
                    alertError: true,
                });
                if (res.ok) {
                    const currentKeys = Array.isArray(this.globalSettings.auth.sub_keys)
                        ? this.globalSettings.auth.sub_keys
                        : [];
                    this.globalSettings.auth.sub_keys = currentKeys.filter(sk => sk?.key !== key);
                    if (this.showSubKeys && Object.hasOwn(this.showSubKeys, key)) {
                        delete this.showSubKeys[key];
                    }
                    window.omlxToast?.('success', window.t('js.success.sub_key_deleted'));
                } else if (res.error) {
                    console.error('Failed to delete sub key:', res.error);
                }
            },

            async loadModels() {
                const res = await this._apiJson('/admin/api/models', {
                    fallbackErrorKey: 'models.manager.load_error_fallback',
                    formatError: true,
                });
                if (res.ok) this.models = res.data.models || [];
                return res;
            },

            async refreshManagerStatus() {
                if (this._managerStatusRefreshing) return;
                this._managerStatusRefreshing = true;
                try {
                    const modelsRes = await this.loadModels();
                    if (modelsRes?.redirected) return;
                    if (modelsRes && modelsRes.ok === false) {
                        this.managerModelsError = modelsRes.errorMessage
                            || window.t('models.manager.load_error_fallback');
                        this.managerModelsLoadState = 'error';
                    } else if (!this._managerModelsInFlight) {
                        this.managerModelsError = '';
                        this.managerModelsLoadState = this.unifiedManagerModels.length > 0 ? 'ready' : 'empty';
                    }
                } finally {
                    this._managerStatusRefreshing = false;
                }
            },

            async refreshManagerModels({ silent = false } = {}) {
                if (this.managerModelsRefreshing || (silent && this._managerModelsInFlight)) return;
                const seq = (this._managerRefreshSeq || 0) + 1;
                this._managerRefreshSeq = seq;
                const prevError = this.managerModelsError;
                const hadError = Boolean(prevError);
                let recoveredState = null;
                this._managerModelsInFlight = true;
                if (!silent) {
                    this.managerModelsRefreshing = true;
                    if (this.unifiedManagerModels.length === 0 && !hadError) {
                        this.managerModelsLoadState = 'loading';
                    }
                    if (typeof window.omlxAnnounce === 'function') {
                        window.omlxAnnounce(window.t('models.manager.loading'), 'polite');
                    }
                }
                try {
                    const [modelsRes, hfRes] = await Promise.all([
                        this.loadModels(),
                        this.loadHFModels(),
                    ]);
                    if (seq !== this._managerRefreshSeq) return;
                    if (modelsRes?.redirected || hfRes?.redirected) return;
                    const failedRes = (modelsRes && modelsRes.ok === false ? modelsRes : null)
                        || (hfRes && hfRes.ok === false ? hfRes : null);
                    if (failedRes) {
                        const nextError = failedRes.errorMessage
                            || window.t('models.manager.load_error_fallback');
                        this.managerModelsError = nextError;
                        this.managerModelsLoadState = 'error';
                        if (!silent && prevError && prevError === nextError
                            && typeof window.omlxAnnounce === 'function') {
                            window.omlxAnnounce(
                                `${window.t('models.manager.load_error_title')}. ${nextError}`,
                                'assertive',
                            );
                        }
                    } else {
                        const count = this.unifiedManagerModels.length;
                        const nextState = count > 0 ? 'ready' : 'empty';
                        this.managerModelsError = '';
                        this.managerModelsLoadState = nextState;
                        if (!silent) {
                            if (typeof window.omlxAnnounce === 'function') {
                                const msg = nextState === 'ready'
                                    ? window.t('models.manager.models_count').replace('{count}', count)
                                    : window.t('models.manager.no_models');
                                window.omlxAnnounce(msg, 'polite');
                            }
                            if (hadError) {
                                recoveredState = nextState;
                            }
                        }
                    }
                } finally {
                    if (seq === this._managerRefreshSeq) {
                        this._managerModelsInFlight = false;
                    }
                    if (!silent) this.managerModelsRefreshing = false;
                }
                if (recoveredState && window.omlxCommon && typeof window.omlxCommon.focusFirstVisible === 'function') {
                    const targets = recoveredState === 'ready'
                        ? ['#models-manager-search', '#models-manager-refresh-btn']
                        : ['#models-manager-open-downloader-btn', '#models-manager-refresh-btn'];
                    const restoreFocus = () => {
                        if (seq !== this._managerRefreshSeq) return;
                        window.omlxCommon.focusFirstVisible(targets);
                    };
                    if (typeof this.$nextTick === 'function') {
                        // Alpine x-show reveals elements via requestAnimationFrame (or setTimeout when hidden).
                        this.$nextTick(() => {
                            if (typeof requestAnimationFrame === 'function'
                                && (typeof document === 'undefined' || document.visibilityState === 'visible')) {
                                requestAnimationFrame(restoreFocus);
                            } else if (typeof setTimeout === 'function') {
                                setTimeout(restoreFocus, 0);
                            } else {
                                restoreFocus();
                            }
                        });
                    } else {
                        restoreFocus();
                    }
                }
            },

            async reloadModels() {
                if (this.reloading) return;
                this.reloading = true;
                try {
                    const res = await this._apiJson('/admin/api/reload', {
                        method: 'POST', fallbackErrorKey: 'js.error.reload_failed', alertError: true,
                    });
                    if (res.ok) await this.refreshManagerModels({ silent: true });
                } finally {
                    this.reloading = false;
                }
            },

            async updateModelSetting(modelId, field, value) {
                const res = await this._apiJson(`/admin/api/models/${encodeURIComponent(modelId)}/settings`, {
                    method: 'PUT', body: { [field]: value }, fallbackErrorKey: 'js.error.update_model_setting_failed', formatError: true, alertError: true,
                });
                if (!res.ok) {
                    if (!res.redirected) await this.loadModels();
                    return;
                }
                const key = field === 'is_pinned' ? 'pinned' : field;
                if (key === 'is_default' && value === true) {
                    this.models.forEach(m => { m.is_default = (m.id === modelId); });
                    if (this.selectedModel) {
                        this.selectedModel.is_default = (this.selectedModel.id === modelId);
                    }
                } else {
                    const model = this.models.find(m => m.id === modelId);
                    if (model) model[key] = value;
                    if (this.selectedModel && this.selectedModel.id === modelId) {
                        this.selectedModel[key] = value;
                    }
                }
            },

            modelActionError(modelId) {
                return (modelId && this.modelActionErrors[modelId]) || null;
            },

            setModelActionError(modelId, action, message) {
                if (!modelId) return;
                this.modelActionErrors = {
                    ...this.modelActionErrors,
                    [modelId]: { action, message: String(message || '') },
                };
            },

            clearModelActionError(modelId) {
                if (!modelId || !this.modelActionErrors[modelId]) return;
                const next = { ...this.modelActionErrors };
                delete next[modelId];
                this.modelActionErrors = next;
            },

            async retryModelAction(modelId) {
                const err = this.modelActionError(modelId);
                this.clearModelActionError(modelId);
                if (err && err.action === 'unload') {
                    return this.unloadModel(modelId);
                }
                if (err && err.action === 'delete') {
                    return this.deleteHFModel(modelId);
                }
                return this.loadModel(modelId);
            },

            symBlockBadgeLabel(symBlock) {
                if (!symBlock || typeof symBlock !== 'object') return '';
                const prefix = window.t('models.sym_block.badge_prefix');
                const rawPreset = typeof symBlock.preset === 'string' ? symBlock.preset.trim() : '';
                if (!rawPreset) return prefix;
                const formatted = /^w\d+s$/i.test(rawPreset) ? rawPreset.toUpperCase() : rawPreset;
                return `${prefix} ${formatted}`;
            },

            symBlockHadamardLabel(symBlock) {
                if (!symBlock || typeof symBlock !== 'object' || !symBlock.hadamard) return '';
                const gs = Number.isInteger(symBlock.group_size) && symBlock.group_size > 0 ? symBlock.group_size : 128;
                return `FWHT-${gs}`;
            },

            symBlockTooltip(symBlock) {
                if (!symBlock || typeof symBlock !== 'object') return '';
                const gs = Number.isInteger(symBlock.group_size) && symBlock.group_size > 0 ? symBlock.group_size : 128;
                const rawPreset = typeof symBlock.preset === 'string' ? symBlock.preset.trim() : '';
                const preset = rawPreset ? (/^w\d+s$/i.test(rawPreset) ? rawPreset.toUpperCase() : rawPreset) : '';
                const header = preset
                    ? `${window.t('models.sym_block.tooltip_prefix')} ${preset}`
                    : window.t('models.sym_block.tooltip_prefix');
                const parts = [header];
                if (symBlock.hadamard) parts.push(`FWHT-${gs}`);
                parts.push(`GS=${gs}`);
                parts.push(window.t('models.sym_block.nax_prefill'));
                return parts.join(' · ');
            },

            async loadModel(modelId) {
                this.clearModelActionError(modelId);
                const model = this.models.find(m => m.id === modelId);
                if (model) model.is_loading = true;
                const res = await this._apiJson(`/admin/api/models/${encodeURIComponent(modelId)}/load`, {
                    method: 'POST', fallbackErrorKey: 'js.error.load_model_failed', formatError: true,
                });
                if (!res.ok && !res.redirected) {
                    if (model) model.is_loading = false;
                    this.setModelActionError(
                        modelId,
                        'load',
                        res.errorMessage || window.t('js.error.load_model_failed'),
                    );
                } else if (res.ok) {
                    this.clearModelActionError(modelId);
                }
                if (!res.redirected) await this.loadModels();
            },

            async unloadModel(modelId) {
                this.clearModelActionError(modelId);
                const res = await this._apiJson(`/admin/api/models/${encodeURIComponent(modelId)}/unload`, {
                    method: 'POST', fallbackErrorKey: 'js.error.unload_model_failed', formatError: true,
                });
                if (res.ok) {
                    this.clearModelActionError(modelId);
                    const model = this.models.find(m => m.id === modelId);
                    if (model && res.data.status === 'ok') model.loaded = false;
                } else if (!res.redirected) {
                    this.setModelActionError(
                        modelId,
                        'unload',
                        res.errorMessage || window.t('js.error.unload_model_failed'),
                    );
                }
                if (!res.redirected) await this.loadModels();
            },

            async abortRequest(modelId, requestId) {
                await this._apiJson(
                    `/admin/api/models/${encodeURIComponent(modelId)}/requests/${encodeURIComponent(requestId)}/abort`,
                    { method: 'POST', fallbackErrorKey: 'js.error.stop_request_failed', alertError: true, ignoreStatuses: [404] }
                );
            },

            // ===== Profiles / Templates =====
            formValuesForProfile() {
                const ms = this.modelSettings;
                const out = {};
                const isDiffusion = !!ms.is_diffusion_model;

                for (const k of this.profileFields.universal.concat(this.profileFields.model_specific)) {
                    if (k === 'enable_thinking' && this.selectedModel?.thinking_forced) continue;
                    if (k === 'chat_template_kwargs' || k === 'forced_ct_kwargs') continue;  // handle below
                    if (isDiffusion && this.isDiffusionUnsupportedProfileField(k)) continue;
                    // A hidden A8 toggle stays unset rather than saved.
                    if (k.startsWith('a8_prefill_') && !this.showsA8Prefill(this.selectedModel)) continue;
                    if (k === 'thinking_budget_enabled') {
                        if (ms.enableThinkingBudget) out.thinking_budget_enabled = true;
                        continue;
                    }
                    if (k === 'thinking_budget_tokens') {
                        if (ms.enableThinkingBudget && ms.thinking_budget_tokens) {
                            out.thinking_budget_tokens = Number(ms.thinking_budget_tokens);
                        }
                        continue;
                    }
                    if (k === 'index_cache_freq') {
                        if (ms.enableIndexCache) out.index_cache_freq = ms.index_cache_freq || 4;
                        continue;
                    }
                    if (k === 'max_tool_result_tokens') {
                        if (ms.enableToolResultLimit && ms.max_tool_result_tokens) {
                            out.max_tool_result_tokens = Number(ms.max_tool_result_tokens);
                        }
                        continue;
                    }
                    if (k === 'gpu_power_limit_w') {
                        if (ms.enableGpuPowerLimit && ms.gpu_power_limit_w) {
                            out.gpu_power_limit_w = Number(ms.gpu_power_limit_w);
                        }
                        continue;
                    }
                    if (k === 'guided_grammar_enabled') {
                        out.guided_grammar_enabled = !!ms.guided_grammar_enabled;
                        continue;
                    }
                    if (k === 'guided_grammar') {
                        const g = ms.guided_grammar_enabled ? (ms.guided_grammar || '').trim() : '';
                        if (g) out.guided_grammar = g;
                        continue;
                    }
                    // Standard field: omit unset values entirely — the server
                    // treats absent universal keys as "reset to default" when
                    // the profile is applied (snapshot semantics).
                    let v = ms[k];
                    if (v === undefined || v === null || v === '') continue;
                    if (typeof v === 'string' && !isNaN(Number(v))) v = Number(v);
                    out[k] = v;
                }

                // Build chat_template_kwargs and forced_ct_kwargs from ctKwargEntries
                const ctk = {};
                const forced = [];
                for (const e of (ms.ctKwargEntries || [])) {
                    if (e.type === 'enable_thinking') {
                        if (isDiffusion) continue;
                        ctk.enable_thinking = e.value === 'true';
                        if (e.force) forced.push('enable_thinking');
                    } else if (e.type === 'reasoning_effort') {
                        if (isDiffusion) continue;
                        const rawEffort = e.custom ? e.customValue : e.value;
                        const effort = this.coerceKwargValue(rawEffort);
                        if (String(effort).trim() !== '') {
                            ctk.reasoning_effort = effort;
                            if (e.force) forced.push('reasoning_effort');
                        }
                    } else if (e.type === 'custom' && e.key && e.key.trim()) {
                        if (isDiffusion && this.isDiffusionUnsupportedCtKwarg(e.key.trim())) {
                            continue;
                        }
                        ctk[e.key.trim()] = this.coerceKwargValue(e.value);
                        if (e.force) forced.push(e.key.trim());
                    }
                }
                if (Object.keys(ctk).length > 0) out.chat_template_kwargs = ctk;
                if (forced.length > 0) out.forced_ct_kwargs = forced;

                return out;
            },
            formValuesForTemplate() {
                const full = this.formValuesForProfile();
                const out = {};
                for (const k of this.profileFields.universal) {
                    if (k in full) out[k] = full[k];
                }
                return out;
            },
            computeDrift() {
                if (!this.activeProfileName) { this.profilesDrift = false; return; }
                const active = this.profiles.find(p => p.name === this.activeProfileName);
                if (!active) { this.profilesDrift = false; return; }
                const form = this.formValuesForProfile();
                for (const [k, v] of Object.entries(active.settings || {})) {
                    if (JSON.stringify(form[k]) !== JSON.stringify(v)) {
                        this.profilesDrift = true;
                        return;
                    }
                }
                this.profilesDrift = false;
            },
            matchedPreset(settings) {
                // Return the preset whose universal-field settings match the current model
                // settings exactly, otherwise null. Used by the models list to show "which
                // preset was applied" as a pill without any server-side tracking.
                if (!settings || !this.presets || this.presets.length === 0) return null;
                const universal = this.profileFields.universal || [];
                if (universal.length === 0) return null;
                const canonical = v => {
                    if (v === undefined || v === null || v === false) return null;
                    if (typeof v === 'object') {
                        return JSON.stringify(v, Object.keys(v).sort());
                    }
                    return v;
                };
                for (const p of this.presets) {
                    const ps = p.settings || {};
                    let ok = true;
                    for (const k of universal) {
                        if (canonical(ps[k]) !== canonical(settings[k])) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) return p;
                }
                return null;
            },
            profileTooltip(profile) {
                const lines = [];
                if (profile?.expose_as_model && profile.model_id) {
                    lines.push(profile.model_id);
                }
                const description = (profile?.description || '').trim();
                if (description) lines.push(description);
                return lines.join('\n');
            },
            matchingProfileTemplate(profile) {
                if (!profile?.source_template) return null;
                const template = this.templates.find(t => t.name === profile.source_template);
                if (!template) return null;
                const canonical = value => {
                    if (Array.isArray(value)) return value.map(canonical);
                    if (value && typeof value === 'object') {
                        return Object.fromEntries(Object.keys(value).sort().map(k => [k, canonical(value[k])]));
                    }
                    return value;
                };
                return JSON.stringify(canonical(profile.settings || {})) === JSON.stringify(canonical(template.settings || {}))
                    ? template : null;
            },
            get visibleModelProfiles() {
                return this.profiles.filter(p => p.expose_as_model || !this.matchingProfileTemplate(p));
            },
            get activeTemplateName() {
                const profile = this.profiles.find(p => p.name === this.activeProfileName);
                return this.matchingProfileTemplate(profile)?.name || null;
            },
            async loadLoraAdapters(modelId) {
                this.loraAdapters = [];
                const res = await this._apiJson(`/admin/api/models/${encodeURIComponent(modelId)}/lora-adapters`);
                if (res.ok) this.loraAdapters = res.data.adapters || [];
            },
            loraAdapterOptions() {
                const current = this.modelSettings.lora_adapter;
                // A saved path outside the model folders still shows as selected.
                if (current && !this.loraAdapters.some(a => a.path === current)) {
                    return [{ id: current, path: current, problem: null }, ...this.loraAdapters];
                }
                return this.loraAdapters;
            },
            loraAdapterDisabled(a) {
                return !!a.problem && a.path !== this.modelSettings.lora_adapter;
            },
            loraAdapterLabel(a) {
                if (this.loraAdapterDisabled(a)) {
                    return [a.id, window.t('modal.model_settings.lora_adapter_unsupported')].join(' · ');
                }
                const parts = [a.id];
                if (a.rank) parts.push('r' + a.rank);
                if (a.size_formatted) parts.push(a.size_formatted);
                return parts.join(' · ');
            },
            selectedLoraAdapter() {
                const current = this.modelSettings.lora_adapter;
                return current ? this.loraAdapters.find(a => a.path === current) || null : null;
            },
            loraAdapterProblem() {
                return this.selectedLoraAdapter()?.problem || '';
            },
            async loadProfilesForModel(modelId) {
                const seq = this._applySeq;
                this.profiles = [];
                const res = await this._apiJson(`/admin/api/models/${encodeURIComponent(modelId)}/profiles`);
                if (res.ok && seq === this._applySeq) this.profiles = res.data.profiles || [];
            },
            async loadTemplates() {
                const res = await this._apiJson('/admin/api/profile-templates');
                if (res.ok) this.templates = res.data.templates || [];
            },
            async loadProfileFields() {
                const res = await this._apiJson('/admin/api/profile-fields');
                if (res.ok) {
                    this.profileFields = {
                        universal: res.data.universal || [],
                        model_specific: res.data.model_specific || [],
                    };
                }
            },

            async loadPresets() {
                // Use localStorage cache if present, otherwise fall back to the bundled file.
                const cached = localStorage.getItem('omlx_preset_cache');
                if (cached) {
                    try {
                        const parsed = JSON.parse(cached);
                        this.presets = parsed.presets || [];
                        return;
                    } catch (e) { /* corrupted, fall through */ }
                }
                try {
                    const r = await fetch('/admin/static/omlx_preset.json');
                    if (r.ok) {
                        const data = await r.json();
                        this.presets = data.presets || [];
                    }
                } catch (e) {
                    console.error('Failed to load bundled presets:', e);
                    window.omlxToast?.('warning', window.t('js.error.load_presets_failed'), { dedupeKey: 'load-presets' });
                }
            },

            async refreshPresets() {
                if (this.refreshingPresets) return;
                this.refreshingPresets = true;
                try {
                    const res = await this._apiJson('/admin/api/presets/refresh', {
                        method: 'POST',
                        fallbackErrorKey: 'js.error.refresh_presets_failed',
                        alertError: true,
                    });
                    if (res.ok) {
                        this.presets = res.data.presets || [];
                        localStorage.setItem('omlx_preset_cache', JSON.stringify(res.data));
                    } else if (res.error) {
                        console.error('Preset refresh failed:', res.error);
                    }
                } finally {
                    this.refreshingPresets = false;
                }
            },

            // Floating tooltip shared by preset/profile pills (position:fixed escapes
            // the scroll container's overflow clipping, unlike absolute+group-hover).
            tip: { visible: false, text: '', x: 0, y: 0 },
            _tipHideTimer: null,
            _tipTriggerEl: null,

            showTip(el, text) {
                if (!text) return;
                this.ensureOverlayDismissible();
                this.cancelHideTip();
                if (this._tipTriggerEl && this._tipTriggerEl !== el) {
                    window.omlxMenuTooltip?.unlinkDescribedBy(this._tipTriggerEl, 'dashboard-floating-tooltip');
                }
                this._tipTriggerEl = el;
                window.omlxMenuTooltip?.linkDescribedBy(el, 'dashboard-floating-tooltip');
                // A tooltip must share the dialog's top layer to remain visible.
                const tooltip = this.$refs.floatingTooltip;
                const container = el.closest('dialog') || this.$root;
                if (tooltip.parentElement !== container) {
                    Alpine.mutateDom(() => container.appendChild(tooltip));
                }
                const rect = el.getBoundingClientRect();
                this.tip = {
                    visible: true,
                    text: text,
                    x: rect.left + rect.width / 2,
                    y: rect.bottom + 6,
                };
            },
            cancelHideTip() {
                if (this._tipHideTimer) {
                    clearTimeout(this._tipHideTimer);
                    this._tipHideTimer = null;
                }
            },
            hideTip(immediate = false) {
                this.cancelHideTip();
                const close = () => {
                    this.tip.visible = false;
                    if (this._tipTriggerEl) {
                        window.omlxMenuTooltip?.unlinkDescribedBy(this._tipTriggerEl, 'dashboard-floating-tooltip');
                        this._tipTriggerEl = null;
                    }
                };
                if (immediate) {
                    close();
                    return;
                }
                const delay = window.omlxMenuTooltip?.DEFAULT_CLOSE_DELAY_MS ?? 150;
                this._tipHideTimer = setTimeout(() => {
                    this._tipHideTimer = null;
                    close();
                }, delay);
            },

            isDiffusionModel(model) {
                const modelType = String(model?.config_model_type || '')
                    .toLowerCase()
                    .replace(/-/g, '_');
                return DIFFUSION_CONFIG_MODEL_TYPES.has(modelType);
            },

            isDiffusionUnsupportedProfileField(field) {
                return DIFFUSION_UNSUPPORTED_PROFILE_FIELDS.has(field);
            },

            isDiffusionUnsupportedCtKwarg(key) {
                return DIFFUSION_UNSUPPORTED_CT_KWARGS.has(key);
            },

            draftModelSearchText(model) {
                return [
                    model?.id,
                    model?.name,
                    model?.model_path,
                    model?.source_repo_id,
                    model?.config_model_type,
                ].filter(Boolean).join(' ').toLowerCase();
            },

            isDraftModelBaseCandidate(model) {
                if (!model || model.virtual) return false;
                if (model.id === this.selectedModel?.id) return false;
                return model.model_type === 'llm' || model.model_type === 'vlm' || !model.model_type;
            },

            isDflashDraftModel(model) {
                const configType = String(model?.config_model_type || '').toLowerCase();
                if (DFLASH_DRAFTER_CONFIG_MODEL_TYPES.has(configType)) {
                    return true;
                }
                // DFlash 2 checkpoints are versioned ("-DFlash2"), so allow an
                // optional numeric suffix after the "dflash" token.
                return /(^|[-_/\s])dflash[0-9]*($|[-_/\s])/i.test(this.draftModelSearchText(model));
            },

            isVlmMtpDraftModel(model) {
                const configType = String(model?.config_model_type || '').toLowerCase();
                if (configType) {
                    return VLM_MTP_DRAFTER_CONFIG_MODEL_TYPES.has(configType);
                }
                return /assistant|(^|[-_/\s])mtp($|[-_/\s])/i.test(this.draftModelSearchText(model));
            },

            isSpecPrefillDraftModel(model) {
                return !this.isDflashDraftModel(model)
                    && !this.isVlmMtpDraftModel(model);
            },

            draftModelCandidates(filterFn, { fallbackToBase = true } = {}) {
                const base = (this.models || []).filter((model) => (
                    this.isDraftModelBaseCandidate(model)
                ));
                const filtered = base.filter(filterFn);
                return (filtered.length > 0 || !fallbackToBase) ? filtered : base;
            },

            specPrefillDraftModelCandidates() {
                return this.draftModelCandidates((model) => this.isSpecPrefillDraftModel(model));
            },

            dflashDraftModelCandidates() {
                return this.draftModelCandidates((model) => this.isDflashDraftModel(model));
            },

            aneFractionOptions(current, presets) {
                const options = (presets || []).map(value => ({value,
                    label: value.toLocaleString(undefined, {style: 'percent', maximumFractionDigits: 0})}));
                if (!options.some(option => option.value === current)) {
                    options.unshift({value: current, label: current.toLocaleString(undefined,
                        {style: 'percent', maximumFractionDigits: 2})});
                }
                return options;
            },



            vlmMtpDraftModelCandidates() {
                return this.draftModelCandidates(
                    (model) => this.isVlmMtpDraftModel(model),
                    { fallbackToBase: false },
                );
            },

            // Settings that materialize as per-request logits processors,
            // which the VLM MTP decode path cannot apply (#2399). Mirrors
            // vlm_mtp_processor_conflicts() in model_settings.py; neutral
            // values (repetition 1.0, presence 0.0) do not conflict.
            // Thinking budget is exempt: it is applied on the vlm_mtp path
            // at verify time (MTPProcessingSampler).
            vlmMtpProcessorConflict() {
                const ms = this.modelSettings;
                if (!ms) return false;
                const num = (v) => (v === null || v === undefined || v === '' ? null : Number(v));
                const rep = num(ms.repetition_penalty);
                const pres = num(ms.presence_penalty);
                return (rep !== null && rep !== 1.0)
                    || (pres !== null && pres !== 0.0)
                    || !!ms.guided_grammar_enabled;
            },

            // Coerce a raw kwarg string from the panel into its JSON type:
            // 'true'/'false' -> boolean, finite numeric strings -> number.
            coerceKwargValue(v) {
                if (v === 'true') return true;
                if (v === 'false') return false;
                if (String(v).trim() !== '') {
                    const numeric = Number(v);
                    if (Number.isFinite(numeric)) return numeric;
                }
                return v;
            },

            // The admin API answers a pydantic validation error with an array
            // of {loc, msg} objects. Printing that array directly shows
            // "[object Object]" and hides which field the server refused, so
            // the settings endpoints that can return one render it here.
            formatApiError(detail) {
                if (!detail) return '';
                if (Array.isArray(detail)) {
                    return detail.map(item => {
                        if (!item || typeof item !== 'object') return String(item);
                        const loc = Array.isArray(item.loc) ? item.loc : [];
                        const fields = ['body', 'query', 'path', 'header'].includes(loc[0])
                            ? loc.slice(1) : loc;
                        const path = fields.join('.');
                        const message = String(item.msg || item.message || '')
                            .replace(/^Value error, /, '');
                        const text = message || JSON.stringify(item);
                        return path ? `${path}: ${text}` : text;
                    }).filter(Boolean).join('; ');
                }
                if (typeof detail === 'object') {
                    return String(detail.message || detail.msg || JSON.stringify(detail));
                }
                return String(detail);
            },

            buildCtKwargEntries(chatTemplateKwargs, forcedCtKwargs, isDiffusion = false) {
                const ctk = chatTemplateKwargs || {};
                const forced = new Set(forcedCtKwargs || []);
                const entries = [];
                for (const [key, value] of Object.entries(ctk)) {
                    if (isDiffusion && this.isDiffusionUnsupportedCtKwarg(key)) {
                        continue;
                    }
                    if (key === 'enable_thinking') {
                        entries.push({
                            type: 'enable_thinking',
                            value: String(value),
                            force: forced.has('enable_thinking'),
                        });
                    } else if (key === 'reasoning_effort') {
                        const isPreset = typeof value === 'string'
                            && REASONING_EFFORT_PRESETS.has(value);
                        entries.push({
                            type: 'reasoning_effort',
                            value: isPreset ? value : 'low',
                            custom: !isPreset,
                            customValue: isPreset ? '' : String(value),
                            force: forced.has('reasoning_effort'),
                        });
                    } else {
                        entries.push({
                            type: 'custom',
                            key,
                            value: String(value),
                            force: forced.has(key),
                        });
                    }
                }
                return entries;
            },

        removeCtKwargEntry(idx, sourceEl = null) {
            const entries = this.modelSettings?.ctKwargEntries;
            if (!Array.isArray(entries) || idx < 0 || idx >= entries.length) return;
            const row = sourceEl?.closest?.('[data-ct-kwarg-row]') || null;
            const root = row?.parentElement || (typeof document !== 'undefined' ? document : null);
            entries.splice(idx, 1);
            const nextTick =
                typeof this.$nextTick === 'function' ? (fn) => this.$nextTick(fn) : undefined;
            window.omlxRestoreFocus?.(
                [
                    () => {
                        if (!root || typeof root.querySelectorAll !== 'function') return null;
                        const rows = Array.from(root.querySelectorAll('[data-ct-kwarg-row]'));
                        if (!rows.length) return null;
                        const targetIdx = Math.max(0, Math.min(idx, rows.length - 1));
                        return rows[targetIdx]?.querySelector('[data-ct-kwarg-remove]');
                    },
                    '#mms-add-kwarg-trigger',
                ],
                { nextTick },
            );
        },

            buildModelSettingsState(model, settings) {
                const s = settings || {};
                const isDiffusion = this.isDiffusionModel(model);
                const ctKwargEntries = this.buildCtKwargEntries(
                    s.chat_template_kwargs,
                    s.forced_ct_kwargs,
                    isDiffusion,
                );
                const isOcr = OCR_CONFIG_MODEL_TYPES.has(model?.config_model_type || '');
                return {
                    model_alias: s.model_alias || '',
                    additional_aliases: [...(s.additional_aliases || [])],
                    model_type_override: s.model_type_override || '',
                    max_context_window: s.max_context_window || null,
                    max_tokens: s.max_tokens || null,
                    temperature: isOcr ? 0.0 : (s.temperature ?? null),
                    top_p: s.top_p ?? null,
                    top_k: s.top_k ?? null,
                    repetition_penalty: s.repetition_penalty ?? null,
                    min_p: s.min_p ?? null,
                    presence_penalty: s.presence_penalty ?? null,
                    force_sampling: s.force_sampling || false,
                    enable_thinking: s.enable_thinking ?? null,
                    thinking_default: model?.thinking_default ?? null,
                    qwen4_ple_ssd_offload: model?.qwen4_ple_ssd_offload_forced === true
                        || s.qwen4_ple_ssd_offload === true,
                    qwen4_ple_ssd_offload_requested:
                        s.qwen4_ple_ssd_offload === true,
                    qwen4_ple_ssd_offload_supported:
                        model?.qwen4_ple_ssd_offload_supported === true,
                    qwen4_ple_ssd_offload_forced:
                        model?.qwen4_ple_ssd_offload_forced === true,
                    prefill_helper_supported: model?.prefill_helper_supported === true,
                    prefill_helper_node_id: s.prefill_helper_node_id || '',
                    prefill_helper_layers: s.prefill_helper_layers ? String(s.prefill_helper_layers) : '',
                    // Unset means on; only a saved false is off.
                    deepseek_v41_ced_prefill_enabled:
                        s.deepseek_v41_ced_prefill_enabled !== false,
                    deepseek_v41_ced_prefill_supported:
                        String(model?.config_model_type || '').toLowerCase().replaceAll('-', '_') === 'deepseek_v41',
                    activation_fp16_enabled: s.activation_fp16_enabled === true,
                    activation_fp16_supported: model?.activation_fp16_supported === true,
                    deepseek_v41_engram_ssd_offload: model?.deepseek_v41_engram_ssd_offload_forced === true
                        || s.deepseek_v41_engram_ssd_offload === true,
                    deepseek_v41_engram_ssd_offload_requested:
                        s.deepseek_v41_engram_ssd_offload === true,
                    deepseek_v41_engram_ssd_offload_supported:
                        model?.deepseek_v41_engram_ssd_offload_supported === true,
                    deepseek_v41_engram_ssd_offload_forced:
                        model?.deepseek_v41_engram_ssd_offload_forced === true,
                    hy4_engram_ssd_offload: s.hy4_engram_ssd_offload === true,
                    hy4_engram_ssd_offload_supported: model?.hy4_engram_ssd_offload_supported === true,
                    skip_vision_encoder: s.skip_vision_encoder === true,
                    enableThinkingBudget: !!(s.thinking_budget_tokens),
                    thinking_budget_tokens: s.thinking_budget_tokens || null,
                    enableGpuPowerLimit: !!(s.gpu_power_limit_w),
                    gpu_power_limit_w: s.gpu_power_limit_w || null,
                    gpu_power_limit_supported: model?.gpu_power_limit_supported === true,
                    guided_grammar_enabled: s.guided_grammar_enabled || false,
                    guided_grammar: s.guided_grammar || '',
                    enableToolResultLimit: !!(s.max_tool_result_tokens),
                    max_tool_result_tokens: s.max_tool_result_tokens || null,
                    reasoning_parser: s.reasoning_parser || '',
                    ttl_seconds: s.ttl_seconds ?? null,
                    enableIndexCache: !!(s.index_cache_freq),
                    index_cache_freq: s.index_cache_freq || null,
                    turboquant_kv_enabled: !isDiffusion && !model?.is_paroquant
                        && (s.turboquant_kv_enabled || false),
                    turboquant_kv_scheme: isDiffusion || model?.is_paroquant
                        ? 'turboquant' : (s.turboquant_kv_scheme || 'turboquant'),
                    turboquant_kv_bits: isDiffusion || model?.is_paroquant
                        ? 4 : (s.turboquant_kv_bits || 4),
                    moe_expert_offload_enabled: !isDiffusion && model?.moe_expert_offload_supported === true && !!s.moe_expert_offload_enabled,
                    moe_expert_offload_resident_fraction: s.moe_expert_offload_resident_fraction ?? 0.25,
                    moe_expert_offload_resident_percent: Number(((s.moe_expert_offload_resident_fraction ?? 0.25) * 100).toPrecision(15)),
                    moe_expert_offload_resident_touched: false,
                    moe_offload_allows_mtp: model?.moe_offload_allows_mtp === true,
                    a8_prefill_enabled: s.a8_prefill_enabled || false,
                    a8_prefill_min_tokens: s.a8_prefill_min_tokens ?? 128,
                    qwen35_ane_prefill_enabled: s.qwen35_ane_prefill_enabled || false,
                    qwen35_ane_prefill_sequence_length: s.qwen35_ane_prefill_sequence_length || 2048,
                    qwen35_ane_prefill_tail_padding_min_tokens: s.qwen35_ane_prefill_tail_padding_min_tokens ?? 0,
                    qwen35_ane_prefill_fraction: s.qwen35_ane_prefill_fraction ?? model?.ane_prefill_default_fraction ?? 0.53,
                    qwen35_ane_prefill_fused_down: s.qwen35_ane_prefill_fused_down || false,
                    qwen35_ane_prefill_max_layers: s.qwen35_ane_prefill_max_layers || 64,
                    qwen35_ane_prefill_dual_ane: s.qwen35_ane_prefill_dual_ane !== false,
                    qwen35_ane_prefill_gdn: s.qwen35_ane_prefill_gdn !== false,
                    qwen35_ane_prefill_gdn_fraction: s.qwen35_ane_prefill_gdn_fraction ?? 0.5,
                    qwen35_ane_prefill_gdn_max_layers: s.qwen35_ane_prefill_gdn_max_layers ?? 48,
                    qwen35_ane_prefill_cpu_enabled: s.qwen35_ane_prefill_cpu_enabled || false,
                    qwen35_ane_prefill_cpu_fraction: s.qwen35_ane_prefill_cpu_fraction ?? 0.135,
                    qwen35_ane_prefill_cpu_down_fraction: s.qwen35_ane_prefill_cpu_down_fraction ?? 0,
                    qwen35_ane_prefill_cpu_gdn_fraction: s.qwen35_ane_prefill_cpu_gdn_fraction ?? 0,
                    qwen35_ane_prefill_cpu_threads: s.qwen35_ane_prefill_cpu_threads ?? 8,
                    qwen35_ane_prefill_cpu_shared_resource: s.qwen35_ane_prefill_cpu_shared_resource !== false,
                    specprefill_enabled: s.specprefill_enabled || false,
                    specprefill_draft_model: s.specprefill_draft_model || '',
                    specprefill_keep_pct: s.specprefill_keep_pct ? String(s.specprefill_keep_pct) : '0.2',
                    specprefill_threshold: s.specprefill_threshold || null,
                    dflash_enabled: s.dflash_enabled || false,
                    dflash_draft_model: s.dflash_draft_model || '',
                    dflash_draft_quant_enabled: s.dflash_draft_quant_enabled !== false,
                    dflash_draft_quant_weight_bits: s.dflash_draft_quant_weight_bits || 4,
                    dflash_draft_quant_group_size: s.dflash_draft_quant_group_size || 64,
                    dflash_draft_window_size: s.dflash_draft_window_size ?? null,
                    dflash_block_size: s.dflash_block_size ?? null,
                    dflash_verify_mode: s.dflash_verify_mode || 'adaptive',
                    dflash_compatible: model?.dflash_compatible !== false,
                    dflash_compatibility_reason: model?.dflash_compatibility_reason || '',
                    mtp_enabled: s.mtp_enabled || false,
                    mtp_adaptive_max_depth: [3, 4, 5, 6, 7, 8].includes(s.mtp_adaptive_max_depth)
                        ? String(s.mtp_adaptive_max_depth) : '',
                    mtp_compatible: model?.mtp_compatible === true,
                    mtp_compatibility_reason: model?.mtp_compatibility_reason || '',
                    is_paroquant: model?.is_paroquant === true,
                    paroquant_reason: model?.paroquant_reason || '',
                    qwen35_ane_prefill_shared_fraction: s.qwen35_ane_prefill_shared_fraction ?? 1,
                    vlm_mtp_enabled: s.vlm_mtp_enabled || false,
                    vlm_mtp_draft_model: s.vlm_mtp_draft_model || '',
                    vlm_mtp_draft_block_size: s.vlm_mtp_draft_block_size ?? null,
                    lora_adapter: isDiffusion ? '' : (s.lora_adapter || ''),
                    loopcd_enabled: s.loopcd_enabled === true,
                    loopcd_skip_thinking: s.loopcd_skip_thinking === true,
                    ctKwargEntries,
                    is_diffusion_model: isDiffusion,
                    external_engine: s.external_engine || '',
                    external_engines: model?.external_engines || [],
                    model_format: model?.model_format || null,
                    trust_remote_code: s.trust_remote_code || false,
                    embedding_audio_enabled: s.embedding_audio_enabled || false,
                    embedding_audio_max_seconds: s.embedding_audio_max_seconds ?? null,
                };
            },

            moeExpertOffloadResidentInvalid() {
                const percent = Number(this.modelSettings.moe_expert_offload_resident_percent);
                return (
                    !Number.isFinite(percent)
                    || percent < MOE_EXPERT_OFFLOAD_MIN_PERCENT
                    || percent > MOE_EXPERT_OFFLOAD_MAX_PERCENT
                );
            },

            onMoeExpertOffloadResidentBlur() {
                // Preserve untouched API values outside the UI range.
                if (!this.modelSettings.moe_expert_offload_resident_touched) return;
                if (this.moeExpertOffloadResidentInvalid()) {
                    const percent = Number(this.modelSettings.moe_expert_offload_resident_percent);
                    this.modelSettings.moe_expert_offload_resident_percent = Math.min(
                        MOE_EXPERT_OFFLOAD_MAX_PERCENT,
                        Math.max(
                            MOE_EXPERT_OFFLOAD_MIN_PERCENT,
                            Number.isFinite(percent) ? percent : MOE_EXPERT_OFFLOAD_MIN_PERCENT,
                        ),
                    );
                }
                this.onMoeExpertOffloadResidentPercent();
            },

            loadMoeOffloadFit() {
                // Sized from the unsaved edits that change the estimate; refetch only when they change.
                const model = this.selectedModel;
                if (model?.moe_expert_offload_supported !== true) return;
                const payload = this.buildModelSettingsPayload(this.modelSettings);
                const params = new URLSearchParams();
                for (const key of ['mtp_enabled', 'qwen4_ple_ssd_offload', 'deepseek_v41_engram_ssd_offload']) {
                    params.set(key, String(!!payload[key]));
                }
                const url = `/admin/api/models/${encodeURIComponent(model.id)}/moe-offload-fit?${params}`;
                if (url === this.moeOffloadFitUrl) return;
                this.moeOffloadFitUrl = url;
                this.moeOffloadFit = null;
                return this._apiJson(url).then(({ ok, data }) => {
                    if (ok && this.moeOffloadFitUrl === url) this.moeOffloadFit = data;
                });
            },

            moeOffloadFitText() {
                const fit = this.moeOffloadFit;
                const key = fit?.status === 'fit' ? 'moe_expert_offload_fit' : 'moe_expert_offload_no_fit';
                return window.t(`modal.model_settings.${key}`)
                    .replace('{percent}', fit?.max_percent)
                    .replace('{size}', this.formatByteCount(fit?.bytes))
                    .replace('{reserve}', this.formatByteCount(fit?.reserve_bytes));
            },

            applyMoeOffloadFit() {
                if (this.moeOffloadFit?.status !== 'fit') return;
                this.modelSettings.moe_expert_offload_resident_percent = this.moeOffloadFit.max_percent;
                this.onMoeExpertOffloadResidentPercent();
            },

            onMoeExpertOffloadResidentPercent() {
                // Defer clamping until blur so partial input remains editable.
                this.modelSettings.moe_expert_offload_resident_touched = true;
                const percent = Number(this.modelSettings.moe_expert_offload_resident_percent);
                if (!this.moeExpertOffloadResidentInvalid()) {
                    this.modelSettings.moe_expert_offload_resident_fraction = Number((percent / 100).toPrecision(15));
                }
            },

            _resetPresetApplicableFields() {
                // Reset all fields a preset can touch so switching presets does not leave
                // stale values. Intentionally does NOT touch model_alias / model_type_override
                // / is_pinned / is_default / turboquant_* / dflash_* / specprefill_* / index_cache_*.
                const ms = this.modelSettings;
                ms.temperature = null;
                ms.top_p = null;
                ms.top_k = null;
                ms.min_p = null;
                ms.repetition_penalty = null;
                ms.presence_penalty = null;
                ms.force_sampling = false;
                ms.max_context_window = null;
                ms.max_tokens = null;
                ms.reasoning_parser = null;
                ms.guided_grammar_enabled = false;
                ms.guided_grammar = '';
                ms.ttl_seconds = null;
                ms.enable_thinking = null;
                ms.enableThinkingBudget = false;
                ms.thinking_budget_tokens = null;
                ms.enableGpuPowerLimit = false;
                ms.gpu_power_limit_w = null;
                ms.enableToolResultLimit = false;
                ms.max_tool_result_tokens = null;
                ms.ctKwargEntries = [];
            },

            applyPresetToForm(preset) {
                // Reset first so previous preset's fields (e.g. presence_penalty) do not stick.
                this._resetPresetApplicableFields();
                const s = preset.settings || {};
                const ms = this.modelSettings;
                const isDiffusion = !!ms.is_diffusion_model;
                for (const k of Object.keys(s)) {
                    if (isDiffusion
                        && k !== 'chat_template_kwargs'
                        && k !== 'forced_ct_kwargs'
                        && this.isDiffusionUnsupportedProfileField(k)) {
                        continue;
                    }
                    if (k === 'thinking_budget_enabled') {
                        ms.enableThinkingBudget = !!s[k];
                    } else if (k === 'max_tool_result_tokens') {
                        ms.enableToolResultLimit = s[k] != null;
                        ms.max_tool_result_tokens = s[k] ?? null;
                    } else if (k === 'gpu_power_limit_w') {
                        // Profiles may store 0 for "off".
                        ms.enableGpuPowerLimit = s[k] > 0;
                        ms.gpu_power_limit_w = s[k] > 0 ? s[k] : null;
                    } else if (k === 'guided_grammar_enabled') {
                        ms.guided_grammar_enabled = !!s[k];
                    } else if (k === 'guided_grammar') {
                        ms.guided_grammar = s[k] || '';
                    } else if (k === 'chat_template_kwargs' || k === 'forced_ct_kwargs') {
                        ms.ctKwargEntries = this.buildCtKwargEntries(
                            s.chat_template_kwargs,
                            s.forced_ct_kwargs,
                            isDiffusion,
                        );
                    } else {
                        ms[k] = s[k];
                    }
                }
                this.activeProfileName = null;
                this.profilesDrift = false;
            },

            setScope(scope) {
                this.profileScope = scope;
                try { localStorage.setItem('omlx_profile_scope', scope); } catch (e) {}
            },

            isValidProfileName(name) {
                // Mirror of the backend rule (validate_profile_name) and the
                // Mac app's isValidSlug. api_name is the exposed model ID
                // suffix (<model>:<api_name>), so it must be a clean slug.
                return /^[a-z0-9][a-z0-9_-]{0,31}$/.test((name || '').trim());
            },
            slugifyProfileApiName(value) {
                let slug = (value || '')
                    .normalize('NFKD')
                    .replace(/[\u0300-\u036f]/g, '')
                    .toLowerCase()
                    .replace(/[^a-z0-9_-]+/g, '-')
                    .replace(/-+/g, '-')
                    .replace(/^[-_]+|[-_]+$/g, '')
                    .slice(0, 32)
                    .replace(/[-_]+$/g, '');
                return slug || 'profile';
            },
            async _apiJson(url, { method = 'GET', body, headers, errorField, fallbackErrorKey, formatError = true, redirectOn401 = true, alertError = false, ignoreStatuses = [] } = {}) {
                const reqHeaders = {
                    ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
                    ...(headers || {}),
                };
                const hasHeaders = Object.keys(reqHeaders).length > 0;
                const init = method === 'GET' && !hasHeaders ? undefined : {
                    method,
                    ...(hasHeaders ? { headers: reqHeaders } : {}),
                    ...(body !== undefined ? { body: typeof body === 'string' ? body : JSON.stringify(body) } : {}),
                };
                try {
                    const r = await fetch(url, init);
                    if (redirectOn401 && r.status === 401) {
                        window.location.href = '/admin';
                        return { ok: false, status: 401, redirected: true, data: {} };
                    }
                    const data = (r.status === 204 || r.status === 304 || typeof r.json !== 'function')
                        ? {}
                        : await r.json().catch(() => ({}));
                    let errorMessage = '';
                    if (!r.ok && !ignoreStatuses.includes(r.status)) {
                        const raw = formatError ? this.formatApiError(data.detail) : data.detail;
                        errorMessage = raw || (fallbackErrorKey ? window.t(fallbackErrorKey) : `HTTP ${r.status}`);
                        if (errorField) this[errorField] = errorMessage;
                        if (alertError) window.omlxToast?.('error', errorMessage);
                    }
                    return { ok: r.ok, status: r.status, headers: r.headers, data, ...(errorMessage ? { errorMessage } : {}) };
                } catch (e) {
                    const detail = e && e.message ? e.message : String(e);
                    const fallback = fallbackErrorKey ? window.t(fallbackErrorKey) : '';
                    const msg = fallback
                        ? (fallback.includes('{message}') ? fallback.replace('{message}', detail) : (detail ? `${fallback}: ${detail}` : fallback))
                        : detail;
                    if (errorField) this[errorField] = msg;
                    if (alertError) window.omlxToast?.('error', fallbackErrorKey ? window.t(fallbackErrorKey) : msg);
                    return { ok: false, error: e, errorMessage: msg, data: {} };
                }
            },

            async _postGlobalSetting(body, opts = {}) {
                return this._apiJson('/admin/api/global-settings', { method: 'POST', body, redirectOn401: false, ...opts });
            },

            async createProfile() {
                const modelId = this.selectedModel?.id;
                const seq = this._applySeq;
                if (!this.selectedModel) return;
                this.profileError = '';
                const displayName = (this.newProfile.display_name || '').trim();
                if (!displayName) {
                    this.profileError = window.t('js.error.name_required');
                    return;
                }
                const apiName = (this.newProfile.api_name || this.slugifyProfileApiName(displayName)).trim();
                if (!this.isValidProfileName(apiName)) {
                    this.profileError = window.t('modal.model_settings.profiles.invalid_name');
                    return;
                }
                const autoId = 'p-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 6);
                const body = {
                    name: autoId,
                    display_name: displayName,
                    api_name: apiName,
                    description: (this.newProfile.description || '').trim() || null,
                    settings: this.formValuesForProfile(),
                    also_save_as_template: false,
                    expose_as_model: !!this.newProfile.expose_as_model,
                };
                const res = await this._apiJson(
                    `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/profiles`,
                    { method: 'POST', body, errorField: 'profileError', fallbackErrorKey: 'js.error.save_profile_failed', formatError: true }
                );
                if (!res.ok || this.selectedModel?.id !== modelId || seq !== this._applySeq) return;
                await this.applyProfileToForm(res.data.profile);
                await this.loadProfilesForModel(this.selectedModel.id);
                if (body.also_save_as_template) await this.loadTemplates();
                this.showNewProfileForm = false;
                this.newProfile = { display_name: '', api_name: '', api_name_touched: false, description: '', also_as_template: false };
            },
            async applyProfileToForm(profile, fromTemplate = false) {
                const modelId = this.selectedModel?.id;
                if (!modelId) return;
                const seq = ++this._applySeq;
                this.profileError = '';
                const res = await this._apiJson(
                    `/admin/api/models/${encodeURIComponent(modelId)}/${fromTemplate ? "profile-templates" : "profiles"}/${encodeURIComponent(profile.name)}/apply`,
                    { method: 'POST', errorField: 'profileError', fallbackErrorKey: 'js.error.apply_profile_failed' }
                );
                if (seq !== this._applySeq || this.selectedModel?.id !== modelId || !res.ok) return;
                const data = res.data;
                const activeName = data.settings?.active_profile_name || profile.name;
                const settings = {
                    ...(data.settings || {}),
                    active_profile_name: activeName,
                };
                this.modelSettings = this.buildModelSettingsState(
                    this.selectedModel,
                    settings,
                );
                if (this.selectedModel) {
                    this.selectedModel.settings = { ...settings };
                }
                this.activeProfileName = activeName;
                this.profilesDrift = false;
                this._modelSettingsBaseline = JSON.stringify(this.modelSettings);
                // Update the models list so the profile badge reflects the change
                const m = this.models.find(m => m.id === modelId);
                if (m) m.settings = { ...settings };
                await this.loadProfilesForModel(modelId);
            },
            async applyTemplateToForm(template) {
                await this.applyProfileToForm(template, true);
            },
            async deleteProfile(name) {
                if (!this.selectedModel) return;
                try {
                    const res = await this._apiJson(
                        `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/profiles/${encodeURIComponent(name)}`,
                        { method: 'DELETE' }
                    );
                    if (res.ok) {
                        if (this.activeProfileName === name) this.activeProfileName = null;
                        await this.loadProfilesForModel(this.selectedModel.id);
                    }
                } finally {
                    this.profileDeleteConfirm = null;
                }
            },
            updateProfileFromEdit(p) {
                // Edit-dialog save. Internal profile name stays stable; api_name
                // is the API-visible suffix used by exposed model IDs.
                this.profileError = '';
                const displayName = (p._editDisplayName ?? p.display_name ?? p.name).trim();
                const apiName = (p._editApiName ?? p.api_name ?? p.name).trim();
                const description = (p._editDescription ?? p.description ?? '').trim();
                const exposeAsModel = !!(p._editExposeAsModel ?? p.expose_as_model);
                if (!displayName) {
                    this.profileError = window.t('js.error.name_required');
                    return;
                }
                if (!this.isValidProfileName(apiName)) {
                    this.profileError = window.t('modal.model_settings.profiles.invalid_name');
                    return;
                }
                const patch = {
                    display_name: displayName,
                    api_name: apiName,
                    description: description,
                    expose_as_model: exposeAsModel,
                };
                return this.updateProfile(p.name, patch);
            },
            async updateProfileSettingsFromForm(p) {
                const updated = await this.updateProfile(p.name, {
                    settings: this.formValuesForProfile(),
                });
                if (updated && this.activeProfileName === p.name) {
                    await this.applyProfileToForm(updated);
                }
            },
            async updateProfile(name, patch) {
                // patch: { new_name?, display_name?, api_name?, description?, expose_as_model?, settings?, also_save_as_template? }
                if (!this.selectedModel) return;
                this.profileError = '';
                const res = await this._apiJson(
                    `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/profiles/${encodeURIComponent(name)}`,
                    { method: 'PUT', body: patch, errorField: 'profileError', fallbackErrorKey: 'js.error.update_profile_failed', formatError: true }
                );
                if (!res.ok) return;
                if (this.activeProfileName === name && patch.new_name) {
                    this.activeProfileName = patch.new_name;
                }
                await this.loadProfilesForModel(this.selectedModel.id);
                if (patch.also_save_as_template) await this.loadTemplates();
                this.editingProfile = null;
                return res.data.profile;
            },
            async createTemplate() {
                const modelId = this.selectedModel?.id;
                const seq = this._applySeq;
                this.profileError = '';
                const displayName = this.newTemplate.display_name.trim();
                if (!displayName) {
                    this.profileError = window.t('js.error.name_required');
                    return;
                }
                const autoId = 't-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 6);
                const res = await this._apiJson('/admin/api/profile-templates', {
                    method: 'POST',
                    body: {
                        name: autoId,
                        display_name: displayName,
                        description: this.newTemplate.description.trim() || null,
                        // Only universal fields — server will filter again defensively.
                        settings: this.formValuesForTemplate(),
                    },
                    errorField: 'profileError',
                    fallbackErrorKey: 'js.error.save_template_failed',
                    formatError: true,
                });
                if (!res.ok || this.selectedModel?.id !== modelId || seq !== this._applySeq) return;
                await this.loadTemplates();
                await this.applyTemplateToForm(res.data.template);
                this.showNewTemplateForm = false;
                this.newTemplate = { name: '', display_name: '', description: '' };
            },
            async updateTemplate(name, patch) {
                this.profileError = '';
                const res = await this._apiJson(
                    `/admin/api/profile-templates/${encodeURIComponent(name)}`,
                    { method: 'PUT', body: patch, errorField: 'profileError', fallbackErrorKey: 'js.error.update_template_failed', formatError: true }
                );
                if (!res.ok) return;
                await this.loadTemplates();
                const active = this.profiles.find(p => p.name === this.activeProfileName);
                if (patch.settings && active?.source_template === name) {
                    const template = this.templates.find(t => t.name === name);
                    if (template) await this.applyTemplateToForm(template);
                }
                this.editingTemplate = null;
            },
            async deleteTemplate(name) {
                try {
                    const res = await this._apiJson(`/admin/api/profile-templates/${encodeURIComponent(name)}`, { method: 'DELETE' });
                    if (res.ok) {
                        await this.loadTemplates();
                        if (this.selectedModel) await this.loadProfilesForModel(this.selectedModel.id);
                    }
                } finally {
                    this.templateDeleteConfirm = null;
                }
            },

            aneTuningForSelectedModel() {
                return !!this.selectedModel
                    && this.aneTuning.modelId === this.selectedModel.id;
            },

            aneTuningProgressPercent() {
                const current = Number(this.aneTuning.status?.current || 0);
                const total = Number(
                    this.aneTuning.status?.total || this.aneTuning.total || 0
                );
                if (total <= 0) return 0;
                return Math.max(0, Math.min(100, current / total * 100));
            },

            aneTuningRecommendationText() {
                const recommendation = this.aneTuning.status?.recommendation;
                if (!recommendation) return '';
                const measured = recommendation.processing_tps !== null
                    && recommendation.processing_tps !== undefined;
                const speed = Number(recommendation.processing_tps || 0).toFixed(1);
                const speedSuffix = measured
                    ? ` · ${speed} prompt tok/s`
                    : '';
                if (!recommendation.enabled) {
                    return window.t('js.ane_tune.winner_gpu_only') + speedSuffix;
                }
                if (recommendation.backend === 'k2') {
                    return window.t('js.ane_tune.winner_ane_dense')
                        .replace('{mlp}', Math.round(recommendation.mlp_fraction * 100))
                        .replace('{shared}', Math.round(recommendation.shared_fraction * 100))
                        + speedSuffix;
                }
                const parts = [
                    (recommendation.fused_down
                        ? window.t('js.ane_tune.fused_mlp')
                        : window.t('js.ane_tune.mlp')
                    ).replace(
                        '{pct}',
                        Math.round(Number(recommendation.mlp_fraction) * 100),
                    ),
                ];
                if (recommendation.gdn_enabled) {
                    parts.push(
                        window.t('js.ane_tune.gdn').replace(
                            '{pct}',
                            Math.round(Number(recommendation.gdn_fraction) * 100),
                        )
                    );
                } else {
                    parts.push(window.t('modal.model_settings.ane_gdn_off'));
                }
                if (recommendation.cpu_enabled) {
                    parts.push(
                        window.t('js.ane_tune.cpu_gate').replace(
                            '{pct}',
                            Math.round(Number(recommendation.cpu_fraction || 0) * 100),
                        ),
                        window.t('js.ane_tune.cpu_down').replace(
                            '{pct}',
                            Math.round(Number(recommendation.cpu_down_fraction || 0) * 100),
                        ),
                        window.t('js.ane_tune.cpu_gdn').replace(
                            '{pct}',
                            Math.round(Number(recommendation.cpu_gdn_fraction || 0) * 100),
                        ),
                    );
                }
                if (Number(recommendation.tail_padding_min_tokens || 0) > 0) {
                    parts.push(
                        window.t('js.ane_tune.pad_tails').replace(
                            '{n}',
                            Number(recommendation.tail_padding_min_tokens),
                        )
                    );
                }
                return window.t('js.ane_tune.winner_parts')
                    .replace('{parts}', parts.join(' · '))
                    + speedSuffix;
            },

            _scheduleANETuningPoll() {
                if (this._aneTuningPollTimer) {
                    clearTimeout(this._aneTuningPollTimer);
                }
                if (!this.aneTuning.running) return;
                this._aneTuningPollTimer = setTimeout(
                    () => this.pollANETuning(),
                    1000,
                );
            },

            async startANETuning() {
                if (!this.selectedModel || this.aneTuning.running) return;
                const modelId = this.selectedModel.id;
                if (this._aneTuningPollTimer) {
                    clearTimeout(this._aneTuningPollTimer);
                    this._aneTuningPollTimer = null;
                }
                this.aneTuning = {
                    tuningId: null,
                    modelId,
                    running: true,
                    cancelling: false,
                    applying: false,
                    applied: false,
                    total: 0,
                    status: null,
                    error: '',
                };
                try {
                    const { ok, data } = await this._apiJson('/admin/api/bench/ane-tune/start', {
                        method: 'POST',
                        body: {
                            model_id: modelId,
                            sequence_length: parseInt(
                                this.modelSettings.qwen35_ane_prefill_sequence_length
                            ) || 2048,
                            repeats: 2,
                            allow_cpu: this.aneTuningOverrides.allowCpu,
                            allow_cpu_gate: this.aneTuningOverrides.allowCpu && this.aneTuningOverrides.allowCpuGate,
                            allow_cpu_down: this.aneTuningOverrides.allowCpu && this.aneTuningOverrides.allowCpuDown,
                            allow_ane_gdn: this.aneTuningOverrides.allowAneGdn,
                            allow_cpu_gdn: this.aneTuningOverrides.allowCpu && this.aneTuningOverrides.allowAneGdn && this.aneTuningOverrides.allowCpuGdn,
                            allow_cpu_shared_resource: this.aneTuningOverrides.allowCpu && this.aneTuningOverrides.allowCpuSharedResource,
                        },
                        fallbackErrorKey: 'js.error.start_ane_tuning_failed',
                    });
                    if (!ok) {
                        this.aneTuning.running = false;
                        this.aneTuning.error = data.detail || window.t('js.error.start_ane_tuning_failed');
                        return;
                    }
                    this.aneTuning.tuningId = data.tuning_id;
                    this.aneTuning.total = Number(data.total || 0);
                if (typeof window.omlxAnnounce === 'function') {
                    window.omlxAnnounce(
                        window.t('modal.model_settings.qwen_ane_tune_preparing'),
                        'polite',
                    );
                }
                    await this.pollANETuning();
                } catch (error) {
                    this.aneTuning.running = false;
                    this.aneTuning.error = error.message || String(error);
                }
            },

            async pollANETuning() {
                const tuningId = this.aneTuning.tuningId;
                if (!tuningId || !this.aneTuning.running) return;
                const { ok, redirected, data, error } = await this._apiJson(
                    `/admin/api/bench/ane-tune/${encodeURIComponent(tuningId)}/results`,
                    { fallbackErrorKey: 'js.error.read_ane_tuning_progress_failed' },
                );
                if (redirected) return;
                if (!ok) {
                    this.aneTuning.running = false;
                    this.aneTuning.cancelling = false;
                    this.aneTuning.error = data.detail || error?.message || window.t('js.error.read_ane_tuning_progress_failed');
                    return;
                }
                if (this.aneTuning.tuningId !== tuningId) return;
                if (!data.termination_reason && data.status === 'error') {
                    data.termination_reason = data.error || data.message || window.t('js.error.ane_tuning_failed');
                }
                this.aneTuning.status = data;
                this.aneTuning.total = Number(data.total || this.aneTuning.total || 0);
                this.aneTuning.running = data.status === 'running';
                this.aneTuning.cancelling = false;
                if (data.status === 'error' || data.status === 'cancelled') {
                    this.aneTuning.error = '';
                }
                this._scheduleANETuningPoll();
            },

            async cancelANETuning() {
                const tuningId = this.aneTuning.tuningId;
                if (!tuningId || !this.aneTuning.running || this.aneTuning.cancelling) return;
                this.aneTuning.cancelling = true;
                const { ok, redirected, data, error } = await this._apiJson(
                    `/admin/api/bench/ane-tune/${encodeURIComponent(tuningId)}/cancel`,
                    { method: 'POST', fallbackErrorKey: 'js.error.cancel_ane_tuning_failed' },
                );
                if (redirected) return;
                if (!ok) {
                    this.aneTuning.cancelling = false;
                    this.aneTuning.error = data.detail || error?.message || window.t('js.error.cancel_ane_tuning_failed');
                    return;
                }
            if (typeof window.omlxAnnounce === 'function') {
                window.omlxAnnounce(window.t('bench.progress.cancelling'), 'polite');
            }
                await this.pollANETuning();
            },

            async applyANETuningRecommendation() {
                if (!this.selectedModel || !this.aneTuningForSelectedModel()) return;
                const recommendation = this.aneTuning.status?.recommendation;
                if (!recommendation || this.aneTuning.applying) return;
                const patch = {
                    qwen35_ane_prefill_enabled: !!recommendation.enabled,
                    qwen35_ane_prefill_sequence_length: Number(recommendation.sequence_length),
                };
                if (recommendation.enabled) {
                    patch.qwen35_ane_prefill_fraction = Number(recommendation.mlp_fraction);
                }
                if (recommendation.backend === 'k2') {
                    if (recommendation.enabled) {
                        patch.qwen35_ane_prefill_shared_fraction = Number(recommendation.shared_fraction);
                    }
                } else {
                    patch.qwen35_ane_prefill_tail_padding_min_tokens = Number(recommendation.tail_padding_min_tokens || 0);
                    if (recommendation.enabled) {
                        patch.qwen35_ane_prefill_fused_down = !!recommendation.fused_down;
                        patch.qwen35_ane_prefill_gdn = !!recommendation.gdn_enabled;
                        if (recommendation.gdn_enabled) {
                            patch.qwen35_ane_prefill_gdn_fraction = Number(
                                recommendation.gdn_fraction
                            );
                        }
                        patch.qwen35_ane_prefill_cpu_enabled = !!recommendation.cpu_enabled;
                        patch.qwen35_ane_prefill_cpu_fraction = Number(
                            recommendation.cpu_fraction || 0
                        );
                        patch.qwen35_ane_prefill_cpu_down_fraction = Number(
                            recommendation.cpu_down_fraction || 0
                        );
                        patch.qwen35_ane_prefill_cpu_gdn_fraction = Number(
                            recommendation.cpu_gdn_fraction || 0
                        );
                        if (recommendation.cpu_threads !== null
                            && recommendation.cpu_threads !== undefined) {
                            patch.qwen35_ane_prefill_cpu_threads = Number(
                                recommendation.cpu_threads
                            );
                        }
                        if (recommendation.cpu_shared_resource !== null
                            && recommendation.cpu_shared_resource !== undefined) {
                            patch.qwen35_ane_prefill_cpu_shared_resource =
                                !!recommendation.cpu_shared_resource;
                        }
                    }
                }
                this.aneTuning.applying = true;
                this.aneTuning.error = '';
                try {
                    const res = await this._apiJson(
                        `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/settings`,
                        {
                            method: 'PUT',
                            body: patch,
                            fallbackErrorKey: 'js.error.apply_ane_tuning_result_failed',
                        },
                    );
                    if (res.redirected) return;
                    if (!res.ok) {
                        this.aneTuning.error = res.errorMessage;
                        return;
                    }
                    Object.assign(this.modelSettings, patch);
                    this._modelSettingsBaseline = JSON.stringify(this.modelSettings);
                    const model = this.models.find(item => item.id === this.selectedModel.id);
                    if (model && res.data.settings) {
                        model.settings = { ...res.data.settings };
                    }
                    this.aneTuning.applied = true;
                if (typeof window.omlxAnnounce === 'function') {
                    window.omlxAnnounce(
                        window.t('modal.model_settings.qwen_ane_tune_applied'),
                        'polite',
                    );
                }
                } finally {
                    this.aneTuning.applying = false;
                }
            },

            async refreshOpenModelSettings() {
                if (!this.showModelSettingsModal || !this.selectedModel) return;
                const modelId = this.selectedModel.id;
                const baseline = this._modelSettingsBaseline;
                if (JSON.stringify(this.modelSettings) !== baseline) return;
                if (this.showNewProfileForm || this.showNewTemplateForm || this.editingProfile || this.editingTemplate) return;
                await this.loadModels();
                if (!this.showModelSettingsModal || this.selectedModel?.id !== modelId
                    || JSON.stringify(this.modelSettings) !== baseline) return;
                const model = this.models.find(m => m.id === modelId);
                if (model) await this.openModelSettings(model, true);
            },
            async openModelSettings(model, preservingEdits = false) {
                const baseline = JSON.stringify(this.modelSettings);
                const seq = ++this._applySeq;
                this.profileError = '';
                this.showNewProfileForm = false;
                this.showNewTemplateForm = false;
                this.editingProfile = null;
                this.editingTemplate = null;
                this.profileDeleteConfirm = null;
                this.templateDeleteConfirm = null;
                const isDiffusion = this.isDiffusionModel(model);
                this.activeProfileName = isDiffusion
                    ? null
                    : ((model.settings && model.settings.active_profile_name) || null);
                if (isDiffusion) {
                    this.profiles = [];
                    this.templates = [];
                    this.profilesDrift = false;
                } else {
                    try {
                        const saved = localStorage.getItem('omlx_profile_scope');
                        if (saved === 'preset' || saved === 'global' || saved === 'model') {
                            this.profileScope = saved;
                        }
                    } catch (e) {}
                    await Promise.all([
                        this.loadProfilesForModel(model.id),
                        this.loadTemplates(),
                        this.loadLoraAdapters(model.id),
                    ]);
                    if (this.reasoningParsers.length === 0) {
                        const { ok, redirected, data } = await this._apiJson('/admin/api/grammar/parsers');
                        if (redirected) return;
                        if (ok) this.reasoningParsers = data;
                    }
                }
                if (seq !== this._applySeq) return;
                if (preservingEdits && (!this.showModelSettingsModal
                    || this.selectedModel?.id !== model.id
                    || JSON.stringify(this.modelSettings) !== baseline)) return;
                this.selectedModel = model;
                // A fresh open re-sizes; a focus refresh keeps the current hint.
                if (!preservingEdits) this.moeOffloadFitUrl = null;
                this.modelSettings = this.buildModelSettingsState(
                    model,
                    model.settings || {},
                );
                if (isDiffusion) {
                    this.profilesDrift = false;
                } else {
                    this.computeDrift();
                }
                this._modelSettingsBaseline = JSON.stringify(this.modelSettings);
                if (!preservingEdits) {
                    this.modelSettingsTab = 'essentials';
                    this.clearModelSettingsSearch();
                    this.presetsDrawerOpen = false;
                    this.settingsApply.open = false;
                    this.modelSettingsValidation = { tab: null, field: null, message: '', elementId: null };
                    this.modelSettingsSaveError = '';
                    this.modelSettingsStatusBanner = { visible: false, tone: 'info', message: '' };
                }
                this.showModelSettingsModal = true;
                if (!preservingEdits) this.openPrefillHelper(model);
                this.$nextTick(() => {
                    if (this.$refs.modelSettingsBody) this.$refs.modelSettingsBody.scrollTop = 0;
                });
            },

            async pollPrefillLending() {
                if (this.globalSettings.server.distributed_inference_active && !document.hidden) {
                    const { ok, data } = await this._apiJson('/admin/api/prefill-helper/lending', { redirectOn401: false });
                    if (ok) this.prefillLending = data.active ? data : null;
                } else if (!this.globalSettings.server.distributed_inference_active) {
                    this.prefillLending = null;
                }
                setTimeout(() => this.pollPrefillLending(), 5000);
            },

            async stopPrefillLending() {
                await this._apiJson('/admin/api/prefill-helper/lending/stop', { method: 'POST', redirectOn401: false });
                this.prefillLending = null;
            },

            prefillLendingText() {
                const lending = this.prefillLending;
                if (!lending) return '';
                return window.t('dashboard.prefill_lending')
                    .replaceAll('{host}', lending.host || '?')
                    .replace('{n}', lending.layers ?? '')
                    .replace('{model}', String(lending.model || '').split('/').pop());
            },

            openPrefillHelper(model) {
                if (this._prefillHelperPollTimer) {
                    clearTimeout(this._prefillHelperPollTimer);
                    this._prefillHelperPollTimer = null;
                }
                this.prefillHelper = {
                    modelId: model.id,
                    candidates: [],
                    loading: false,
                    status: model.prefill_helper || null,
                    busy: false,
                    original: {
                        prefill_helper_node_id: model.settings?.prefill_helper_node_id || null,
                        prefill_helper_layers: model.settings?.prefill_helper_layers ?? null,
                    },
                    applied: false,
                    checked: false,
                };
                if (!model.prefill_helper_supported
                    || !this.globalSettings.server.distributed_inference_active) return;
                this.loadPrefillHelperCandidates();
                this.pollPrefillHelper();
            },

            async loadPrefillHelperCandidates() {
                const modelId = this.prefillHelper.modelId;
                this.prefillHelper.loading = true;
                const { ok, data } = await this._apiJson(
                    '/admin/api/prefill-helper/candidates?model_id=' + encodeURIComponent(modelId),
                    { redirectOn401: false },
                );
                if (ok && this.prefillHelper.modelId === modelId) {
                    this.prefillHelper.candidates = data.devices || [];
                }
                if (this.prefillHelper.modelId === modelId) this.prefillHelper.loading = false;
            },

            async pollPrefillHelper() {
                const modelId = this.prefillHelper.modelId;
                if (!this.showModelSettingsModal || this.selectedModel?.id !== modelId) {
                    this._prefillHelperPollTimer = null;
                    return;
                }
                const { ok, data } = await this._apiJson(
                    '/admin/api/prefill-helper/models/' + encodeURIComponent(modelId),
                    { redirectOn401: false },
                );
                if (ok && this.prefillHelper.modelId === modelId) {
                    this.prefillHelper.status = data;
                    if (data.state === 'unloaded' && this.selectedModel?.settings?.prefill_helper_node_id && !this.prefillHelper.checked) {
                        this.prefillHelper.checked = true;
                        this.prefillHelperAction('check');
                    }
                }
                this._prefillHelperPollTimer = setTimeout(() => this.pollPrefillHelper(), 2000);
            },

            async prefillHelperAction(action) {
                const modelId = this.prefillHelper.modelId;
                this.prefillHelper.busy = true;
                const { ok, data } = await this._apiJson(
                    '/admin/api/prefill-helper/models/' + encodeURIComponent(modelId) + '/' + action,
                    { method: 'POST', redirectOn401: false },
                );
                if (ok && this.prefillHelper.modelId === modelId) this.prefillHelper.status = data;
                this.prefillHelper.busy = false;
            },

            prefillHelperCandidate(nodeId) {
                return this.prefillHelper.candidates.find((d) => d.node_id === nodeId) || null;
            },

            prefillHelperUsable(device) {
                return device.online && device.version_ok && device.layers_fit > 0;
            },

            prefillHelperOption(device) {
                const parts = [device.name];
                if (device.chip) parts.push(device.chip + (device.ram_gb ? ` ${device.ram_gb} GB` : ''));
                if (!device.online) {
                    parts.push(window.t('modal.model_settings.prefill_helper_offline'));
                } else if (!device.version_ok) {
                    parts.push(window.t('modal.model_settings.prefill_helper_update'));
                } else if (device.layers_fit > 0) {
                    parts.push(window.t('modal.model_settings.prefill_helper_fits')
                        .replace('{n}', device.layers_fit));
                } else {
                    parts.push(window.t('modal.model_settings.prefill_helper_no_memory'));
                }
                return parts.join(' · ');
            },

            prefillHelperPending() {
                const saved = this.selectedModel?.settings || {};
                const ms = this.modelSettings;
                return (saved.prefill_helper_node_id || '') !== (ms.prefill_helper_node_id || '')
                    || String(saved.prefill_helper_layers || '') !== String(ms.prefill_helper_layers || '');
            },

            // Applies the helper choice without closing the dialog, so its
            // progress and the Copy files step show here.
            async applyPrefillHelper() {
                const model = this.selectedModel;
                const ms = this.modelSettings;
                if (!model) return;
                const body = {
                    prefill_helper_node_id: ms.prefill_helper_node_id || null,
                    prefill_helper_layers: ms.prefill_helper_node_id && ms.prefill_helper_layers
                        ? parseInt(ms.prefill_helper_layers, 10)
                        : null,
                };
                this.prefillHelper.busy = true;
                try {
                    const res = await this._apiJson(`/admin/api/models/${encodeURIComponent(model.id)}/settings`, {
                        method: 'PUT',
                        body,
                        fallbackErrorKey: 'js.error.save_model_settings_failed',
                        alertError: true,
                    });
                    if (res.ok) {
                        model.settings = { ...(model.settings || {}), ...body };
                        this.prefillHelper.applied = true;
                    }
                } finally {
                    this.prefillHelper.busy = false;
                }
            },

            get modelSettingsDirty() {
                if (this.prefillHelper?.applied) return true;
                if (!this._modelSettingsBaseline) return false;
                return JSON.stringify(this.modelSettings) !== this._modelSettingsBaseline;
            },

            async confirmDiscardModelSettings() {
                if (typeof window.omlxConfirm !== 'function') return true;
                return Boolean(await window.omlxConfirm({
                    title: window.t('modal.model_settings.unsaved_dialog_title'),
                    message: window.t('modal.model_settings.unsaved_dialog_message'),
                    confirmLabel: window.t('modal.model_settings.discard_changes'),
                    cancelLabel: window.t('modal.model_settings.keep_editing'),
                    variant: 'danger',
                }));
            },

            // Cancel undoes an applied helper choice; Save keeps it.
            async closeModelSettings() {
                if (this._closingModelSettings) return false;
                if (this.modelSettingsDirty) {
                    const confirmed = await this.confirmDiscardModelSettings();
                    if (!confirmed) return false;
                }
                const model = this.selectedModel;
                const body = this.prefillHelper.original;
                if (this.prefillHelper.applied && model && body) {
                    this._closingModelSettings = true;
                    this.modelSettingsSaveError = '';
                    try {
                        const res = await this._apiJson(
                            `/admin/api/models/${encodeURIComponent(model.id)}/settings`,
                            {
                                method: 'PUT',
                                body,
                                fallbackErrorKey: 'js.error.save_model_settings_failed',
                            },
                        );
                        if (res.redirected) return false;
                        if (!res.ok) {
                            if (res.error) console.error('Failed to roll back prefill helper:', res.error);
                            this.modelSettingsSaveError = res.errorMessage || window.t('js.error.save_model_settings_failed');
                            return false;
                        }
                        model.settings = { ...(model.settings || {}), ...body };
                        this.prefillHelper.applied = false;
                    } finally {
                        this._closingModelSettings = false;
                    }
                } else {
                    this.prefillHelper.applied = false;
                }
                this.showModelSettingsModal = false;
                this.clearModelSettingsSearch();
                this.presetsDrawerOpen = false;
                this._presetsDrawerOpener = null;
                this.settingsApply.open = false;
                return true;
            },

            prefillHelperTakeoverText(device) {
                if (!device?.lending) return '';
                return window.t('modal.model_settings.prefill_helper_takes_over')
                    .replaceAll('{name}', device.name || '')
                    .replaceAll('{host}', device.lending.host || '?')
                    .replaceAll('{model}', device.lending.model || '?');
            },

            prefillHelperLayerChoices() {
                const device = this.prefillHelperCandidate(this.modelSettings.prefill_helper_node_id);
                const most = Math.max(
                    device?.layers_fit || 0,
                    parseInt(this.modelSettings.prefill_helper_layers, 10) || 0,
                );
                return Array.from({ length: most }, (_, i) => i + 1);
            },

            prefillHelperStatusText() {
                const s = this.prefillHelper.status;
                const t = (key) => window.t('modal.model_settings.prefill_helper_state_' + key);
                if (!s) return t('unloaded');
                const name = s.name || this.prefillHelperCandidate(s.node_id)?.name || '';
                const size = (n) => this.formatSizeBytes(Number(n || 0));
                switch (s.state) {
                    case 'connecting':
                        return t('connecting').replace('{name}', name);
                    case 'starting':
                        return t('starting').replace('{name}', name).replace('{n}', s.layers ?? '');
                    case 'needs_files':
                        return t(s.prompt).replace('{name}', name).replace('{size}', size(s.bytes))
                            .replace('{left}', size(s.left))
                            .replace('{copies}', (s.delete || []).map((c) => c.name + ' (' + size(c.bytes) + ')').join(', '));
                    case 'copying': {
                        const text = t('copying').replace('{name}', name).replace('{done}', size(s.done))
                            .replace('{size}', size(s.bytes));
                        if (s.seconds_left == null) return text;
                        const left = s.seconds_left < 90
                            ? t('seconds_left').replace('{n}', s.seconds_left)
                            : t('minutes_left').replace('{n}', Math.ceil(s.seconds_left / 60));
                        return text + ' · ' + left;
                    }
                    case 'files_ready':
                        return t('files_ready').replace('{name}', name).replace('{n}', s.held ?? '')
                            + (this.prefillHelper.applied ? ' ' + t('save_keeps') : '');
                    case 'files_missing':
                        return t('files_missing').replace('{name}', name).replace('{n}', s.held ?? '')
                            .replace('{size}', size(s.bytes));
                    case 'ready':
                    case 'working': {
                        // No split beats this Mac alone over the measured link.
                        if (s.layers === 0) return t('slow_link').replace('{name}', name);
                        let text = t(s.state).replace('{name}', name).replace('{n}', s.held ?? '');
                        if (s.last_prompt) {
                            text += ' · ' + t('last_prompt')
                                .replace('{tokens}', Number(s.last_prompt.tokens).toLocaleString())
                                .replace('{seconds}', Number(s.last_prompt.seconds).toFixed(1));
                        }
                        if (s.out_of_memory) text += ' · ' + t('out_of_memory');
                        return text;
                    }
                    case 'offline':
                        return t('offline').replace('{name}', name).replace('{reason}', s.reason || '');
                    case 'stopped':
                        return s.reason ? s.reason + '.' : t('stopped');
                    case 'error':
                        return s.reason || t('error');
                    case 'unloaded':
                        return t('unloaded');
                    default:
                        return '';
                }
            },

            async importMtplxSidecar() {
                if (!this.selectedModel || this.importingMtplx) return;
                this.importingMtplx = true;
                try {
                    const res = await this._apiJson(`/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/import-mtplx`, {
                        method: 'POST',
                        fallbackErrorKey: 'js.error.mtplx_import_failed',
                        alertError: true,
                    });
                    if (!res.ok) return;
                    if (res.data.message) window.omlxToast?.('success', res.data.message);
                    // Refresh so mtp_compatible flips and the toggle unlocks.
                    await this.loadModels();
                    const model = this.models.find(m => m.id === this.selectedModel.id);
                    if (model) await this.openModelSettings(model);
                } finally {
                    this.importingMtplx = false;
                }
            },

            // Qwen4 PLE and DeepSeek V4.1 Engram share one row; a model supports at most one.
            ssdNgramOffloadKey() {
                if (this.modelSettings.qwen4_ple_ssd_offload_supported) return 'qwen4_ple_ssd_offload';
                if (this.modelSettings.deepseek_v41_engram_ssd_offload_supported) {
                    return 'deepseek_v41_engram_ssd_offload';
                }
                if (this.modelSettings.hy4_engram_ssd_offload_supported) return 'hy4_engram_ssd_offload';
                return null;
            },

            isA8PrefillModel(model) {
                const type = String(model?.config_model_type || '').toLowerCase().replaceAll('-', '_');
                // Exact matches: only these validated families have routed-expert A8.
                return ['qwen4_exp', 'qwen4_moe', 'deepseek_v41', 'minimax_m3', 'minimax_m3_vl'].includes(type)
                    || ['qwen3_5', 'qwen3_6', 'qwen3_8'].some(prefix => type.startsWith(prefix));
            },

            // The kernels need native INT8 tensor ops (M5-series or newer),
            // here or on the Prefill Accelerator Mac. A saved "on" keeps the
            // toggle so it can be turned off.
            showsA8Prefill(model) {
                return this.isA8PrefillModel(model)
                    && (model?.a8_prefill_supported === true
                        || model?.settings?.a8_prefill_enabled === true
                        || !!this.modelSettings?.prefill_helper_node_id);
            },

            validateGpuPowerLimit() {
                if (!this.modelSettings.enableGpuPowerLimit) return null;
                const watts = Number(this.modelSettings.gpu_power_limit_w);
                if (!Number.isInteger(watts) || watts < 2 || watts > 1000) {
                    return window.t('js.error.gpu_power_limit_range');
                }
                return null;
            },

            validateA8PrefillSettings() {
                if (!this.modelSettings.a8_prefill_enabled
                    || !this.showsA8Prefill(this.selectedModel)) return null;
                // Both wrap the same MLP call, so the combination silently
                // disables one of them. Caught here so the modal explains it
                // instead of surfacing the server's 400.
                if (this.modelSettings.qwen35_ane_prefill_enabled) {
                    return window.t('js.error.ane_oq_a8_conflict');
                }
                const minTokens = Number(this.modelSettings.a8_prefill_min_tokens);
                if (!Number.isInteger(minTokens) || minTokens < 1) {
                    return window.t('js.error.oq_a8_min_tokens_positive');
                }
                return null;
            },

            validateQwenAneSettings() {
                if (!this.modelSettings.qwen35_ane_prefill_enabled
                    || this.selectedModel?.ane_prefill_backend !== 'qwen') return null;

                const integer = (value, label, minimum) => {
                    if (value === '' || value === null || value === undefined) {
                        return window.t('js.error.field_required').replace('{field}', label);
                    }
                    const number = Number(value);
                    if (!Number.isInteger(number)) return window.t('js.error.field_integer').replace('{field}', label);
                    if (number < minimum) return window.t('js.error.field_min').replace('{field}', label).replace('{min}', minimum);
                    return null;
                };
                const fraction = (value, label, minimum, maximum) => {
                    if (value === '' || value === null || value === undefined) {
                        return window.t('js.error.field_required').replace('{field}', label);
                    }
                    const number = Number(value);
                    if (!Number.isFinite(number)) return window.t('js.error.field_number').replace('{field}', label);
                    if (number < minimum || number > maximum) {
                        return window.t('js.error.field_range').replace('{field}', label).replace('{min}', minimum).replace('{max}', maximum);
                    }
                    return null;
                };

                const sequenceLength = Number(this.modelSettings.qwen35_ane_prefill_sequence_length);
                let error = integer(sequenceLength, window.t('js.error.field.ane_prompt_block'), 1024);
                if (!error && sequenceLength % 64 !== 0) {
                    error = window.t('js.error.ane_prompt_block_multiple');
                }
                if (error) return error;
                error = integer(
                    this.modelSettings.qwen35_ane_prefill_tail_padding_min_tokens,
                    window.t('js.error.field.ane_tail_padding'),
                    0,
                );
                if (error) return error;
                if (Number(this.modelSettings.qwen35_ane_prefill_tail_padding_min_tokens) >= sequenceLength) {
                    return window.t('js.error.ane_tail_padding_lt_prompt_block');
                }
                error = fraction(this.modelSettings.qwen35_ane_prefill_fraction, window.t('js.error.field.mlp_ane_fraction'), 0.05, 0.90);
                if (error) return error;
                error = integer(this.modelSettings.qwen35_ane_prefill_max_layers, window.t('js.error.field.ane_mlp_layers'), 1);
                if (error) return error;

                if (this.modelSettings.qwen35_ane_prefill_cpu_enabled) {
                    error = fraction(this.modelSettings.qwen35_ane_prefill_cpu_fraction, window.t('js.error.field.cpu_mlp_fraction'), 0, 0.25);
                    if (error) return error;
                    error = fraction(this.modelSettings.qwen35_ane_prefill_cpu_down_fraction, window.t('js.error.field.cpu_mlp_down_fraction'), 0, 0.50);
                    if (error) return error;
                    error = fraction(this.modelSettings.qwen35_ane_prefill_cpu_gdn_fraction, window.t('js.error.field.cpu_gdn_fraction'), 0, 0.50);
                    if (error) return error;
                    error = integer(this.modelSettings.qwen35_ane_prefill_cpu_threads, window.t('js.error.field.cpu_workers'), 0);
                    if (error) return error;
                    if (Number(this.modelSettings.qwen35_ane_prefill_cpu_threads) > 64) {
                        return window.t('js.error.cpu_workers_range');
                    }
                    if (Number(this.modelSettings.qwen35_ane_prefill_fraction)
                        + Number(this.modelSettings.qwen35_ane_prefill_cpu_fraction) >= 1) {
                        return window.t('js.error.mlp_ane_cpu_total');
                    }
                }

                if (this.modelSettings.qwen35_ane_prefill_gdn) {
                    error = fraction(this.modelSettings.qwen35_ane_prefill_gdn_fraction, window.t('js.error.field.gdn_ane_fraction'), 0.05, 0.90);
                    if (error) return error;
                    if (this.modelSettings.qwen35_ane_prefill_cpu_enabled
                        && Number(this.modelSettings.qwen35_ane_prefill_gdn_fraction)
                        + Number(this.modelSettings.qwen35_ane_prefill_cpu_gdn_fraction) >= 1) {
                        return window.t('js.error.gdn_ane_cpu_total');
                    }
                    error = integer(this.modelSettings.qwen35_ane_prefill_gdn_max_layers, window.t('js.error.field.ane_gdn_layers'), 0);
                    if (error) return error;
                }
                return null;
            },

            _qwenAneValidationTarget() {
                const ms = this.modelSettings;
                const badInt = (v, min) => v === '' || v === null || v === undefined || !Number.isInteger(Number(v)) || Number(v) < min;
                const badFrac = (v, min, max) => v === '' || v === null || v === undefined || !Number.isFinite(Number(v)) || Number(v) < min || Number(v) > max;
                const seq = Number(ms.qwen35_ane_prefill_sequence_length);
                if (badInt(seq, 1024) || seq % 64 !== 0) {
                    return { field: 'qwen35_ane_prefill_sequence_length', elementId: 'ms-field-qwen35-ane-seq-len' };
                }
                if (badInt(ms.qwen35_ane_prefill_tail_padding_min_tokens, 0) || Number(ms.qwen35_ane_prefill_tail_padding_min_tokens) >= seq) {
                    return { field: 'qwen35_ane_prefill_tail_padding_min_tokens', elementId: 'ms-field-qwen35-ane-tail-padding' };
                }
                if (badFrac(ms.qwen35_ane_prefill_fraction, 0.05, 0.90)) {
                    return { field: 'qwen35_ane_prefill_fraction', elementId: 'ms-field-qwen35-ane-fraction' };
                }
                if (badInt(ms.qwen35_ane_prefill_max_layers, 1)) {
                    return { field: 'qwen35_ane_prefill_max_layers', elementId: 'ms-field-qwen35-ane-max-layers' };
                }
                if (ms.qwen35_ane_prefill_cpu_enabled) {
                    if (badFrac(ms.qwen35_ane_prefill_cpu_fraction, 0, 0.25)) {
                        return { field: 'qwen35_ane_prefill_cpu_fraction', elementId: 'ms-field-qwen35-ane-cpu-fraction' };
                    }
                    if (badFrac(ms.qwen35_ane_prefill_cpu_down_fraction, 0, 0.50)) {
                        return { field: 'qwen35_ane_prefill_cpu_down_fraction', elementId: 'ms-field-qwen35-ane-cpu-down-fraction' };
                    }
                    if (badFrac(ms.qwen35_ane_prefill_cpu_gdn_fraction, 0, 0.50)) {
                        return { field: 'qwen35_ane_prefill_cpu_gdn_fraction', elementId: 'ms-field-qwen35-ane-cpu-gdn-fraction' };
                    }
                    if (badInt(ms.qwen35_ane_prefill_cpu_threads, 0) || Number(ms.qwen35_ane_prefill_cpu_threads) > 64) {
                        return { field: 'qwen35_ane_prefill_cpu_threads', elementId: 'ms-field-qwen35-ane-cpu-threads' };
                    }
                    if (Number(ms.qwen35_ane_prefill_fraction) + Number(ms.qwen35_ane_prefill_cpu_fraction) >= 1) {
                        return { field: 'qwen35_ane_prefill_cpu_fraction', elementId: 'ms-field-qwen35-ane-cpu-fraction' };
                    }
                }
                if (ms.qwen35_ane_prefill_gdn) {
                    if (badFrac(ms.qwen35_ane_prefill_gdn_fraction, 0.05, 0.90)) {
                        return { field: 'qwen35_ane_prefill_gdn_fraction', elementId: 'ms-field-qwen35-ane-gdn-fraction' };
                    }
                    if (ms.qwen35_ane_prefill_cpu_enabled
                        && Number(ms.qwen35_ane_prefill_gdn_fraction) + Number(ms.qwen35_ane_prefill_cpu_gdn_fraction) >= 1) {
                        return { field: 'qwen35_ane_prefill_gdn_fraction', elementId: 'ms-field-qwen35-ane-gdn-fraction' };
                    }
                    if (badInt(ms.qwen35_ane_prefill_gdn_max_layers, 0)) {
                        return { field: 'qwen35_ane_prefill_gdn_max_layers', elementId: 'ms-field-qwen35-ane-gdn-max-layers' };
                    }
                }
                return { field: 'qwen35_ane_prefill_sequence_length', elementId: 'ms-field-qwen35-ane-seq-len' };
            },

            buildModelSettingsPayload(ms) {
                const isDiffusion = !!ms.is_diffusion_model;
                // Build chat_template_kwargs and forced_ct_kwargs from ctKwargEntries
                const chatTemplateKwargs = {};
                const forcedCtKwargs = [];
                for (const entry of ms.ctKwargEntries) {
                    if (entry.type === 'enable_thinking') {
                        if (isDiffusion) continue;
                        chatTemplateKwargs.enable_thinking = entry.value === 'true';
                        if (entry.force) forcedCtKwargs.push('enable_thinking');
                    } else if (entry.type === 'reasoning_effort') {
                        if (isDiffusion) continue;
                        const rawEffort = entry.custom
                            ? entry.customValue
                            : entry.value;
                        const effort = this.coerceKwargValue(rawEffort);
                        if (String(effort).trim() !== '') {
                            chatTemplateKwargs.reasoning_effort = effort;
                            if (entry.force) forcedCtKwargs.push('reasoning_effort');
                        }
                    } else if (entry.type === 'custom' && entry.key && entry.key.trim()) {
                        const val = this.coerceKwargValue(entry.value);
                        const key = entry.key.trim();
                        if (isDiffusion && this.isDiffusionUnsupportedCtKwarg(key)) {
                            continue;
                        }
                        chatTemplateKwargs[key] = val;
                        if (entry.force) forcedCtKwargs.push(key);
                    }
                }
                const payload = {
                    model_alias: ms.model_alias?.trim() || null,
                    additional_aliases: (ms.additional_aliases || []).map(alias => alias.trim()).filter(Boolean),
                    model_type_override: ms.model_type_override || null,
                    max_context_window: ms.max_context_window || null,
                    max_tokens: ms.max_tokens || null,
                    temperature: Number.isFinite(ms.temperature) ? ms.temperature : null,
                    top_p: Number.isFinite(ms.top_p) ? ms.top_p : null,
                    top_k: Number.isFinite(ms.top_k) ? ms.top_k : null,
                    repetition_penalty: Number.isFinite(ms.repetition_penalty) ? ms.repetition_penalty : null,
                    min_p: Number.isFinite(ms.min_p) ? ms.min_p : null,
                    presence_penalty: Number.isFinite(ms.presence_penalty) ? ms.presence_penalty : null,
                    force_sampling: ms.force_sampling,
                    reasoning_parser: ms.reasoning_parser || null,
                    ttl_seconds: ms.ttl_seconds || null,
                    index_cache_freq: ms.enableIndexCache
                        ? (ms.index_cache_freq || 4)
                        : 0,
                    enable_thinking: this.selectedModel?.thinking_forced ? null : ms.enable_thinking,
                    qwen4_ple_ssd_offload:
                        ms.qwen4_ple_ssd_offload_forced
                            ? !!ms.qwen4_ple_ssd_offload_requested
                            : !!ms.qwen4_ple_ssd_offload,
                    prefill_helper_node_id: ms.prefill_helper_node_id || null,
                    prefill_helper_layers: ms.prefill_helper_node_id && ms.prefill_helper_layers
                        ? parseInt(ms.prefill_helper_layers, 10)
                        : null,
                    activation_fp16_enabled: !!ms.activation_fp16_enabled,
                    deepseek_v41_engram_ssd_offload:
                        ms.deepseek_v41_engram_ssd_offload_forced
                            ? !!ms.deepseek_v41_engram_ssd_offload_requested
                            : !!ms.deepseek_v41_engram_ssd_offload,
                    hy4_engram_ssd_offload: !!ms.hy4_engram_ssd_offload,
                    thinking_budget_enabled: ms.enableThinkingBudget,
                    thinking_budget_tokens: ms.enableThinkingBudget
                        ? (ms.thinking_budget_tokens || null)
                        : 0,
                    gpu_power_limit_w: ms.enableGpuPowerLimit
                        ? (Number(ms.gpu_power_limit_w) || 0)
                        : 0,
                    guided_grammar_enabled: ms.guided_grammar_enabled,
                    guided_grammar: ms.guided_grammar_enabled
                        ? (ms.guided_grammar || null)
                        : null,
                    max_tool_result_tokens: ms.enableToolResultLimit
                        ? (ms.max_tool_result_tokens || null)
                        : 0,
                    chat_template_kwargs: Object.keys(chatTemplateKwargs).length > 0
                        ? chatTemplateKwargs : null,
                    forced_ct_kwargs: forcedCtKwargs.length > 0
                        ? forcedCtKwargs : null,
                    turboquant_kv_enabled: ms.turboquant_kv_enabled,
                    turboquant_kv_scheme: ms.turboquant_kv_scheme,
                    // Affine formats have fixed widths, also while compression is off.
                    turboquant_kv_bits: ms.turboquant_kv_scheme === 'affine8' ? 8
                        : ms.turboquant_kv_scheme === 'affine4' ? 4
                        : ms.turboquant_kv_enabled ? (parseFloat(ms.turboquant_kv_bits) || 4)
                        : 4,
                    moe_expert_offload_enabled: !isDiffusion && this.selectedModel?.moe_expert_offload_supported === true && !!ms.moe_expert_offload_enabled,
                    moe_expert_offload_resident_fraction: ms.moe_expert_offload_resident_fraction ?? 0.25,
                    qwen35_ane_prefill_enabled: !!ms.qwen35_ane_prefill_enabled,
                    // Validation only runs when the feature is enabled, so a
                    // blank numeric input must fall back to the server default
                    // instead of coercing to 0 and failing an unrelated save.
                    qwen35_ane_prefill_sequence_length: Number(ms.qwen35_ane_prefill_sequence_length) || 2048,
                    qwen35_ane_prefill_tail_padding_min_tokens: Number.isFinite(Number(ms.qwen35_ane_prefill_tail_padding_min_tokens))
                        ? Number(ms.qwen35_ane_prefill_tail_padding_min_tokens)
                        : 0,
                    qwen35_ane_prefill_fraction: Number(ms.qwen35_ane_prefill_fraction),
                    qwen35_ane_prefill_max_layers: Number(ms.qwen35_ane_prefill_max_layers) || 64,
                    qwen35_ane_prefill_dual_ane: !!ms.qwen35_ane_prefill_dual_ane,
                    qwen35_ane_prefill_gdn: !!ms.qwen35_ane_prefill_gdn,
                    qwen35_ane_prefill_gdn_fraction: Number(ms.qwen35_ane_prefill_gdn_fraction) || 0.5,
                    qwen35_ane_prefill_gdn_max_layers: Number.isFinite(Number(ms.qwen35_ane_prefill_gdn_max_layers))
                        ? Number(ms.qwen35_ane_prefill_gdn_max_layers)
                        : 48,
                    qwen35_ane_prefill_cpu_enabled: !!ms.qwen35_ane_prefill_cpu_enabled,
                    qwen35_ane_prefill_cpu_fraction: Number(ms.qwen35_ane_prefill_cpu_fraction),
                    qwen35_ane_prefill_cpu_down_fraction: Number.isFinite(Number(ms.qwen35_ane_prefill_cpu_down_fraction))
                        ? Number(ms.qwen35_ane_prefill_cpu_down_fraction)
                        : 0,
                    qwen35_ane_prefill_cpu_gdn_fraction: Number.isFinite(Number(ms.qwen35_ane_prefill_cpu_gdn_fraction))
                        ? Number(ms.qwen35_ane_prefill_cpu_gdn_fraction)
                        : 0,
                    qwen35_ane_prefill_cpu_threads: Number.isFinite(Number(ms.qwen35_ane_prefill_cpu_threads))
                        ? Number(ms.qwen35_ane_prefill_cpu_threads)
                        : 8,
                    qwen35_ane_prefill_cpu_shared_resource: !!ms.qwen35_ane_prefill_cpu_shared_resource,
                    specprefill_enabled: ms.specprefill_enabled,
                    specprefill_draft_model: ms.specprefill_draft_model || null,
                    specprefill_keep_pct: ms.specprefill_enabled
                        ? parseFloat(ms.specprefill_keep_pct) || 0.2
                        : null,
                    specprefill_threshold: ms.specprefill_enabled
                        ? (ms.specprefill_threshold || null)
                        : null,
                    dflash_enabled: ms.dflash_enabled,
                    dflash_draft_model: ms.dflash_draft_model || null,
                    dflash_draft_quant_enabled: ms.dflash_enabled ? !!ms.dflash_draft_quant_enabled : null,
                    dflash_draft_quant_weight_bits: ms.dflash_enabled && ms.dflash_draft_quant_enabled
                        ? parseInt(ms.dflash_draft_quant_weight_bits)
                        : null,
                    dflash_draft_quant_group_size: ms.dflash_enabled && ms.dflash_draft_quant_enabled
                        ? parseInt(ms.dflash_draft_quant_group_size)
                        : null,
                    // Long-context tuning. Empty → oMLX default.
                    dflash_draft_window_size: ms.dflash_enabled
                        && ms.dflash_draft_window_size
                        ? parseInt(ms.dflash_draft_window_size)
                        : null,
                    dflash_block_size: ms.dflash_enabled
                        && ms.dflash_block_size
                        ? parseInt(ms.dflash_block_size)
                        : null,
                    dflash_verify_mode: ms.dflash_enabled
                        ? (ms.dflash_verify_mode || 'adaptive')
                        : null,
                    mtp_enabled: !!ms.mtp_enabled,
                    // Empty -> the model's own default ceiling.
                    mtp_adaptive_max_depth: ms.mtp_enabled && ms.mtp_adaptive_max_depth
                        ? parseInt(ms.mtp_adaptive_max_depth)
                        : null,
                    mtp_fixed_depth: null,
                    qwen35_ane_prefill_shared_fraction: Number(ms.qwen35_ane_prefill_shared_fraction),
                    vlm_mtp_enabled: !!ms.vlm_mtp_enabled,
                    vlm_mtp_draft_model: ms.vlm_mtp_enabled
                        ? (ms.vlm_mtp_draft_model || null)
                        : null,
                    vlm_mtp_draft_block_size: ms.vlm_mtp_enabled
                        && ms.vlm_mtp_draft_block_size
                        ? parseInt(ms.vlm_mtp_draft_block_size)
                        : null,
                    lora_adapter: ms.lora_adapter || null,
                    loopcd_enabled: !!ms.loopcd_enabled,
                    loopcd_skip_thinking: !!ms.loopcd_skip_thinking,
                    trust_remote_code: ms.trust_remote_code,
                    external_engine: ms.external_engine || null,
                };
                // Sent only where the toggle shows, so a hidden setting stays unset.
                if (ms.deepseek_v41_ced_prefill_supported) {
                    payload.deepseek_v41_ced_prefill_enabled = !!ms.deepseek_v41_ced_prefill_enabled;
                }
                if (this.showsA8Prefill(this.selectedModel)) {
                    payload.a8_prefill_enabled = !!ms.a8_prefill_enabled;
                    payload.a8_prefill_min_tokens = Number(ms.a8_prefill_min_tokens) || 128;
                }
                if (this.selectedModel?.skip_vision_encoder_supported) {
                    payload.skip_vision_encoder = !!ms.skip_vision_encoder;
                }
                if (isDiffusion) {
                    Object.assign(payload, {
                        top_p: null,
                        top_k: null,
                        repetition_penalty: null,
                        min_p: null,
                        presence_penalty: null,
                        force_sampling: false,
                        reasoning_parser: null,
                        index_cache_freq: 0,
                        enable_thinking: null,
                        thinking_budget_enabled: false,
                        thinking_budget_tokens: 0,
                        guided_grammar_enabled: false,
                        guided_grammar: null,
                        max_tool_result_tokens: 0,
                        turboquant_kv_enabled: false,
                        turboquant_kv_scheme: 'turboquant',
                        turboquant_kv_bits: 4,
                        qwen35_ane_prefill_enabled: false,
                        qwen35_ane_prefill_sequence_length: 2048,
                        qwen35_ane_prefill_tail_padding_min_tokens: 0,
                        qwen35_ane_prefill_fraction: 0.53,
                        qwen35_ane_prefill_max_layers: 64,
                        qwen35_ane_prefill_dual_ane: true,
                        qwen35_ane_prefill_gdn: true,
                        qwen35_ane_prefill_gdn_fraction: 0.5,
                        qwen35_ane_prefill_gdn_max_layers: 48,
                        qwen35_ane_prefill_cpu_enabled: false,
                        qwen35_ane_prefill_cpu_fraction: 0.135,
                        qwen35_ane_prefill_cpu_down_fraction: 0,
                        qwen35_ane_prefill_cpu_gdn_fraction: 0,
                        qwen35_ane_prefill_cpu_threads: 8,
                        qwen35_ane_prefill_cpu_shared_resource: true,
                        specprefill_enabled: false,
                        specprefill_draft_model: null,
                        specprefill_keep_pct: null,
                        specprefill_threshold: null,
                        external_engine: null,
                        dflash_enabled: false,
                        dflash_draft_model: null,
                        dflash_draft_quant_enabled: null,
                        dflash_draft_quant_weight_bits: null,
                        dflash_draft_quant_group_size: null,
                        dflash_draft_window_size: null,
                        dflash_block_size: null,
                        dflash_verify_mode: null,
                        mtp_enabled: false,
                        mtp_adaptive_max_depth: null,
                        mtp_fixed_depth: null,
                        vlm_mtp_enabled: false,
                        vlm_mtp_draft_model: null,
                        vlm_mtp_draft_block_size: null,
                        lora_adapter: null,
                    });
                }
                if (this.selectedModel?.embedding_audio_supported) {
                    const audioSeconds = Number(ms.embedding_audio_max_seconds);
                    Object.assign(payload, {
                        embedding_audio_enabled: !!ms.embedding_audio_enabled,
                        // Empty keeps the 30 s processor default.
                        embedding_audio_max_seconds: audioSeconds > 0 ? audioSeconds : null,
                    });
                }
                return payload;
            },

            async saveModelSettings() {
                if (this.savingModelSettings) return;
                if (!this.selectedModel) return;

                this.clearModelSettingsValidation();

                const a8PrefillValidationError = this.validateA8PrefillSettings();
                if (a8PrefillValidationError) {
                    const isConflict = !!this.modelSettings.qwen35_ane_prefill_enabled;
                    this.setModelSettingsValidationError(
                        'performance',
                        isConflict ? 'a8_prefill_enabled' : 'a8_prefill_min_tokens',
                        a8PrefillValidationError,
                        isConflict ? 'ms-field-a8-prefill' : 'ms-field-a8-prefill-min-tokens',
                    );
                    return;
                }

                const qwenAneValidationError = this.validateQwenAneSettings();
                if (qwenAneValidationError) {
                    const target = this._qwenAneValidationTarget();
                    this.setModelSettingsValidationError(
                        'experimental',
                        target.field,
                        qwenAneValidationError,
                        target.elementId,
                    );
                    return;
                }

                const gpuPowerLimitError = this.validateGpuPowerLimit();
                if (gpuPowerLimitError) {
                    this.setModelSettingsValidationError(
                        'performance',
                        'gpu_power_limit_w',
                        gpuPowerLimitError,
                        'ms-field-gpu-power-limit-w',
                    );
                    return;
                }

                this.savingModelSettings = true;
                try {
                    const payload = this.buildModelSettingsPayload(this.modelSettings);
                    if (this._modelSettingsBaseline) {
                        // Send only edited fields so a stale form does not overwrite other changes.
                        // Always send mtp_fixed_depth: null to clear a legacy fixed depth.
                        const initial = this.buildModelSettingsPayload(
                            JSON.parse(this._modelSettingsBaseline),
                        );
                        for (const key of Object.keys(payload)) {
                            if (key !== 'mtp_fixed_depth'
                                && JSON.stringify(payload[key]) === JSON.stringify(initial[key])) {
                                delete payload[key];
                            }
                        }
                    }
                    const res = await this._apiJson(`/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/settings`, {
                        method: 'PUT',
                        body: payload,
                        fallbackErrorKey: 'js.error.save_model_settings_failed',
                    });
                    if (res.redirected) return;
                    if (res.ok) {
                        // Refresh the model list to update badges
                        await this.loadModels();
                        this._modelSettingsBaseline = JSON.stringify(this.modelSettings);
                        this.prefillHelper.applied = false;
                        this.presetsDrawerOpen = false;
                        this._presetsDrawerOpener = null;
                        this.settingsApply.open = false;
                        this.showModelSettingsModal = false;
                        this.notifyModelReloadStatus(res.data, { inModal: false });
                    } else {
                        if (res.error) console.error('Failed to save model settings:', res.error);
                        this.modelSettingsSaveError = res.error ? window.t('js.error.save_model_settings_failed') : res.errorMessage;
                    }
                } finally {
                    this.savingModelSettings = false;
                }
            },

            // Snapshot actions inside the inline Presets & Snapshots drawer. All three go
            // through server endpoints that decode, validate and persist, so
            // the form is rebuilt from the returned settings.
            openSettingsApply(mode) {
                this._settingsApplyOpener = (typeof document !== 'undefined' && document.activeElement instanceof HTMLElement)
                    ? document.activeElement
                    : null;
                this.presetsDrawerOpen = true;
                this.settingsApply = {
                    open: true,
                    mode,
                    phase: mode === 'recipe' ? 'input' : (mode === 'reset' ? 'confirm' : 'loading'),
                    recipeText: '',
                    result: null,
                    candidates: null,
                    error: '',
                };
                if (mode === 'optimal') this.loadOptimalCandidates();
                if (typeof this.$nextTick === 'function') {
                    this.$nextTick(() => {
                        const flow = typeof document !== 'undefined' ? document.getElementById('ms-snapshot-flow') : null;
                        if (!flow) return;
                        const target = mode === 'recipe'
                            ? flow.querySelector('textarea:not([readonly])')
                            : flow.querySelector('button:not([disabled])');
                        if (target && typeof target.focus === 'function') target.focus();
                    });
                }
            },

            closeSettingsApply() {
                if (this.settingsApply.phase === 'loading') return;
                this.settingsApply.open = false;
                const opener = this._settingsApplyOpener;
                this._settingsApplyOpener = null;
                if (opener && opener.isConnected && typeof this.$nextTick === 'function') {
                    this.$nextTick(() => {
                        if (opener.isConnected) opener.focus();
                    });
                }
            },

            async _settingsActionRequest(method, path, body) {
                if (!this.selectedModel) return null;
                const url = `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/settings/${path}`;
                this.settingsApply.phase = 'loading';
                this.settingsApply.error = '';
                const res = await this._apiJson(url, {
                    method,
                    ...(body !== undefined ? { body } : {}),
                    fallbackErrorKey: 'js.error.settings_apply_failed',
                });
                if (res.redirected) return null;
                if (!res.ok) {
                    if (res.error) console.error('Settings snapshot request failed:', res.error);
                    this.settingsApply.error = res.error ? window.t('js.error.settings_apply_failed') : res.errorMessage;
                    this.settingsApply.phase = 'error';
                    return null;
                }
                return res.data;
            },

            async loadOptimalCandidates() {
                const data = await this._settingsActionRequest('GET', 'optimal');
                if (!data) return;
                this.settingsApply.result = data;
                if (!data.found) {
                    this.settingsApply.phase = 'none';
                    return;
                }
                this.settingsApply.candidates = data;
                this.settingsApply.phase = 'choose';
            },

            async applyOptimalCandidate(benchmarkId) {
                const data = await this._settingsActionRequest('POST', 'optimal', { benchmark_id: benchmarkId });
                if (!data) return;
                this.settingsApply.result = data;
                await this._applySettingsResponse(data);
                this.settingsApply.phase = 'done';
            },

            async runSettingsApply() {
                const mode = this.settingsApply.mode;
                const data = mode === 'recipe'
                    ? await this._settingsActionRequest('POST', 'recipe', { recipe: this.settingsApply.recipeText.trim() })
                    : await this._settingsActionRequest('POST', 'reset');
                if (!data) return;
                this.settingsApply.result = data;
                await this._applySettingsResponse(data);
                this.settingsApply.phase = 'done';
            },

            settingsApplyTitle() {
                const mode = this.settingsApply.mode;
                if (mode === 'reset') return window.t('modal.model_settings.actions.reset');
                if (mode === 'recipe') return window.t('modal.model_settings.actions.apply_title_recipe');
                return window.t('modal.model_settings.actions.apply_title_optimal');
            },

            settingsApplyLoadingText() {
                const mode = this.settingsApply.mode;
                if (mode === 'reset') return window.t('modal.model_settings.actions.loading_reset');
                if (mode === 'recipe') return window.t('modal.model_settings.actions.loading_recipe');
                return this.settingsApply.candidates
                    ? window.t('modal.model_settings.actions.loading_apply')
                    : window.t('modal.model_settings.actions.loading_optimal');
            },

            settingsApplyDoneText() {
                const mode = this.settingsApply.mode;
                const result = this.settingsApply.result;
                if (mode === 'reset') return window.t('modal.model_settings.actions.done_reset');
                if (result && result.changed === false) return window.t('modal.model_settings.actions.no_change');
                return mode === 'recipe'
                    ? window.t('modal.model_settings.actions.done_recipe')
                    : window.t('modal.model_settings.actions.done_optimal');
            },

            settingsApplyGroups() {
                const c = this.settingsApply.candidates;
                if (!c) return [];
                return [
                    { key: 'pp', label: window.t('modal.model_settings.actions.group_pp'), items: c.by_pp || [] },
                    { key: 'tg', label: window.t('modal.model_settings.actions.group_tg'), items: c.by_tg || [] },
                ].filter(g => g.items.length);
            },

            settingsApplyJson() {
                const result = this.settingsApply.result;
                return result && result.applied ? JSON.stringify(result.applied, null, 2) : '';
            },

            settingsApplyStats(item) {
                if (!item || item.pp_tps == null) return '';
                const parts = [`PP ${Number(item.pp_tps).toFixed(1)} tok/s`];
                if (item.tg_tps != null) parts.push(`TG ${Number(item.tg_tps).toFixed(1)} tok/s`);
                if (item.memory_gb != null) parts.push(`${item.memory_gb} GB`);
                if (item.quantization) parts.push(item.quantization);
                if (item.omlx_version) parts.push(`${window.t('navbar.brand')} ${item.omlx_version}`);
                if (item.created_at) parts.push(String(item.created_at).slice(0, 10));
                return parts.join(' · ');
            },

            async _applySettingsResponse(data) {
                if (data.settings && this.selectedModel) {
                    this.modelSettings = this.buildModelSettingsState(this.selectedModel, data.settings);
                    this.activeProfileName = data.settings.active_profile_name || null;
                    if (!this.modelSettings.is_diffusion_model) this.computeDrift();
                    this._modelSettingsBaseline = JSON.stringify(this.modelSettings);
                }
                await this.loadModels();
                if (this.selectedModel) {
                    const fresh = (this.models || []).find(m => m.id === this.selectedModel.id);
                    if (fresh) this.selectedModel = fresh;
                }
                this.notifyModelReloadStatus(data, { inModal: true });
            },

            async loadGenerationDefaults() {
                if (!this.selectedModel) return;
                this.loadingGenDefaults = true;
                try {
                    const res = await this._apiJson(
                        `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/generation_config`,
                        {
                            fallbackErrorKey: 'js.error.load_generation_config_failed',
                            ignoreStatuses: [404],
                            alertError: true,
                        },
                    );
                    if (res.ok) {
                        const data = res.data;
                        // Set values from config, clear everything else to Default (null)
                        this.modelSettings.max_context_window = data.max_context_window ?? null;
                        this.modelSettings.temperature = data.temperature ?? null;
                        this.modelSettings.top_p = data.top_p ?? null;
                        this.modelSettings.top_k = data.top_k ?? null;
                        this.modelSettings.repetition_penalty = data.repetition_penalty ?? null;
                        this.modelSettings.max_tokens = null;
                        this.modelSettings.min_p = null;
                        this.modelSettings.presence_penalty = null;
                        this.modelSettings.force_sampling = false;
                        this.modelSettings.reasoning_parser = null;
                        this.modelSettings.guided_grammar_enabled = false;
                        this.modelSettings.guided_grammar = '';
                        this.modelSettings.ttl_seconds = null;
                        this.modelSettings.enableIndexCache = false;
                        this.modelSettings.index_cache_freq = 0;
                        this.modelSettings.enable_thinking = false;
                        this.modelSettings.enableThinkingBudget = false;
                        this.modelSettings.thinking_budget_tokens = 0;
                        this.modelSettings.enableGpuPowerLimit = false;
                        this.modelSettings.gpu_power_limit_w = null;
                        this.modelSettings.enableToolResultLimit = false;
                        this.modelSettings.max_tool_result_tokens = 0;
                        this.modelSettings.ctKwargEntries = [];
                        this.modelSettings.turboquant_kv_enabled = false;
                        this.modelSettings.turboquant_kv_scheme = 'turboquant';
                        this.modelSettings.turboquant_kv_bits = 4;
                        this.modelSettings.qwen35_ane_prefill_enabled = false;
                        this.modelSettings.qwen35_ane_prefill_sequence_length = 2048;
                        this.modelSettings.qwen35_ane_prefill_tail_padding_min_tokens = 0;
                        this.modelSettings.qwen35_ane_prefill_fraction = this.selectedModel?.ane_prefill_default_fraction ?? 0.53;
                        this.modelSettings.qwen35_ane_prefill_max_layers = 64;
                        this.modelSettings.qwen35_ane_prefill_dual_ane = true;
                        this.modelSettings.qwen35_ane_prefill_gdn = true;
                        this.modelSettings.qwen35_ane_prefill_gdn_fraction = 0.5;
                        this.modelSettings.qwen35_ane_prefill_gdn_max_layers = 48;
                        this.modelSettings.qwen35_ane_prefill_cpu_enabled = false;
                        this.modelSettings.qwen35_ane_prefill_cpu_fraction = 0.135;
                        this.modelSettings.qwen35_ane_prefill_cpu_down_fraction = 0;
                        this.modelSettings.qwen35_ane_prefill_cpu_gdn_fraction = 0;
                        this.modelSettings.qwen35_ane_prefill_cpu_threads = 8;
                        this.modelSettings.qwen35_ane_prefill_cpu_shared_resource = true;
                        this.modelSettings.specprefill_enabled = false;
                        this.modelSettings.specprefill_draft_model = null;
                        this.modelSettings.specprefill_keep_pct = 0.2;
                        this.modelSettings.specprefill_threshold = null;
                        this.modelSettings.dflash_enabled = false;
                        this.modelSettings.dflash_draft_model = null;
                        this.modelSettings.dflash_draft_quant_enabled = true;
                        this.modelSettings.dflash_draft_quant_weight_bits = 4;
                        this.modelSettings.dflash_draft_quant_group_size = 64;
                        this.modelSettings.dflash_draft_window_size = null;
                        this.modelSettings.dflash_block_size = null;
                        this.modelSettings.dflash_verify_mode = 'adaptive';
                        this.modelSettings.mtp_enabled = false;
                        this.modelSettings.mtp_adaptive_max_depth = '';
                        this.modelSettings.trust_remote_code = false;
                    } else if (res.status === 404) {
                        window.omlxToast?.('warning', window.t('js.error.no_config_defaults'));
                    } else if (res.error) {
                        console.error('Failed to load generation config:', res.error);
                    }
                } finally {
                    this.loadingGenDefaults = false;
                }
                this.activeProfileName = null;
                this.profilesDrift = false;
            },

            // Status tab functions
            // Normalizes a host string for safe URL embedding:
            //  - unwraps existing IPv6 brackets so we can re-bracket consistently
            //  - maps unspecified bind addresses (0.0.0.0, ::) to a placeholder
            //    since they are not routable from a client
            //  - maps `localhost` to 127.0.0.1 for consistency with other URLs
            //  - bracket-wraps IPv6 addresses per RFC 3986 (`http://[::1]:8000/v1`)
            formatDisplayHost(host) {
                const value = (host || '').trim();
                if (!value) return '127.0.0.1';

                const unwrapped = value.startsWith('[') && value.endsWith(']')
                    ? value.slice(1, -1)
                    : value;

                if (unwrapped === '0.0.0.0' || unwrapped === '::') return 'your-ip-address';
                if (unwrapped === 'localhost') return '127.0.0.1';
                if (unwrapped.includes(':')) return `[${unwrapped}]`;
                return unwrapped;
            },

            get displayHost() {
                const host = this.selectedAlias || this.stats.host || '127.0.0.1';
                return this.formatDisplayHost(host);
            },

            get ttlPlaceholder() {
                if (this.selectedModel?.pinned) return window.t('modal.model_settings.ttl_pinned');
                const globalTtl = this.globalSettings.idle_timeout?.idle_timeout_seconds;
                if (globalTtl) {
                    return window.t('modal.model_settings.ttl_global_fallback').replace('{seconds}', globalTtl);
                }
                return window.t('modal.model_settings.ttl_no_ttl');
            },

            async loadServerInfo() {
                const res = await this._apiJson('/admin/api/server-info');
                if (res.ok) {
                    const aliases = Array.isArray(res.data.aliases) ? res.data.aliases : [];
                    this.serverAliases = aliases;
                    // Preserve user selection across reloads if still valid;
                    // otherwise default to the first alias when available.
                    if (this.selectedAlias && !aliases.includes(this.selectedAlias)) {
                        this.selectedAlias = '';
                    }
                    if (!this.selectedAlias && aliases.length > 0) {
                        this.selectedAlias = aliases[0];
                    }
                } else if (res.error) {
                    console.error('Failed to load server info:', res.error);
                    window.omlxToast?.('warning', window.t('js.error.load_server_info_failed'), { dedupeKey: 'load-server-info' });
                }
            },

            async restartServerStart() {
                if (this.restartServer.status === 'restarting'
                    || this.restartServer.status === 'waiting') {
                    return;
                }
                const confirmed = await window.omlxConfirm({
                    title: window.t('settings.server.restart_button'),
                    message: window.t('settings.server.restart_confirm'),
                    confirmLabel: window.t('settings.server.restart_button'),
                    variant: 'danger',
                });
                if (!confirmed) {
                    return;
                }

                this.restartServer = {
                    status: 'restarting',
                    message: window.t('settings.server.restart_status_sending'),
                };

                const res = await this._apiJson('/admin/api/server/restart', {
                    method: 'POST',
                    ignoreStatuses: [503],
                });
                if (res.error) {
                    // Network errors mid-restart are expected if the server
                    // dies before sending the 202; fall through to polling.
                    this.restartServer = {
                        status: 'waiting',
                        message: window.t('settings.server.restart_status_waiting'),
                    };
                    this._restartServerPoll();
                    return;
                }
                if (res.redirected) return;

                if (res.status === 503) {
                    const msg = this.formatApiError(res.data?.detail)
                        || window.t('settings.server.restart_status_unavailable');
                    this.restartServer = { status: 'unsupported', message: msg };
                    return;
                }

                if (res.status !== 202) {
                    this.restartServer = {
                        status: 'error',
                        message: window.t('settings.server.restart_status_unexpected')
                            .replace('{status}', String(res.status)),
                    };
                    return;
                }

                this.restartServer = {
                    status: 'waiting',
                    message: window.t('settings.server.restart_status_waiting'),
                };
                this._restartServerPoll();
            },

            _restartServerPoll() {
                const deadline = Date.now() + 60000;  // 60s max wait
                let sawDownAt = 0;
                const tick = async () => {
                    if (Date.now() > deadline) {
                        this.restartServer = {
                            status: 'error',
                            message: window.t('settings.server.restart_status_timeout'),
                        };
                        return;
                    }
                    let alive = false;
                    try {
                        const r = await fetch('/health', { cache: 'no-store' });
                        alive = r.ok;
                    } catch (e) {
                        alive = false;
                    }
                    if (!alive) {
                        // First time we see it down — record it. We require a
                        // down-then-up transition before declaring success, so
                        // a fast supervisor that hasn't killed the old process
                        // yet doesn't trick us into "instant success".
                        if (!sawDownAt) sawDownAt = Date.now();
                        setTimeout(tick, 1000);
                        return;
                    }
                    // Alive again. If we never observed the down state, the
                    // restart hasn't actually fired yet — keep polling.
                    if (!sawDownAt) {
                        setTimeout(tick, 1000);
                        return;
                    }
                    this.restartServer = {
                        status: 'idle',
                        message: window.t('settings.server.restart_status_back'),
                    };
                    // Small delay so the user sees the success state, then
                    // reload to ensure all caches/sessions re-sync.
                    setTimeout(() => window.location.reload(), 500);
                };
                tick();
            },

            get llmModels() {
                return this.models.filter(m => m.model_type === 'llm' || m.model_type === 'vlm' || !m.model_type);
            },

            shellQuote(value) {
                const s = String(value ?? '');
                if (!s) return "''";
                return `'${s.replace(/'/g, `'"'"'`)}'`;
            },

            shellEnvAssign(name, value) {
                return `${name}=${this.shellQuote(value)}`;
            },

            async claudeCodeCommand() {
                const authToken = this.stats.api_key_set ? await this.fetchStoredApiKey() : '';
                return this._claudeCodeCommand(authToken);
            },

            get claudeCodeCommandDisplay() {
                return this._claudeCodeCommand(this.stats.api_key_set ? '••••••••' : '');
            },

            _claudeCodeCommand(authToken) {
                const mode = this.globalSettings.claude_code.mode;
                if (mode === 'cloud') {
                    return 'env -u ANTHROPIC_BASE_URL -u ANTHROPIC_AUTH_TOKEN -u ANTHROPIC_DEFAULT_OPUS_MODEL -u ANTHROPIC_DEFAULT_SONNET_MODEL -u ANTHROPIC_DEFAULT_HAIKU_MODEL -u API_TIMEOUT_MS -u CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC claude';
                }
                // Local mode
                const port = this.stats.port || 8000;
                const opusModel = this.globalSettings.claude_code.opus_model || 'select-a-model';
                const sonnetModel = this.globalSettings.claude_code.sonnet_model || 'select-a-model';
                const haikuModel = this.globalSettings.claude_code.haiku_model || 'select-a-model';
                const parts = [];
                parts.push(this.shellEnvAssign('ANTHROPIC_BASE_URL', `${this.stats.scheme}://${this.displayHost}:${port}`));
                if (authToken) {
                    parts.push(this.shellEnvAssign('ANTHROPIC_AUTH_TOKEN', authToken));
                }
                parts.push(this.shellEnvAssign('ANTHROPIC_DEFAULT_OPUS_MODEL', opusModel));
                parts.push(this.shellEnvAssign('ANTHROPIC_DEFAULT_SONNET_MODEL', sonnetModel));
                parts.push(this.shellEnvAssign('ANTHROPIC_DEFAULT_HAIKU_MODEL', haikuModel));
                parts.push('API_TIMEOUT_MS=3000000');
                parts.push('CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1');
                // Deny LSP: its schema joins the tools array mid-session and
                // re-prefills the whole conversation on a caching server (#2349).
                parts.push('claude --disallowedTools LSP');
                return parts.join(' ');
            },

            async fetchStoredApiKey() {
                const res = await this._apiJson('/admin/api/auth/api-key', { method: 'POST' });
                if (res.redirected) return '';
                if (!res.ok) throw new Error('Failed to fetch API key');
                return res.data.api_key;
            },

            async toggleShowApiKey() {
                if (this.showApiKey) {
                    this.showApiKey = false;
                    this.revealedStoredApiKey = '';
                    return;
                }
                if (!this.globalSettings.auth.api_key && this.globalSettings.auth.api_key_set) {
                    this.revealedStoredApiKey = await this.fetchStoredApiKey();
                }
                this.showApiKey = true;
            },

            get apiKeyInputDisplay() {
                return this.globalSettings.auth.api_key || (this.showApiKey ? this.revealedStoredApiKey : '');
            },

            async saveClaudeCodeSettings() {
                const res = await this._postGlobalSetting({
                    claude_code_mode: this.globalSettings.claude_code.mode,
                    claude_code_opus_model: this.globalSettings.claude_code.opus_model,
                    claude_code_sonnet_model: this.globalSettings.claude_code.sonnet_model,
                    claude_code_haiku_model: this.globalSettings.claude_code.haiku_model,
                    claude_code_desktop_enabled: this.globalSettings.claude_code.desktop_enabled,
                });
                if (!res.ok) console.error('Failed to save Claude Code settings');
                // The toggle writes/restores the Claude Desktop gateway profile server-side.
                this.fetchClaudeDesktopStatus();
            },

            // ---- Dashboard block layout ----
            _dashLayoutLib() {
                return typeof DashboardLayout !== 'undefined' ? DashboardLayout : null;
            },
            get dashboardWidthClass() {
                const lib = this._dashLayoutLib();
                const width = this.dashEditing && this.dashDraft ? this.dashDraft.width : this.dashLayout?.width;
                return lib ? lib.widthClass(width) : 'max-w-7xl';
            },
            get dashWidthOptions() {
                const lib = this._dashLayoutLib();
                if (!lib) return [];
                return lib.WIDTH_IDS.map(id => ({ id, label: window.t(`status.layout.width_${id}`) }));
            },
            get dashTrayEmpty() {
                const lib = this._dashLayoutLib();
                return !!lib && this.dashPlacedIds.length >= lib.BLOCK_IDS.length;
            },
            dashPlaced(id) {
                return this.dashPlacedIds.includes(id);
            },
            get servingStatTiles() {
                const lib = this._dashLayoutLib();
                const draft = this.dashEditing ? this.dashDraft : null;
                const ids = draft
                    ? draft.servingTileOrder.filter(id => draft.servingTiles.includes(id))
                    : this.dashLayout?.serving_stats_tiles || lib?.DEFAULT_SERVING_TILES || [];
                const source = this.statsScope === 'alltime' ? this.alltimeStats : this.stats;
                return ids.map(id => {
                    const tile = SERVING_STAT_TILES[id];
                    const raw = source[tile.field] ?? 0;
                    return {
                        id,
                        label: window.t(tile.label),
                        value: tile.unit === '%' ? raw.toFixed(1) : this.formatServingCount(raw),
                        unit: tile.unit || '',
                    };
                });
            },
            get servingStatGridClass() {
                return SERVING_STAT_GRID_CLASSES[this.servingStatTiles.length] || '';
            },
            // Every tile in picker order, selected ones first.
            _dashServingTileDraft(tiles) {
                const lib = this._dashLayoutLib();
                const rest = lib.SERVING_TILE_IDS.filter(id => !tiles.includes(id));
                return { servingTileOrder: [...tiles, ...rest], servingTiles: [...tiles] };
            },
            dashTileLabel(id) {
                return window.t(SERVING_STAT_TILES[id]?.label || id);
            },
            dashTileChecked(id) {
                return !!this.dashDraft?.servingTiles.includes(id);
            },
            // At least one tile stays selected and at most SERVING_TILE_MAX.
            dashTileLocked(id) {
                const lib = this._dashLayoutLib();
                const count = this.dashDraft?.servingTiles.length || 0;
                return this.dashTileChecked(id) ? count <= 1 : count >= lib.SERVING_TILE_MAX;
            },
            toggleDashTile(id) {
                if (!this.dashEditing || !this.dashDraft || this.dashTileLocked(id)) return;
                const tiles = this.dashDraft.servingTiles;
                this.dashDraft.servingTiles = tiles.includes(id)
                    ? tiles.filter(t => t !== id)
                    : [...tiles, id];
            },
            dashTileDragStart(id, event) {
                this.dashTileDragId = id;
                const transfer = event.dataTransfer;
                if (!transfer) return;
                transfer.effectAllowed = 'move';
                transfer.setData('text/plain', id);  // Firefox starts no drag without data.
                const row = event.target.closest('li');
                if (row) transfer.setDragImage(row, 12, row.offsetHeight / 2);
            },
            // Reorders live while the pointer passes rows, like SortableJS.
            dashTileDragOver(id) {
                const dragId = this.dashTileDragId;
                const order = this.dashDraft?.servingTileOrder;
                if (!dragId || dragId === id || !order) return;
                const next = order.filter(t => t !== dragId);
                next.splice(order.indexOf(id), 0, dragId);
                this.dashDraft.servingTileOrder = next;
            },
            dashTileDragEnd() {
                this.dashTileDragId = null;
            },
            _dashAnnounce(message) {
                if (!message) return;
                if (this.dashAnnouncement === message && typeof this.$nextTick === 'function') {
                    this.dashAnnouncement = '';
                    this.$nextTick(() => { this.dashAnnouncement = message; });
                    return;
                }
                this.dashAnnouncement = message;
            },
            _dashFocusAction(el, preferredAction, fallbackAction) {
                if (!el || typeof this.$nextTick !== 'function') return;
                this.$nextTick(() => {
                    const pick = action => el.querySelector(`[data-dash-action="${action}"]:not([disabled])`);
                    const target = pick(preferredAction)
                        || (fallbackAction ? pick(fallbackAction) : null)
                        || el.querySelector('.dash-block-actions button:not([disabled])');
                    target?.focus?.();
                });
            },
            dashMoveTile(id, delta) {
                const order = this.dashDraft?.servingTileOrder;
                if (!this.dashEditing || !order || !delta) return;
                const index = order.indexOf(id);
                const target = index + delta;
                if (index < 0 || target < 0 || target >= order.length) return;
                const next = [...order];
                [next[index], next[target]] = [next[target], next[index]];
                this.dashDraft.servingTileOrder = next;
                this._dashAnnounce(
                    window.t('status.layout.announce_tile_moved')
                        .replace('{tile}', this.dashTileLabel(id))
                        .replace('{position}', String(target + 1))
                        .replace('{total}', String(next.length)),
                );
                if (typeof this.$nextTick === 'function') {
                    const dir = delta < 0 ? 'up' : 'down';
                    const opposite = delta < 0 ? 'down' : 'up';
                    this.$nextTick(() => {
                        const picker = this.$refs.dashGrid?.querySelector('.dash-tile-picker');
                        if (!picker) return;
                        const btn = picker.querySelector(`[data-dash-tile-move="${id}:${dir}"]:not([disabled])`)
                            || picker.querySelector(`[data-dash-tile-move="${id}:${opposite}"]:not([disabled])`);
                        btn?.focus?.();
                    });
                }
            },
            _dashBlockEl(id) {
                return this.$refs.dashGrid?.querySelector(`.dash-block[data-block="${id}"]`) || null;
            },
            // Creates the grid the first time the status tab is visible; GridStack
            // needs a measurable width. Later calls only refit block heights.
            ensureDashboardGrid() {
                const lib = this._dashLayoutLib();
                if (!lib || typeof GridStack === 'undefined' || this.mainTab !== 'status') return;
                if (dashGrid) {
                    this.refitDashboardBlocks();
                    return;
                }
                const el = this.$refs.dashGrid;
                if (!el || !el.offsetWidth) return;
                dashGrid = GridStack.init({
                    column: lib.COLUMNS,
                    cellHeight: 8,
                    margin: 12,
                    sizeToContent: true,
                    float: false,
                    animate: true,
                    minRow: 1,
                    disableDrag: true,
                    disableResize: true,
                    acceptWidgets: '.dash-tray-pill',
                    draggable: { handle: '.dash-block-handle', appendTo: 'body' },
                    resizable: { handles: 'e, w, se' },
                    columnOpts: {
                        columnMax: lib.COLUMNS,
                        breakpointForWindow: true,
                        breakpoints: [{ w: 752, c: 1, layout: 'list' }],
                    },
                }, el);
                dashGrid.on('dropped', (event, previous, node) => this._onDashTrayDrop(node));
                dashGrid.on('dragstop resizestop', () => {
                    this.dashLayoutRevision += 1;
                    this.refitDashboardBlocks();
                });
                GridStack.setupDragIn('.dash-tray-pill', { appendTo: 'body', helper: 'clone' });
                if (typeof ResizeObserver !== 'undefined') {
                    dashObserver = new ResizeObserver(() => this.refitDashboardBlocks());
                    el.querySelectorAll('.dash-block-body').forEach(body => dashObserver.observe(body));
                }
                const narrow = window.matchMedia('(max-width: 751.98px)');
                const syncNarrow = () => {
                    this.dashEditAvailable = !narrow.matches;
                    if (narrow.matches && this.dashEditing) this.cancelDashboardEdit();
                };
                narrow.addEventListener('change', syncNarrow);
                syncNarrow();
                this.applyDashboardLayout(this.dashLayout || lib.defaultLayout());
            },
            // Block heights follow their content (stats polling, x-show toggles).
            // GridStack measures the item's current box, which is still mid-transition
            // right after a move or resize, so run a second pass once it settles.
            refitDashboardBlocks() {
                if (!dashGrid || this.mainTab !== 'status') return;
                const run = () => {
                    if (!dashGrid || !this.$refs.dashGrid?.offsetWidth) return;
                    dashGrid.getGridItems().forEach(item => dashGrid.resizeToContent(item));
                };
                if (!dashRefitFrame) {
                    dashRefitFrame = requestAnimationFrame(() => {
                        dashRefitFrame = null;
                        run();
                    });
                }
                clearTimeout(dashRefitTimer);
                dashRefitTimer = setTimeout(run, 400);
            },
            _dashPark(el) {
                dashGrid.removeWidget(el, false, false);
                el.classList.add('dash-block-parked');
                this.dashLayoutRevision += 1;
            },
            _dashPlace(id, pos) {
                const lib = this._dashLayoutLib();
                const el = this._dashBlockEl(id);
                if (!el || el.gridstackNode) return null;
                el.classList.remove('dash-block-parked');
                dashGrid.makeWidget(el, { id, x: pos.x, y: pos.y, w: pos.w, h: 1, minW: lib.MIN_W });
                dashGrid.resizeToContent(el);
                if (!this.dashPlacedIds.includes(id)) this.dashPlacedIds = [...this.dashPlacedIds, id];
                this.dashLayoutRevision += 1;
                return el;
            },
            _dashBlockPos(id) {
                const lib = this._dashLayoutLib();
                const node = this._dashBlockEl(id)?.gridstackNode;
                if (!node || !lib) return null;
                return {
                    x: node.x ?? 0,
                    y: node.y ?? 0,
                    w: node.w ?? lib.COLUMNS,
                    h: node.h ?? 1,
                };
            },
            dashCanMoveBlock(id, direction) {
                void this.dashLayoutRevision;
                const lib = this._dashLayoutLib();
                if (!this.dashEditing || !dashGrid || !lib) return false;
                const pos = this._dashBlockPos(id);
                if (!pos) return false;
                if (direction === 'left') return pos.x > 0;
                if (direction === 'right') return pos.x + pos.w < lib.COLUMNS;
                if (direction === 'up') return pos.y > 0;
                if (direction === 'down') {
                    const others = dashGrid.getGridItems()
                        .map(item => item.gridstackNode)
                        .filter(node => node && node.id !== id);
                    return others.some(node => (node.y ?? 0) >= pos.y);
                }
                return false;
            },
            dashCanResizeBlock(id, deltaW) {
                void this.dashLayoutRevision;
                const lib = this._dashLayoutLib();
                if (!this.dashEditing || !dashGrid || !lib || !deltaW) return false;
                const pos = this._dashBlockPos(id);
                if (!pos) return false;
                return deltaW < 0 ? pos.w > lib.MIN_W : pos.w < lib.COLUMNS;
            },
            dashAddBlock(id) {
                const lib = this._dashLayoutLib();
                if (!dashGrid || !lib || !this.dashEditing || !lib.BLOCK_IDS.includes(id)) return;
                if (this.dashPlaced(id) || this._dashBlockEl(id)?.gridstackNode) return;
                const nextY = dashGrid.getGridItems().reduce(
                    (max, item) => Math.max(max, (item.gridstackNode?.y || 0) + (item.gridstackNode?.h || 1)),
                    0,
                );
                const el = this._dashPlace(id, { x: 0, y: nextY, w: lib.COLUMNS });
                if (!el) return;
                this.refitDashboardBlocks();
                this._dashAnnounce(
                    window.t('status.layout.announce_added')
                        .replace('{block}', window.t(`status.layout.block.${id}`)),
                );
                this._dashFocusAction(el, 'move-up', 'remove');
            },
            dashMoveBlock(id, direction) {
                const lib = this._dashLayoutLib();
                const el = this._dashBlockEl(id);
                if (!dashGrid || !lib || !this.dashEditing || !el?.gridstackNode) return;
                if (!this.dashCanMoveBlock(id, direction)) return;
                const STEP = 6;
                const pos = this._dashBlockPos(id);
                const others = dashGrid.getGridItems()
                    .map(item => item.gridstackNode)
                    .filter(node => node && node.id !== id);
                let nextX = pos.x;
                let nextY = pos.y;
                if (direction === 'left') {
                    nextX = Math.max(0, pos.x - STEP);
                } else if (direction === 'right') {
                    nextX = Math.min(lib.COLUMNS - pos.w, pos.x + STEP);
                } else if (direction === 'up') {
                    const above = others.filter(node => (node.y ?? 0) < pos.y);
                    nextY = above.length ? Math.max(...above.map(node => node.y ?? 0)) : 0;
                } else if (direction === 'down') {
                    const below = others.filter(node => (node.y ?? 0) > pos.y);
                    if (below.length) {
                        const nextRowY = Math.min(...below.map(node => node.y ?? 0));
                        const nextRowBottom = Math.max(
                            ...below
                                .filter(node => (node.y ?? 0) === nextRowY)
                                .map(node => (node.y ?? 0) + (node.h || 1)),
                        );
                        nextY = nextRowBottom;
                    } else {
                        const sameRow = others.filter(node => (node.y ?? 0) === pos.y);
                        nextY = pos.y + Math.max(pos.h, ...sameRow.map(node => node.h || 1));
                    }
                }
                dashGrid.update(el, { x: nextX, y: nextY });
                dashGrid.compact();
                this.dashLayoutRevision += 1;
                this.refitDashboardBlocks();
                this._dashAnnounce(
                    window.t('status.layout.announce_moved')
                        .replace('{block}', window.t(`status.layout.block.${id}`))
                        .replace('{direction}', window.t(`status.layout.dir_${direction}`)),
                );
                const opposites = { up: 'down', down: 'up', left: 'right', right: 'left' };
                this._dashFocusAction(el, `move-${direction}`, `move-${opposites[direction]}`);
            },
            dashResizeBlock(id, deltaW) {
                const lib = this._dashLayoutLib();
                const el = this._dashBlockEl(id);
                if (!dashGrid || !lib || !this.dashEditing || !el?.gridstackNode) return;
                if (!this.dashCanResizeBlock(id, deltaW)) return;
                const pos = this._dashBlockPos(id);
                const nextW = Math.min(lib.COLUMNS, Math.max(lib.MIN_W, pos.w + deltaW));
                const nextX = Math.min(lib.COLUMNS - nextW, Math.max(0, pos.x));
                dashGrid.update(el, { x: nextX, w: nextW });
                dashGrid.compact();
                this.dashLayoutRevision += 1;
                this.refitDashboardBlocks();
                this._dashAnnounce(
                    window.t('status.layout.announce_resized')
                        .replace('{block}', window.t(`status.layout.block.${id}`))
                        .replace('{width}', String(nextW))
                        .replace('{columns}', String(lib.COLUMNS)),
                );
                const preferred = deltaW < 0 ? 'narrower' : 'wider';
                const fallback = deltaW < 0 ? 'wider' : 'narrower';
                this._dashFocusAction(el, preferred, fallback);
            },
            applyDashboardLayout(layout) {
                const lib = this._dashLayoutLib();
                if (!dashGrid || !lib) return;
                layout = lib.normalizeLayout(layout);
                // No transition while rebuilding: the first content measurement of a
                // freshly placed item must see its final box, not an animating one.
                dashGrid.setAnimation(false);
                dashGrid.getGridItems().forEach(item => this._dashPark(item));
                this.dashPlacedIds = [];
                // Heights come from content, so saved y values only encode order. Pack
                // each block under the tallest block already occupying its columns;
                // a later block inserted at an occupied row would push earlier ones down.
                const bottoms = new Array(lib.COLUMNS).fill(0);
                [...layout.blocks]
                    .sort((a, b) => a.y - b.y || a.x - b.x)
                    .forEach(block => {
                        const y = Math.max(...bottoms.slice(block.x, block.x + block.w));
                        const el = this._dashPlace(block.id, { x: block.x, y, w: block.w });
                        const h = el?.gridstackNode?.h || 1;
                        for (let c = block.x; c < block.x + block.w; c++) bottoms[c] = y + h;
                    });
                dashGrid.setAnimation(true);
                this.refitDashboardBlocks();
            },
            collectDashboardLayout() {
                const lib = this._dashLayoutLib();
                const blocks = dashGrid.save(false).map(n => ({ id: n.id, x: n.x, y: n.y, w: n.w }));
                const draft = this.dashDraft;
                const serving_stats_tiles = draft?.servingTileOrder.filter(id => draft.servingTiles.includes(id));
                return lib.normalizeLayout({ version: 1, width: draft?.width, blocks, serving_stats_tiles });
            },
            _onDashTrayDrop(node) {
                const lib = this._dashLayoutLib();
                if (!dashGrid || !lib || !node?.el) return;
                const id = node.el.dataset.block;
                const pos = { x: node.x, y: node.y, w: node.w };
                // The dropped element is GridStack's clone of the tray pill.
                dashGrid.removeWidget(node.el, true, false);
                if (!lib.BLOCK_IDS.includes(id) || !this.dashEditing) return;
                this._dashPlace(id, pos);
                this.refitDashboardBlocks();
            },
            dashRemoveBlock(id) {
                const el = this._dashBlockEl(id);
                if (!dashGrid || !this.dashEditing || !el?.gridstackNode) return;
                if (id === 'serving_stats') this.dashTilePickerOpen = false;
                this._dashPark(el);
                this.dashPlacedIds = this.dashPlacedIds.filter(placed => placed !== id);
                dashGrid.compact();
                this._dashAnnounce(
                    window.t('status.layout.announce_removed')
                        .replace('{block}', window.t(`status.layout.block.${id}`)),
                );
                if (typeof this.$nextTick === 'function') {
                    this.$nextTick(() => {
                        const trayBtn = document.querySelector(
                            `.dash-tray-pill[data-block="${id}"] button.dash-tray-add`,
                        );
                        if (trayBtn && !trayBtn.disabled) {
                            trayBtn.focus();
                            return;
                        }
                        const fallback = this.$refs.dashGrid?.querySelector(
                            '.dash-block:not(.dash-block-parked) .dash-block-actions button:not([disabled])',
                        );
                        fallback?.focus?.();
                    });
                }
            },
            _dashAfterLayoutChange() {
                this.$nextTick(() => {
                    dashGrid?.onResize();
                    this.refitDashboardBlocks();
                });
            },
            startDashboardEdit() {
                if (!dashGrid || !this.dashLayout || !this.dashEditAvailable || this.dashEditing) return;
                this.dashDraft = {
                    width: this.dashLayout.width,
                    ...this._dashServingTileDraft(this.dashLayout.serving_stats_tiles),
                };
                this.dashSaveError = '';
                this.dashAnnouncement = '';
                this.dashTilePickerOpen = false;
                this.dashEditing = true;
                this.dashLayoutRevision += 1;
                dashGrid.enable();
                this._dashAfterLayoutChange();
            },
            cancelDashboardEdit() {
                if (!this.dashEditing) return;
                this.dashEditing = false;
                this.dashDraft = null;
                this.dashSaveError = '';
                this.dashAnnouncement = '';
                this.dashTilePickerOpen = false;
                if (dashGrid) {
                    dashGrid.disable();
                    this.applyDashboardLayout(this.dashLayout);
                }
                this._dashAfterLayoutChange();
            },
            resetDashboardLayout() {
                const lib = this._dashLayoutLib();
                if (!this.dashEditing || !lib) return;
                this.dashDraft.width = 'default';
                Object.assign(this.dashDraft, this._dashServingTileDraft(lib.DEFAULT_SERVING_TILES));
                this.applyDashboardLayout(lib.defaultLayout());
                this._dashAfterLayoutChange();
            },
            setDashboardWidth(width) {
                const lib = this._dashLayoutLib();
                if (!this.dashEditing || !lib || !lib.WIDTH_IDS.includes(width)) return;
                this.dashDraft.width = width;
                this._dashAfterLayoutChange();
            },
            async saveDashboardLayout() {
                if (!dashGrid || !this.dashEditing || this.dashSaving) return;
                const layout = this.collectDashboardLayout();
                this.dashSaving = true;
                this.dashSaveError = '';
                const res = await this._postGlobalSetting({ ui_dashboard_layout: layout });
                if (res.ok) {
                    this.dashLayout = layout;
                    this.globalSettings.ui.dashboard_layout = layout;
                    this.dashEditing = false;
                    this.dashDraft = null;
                    this.dashTilePickerOpen = false;
                    dashGrid.disable();
                    this._dashAfterLayoutChange();
                } else {
                    this.dashSaveError = window.t('status.layout.save_failed');
                }
                this.dashSaving = false;
            },

            async fetchClaudeDesktopStatus() {
                const { ok, data } = await this._apiJson('/admin/api/claude-desktop/status', { redirectOn401: false });
                if (ok) this.claudeDesktop.configured = !!data.configured;
            },

            async reapplyClaudeDesktopConfig() {
                this.claudeDesktop.working = true;
                this.claudeDesktop.message = '';
                const enabled = !!this.globalSettings.claude_code.desktop_enabled;
                const endpoint = enabled ? '/admin/api/claude-desktop/configure' : '/admin/api/claude-desktop/restore';
                const { ok, data } = await this._apiJson(endpoint, { method: 'POST', body: {}, redirectOn401: false });
                if (ok) this.claudeDesktop.configured = !!data.configured;
                this.claudeDesktop.working = false;
            },

            async restoreClaudeDesktopConfig() {
                if (this.claudeDesktop.working) return;
                this.claudeDesktop.working = true;
                this.claudeDesktop.message = '';
                try {
                    const { ok, data } = await this._apiJson('/admin/api/claude-desktop/restore', {
                        method: 'POST', body: {}, errorField: null, redirectOn401: false,
                    });
                    if (!ok) {
                        this.claudeDesktop.message = window.t('status.claude_code.desktop_restore_error');
                        return;
                    }
                    this.claudeDesktop.configured = !!data.configured;
                    this.globalSettings.claude_code.desktop_enabled = false;
                    await this.saveClaudeCodeSettings();
                    this.claudeDesktop.configured = !!data.configured;
                    this.claudeDesktop.message = window.t('status.claude_code.desktop_restore_success');
                } finally {
                    this.claudeDesktop.working = false;
                }
            },

            _launchCmd(tool) {
                const raw = this.stats.cli_prefix || 'omlx';
                const cli = raw === 'omlx' ? raw : this.shellQuote(raw);
                return `${cli} launch ${tool}`;
            },

            get claudeCommand() {
                return this._launchCmd('claude');
            },

            get claudeDesktopCommand() {
                return this._launchCmd('claude_desktop');
            },

            get codexCommand() {
                return this._launchCmd('codex');
            },

            get codexAppCommand() {
                return this._launchCmd('codex_app');
            },

            get copilotCommand() {
                return this._launchCmd('copilot');
            },

            get opencodeCommand() {
                return this._launchCmd('opencode');
            },

            get openclawCommand() {
                const profile = this.globalSettings.integrations.openclaw_tools_profile || 'coding';
                return `${this._launchCmd('openclaw')} --tools-profile ${profile}`;
            },

            get hermesCommand() {
                return this._launchCmd('hermes');
            },

            get piCommand() {
                return this._launchCmd('pi');
            },

            get vibeCommand() {
                const model = this.globalSettings.integrations.vibe_model;
                const command = this._launchCmd('vibe');
                return model ? `${command} --model ${this.shellQuote(model)}` : command;
            },

            get dshCommand() {
                return this._launchCmd('dsh');
            },

            get markitdownOcrModelMissing() {
                const id = this.globalSettings.integrations.markitdown_pdf_processing_engine;
                return id !== 'markitdown' && !(this.models || []).some(model => model.id === id);
            },

            get markitdownOcrModels() {
                return (this.models || []).filter((model) => {
                    const configType = String(model.config_model_type || '').toLowerCase();
                    return configType.includes('ocr');
                });
            },

            async saveIntegrationSettings() {
                const res = await this._postGlobalSetting({
                    integrations_copilot_model: this.globalSettings.integrations.copilot_model,
                    integrations_codex_model: this.globalSettings.integrations.codex_model,
                    integrations_opencode_model: this.globalSettings.integrations.opencode_model,
                    integrations_openclaw_model: this.globalSettings.integrations.openclaw_model,
                    integrations_hermes_model: this.globalSettings.integrations.hermes_model,
                    integrations_pi_model: this.globalSettings.integrations.pi_model,
                    integrations_vibe_model: this.globalSettings.integrations.vibe_model,
                    integrations_dsh_model: this.globalSettings.integrations.dsh_model,
                    integrations_openclaw_tools_profile: this.globalSettings.integrations.openclaw_tools_profile,
                    markitdown_enabled: this.globalSettings.integrations.markitdown_enabled,
                    markitdown_expose_model: this.globalSettings.integrations.markitdown_expose_model,
                    markitdown_max_file_size_mb: this.globalSettings.integrations.markitdown_max_file_size_mb,
                    markitdown_max_files_per_request: this.globalSettings.integrations.markitdown_max_files_per_request,
                    markitdown_pdf_processing_engine: this.globalSettings.integrations.markitdown_pdf_processing_engine,
                    macos_say_enabled: this.globalSettings.integrations.macos_say_enabled,
                    web_search_provider: this.globalSettings.integrations.web_search_provider,
                    web_search_brave_api_key: this.globalSettings.integrations.web_search_brave_api_key,
                    web_search_searxng_url: this.globalSettings.integrations.web_search_searxng_url,
                    web_search_ddgs_backends: this.globalSettings.integrations.web_search_ddgs_backends,
                    web_search_max_results: this.globalSettings.integrations.web_search_max_results,
                    web_search_content_mode: this.globalSettings.integrations.web_search_content_mode,
                    web_search_content_truncate: this.globalSettings.integrations.web_search_content_truncate,
                    web_search_content_max_chars: this.globalSettings.integrations.web_search_content_max_chars,
                    splash_path: this.globalSettings.integrations.splash_path,
                    splash_kv_format: this.globalSettings.integrations.splash_kv_format,
                    splash_activations: this.globalSettings.integrations.splash_activations,
                    splash_max_memory_gb: this.globalSettings.integrations.splash_max_memory_gb,
                    splash_ssd_cache_gb: this.globalSettings.integrations.splash_ssd_cache_gb,
                    splash_sparse_kv_memory_gb: this.globalSettings.integrations.splash_sparse_kv_memory_gb,
                    splash_ane_prefill: this.globalSettings.integrations.splash_ane_prefill,
                    splash_max_concurrent_requests: this.globalSettings.integrations.splash_max_concurrent_requests,
                }, {
                    redirectOn401: true,
                    fallbackErrorKey: 'settings.integrations.save_failed',
                });
                if (res.redirected) return '';
                if (!res.ok) {
                    if (res.error) {
                        console.error('Failed to save integration settings:', res.error);
                        return String(res.error);
                    }
                    console.error('Failed to save integration settings');
                    return res.errorMessage;
                }
                this._integrationsSavedSnapshot = JSON.parse(JSON.stringify(this.globalSettings.integrations || {}));
                return '';
            },

            parseIntegrationNumber(value) {
                return value === '' || value === null || value === undefined ? '' : Number(value);
            },

            async updateIntegrationSetting(key, value, options = {}) {
                if (!this._integrationsSavedSnapshot) {
                    this._integrationsSavedSnapshot = JSON.parse(JSON.stringify(this.globalSettings.integrations || {}));
                }
                const seq = ++this._integrationSaveSeq;
                this.globalSettings.integrations[key] = value;
                const error = await this.saveIntegrationSettings();
                if (seq !== this._integrationSaveSeq) return false;
                if (error) {
                    this.globalSettings.integrations = JSON.parse(JSON.stringify(this._integrationsSavedSnapshot));
                    const targetEl = options.targetEl;
                    if (targetEl) {
                        const restored = this.globalSettings.integrations[key];
                        targetEl.value = restored ?? '';
                    }
                    window.omlxToast?.('error', error, { dedupeKey: 'integration-save-error' });
                    return false;
                }
                if (options.reloadModels) {
                    await this.loadModels();
                }
                return true;
            },

            // Number inputs where an empty field means "automatic".
            optionalNumber(value) {
                return value === '' || value === null || value === undefined ? null : Number(value);
            },

            // The first external engine that can serve the model, or ''.
            firstUsableExternalEngine() {
                const usable = (this.modelSettings.external_engines || []).find(e => e.compatible);
                return usable ? usable.id : '';
            },

            isGgufModel() {
                return this.modelSettings.model_format === 'gguf';
            },

            // A GGUF runs on an external engine even when its settings pick none.
            effectiveExternalEngine() {
                if (this.modelSettings.external_engine) return this.modelSettings.external_engine;
                if (!this.isGgufModel()) return '';
                return this.firstUsableExternalEngine() || this.modelSettings.external_engines?.[0]?.id || '';
            },

            externalEngineDraftRepo() {
                const engines = this.modelSettings.external_engines || [];
                const engine = engines.find(e => e.id === this.effectiveExternalEngine()) || engines[0];
                return engine && !engine.compatible ? engine.draft_repo || '' : '';
            },

            async downloadEngineDraft() {
                const repoId = this.externalEngineDraftRepo();
                if (!repoId) return;
                const res = await this._apiJson('/admin/api/hf/download', {
                    method: 'POST',
                    body: { repo_id: repoId },
                    fallbackErrorKey: 'js.error.start_download_failed',
                });
                if (res.redirected) return;
                if (!res.ok) {
                    window.omlxToast?.('error', res.error ? window.t('js.error.hf_connect_failed') : res.errorMessage);
                    return;
                }
                window.omlxToast?.('success', window.t('js.success.download_started').replace('{repo_id}', repoId));
                await this.loadHFTasks();
                this.startHFRefresh();
            },

            externalEngineReason() {
                const engines = this.modelSettings.external_engines || [];
                const selected = engines.find(e => e.id === this.effectiveExternalEngine());
                if (selected) return selected.compatible ? '' : selected.reason;
                if (engines.some(e => e.compatible)) return '';
                return engines.map(e => engines.length > 1 ? `${e.label}: ${e.reason}` : e.reason).join(' ');
            },

            externalEngineNote() {
                const engines = this.modelSettings.external_engines || [];
                const selected = engines.find(e => e.id === this.effectiveExternalEngine());
                return selected?.compatible ? (selected.note || '') : '';
            },

            // Saves a Splash size in GB; empty means automatic. A value the
            // server would reject is put back so later saves keep working.
            async saveSplashSize(field, input, minimum) {
                const previous = this.globalSettings.integrations[field];
                const value = this.optionalNumber(input.value);
                let error = '';
                if (value !== null && !(value >= minimum)) {
                    error = window.t('settings.integrations.splash.invalid_size');
                } else {
                    this.globalSettings.integrations[field] = value;
                    error = await this.saveIntegrationSettings();
                }
                if (error) {
                    this.globalSettings.integrations[field] = previous;
                    input.value = previous ?? '';
                }
                this.splashOptionsError = error;
            },

            editSplashPath() {
                const splash = this.globalSettings.external_engines.splash;
                this.splashPath.draft = this.globalSettings.integrations.splash_path || splash.path || '';
                this.splashPath.error = '';
                this.splashPath.editing = true;
            },

            async applySplashPath(path) {
                this.splashPath.saving = true;
                this.splashPath.error = '';
                const previous = this.globalSettings.integrations.splash_path;
                this.globalSettings.integrations.splash_path = (path || '').trim() || null;
                const error = await this.saveIntegrationSettings();
                if (error) {
                    this.globalSettings.integrations.splash_path = previous;
                    this.splashPath.error = error;
                } else {
                    this.splashPath.editing = false;
                    await this.loadGlobalSettings();
                    this.loadModels();
                }
                this.splashPath.saving = false;
            },

            get transformersStatus() {
                return this.globalSettings.external_engines.transformers;
            },

            torchRuntimeText() {
                const engine = this.transformersStatus;
                const runtime = engine.runtime;
                const size = (bytes) => this.formatSizeBytes(bytes);
                if (engine.torch_version && !runtime.active) {
                    return window.t('settings.integrations.transformers.runtime_system').replace('{version}', engine.torch_version);
                }
                if (runtime.state === 'installing') {
                    return window.t('settings.integrations.transformers.runtime_downloading')
                        .replace('{done}', size(runtime.downloaded_bytes)).replace('{total}', size(runtime.download_bytes));
                }
                if (runtime.state === 'installed') {
                    return window.t('settings.integrations.transformers.runtime_installed')
                        .replace('{version}', runtime.version).replace('{size}', size(runtime.size_bytes));
                }
                return window.t('settings.integrations.transformers.runtime_hint')
                    .replace('{version}', runtime.version).replace('{size}', size(runtime.download_bytes));
            },

            async transformersRuntimeRequest(method, path) {
                this.transformersError = '';
                const res = await this._apiJson('/admin/api/transformers-runtime' + path, {
                    method,
                    fallbackErrorKey: 'settings.integrations.save_failed',
                });
                if (res.redirected) return;
                if (!res.ok) {
                    this.transformersError = res.error ? String(res.error) : res.errorMessage;
                    return;
                }
                this.globalSettings.external_engines.transformers = res.data;
            },

            get latestTransformers() {
                return this.transformersStatus.latest;
            },

            latestTransformersText() {
                const latest = this.latestTransformers;
                const key = (name) => window.t('settings.integrations.transformers.' + name);
                if (latest.state === 'installing') {
                    if (latest.download_bytes && latest.downloaded_bytes >= latest.download_bytes) return key('latest_checking');
                    return key('runtime_downloading')
                        .replace('{done}', this.formatSizeBytes(latest.downloaded_bytes)).replace('{total}', this.formatSizeBytes(latest.download_bytes));
                }
                const parts = [key('latest_bundled').replace('{version}', latest.bundled_version)];
                if (latest.version) parts.push(key('latest_downloaded').replace('{version}', latest.version));
                if (this.latestTransformersPypi?.version) parts.push(key('latest_pypi').replace('{version}', this.latestTransformersPypi.version));
                return parts.join(' · ');
            },

            async loadLatestTransformersPypi() {
                if (this.latestTransformersPypi) return;
                this.latestTransformersPypi = { version: '', newer: false, error: '' };
                const res = await this._apiJson('/admin/api/transformers-runtime/latest/pypi', {
                    fallbackErrorKey: 'settings.integrations.save_failed',
                });
                if (res.redirected) return;
                this.latestTransformersPypi = res.ok
                    ? res.data
                    : { version: '', newer: false, error: res.error ? String(res.error) : res.errorMessage };
            },

            async removeLatestTransformers() {
                const latest = this.latestTransformers;
                const message = window.t('settings.integrations.transformers.latest_remove_confirm')
                    .replace('{version}', latest.version).replace('{size}', this.formatSizeBytes(latest.size_bytes));
                const confirmed = await window.omlxConfirm({
                    title: window.t('feedback.confirm.danger_title'),
                    message,
                    variant: 'danger',
                });
                if (!confirmed) return;
                await this.transformersRuntimeRequest('DELETE', '/latest');
                await this.loadGlobalSettings();
            },

            async pollTransformersStatus() {
                if (this.transformersPolling) return;
                this.transformersPolling = true;
                while (this.transformersStatus.runtime.state === 'installing' || this.latestTransformers.state === 'installing') {
                    await new Promise(resolve => setTimeout(resolve, 1000));
                    await this.transformersRuntimeRequest('GET', '');
                }
                this.transformersPolling = false;
            },

            async removeTorchRuntime() {
                const size = this.formatSizeBytes(this.transformersStatus.runtime.size_bytes);
                const confirmed = await window.omlxConfirm({
                    title: window.t('feedback.confirm.danger_title'),
                    message: window.t('settings.integrations.transformers.remove_confirm').replace('{size}', size),
                    variant: 'danger',
                });
                if (!confirmed) return;
                await this.transformersRuntimeRequest('DELETE', '');
                await this.loadGlobalSettings();
                this.loadModels();
            },

            async toggleTransformersSetting(key) {
                const enabled = !this.globalSettings.integrations[key];
                this.transformersError = '';
                const res = await this._postGlobalSetting({ [key]: enabled }, {
                    errorField: 'transformersError',
                    fallbackErrorKey: 'settings.integrations.save_failed',
                });
                if (res.ok) this.globalSettings.integrations[key] = enabled;
                await this.transformersRuntimeRequest('GET', '');
                this.loadModels();
            },

            ddgsBackendChecked(name) {
                return (this.globalSettings.integrations.web_search_ddgs_backends || '')
                    .split(',').map(s => s.trim()).filter(Boolean).includes(name);
            },

            toggleDdgsBackend(name) {
                const current = (this.globalSettings.integrations.web_search_ddgs_backends || '')
                    .split(',').map(s => s.trim()).filter(Boolean);
                const next = current.includes(name)
                    ? current.filter(b => b !== name)
                    : [...current, name];
                return this.updateIntegrationSetting('web_search_ddgs_backends', next.join(','));
            },

            async testWebSearch() {
                if (this.webSearchTest.running) return;
                this.webSearchTest = { running: true, ok: null, message: '' };
                const res = await this._apiJson('/admin/api/web-search/test', {
                    method: 'POST',
                    body: {
                        provider: this.globalSettings.integrations.web_search_provider,
                        brave_api_key: this.globalSettings.integrations.web_search_brave_api_key || '',
                        searxng_url: this.globalSettings.integrations.web_search_searxng_url || '',
                        ddgs_backends: this.globalSettings.integrations.web_search_ddgs_backends || '',
                        max_results: this.globalSettings.integrations.web_search_max_results,
                    },
                });
                if (res.redirected) {
                    this.webSearchTest = { running: false, ok: null, message: '' };
                    return;
                }
                if (res.error) {
                    this.webSearchTest = {
                        running: false,
                        ok: false,
                        message: window.t('settings.integrations.websearch.test_failed'),
                    };
                    return;
                }
                const payload = res.data || {};
                if (payload.ok) {
                    this.webSearchTest = {
                        running: false,
                        ok: true,
                        message: window.t('settings.integrations.websearch.test_success')
                            .replace('{count}', (payload.results || []).length),
                    };
                } else {
                    const message = payload.error?.message
                        || this.formatApiError(payload.detail)
                        || window.t('settings.integrations.websearch.test_failed');
                    this.webSearchTest = { running: false, ok: false, message };
                }
            },

            async saveLanguage(lang) {
                const res = await this._postGlobalSetting({ ui_language: lang });
                if (res.ok) location.reload();
                else console.error('Failed to save language');
            },

            async loadStats(includeAlltime = true) {
                const params = new URLSearchParams();
                if (this.selectedStatsModel) {
                    params.set('model', this.selectedStatsModel);
                }
                const url = '/admin/api/stats' + (params.toString() ? '?' + params : '');
                const res = await this._apiJson(url);
                if (res.redirected) return;
                if (res.ok) {
                    this.stats = { ...this.stats, ...res.data };
                    this.statsStale = false;
                    this.statsError = '';
                    this.recordThroughputSample();
                } else {
                    if (res.error) console.error('Failed to load stats:', res.error);
                    this.statsStale = true;
                    this.statsError = window.t('status.stale_metrics.message');
                    if (res.error) return;
                }

                if (!includeAlltime) return;

                // Load all-time stats
                const alltimeParams = new URLSearchParams({ scope: 'alltime' });
                if (this.selectedStatsModel) {
                    alltimeParams.set('model', this.selectedStatsModel);
                }
                const alltimeRes = await this._apiJson('/admin/api/stats?' + alltimeParams);
                if (alltimeRes.ok) {
                    this.alltimeStats = { ...this.alltimeStats, ...alltimeRes.data };
                } else if (alltimeRes.error) {
                    console.error('Failed to load stats:', alltimeRes.error);
                    this.statsStale = true;
                    this.statsError = window.t('status.stale_metrics.message');
                }
            },

            recordThroughputSample() {
                const now = Date.now();
                let gen = 0;
                let prefill = 0;
                for (const m of (this.stats.active_models?.models || [])) {
                    for (const g of (m.generating || [])) gen += g.tokens_per_second || 0;
                    for (const p of (m.prefilling || [])) prefill += p.speed || 0;
                }
                const buf = this._throughputSamples || (this._throughputSamples = []);
                if (gen > 0 || prefill > 0) buf.push({ t: now, gen, prefill });
                const cutoff = now - this.throughputWindowMs;
                while (buf.length && buf[0].t < cutoff) buf.shift();
                const avg = (key) => {
                    const xs = buf.filter(x => x[key] > 0);
                    return xs.length ? xs.reduce((a, x) => a + x[key], 0) / xs.length : 0;
                };
                this.avgGenTps = avg('gen');
                this.avgPrefillTps = avg('prefill');
            },

            async _clearCache(url, confirmField, errKey, sourceEl = null) {
                const container = sourceEl?.closest?.('[data-inline-confirm]') || null;
                const res = await this._apiJson(url, {
                    method: 'POST', redirectOn401: true, fallbackErrorKey: errKey, alertError: true,
                });
                this[confirmField] = false;
                if (res.redirected) return;
                if (res.ok) await this.loadStats();
                window.omlxRestoreFocus?.([
                    () => container?.querySelector('[data-inline-confirm-trigger]'),
                    '#main-content',
                ], {
                    nextTick: typeof this.$nextTick === 'function' ? fn => this.$nextTick(fn) : undefined,
                });
            },

            async clearStats(sourceEl = null) {
                await this._clearCache('/admin/api/stats/clear', 'showClearStatsConfirm', 'js.error.clear_stats_failed', sourceEl);
            },

            async clearAlltimeStats(sourceEl = null) {
                await this._clearCache('/admin/api/stats/clear-alltime', 'showClearAlltimeConfirm', 'js.error.clear_alltime_stats_failed', sourceEl);
            },

            async clearSsdCache(sourceEl = null) {
                await this._clearCache('/admin/api/ssd-cache/clear', 'showClearSsdCacheConfirm', 'js.error.clear_ssd_cache_failed', sourceEl);
            },

            async clearHotCache(sourceEl = null) {
                await this._clearCache('/admin/api/hot-cache/clear', 'showClearHotCacheConfirm', 'js.error.clear_hot_cache_failed', sourceEl);
            },

            isTelemetryPaused() {
                if (window.omlxCommon && typeof window.omlxCommon.isTelemetryPaused === 'function') {
                    return window.omlxCommon.isTelemetryPaused();
                }
                return Boolean(this.telemetryPaused);
            },

            syncTelemetryPaused(paused) {
                this.telemetryPaused = Boolean(paused);
                if (this.telemetryPaused) {
                    this.stopStatsRefresh();
                } else if (this.mainTab === 'status' && !document.hidden) {
                    this.startStatsRefresh();
                }
            },

            toggleTelemetryPaused() {
                if (window.omlxCommon && typeof window.omlxCommon.toggleTelemetryPaused === 'function') {
                    window.omlxCommon.toggleTelemetryPaused({ source: 'status' });
                    return;
                }
                this.syncTelemetryPaused(!this.telemetryPaused);
            },

            async refreshStatusTelemetry() {
                if (this.telemetryRefreshing) return;
                this.telemetryRefreshing = true;
                try {
                    if (window.omlxCommon && typeof window.omlxCommon.requestTelemetryRefresh === 'function') {
                        window.omlxCommon.requestTelemetryRefresh('status');
                    }
                    await this.loadStats(true);
                    this._statsLoadedOnce = true;
                    if (typeof window.omlxAnnounce === 'function') {
                        window.omlxAnnounce(window.t('live_updates.announced.refreshed'), 'polite');
                    }
                } finally {
                    this.telemetryRefreshing = false;
                }
            },

            startStatsRefresh() {
                this.stopStatsRefresh();
                if (this.isTelemetryPaused()) {
                    return;
                }
                this.loadStats();
                this._statsLoadedOnce = true;
                this._statsRefreshTimer = setInterval(() => {
                    if (this.isTelemetryPaused()) {
                        this.stopStatsRefresh();
                        return;
                    }
                    this.loadStats(false);
                }, 500);
            },

            stopStatsRefresh() {
                if (this._statsRefreshTimer) {
                    clearInterval(this._statsRefreshTimer);
                    this._statsRefreshTimer = null;
                }
            },

            formatNumber(num) {
                const compact = window.omlxCount?.eastAsian?.(num);
                if (compact != null) return compact;
                if (num >= 1000000000) return (num / 1000000000).toFixed(1) + 'B';
                if (num >= 10000000) return (num / 1000000).toFixed(1) + 'M';
                return num.toLocaleString();
            },

            setStatsNumberScale(value) {
                this.statsNumberScale = value;
                window.omlxCount?.setScale?.(value);
            },

            formatServingCount(value) {
                if (this.statsNumberScale === 'exact') {
                    return window.omlxCount.exact(value);
                }
                return this.formatNumber(value);
            },

            cacheObsCumulative(stats, selectedModel) {
                const entries = stats.runtime_cache?.models || [];
                if (entries.length === 0) return {};

                if (selectedModel) {
                    const entry = entries.find(m => m.id === selectedModel);
                    return entry?.cache_rates?.cumulative || {};
                }

                const sumKeys = ['prefix_hits', 'prefix_misses', 'evictions', 'ssd_hot_hits', 'ssd_disk_loads', 'ssd_saves', 'hot_cache_evictions', 'hot_cache_promotions'];
                let agg = {};

                for (const m of entries) {
                    const c = m.cache_rates?.cumulative;
                    if (!c || Object.keys(c).length === 0) continue;
                    for (const k of sumKeys) {
                        agg[k] = (agg[k] || 0) + (c[k] || 0);
                    }
                }

                const ph = agg.prefix_hits || 0;
                const pm = agg.prefix_misses || 0;
                const sh = agg.ssd_hot_hits || 0;
                const sd = agg.ssd_disk_loads || 0;
                agg.prefix_hit_rate = (ph + pm) > 0 ? ph / (ph + pm) : 0;
                agg.ssd_hot_rate = (sh + sd) > 0 ? sh / (sh + sd) : 0;

                return agg;
            },

            formatSizeBytes(bytes) {
                if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
                if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(0) + ' MB';
                return '0';
            },

            formatByteCount(bytes) {
                if (bytes == null || !Number.isFinite(bytes)) return '';
                if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
                if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
                if (bytes >= 1024) return (bytes / 1024).toFixed(1) + ' KB';
                return Math.max(0, Math.round(bytes)) + ' B';
            },

            formatTokenCount(n) {
                const compact = window.omlxCount?.eastAsian?.(n);
                if (compact != null) return compact;
                if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
                if (n >= 1000) return (n / 1000).toFixed(1) + 'k';
                return String(n);
            },

            formatDurationShort(seconds) {
                if (seconds == null || !Number.isFinite(seconds)) return '—';
                if (seconds < 1) return `${seconds.toFixed(1)}s`;
                const rounded = Math.round(seconds);
                if (rounded < 60) return `${rounded}s`;
                const minutes = Math.floor(rounded / 60);
                const rem = rounded % 60;
                if (minutes < 60) return `${minutes}m ${rem}s`;
                const hours = Math.floor(minutes / 60);
                return `${hours}h ${minutes % 60}m`;
            },

            formatActivityAge(seconds) {
                if (seconds == null || !Number.isFinite(seconds)) return '';
                return window.t('status.active_models.last_token_ago').replace('{age}', this.formatDurationShort(seconds));
            },

            formatActivityMetadata(activity) {
                const parts = [];
                if (activity.input_count != null) parts.push(activity.input_count + ' inputs');
                if (activity.document_count != null) parts.push(activity.document_count + ' docs');
                if (activity.token_count != null) parts.push(this.formatTokenCount(activity.token_count) + ' tok');
                if (activity.text_length != null) parts.push(activity.text_length + ' chars');
                if (activity.chunk_count != null) parts.push(activity.chunk_count + ' chunks');
                if (activity.output_bytes != null) parts.push(this.formatByteCount(activity.output_bytes));
                if (activity.file_size_bytes != null && activity.file_size_bytes > 0) parts.push(this.formatByteCount(activity.file_size_bytes));
                return parts.join(' · ');
            },

            activityState(seconds) {
                if (seconds == null || !Number.isFinite(seconds)) return 'active';
                if (seconds < 15) return 'active';
                if (seconds < 30) return 'slow';
                return 'stalled';
            },

            activityStateLabel(seconds) {
                const state = this.activityState(seconds);
                return window.t('status.active_models.state_' + state);
            },

            activityStateClass(seconds) {
                const state = this.activityState(seconds);
                if (state === 'stalled') return 'bg-red-50 text-red-700 border-red-200';
                if (state === 'slow') return 'bg-amber-50 text-amber-700 border-amber-200';
                return 'bg-green-50 text-green-700 border-green-200';
            },

            get runtimeHotCachePercent() {
                const rc = this.stats.runtime_cache;
                if (!rc || !rc.hot_cache_max_bytes) return 0;
                return Math.min(100, (rc.hot_cache_size_bytes / rc.hot_cache_max_bytes) * 100);
            },

            get runtimeSsdCachePercent() {
                const rc = this.stats.runtime_cache;
                if (!rc || !rc.disk_max_bytes) return 0;
                return Math.min(100, (rc.total_size_bytes / rc.disk_max_bytes) * 100);
            },

            get activeModelsPressurePercent() {
                const mp = this.stats.active_models?.memory_pressure;
                if (!mp || !mp.hard_bytes) return 0;
                return Math.min(100, (mp.current_bytes / mp.hard_bytes) * 100);
            },

            get activeModelsSoftPercent() {
                const mp = this.stats.active_models?.memory_pressure;
                if (!mp || !mp.hard_bytes || !mp.soft_bytes) return 0;
                return Math.min(100, (mp.soft_bytes / mp.hard_bytes) * 100);
            },

            get activeModelsPressureBarColor() {
                const pct = this.activeModelsPressurePercent;
                if (pct >= 90) return 'var(--danger)';
                // custom_theme.js sets --meter-high/--meter-mid only for custom status roles.
                if (pct >= 80) return 'var(--meter-high, rgb(var(--palette-orange-500)))';
                if (pct >= 70) return 'var(--warning)';
                if (pct >= 60) return 'var(--meter-mid, rgb(var(--palette-yellow-400)))';
                return 'var(--success)';
            },

            get activeModelsPressureBarStyle() {
                return `width: ${this.activeModelsPressurePercent}%; height: 100%; display: block; background-color: ${this.activeModelsPressureBarColor};`;
            },

            get activeModelsSoftMarkerStyle() {
                return `left: ${this.activeModelsSoftPercent}%; width: 1px; background-color: rgb(var(--palette-neutral-700) / 0.6);`;
            },

            formatUptime(seconds) {
                if (seconds == null || !Number.isFinite(seconds)) return '';
                const total = Math.floor(seconds);
                const days = Math.floor(total / 86400);
                const hours = Math.floor((total % 86400) / 3600);
                const minutes = Math.floor((total % 3600) / 60);
                if (days > 0) return `${days}d ${hours}h`;
                if (hours > 0) return `${hours}h ${minutes}m`;
                return `${minutes}m`;
            },

            async unloadAllModels() {
                const loaded = (this.stats.active_models?.models || []).filter(m => !m.is_loading);
                if (!loaded.length) return;
                const confirmed = await window.omlxConfirm({
                    title: window.t('status.header.unload_all'),
                    message: window.t('status.header.unload_all_confirm').replace('{count}', String(loaded.length)),
                    confirmLabel: window.t('status.header.unload_all'),
                    variant: 'danger',
                });
                if (!confirmed) {
                    return;
                }
                for (const model of loaded) {
                    await this.unloadModel(model.id);
                }
                await this.loadStats();
            },

            activeModelsPressureLabel() {
                const mp = this.stats.active_models?.memory_pressure;
                if (!mp || !mp.enabled || !mp.hard_bytes) {
                    return window.t('status.active_models.enforcer_disabled');
                }
                return window.t('status.active_models.pressure_label')
                    .replace('{current}', this.formatSizeBytes(mp.current_bytes))
                    .replace('{soft}', this.formatSizeBytes(mp.soft_bytes))
                    .replace('{hard}', this.formatSizeBytes(mp.hard_bytes));
            },

            modelSizeLabel(model) {
                if (!model) return '-';
                const estimated = model.estimated_size_formatted || '-';
                if (model.is_loading) {
                    return estimated;
                }
                // actual_size is a rough phys_footprint delta captured at load
                // time and can include neighboring KV growth — mark with ~obs
                // so it doesn't read as exact.
                const actual = model.actual_size_formatted;
                if (!actual) {
                    return estimated;
                }
                if (!estimated || estimated === actual) {
                    return window.t('status.active_models.size_observed')
                        .replace('{size}', actual);
                }
                return window.t('status.active_models.size_observed_estimated')
                    .replace('{size}', actual)
                    .replace('{estimated}', estimated);
            },

            clusterBadgeLabel(cluster) {
                if (!cluster) return '';
                const tensor = window.t('cluster.badge.tensor') + '×' + (cluster.tensor_parallel_size || 1);
                const pipeline = window.t('cluster.badge.pipeline') + '×' + (cluster.pipeline_stages || 1);
                let strategy = tensor;
                if (cluster.strategy === 'pipeline') {
                    strategy = pipeline;
                } else if (cluster.strategy === 'hybrid') {
                    strategy = tensor + '+' + pipeline;
                }
                return window.t('cluster.badge.label') + ' · ' + strategy;
            },

            copyToClipboard(text) {
                return window.omlxCommon.copyText(text, {
                    announceKey: 'cluster.common.copied',
                });
            },

            copyKernelRecoveryCommand() {
                const cmd = this.stats.custom_kernels?.recovery_command;
                if (!cmd) return;
                this.copyToClipboard(cmd);
                this.kernelFixCopied = true;
                setTimeout(() => {
                    this.kernelFixCopied = false;
                }, 2000);
            },

            // Name clients send for a model: its alias when set, as /v1/models lists it.
            apiModelName(id) {
                return this.managerModelInfo(id)?.settings?.model_alias || id;
            },

            async logout() {
                try {
                    await fetch('/admin/api/logout', { method: 'POST' });
                } catch (err) {
                    console.error('Logout error:', err);
                    window.omlxToast?.('warning', window.t('js.error.logout_failed'));
                } finally {
                    window.location.href = '/admin';
                }
            },

            // Shared external endpoint settings (both bench tabs)
            saveExternalEndpoint() {
                localStorage.setItem('omlx_bench_external_base_url', this.externalBaseUrl.trim());
                localStorage.setItem('omlx_bench_external_api_key', this.externalApiKey);
                localStorage.setItem('omlx_bench_external_model', this.externalModel.trim());
            },

            externalConfigValid() {
                return !!(this.externalBaseUrl.trim() && this.externalModel.trim());
            },

            externalRequestBody() {
                return {
                    base_url: this.externalBaseUrl.trim(),
                    api_key: this.externalApiKey,
                    model: this.externalModel.trim(),
                };
            },

            parseAccuracyExtraBody() {
                const raw = this.accExternalExtraBody.trim();
                if (!raw) return {};

                let value;
                try {
                    value = JSON.parse(raw);
                } catch (_) {
                    throw new Error(window.t('js.error.external_extra_body_invalid_json'));
                }
                if (value === null || Array.isArray(value) || typeof value !== 'object') {
                    throw new Error(window.t('js.error.external_extra_body_object_required'));
                }

                const protectedFields = new Set([
                    'model', 'messages', 'stream', 'stream_options',
                    'max_tokens', 'temperature', 'api_key', 'authorization',
                ]);
                const blocked = Object.keys(value).filter(
                    key => protectedFields.has(key.toLowerCase())
                );
                if (blocked.length > 0) {
                    throw new Error(
                        window.t('js.error.external_extra_body_protected')
                            .replace('{fields}', blocked.sort().join(', '))
                    );
                }
                return value;
            },

            saveAccExternalMaxTokens() {
                localStorage.setItem('omlx_acc_external_max_tokens', this.accExternalMaxTokens.trim());
            },

            // Optional accuracy-only floor for per-question max_tokens.
            // Returns null when unset; throws on invalid input.
            parseAccuracyMaxTokens(input) {
                const raw = input.trim();
                if (!raw) return null;
                const value = Number(raw);
                if (!Number.isInteger(value) || value < 1 || value > 1000000) {
                    throw new Error(window.t('js.error.external_max_tokens_invalid'));
                }
                return value;
            },

            accuracyExternalRequestBody() {
                const body = this.externalRequestBody();
                const extraBody = this.parseAccuracyExtraBody();
                if (Object.keys(extraBody).length > 0) body.extra_body = extraBody;
                const maxTokens = this.parseAccuracyMaxTokens(this.accExternalMaxTokens);
                if (maxTokens !== null) body.max_tokens_override = maxTokens;
                return body;
            },

            // Benchmark functions
            async startBenchmark() {
                if (this.benchExternalEnabled) {
                    if (!this.externalConfigValid()) {
                        this.benchError = window.t('js.error.external_endpoint_required');
                        return;
                    }
                } else if (!this.benchModelId) {
                    return;
                }

                // Collect selected prompt lengths
                const promptLengths = Object.entries(this.benchPromptLengths)
                    .filter(([_, v]) => v)
                    .map(([k, _]) => parseInt(k));

                if (promptLengths.length === 0) {
                    this.benchError = window.t('js.error.select_prompt_length');
                    return;
                }

                // Collect selected batch sizes
                const batchSizes = Object.entries(this.benchBatchSizes)
                    .filter(([_, v]) => v)
                    .map(([k, _]) => parseInt(k));

                // Load device info if not loaded yet
                if (!this.benchDeviceInfo) {
                    this.loadBenchDeviceInfo();
                }

                const body = JSON.stringify({
                    model_id: this.benchExternalEnabled ? this.externalModel.trim() : this.benchModelId,
                    context_profile: this.benchContextProfile,
                    align_prompt_to_ane: this.benchAlignPromptToAne,
                    prompt_lengths: promptLengths,
                    generation_length: 128,
                    batch_sizes: batchSizes,
                    force_lm_engine: this.benchExternalEnabled ? false : this.benchForceLmEngine,
                    external: this.benchExternalEnabled ? this.externalRequestBody() : null,
                });

                if (this.benchRunning) {
                    const res = await this._apiJson('/admin/api/bench/start', {
                        method: 'POST', body, errorField: 'benchError', fallbackErrorKey: 'js.error.start_benchmark_failed',
                    });
                    if (!res.ok) return;
                    if (res.data.status === 'queued') {
                        this.benchQueue = res.data.queue || [];
                    } else {
                        // Nothing was running any more, so the server started this one.
                        this.benchOtherActive = {
                            bench_id: res.data.bench_id,
                            model_id: this.benchExternalEnabled ? this.externalModel.trim() : this.benchModelId,
                            context_profile: this.benchContextProfile,
                            force_lm_engine: this.benchExternalEnabled ? false : this.benchForceLmEngine,
                            external: this.benchExternalEnabled,
                        };
                        this.acceptOtherBench(true);
                    }
                    return;
                }

                this._benchArchive();
                // Reset state
                this.benchRunning = true;
                this.benchProgress = null;
                this.benchSingleResults = [];
                this.benchBatchResults = [];
                this.benchError = '';
                this.benchBenchId = null;
                this.benchCancelling = false;
                this.benchCancelPending = false;
                this.benchUploadResults = [];
                this.benchUploadDone = null;
                this.benchUploading = false;
                this.benchUploadSkipped = null;
                this.benchUploadFlags = [];
                this.benchDrafter = null;
                this.benchUnattached = [];
                this.benchRunExternal = this.benchExternalEnabled
                    ? { base_url: this.externalBaseUrl.trim(), model: this.externalModel.trim() }
                    : null;
                this.benchRun = {
                    model_id: this.benchModelId,
                    force_lm_engine: this.benchForceLmEngine,
                    context_profile: this.benchContextProfile,
                };

                const res = await this._apiJson('/admin/api/bench/start', {
                    method: 'POST', body, errorField: 'benchError', fallbackErrorKey: 'js.error.start_benchmark_failed',
                });
                if (!res.ok) {
                    this.benchRunning = false;
                    this.benchCancelling = false;
                    this.benchCancelPending = false;
                    return;
                }
                if (res.data.status === 'queued') {
                    // Another tab started a run first; attach to it.
                    this.benchRunning = false;
                    this.benchCancelling = false;
                    this.benchCancelPending = false;
                    this.benchQueue = res.data.queue || [];
                    await this.loadBenchState();
                    if (!this.benchRunning) this._benchFollowQueue();
                    return;
                }
                this.benchBenchId = res.data.bench_id;
                this.connectBenchSSE(res.data.bench_id);
                if (this.benchCancelPending) {
                    this.benchCancelPending = false;
                    await this.cancelBenchmark({ fromPending: true });
                    return;
                }
                if (typeof window.omlxAnnounce === 'function') {
                    window.omlxAnnounce(window.t('bench.progress.starting'), 'polite');
                }
            },

            _benchArchive() {
                if (!this.benchSingleResults.length && !this.benchBatchResults.length) return;
                let text;
                try {
                    text = this.benchBuildText();
                } catch (e) {
                    console.error('Failed to archive benchmark results:', e);
                    window.omlxToast?.('error', window.t('js.error.archive_bench_failed'));
                    return;
                }
                const model = this.benchRunExternal?.model || this.benchRun?.model_id || this.benchModelId;
                this.benchCompleted = [{ model_id: model, text }, ...this.benchCompleted].slice(0, 10);
            },

            async _benchFollowQueue() {
                if (this.benchFollowing) return;
                this.benchFollowing = true;
                try {
                    for (let i = 0; i < 240; i++) {
                        await new Promise(r => setTimeout(r, 500));
                        const { ok, data } = await this._apiJson('/admin/api/bench/active', { redirectOn401: false });
                        if (!ok) return;
                        this.benchQueue = data.queue || [];
                        if (data.running && data.bench_id && data.bench_id !== this.benchBenchId) {
                            this.benchOtherActive = data;
                            // Keep the form: the user may be editing the next request.
                            this.acceptOtherBench(true);
                            return;
                        }
                        if (!data.running && this.benchQueue.length === 0) return;
                    }
                } finally {
                    this.benchFollowing = false;
                }
            },

            async removeFromBenchQueue(queueId) {
                const { ok, data } = await this._apiJson(`/admin/api/bench/queue/${encodeURIComponent(queueId)}`, { method: 'DELETE', errorField: 'benchError', redirectOn401: false });
                if (ok) this.benchQueue = data.queue || [];
            },

            _connectSSE(prop, url, onEvent, onError) {
                if (this[prop]) {
                    this[prop].close();
                }
                const es = new EventSource(url);
                this[prop] = es;
                const close = () => {
                    es.close();
                    this[prop] = null;
                };
                es.onmessage = (event) => {
                    try {
                        onEvent(JSON.parse(event.data), close);
                    } catch (err) {
                        console.error('Failed to parse SSE event:', err);
                        window.omlxToast?.('warning', window.t('js.error.stream_parse_failed'), { dedupeKey: 'sse-parse' });
                    }
                };
                es.onerror = () => {
                    if (onError) onError();
                    close();
                };
                return es;
            },

            connectBenchSSE(benchId) {
                this._connectSSE(
                    'benchEventSource',
                    `/admin/api/bench/${benchId}/stream`,
                    (data, close) => {
                        if (data.type === 'progress') {
                            this.benchProgress = {
                                phase: data.phase,
                                message: data.message,
                                current: data.current,
                                total: data.total,
                            };
                        } else if (data.type === 'features') {
                            this.benchUploadFlags = data.features || [];
                            this.benchDrafter = data.drafter || null;
                            this.benchUnattached = data.unattached || [];
                        } else if (data.type === 'result') {
                            // SSE replay-on-subscribe re-delivers every event on
                            // every reconnect (incl. page refresh), so append-only
                            // arrays must dedupe. Single rows are keyed by
                            // (pp, tg); batch rows by batch_size.
                            if (data.data.test_type === 'single') {
                                const exists = this.benchSingleResults.some(
                                    r => this.benchRequestedPp(r) === this.benchRequestedPp(data.data)
                                        && r.tg === data.data.tg
                                );
                                if (!exists) {
                                    this.benchSingleResults = [...this.benchSingleResults, data.data];
                                }
                            } else if (data.data.test_type === 'batch') {
                                const exists = this.benchBatchResults.some(
                                    r => r.batch_size === data.data.batch_size
                                );
                                if (!exists) {
                                    this.benchBatchResults = [...this.benchBatchResults, data.data];
                                }
                            }
                        } else if (data.type === 'done') {
                            // Benchmark tests done, uploading starts
                            this.benchUploading = true;
                            this.benchProgress = {
                                phase: 'upload',
                                message: window.t('bench.uploading_community'),
                                current: 0,
                                total: 0,
                            };
                            this.loadModels();
                        } else if (data.type === 'upload') {
                            // Dedupe on replay: upload entries are unique by context_length.
                            const exists = this.benchUploadResults.some(
                                r => r.context_length === data.data.context_length
                            );
                            if (!exists) {
                                this.benchUploadResults = [...this.benchUploadResults, data.data];
                            }
                        } else if (data.type === 'upload_done') {
                            this.benchUploadDone = data.data;
                            this.benchUploading = false;
                            this.benchRunning = false;
                            this.benchCancelling = false;
                            this.benchCancelPending = false;
                            this.benchProgress = null;
                            close();
                            if (typeof window.omlxAnnounce === 'function') {
                                window.omlxAnnounce(window.t('bench.progress.completed'), 'polite');
                            }
                            this._benchFollowQueue();
                        } else if (data.type === 'upload_skipped') {
                            this.benchUploadSkipped = {
                                reason: data.reason || 'external_endpoint',
                                features: data.features || [],
                            };
                            this.benchUploading = false;
                            this.benchRunning = false;
                            this.benchCancelling = false;
                            this.benchCancelPending = false;
                            this.benchProgress = null;
                            close();
                            if (typeof window.omlxAnnounce === 'function') {
                                window.omlxAnnounce(window.t('bench.progress.completed'), 'polite');
                            }
                            this.loadModels();
                            this._benchFollowQueue();
                        } else if (data.type === 'error') {
                            this.benchError = data.message;
                            this.benchRunning = false;
                            this.benchCancelling = false;
                            this.benchCancelPending = false;
                            this.benchProgress = null;
                            close();
                            this.loadModels();
                            this._benchFollowQueue();
                        }
                    },
                    () => {
                        if (this.benchRunning) {
                            this.benchError = window.t('js.error.benchmark_connection_lost');
                            this.benchRunning = false;
                            this.benchCancelling = false;
                            this.benchCancelPending = false;
                            this.benchProgress = null;
                        }
                    },
                );
            },

            async _cancelBenchmarkRun({
                url,
                cancellingField,
                errorField,
                fallbackErrorKey = 'js.error.cancel_benchmark_failed',
                onSuccess = null,
                clearCancellingOnSuccess = false,
            }) {
                this[cancellingField] = true;
                this[errorField] = '';
                const res = await this._apiJson(url, {
                    method: 'POST',
                    errorField,
                    fallbackErrorKey,
                    formatError: true,
                    alertError: true,
                    redirectOn401: false,
                });
                if (!res.ok) {
                    this[cancellingField] = false;
                    return false;
                }
                if (typeof onSuccess === 'function') {
                    onSuccess(res);
                }
                if (clearCancellingOnSuccess) {
                    this[cancellingField] = false;
                }
                return true;
            },

            async cancelBenchmark({ fromPending = false } = {}) {
                if (this.benchCancelling && !fromPending) return;
                if (!this.benchBenchId) {
                    if (this.benchRunning) {
                        this.benchCancelPending = true;
                        this.benchCancelling = true;
                    }
                    return;
                }
                const ok = await this._cancelBenchmarkRun({
                    url: `/admin/api/bench/${this.benchBenchId}/cancel`,
                    cancellingField: 'benchCancelling',
                    errorField: 'benchError',
                    onSuccess: () => {
                        this.benchQueue = [];
                    },
                });
                if (ok && typeof window.omlxAnnounce === 'function') {
                    window.omlxAnnounce(window.t('bench.progress.cancelled'), 'polite');
                }
                // SSE handler will update state when error/done event arrives
            },

            // Context benchmark functions
            async startContextBenchmark() {
                if (!this.ctxBenchModelId || this.ctxBenchRunning) return;
                this.ctxBenchRunning = true;
                this.ctxBenchProgress = null;
                this.ctxBenchResult = null;
                this.ctxBenchError = '';
                this.ctxBenchBenchId = null;
                this.ctxBenchCancelling = false;
                this.ctxBenchCancelPending = false;
                const res = await this._apiJson('/admin/api/bench/context/start', {
                    method: 'POST',
                    body: { model_id: this.ctxBenchModelId, target_tokens: this.ctxBenchTarget },
                    errorField: 'ctxBenchError',
                    fallbackErrorKey: 'js.error.start_context_bench_failed',
                });
                if (!res.ok) {
                    this.ctxBenchRunning = false;
                    this.ctxBenchCancelling = false;
                    this.ctxBenchCancelPending = false;
                    return;
                }
                this.ctxBenchBenchId = res.data.bench_id;
                this.connectContextBenchSSE(res.data.bench_id);
                if (this.ctxBenchCancelPending) {
                    this.ctxBenchCancelPending = false;
                    await this.cancelContextBenchmark({ fromPending: true });
                    return;
                }
                if (typeof window.omlxAnnounce === 'function') {
                    window.omlxAnnounce(window.t('ctx_bench.progress.starting'), 'polite');
                }
            },

            connectContextBenchSSE(benchId) {
                this._connectSSE(
                    'ctxBenchEventSource',
                    `/admin/api/bench/context/${benchId}/stream`,
                    (data, close) => {
                        if (data.type === 'progress') {
                            this.ctxBenchProgress = {
                                phase: data.phase,
                                progress: data.progress,
                                message: data.message,
                            };
                        } else if (data.type === 'result') {
                            this.ctxBenchResult = data.data;
                        } else if (data.type === 'done') {
                            this.ctxBenchRunning = false;
                            this.ctxBenchCancelling = false;
                            this.ctxBenchCancelPending = false;
                            this.ctxBenchProgress = null;
                            close();
                            if (typeof window.omlxAnnounce === 'function') {
                                window.omlxAnnounce(window.t('ctx_bench.progress.completed'), 'polite');
                            }
                            // The applied setting changed the model row.
                            this.loadModels();
                        } else if (data.type === 'error') {
                            this.ctxBenchError = data.message;
                            this.ctxBenchRunning = false;
                            this.ctxBenchCancelling = false;
                            this.ctxBenchCancelPending = false;
                            this.ctxBenchProgress = null;
                            close();
                            this.loadModels();
                        }
                    },
                    () => {
                        if (this.ctxBenchRunning) {
                            this.ctxBenchError = window.t('js.error.benchmark_connection_lost');
                            this.ctxBenchRunning = false;
                            this.ctxBenchCancelling = false;
                            this.ctxBenchCancelPending = false;
                            this.ctxBenchProgress = null;
                        }
                    },
                );
            },

            async cancelContextBenchmark({ fromPending = false } = {}) {
                if (this.ctxBenchCancelling && !fromPending) return;
                if (!this.ctxBenchBenchId) {
                    if (this.ctxBenchRunning) {
                        this.ctxBenchCancelPending = true;
                        this.ctxBenchCancelling = true;
                    }
                    return;
                }
                const ok = await this._cancelBenchmarkRun({
                    url: `/admin/api/bench/context/${this.ctxBenchBenchId}/cancel`,
                    cancellingField: 'ctxBenchCancelling',
                    errorField: 'ctxBenchError',
                });
                if (ok && typeof window.omlxAnnounce === 'function') {
                    window.omlxAnnounce(window.t('ctx_bench.progress.cancelled'), 'polite');
                }
                // SSE handler will update state when the error event arrives
            },

            async loadCtxBenchState() {
                // Attach to an in-flight context bench (page refresh, other tab).
                const { ok, data } = await this._apiJson('/admin/api/bench/context/active', { redirectOn401: false });
                if (!ok || !data.running || !data.bench_id) return;
                if (this.ctxBenchBenchId === data.bench_id && this.ctxBenchEventSource) return;
                this.ctxBenchBenchId = data.bench_id;
                this.ctxBenchModelId = data.model_id;
                if (data.target_tokens) this.ctxBenchTarget = data.target_tokens;
                this.ctxBenchRunning = true;
                this.ctxBenchCancelling = false;
                this.ctxBenchCancelPending = false;
                this.ctxBenchResult = null;
                this.ctxBenchError = '';
                this.connectContextBenchSSE(data.bench_id);
            },

            ctxBenchCappedByLabel() {
                const capped = this.ctxBenchResult?.capped_by;
                if (capped === 'target') return window.t('ctx_bench.capped.target');
                if (capped === 'native') return window.t('ctx_bench.capped.native');
                return window.t('ctx_bench.capped.memory');
            },

            // A model's GPU power limit; benchmarks always run without it.
            benchGpuPowerLimit(modelId) {
                const m = this.models.find(m => m.id === modelId);
                return m?.settings?.gpu_power_limit_w || 0;
            },

            // Native context length of the selected bench model (0 = unknown).
            ctxBenchNativeLimit() {
                const m = this.models.find(m => m.id === this.ctxBenchModelId);
                return (m && m.model_context_length) || 0;
            },

            // Target presets the selected model can actually reach. Unknown
            // native -> full list; native below the smallest preset -> keep
            // the smallest (the server caps the search at native anyway).
            ctxBenchTargetOptions() {
                const all = [16384, 32768, 65536, 131072, 262144, 524288];
                const native = this.ctxBenchNativeLimit();
                if (!native) return all;
                const filtered = all.filter(t => t <= native);
                return filtered.length ? filtered : [all[0]];
            },

            // Keep the selected target inside the model's reachable presets.
            ctxBenchClampTarget() {
                const options = this.ctxBenchTargetOptions();
                if (!options.includes(this.ctxBenchTarget)) {
                    this.ctxBenchTarget = options[options.length - 1];
                }
            },

            // Narrow-patch save of the global Prefill Priority setting from
            // the bench tab (mirrors the Settings row; applied live server-side).
            async saveCtxBenchPriority(value) {
                if (this.ctxBenchRunning) return;
                const prev = this.globalSettings.scheduler.prefill_priority;
                if (prev === value) return;
                this.globalSettings.scheduler.prefill_priority = value;
                const { ok } = await this._postGlobalSetting({ prefill_priority: value });
                if (!ok) {
                    this.globalSettings.scheduler.prefill_priority = prev;
                    this.ctxBenchError = window.t('js.error.save_prefill_priority_failed');
                }
            },

            benchGetSpeedup(batchResult) {
                const baseline = this.benchFindSingle(1024);
                if (!baseline || !baseline.gen_tps || baseline.gen_tps <= 0) return null;
                if (batchResult.tg_tps === null || batchResult.tg_tps === undefined) return null;
                return batchResult.tg_tps / baseline.gen_tps;
            },

            benchRequestedPp(result) {
                return result?.requested_pp ?? result?.pp;
            },

            benchFindSingle(requestedPp) {
                return this.benchSingleResults.find(
                    r => this.benchRequestedPp(r) === requestedPp
                );
            },

            benchSingleTestLabel(result) {
                const requested = this.benchRequestedPp(result);
                const actual = result?.pp;
                if (requested !== actual) {
                    return window.t('bench.results.test.requested')
                        .replace('{actual}', actual)
                        .replace('{requested}', requested)
                        .replace('{tg}', result.tg);
                }
                return window.t('bench.results.test.plain')
                    .replace('{actual}', actual)
                    .replace('{tg}', result.tg);
            },

            benchBatchPromptSummary() {
                const result = this.benchBatchResults[0];
                if (!result || result.requested_pp === undefined) {
                    return window.t('bench.results.batch.subtitle');
                }
                const requested = result.requested_pp;
                const minimum = result.prompt_tokens_min ?? result.pp;
                const maximum = result.prompt_tokens_max ?? result.pp;
                const actual = minimum === maximum
                    ? window.t('bench.results.batch.actual_pp').replace('{pp}', minimum)
                    : window.t('bench.results.batch.actual_pp_range')
                        .replace('{min}', minimum)
                        .replace('{max}', maximum);
                return window.t('bench.results.batch.requested_summary')
                    .replace('{requested}', requested)
                    .replace('{actual}', actual)
                    .replace('{tg}', result.tg);
            },

            // Unmeasured metrics (tpot_ms/gen_tps/tg_tps, plus ttft/pp when
            // no content delta was ever observed) come through as null
            // rather than a misleading 0.0 — render them as N/A.
            benchFmtNum(value, decimals, suffix = '') {
                if (value === null || value === undefined) return 'N/A';
                return value.toFixed(decimals) + suffix;
            },

            // Per-request pp TPS, null when the aggregate itself is unmeasured.
            benchPpPerReq(batchResult) {
                const pp = batchResult.pp_tps;
                if (pp === null || pp === undefined) return null;
                return pp / batchResult.batch_size;
            },

            benchFormatMemory(bytes) {
                if (!bytes || bytes === 0) return '-';
                const gb = bytes / (1024 * 1024 * 1024);
                if (gb >= 1) return gb.toFixed(2) + ' GB';
                const mb = bytes / (1024 * 1024);
                return mb.toFixed(0) + ' MB';
            },

            benchBuildText() {
                const run = this.benchRun || {
                    model_id: this.benchModelId,
                    force_lm_engine: this.benchForceLmEngine,
                    context_profile: this.benchContextProfile,
                };
                const pad = (s, w) => s.toString().padStart(w);
                const rpad = (s, w) => s.toString().padEnd(w);
                let lines = [];

                lines.push(
                    window.t('bench.results.text_export.title')
                        .replace('{tagline}', window.t('app.tagline'))
                );
                lines.push('https://github.com/arnavprabhu/GoMLX');
                if (this.benchRunExternal) {
                    lines.push(
                        window.t('bench.results.text_export.benchmark_model_endpoint')
                            .replace('{model}', () => this.benchRunExternal.model)
                            .replace('{url}', () => this.benchRunExternal.base_url)
                    );
                    lines.push(window.t('bench.results.text_export.engine_external'));
                } else {
                    lines.push(
                        window.t('bench.results.text_export.benchmark_model')
                            .replace('{model}', () => run.model_id)
                    );
                    lines.push(run.force_lm_engine
                        ? window.t('bench.results.text_export.engine_force_lm')
                        : window.t('bench.results.text_export.engine_auto'));
                }
                lines.push(
                    window.t('bench.results.text_export.context')
                        .replace('{context}', this.benchContextLabel(run.context_profile))
                );
                lines.push('='.repeat(80));

                // Single Request Results
                if (this.benchSingleResults.length > 0) {
                    lines.push('');
                    lines.push(window.t('bench.results.single.section_label'));
                    lines.push('-'.repeat(80));
                    const hdr = [rpad(window.t('bench.results.single.test'), 32), pad('TTFT(ms)', 10), pad('TPOT(ms)', 10), pad('PP TPS', 12), pad('TG TPS', 12), pad('E2E(s)', 10), pad(window.t('bench.results.single.throughput'), 12), pad(window.t('bench.results.single.peak_mem'), 10)];
                    lines.push(hdr.join('  '));
                    for (const r of this.benchSingleResults) {
                        const row = [
                            rpad(this.benchSingleTestLabel(r), 32),
                            pad(this.benchFmtNum(r.ttft_ms, 1), 10),
                            pad(this.benchFmtNum(r.tpot_ms, 2), 10),
                            pad(this.benchFmtNum(r.processing_tps, 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(r.gen_tps, 1, ' tok/s'), 12),
                            pad(r.e2e_latency_s.toFixed(3), 10),
                            pad(r.total_throughput.toFixed(1) + ' tok/s', 12),
                            pad(this.benchFormatMemory(r.peak_memory_bytes), 10),
                        ];
                        lines.push(row.join('  '));
                    }
                }

                // Helper for batch table text
                const buildBatchText = (title, subtitle, results) => {
                    if (results.length === 0) return;
                    const baseline = this.benchFindSingle(1024);
                    lines.push('');
                    lines.push(`${title}`);
                    lines.push(subtitle);
                    lines.push('-'.repeat(80));
                    const hdr = [rpad(window.t('bench.results.text_export.batch'), 8), pad('TG TPS', 12), pad(window.t('bench.results.batch.speedup'), 8), pad('PP TPS', 12), pad('PP TPS/req', 12), pad('TTFT(ms)', 10), pad('E2E(s)', 10)];
                    lines.push(hdr.join('  '));
                    if (baseline) {
                        const row = [
                            rpad('1x', 8),
                            pad(this.benchFmtNum(baseline.gen_tps, 1, ' tok/s'), 12),
                            pad('1.00x', 8),
                            pad(this.benchFmtNum(baseline.processing_tps, 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(baseline.processing_tps, 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(baseline.ttft_ms, 1), 10),
                            pad(baseline.e2e_latency_s.toFixed(3), 10),
                        ];
                        lines.push(row.join('  '));
                    }
                    for (const r of results) {
                        const speedup = this.benchGetSpeedup(r);
                        const row = [
                            rpad(r.batch_size + 'x', 8),
                            pad(this.benchFmtNum(r.tg_tps, 1, ' tok/s'), 12),
                            pad(speedup !== null ? speedup.toFixed(2) + 'x' : window.t('bench.results.text_export.not_available'), 8),
                            pad(this.benchFmtNum(r.pp_tps, 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(this.benchPpPerReq(r), 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(r.avg_ttft_ms, 1), 10),
                            pad(r.e2e_latency_s.toFixed(3), 10),
                        ];
                        lines.push(row.join('  '));
                    }
                };

                buildBatchText(
                    window.t('bench.results.batch.title'),
                    this.benchBatchPromptSummary(),
                    this.benchBatchResults
                );

                return lines.join('\n');
            },

            benchCopyText(text = this.benchBuildText(), key = true) {
                return window.omlxCommon.copyText(text, {
                    announceKey: 'bench.results.text_export.copied',
                }).then(() => {
                    this.benchCopied = key;
                    setTimeout(() => { this.benchCopied = false; }, 2000);
                });
            },

            async loadBenchDeviceInfo() {
                const { ok, data } = await this._apiJson('/admin/api/device-info', { redirectOn401: false });
                if (ok) this.benchDeviceInfo = data;
            },

            async loadBenchState() {
                const { ok, data } = await this._apiJson('/admin/api/bench/active', { redirectOn401: false });
                if (!ok) return;
                this.benchQueue = data.queue || [];

                if (!data.running || !data.bench_id) {
                    this.benchOtherActive = null;
                    return;
                }
                if (this.benchBenchId === data.bench_id && this.benchEventSource) return;

                const hasStaleResults = !this.benchRunning
                    && this.benchBenchId
                    && this.benchBenchId !== data.bench_id
                    && (this.benchSingleResults.length > 0 || this.benchBatchResults.length > 0);
                if (hasStaleResults) {
                    this.benchOtherActive = {
                        bench_id: data.bench_id,
                        model_id: data.model_id,
                        context_profile: data.context_profile || 'code_python',
                        force_lm_engine: !!data.force_lm_engine,
                        external: !!data.external,
                    };
                    return;
                }

                this.benchBenchId = data.bench_id;
                this._restoreBenchRunSource(data);
                this.benchRunning = true;
                this.benchCancelling = false;
                this.benchCancelPending = false;
                this.benchOtherActive = null;
                this.connectBenchSSE(data.bench_id);
            },

            // Restore the config UI from an active run discovered via
            // /api/bench/active. External model ids aren't in the local
            // dropdown, so the external flag drives which controls light up.
            _restoreBenchRunSource(data, keepForm = false) {
                const profile = data.context_profile || 'code_python';
                this.benchRun = {
                    model_id: data.model_id,
                    force_lm_engine: !!data.force_lm_engine,
                    context_profile: profile,
                };
                this.benchRunExternal = data.external
                    ? {
                        // base_url is intentionally not exposed by the API;
                        // fall back to this browser's stored setting.
                        base_url: this.externalBaseUrl.trim(),
                        model: data.model_id,
                    }
                    : null;
                if (keepForm) return;
                this.benchContextProfile = profile;
                if (data.external) {
                    this.benchExternalEnabled = true;
                } else {
                    this.benchModelId = data.model_id;
                    this.benchForceLmEngine = !!data.force_lm_engine;
                    this.benchExternalEnabled = false;
                }
            },

            benchContextLabel(profile) {
                const keys = {
                    code_python: 'bench.config.context.code_python',
                    code_mixed: 'bench.config.context.code_mixed',
                    novel_ko: 'bench.config.context.novel_ko',
                    novel_en: 'bench.config.context.novel_en',
                    novel_ja: 'bench.config.context.novel_ja',
                };
                return window.t(keys[profile] || keys.code_python);
            },

            benchUploadSkippedLabel(reason) {
                const keys = {
                    external_endpoint: 'bench.upload_skipped.reason_external',
                    splash: 'bench.upload_skipped.reason_splash',
                    ane_aligned_prompt: 'bench.upload_skipped.reason_ane_aligned_prompt',
                    custom_generation_length: 'bench.upload_skipped.reason_custom_generation_length',
                    lora_adapter: 'bench.upload_skipped.reason_lora_adapter',
                };
                return window.t(keys[reason] || 'bench.upload_skipped.reason_default');
            },

            // User clicked "View live" on the banner — clear the stale
            // result display, attach to the active run. The replay-on-
            // subscribe stream re-delivers every event so the new bench
            // populates its table from the start.
            acceptOtherBench(keepForm = false) {
                if (!this.benchOtherActive) return;
                const other = this.benchOtherActive;
                this.benchOtherActive = null;
                this._benchArchive();
                this.benchBenchId = other.bench_id;
                this._restoreBenchRunSource(other, keepForm);
                this.benchRunning = true;
                this.benchCancelling = false;
                this.benchCancelPending = false;
                this.benchSingleResults = [];
                this.benchBatchResults = [];
                this.benchUploadResults = [];
                this.benchUploadDone = null;
                this.benchUploadSkipped = null;
                this.benchUploadFlags = [];
                this.benchDrafter = null;
                this.benchUnattached = [];
                this.benchProgress = null;
                this.benchError = '';
                this.connectBenchSSE(other.bench_id);
            },

            dismissOtherBench() {
                // Hide for now; the banner reappears next loadBenchState if
                // the run is still active. Use case: user wants to keep
                // reviewing their previous result for a moment.
                this.benchOtherActive = null;
                window.omlxRestoreFocus?.(['#bench-model-select', '#main-content'], {
                    nextTick: typeof this.$nextTick === 'function' ? fn => this.$nextTick(fn) : undefined,
                });
            },

            // Bench sub-tab
            setBenchTab(tab) {
                if (!DASHBOARD_BENCH_TABS.has(tab)) return;
                this.benchTab = tab;
                this.mainTab = 'bench';
                this.syncTabStateToUrl();
                if (tab === 'throughput') {
                    this.loadBenchDeviceInfo();
                    this.loadBenchState();
                }
                if (tab === 'context') {
                    this.loadCtxBenchState();
                    // The priority segment mirrors the global setting —
                    // refresh in case it changed on the Settings tab or in
                    // another window.
                    this.loadGlobalSettings();
                }
            },

            // Accuracy benchmark functions

            async loadAccState() {
                const { ok, data } = await this._apiJson('/admin/api/bench/accuracy/results', { redirectOn401: false });
                if (ok) {
                    this.accAllResults = (data.results || []).map(r => ({ ...r, _showCategories: false }));
                    this.accRunning = data.running || false;
                    this.accCurrentModel = data.current_model || '';
                    if (data.current_bench_id && data.running) {
                        this.accCurrentBenchId = data.current_bench_id;
                        this.connectAccSSE(data.current_bench_id);
                    }
                }
                await this.loadAccQueueStatus();
            },

            async loadAccQueueStatus() {
                const { ok, data } = await this._apiJson('/admin/api/bench/accuracy/queue/status', { redirectOn401: false });
                if (!ok) return;
                this.accQueue = data.queue || [];
                this.accRunning = data.running || false;
                this.accCurrentModel = data.current_model || '';
                if (data.current_bench_id) this.accCurrentBenchId = data.current_bench_id;
                if (data.last_progress && data.running) this.accProgress = data.last_progress;
            },

            // The selection a preset stands for, over the whole catalogue.
            // Benchmarks the preset does not name keep their sample size.
            accPresetSelection(preset) {
                const wanted = preset === 'full'
                    ? Object.fromEntries(this.accBenchmarkGroups.flatMap(
                        group => group.benchmarks.map(b => [b.key, 0])))
                    : (ACC_PRESETS[preset] || ACC_PRESETS.standard);
                const benchmarks = {};
                const sampleSizes = {};
                for (const group of this.accBenchmarkGroups) {
                    for (const b of group.benchmarks) {
                        benchmarks[b.key] = b.key in wanted;
                        sampleSizes[b.key] = b.key in wanted
                            ? wanted[b.key]
                            : (this.accSampleSizes[b.key] ?? b.sizes[0]);
                    }
                }
                return { benchmarks, sampleSizes };
            },

            applyAccPreset(preset) {
                const { benchmarks, sampleSizes } = this.accPresetSelection(preset);
                this.accBenchmarks = benchmarks;
                this.accSampleSizes = sampleSizes;
                this.accError = '';
            },

            // The preset the current selection matches, or 'custom'.
            get accActivePreset() {
                for (const name of ACC_PRESET_NAMES) {
                    const { benchmarks, sampleSizes } = this.accPresetSelection(name);
                    const matches = Object.keys(benchmarks).every(key => (
                        !!this.accBenchmarks[key] === benchmarks[key]
                        && Number(this.accSampleSizes[key]) === Number(sampleSizes[key])
                    ));
                    if (matches) return name;
                }
                return 'custom';
            },

            accGroupSelected(group) {
                return group.benchmarks.filter(b => this.accBenchmarks[b.key]);
            },

            accGroupSamples(group) {
                return this.accGroupSelected(group).reduce(
                    (total, b) => total + (Number(this.accSampleSizes[b.key]) || b.fullSize), 0
                );
            },

            applyGroupFull(group) {
                const benchmarks = { ...this.accBenchmarks };
                const sampleSizes = { ...this.accSampleSizes };
                for (const b of group.benchmarks) {
                    benchmarks[b.key] = true;
                    sampleSizes[b.key] = 0;
                }
                this.accBenchmarks = benchmarks;
                this.accSampleSizes = sampleSizes;
                this.accError = '';
            },

            // Local runs unload the resident models, so they ask first. External
            // endpoints and additions to a running accuracy queue do not.
            requestBenchConfirm(kind) {
                if (kind === 'throughput' && (this.benchExternalEnabled || this.benchRunning)) return this.startBenchmark();
                if (kind === 'accuracy' && (this.accExternalEnabled || this.accRunning)) return this.addToAccQueue();
                this.benchConfirm = kind;
            },

            confirmBenchRun() {
                const kind = this.benchConfirm;
                this.benchConfirm = null;
                if (kind === 'throughput') this.startBenchmark();
                else if (kind === 'accuracy') this.addToAccQueue();
                else if (kind === 'context') this.startContextBenchmark();
            },

            async addToAccQueue() {
                let externalRequest = null;
                let maxTokensOverride = null;
                if (this.accExternalEnabled) {
                    if (!this.externalConfigValid()) {
                        this.accError = window.t('js.error.external_endpoint_required');
                        return;
                    }
                    try {
                        externalRequest = this.accuracyExternalRequestBody();
                    } catch (err) {
                        this.accError = err.message;
                        return;
                    }
                } else if (!this.accModelId) {
                    return;
                } else {
                    try {
                        maxTokensOverride = this.parseAccuracyMaxTokens(this.accMaxTokens);
                    } catch (err) {
                        this.accAdvancedOptionsOpen = true;
                        this.accError = err.message;
                        return;
                    }
                }
                const selected = Object.entries(this.accBenchmarks)
                    .filter(([_, v]) => v)
                    .map(([k]) => k);
                if (selected.length === 0) return;

                this.accError = '';

                const res = await this._apiJson('/admin/api/bench/accuracy/queue/add', {
                    method: 'POST',
                    body: {
                        model_id: this.accExternalEnabled ? this.externalModel.trim() : this.accModelId,
                        benchmarks: Object.fromEntries(
                            selected.map(k => [k, this.accSampleSizes[k]])
                        ),
                        batch_size: this.accBatchSize,
                        enable_thinking: this.accExternalEnabled ? false : this.accEnableThinking,
                        sampling_profile: this.accSamplingProfile,
                        max_tokens_override: maxTokensOverride,
                        external: externalRequest,
                    },
                    fallbackErrorKey: 'js.error.add_to_queue_failed',
                });
                if (res.redirected) return;
                if (!res.ok) {
                    this.accError = res.error ? (res.error.message || String(res.error)) : res.errorMessage;
                    return;
                }
                const data = res.data;
                this.accQueue = data.queue || [];
                this.accRunning = data.running || false;
                this.accCancelling = false;
                this.accCurrentModel = data.current_model || '';
                if (data.last_progress) this.accProgress = data.last_progress;

                // Connect SSE to current run
                if (data.current_bench_id) {
                    this.accCurrentBenchId = data.current_bench_id;
                    if (typeof window.omlxAnnounce === 'function') {
                        window.omlxAnnounce(window.t('acc_bench.progress.starting'), 'polite');
                    }
                    this.connectAccSSE(data.current_bench_id);
                }
            },

            async removeFromAccQueue(idx) {
                const res = await this._apiJson(`/admin/api/bench/accuracy/queue/${idx}`, {
                    method: 'DELETE',
                    fallbackErrorKey: 'js.error.remove_queue_failed',
                    alertError: true,
                });
                if (!res.ok) {
                    if (res.error) console.error('Failed to remove from queue:', res.error);
                    return;
                }
                await this.loadAccQueueStatus();
            },

            connectAccSSE(benchId) {
                this._stopAccPolling();
                this._connectSSE(
                    'accEventSource',
                    `/admin/api/bench/accuracy/${benchId}/stream`,
                    (data, close) => {
                        switch (data.type) {
                            case 'progress':
                                this.accProgress = data;
                                this.accCurrentModel = data.model_id || this.accCurrentModel;
                                break;
                            case 'result':
                                // Dedupe on replay: accuracy results are unique by
                                // (model_id, benchmark).
                                {
                                    const exists = this.accAllResults.some(
                                        r => r.model_id === data.data.model_id
                                          && r.benchmark === data.data.benchmark
                                    );
                                    if (!exists) {
                                        data.data._showCategories = false;
                                        this.accAllResults.push(data.data);
                                    }
                                }
                                break;
                            case 'upload':
                                // Community upload outcome for one suite. Idempotent
                                // on replay: keyed to the same (model_id, benchmark)
                                // as its result card. Array reassign for reactivity.
                                {
                                    const idx = this.accAllResults.findIndex(
                                        r => r.model_id === data.data.model_id
                                          && r.benchmark === data.data.benchmark
                                    );
                                    if (idx >= 0) {
                                        const updated = { ...this.accAllResults[idx], upload: data.data };
                                        this.accAllResults.splice(idx, 1, updated);
                                        this.accAllResults = [...this.accAllResults];
                                    }
                                }
                                break;
                            case 'done':
                                this.accProgress = null;
                                this.accCancelling = false;
                                close();
                                if (typeof window.omlxAnnounce === 'function') {
                                    window.omlxAnnounce(window.t('acc_bench.progress.completed'), 'polite');
                                }
                                // Check for next in queue
                                this._pollForNextRun();
                                break;
                            case 'error':
                                this.accError = data.message;
                                this.accProgress = null;
                                this.accCancelling = false;
                                close();
                                this.loadAccQueueStatus();
                                break;
                        }
                    },
                    () => this._startAccPolling(),
                );
            },

            _startAccPolling() {
                this._stopAccPolling();
                this._accPollTimer = setInterval(async () => {
                    await this.loadAccQueueStatus();
                    // Load latest results too
                    const { ok, data } = await this._apiJson('/admin/api/bench/accuracy/results', { redirectOn401: false });
                    if (ok) this.accAllResults = (data.results || []).map(r => ({ ...r, _showCategories: false }));
                    // Try to reconnect SSE if running
                    if (this.accRunning && this.accCurrentBenchId && !this.accEventSource) {
                        this._stopAccPolling();
                        this.connectAccSSE(this.accCurrentBenchId);
                    }
                    if (!this.accRunning) {
                        this._stopAccPolling();
                    }
                }, 3000);
            },

            _stopAccPolling() {
                if (this._accPollTimer) {
                    clearInterval(this._accPollTimer);
                    this._accPollTimer = null;
                }
            },

            _pollForNextRun() {
                // After a run completes, poll briefly for the next run to start
                let attempts = 0;
                const poll = setInterval(async () => {
                    attempts++;
                    await this.loadAccQueueStatus();
                    if (this.accCurrentBenchId && this.accRunning) {
                        clearInterval(poll);
                        this.connectAccSSE(this.accCurrentBenchId);
                    } else if (!this.accRunning || attempts > 10) {
                        clearInterval(poll);
                    }
                }, 1000);
            },

            async cancelAccuracyBenchmark() {
                if (this.accCancelling) return;
                const ok = await this._cancelBenchmarkRun({
                    url: '/admin/api/bench/accuracy/cancel',
                    cancellingField: 'accCancelling',
                    errorField: 'accError',
                    clearCancellingOnSuccess: true,
                    onSuccess: () => {
                        this._stopAccPolling();
                        this.accRunning = false;
                        this.accProgress = null;
                        this.accQueue = [];
                        this.accCurrentModel = '';
                        this.accCurrentBenchId = null;
                        if (this.accEventSource) {
                            this.accEventSource.close();
                            this.accEventSource = null;
                        }
                    },
                });
                if (ok && typeof window.omlxAnnounce === 'function') {
                    window.omlxAnnounce(window.t('acc_bench.progress.cancelled'), 'polite');
                }
            },

            async resetAccResults() {
                const { ok } = await this._apiJson('/admin/api/bench/accuracy/results/reset', { method: 'POST', redirectOn401: false });
                if (ok) this.accAllResults = [];
            },

            accLocalTruncationLine(r) {
                return window.t('acc_bench.results.text_export.local_truncation_line')
                    .replace('{truncated}', r.truncated_count)
                    .replace('{total}', r.total)
                    .replace('{truncated_correct}', r.truncated_correct_count)
                    .replace('{accuracy}', r.finished_accuracy == null
                        ? '—' : (r.finished_accuracy * 100).toFixed(1) + '%')
                    .replace('{finished}', r.finished_count);
            },

            _formatAccExternalSummary(key, r) {
                return window.t(key)
                    .replace('{valid}', r.valid_response_count)
                    .replace('{total}', r.total)
                    .replace('{rate}', (r.valid_response_rate * 100).toFixed(1))
                    .replace('{accuracy}', (r.valid_answer_accuracy * 100).toFixed(1))
                    .replace('{empty}', r.empty_content_count)
                    .replace('{truncated}', r.truncated_count)
                    .replace('{timeout}', r.timeout_count)
                    .replace('{http}', r.http_error_count)
                    .replace('{connection}', r.connection_error_count)
                    .replace('{invalid}', r.invalid_response_count)
                    .replace('{parse}', r.parse_error_count);
            },

            accBuildText() {
                if (this.accAllResults.length === 0) return '';
                const pad = (s, w) => s.toString().padStart(w);
                const rpad = (s, w) => s.toString().padEnd(w);

                // Group by model
                const models = [...new Set(this.accAllResults.map(r => r.model_id))];
                const benchmarks = [...new Set(this.accAllResults.map(r => r.benchmark))];

                // Build lookup: model -> benchmark -> accuracy
                const lookup = {};
                for (const r of this.accAllResults) {
                    if (!lookup[r.model_id]) lookup[r.model_id] = {};
                    lookup[r.model_id][r.benchmark] = r;
                }

                // Full sizes lookup
                const fullSizes = {};
                for (const grp of this.accBenchmarkGroups) {
                    for (const bl of grp.benchmarks) fullSizes[bl.key] = bl.fullSize;
                }

                // Determine column widths
                const modelWidth = Math.max(12, ...models.map(m => m.length + 2));
                const modeW = 8;
                const sampledW = 14;
                const benchWidth = Math.max(14, ...benchmarks.map(b => b.length + 2));

                let lines = [];
                lines.push(window.t('acc_bench.results.comparison_title'));
                lines.push('');

                // Header row
                let header = rpad('', benchWidth) + rpad(window.t('acc_bench.results.text_export.mode'), modeW) + rpad(window.t('acc_bench.results.text_export.sampled'), sampledW);
                for (const m of models) header += pad(m, modelWidth);
                lines.push(header);
                lines.push('-'.repeat(benchWidth + modeW + sampledW + models.length * modelWidth));

                // Data rows
                for (const b of benchmarks) {
                    // Get sample info from first available result for this benchmark
                    const sample = models.map(m => lookup[m]?.[b]).find(r => r);
                    const total = sample?.total || 0;
                    const full = fullSizes[b] || 0;
                    const isFull = total >= full;
                    const mode = isFull
                        ? window.t('acc_bench.results.text_export.full')
                        : window.t('acc_bench.results.text_export.sample');
                    const sampledStr = isFull ? String(full) : (total + '/' + full);

                    let row = rpad(b.toUpperCase(), benchWidth) + rpad(mode, modeW) + rpad(sampledStr, sampledW);
                    for (const m of models) {
                        const r = lookup[m]?.[b];
                        row += pad(r ? (r.accuracy * 100).toFixed(1) + '%' : '-', modelWidth);
                    }
                    lines.push(row);
                }

                // Detail section per model
                lines.push('');
                lines.push(window.t('acc_bench.results.text_export.detail'));
                for (const m of models) {
                    lines.push('');
                    lines.push(
                        window.t('acc_bench.results.text_export.model')
                            .replace('{model}', () => m)
                    );
                    lines.push(rpad(window.t('acc_bench.results.text_export.benchmark'), 16) + pad(window.t('acc_bench.results.text_export.accuracy'), 10) + pad(window.t('acc_bench.results.text_export.correct'), 10) + pad(window.t('acc_bench.results.text_export.total'), 8) + pad('Time(s)', 10) + pad(window.t('acc_bench.results.text_export.think'), 8) + pad('MaxTok', 9));
                    lines.push('-'.repeat(71));
                    for (const r of this.accAllResults.filter(r => r.model_id === m)) {
                        lines.push(
                            rpad(r.benchmark.toUpperCase(), 16) +
                            pad((r.accuracy * 100).toFixed(1) + '%', 10) +
                            pad(r.correct, 10) +
                            pad(r.total, 8) +
                            pad(r.time_s, 10) +
                            pad(r.thinking_used
                                ? window.t('acc_bench.results.text_export.yes')
                                : window.t('acc_bench.results.text_export.no'), 8) +
                            pad(r.external ? '-' : (r.max_tokens || '-'), 9)
                        );
                        if (r.external) {
                            lines.push(this._formatAccExternalSummary('acc_bench.results.text_export.external_detail', r));
                        } else if (r.truncated_count > 0) {
                            lines.push('  ' + this.accLocalTruncationLine(r));
                        }
                    }
                }

                return lines.join('\n');
            },

            accCopyText() {
                const text = this.accBuildText();
                return window.omlxCommon.copyText(text, {
                    announceKey: 'bench.results.text_export.copied',
                    fallback: () => {
                        const ta = document.getElementById('accTextarea');
                        if (!ta) return false;
                        ta.select();
                        document.execCommand('copy');
                        return true;
                    },
                }).then((copied) => {
                    if (!copied) return;
                    this.accCopied = true;
                    setTimeout(() => { this.accCopied = false; }, 2000);
                });
            },

            accDownloadResult(r, format) {
                const filename = `${r.model_id}_${r.benchmark}.${format}`;
                let content, mime;
                const qr = r.question_results || [];

                if (format === 'json') {
                    const exportData = {
                        model_id: r.model_id,
                        benchmark: r.benchmark,
                        accuracy: r.accuracy,
                        correct: r.correct,
                        total: r.total,
                        time_s: r.time_s,
                        thinking_used: r.thinking_used || false,
                        max_tokens: r.max_tokens,
                        category_scores: r.category_scores || null,
                        questions: qr,
                    };
                    if (r.external) {
                        Object.assign(exportData, {
                            valid_response_count: r.valid_response_count,
                            empty_content_count: r.empty_content_count,
                            truncated_count: r.truncated_count,
                            timeout_count: r.timeout_count,
                            http_error_count: r.http_error_count,
                            connection_error_count: r.connection_error_count,
                            invalid_response_count: r.invalid_response_count,
                            parse_error_count: r.parse_error_count,
                            wrong_count: r.wrong_count,
                            valid_response_rate: r.valid_response_rate,
                            valid_answer_accuracy: r.valid_answer_accuracy,
                            reliability_warning: r.reliability_warning,
                        });
                    } else if (r.truncated_count !== undefined) {
                        Object.assign(exportData, {
                            truncated_count: r.truncated_count,
                            truncated_correct_count: r.truncated_correct_count,
                            finished_count: r.finished_count,
                            finished_accuracy: r.finished_accuracy,
                        });
                    }
                    content = JSON.stringify(exportData, null, 2);
                    mime = 'application/json';
                } else if (format === 'csv') {
                    const esc = s => '"' + (s || '').replace(/"/g, '""') + '"';
                    const lines = [r.external
                        ? 'id,category,status,correct,expected,predicted,finish_reason,reasoning_fields,prompt_tokens,completion_tokens,error_message,question,raw_response,time_s'
                        : 'id,category,correct,expected,predicted,question,raw_response,time_s,finish_reason,completion_tokens'];
                    for (const q of qr) {
                        if (r.external) {
                            lines.push([
                                q.id, esc(q.category || ''), esc(q.status || ''), q.correct,
                                esc(q.expected), esc(q.predicted), esc(q.finish_reason || ''),
                                esc((q.reasoning_fields_nonempty || []).join('|')),
                                q.prompt_tokens || 0, q.completion_tokens || 0,
                                esc(q.error_message || ''), esc(q.question),
                                esc(q.raw_response), q.time_s,
                            ].join(','));
                        } else {
                            lines.push([q.id, esc(q.category || ''), q.correct, esc(q.expected), esc(q.predicted), esc(q.question), esc(q.raw_response), q.time_s, esc(q.finish_reason || ''), q.completion_tokens ?? ''].join(','));
                        }
                    }
                    content = lines.join('\n');
                    mime = 'text/csv';
                } else {
                    const lines = [
                        window.t('acc_bench.results.text_export.model')
                            .replace('{model}', () => r.model_id),
                        window.t('acc_bench.results.text_export.benchmark_line')
                            .replace('{benchmark}', () => r.benchmark.toUpperCase()),
                        window.t('acc_bench.results.text_export.accuracy_line')
                            .replace('{accuracy}', (r.accuracy * 100).toFixed(1))
                            .replace('{correct}', r.correct)
                            .replace('{total}', r.total),
                        window.t('acc_bench.results.text_export.time_line')
                            .replace('{seconds}', r.time_s),
                        '',
                    ];
                    if (r.external) {
                        lines.splice(4, 0,
                            window.t('acc_bench.results.text_export.valid_responses_line')
                                .replace('{valid}', r.valid_response_count)
                                .replace('{total}', r.total)
                                .replace('{rate}', (r.valid_response_rate * 100).toFixed(1)),
                            window.t('acc_bench.results.text_export.valid_answer_accuracy_line')
                                .replace('{accuracy}', (r.valid_answer_accuracy * 100).toFixed(1)),
                            this._formatAccExternalSummary('acc_bench.results.text_export.external_summary', r)
                        );
                    } else if (r.truncated_count > 0) {
                        lines.splice(4, 0, this.accLocalTruncationLine(r));
                    }
                    for (const q of qr) {
                        const label = r.external ? (q.status || 'invalid_response').toUpperCase() : (q.correct ? 'CORRECT' : 'WRONG');
                        lines.push(
                            window.t('acc_bench.results.text_export.question_header')
                                .replace('{id}', q.id)
                                .replace('{label}', () => label)
                        );
                        if (q.category) {
                            lines.push(
                                window.t('acc_bench.results.text_export.category_line')
                                    .replace('{category}', () => q.category)
                            );
                        }
                        if (q.finish_reason && (r.external || q.finish_reason !== 'stop')) {
                            lines.push(
                                window.t('acc_bench.results.text_export.finish_reason_line')
                                    .replace('{reason}', () => q.finish_reason)
                            );
                        }
                        if (r.external && (q.reasoning_fields_nonempty || []).length) {
                            lines.push(
                                window.t('acc_bench.results.text_export.reasoning_fields_line')
                                    .replace('{fields}', () => q.reasoning_fields_nonempty.join(', '))
                            );
                        }
                        if (r.external && q.error_message) {
                            lines.push(
                                window.t('acc_bench.results.text_export.error_line')
                                    .replace('{error}', () => q.error_message)
                            );
                        }
                        lines.push(
                            window.t('acc_bench.results.text_export.question_line')
                                .replace('{question}', () => q.question || '')
                        );
                        lines.push(
                            window.t('acc_bench.results.text_export.expected_line')
                                .replace('{expected}', () => q.expected)
                        );
                        lines.push(
                            window.t('acc_bench.results.text_export.predicted_line')
                                .replace('{predicted}', () => q.predicted)
                        );
                        lines.push(
                            window.t('acc_bench.results.text_export.raw_response_line')
                                .replace('{response}', () => q.raw_response
                                    || window.t('acc_bench.results.text_export.empty_value'))
                        );
                        lines.push(
                            window.t('acc_bench.results.text_export.time_line')
                                .replace('{seconds}', q.time_s)
                        );
                        lines.push('');
                    }
                    content = lines.join('\n');
                    mime = 'text/plain';
                }

                const blob = new Blob([content], { type: mime });
                window.omlxCommon.downloadBlob(blob, filename);
            },

            // Log viewer functions
            filteredLogContent() {
                if (window.OmlxLogs && window.OmlxLogs.filterRawText) {
                    return window.OmlxLogs.filterRawText(this.logContent, this.logMinLevel, this.logSearch);
                }
                const LEVELS = ['TRACE', 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'];
                const minIdx = LEVELS.indexOf(this.logMinLevel);
                const needle = (this.logSearch || '').trim().toLowerCase();
                if (minIdx <= 0 && !needle) return this.logContent;
                const levelRe = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - \S+ - (TRACE|DEBUG|INFO|WARNING|ERROR|CRITICAL) - /;
                let visible = true;
                return this.logContent.split('\n').filter(line => {
                    const m = line.match(levelRe);
                    if (m) visible = LEVELS.indexOf(m[1]) >= minIdx;
                    return visible && (!needle || line.toLowerCase().includes(needle));
                }).join('\n');
            },

            get logIsFiltered() {
                return this.logMinLevel !== 'TRACE' || Boolean((this.logSearch || '').trim());
            },

            get logShownLineCount() {
                if (!this.logIsFiltered) return Math.min(this.logLines, this.logTotalLines);
                if (this.logView === 'table') {
                    return this.logRows.reduce((sum, row) => sum + ((row.lines || 1) * (row.count || 1)), 0);
                }
                const text = this.filteredLogContent();
                if (!text) return 0;
                const lines = text.split('\n');
                if (lines.length && lines[lines.length - 1] === '') lines.pop();
                return lines.length;
            },

            get logWindow() {
                return window.OmlxLogs.visibleRange(
                    this.logRows.length, this.logScrollTop, this.logViewportHeight,
                    this.logRowHeight, LOG_OVERSCAN
                );
            },

            get visibleLogRows() {
                const frame = this.logWindow;
                return this.logRows.slice(frame.start, frame.end);
            },

            get logSelectedRow() {
                if (!this.logSelectedKey) return null;
                return this.logRows.find(row => row.key === this.logSelectedKey) || null;
            },

            get logOccurrences() {
                return window.OmlxLogs.occurrenceWindow(
                    this.logSelectedRow ? this.logSelectedRow.occurrences : []
                );
            },

            logLevelTone(level) {
                const rank = window.OmlxLogs.levelRank(level);
                if (rank >= 5) return 'log-level--critical';
                if (rank === 4) return 'log-level--error';
                if (rank === 3) return 'log-level--warning';
                if (rank === 2) return 'log-level--info';
                if (rank === 1) return 'log-level--debug';
                return '';
            },

            logMemoryChips(row) {
                if (!row || !row.memory) return [];
                return window.OmlxLogs.memoryGuardChips(row.memory, {
                    usage: window.t('logs.memory.usage'),
                    watermark: window.t('logs.memory.watermark'),
                    ceiling: window.t('logs.memory.ceiling'),
                    peak: window.t('logs.memory.peak'),
                });
            },

            // The two levers the guard suggests, as jumps to their settings sections.
            get logMemoryActions() {
                return [
                    { section: 'settings-resource', label: window.t('logs.action.raise_tier') },
                    { section: 'settings-generation', label: window.t('logs.action.reduce_context') },
                ];
            },

            openLogAction(section) {
                this.setSettingsTab('global');
                this.$nextTick(() => this.settingsGoToSection(section));
            },

            ingestLogText(text, totalLines) {
                if (!window.OmlxLogs) return;
                const anchor = this.logAnchor();
                this._logRecords = window.OmlxLogs.parseLogText(text, totalLines);
                this.rebuildLogRows();
                this.restoreLogAnchor(anchor);
            },

            _getLogDetailFocus() {
                if (!this._logDetailFocus && typeof window.createDisclosureFocusManager === 'function') {
                    this._logDetailFocus = window.createDisclosureFocusManager({
                        resolveTrigger: (key) => {
                            const viewport = this.$refs?.logViewport;
                            if (!viewport || typeof viewport.querySelector !== 'function') return null;
                            const escaped = (typeof CSS !== 'undefined' && typeof CSS.escape === 'function')
                                ? CSS.escape(String(key))
                                : String(key).replace(/["\\]/g, '\\$&');
                            return viewport.querySelector(`.log-row__trigger[data-log-key="${escaped}"]`);
                        },
                        resolveFallback: () => [
                            this.$refs?.logViewport,
                            this.$refs?.logSearchInput || document.getElementById('logs-search-input'),
                        ],
                    });
                }
                return this._logDetailFocus;
            },

            logFilterAnnouncementText() {
                if (this.logShownLineCount === 0) {
                    return this.logTotalLines > 0
                        ? window.t('logs.empty_filtered')
                        : window.t('logs.empty_file');
                }
                return (this.logIsFiltered ? window.t('logs.showing_lines_filtered') : window.t('logs.showing_lines'))
                    .replace('{lines}', this.logShownLineCount)
                    .replace('{total}', this.logTotalLines);
            },

            announceLogFilterStatus({ debounceMs = 0 } = {}) {
                if (this._logAnnounceTimer !== null) {
                    clearTimeout(this._logAnnounceTimer);
                    this._logAnnounceTimer = null;
                }
                const announce = () => {
                    if (typeof window.omlxAnnounce !== 'function') return;
                    const message = this.logFilterAnnouncementText();
                    if (message) {
                        window.omlxAnnounce(message, 'polite');
                    }
                };
                if (debounceMs > 0) {
                    this._logAnnounceTimer = setTimeout(() => {
                        this._logAnnounceTimer = null;
                        announce();
                    }, debounceMs);
                } else {
                    announce();
                }
            },

            rebuildLogRows() {
                this.logRows = window.OmlxLogs.aggregateLogRows(
                    this._logRecords, this.logMinLevel, this.logRows, this.logSearch
                );
                if (this.logSelectedKey && !this.logRows.some(row => row.key === this.logSelectedKey)) {
                    const panel = this.$refs?.logDetailPanel;
                    const focusInsidePanel = Boolean(
                        panel
                        && typeof panel.contains === 'function'
                        && document.activeElement
                        && panel.contains(document.activeElement)
                    );
                    this.logSelectedKey = '';
                    if (focusInsidePanel) {
                        this.$nextTick(() => this._getLogDetailFocus()?.restoreFocus());
                    }
                }
            },

            onLogSearchInput() {
                this.logSelectedKey = '';
                this.rebuildLogRows();
                this.$nextTick(() => this.scrollLogToEdge());
                this.announceLogFilterStatus({ debounceMs: 300 });
            },

            clearLogSearch() {
                this.logSearch = '';
                this.logSelectedKey = '';
                this.rebuildLogRows();
                this.$nextTick(() => this.scrollLogToEdge());
                this.announceLogFilterStatus();
                const searchInput = this.$refs?.logSearchInput || document.getElementById('logs-search-input');
                if (typeof window.restoreFocusToTarget === 'function') {
                    window.restoreFocusToTarget(searchInput);
                } else if (searchInput && typeof searchInput.focus === 'function') {
                    searchInput.focus();
                }
            },

            _filenameFromDisposition(header, fallback) {
                if (!header) return fallback;
                const match = header.match(/filename="?([^";]+)"?/i);
                return match && match[1] ? match[1] : fallback;
            },

            async _downloadAdminBlob(url, { busyField, errorField = 'logError', fallbackFilename, fallbackErrorKey } = {}) {
                if (busyField && this[busyField]) return;
                if (busyField) this[busyField] = true;
                if (errorField) this[errorField] = '';
                try {
                    const response = await fetch(url);
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }
                    if (!response.ok) {
                        const data = typeof response.json === 'function' ? await response.json().catch(() => ({})) : {};
                        if (errorField) {
                            this[errorField] = this.formatApiError(data.detail) || window.t(fallbackErrorKey);
                        }
                        return;
                    }
                    const blob = await response.blob();
                    const filename = this._filenameFromDisposition(
                        response.headers?.get?.('Content-Disposition'),
                        fallbackFilename
                    );
                    window.omlxCommon.downloadBlob(blob, filename);
                } catch (err) {
                    console.error(`Failed to download (${url}):`, err);
                    if (errorField) this[errorField] = window.t(fallbackErrorKey);
                } finally {
                    if (busyField) this[busyField] = false;
                }
            },

            async downloadLog() {
                const params = new URLSearchParams({ redact: 'true' });
                if (this.logFile) params.append('file', this.logFile);
                await this._downloadAdminBlob(`/admin/api/logs/download?${params}`, {
                    busyField: 'logDownloading',
                    errorField: 'logActionError',
                    fallbackFilename: this.logFile || 'server.log',
                    fallbackErrorKey: 'js.error.download_log_failed',
                });
            },

            async exportDiagnostics() {
                await this._downloadAdminBlob('/admin/api/diagnostics/bundle', {
                    busyField: 'logExporting',
                    errorField: 'logActionError',
                    fallbackFilename: 'omlx-diagnostics.zip',
                    fallbackErrorKey: 'js.error.export_diagnostics_failed',
                });
            },

            // The row at the top of the window, so a poll that drops lines off the
            // front does not move what the reader is looking at.
            logAnchor() {
                const row = this.logRows[this.logWindow.start];
                return row ? { key: row.key, index: this.logWindow.start } : null;
            },

            restoreLogAnchor(anchor) {
                if (!anchor || this.logAutoScroll) return;
                const index = this.logRows.findIndex(row => row.key === anchor.key);
                const viewport = this.$refs.logViewport;
                if (index < 0 || index === anchor.index || !viewport) return;
                viewport.scrollTop = Math.max(0, viewport.scrollTop + (index - anchor.index) * this.logRowHeight);
                this.logScrollTop = viewport.scrollTop;
            },

            setLogMinLevel(level) {
                this.logMinLevel = level;
                this.logSelectedKey = '';
                this.rebuildLogRows();
                this.$nextTick(() => this.scrollLogToEdge());
                this.announceLogFilterStatus();
            },

            setLogView(view) {
                this.logView = view;
                this.$nextTick(() => {
                    this.measureLogViewport();
                    this.measureLogRowHeight();
                    this.scrollLogToEdge();
                });
            },

            changeLogFile() {
                this.logSelectedKey = '';
                this.logRows = [];
                this._logEtag = null;
                this._logEtagKey = '';
                this.loadLogs();
            },

            selectLogRow(row, triggerEl = null) {
                const focusMgr = this._getLogDetailFocus();
                const nextKey = row && this.logSelectedKey !== row.key ? row.key : '';
                if (nextKey) {
                    focusMgr?.recordOpener(triggerEl || document.activeElement, nextKey);
                    this.logSelectedKey = nextKey;
                    this.$nextTick(() => {
                        const focused = focusMgr?.focusPanel(this.$refs?.logDetailPanel, this.$refs?.logDetailClose);
                        if (!focused && typeof requestAnimationFrame === 'function') {
                            requestAnimationFrame(() => {
                                if (this.logSelectedKey === nextKey) {
                                    focusMgr?.focusPanel(this.$refs?.logDetailPanel, this.$refs?.logDetailClose);
                                }
                            });
                        }
                    });
                    return;
                }
                const wasOpen = Boolean(this.logSelectedKey);
                this.logSelectedKey = '';
                if (wasOpen) {
                    this.$nextTick(() => {
                        focusMgr?.restoreFocus();
                    });
                }
            },

            closeLogDetail() {
                this.selectLogRow(null);
            },

            handleLogDetailEscape(event) {
                const focusMgr = this._getLogDetailFocus();
                if (focusMgr) {
                    focusMgr.handleEscape(event, () => this.closeLogDetail());
                } else if (event && event.key === 'Escape' && !event.defaultPrevented) {
                    event.preventDefault?.();
                    event.stopPropagation?.();
                    this.closeLogDetail();
                }
            },

            measureLogViewport() {
                const viewport = this.$refs.logViewport;
                if (!viewport || !viewport.clientHeight) return;
                this.logViewportHeight = viewport.clientHeight;
                this.logScrollTop = viewport.scrollTop;
            },

            // Rows have one fixed height; take it from a real row so a font
            // size change cannot desynchronise the window.
            measureLogRowHeight() {
                const row = this.$refs.logViewport?.querySelector('.log-row');
                if (row && row.offsetHeight) this.logRowHeight = row.offsetHeight;
            },

            toggleLogAutoScroll() {
                this.logAutoScroll = !this.logAutoScroll;
                if (this.logAutoScroll) {
                    this.$nextTick(() => this.scrollLogToEdge());
                }
            },

            onLogScroll(event) {
                const target = event.target;
                this.logScrollTop = target.scrollTop;
                if (target.clientHeight) this.logViewportHeight = target.clientHeight;
                if (this._logProgrammaticScroll) return;
                if (this._logProgrammaticScrollTop !== null) {
                    const expectedTop = this._logProgrammaticScrollTop;
                    this._logProgrammaticScrollTop = null;
                    if (target.scrollTop === expectedTop) return;
                }
                if (
                    this.logAutoScroll &&
                    target.clientHeight > 0 &&
                    typeof target.scrollHeight === 'number' &&
                    target.scrollHeight > target.clientHeight
                ) {
                    const threshold = this.logRowHeight || 30;
                    const distanceFromBottom =
                        target.scrollHeight - (target.scrollTop + target.clientHeight);
                    if (distanceFromBottom > threshold) {
                        this.logAutoScroll = false;
                    }
                }
            },

            // Bottom while auto-scroll is on, otherwise the top.
            scrollLogToEdge() {
                this._logProgrammaticScroll = true;
                try {
                    for (const el of [this.$refs.logViewport, this.$refs.logTextarea]) {
                        if (el) el.scrollTop = this.logAutoScroll ? el.scrollHeight : 0;
                    }
                    if (this.$refs.logViewport) {
                        this.logScrollTop = this.$refs.logViewport.scrollTop;
                        this._logProgrammaticScrollTop = this.$refs.logViewport.scrollTop;
                        if (typeof requestAnimationFrame === 'function') {
                            requestAnimationFrame(() => {
                                this._logProgrammaticScrollTop = null;
                            });
                        }
                    }
                } finally {
                    this._logProgrammaticScroll = false;
                }
            },

            async loadLogs({ background = false } = {}) {
                if (background && this._logInFlight) {
                    return;
                }

                const reqSeq = ++this._logRequestSeq;
                this._logInFlight = true;
                if (!background) {
                    this.logLoading = true;
                    this.logError = '';
                }

                try {
                    const currentFile = this.logFile || 'server.log';
                    const etagKey = `${currentFile}|${this.logLines}`;
                    if (this._logEtagKey !== etagKey) {
                        this._logEtag = null;
                        this._logEtagKey = etagKey;
                    }

                    const params = new URLSearchParams({
                        lines: this.logLines.toString(),
                    });
                    if (this.logFile && this.logFile !== 'server.log') {
                        params.append('file', this.logFile);
                    }

                    const headers = this._logEtag ? { 'If-None-Match': this._logEtag } : undefined;
                    const res = await this._apiJson(`/admin/api/logs?${params}`, {
                        ...(headers ? { headers } : {}),
                        fallbackErrorKey: 'js.error.load_logs_failed',
                        ignoreStatuses: [304],
                    });

                    if (reqSeq !== this._logRequestSeq || res.redirected) {
                        return;
                    }

                    if (res.status === 304) {
                        const nextEtag = res.headers?.get?.('ETag');
                        if (nextEtag) {
                            this._logEtag = nextEtag;
                            this._logEtagKey = etagKey;
                        }
                        this.logError = '';
                        this.logLastUpdated = new Date().toLocaleTimeString();
                        return;
                    }

                    if (res.ok) {
                        const data = res.data;
                        const nextEtag = res.headers?.get?.('ETag');
                        this._logEtag = nextEtag || null;
                        this._logEtagKey = etagKey;
                        this.logError = '';
                        this.logContent = data.logs || '';
                        this.logTotalLines = data.total_lines;
                        this.logAvailableFiles = data.available_files || ['server.log'];
                        this.logLastUpdated = new Date().toLocaleTimeString();
                        this.ingestLogText(this.logContent, data.total_lines);

                        this.$nextTick(() => {
                            this.measureLogViewport();
                            this.measureLogRowHeight();
                            if (this.logAutoScroll) this.scrollLogToEdge();
                        });
                    } else {
                        if (res.error) console.error('Failed to load logs:', res.error);
                        this.logError = res.error ? window.t('js.error.load_logs_failed') : res.errorMessage;
                    }
                } finally {
                    if (reqSeq === this._logRequestSeq) {
                        this._logInFlight = false;
                        this.logLoading = false;
                    }
                }
            },

            startLogRefresh() {
                this.stopLogRefresh();  // Clear existing timer

                if (this.logRefreshInterval > 0) {
                    this.logAutoRefresh = true;
                    this._logRefreshTimer = setInterval(() => {
                        if (typeof document !== 'undefined' && document.hidden) {
                            return;
                        }
                        this.loadLogs({ background: true });
                    }, this.logRefreshInterval * 1000);
                }
            },

            stopLogRefresh() {
                if (this._logRefreshTimer) {
                    clearInterval(this._logRefreshTimer);
                    this._logRefreshTimer = null;
                }
                this.logAutoRefresh = false;
            },

            restartLogRefresh() {
                if (this.mainTab === 'logs') {
                    this.startLogRefresh();
                }
            },

            // Parse cache size string (e.g., "10GB") to percent of SSD total capacity
            parseCacheToPercent(cacheStr, totalBytes) {
                if (!cacheStr || cacheStr === 'auto' || !totalBytes || totalBytes === 0) {
                    return 10; // Default 10%
                }

                const match = cacheStr.match(/^(\d+(?:\.\d+)?)\s*(GB|MB|TB)?$/i);
                if (!match) return 10;

                let bytes = parseFloat(match[1]);
                const unit = (match[2] || 'GB').toUpperCase();

                if (unit === 'TB') bytes *= 1024 * 1024 * 1024 * 1024;
                else if (unit === 'GB') bytes *= 1024 * 1024 * 1024;
                else if (unit === 'MB') bytes *= 1024 * 1024;

                const percent = Math.round((bytes / totalBytes) * 100);
                return Math.min(100, percent);
            },

            // Convert percent to cache size string
            percentToCacheString(percent, totalBytes) {
                if (!totalBytes || totalBytes === 0) return 'auto';
                const bytes = Math.floor((percent / 100) * totalBytes);
                const gb = Math.floor(bytes / (1024 * 1024 * 1024));
                return `${gb}GB`;
            },

            // Helper: parse GB from a settings string like "68GB", "1TB", "512MB"
            _parseSettingsGB(val) {
                if (!val) return null;
                const match = val.match(/^(\d+(?:\.\d+)?)\s*(GB|MB|TB)?$/i);
                if (!match) return null;
                let num = parseFloat(match[1]);
                const unit = (match[2] || 'GB').toUpperCase();
                if (unit === 'TB') return Math.round(num * 1024);
                if (unit === 'MB') return Math.round(num / 1024);
                return Math.round(num);
            },

            // Memory guard tier → live hard ceiling (GB) for the selected tier.
            // Mirrors ProcessMemoryEnforcer._get_hard_limit_bytes:
            //   static_ceiling  = total - tier.static_reserve
            //   dynamic_ceiling = omlx_phys + free + inactive + active * ratio
            //   final = min(static, dynamic, metal_cap)
            // The static / dynamic inputs come from the global-settings
            // response and reflect the moment that response was fetched.
            // Warning shown below the breakdown when the kernel
            // iogpu.wired_limit_mb is lower than what oMLX asked Metal
            // to allow at start. Returns an HTML string with the exact
            // sysctl command the user can paste into Terminal, or "" when
            // the kernel cap is fine.
            // True when the kernel iogpu.wired_limit_mb (or Apple default
            // working set) caps oMLX below its desired static ceiling.
            get memoryGuardShowWiredLimitWarning() {
                const sys = this.globalSettings.system || {};
                const kernelBytes = sys.iogpu_wired_limit_bytes || 0;
                const requestedBytes = sys.omlx_wired_limit_request_bytes || 0;
                if (kernelBytes <= 0 || requestedBytes <= 0) return false;
                return kernelBytes < requestedBytes;
            },

            // Red bold warning text (no copy button). The button is a
            // separate sibling in the template so Alpine can wire @click.
            get memoryGuardWiredLimitWarningHTML() {
                if (!this.memoryGuardShowWiredLimitWarning) return '';
                const sys = this.globalSettings.system;
                const kernelGB = (sys.iogpu_wired_limit_bytes / (1024 ** 3)).toFixed(1);
                const template = window.t('settings.resource.guard_tier.wired_limit_warning');
                return template.replaceAll(
                    '{kernel}',
                    `<strong>${kernelGB} GB</strong>`,
                );
            },

            // The sysctl command rendered in the dark bold <code> chip.
            get memoryGuardWiredLimitCommand() {
                if (!this.memoryGuardShowWiredLimitWarning) return '';
                const requested = this.globalSettings.system.omlx_wired_limit_request_bytes;
                const requestedMB = Math.ceil(requested / (1024 ** 2));
                return `sudo sysctl iogpu.wired_limit_mb=${requestedMB}`;
            },

            // 2-second "Copied!" affordance after the clipboard button is
            // pressed. Reset by the same setTimeout so it's harmless if
            // the user clicks rapidly.
            wiredLimitCopied: false,

            copyWiredLimitCommand(text = this.memoryGuardWiredLimitCommand) {
                if (!text) return;
                return window.omlxCommon.copyText(text, {
                    announceKey: 'cluster.common.copied',
                }).then(() => {
                    this.wiredLimitCopied = true;
                    setTimeout(() => { this.wiredLimitCopied = false; }, 2000);
                });
            },

            // Description text shown next to the Memory guard tier dropdown.
            // Each tier says how much memory it leaves for other apps; the
            // server computes it (ProcessMemoryEnforcer) for this Mac.
            get memoryGuardTierDescription() {
                const tier = this.globalSettings.memory?.memory_guard_tier || 'balanced';
                if (tier === 'custom') {
                    const gb = Number(
                        this.globalSettings.memory?.memory_guard_custom_ceiling_gb || 0
                    ).toFixed(1);
                    return window
                        .t('settings.resource.guard_tier.description_custom')
                        .replace('{custom_gb}', gb);
                }
                const preview = this.globalSettings.system?.memory_guard_preview?.[tier];
                const reserveGB = Number((preview?.reserve_bytes || 0) / 1024 ** 3).toFixed(1);
                return window
                    .t('settings.resource.guard_tier.description.' + tier)
                    .replace('{reserve}', `${reserveGB} GB`);
            },

            // Breakdown line from the server preview. For reserve tiers:
            // `Free X + inactive Y (+ Z of other apps' memory) - reserve R ->
            // ceiling C`. For custom: `Custom ceiling X GB -> effective
            // ceiling C` after the server's static / Metal clamp.
            get memoryGuardBreakdownHTML() {
                const sys = this.globalSettings.system || {};
                const GB = 1024 ** 3;
                const tier = this.globalSettings.memory?.memory_guard_tier || 'balanced';
                const preview = sys.memory_guard_preview?.[tier];
                if (!preview) return '';
                const bold = (bytes) => `<strong>${Number(bytes / GB).toFixed(1)} GB</strong>`;

                if (tier === 'custom') {
                    const custom =
                        Number(this.globalSettings.memory?.memory_guard_custom_ceiling_gb || 0) * GB;
                    const limits = [preview.static_bytes, preview.metal_cap_bytes].filter((v) => v > 0);
                    const ceiling = Math.max(0, Math.min(custom, ...limits));
                    const kernelBinds =
                        preview.metal_cap_bytes > 0 &&
                        ceiling === preview.metal_cap_bytes &&
                        ceiling < custom;
                    return window
                        .t(
                            kernelBinds
                                ? 'settings.resource.guard_tier.breakdown_custom_kernel_limit'
                                : 'settings.resource.guard_tier.breakdown_custom'
                        )
                        .replace('{custom_gb}', bold(custom))
                        .replace('{ceiling}', bold(ceiling));
                }

                const key = preview.binding === 'metal_cap'
                    ? 'settings.resource.guard_tier.breakdown_kernel_limit'
                    : 'settings.resource.guard_tier.breakdown';
                return window
                    .t(key)
                    .replace('{free}', bold(preview.free_bytes))
                    .replace('{inactive}', bold(preview.inactive_bytes))
                    .replace('{other}', bold(preview.other_apps_bytes))
                    .replace('{reserve}', bold(preview.reserve_bytes))
                    .replace('{ceiling}', bold(preview.ceiling_bytes));
            },

            // Computed hot cache size in GB (for manual input)
            get hotCacheSizeGB() {
                const val = this.globalSettings.cache?.hot_cache_max_size;
                if (val && val !== '0') {
                    const parsed = this._parseSettingsGB(val);
                    if (parsed !== null) return parsed;
                }
                if (this.hotCachePercent === 0) return 0;
                const totalBytes = this.globalSettings.system?.total_memory_bytes || 0;
                const bytes = Math.floor((this.hotCachePercent / 100) * totalBytes);
                return Math.floor(bytes / (1024 * 1024 * 1024));
            },

            // Update hot cache from manual GB input
            updateHotCacheFromInput(gbValue) {
                const gb = parseInt(gbValue) || 0;
                if (gb === 0) {
                    this.hotCachePercent = 0;
                    this.globalSettings.cache.hot_cache_max_size = '0';
                } else {
                    const totalBytes = this.globalSettings.system?.total_memory_bytes || 0;
                    if (totalBytes > 0) {
                        const bytes = gb * 1024 * 1024 * 1024;
                        this.hotCachePercent = Math.min(50, Math.max(1, Math.round((bytes / totalBytes) * 100)));
                    }
                    this.globalSettings.cache.hot_cache_max_size = `${gb}GB`;
                }
            },

            // Computed cache size in GB (for manual input)
            get cacheSizeGB() {
                const val = this.globalSettings.cache?.ssd_cache_max_size;
                if (val === 'auto') {
                    return Math.round((this.globalSettings.cache.ssd_cache_auto_size_bytes || 0) / 1024 ** 3);
                }
                if (val) {
                    const parsed = this._parseSettingsGB(val);
                    if (parsed !== null) return parsed;
                }
                const totalBytes = this.globalSettings.system?.ssd_total_bytes || 0;
                if (!totalBytes) return 0;
                const bytes = Math.floor((this.cachePercent / 100) * totalBytes);
                return Math.round(bytes / (1024 * 1024 * 1024));
            },

            // Update cache from slider
            updateCacheFromSlider() {
                const totalBytes = this.globalSettings.system?.ssd_total_bytes || 0;
                this.globalSettings.cache.ssd_cache_max_size = this.percentToCacheString(this.cachePercent, totalBytes);
            },

            // Update cache from manual GB input
            updateCacheFromInput(gbValue) {
                const gb = parseInt(gbValue) || 0;
                this.globalSettings.cache.ssd_cache_max_size = `${gb}GB`;

                // Update percent slider
                const totalBytes = this.globalSettings.system?.ssd_total_bytes || 0;
                if (totalBytes > 0) {
                    const bytes = gb * 1024 * 1024 * 1024;
                    this.cachePercent = Math.min(100, Math.round((bytes / totalBytes) * 100));
                }
            },

            // Parse hot cache size string to percent of total memory
            normalizeHotCacheMaxSize(value) {
                const normalized = String(value ?? '').trim();
                if (!normalized || normalized.toLowerCase() === 'auto') return '0';
                return normalized;
            },

            parseHotCacheToPercent(hotCacheStr, totalBytes) {
                if (!hotCacheStr || hotCacheStr === '0' || !totalBytes || totalBytes === 0) {
                    return 0;
                }
                const match = hotCacheStr.match(/^(\d+(?:\.\d+)?)\s*(GB|MB|TB)?$/i);
                if (!match) return 0;

                let bytes = parseFloat(match[1]);
                const unit = (match[2] || 'GB').toUpperCase();
                if (unit === 'TB') bytes *= 1024 * 1024 * 1024 * 1024;
                else if (unit === 'GB') bytes *= 1024 * 1024 * 1024;
                else if (unit === 'MB') bytes *= 1024 * 1024;

                const percent = Math.round((bytes / totalBytes) * 100);
                return Math.min(50, Math.max(0, percent));
            },

            // Update hot cache setting from slider
            updateHotCacheFromSlider() {
                if (this.hotCachePercent === 0) {
                    this.globalSettings.cache.hot_cache_max_size = '0';
                } else {
                    const totalBytes = this.globalSettings.system?.total_memory_bytes || 0;
                    const bytes = Math.floor((this.hotCachePercent / 100) * totalBytes);
                    const gb = Math.floor(bytes / (1024 * 1024 * 1024));
                    this.globalSettings.cache.hot_cache_max_size = gb > 0 ? `${gb}GB` : '0';
                }
            },

            // ---- Manager (Models > Manager) unified list, filter + sort ----

            // Merge /admin/api/hf/models (disk, HF cache, LoRA) with /admin/api/models
            // (runtime state, settings, virtual models) into a single list.
            get unifiedManagerModels() {
                const modelsById = getModelsById(this.models);
                const seen = new Set();
                const merged = [];
                for (const hf of this.hfModels || []) {
                    if (!hf || !hf.name || seen.has(hf.name)) continue;
                    seen.add(hf.name);
                    const info = modelsById.get(hf.name);
                    merged.push({
                        ...(info || {}),
                        ...hf,
                        id: hf.name,
                        name: hf.name,
                        display_name: hf.display_name || info?.display_name || hf.name,
                        model_format: hf.model_format || info?.model_format || null,
                        size: hf.size ?? info?.estimated_size ?? 0,
                        size_formatted: hf.size_formatted || info?.estimated_size_formatted || '-',
                        estimated_size: info?.estimated_size ?? hf.size ?? 0,
                        estimated_size_formatted: info?.estimated_size_formatted || hf.size_formatted || '-',
                        actual_size_formatted: info?.actual_size_formatted || null,
                        has_disk_entry: true,
                    });
                }
                for (const m of this.models || []) {
                    if (!m || !m.id || seen.has(m.id)) continue;
                    seen.add(m.id);
                    merged.push({
                        ...m,
                        name: m.id,
                        display_name: m.display_name || m.id,
                        size: m.estimated_size || 0,
                        size_formatted: m.estimated_size_formatted || '-',
                        repo_id: m.source_repo_id || null,
                        source_type: m.source_type || 'local',
                        has_disk_entry: false,
                    });
                }
                return merged;
            },

            // Loaded state of a manager row. Requests can load and unload models
            // on their own, so the list refreshes while the Models tab is open.
            managerModelStatus(name) {
                const info = this.managerModelInfo(name);
                if (!info) return '';
                if (info.is_loading) return 'loading';
                return info.loaded ? 'loaded' : 'unloaded';
            },

            startManagerStatusRefresh() {
                this.stopManagerStatusRefresh();
                this._managerStatusTimer = setInterval(() => {
                    if (this.mainTab === 'models' && this.modelsTab === 'manager' && !document.hidden) {
                        this.refreshManagerStatus();
                    }
                }, 5000);
            },

            stopManagerStatusRefresh() {
                if (this._managerStatusTimer) {
                    clearInterval(this._managerStatusTimer);
                    this._managerStatusTimer = null;
                }
            },

            managerModelInfo(name) {
                return getModelsById(this.models).get(name);
            },

            filterModelsByName(list, query) {
                const q = (query || '').trim().toLowerCase();
                if (!q) return list;
                return list.filter(m => {
                    const id = (m.id || m.name || '').toLowerCase();
                    if (id.includes(q)) return true;
                    const display = (m.display_name || '').toLowerCase();
                    if (display.includes(q)) return true;
                    let rawAlias = m.settings && m.settings.model_alias;
                    if (!rawAlias) {
                        const info = this.managerModelInfo(m.name);
                        rawAlias = info && info.settings && info.settings.model_alias;
                    }
                    const alias = (rawAlias || '').toLowerCase();
                    return alias.includes(q);
                });
            },

            get sortedManagerModels() {
                const list = this.filterModelsByName(this.unifiedManagerModels, this.managerSearch);
                const sortBy = this.managerSortBy;
                const dir = this.managerSortOrder === 'asc' ? 1 : -1;
                const statusRank = s => (s === 'loaded' ? 2 : s === 'loading' ? 1 : s === 'unloaded' ? 0 : -1);
                const knownSort = (
                    sortBy === 'name'
                    || sortBy === 'type'
                    || sortBy === 'size'
                    || sortBy === 'status'
                    || sortBy === 'pinned'
                    || sortBy === 'is_hidden'
                    || sortBy === 'is_default'
                );
                const decorated = list.map(item => {
                    const info = this.managerModelInfo(item.name);
                    const fav = (item.is_favorite || info?.is_favorite) ? 1 : 0;
                    let key = 0;
                    switch (sortBy) {
                        case 'name':
                            key = (item.display_name || item.name || '').toLowerCase();
                            break;
                        case 'type':
                            key = (item.model_format === 'lora' ? 'lora' : (item.model_type || info?.model_type || 'llm')).toLowerCase();
                            break;
                        case 'size':
                            key = item.size || item.estimated_size || 0;
                            break;
                        case 'status':
                            key = statusRank(this.managerModelStatus(item.name));
                            break;
                        case 'pinned':
                            key = item.pinned ? 1 : 0;
                            break;
                        case 'is_hidden':
                            key = item.is_hidden ? 1 : 0;
                            break;
                        case 'is_default':
                            key = item.is_default ? 1 : 0;
                            break;
                        default:
                            break;
                    }
                    return { item, fav, key };
                });
                decorated.sort((a, b) => {
                    // Favorites always sort first, regardless of the active column.
                    if (a.fav !== b.fav) return b.fav - a.fav;
                    if (!knownSort) return 0;
                    if (a.key < b.key) return -dir;
                    if (a.key > b.key) return dir;
                    return 0;
                });
                return decorated.map(entry => entry.item);
            },

            toggleManagerSort(column) {
                if (this.managerSortBy === column) {
                    this.managerSortOrder = this.managerSortOrder === 'asc' ? 'desc' : 'asc';
                } else {
                    this.managerSortBy = column;
                    this.managerSortOrder = 'asc';
                }
                this.persistSort('omlx_manager_sort_by', this.managerSortBy, 'omlx_manager_sort_order', this.managerSortOrder);
            },

            resetManagerSort() {
                this.managerSortBy = MANAGER_SORT_DEFAULT.by;
                this.managerSortOrder = MANAGER_SORT_DEFAULT.order;
                try {
                    localStorage.removeItem('omlx_manager_sort_by');
                    localStorage.removeItem('omlx_manager_sort_order');
                } catch (e) { /* storage disabled */ }
            },

            get isManagerSortDefault() {
                return this.managerSortBy === MANAGER_SORT_DEFAULT.by
                    && this.managerSortOrder === MANAGER_SORT_DEFAULT.order;
            },

            persistSort(byKey, byVal, orderKey, orderVal) {
                try {
                    localStorage.setItem(byKey, byVal);
                    localStorage.setItem(orderKey, orderVal);
                } catch (e) { /* storage disabled */ }
            },

            // Deeplink from a manager row to that model's settings card (modal).
            openModelSettingsFromManager(name) {
                const model = this.managerModelInfo(name);
                if (model) this.openModelSettings(model);
            },

            // Theme select
            setTheme(theme) {
                window.omlxCommon.setTheme(this, theme, THEME_STORAGE_KEY);
            },

            setEnhancedReadability(enabled) {
                this.enhancedReadability = enabled;
                localStorage.setItem(ENHANCED_READABILITY_KEY, enabled ? 'on' : 'off');
                if (enabled) {
                    document.documentElement.setAttribute('data-enhanced-readability', '');
                } else {
                    document.documentElement.removeAttribute('data-enhanced-readability');
                }
            },

            // =================================================================
            // Custom theme
            // =================================================================
            initCustomThemeEditor() {
                if (this._customThemeReady) return;
                this._customThemeReady = true;
                this.customThemeDefaults = window.OmlxCustomTheme.defaults();
                this.fillCustomThemeDraft();
            },

            fillCustomThemeDraft(theme = this.customThemeStored) {
                const draft = { light: {}, dark: {} };
                for (const mode of ['light', 'dark']) {
                    for (const token of window.OmlxCustomTheme.TOKENS) {
                        draft[mode][token] = theme[mode]?.[token]
                            || this.customThemeDefaults[mode][token] || '';
                    }
                }
                this.customThemeDraft = draft;
            },

            get customThemeActive() {
                return ['light', 'dark'].some(mode => Object.keys(this.customThemeStored[mode]).length > 0);
            },

            themeTokenValid(mode, token) {
                return window.OmlxCustomTheme.normalizeHex(this.customThemeDraft[mode]?.[token]) !== null;
            },

            themeTokenColor(mode, token) {
                return window.OmlxCustomTheme.normalizeHex(this.customThemeDraft[mode]?.[token])
                    || this.customThemeDefaults[mode][token] || '#000000';
            },

            themeTokenChanged(mode, token) {
                return this.themeTokenColor(mode, token) !== this.customThemeDefaults[mode][token];
            },

            customThemeOverrides() {
                const overrides = { light: {}, dark: {} };
                for (const mode of ['light', 'dark']) {
                    for (const token of window.OmlxCustomTheme.TOKENS) {
                        const color = this.themeTokenColor(mode, token);
                        if (color !== this.customThemeDefaults[mode][token]) overrides[mode][token] = color;
                    }
                }
                return overrides;
            },

            get customThemeDirty() {
                return JSON.stringify(this.customThemeOverrides()) !== JSON.stringify(this.customThemeStored);
            },

            get customThemeInputsValid() {
                return ['light', 'dark'].every(mode =>
                    window.OmlxCustomTheme.TOKENS.every(token => this.themeTokenValid(mode, token)))
                    && this.themeContrastFailures.length === 0;
            },

            // Column chrome uses stock colors so editing a surface never flips a column.
            themeModeColor(mode, token) {
                const stock = this.customThemeDefaults[mode] && this.customThemeDefaults[mode][token];
                return stock || this.themeTokenColor(mode, token);
            },

            themeModeHeadStyle(mode) {
                const color = token => this.themeModeColor(mode, token);
                return `background:${color('bg-primary')}; border-color:${color('border-normal')}; color:${color('text-secondary')};`;
            },

            themeModeCellStyle(mode, surface = 'bg-primary') {
                const color = token => this.themeModeColor(mode, token);
                return `--theme-cell-bg:${color('bg-primary')}; --theme-cell-fg:${color('text-primary')};`
                    + ` --theme-cell-border:${color('border-normal')}; --theme-cell-placeholder:${color('text-muted')};`
                    + ` --theme-cell-surface:${color(surface)}; --theme-cell-line:${color('border-faint')};`
                    + ` --theme-cell-icon:${color('text-tertiary')}; --theme-cell-icon-hover:${color('text-primary')};`
                    + ` --theme-cell-hover:${color('bg-tertiary')}; --theme-cell-ring:${color('focus-ring-color')};`;
            },

            // Tokens plus badge parts as opaque hex; read by the preview and the contrast checks.
            themeDrawColors(mode) {
                const api = window.OmlxCustomTheme;
                const stock = this.customThemeDefaults[mode];
                const colors = Object.fromEntries(api.TOKENS.map(token => [token, this.themeTokenColor(mode, token)]));
                const page = colors['bg-primary'];
                for (const status of api.STATUS) {
                    const badge = colors[status] === stock[status]
                        ? Object.fromEntries(['soft', 'line', 'text'].map(part => [part, api.flatten(stock[`${status}-${part}`], page)]))
                        : api.badgeColors(mode, colors[status], page);
                    for (const [part, color] of Object.entries(badge)) colors[`${status}-${part}`] = color;
                }
                return colors;
            },

            // The only contrast check: the server stores any #rrggbb it gets.
            themeContrastChecks(mode) {
                return window.OmlxCustomTheme.contrastChecks(this.themeDrawColors(mode));
            },

            // The lowest failing pair per foreground, in both modes, with the token to fix.
            get themeContrastFailures() {
                return ['light', 'dark'].flatMap(mode => {
                    const lowest = {};
                    for (const check of this.themeContrastChecks(mode)) {
                        if (!check.ok && !(lowest[check.foreground]?.ratio <= check.ratio)) lowest[check.foreground] = check;
                    }
                    // A status badge's text is derived; its status color is the field to change.
                    const field = token => window.OmlxCustomTheme.STATUS.find(status => token === `${status}-text`) || token;
                    return Object.values(lowest).map(check => ({ ...check, mode, token: field(check.foreground) }));
                });
            },

            themeContrastLabel(token) {
                const status = token.match(/^(\w+)-(soft|text)$/);
                if (status && window.OmlxCustomTheme.STATUS.includes(status[1])) {
                    return window.t(`settings.theme.contrast.badge_${status[2]}`)
                        .replace('{status}', window.t(`settings.theme.token.${status[1]}`));
                }
                return window.t(`settings.theme.token.${token}`);
            },

            themeContrastMessage(failure) {
                return window.t('settings.theme.contrast.pair')
                    .replace('{mode}', window.t(`settings.theme.${failure.mode}`))
                    .replace('{foreground}', this.themeContrastLabel(failure.foreground))
                    .replace('{background}', this.themeContrastLabel(failure.background))
                    .replace('{ratio}', failure.ratio.toFixed(2))
                    .replace('{floor}', String(failure.floor));
            },

            themeTokenFlagged(mode, token) {
                return !this.themeTokenValid(mode, token) || this.themeContrastFailures
                    .some(failure => failure.mode === mode && failure.token === token);
            },

            normalizeThemeInput(mode, token) {
                const text = String(this.customThemeDraft[mode][token] ?? '').trim();
                if (!text) {
                    this.customThemeDraft[mode][token] = this.customThemeDefaults[mode][token];
                    return;
                }
                const hex = window.OmlxCustomTheme.normalizeHex(text);
                if (hex) this.customThemeDraft[mode][token] = hex;
            },

            resetThemeToken(mode, token) {
                const hexInput = typeof document !== 'undefined'
                    ? document.getElementById(`theme-token-${mode}-${token}`)
                    : null;
                const activeCell = typeof document !== 'undefined'
                    ? document.activeElement?.closest?.('.theme-token-cell')
                    : null;
                const cell = (activeCell && (!hexInput || activeCell.contains(hexInput)))
                    ? activeCell
                    : hexInput?.closest?.('.theme-token-cell');
                window.omlxRestoreFocus?.([
                    () => cell?.querySelector('input[type="color"]'),
                    () => cell?.querySelector('.theme-hex-input'),
                    hexInput,
                ], { immediate: true });
                this.customThemeDraft[mode][token] = this.customThemeDefaults[mode][token];
            },

            // Redrawn by x-effect whenever a color it reads changes, and on resize.
            drawThemePreview(canvas, mode) {
                const preview = window.OmlxThemePreview;
                if (!canvas._resize) {
                    canvas._resize = new ResizeObserver(() => this.drawThemePreview(canvas, mode));
                    canvas._resize.observe(canvas);
                }
                const status = Object.fromEntries(window.OmlxCustomTheme.STATUS.map(name => [name, window.t(`settings.theme.token.${name}`)]));
                canvas._regions = preview.drawPreview(canvas, this.themeDrawColors(mode), {
                    mode,
                    sans: getComputedStyle(document.body).fontFamily,
                    hover: canvas._hover,
                    labels: {
                        ...preview.LABELS,
                        version: canvas.dataset.version,
                        heading: window.t('settings.theme.heading'),
                        subtitle: window.t('settings.theme.preview_subtitle'),
                        port: window.t('settings.theme.preview_port'),
                        link: window.t('settings.theme.preview_link'),
                        danger: window.t('settings.theme.preview_danger'),
                        hover: window.t('settings.theme.preview_hover'),
                        save: window.t('settings.save.button'),
                        tabStatus: window.t('navbar.tab.status'),
                        tabSettings: window.t('navbar.tab.settings'),
                        status,
                    },
                });
            },

            themePreviewRegion(canvas, event) {
                const scale = window.OmlxThemePreview.CARD_W / canvas.clientWidth;
                return window.OmlxThemePreview.regionAt(canvas._regions || [], event.offsetX * scale, event.offsetY * scale);
            },

            hoverThemePreview(canvas, mode, event) {
                const region = event && this.themePreviewRegion(canvas, event);
                if (region === canvas._hover) return;
                canvas._hover = region;
                canvas.style.cursor = region ? 'pointer' : '';
                this.drawThemePreview(canvas, mode);
            },

            focusThemeToken(mode, event) {
                const token = this.themePreviewRegion(event.currentTarget, event)?.[4];
                const field = token && document.getElementById(`theme-token-${mode}-${token}`);
                if (!field) return;
                field.focus();
                field.select();
            },

            async saveCustomTheme(overrides) {
                const api = window.OmlxCustomTheme;
                const theme = api.sanitize(overrides);
                this.customThemeSaving = true;
                this.customThemeError = '';
                this.customThemeSaved = false;
                try {
                    const res = await this._postGlobalSetting(
                        { ui_custom_theme: api.isEmpty(theme) ? null : theme },
                        { redirectOn401: true, fallbackErrorKey: 'settings.theme.save_failed' },
                    );
                    if (res.redirected) return false;
                    if (!res.ok) {
                        this.customThemeError = res.error ? window.t('settings.theme.save_failed') : res.errorMessage;
                        console.error('Failed to save custom theme:', res.error || res.errorMessage);
                        return false;
                    }
                    const clean = api.apply(theme);
                    this.customThemeStored = clean;
                    window._customTheme = api.isEmpty(clean) ? null : clean;
                    this.fillCustomThemeDraft();
                    return true;
                } finally {
                    this.customThemeSaving = false;
                }
            },

            async applyCustomTheme() {
                if (!this.customThemeInputsValid) return;
                if (!(await this.saveCustomTheme(this.customThemeOverrides()))) return;
                this.customThemeSaved = true;
                clearTimeout(this._customThemeSavedTimer);
                this._customThemeSavedTimer = setTimeout(() => { this.customThemeSaved = false; }, 2500);
            },

            discardCustomThemeDraft() {
                this.customThemeError = '';
                this.fillCustomThemeDraft();
            },

            // Fills the dark fields only; Apply still runs the contrast check.
            generateDarkCustomTheme() {
                const api = window.OmlxCustomTheme;
                const light = Object.fromEntries(api.TOKENS.map(token => [token, this.themeTokenColor('light', token)]));
                this.customThemeDraft.dark = api.darkFromLight(light);
            },

            // The full palette, so an agent sees every token, not only the overrides.
            async copyCustomThemeJson() {
                const theme = { light: {}, dark: {} };
                for (const mode of ['light', 'dark']) {
                    for (const token of window.OmlxCustomTheme.TOKENS) {
                        theme[mode][token] = this.themeTokenColor(mode, token);
                    }
                }
                this.customThemeJson = JSON.stringify(theme, null, 2);
                this.customThemeJsonError = '';
                this.customThemeJsonCopied = false;
                this.customThemeJsonCopyBlocked = false;
                const copied = await window.omlxCommon.copyText(this.customThemeJson, {
                    announceKey: 'settings.theme.json.copied',
                    fallback: () => {
                        // Plain-http LAN access has no clipboard; leave the JSON selected instead.
                        this.customThemeJsonCopyBlocked = true;
                        this.$nextTick(() => {
                            this.$refs.customThemeJsonField.focus();
                            this.$refs.customThemeJsonField.select();
                        });
                        return false;
                    },
                });
                if (!copied) return;
                this.customThemeJsonCopied = true;
                clearTimeout(this._customThemeJsonCopiedTimer);
                this._customThemeJsonCopiedTimer = setTimeout(() => { this.customThemeJsonCopied = false; }, 2000);
            },

            // Fills the fields only; Apply still runs the contrast check.
            async loadThemeImage(event) {
                const file = event.target.files?.[0];
                event.target.value = '';
                if (!file) return;
                const preview = window.OmlxThemePreview;
                const api = window.OmlxCustomTheme;
                this.themeImageError = '';
                let theme = null;
                try {
                    theme = api.sanitize(JSON.parse(preview.readTextChunk(new Uint8Array(await file.arrayBuffer()), preview.KEYWORD)));
                } catch (error) {
                    console.debug('No theme in the image:', error);
                }
                if (!theme || api.isEmpty(theme)) {
                    this.themeImageError = window.t('settings.theme.image_no_theme');
                    return;
                }
                this.fillCustomThemeDraft(theme);
            },

            async saveThemePreviewImage(version) {
                if (this.themeImageBusy) return;
                this.themeImageError = '';
                this.themeImageBusy = true;
                try {
                    // The image uses Inter in every UI language, so load it before drawing.
                    if (document.fonts?.load) {
                        await Promise.all([300, 400, 500, 600, 700, 800].map(weight =>
                            document.fonts.load(`${weight} 11px Inter`).catch(() => {})));
                    }
                    if (document.fonts?.ready) await document.fonts.ready;
                    const blob = await window.OmlxThemePreview.png({
                        theme: { light: this.themeDrawColors('light'), dark: this.themeDrawColors('dark') },
                        groups: window.OmlxCustomTheme.GROUPS,
                        version,
                    });
                    const now = new Date();
                    const pad = value => String(value).padStart(2, '0');
                    const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}${pad(now.getHours())}${pad(now.getMinutes())}`;
                    window.omlxCommon.downloadBlob(blob, `omlx-theme-${stamp}.png`, { revokeDelayMs: 1000 });
                } catch (error) {
                    console.error('Failed to save the theme image:', error);
                    this.themeImageError = window.t('settings.theme.image_failed');
                } finally {
                    this.themeImageBusy = false;
                }
            },

            // Overwrites only the tokens in the JSON; Apply still runs the contrast check.
            importCustomThemeJson() {
                const api = window.OmlxCustomTheme;
                let clean;
                try {
                    clean = api.sanitize(JSON.parse(this.customThemeJson));
                } catch (error) {
                    clean = { light: {}, dark: {} };
                }
                if (api.isEmpty(clean)) {
                    this.customThemeJsonError = window.t('settings.theme.json.invalid');
                    return;
                }
                this.customThemeJsonError = '';
                this.customThemeJsonCopyBlocked = false;
                for (const mode of ['light', 'dark']) Object.assign(this.customThemeDraft[mode], clean[mode]);
            },

            resetCustomTheme() {
                this.showCustomThemeRestoreConfirm = true;
            },

            cancelCustomThemeRestore() {
                this.showCustomThemeRestoreConfirm = false;
            },

            async confirmCustomThemeRestore() {
                this.showCustomThemeRestoreConfirm = false;
                await this.saveCustomTheme(null);
            },

            openCustomThemeSettings() {
                this.setSettingsTab('theme');
                window.scrollTo({ top: 0 });
            },

            applyTheme() {
                window.omlxCommon.applyTheme(this);
            },

            // =================================================================
            // HuggingFace Mirror Settings
            // =================================================================

            openHfMirrorModal() {
                this.hfMirrorEndpoint = this.globalSettings.huggingface.endpoint || '';
                this.showHfMirrorModal = true;
            },

            async saveHfToken(token) {
                const { ok } = await this._postGlobalSetting(
                    { hf_token: token },
                    {
                        redirectOn401: true,
                        formatError: true,
                        fallbackErrorKey: 'js.error.save_failed',
                        alertError: true,
                    },
                );
                if (ok) {
                    this.globalSettings.huggingface.token_set = !!token;
                    this.hfTokenInput = '';
                    this.uploadTokenValidated = false;
                    window.omlxToast?.('success', window.t('js.success.hf_token_saved'));
                }
            },

            async saveHfMirrorEndpoint() {
                this.hfMirrorSaving = true;
                try {
                    const { ok } = await this._postGlobalSetting(
                        { hf_endpoint: this.hfMirrorEndpoint },
                        {
                            redirectOn401: true,
                            formatError: true,
                            fallbackErrorKey: 'js.error.save_failed',
                            alertError: true,
                        },
                    );
                    if (ok) {
                        this.globalSettings.huggingface.endpoint = this.hfMirrorEndpoint;
                        this.showHfMirrorModal = false;
                        window.omlxToast?.('success', window.t('js.success.hf_mirror_saved'));
                    }
                } finally {
                    this.hfMirrorSaving = false;
                }
            },

            // =================================================================
            // HuggingFace Downloader Functions
            // =================================================================

            // Convert Hugging Face and configured mirror model URLs to owner/repo ids.
            // Leave plain repository IDs and other input unchanged for model lookup.
            hfRepoIdFromInput(value) {
                const raw = String(value ?? '').trim();
                const officialLink = /^(?:(?:https?:)?\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([^/?#\s]+\/[^/?#\s]+)/i;
                const officialMatch = raw.match(officialLink);
                if (officialMatch) return officialMatch[1];

                const endpoint = String(this.globalSettings?.huggingface?.endpoint ?? '').trim();
                if (endpoint) {
                    try {
                        const mirror = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(endpoint)
                            ? endpoint : `https://${endpoint}`);
                        const escape = text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                        const prefix = mirror.pathname.split('/').filter(Boolean).map(escape).join('/');
                        const pathPrefix = prefix ? `(?:${prefix}/)?` : '';
                        const mirrorLink = new RegExp(
                            `^(?:(?:https?:)?//)?(?:www\\.)?${escape(mirror.host)}/${pathPrefix}([^/?#\\s]+/[^/?#\\s]+)`,
                            'i',
                        );
                        const mirrorMatch = raw.match(mirrorLink);
                        if (mirrorMatch) return mirrorMatch[1];
                    } catch {
                        // Ignore invalid mirror settings and keep the official hosts.
                    }
                }
                return raw;
            },

            startHFDownload() {
                const repoId = this.hfRepoIdFromInput(this.hfRepoId);
                if (!repoId) return;
                this.hfRepoId = repoId;
                this.openModelDetail(repoId, 'files');
            },

            async submitHFDownload(files) {
                const repoId = this.hfModelDetail?.repo_id;
                if (!repoId) return;
                await this._submitHubDownload('hf', {
                    repoId,
                    timeoutMs: 15000,
                    body: {
                        repo_id: repoId,
                        hf_token: this.hfToken.trim(),
                        files,
                    },
                    onSuccess: () => {
                        const { [repoId.toLowerCase()]: _done, ...updates } = this.hfUpdates;
                        this.hfUpdates = updates;
                        if (this.hfRepoId.trim().toLowerCase() === repoId.toLowerCase()) this.hfRepoId = '';
                        this.closeModelDetail();
                    },
                });
            },

            async _submitHubDownload(kind, { repoId, body, timeoutMs = 15000, onSuccess = null } = {}) {
                const errorKey = `${kind}Error`;
                const successKey = `${kind}Success`;
                const downloadingKey = `${kind}Downloading`;
                const loadTasksFn = kind === 'hf' ? 'loadHFTasks' : 'loadMSTasks';
                const startRefreshFn = kind === 'hf' ? 'startHFRefresh' : 'startMSRefresh';

                this[errorKey] = '';
                this[successKey] = '';
                this[downloadingKey] = true;
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

                try {
                    const response = await fetch(`/admin/api/${kind}/download`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(body),
                        signal: controller.signal,
                    });

                    if (response.ok) {
                        if (typeof onSuccess === 'function') onSuccess();
                        this[successKey] = window.t('js.success.download_started').replace('{repo_id}', repoId);
                        await this[loadTasksFn]();
                        this[startRefreshFn]();
                        setTimeout(() => { this[successKey] = ''; }, 5000);
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this[errorKey] = data.detail || window.t('js.error.start_download_failed');
                    }
                } catch (err) {
                    if (err.name === 'AbortError') {
                        this[errorKey] = window.t(`js.error.${kind}_timeout`);
                    } else {
                        this[errorKey] = window.t('js.error.start_download_connection');
                    }
                    console.error(`Failed to start ${kind.toUpperCase()} download:`, err);
                } finally {
                    clearTimeout(timeoutId);
                    this[downloadingKey] = false;
                }
            },

            async loadHFTasks() { return this._loadHubTasks('hf'); },

            async _loadHubTasks(kind) {
                const tasksKey = `${kind}Tasks`;
                const stopFn = kind === 'hf' ? 'stopHFRefresh' : 'stopMSRefresh';
                const { ok, data } = await this._apiJson(`/admin/api/${kind}/tasks`);
                if (!ok) return;
                this[tasksKey] = data.tasks || [];
                this[`${kind}DiskFree`] = data.disk_free_bytes ?? null;
                this[`${kind}DiskReserved`] = data.disk_reserved_bytes || 0;
                const hasActive = this[tasksKey].some(t => t.status === 'pending' || t.status === 'downloading');
                if (!hasActive) {
                    this[stopFn]();
                    if (this[tasksKey].some(t => t.status === 'completed')) {
                        await this.refreshManagerModels({ silent: true });
                    }
                }
            },

            formatQueueDiskSummary(freeBytes, reservedBytes) {
                if (freeBytes == null) return '';
                const freeLabel = (window.t('models.queue.disk_free') || '{size} free')
                    .replace('{size}', this.formatFileSize(freeBytes) || '0 B');
                if (reservedBytes > 0) {
                    const reservedLabel = (window.t('models.queue.disk_reserved') || '{size} reserved')
                        .replace('{size}', this.formatFileSize(reservedBytes));
                    return `${freeLabel} \u00b7 ${reservedLabel}`;
                }
                return freeLabel;
            },

            async _hubTaskAction(kind, method, path, { refresh = false, retryError = false, showError = false, body = null } = {}) {
                const { ok, data } = await this._apiJson(`/admin/api/${kind}/${path}`, { method, ...(body !== null ? { body } : {}), redirectOn401: false });
                if (ok) {
                    await this._loadHubTasks(kind);
                    if (refresh) this[kind === 'hf' ? 'startHFRefresh' : 'startMSRefresh']();
                } else if (retryError || showError) {
                    this.setTimedError(`${kind}Error`, data.detail || window.t('js.error.retry_failed'));
                }
            },

            async loadHFModels() {
                const res = await this._apiJson('/admin/api/hf/models', {
                    fallbackErrorKey: 'models.manager.load_error_fallback',
                    formatError: true,
                });
                if (res.ok) {
                    this.hfModels = res.data.models || [];
                }
                return res;
            },

            // Folders the downloader writes, which an update check can compare.
            get hfUpdateRepoIds() {
                return this.hfModels
                    .filter(m => m.repo_id && m.source_type === 'local')
                    .map(m => m.repo_id);
            },

            hfUpdateFor(model) {
                if (!model.repo_id || !this.isModelDownloaded(model.repo_id)) return null;
                return this.hfUpdates[model.repo_id.toLowerCase()];
            },

            async checkHFUpdates() {
                this.hfUpdatesChecking = true;
                this.hfUpdatesStatus = '';
                try {
                    const response = await fetch('/admin/api/hf/updates', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ repo_ids: this.hfUpdateRepoIds }),
                    });
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }
                    const data = response.ok ? await response.json() : null;
                    if (!data || (data.checked && data.failed.length === data.checked)) {
                        this.hfUpdatesStatus = window.t('models.manager.update_check_failed');
                        return;
                    }
                    if (!data.checked) {
                        this.hfUpdatesStatus = window.t('models.manager.nothing_to_check');
                        return;
                    }
                    const updates = {};
                    for (const [repoId, info] of Object.entries(data.updates)) {
                        updates[repoId.toLowerCase()] = info;
                    }
                    this.hfUpdates = updates;
                    const count = Object.keys(updates).length;
                    const status = [count
                        ? window.t('models.manager.updates_found').replace('{count}', count)
                        : window.t('models.manager.no_updates')];
                    if (data.failed.length) {
                        status.push(window.t('models.manager.update_check_partial').replace('{count}', data.failed.length));
                    }
                    this.hfUpdatesStatus = status.join(' · ');
                } catch (err) {
                    this.hfUpdatesStatus = window.t('models.manager.update_check_failed');
                    console.error('Failed to check for model updates:', err);
                } finally {
                    this.hfUpdatesChecking = false;
                }
            },

            async pauseHFDownload(taskId) {
                return this._hubTaskAction('hf', 'POST', `pause/${taskId}`);
            },

            async resumeHFDownload(taskId) {
                return this._hubTaskAction('hf', 'POST', `resume/${taskId}`, {
                    refresh: true,
                    retryError: true,
                    body: { hf_token: this.hfToken || '' },
                });
            },

            async cancelHFDownload(taskId) {
                return this._hubTaskAction('hf', 'POST', `cancel/${taskId}`);
            },

            async retryHFDownload(taskId) {
                return this._hubTaskAction('hf', 'POST', `retry/${taskId}`, { refresh: true, retryError: true });
            },

            async removeHFTask(taskId, deleteFiles = false) {
                this.queueRemoveMenuTaskId = null;
                const qs = deleteFiles ? '?delete_files=true' : '';
                return this._hubTaskAction('hf', 'DELETE', `task/${taskId}${qs}`, { showError: deleteFiles });
            },

            async deleteHFModel(modelName, sourceEl = null) {
                if (!modelName || this.deletingModels[modelName]) return;
                const container = sourceEl?.closest?.('[data-inline-confirm]') || null;
                const row = sourceEl?.closest?.('[data-model-row]') || null;
                const listEl = row?.closest?.('[data-model-list]')
                    || (typeof document !== 'undefined' && typeof document.querySelector === 'function'
                        ? document.querySelector('[data-model-list]')
                        : null);
                const rowsBefore = listEl ? Array.from(listEl.querySelectorAll('[data-model-row]')) : [];
                const deletedIndex = row ? rowsBefore.indexOf(row) : -1;
                const nextTick = typeof this.$nextTick === 'function' ? fn => this.$nextTick(fn) : undefined;
                this.clearModelActionError(modelName);
                if (this.hfDeleteConfirm === modelName) {
                    this.hfDeleteConfirm = null;
                }
                this.deletingModels = { ...this.deletingModels, [modelName]: true };
                window.omlxRestoreFocus?.([
                    () => container?.querySelector('[data-inline-confirm-trigger]'),
                    '#main-content',
                ], { nextTick });
                let redirected = false;
                try {
                    const res = await this._apiJson(`/admin/api/hf/models/${encodeURIComponent(modelName)}`, {
                        method: 'DELETE',
                        redirectOn401: true,
                        fallbackErrorKey: 'js.error.delete_model_failed',
                    });
                    if (res.redirected) {
                        redirected = true;
                        return;
                    }
                    if (res.ok) {
                        await this.refreshManagerModels({ silent: true });
                    } else {
                        this.setModelActionError(
                            modelName,
                            'delete',
                            res.errorMessage || window.t('js.error.delete_model_failed'),
                        );
                    }
                } finally {
                    const next = { ...this.deletingModels };
                    delete next[modelName];
                    this.deletingModels = next;
                }
                if (redirected) return;
                window.omlxRestoreFocus?.([
                    () => container?.querySelector('[data-inline-confirm-trigger]'),
                    () => {
                        if (!listEl) return null;
                        const rows = Array.from(listEl.querySelectorAll('[data-model-row]'));
                        if (!rows.length) return null;
                        const idx = deletedIndex >= 0 ? Math.min(deletedIndex, rows.length - 1) : 0;
                        return rows[idx]?.querySelector('button, a[href]');
                    },
                    '[data-clearable-search-input]',
                    '#main-content',
                ], { nextTick });
            },

            _startHubRefresh(kind) {
                this._stopHubRefresh(kind);
                const loadFn = kind === 'hf' ? 'loadHFTasks' : 'loadMSTasks';
                this[`_${kind}RefreshTimer`] = setInterval(() => {
                    this[loadFn]();
                }, 500);
            },

            _stopHubRefresh(kind) {
                const timerKey = `_${kind}RefreshTimer`;
                if (this[timerKey]) {
                    clearInterval(this[timerKey]);
                    this[timerKey] = null;
                }
            },

            _resetHubBrowseFilter(kind) {
                this[`${kind}Recommended`] = { trending: [], popular: [] };
                this[`${kind}RecommendedLoaded`] = false;
                this[`${kind}SearchResults`] = [];
                this[`${kind}SearchLoaded`] = false;
                this[kind === 'hf' ? 'loadRecommendedModels' : 'loadMsRecommendedModels']();
                if (this[`${kind}SearchQuery`].trim()) {
                    this[kind === 'hf' ? 'searchHFModels' : 'searchMSModels']();
                }
            },

            startHFRefresh() { this._startHubRefresh('hf'); },

            stopHFRefresh() { this._stopHubRefresh('hf'); },

            formatProgress(task) {
                const pct = Math.round(task.progress || 0);
                const dlGB = (task.downloaded_size / (1024 ** 3)).toFixed(1);
                const totalGB = (task.total_size / (1024 ** 3)).toFixed(1);
                const base = `${pct}% \u00b7 ${dlGB} GB / ${totalGB} GB \u00b7 ${this.formatSpeed(task)}`;
                const eta = this.formatEta(task.eta_seconds);
                return eta ? `${base} \u00b7 ${eta}` : base;
            },

            formatEta(seconds) {
                if (seconds == null) return '';
                const h = Math.floor(seconds / 3600);
                const m = Math.floor((seconds % 3600) / 60);
                const s = seconds % 60;
                const time = h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${s}s` : `${s}s`;
                return window.t('models.queue.eta').replace('{time}', time);
            },

            formatSpeed(task) {
                const bps = task.speed_bps || 0;
                const units = ['B/s', 'KB/s', 'MB/s', 'GB/s', 'TB/s'];
                let value = bps;
                let unit = 0;
                while (value >= 1024 && unit < units.length - 1) {
                    value /= 1024;
                    unit += 1;
                }
                const digits = unit === 0 || value >= 100 ? 0 : 1;
                return `${value.toFixed(digits)} ${units[unit]}`;
            },

            // =================================================================
            // oQ Quantization Functions
            // =================================================================

            async loadOQModels() {
                if (this.oqModelsLoading) return;
                this.oqModelsLoading = true;
                this.oqModelsError = '';
                try {
                    const { ok, data } = await this._apiJson('/admin/api/oq/models', {
                        redirectOn401: false,
                        errorField: 'oqModelsError',
                        fallbackErrorKey: 'js.error.load_oq_models_failed',
                    });
                    if (ok) {
                        this.oqModelsError = '';
                        this.oqModels = data.models || [];
                        this.oqAllModels = data.all_models || [];
                        if (Array.isArray(data.sym_presets) && data.sym_presets.length > 0) {
                            this.symPresets = data.sym_presets;
                        }
                        this.oqModelsLoaded = true;
                    }
                    if (this.symPresets.length === 0) {
                        await this.loadSymPresets();
                    }
                    if (this.symPresets.length === 0) {
                        this.symPresets = this.symPresetList();
                    }
                } finally {
                    this.oqModelsLoading = false;
                }
            },

            async loadSymPresets() {
                const { ok, data } = await this._apiJson('/admin/api/oq/presets', { redirectOn401: false });
                if (ok && Array.isArray(data.presets) && data.presets.length > 0) {
                    this.symPresets = data.presets;
                    if (!this.symPresets.some(p => p.id === this.symPreset)) {
                        this.symPreset = this.symPresets[0].id;
                    }
                }
            },

            symPresetList() {
                if (Array.isArray(this.symPresets) && this.symPresets.length > 0) {
                    return this.symPresets;
                }
                return [
                    { id: 'w6s', i18n_key: 'models.oq.sym_preset.w6s', source_pool: 'full_precision', dense_bits: 6, mlp_bits: 6, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'w8s', i18n_key: 'models.oq.sym_preset.w8s', source_pool: 'full_precision', dense_bits: 8, mlp_bits: 8, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'w5n', i18n_key: 'models.oq.sym_preset.w5n', source_pool: 'full_precision', dense_bits: 5, mlp_bits: 5, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'w4s', i18n_key: 'models.oq.sym_preset.w4s', source_pool: 'full_precision', dense_bits: 4, mlp_bits: 4, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'w4n', i18n_key: 'models.oq.sym_preset.w4n', source_pool: 'full_precision', dense_bits: 14, mlp_bits: 14, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'w3n', i18n_key: 'models.oq.sym_preset.w3n', source_pool: 'full_precision', dense_bits: 3, mlp_bits: 3, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'w2n', i18n_key: 'models.oq.sym_preset.w2n', source_pool: 'full_precision', dense_bits: 2, mlp_bits: 2, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'hybrid_w6_w4', i18n_key: 'models.oq.sym_preset.hybrid_w6_w4', source_pool: 'full_precision', dense_bits: 6, mlp_bits: 4, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'hybrid_w8_w4', i18n_key: 'models.oq.sym_preset.hybrid_w8_w4', source_pool: 'full_precision', dense_bits: 8, mlp_bits: 4, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'moe_w6_w4', i18n_key: 'models.oq.sym_preset.moe_w6_w4', source_pool: 'full_precision', dense_bits: 6, mlp_bits: 4, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: true, hessian_refine: false, include_quantized: false } },
                    { id: 'moe_w8_w4', i18n_key: 'models.oq.sym_preset.moe_w8_w4', source_pool: 'full_precision', dense_bits: 8, mlp_bits: 4, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: true, hessian_refine: false, include_quantized: false } },
                    { id: 'dense_w6s', i18n_key: 'models.oq.sym_preset.dense_w6s', source_pool: 'mlx_quantized', dense_bits: 6, mlp_bits: 6, target_bpw: null, supports_experts: false, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: true } },
                    { id: 'dense_w8s', i18n_key: 'models.oq.sym_preset.dense_w8s', source_pool: 'mlx_quantized', dense_bits: 8, mlp_bits: 8, target_bpw: null, supports_experts: false, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: true } },
                    { id: 'auto_45', i18n_key: 'models.oq.sym_preset.auto_45', source_pool: 'full_precision', dense_bits: 6, mlp_bits: 4, target_bpw: 4.5, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'auto_47', i18n_key: 'models.oq.sym_preset.auto_47', source_pool: 'full_precision', dense_bits: 6, mlp_bits: 4, target_bpw: 4.71, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'auto_50', i18n_key: 'models.oq.sym_preset.auto_50', source_pool: 'full_precision', dense_bits: 6, mlp_bits: 4, target_bpw: 5.0, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'auto_60', i18n_key: 'models.oq.sym_preset.auto_60', source_pool: 'full_precision', dense_bits: 6, mlp_bits: 6, target_bpw: 6.0, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'v4_2bpw', i18n_key: 'models.oq.sym_preset.v4_2bpw', source_pool: 'full_precision', dense_bits: 3, mlp_bits: 2, target_bpw: 2.45, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'v4_4bpw', i18n_key: 'models.oq.sym_preset.v4_4bpw', source_pool: 'full_precision', dense_bits: 6, mlp_bits: 14, target_bpw: 4.125, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                    { id: 'v4_8bpw', i18n_key: 'models.oq.sym_preset.v4_8bpw', source_pool: 'full_precision', dense_bits: 8, mlp_bits: 8, target_bpw: null, supports_experts: true, defaults: { hadamard: true, mse_clip: true, quantize_experts: false, hessian_refine: false, include_quantized: false } },
                ];
            },

            symPresetMeta(presetId = this.symPreset) {
                const list = this.symPresetList();
                return list.find(p => p.id === presetId) || list[0];
            },

            symPresetIsHybrid(presetId = this.symPreset) {
                const meta = this.symPresetMeta(presetId);
                return meta?.source_pool === 'mlx_quantized' || meta?.target_model_type === 'mlx_moe';
            },

            symSelectedPresetSupportsExperts() {
                const meta = this.symPresetMeta(this.symPreset);
                if (meta && typeof meta.supports_experts === 'boolean') {
                    return meta.supports_experts;
                }
                return !this.symPresetIsHybrid(this.symPreset);
            },

            onSymPresetChange() {
                const meta = this.symPresetMeta(this.symPreset);
                this.symQuantizeExperts = Boolean(meta?.defaults?.quantize_experts);
                if (!this.symSourceModels().some(m => m.path === this.oqSelectedModelPath)) {
                    this.oqSelectedModelPath = '';
                }
            },

            symSourceModels() {
                if (this.symPresetIsHybrid(this.symPreset)) {
                    return this.oqAllModels.filter(m => m.is_mlx_quantized);
                }
                return this.oqModels;
            },

            symPresetLabel(preset) {
                const match = this.symPresetList().find(p => p.id === preset);
                if (!match) return preset;
                if (match.i18n_key) {
                    const translated = window.t(match.i18n_key);
                    if (translated && translated !== match.i18n_key) {
                        return translated;
                    }
                }
                return match.label || (match.i18n_key ? window.t(match.i18n_key) : preset);
            },
            symSelectedModelHasExperts() {
                const m = this.symSourceModels().find(x => x.path === this.oqSelectedModelPath);
                return Boolean(m && (m.num_experts || 0) > 0);
            },

            symExpertsLockedOn() {
                return this.symPreset === 'moe_w6_w4' || this.symPreset === 'moe_w8_w4';
            },

            oqFitsDisk() {
                if (!this.oqEstimate || this.oqEstimate.fits_disk == null) return true;
                return Boolean(this.oqEstimate.fits_disk);
            },

            oqFitsRam() {
                if (!this.oqEstimate || this.oqEstimate.fits_ram == null) return true;
                return Boolean(this.oqEstimate.fits_ram);
            },

            oqCanStart() {
                if (this.oqStarting || !this.oqSelectedModelPath) return false;
                if (!this.oqFitsDisk()) return false;
                if (!this.oqFitsRam() && !this.oqAllowLowMemory) return false;
                return true;
            },

            oqMemoryModeLabel() {
                return this.oqEstimate?.memory_mode === 'full_model'
                    ? window.t('models.oq.memory_mode_full')
                    : window.t('models.oq.memory_mode_streaming');
            },

            oqOutputOptions() {
                if (this.quantFormat === 'gomlx_sym') {
                    const meta = this.symPresetMeta(this.symPreset);
                    return {
                        quant_format: 'gomlx_sym',
                        model_path: this.oqSelectedModelPath,
                        sym_preset: this.symPreset,
                        sym_quantize_experts: Boolean(this.symQuantizeExperts || this.symExpertsLockedOn() || meta?.defaults?.quantize_experts),
                        sym_include_quantized: Boolean(meta?.defaults?.include_quantized || meta?.source_pool === 'mlx_quantized' || this.symPreset === 'dense_w6s' || this.symPreset === 'dense_w8s'),
                        sym_hessian_refine: this.symHessianRefine,
                    };
                }
                return {
                    quant_format: 'oq',
                    model_path: this.oqSelectedModelPath,
                    oq_level: this.oqLevel,
                    group_size: 64,
                    text_only: this.oqTextOnly,
                    dtype: this.oqDtype,
                    preserve_mtp: this.oqSelectedModelHasMtp() && this.oqPreserveMtp,
                    mtp_assistant_model_path: this.oqMtpAssistantCandidates().some(m => m.path === this.oqMtpAssistantPath)
                        ? this.oqMtpAssistantPath : '',
                    preserve_ngram_table: this.oqPreservesNgram(),
                };
            },

            async startOQQuantization() {
                if (!this.oqCanStart()) return;
                this.oqError = '';
                this.oqSuccess = '';
                this.oqStarting = true;
                try {
                    let payload;
                    if (this.quantFormat === 'gomlx_sym') {
                        payload = {
                            ...this.oqOutputOptions(),
                            hadamard: this.symHadamard,
                            sym_mse_clip: this.symMseClip,
                            sym_hessian_refine: this.symHessianRefine,
                            allow_low_memory: this.oqAllowLowMemory,
                        };
                    } else {
                        payload = {
                            ...this.oqOutputOptions(),
                            sensitivity_model_path: this.oqSensitivityModelPath,
                            allow_low_memory: this.oqAllowLowMemory,
                        };
                        if (this.oqEnhanced) {
                            payload.enhanced = true;
                            payload.hadamard = this.oqHadamardActive();
                            payload.imatrix_reuse_cache = this.oqeReuseImatrixCache;
                            payload.imatrix_cache_path = this.oqeImatrixCachePath.trim();
                            payload.imatrix_strict = this.oqeStrictImatrix;
                        }
                    }
                    const { ok } = await this._apiJson('/admin/api/oq/start', {
                        method: 'POST', body: payload, errorField: 'oqError',
                        fallbackErrorKey: 'js.error.start_quantization_failed', redirectOn401: false,
                    });
                    if (ok) {
                        this.oqAllowLowMemory = false;
                        const pool = this.quantFormat === 'gomlx_sym' ? this.symSourceModels() : this.oqModels;
                        const model = pool.find(m => m.path === this.oqSelectedModelPath);
                        const name = model ? model.name : this.oqSelectedModelPath;
                        const targetLabel = this.quantFormat === 'gomlx_sym'
                            ? window.t(this.symPresetMeta(this.symPreset)?.i18n_key || this.symPreset)
                            : this.oqLevelLabel(this.oqLevel);
                        this.oqSuccess = window.t('models.oq.quantization_started').replace('{name}', name).replace('{model}', targetLabel);
                        await this.loadOQTasks();
                        this.startOQRefresh();
                        setTimeout(() => { this.oqSuccess = ''; }, 5000);
                    }
                } finally {
                    this.oqStarting = false;
                }
            },

            async loadOQTasks() {
                const { ok, data } = await this._apiJson('/admin/api/oq/tasks', {
                    redirectOn401: false,
                    errorField: 'oqTasksError',
                    fallbackErrorKey: 'js.error.load_oq_tasks_failed',
                });
                if (!ok) return;
                this.oqTasksError = '';
                this.oqTasks = data.tasks || [];
                const hasActive = this.oqTasks.some(t => ['pending', 'loading', 'quantizing', 'saving'].includes(t.status));
                if (!hasActive) {
                    this.stopOQRefresh();
                    if (this.oqTasks.some(t => t.status === 'completed')) {
                        await this.refreshManagerModels({ silent: true });
                        await this.loadOQModels();
                    }
                }
            },

            async cancelOQTask(taskId) {
                if (this.oqBusyTasks[taskId]) return;
                this.oqError = '';
                this.oqBusyTasks = { ...this.oqBusyTasks, [taskId]: true };
                try {
                    const { ok } = await this._apiJson(`/admin/api/oq/cancel/${taskId}`, {
                        method: 'POST',
                        redirectOn401: false,
                        errorField: 'oqError',
                        fallbackErrorKey: 'js.error.cancel_oq_task_failed',
                        alertError: true,
                    });
                    if (ok) await this.loadOQTasks();
                } finally {
                    const next = { ...this.oqBusyTasks };
                    delete next[taskId];
                    this.oqBusyTasks = next;
                }
            },

            async removeOQTask(taskId) {
                if (this.oqBusyTasks[taskId]) return;
                this.oqError = '';
                this.oqBusyTasks = { ...this.oqBusyTasks, [taskId]: true };
                try {
                    const { ok } = await this._apiJson(`/admin/api/oq/task/${taskId}`, {
                        method: 'DELETE',
                        redirectOn401: false,
                        errorField: 'oqError',
                        fallbackErrorKey: 'js.error.remove_oq_task_failed',
                        alertError: true,
                    });
                    if (ok) await this.loadOQTasks();
                } finally {
                    const next = { ...this.oqBusyTasks };
                    delete next[taskId];
                    this.oqBusyTasks = next;
                }
            },

            startOQRefresh() {
                this.stopOQRefresh();
                if (typeof document !== 'undefined' && document.hidden) return;
                this._oqRefreshTimer = setInterval(() => {
                    if (typeof document !== 'undefined' && document.hidden) {
                        return;
                    }
                    this.loadOQTasks();
                }, 2000);
            },

            stopOQRefresh() {
                if (this._oqRefreshTimer) {
                    clearInterval(this._oqRefreshTimer);
                    this._oqRefreshTimer = null;
                }
            },

            formatOQProgress(task) {
                const pct = Math.round(task.progress || 0);
                const label = task.progress_detail || task.phase || task.status;
                return `${pct}% · ${label}`;
            },

            formatOQElapsed(task) {
                if (!task.started_at) return '';
                const now = task.completed_at || (Date.now() / 1000);
                const elapsed = now - task.started_at;
                const mins = Math.floor(elapsed / 60);
                const secs = Math.floor(elapsed % 60);
                return `${mins}:${String(secs).padStart(2, '0')}`;
            },

            oqSensitivityModelCandidates() {
                if (!this.oqSelectedModelPath) return [];
                const source = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                if (!source) return [];
                return this.oqAllModels.filter(m =>
                    m.path !== this.oqSelectedModelPath &&
                    m.is_quantized &&
                    m.model_type === source.model_type
                );
            },

            oqMtpAssistantCandidates() {
                // Gemma 4 ships its MTP head as a separate gemma4_assistant
                // checkpoint; offer to merge it into the quantized output.
                // Qwen3.5/3.6 recipients can instead graft the native mtp.*
                // head out of a same-geometry donor checkpoint (e.g. the
                // base model of a fine-tune). Loose filter here; strict
                // tokenizer/geometry validation happens server-side at
                // submit.
                if (!this.oqSelectedModelPath) return [];
                const source = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                if (!source) return [];
                if (source.model_type === 'gemma4') {
                    return this.oqAllModels.filter(m => m.model_type === 'gemma4_assistant');
                }
                const family = this.oqMtpFamily(source.model_type);
                if (!family) return [];
                if (this.oqSelectedModelHasMtp() && this.oqPreserveMtp) return [];
                return this.oqAllModels.filter(m =>
                    m.path !== source.path &&
                    m.has_mtp_heads &&
                    this.oqMtpFamily(m.model_type) === family &&
                    (!m.hidden_size || !source.hidden_size || m.hidden_size === source.hidden_size)
                );
            },

            oqMtpFamily(modelType) {
                if (!modelType) return null;
                if (modelType.startsWith('qwen3_6')) return 'qwen3_6';
                if (modelType.startsWith('qwen3_5')) return 'qwen3_5';
                return null;
            },

            oqSelectedModelType() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                return model?.model_type || '';
            },

            oqPreservesNgram() {
                return this.oqSelectedModelType() === 'deepseek_v41' && this.oqPreserveNgram;
            },

            oqAvailableLevels() {
                return this.oqSelectedModelType() === 'deepseek_v41'
                    ? [2, 2.5, 2.7, 3, 4] : [2, 2.5, 2.7, 3, 3.5, 4, 5, 6, 8];
            },

            oqApplyModelPolicy() {
                if (this.oqSelectedModelType() !== 'deepseek_v41') return;
                if (!this.oqAvailableLevels().includes(this.oqLevel)) this.oqLevel = 4;
                this.oqDtype = 'bfloat16';
                this.oqTextOnly = false;
                if (this.oqLevel === 4) this.oqSensitivityModelPath = '';
            },

            oqLevelLabel(level) {
                return `oQ${level}${this.oqHadamardActive() ? 'h' : (this.oqEnhanced ? 'e' : '')}`;
            },

            oqSelectedModelSupportsOqh() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                if (!model?.oqh_supported) return false;
                return model.oqh_max_level == null || this.oqLevel < model.oqh_max_level;
            },

            oqHadamardActive() {
                return this.oqEnhanced && this.oqHadamard && this.oqSelectedModelSupportsOqh();
            },

            oqSelectedModelIsVLM() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                return model?.is_vlm || false;
            },

            oqSelectedModelHasMtp() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                return model?.has_mtp_heads || false;
            },

            oqSelectedModelHasBundledDspark() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                return model?.has_bundled_dspark || false;
            },

            oqEstimatedMemory() {
                // Use precise estimate from API if available
                if (this.oqEstimate) {
                    // If sensitivity model selected, memory ≈ sensitivity model size × 1.5
                    if (this.quantFormat === 'oq' && this.oqSensitivityModelPath) {
                        const sensModel = this.oqAllModels.find(m => m.path === this.oqSensitivityModelPath);
                        if (sensModel) {
                            const bytes = Math.round(sensModel.size * 1.5) + 5 * 1024 * 1024 * 1024;
                            if (bytes > 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
                            return (bytes / (1024 * 1024)).toFixed(0) + ' MB';
                        }
                    }
                    return this.oqEstimate.ram_required_formatted || this.oqEstimate.memory_streaming_formatted || '';
                }
                // Fallback to rough model-level estimate
                const pool = this.quantFormat === 'gomlx_sym' ? this.symSourceModels() : this.oqModels;
                const model = pool.find(m => m.path === this.oqSelectedModelPath);
                if (!model) return '';
                return model.memory_streaming?.peak_formatted || '';
            },

            oqEstimate: null,
            oqEstimateError: '',
            _oqEstimateTimer: null,

            oqEstimatedBpw() {
                return this.oqEstimate?.effective_bpw?.toFixed(1) || '';
            },

            oqEstimatedOutputSize() {
                return this.oqEstimate?.output_size_formatted || '';
            },

            oqRefreshEstimate(options = this.oqOutputOptions()) {
                // Debounce: wait 200ms after last change (within 300ms target)
                if (this._oqEstimateTimer) clearTimeout(this._oqEstimateTimer);
                const revision = (this._oqEstimateRevision || 0) + 1;
                this._oqEstimateRevision = revision;
                this.oqEstimate = null;
                this.oqEstimateError = '';
                this.oqAllowLowMemory = false;
                if (!options.model_path) return;
                const params = new URLSearchParams(options);
                this._oqEstimateTimer = setTimeout(async () => {
                    const res = await this._apiJson(`/admin/api/oq/estimate?${params}`, {
                        fallbackErrorKey: 'js.error.connection_error',
                    });
                    if (this._oqEstimateRevision !== revision || res.redirected) return;
                    if (res.ok) {
                        this.oqEstimate = res.data;
                    } else {
                        this.oqEstimateError = res.error ? window.t('js.error.connection_error') : res.errorMessage;
                    }
                }, 200);
            },

            // =================================================================
            // oQ Uploader Functions
            // =================================================================

            async validateUploadToken() {
                this.uploadError = '';
                const res = await this._apiJson('/admin/api/upload/validate-token', {
                    method: 'POST',
                    body: {},
                    fallbackErrorKey: 'models.uploader.invalid_token',
                });
                if (res.redirected) return;
                if (res.ok) {
                    this.uploadHfUsername = res.data.username || '';
                    this.uploadHfOrgs = res.data.orgs || [];
                    this.uploadHfNamespace = this.uploadHfUsername;
                    this.uploadTokenValidated = true;
                    this.loadUploadOqModels();
                } else if (res.error) {
                    this.uploadError = window.t('js.error.connection_error');
                } else {
                    this.uploadError = res.errorMessage;
                    this.uploadTokenValidated = false;
                }
            },

            async loadUploadOqModels() {
                if (this.uploadModelsLoading) return;
                this.uploadModelsLoading = true;
                this.uploadModelsError = '';
                try {
                    const { ok, data } = await this._apiJson('/admin/api/upload/oq-models', {
                        redirectOn401: false,
                        errorField: 'uploadModelsError',
                        fallbackErrorKey: 'js.error.load_upload_models_failed',
                    });
                    if (ok) {
                        this.uploadModelsError = '';
                        this.uploadOqModels = data.oq_models || [];
                        this.uploadAllModels = data.all_models || [];
                        this.uploadOqModelsLoaded = true;
                    }
                } finally {
                    this.uploadModelsLoading = false;
                }
            },

            openUploadModal(model) {
                this.uploadModalModelPath = model.path;
                this.uploadModalModelName = model.name;
                this.uploadModalRepoId = (this.uploadHfNamespace || this.uploadHfUsername) + '/' + model.name;
                this.uploadReadmeSource = '';
                this.uploadAutoReadme = true;
                this.uploadRedownloadNotice = false;
                this.uploadPrivate = false;
                this.uploadStarting = false;
                this.uploadModalOpen = true;
            },

            async startUpload() {
                if (!this.uploadModalRepoId || this.uploadStarting) return;
                this.uploadStarting = true;
                this.uploadError = '';
                try {
                    const { ok } = await this._apiJson('/admin/api/upload/start', {
                        method: 'POST',
                        body: {
                            model_path: this.uploadModalModelPath,
                            repo_id: this.uploadModalRepoId,
                            readme_source_path: this.uploadReadmeSource,
                            auto_readme: this.uploadAutoReadme,
                            redownload_notice: this.uploadRedownloadNotice && this.uploadReadmeSource === '',
                            private: this.uploadPrivate,
                        },
                        errorField: 'uploadError',
                        fallbackErrorKey: 'js.error.start_upload_failed',
                        redirectOn401: false,
                    });
                    if (ok) {
                        this.uploadModalOpen = false;
                        this.uploadSuccess = window.t('models.uploader.upload_queued').replace('{name}', this.uploadModalModelName);
                        await this.loadUploadTasks();
                        this.startUploadRefresh();
                        setTimeout(() => { this.uploadSuccess = ''; }, 5000);
                    }
                } finally {
                    this.uploadStarting = false;
                }
            },

            async loadUploadTasks() {
                const { ok, data } = await this._apiJson('/admin/api/upload/tasks', {
                    redirectOn401: false,
                    errorField: 'uploadTasksError',
                    fallbackErrorKey: 'js.error.load_upload_tasks_failed',
                });
                if (!ok) return;
                this.uploadTasksError = '';
                this.uploadTasks = data.tasks || [];
                if (!this.uploadTasks.some(t => ['pending', 'uploading'].includes(t.status))) {
                    this.stopUploadRefresh();
                }
            },

            async cancelUploadTask(taskId) {
                if (this.uploadBusyTasks[taskId]) return;
                this.uploadError = '';
                this.uploadBusyTasks = { ...this.uploadBusyTasks, [taskId]: true };
                try {
                    const { ok } = await this._apiJson(`/admin/api/upload/cancel/${taskId}`, {
                        method: 'POST',
                        redirectOn401: false,
                        errorField: 'uploadError',
                        fallbackErrorKey: 'js.error.cancel_upload_task_failed',
                        alertError: true,
                    });
                    if (ok) await this.loadUploadTasks();
                } finally {
                    const next = { ...this.uploadBusyTasks };
                    delete next[taskId];
                    this.uploadBusyTasks = next;
                }
            },

            async removeUploadTask(taskId) {
                if (this.uploadBusyTasks[taskId]) return;
                this.uploadError = '';
                this.uploadBusyTasks = { ...this.uploadBusyTasks, [taskId]: true };
                try {
                    const { ok } = await this._apiJson(`/admin/api/upload/task/${taskId}`, {
                        method: 'DELETE',
                        redirectOn401: false,
                        errorField: 'uploadError',
                        fallbackErrorKey: 'js.error.remove_upload_task_failed',
                        alertError: true,
                    });
                    if (ok) await this.loadUploadTasks();
                } finally {
                    const next = { ...this.uploadBusyTasks };
                    delete next[taskId];
                    this.uploadBusyTasks = next;
                }
            },

            startUploadRefresh() {
                this.stopUploadRefresh();
                if (typeof document !== 'undefined' && document.hidden) return;
                this._uploadRefreshTimer = setInterval(() => {
                    if (typeof document !== 'undefined' && document.hidden) {
                        return;
                    }
                    this.loadUploadTasks();
                }, 2000);
            },

            stopUploadRefresh() {
                if (this._uploadRefreshTimer) {
                    clearInterval(this._uploadRefreshTimer);
                    this._uploadRefreshTimer = null;
                }
            },

            formatUploadElapsed(task) {
                return this.formatOQElapsed(task);
            },

            // =================================================================
            // Recommended Models Functions
            // =================================================================

            setTimedError(field, message) {
                if (!this._timedErrorTimers) this._timedErrorTimers = {};
                if (this._timedErrorTimers[field]) {
                    clearTimeout(this._timedErrorTimers[field]);
                    delete this._timedErrorTimers[field];
                }
                this[field] = message;
                if (message) {
                    this._timedErrorTimers[field] = setTimeout(() => {
                        delete this._timedErrorTimers[field];
                        this[field] = '';
                    }, 5000);
                }
            },

            async _fetchHubJson(url, { timeoutMs = 20000, errorField = 'hfError', fallbackErrorKey, timeoutKey, connectKey, headers, onError } = {}) {
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
                const report = onError || ((msg) => this.setTimedError(errorField, msg));
                try {
                    const response = await fetch(url, {
                        signal: controller.signal,
                        ...(headers ? { headers } : {}),
                    });
                    if (response.ok) return await response.json();
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return null;
                    }
                    const data = await response.json().catch(() => ({}));
                    report(data.detail || window.t(fallbackErrorKey), response.status);
                } catch (err) {
                    report(err.name === 'AbortError' ? window.t(timeoutKey) : window.t(connectKey), 0);
                    console.error(`Request failed (${url}):`, err);
                } finally {
                    clearTimeout(timeoutId);
                }
                return null;
            },

            async _loadHubRecommended(kind, url, { timeoutMs, onLoaded } = {}) {
                this[`${kind}RecommendedLoading`] = true;
                try {
                    const data = await this._fetchHubJson(url, {
                        ...(timeoutMs ? { timeoutMs } : {}),
                        errorField: `${kind}Error`,
                        fallbackErrorKey: 'js.error.load_recommended_failed',
                        timeoutKey: `js.error.${kind}_timeout`,
                        connectKey: `js.error.${kind}_connect_failed`,
                    });
                    if (!data) return;
                    this[`${kind}Recommended`] = onLoaded ? onLoaded(data) : data;
                    this[`${kind}RecommendedLoaded`] = true;
                    this[`${kind}Page`].trending = 1;
                    this[`${kind}Page`].popular = 1;
                } finally {
                    this[`${kind}RecommendedLoading`] = false;
                }
            },

            async loadRecommendedModels() {
                return this._loadHubRecommended('hf', `/admin/api/hf/recommended?model_format=${this.hfModelFormat}`, {
                    timeoutMs: 15000,
                    onLoaded: (data) => {
                        this.hfTokenInvalid = !!data.hf_token_invalid;
                        this.hfTableSort = 'rank';
                        this.hfTableSortDir = 'asc';
                        return {
                            trending: (data.trending || []).map((m, i) => ({ ...m, rank: i + 1 })),
                            popular: (data.popular || []).map((m, i) => ({ ...m, rank: i + 1 })),
                        };
                    },
                });
            },

            // The GGUF model files a task fetches, shown beside its repo.
            taskGgufFiles(task) {
                return (task.gguf_files || []).join(', ');
            },

            // The model ID a finished download serves under.
            taskModelId(task) {
                return task.gguf_model_id || task.repo_id.split('/').pop();
            },

            // Every download picks its files in the detail modal first.
            downloadRecommended(repoId) {
                this.openModelDetail(repoId, 'files');
            },

            isModelDownloaded(repoId) {
                if (!repoId) return false;
                const wanted = repoId.toLowerCase();
                const matches = item => item.repo_id?.toLowerCase() === wanted;
                // A cancelled or failed download keeps its finished files for resume.
                const unfinished = [this.hfTasks, this.msTasks].some(tasks => {
                    const latest = tasks.findLast(matches);
                    return latest && latest.status !== 'completed';
                });
                return !unfinished && this.hfModels.some(matches);
            },

            // =================================================================
            // First-run banner
            // =================================================================

            get hasUserModels() {
                return this.models.some(m => !m.virtual && !m.is_helper);
            },

            get onboardingTask() {
                return this.hfTasks.find(t => t.status === 'pending' || t.status === 'downloading') || null;
            },

            get onboardingState() {
                if (!this.onboardingStartedEmpty) return null;
                if (this.onboardingTask) return 'downloading';
                if (this.hasUserModels) return this.onboardingReadyDismissed ? null : 'ready';
                return this.onboardingDismissed ? null : 'first';
            },

            get onboardingReadyName() {
                const model = this.models.find(m => !m.virtual && !m.is_helper);
                return model ? (model.display_name || model.id) : '';
            },

            // =================================================================
            // Recommended models (hardware-aware oQ picks)
            // =================================================================

            async loadRecommendations(force = false) {
                if (this.recommendationsLoading || (this.recommendations && !force)) return;
                this.recommendationsLoading = true;
                this.recommendationsError = '';
                try {
                    const res = await this._apiJson('/admin/api/hf/recommendations', {
                        fallbackErrorKey: 'models.recommend.error',
                    });
                    if (res.redirected) return;
                    if (res.ok) {
                        this.recommendations = res.data;
                    } else {
                        if (res.error) console.error('Failed to load recommendations:', res.error);
                        this.recommendationsError = res.error ? window.t('models.recommend.error') : res.errorMessage;
                    }
                } finally {
                    this.recommendationsLoading = false;
                }
            },

            recGB(bytes) {
                const gb = (bytes || 0) / 1024 ** 3;
                return (gb >= 100 ? Math.round(gb) : gb.toFixed(1)) + ' GB';
            },

            recContext(tokens) {
                if (tokens >= 1024 * 1024) return Math.round(tokens / (1024 * 1024)) + 'M';
                return Math.round(tokens / 1024) + 'K';
            },

            recParams(count) {
                const b = count / 1e9;
                return (b >= 10 ? Math.round(b) : b.toFixed(1)) + 'B';
            },

            recArch(item) {
                if (!item.moe) {
                    return window.t('models.recommend.arch.dense').replace('{total}', this.recParams(item.total_params));
                }
                return window.t('models.recommend.arch.moe')
                    .replace('{total}', this.recParams(item.total_params))
                    .replace('{active}', this.recParams(item.active_params));
            },

            recDownloadsText(item) {
                return window.t('models.recommend.meta.downloads').replace('{count}', this.formatDownloads(item.downloads));
            },

            recDots(level) {
                return [1, 2, 3, 4, 5].map(i => (i <= level ? 'full' : (i - 0.5 === level ? 'half' : 'empty')));
            },

            // Share of the budget a row's weights take. Unlock rows use the raised budget.
            recMemoryShare(item) {
                const scenarios = this.recommendations.memory.scenarios;
                const usable = (item.kind ? scenarios.both : scenarios.now).usable_bytes;
                return usable > 0 ? Math.min(100, Math.round(item.resident_bytes / usable * 100)) : 100;
            },

            // Roomy, getting full, tight.
            recMemoryBarClass(item) {
                const share = this.recMemoryShare(item);
                if (share >= 85) return 'bg-red-400';
                if (share >= 60) return 'bg-orange-300';
                return 'bg-emerald-400';
            },

            recSpeedVs(item) {
                const ratio = item.relative_speed;
                const fmt = r => (r >= 10 ? r.toFixed(0) : r.toFixed(1));
                if (ratio > 1.1) {
                    return window.t('models.recommend.relative.faster')
                        .replace('{ratio}', fmt(ratio)).replace('{name}', item.base_name);
                }
                if (ratio < 0.9) {
                    return window.t('models.recommend.relative.slower')
                        .replace('{ratio}', fmt(1 / ratio)).replace('{name}', item.base_name);
                }
                return window.t('models.recommend.relative.similar').replace('{name}', item.base_name);
            },

            recNote(group, item) {
                if (group === 'bigger') {
                    return window.t('models.recommend.note.bigger')
                        .replace('{total}', this.recParams(item.total_params)).replace('{speed}', this.recSpeedVs(item));
                }
                if (group === 'precise') {
                    return window.t('models.recommend.note.precise').replace('{speed}', this.recSpeedVs(item));
                }
                if (group === 'faster') {
                    return window.t('models.recommend.note.faster').replace('{speed}', this.recSpeedVs(item));
                }
                if (item.kind === 'table_in_memory') {
                    return window.t('models.recommend.note.table_in_memory').replace('{speed}', this.recSpeedVs(item));
                }
                const best = this.recommendations.sections.best;
                const smartest = Math.max(...best.map(b => b.smarts), -Infinity);
                return window.t(item.smarts > smartest
                    ? 'models.recommend.note.smarter_than_best'
                    : 'models.recommend.note.larger_build');
            },

            recBiggerEmptyText() {
                const best = this.recommendations.sections.best;
                const smartest = Math.max(...best.map(b => b.smarts), -Infinity);
                const names = this.recommendations.sections.unlock
                    .filter(u => u.kind === 'fits' && u.smarts > smartest && !best.some(b => b.name === u.name))
                    .map(u => `${u.name} ${u.quant_label || ('oQ' + u.level + 'e')}`);
                if (!names.length) return window.t('models.recommend.bigger.empty');
                return window.t('models.recommend.bigger.empty_unlock').replace('{models}', names.join(', '));
            },

            recTask(repoId) {
                const wanted = repoId.toLowerCase();
                return this.hfTasks.findLast(t => t.repo_id?.toLowerCase() === wanted);
            },

            recState(repoId) {
                const task = this.recTask(repoId);
                if (task && (task.status === 'pending' || task.status === 'downloading')) return 'downloading';
                return this.isModelDownloaded(repoId) ? 'downloaded' : 'idle';
            },

            recDiskShort(item) {
                const free = this.recommendations?.disk?.free_bytes || 0;
                return free > 0 && item.download_bytes > free;
            },

            recChipLine() {
                const device = this.recommendations.device;
                if (!device.gpu_cores) return device.chip;
                return device.chip + ' · ' + window.t('models.recommend.gpu_cores').replace('{cores}', device.gpu_cores);
            },

            recMemoryLine() {
                return window.t('models.recommend.memory_line')
                    .replace('{memory}', this.recGB(this.recommendations.memory.total_bytes))
                    .replace('{bandwidth}', this.recommendations.device.bandwidth_gbps);
            },

            recGpuLimitText() {
                const memory = this.recommendations.memory;
                const key = memory.wired_limit_set ? 'models.recommend.chip.gpu_limit_set' : 'models.recommend.chip.gpu_limit_default';
                return window.t(key).replace('{size}', this.recGB(memory.scenarios.now.metal_cap_bytes));
            },

            // Total RAM split into what models get and what holds them back.
            recMemorySegments() {
                const memory = this.recommendations.memory;
                const now = memory.scenarios.now;
                return [
                    { key: 'usable', bytes: now.usable_bytes, cls: 'bg-emerald-500', label: 'models.recommend.bar.usable' },
                    { key: 'headroom', bytes: now.ceiling_bytes - now.usable_bytes, cls: 'bg-emerald-500/30', label: 'models.recommend.bar.headroom' },
                    { key: 'gpu', bytes: memory.static_ceiling_bytes - now.ceiling_bytes, cls: 'bg-amber-500/40', label: 'models.recommend.bar.gpu_limit' },
                    // A custom memory guard ceiling below what the tier reserve allows.
                    { key: 'custom', bytes: memory.total_bytes - memory.reserve_bytes - memory.static_ceiling_bytes, cls: 'bg-neutral-200', label: 'models.recommend.bar.custom_limit' },
                    { key: 'reserve', bytes: memory.reserve_bytes, cls: 'bg-neutral-300', label: 'models.recommend.bar.reserve' },
                ]
                    .filter(segment => segment.bytes > 64 * 1024 ** 2)
                    .map(segment => ({ ...segment, percent: segment.bytes / memory.total_bytes * 100 }));
            },

            recUnlockOpen() {
                if (this.recommendationsUnlockOpen !== null) return this.recommendationsUnlockOpen;
                return (this.recommendations?.memory?.total_bytes || 0) > 16 * 1024 ** 3;
            },

            recUnlockGain(key) {
                const scenarios = this.recommendations.memory.scenarios;
                const gain = scenarios[key].usable_bytes - scenarios.now.usable_bytes;
                return gain > 256 * 1024 ** 2 ? gain : 0;
            },

            recAggressiveReserve() {
                return this.recommendations.memory.aggressive_reserve_bytes;
            },

            recMetalPercent() {
                const memory = this.recommendations.memory;
                return Math.round(memory.scenarios.now.metal_cap_bytes / memory.total_bytes * 100);
            },

            recWiredCommand() {
                const memory = this.recommendations.memory;
                const mb = memory.suggested_wired_limit_mb;
                if (!memory.guard_enabled || mb * 1024 ** 2 <= memory.scenarios.now.metal_cap_bytes) return '';
                return `sudo sysctl iogpu.wired_limit_mb=${mb}`;
            },

            recUnlockSummary() {
                const memory = this.recommendations.memory;
                const both = memory.scenarios.both;
                return window.t('models.recommend.unlock.summary')
                    .replace('{usable}', this.recGB(both.usable_bytes))
                    .replace('{now}', this.recGB(memory.scenarios.now.usable_bytes))
                    .replace('{free}', this.recGB(memory.total_bytes - both.ceiling_bytes));
            },

            async recSetAggressive() {
                this.recommendationsApplying = true;
                try {
                    const res = await this._postGlobalSetting(
                        { memory_guard_tier: 'aggressive' },
                        { redirectOn401: true, fallbackErrorKey: 'models.recommend.error' },
                    );
                    if (res.redirected) return;
                    if (res.ok) {
                        this.globalSettings.memory.memory_guard_tier = 'aggressive';
                        await this.loadGlobalSettings();
                        await this.loadRecommendations(true);
                    } else if (res.error) {
                        console.error('Failed to switch the memory guard tier:', res.error);
                        const msg = window.t('models.recommend.error');
                        this.hfError = msg;
                        window.omlxToast?.('error', msg);
                    } else {
                        this.hfError = res.errorMessage;
                    }
                } finally {
                    this.recommendationsApplying = false;
                }
            },

            getUsableMemoryBudgetBytes() {
                const usable = this.globalSettings.system?.usable_memory_bytes || 0;
                if (usable > 0) return usable;
                const total = this.globalSettings.system?.total_memory_bytes || 0;
                return total > 0 ? Math.floor(total * 0.75) : 0;
            },

            estimateModelMemoryBytes(sizeBytes) {
                if (!(sizeBytes > 0)) return 0;
                // 5% weight/allocator overhead plus a conservative 512 MiB 8K KV cache allowance.
                return Math.round(sizeBytes * 1.05) + 512 * 1024 * 1024;
            },

            getMemoryFitStatus(sizeBytes) {
                if (!(sizeBytes > 0)) return 'unknown';
                const usableBytes = this.getUsableMemoryBudgetBytes();
                if (!(usableBytes > 0)) return 'unknown';
                const ratio = this.estimateModelMemoryBytes(sizeBytes) / usableBytes;
                if (ratio > 1.0) return 'danger';
                if (ratio > 0.80) return 'warning';
                return 'safe';
            },

            getMemoryFitTooltip(sizeBytes) {
                if (!(sizeBytes > 0)) return '';
                const usableBytes = this.getUsableMemoryBudgetBytes();
                if (!(usableBytes > 0)) return '';
                const estimated = this.recGB(this.estimateModelMemoryBytes(sizeBytes));
                const usable = this.recGB(usableBytes);
                if (this.globalSettings.system?.memory_binding_limit === 'metal') {
                    return window.t('models.browse.fit_tooltip_metal')
                        .replace('{estimated}', estimated)
                        .replace('{usable}', usable);
                }
                const tier = this.globalSettings.memory?.memory_guard_tier || 'balanced';
                return window.t('models.browse.fit_tooltip_guard')
                    .replace('{estimated}', estimated)
                    .replace('{usable}', usable)
                    .replace('{tier}', tier);
            },

            getBrowseMemoryLabel() {
                const system = this.globalSettings.system || {};
                if (system.usable_memory_bytes > 0 && system.total_memory) {
                    const usable = system.usable_memory_formatted || this.recGB(system.usable_memory_bytes);
                    return window.t('models.browse.usable_system_suffix')
                        .replace('{usable}', usable)
                        .replace('{total}', system.total_memory);
                }
                if (system.total_memory) {
                    return window.t('models.browse.system_suffix').replace('{memory}', system.total_memory);
                }
                return '';
            },

            formatDownloads(count) {
                const compact = window.omlxCount?.eastAsian?.(count);
                if (compact != null) return compact;
                if (count >= 1000000) return (count / 1000000).toFixed(1) + 'M';
                if (count >= 1000) return (count / 1000).toFixed(1) + 'K';
                return count.toString();
            },

            // Table sort helpers for Browse Models
            sortModels(list) {
                const sortBy = this.hfTableSort;
                const dir = this.hfTableSortDir === 'asc' ? 1 : -1;
                return [...list].sort((a, b) => {
                    if (sortBy === 'rank') {
                        return dir * ((a.rank || 0) - (b.rank || 0));
                    } else if (sortBy === 'name') {
                        return dir * (a.name || '').localeCompare(b.name || '');
                    } else if (sortBy === 'downloads') {
                        return dir * ((a.downloads || 0) - (b.downloads || 0));
                    } else if (sortBy === 'likes') {
                        return dir * ((a.likes || 0) - (b.likes || 0));
                    } else if (sortBy === 'size') {
                        return dir * ((a.size || 0) - (b.size || 0));
                    } else if (sortBy === 'params') {
                        return dir * ((a.params || 0) - (b.params || 0));
                    }
                    return 0;
                });
            },

            toggleTableSort(column) {
                if (this.hfTableSort === column) {
                    this.hfTableSortDir = this.hfTableSortDir === 'asc' ? 'desc' : 'asc';
                } else {
                    this.hfTableSort = column;
                    // Name and rank read more naturally as ascending by default
                    this.hfTableSortDir = (column === 'name' || column === 'rank') ? 'asc' : 'desc';
                }
            },

            syncTableSortToDropdown() {
                const map = {
                    largest:      { col: 'size',      dir: 'desc' },
                    smallest:     { col: 'size',      dir: 'asc'  },
                    most_params:  { col: 'params',    dir: 'desc' },
                    least_params: { col: 'params',    dir: 'asc'  },
                    downloads:    { col: 'downloads', dir: 'desc' },
                    trending:     { col: 'downloads', dir: 'desc' },
                    created:      { col: 'downloads', dir: 'desc' },
                    updated:      { col: 'downloads', dir: 'desc' },
                };
                const m = map[this.hfSearchSort];
                if (m) {
                    this.hfTableSort = m.col;
                    this.hfTableSortDir = m.dir;
                }
            },

            // Shared hub pagination, search, history, and detail helpers
            _getHubTabList(kind, tab) {
                if (tab === 'trending') return this[`${kind}Recommended`].trending || [];
                if (tab === 'popular') return this[`${kind}Recommended`].popular || [];
                return this[`${kind}SearchResults`] || [];
            },

            _getHubPagedModels(kind, tab, { sort = false } = {}) {
                const page = this[`${kind}Page`][tab] || 1;
                const size = this[`${kind}PageSize`];
                const list = this._getHubTabList(kind, tab);
                const items = sort ? this.sortModels(list) : list;
                return items.slice((page - 1) * size, page * size);
            },

            _getHubTotalPages(kind, tab) {
                const total = this._getHubTabList(kind, tab).length;
                const maxPages = tab === 'search' ? 10 : 5;
                return Math.min(Math.ceil(total / this[`${kind}PageSize`]), maxPages);
            },

            _setHubPage(kind, tab, page) {
                this[`${kind}Page`][tab] = page;
            },

            async _searchHubModels(kind, { buildParams, timeoutMs, beforeFetch, onLoaded } = {}) {
                const query = this[`${kind}SearchQuery`].trim();
                if (!query) return;
                this[`${kind}SearchLoading`] = true;
                this[`${kind}RecommendedTab`] = 'search';
                this[`${kind}Page`].search = 1;
                if (beforeFetch) beforeFetch();
                try {
                    const params = buildParams();
                    const data = await this._fetchHubJson(`/admin/api/${kind}/search?${params}`, {
                        ...(timeoutMs ? { timeoutMs } : {}),
                        errorField: `${kind}Error`,
                        fallbackErrorKey: 'js.error.search_failed',
                        timeoutKey: `js.error.${kind}_timeout`,
                        connectKey: `js.error.${kind}_connect_failed`,
                    });
                    if (!data) return;
                    if (onLoaded) onLoaded(data);
                    this[`${kind}SearchResults`] = data.models || [];
                    this[`${kind}SearchLoaded`] = true;
                    this._addHubSearchHistory(kind, query);
                } finally {
                    this[`${kind}SearchLoading`] = false;
                }
            },

            _debounceHubSearch(kind) {
                const timerKey = `${kind}SearchDebounceTimer`;
                clearTimeout(this[timerKey]);
                if (!this[`${kind}SearchQuery`].trim()) return;
                const searchFn = kind === 'hf' ? 'searchHFModels' : 'searchMSModels';
                this[timerKey] = setTimeout(() => this[searchFn](), 500);
            },

            _immediateHubSearch(kind) {
                clearTimeout(this[`${kind}SearchDebounceTimer`]);
                this[`${kind}SearchHistoryOpen`] = false;
                this[kind === 'hf' ? 'searchHFModels' : 'searchMSModels']();
            },

            _addHubSearchHistory(kind, query) {
                const key = `${kind}SearchHistory`;
                const history = [query, ...this[key].filter(h => h !== query)].slice(0, 5);
                this[key] = history;
                localStorage.setItem(key, JSON.stringify(history));
            },

            _selectHubSearchHistory(kind, query) {
                this[`${kind}SearchQuery`] = query;
                this._immediateHubSearch(kind);
            },

            _closeHubSearchHistory(kind) {
                setTimeout(() => { this[`${kind}SearchHistoryOpen`] = false; }, 150);
            },

            async _openHubModelDetail(kind, repoId, { paramName, timeoutMs, headers, beforeFetch, onError, onLoaded } = {}) {
                this[`${kind}ModelDetailLoading`] = true;
                this[`${kind}ModelDetail`] = null;
                if (beforeFetch) beforeFetch();
                try {
                    const params = new URLSearchParams({ [paramName]: repoId });
                    const data = await this._fetchHubJson(`/admin/api/${kind}/model-info?${params}`, {
                        ...(timeoutMs ? { timeoutMs } : {}),
                        ...(onError ? { onError } : { errorField: `${kind}Error` }),
                        fallbackErrorKey: 'js.error.fetch_model_info_failed',
                        timeoutKey: `js.error.${kind}_timeout`,
                        connectKey: `js.error.${kind}_connect_failed`,
                        ...(headers ? { headers } : {}),
                    });
                    if (data) {
                        this[`${kind}ModelDetail`] = data;
                        if (onLoaded) onLoaded(data);
                    }
                } finally {
                    this[`${kind}ModelDetailLoading`] = false;
                }
            },

            // Pagination helpers
            getPagedModels(tab) { return this._getHubPagedModels('hf', tab, { sort: true }); },

            getTotalPages(tab) { return this._getHubTotalPages('hf', tab); },

            setPage(tab, page) { this._setHubPage('hf', tab, page); },

            // Search
            async searchHFModels() {
                return this._searchHubModels('hf', {
                    timeoutMs: 15000,
                    beforeFetch: () => this.syncTableSortToDropdown(),
                    buildParams: () => {
                        const params = new URLSearchParams({
                            q: this.hfSearchQuery,
                            sort: this.hfSearchSort,
                            limit: '100',
                            model_format: this.hfModelFormat,
                        });
                        const GIB = 1024 * 1024 * 1024;
                        if (this.hfSearchMinParams) params.set('min_params', (parseFloat(this.hfSearchMinParams) * 1e9).toString());
                        if (this.hfSearchMaxParams) params.set('max_params', (parseFloat(this.hfSearchMaxParams) * 1e9).toString());
                        if (this.hfSearchMaxSize) params.set('max_size', (parseFloat(this.hfSearchMaxSize) * GIB).toString());
                        if (this.hfSearchMinSize) params.set('min_size', (parseFloat(this.hfSearchMinSize) * GIB).toString());
                        if (this.hfSearchCapabilities.length > 0) params.set('capabilities', this.hfSearchCapabilities.join(','));
                        if (this.hfSearchSort === 'largest') {
                            params.set('sort_by_size', 'true');
                            params.set('sort_ascending', 'false');
                        } else if (this.hfSearchSort === 'smallest') {
                            params.set('sort_by_size', 'true');
                            params.set('sort_ascending', 'true');
                        }
                        return params;
                    },
                    onLoaded: (data) => { this.hfTokenInvalid = !!data.hf_token_invalid; },
                });
            },

            toggleHFSearchCapability(cap) {
                if (this.hfSearchCapabilities.includes(cap)) {
                    this.hfSearchCapabilities = this.hfSearchCapabilities.filter(c => c !== cap);
                } else {
                    this.hfSearchCapabilities = [...this.hfSearchCapabilities, cap];
                }
                if (this.hfSearchQuery.trim()) this.debounceSearch();
            },

            capabilityLabel(cap) {
                const key = `models.capability.${cap}`;
                const label = window.t(key);
                return label && label !== key ? label : cap;
            },

            capabilityBadgeClass(cap) {
                const classes = {
                    vision: 'bg-sky-50 text-sky-700 border-sky-200',
                    tools: 'bg-teal-50 text-teal-700 border-teal-200',
                    reasoning: 'bg-violet-50 text-violet-700 border-violet-200',
                    embedding: 'bg-amber-50 text-amber-700 border-amber-200',
                };
                return classes[cap] || 'bg-neutral-100 text-neutral-600 border-neutral-200';
            },

            clearHFSearchFilters() {
                this.hfSearchMinParams = '';
                this.hfSearchMaxParams = '';
                this.hfSearchMaxSize = '';
                this.hfSearchMinSize = '';
                this.hfSearchCapabilities = [];
                if (this.hfSearchQuery.trim()) this.immediateSearch();
            },

            debounceSearch() { this._debounceHubSearch('hf'); },

            immediateSearch() { this._immediateHubSearch('hf'); },

            // Search history
            addSearchHistory(query) { this._addHubSearchHistory('hf', query); },

            selectSearchHistory(query) { this._selectHubSearchHistory('hf', query); },

            closeSearchHistory() { this._closeHubSearchHistory('hf'); },

            // Model detail modal
            async openModelDetail(repoId, tab = 'card') {
                const token = this.hfToken.trim();
                return this._openHubModelDetail('hf', repoId, {
                    paramName: 'repo_id',
                    timeoutMs: 15000,
                    headers: token ? { 'x-hf-token': token } : undefined,
                    beforeFetch: () => {
                        this.hfDetailTab = tab;
                        this.hfSelectedFiles = {};
                    },
                    onError: (message, status) => {
                        if (status === 403) {
                            this.hfDetailTab = 'files';
                            this.hfModelDetail = { repo_id: repoId, files: [], tags: [], layout: 'other',
                                                   downloads: 0, likes: 0, download_all_size: 0,
                                                   unavailable: message, gated: true };
                            return;
                        }
                        if (tab !== 'files') {
                            this.setTimedError('hfError', message);
                            return;
                        }
                        this.hfModelDetail = { repo_id: repoId, files: [], tags: [], layout: 'other',
                                               downloads: 0, likes: 0, download_all_size: 0,
                                               unavailable: message };
                    },
                    onLoaded: () => this.resetHfSelection(),
                });
            },

            async retryGatedModelDetail() {
                const repoId = this.hfModelDetail?.repo_id;
                const token = this.hfToken.trim();
                if (!repoId || !token) return;
                await this.openModelDetail(repoId, 'files');
                if (this.hfModelDetail && !this.hfModelDetail.gated && !this.hfModelDetail.unavailable && this.hfSaveTokenToSettings) {
                    await this.saveHfToken(token);
                    this.hfSaveTokenToSettings = false;
                }
            },

            closeModelDetail() {
                this.hfModelDetail = null;
                this.hfModelDetailLoading = false;
                this.hfSaveTokenToSettings = false;
                this.msModelDetail = null;
                this.msModelDetailLoading = false;
            },

            // A selection starts from what "download all" fetches (nothing for GGUF repos) and changed local files.
            resetHfSelection() {
                const picked = {};
                for (const file of this.hfModelDetail?.files || []) {
                    if ((file.preselected || file.outdated) && !file.local) picked[file.name] = true;
                }
                this.hfSelectedFiles = picked;
            },

            isHfFileLocked(file) {
                return file.local || (file.required && file.kind !== 'weights');
            },

            isHfFileSelected(file) {
                return !file.local && (this.isHfFileLocked(file) || !!this.hfSelectedFiles[file.name]);
            },

            hfSkipsRequired() {
                return (this.hfModelDetail?.files || [])
                    .some(file => file.required && !file.local && !this.isHfFileSelected(file));
            },

            hfLacksWeights() {
                return (this.hfModelDetail?.files || [])
                    .some(file => file.required && file.kind === 'weights' && !file.local && !file.outdated);
            },

            // A split GGUF's parts toggle together; a GGUF brings its vision projector.
            toggleHfFile(file) {
                if (this.isHfFileLocked(file)) return;
                const files = this.hfModelDetail.files;
                const on = !this.hfSelectedFiles[file.name];
                const picked = { ...this.hfSelectedFiles };
                const members = file.group ? files.filter(f => f.group === file.group) : [file];
                for (const member of members) {
                    if (!member.local) picked[member.name] = on;
                }
                const projector = on && file.mmproj && files.find(f => f.name === file.mmproj);
                if (projector && !projector.local) picked[projector.name] = true;
                this.hfSelectedFiles = picked;
            },

            hfSelectedNames() {
                return (this.hfModelDetail?.files || [])
                    .filter(file => this.isHfFileSelected(file))
                    .map(file => file.name);
            },

            // A downloaded checkpoint with Hub changes offers Update instead of the download buttons.
            hfShowsUpdate() {
                const detail = this.hfModelDetail;
                return !!(detail && !detail.unsupported_reason && detail.layout !== 'gguf'
                    && detail.update_files?.length && this.isModelDownloaded(detail.repo_id));
            },

            hfUpdateNames() {
                const names = new Set(this.hfModelDetail?.update_files || []);
                return this.hfSelectedNames().filter(name => names.has(name));
            },

            hfUpdateSize() {
                const names = new Set(this.hfUpdateNames());
                return (this.hfModelDetail?.files || [])
                    .filter(file => names.has(file.name))
                    .reduce((total, file) => total + (file.size || 0), 0);
            },

            hfSelectionSize() {
                return (this.hfModelDetail?.files || [])
                    .filter(file => this.isHfFileSelected(file))
                    .reduce((total, file) => total + (file.size || 0), 0);
            },

            // A split GGUF loads as one model: size the whole set.
            hfFileSize(file) {
                if (!file.group) return file.size || 0;
                return this.hfModelDetail.files
                    .filter(f => f.group === file.group)
                    .reduce((total, f) => total + (f.size || 0), 0);
            },

            // What "download all" still has to fetch: its files not downloaded yet.
            hfDownloadAllSize() {
                return this.hfModelDetail?.download_all_size || 0;
            },

            fitsDisk(bytes, diskFree) {
                if (diskFree == null || !bytes || bytes <= 0) return true;
                if (diskFree <= 0) return false;
                return Math.ceil(bytes * 1.05) <= diskFree;
            },

            hfFitsDisk(bytes) {
                return this.fitsDisk(bytes, this.hfModelDetail?.disk_free);
            },

            msFitsDisk(bytes) {
                return this.fitsDisk(bytes, this.msModelDetail?.disk_free);
            },

            formatFileSize(bytes) {
                if (!bytes) return '';
                if (bytes < 1024) return bytes + ' B';
                if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
                if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
                return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
            },

            // =================================================================
            // ModelScope Downloader Functions
            // =================================================================

            async initMsDownloader() {
                if (this.msAvailable !== null) return;
                try {
                    const response = await fetch('/admin/api/ms/status');
                    if (response.ok) {
                        const data = await response.json();
                        if (typeof data.available === 'boolean') this.msAvailable = data.available;
                    }
                } catch (err) {
                    console.error('Failed to check MS status:', err);
                }
                if (this.msAvailable !== false) {
                    await this.loadMSTasks();
                }
            },

            async startMSDownload() {
                let repoId = this.msRepoId.trim();
                if (!repoId) return;

                // Default owner to mlx-community if not specified
                if (!repoId.includes('/')) {
                    repoId = 'mlx-community/' + repoId;
                }

                await this._submitHubDownload('ms', {
                    repoId,
                    timeoutMs: 20000,
                    body: {
                        model_id: repoId,
                        ms_token: this.msToken || '',
                    },
                    onSuccess: () => {
                        this.msRepoId = '';
                    },
                });
            },

            async loadMSTasks() { return this._loadHubTasks('ms'); },

            async pauseMSDownload(taskId) {
                return this._hubTaskAction('ms', 'POST', `pause/${taskId}`);
            },

            async resumeMSDownload(taskId) {
                return this._hubTaskAction('ms', 'POST', `resume/${taskId}`, {
                    refresh: true,
                    retryError: true,
                    body: { ms_token: this.msToken || '' },
                });
            },

            async cancelMSDownload(taskId) {
                return this._hubTaskAction('ms', 'POST', `cancel/${taskId}`);
            },

            async retryMSDownload(taskId) {
                return this._hubTaskAction('ms', 'POST', `retry/${taskId}`, {
                    refresh: true,
                    retryError: true,
                    body: { ms_token: this.msToken || null },
                });
            },

            async removeMSTask(taskId, deleteFiles = false) {
                this.queueRemoveMenuTaskId = null;
                const qs = deleteFiles ? '?delete_files=true' : '';
                return this._hubTaskAction('ms', 'DELETE', `task/${taskId}${qs}`, { showError: deleteFiles });
            },

            startMSRefresh() { this._startHubRefresh('ms'); },

            stopMSRefresh() { this._stopHubRefresh('ms'); },

            downloadMsModel(repoId) {
                this.msRepoId = repoId;
                this.startMSDownload();
            },

            // MS Recommended models
            async loadMsRecommendedModels() {
                return this._loadHubRecommended('ms', `/admin/api/ms/recommended?mlx_only=${this.msMlxOnly}`);
            },

            // MS Pagination helpers
            getMsPagedModels(tab) { return this._getHubPagedModels('ms', tab); },

            getMsTotalPages(tab) { return this._getHubTotalPages('ms', tab); },

            setMsPage(tab, page) { this._setHubPage('ms', tab, page); },

            // MS Search
            async searchMSModels() {
                return this._searchHubModels('ms', {
                    buildParams: () => {
                        const params = new URLSearchParams({
                            q: this.msSearchQuery,
                            sort: this.msSearchSort,
                            limit: '50',
                            mlx_only: this.msMlxOnly,
                        });
                        if (this.msSearchCapabilities.length > 0) {
                            params.set('capabilities', this.msSearchCapabilities.join(','));
                        }
                        return params;
                    },
                });
            },

            toggleMSSearchCapability(cap) {
                if (this.msSearchCapabilities.includes(cap)) {
                    this.msSearchCapabilities = this.msSearchCapabilities.filter(c => c !== cap);
                } else {
                    this.msSearchCapabilities = [...this.msSearchCapabilities, cap];
                }
                if (this.msSearchQuery.trim()) this.msDebounceSearch();
            },

            clearMSSearchFilters() {
                this.msSearchCapabilities = [];
                if (this.msSearchQuery.trim()) this.mImmediateSearch();
            },

            mImmediateSearch() { this._immediateHubSearch('ms'); },

            msDebounceSearch() { this._debounceHubSearch('ms'); },

            closeMsSearchHistory() { this._closeHubSearchHistory('ms'); },

            selectMsSearchHistory(item) { this._selectHubSearchHistory('ms', item); },

            // MS Model detail modal
            async openMsModelDetail(repoId) {
                return this._openHubModelDetail('ms', repoId, { paramName: 'model_id' });
            },
        }
    }
