// PR 12 — oQ Quantization DTOs.
//
// Mirrors omlx/admin/oq_manager.py:QuantTask.to_dict (line 79-98) and the
// /admin/api/oq/* responses defined in omlx/admin/routes.py:4881-4992.
//
// The client uses `convertFromSnakeCase` so snake_case server keys map to
// camelCase Swift fields automatically (e.g. `output_size_formatted` →
// `outputSizeFormatted`).

import Foundation

// MARK: - Model listing

/// One row in the source-model list. Quantizable rows come from
/// `source_models` (added `numLayers`, `numExperts`, `memoryStreaming`); the
/// sensitivity picker pulls from `allModels` (no extra fields needed).
struct OQModelInfo: Codable, Equatable, Sendable, Identifiable {
    let path: String
    let name: String
    let sourceRepoId: String?
    let size: Int64
    let sizeFormatted: String
    let modelType: String
    let isQuantized: Bool
    let isMlxQuantized: Bool?
    let isVlm: Bool
    let hasMtpHeads: Bool
    let hasBundledDspark: Bool?
    let oqhSupported: Bool?
    /// oQh levels must stay below this one (DeepSeek V4.1: 4).
    let oqhMaxLevel: Double?

    // Only populated on `source_models` rows.
    let numLayers: Int?
    let numExperts: Int?
    let memoryStreaming: OQMemoryEstimate?

    var id: String { path }
}

/// Streaming-memory estimate attached to each source model (oq.py:1427).
struct OQMemoryEstimate: Codable, Equatable, Sendable {
    let peakBytes: Int64
    let peakFormatted: String
}

/// Default tuning flags for a GoMLX SymBlock preset from the backend manifest.
struct OQSymPresetDefaults: Codable, Equatable, Sendable {
    let hadamard: Bool
    let mseClip: Bool
    let quantizeExperts: Bool
    let hessianRefine: Bool
    let includeQuantized: Bool
}

/// One GoMLX SymBlock preset entry served by `GET /admin/api/oq/models`.
struct OQSymPresetInfo: Codable, Equatable, Sendable, Identifiable {
    let id: String
    let i18nKey: String
    let sourcePool: String
    let denseBits: Int
    let mlpBits: Int
    let targetBpw: Double?
    let supportsExperts: Bool
    let defaults: OQSymPresetDefaults

    var isHybrid: Bool { sourcePool == "mlx_quantized" }

    /// Fallback preset manifest used when connected to an older server that
    /// omits `sym_presets` from `GET /admin/api/oq/models`.
    static let fallbackManifest: [OQSymPresetInfo] = [
        OQSymPresetInfo(id: "w6s", i18nKey: "models.oq.sym_preset.w6s", sourcePool: "full_precision", denseBits: 6, mlpBits: 6, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "w8s", i18nKey: "models.oq.sym_preset.w8s", sourcePool: "full_precision", denseBits: 8, mlpBits: 8, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "w5n", i18nKey: "models.oq.sym_preset.w5n", sourcePool: "full_precision", denseBits: 5, mlpBits: 5, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "w4s", i18nKey: "models.oq.sym_preset.w4s", sourcePool: "full_precision", denseBits: 4, mlpBits: 4, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "w4n", i18nKey: "models.oq.sym_preset.w4n", sourcePool: "full_precision", denseBits: 14, mlpBits: 14, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "w3n", i18nKey: "models.oq.sym_preset.w3n", sourcePool: "full_precision", denseBits: 3, mlpBits: 3, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "w2n", i18nKey: "models.oq.sym_preset.w2n", sourcePool: "full_precision", denseBits: 2, mlpBits: 2, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "hybrid_w6_w4", i18nKey: "models.oq.sym_preset.hybrid_w6_w4", sourcePool: "full_precision", denseBits: 6, mlpBits: 4, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "hybrid_w8_w4", i18nKey: "models.oq.sym_preset.hybrid_w8_w4", sourcePool: "full_precision", denseBits: 8, mlpBits: 4, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "moe_w6_w4", i18nKey: "models.oq.sym_preset.moe_w6_w4", sourcePool: "full_precision", denseBits: 6, mlpBits: 4, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: true, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "moe_w8_w4", i18nKey: "models.oq.sym_preset.moe_w8_w4", sourcePool: "full_precision", denseBits: 8, mlpBits: 4, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: true, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "dense_w6s", i18nKey: "models.oq.sym_preset.dense_w6s", sourcePool: "mlx_quantized", denseBits: 6, mlpBits: 6, targetBpw: nil, supportsExperts: false, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: true)),
        OQSymPresetInfo(id: "dense_w8s", i18nKey: "models.oq.sym_preset.dense_w8s", sourcePool: "mlx_quantized", denseBits: 8, mlpBits: 8, targetBpw: nil, supportsExperts: false, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: true)),
        OQSymPresetInfo(id: "auto_45", i18nKey: "models.oq.sym_preset.auto_45", sourcePool: "full_precision", denseBits: 6, mlpBits: 4, targetBpw: 4.5, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "auto_47", i18nKey: "models.oq.sym_preset.auto_47", sourcePool: "full_precision", denseBits: 6, mlpBits: 4, targetBpw: 4.71, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "auto_50", i18nKey: "models.oq.sym_preset.auto_50", sourcePool: "full_precision", denseBits: 6, mlpBits: 4, targetBpw: 5.0, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "auto_60", i18nKey: "models.oq.sym_preset.auto_60", sourcePool: "full_precision", denseBits: 6, mlpBits: 6, targetBpw: 6.0, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "v4_2bpw", i18nKey: "models.oq.sym_preset.v4_2bpw", sourcePool: "full_precision", denseBits: 3, mlpBits: 2, targetBpw: 2.45, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "v4_4bpw", i18nKey: "models.oq.sym_preset.v4_4bpw", sourcePool: "full_precision", denseBits: 6, mlpBits: 14, targetBpw: 4.125, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
        OQSymPresetInfo(id: "v4_8bpw", i18nKey: "models.oq.sym_preset.v4_8bpw", sourcePool: "full_precision", denseBits: 8, mlpBits: 8, targetBpw: nil, supportsExperts: true, defaults: OQSymPresetDefaults(hadamard: true, mseClip: true, quantizeExperts: false, hessianRefine: false, includeQuantized: false)),
    ]
}

struct OQModelsResponse: Codable, Sendable {
    let models: [OQModelInfo]
    let allModels: [OQModelInfo]
    let symPresets: [OQSymPresetInfo]?
}

// MARK: - Estimate

/// Response from `GET /admin/api/oq/estimate`. Hardware fit fields are optional
/// so older servers omitting them continue decoding as fit-passing.
struct OQEstimateResponse: Codable, Equatable, Sendable {
    let effectiveBpw: Double
    let outputSizeBytes: Int64
    let outputSizeFormatted: String
    let memoryStreamingFormatted: String?
    let fitsDisk: Bool?
    let fitsRam: Bool?
    let diskFreeBytes: Int64?
    let diskRequiredBytes: Int64?
    let diskFreeFormatted: String?
    let diskRequiredFormatted: String?
    let ramAvailableBytes: Int64?
    let ramRequiredBytes: Int64?
    let ramAvailableFormatted: String?
    let ramRequiredFormatted: String?
    let memoryMode: String?

    init(
        effectiveBpw: Double,
        outputSizeBytes: Int64,
        outputSizeFormatted: String,
        memoryStreamingFormatted: String? = nil,
        fitsDisk: Bool? = nil,
        fitsRam: Bool? = nil,
        diskFreeBytes: Int64? = nil,
        diskRequiredBytes: Int64? = nil,
        diskFreeFormatted: String? = nil,
        diskRequiredFormatted: String? = nil,
        ramAvailableBytes: Int64? = nil,
        ramRequiredBytes: Int64? = nil,
        ramAvailableFormatted: String? = nil,
        ramRequiredFormatted: String? = nil,
        memoryMode: String? = nil
    ) {
        self.effectiveBpw = effectiveBpw
        self.outputSizeBytes = outputSizeBytes
        self.outputSizeFormatted = outputSizeFormatted
        self.memoryStreamingFormatted = memoryStreamingFormatted
        self.fitsDisk = fitsDisk
        self.fitsRam = fitsRam
        self.diskFreeBytes = diskFreeBytes
        self.diskRequiredBytes = diskRequiredBytes
        self.diskFreeFormatted = diskFreeFormatted
        self.diskRequiredFormatted = diskRequiredFormatted
        self.ramAvailableBytes = ramAvailableBytes
        self.ramRequiredBytes = ramRequiredBytes
        self.ramAvailableFormatted = ramAvailableFormatted
        self.ramRequiredFormatted = ramRequiredFormatted
        self.memoryMode = memoryMode
    }

    var effectiveFitsDisk: Bool { fitsDisk ?? true }
    var effectiveFitsRam: Bool { fitsRam ?? true }
    var isFullModelMemory: Bool { memoryMode == "full_model" }

    var hasDiskFitInfo: Bool {
        fitsDisk != nil
            || diskFreeFormatted != nil
            || diskRequiredFormatted != nil
            || diskFreeBytes != nil
            || diskRequiredBytes != nil
    }

    var hasRamFitInfo: Bool {
        fitsRam != nil
            || ramAvailableFormatted != nil
            || ramRequiredFormatted != nil
            || ramAvailableBytes != nil
            || ramRequiredBytes != nil
    }
}

// MARK: - Start quantization

/// Body for `POST /admin/api/oq/start`. Field names match
/// `OQStartRequest` (routes.py:288) and rely on the client's
/// `convertToSnakeCase` encoder.
struct OQStartRequest: Encodable, Sendable {
    let modelPath: String
    let quantFormat: String
    let oqLevel: Double
    let groupSize: Int
    let sensitivityModelPath: String
    let textOnly: Bool
    let dtype: String
    let preserveMtp: Bool
    let preserveNgramTable: Bool
    let enhanced: Bool
    let hadamard: Bool
    let imatrixCachePath: String
    let imatrixReuseCache: Bool
    let imatrixStrict: Bool
    let symPreset: String
    let symMseClip: Bool
    let symQuantizeExperts: Bool
    let symHessianRefine: Bool
    let symIncludeQuantized: Bool
    let allowLowMemory: Bool

    init(
        modelPath: String,
        quantFormat: String = "oq",
        oqLevel: Double,
        groupSize: Int,
        sensitivityModelPath: String,
        textOnly: Bool,
        dtype: String,
        preserveMtp: Bool,
        preserveNgramTable: Bool,
        enhanced: Bool,
        hadamard: Bool,
        imatrixCachePath: String,
        imatrixReuseCache: Bool,
        imatrixStrict: Bool,
        symPreset: String = "w6s",
        symMseClip: Bool = true,
        symQuantizeExperts: Bool = false,
        symHessianRefine: Bool = false,
        symIncludeQuantized: Bool = false,
        allowLowMemory: Bool = false
    ) {
        self.modelPath = modelPath
        self.quantFormat = quantFormat
        self.oqLevel = oqLevel
        self.groupSize = groupSize
        self.sensitivityModelPath = sensitivityModelPath
        self.textOnly = textOnly
        self.dtype = dtype
        self.preserveMtp = preserveMtp
        self.preserveNgramTable = preserveNgramTable
        self.enhanced = enhanced
        self.hadamard = hadamard
        self.imatrixCachePath = imatrixCachePath
        self.imatrixReuseCache = imatrixReuseCache
        self.imatrixStrict = imatrixStrict
        self.symPreset = symPreset
        self.symMseClip = symMseClip
        self.symQuantizeExperts = symQuantizeExperts
        self.symHessianRefine = symHessianRefine
        self.symIncludeQuantized = symIncludeQuantized
        self.allowLowMemory = allowLowMemory
    }
}

struct OQStartResponse: Decodable, Sendable {
    let success: Bool
    let task: OQTaskDTO?
}

// MARK: - Tasks

/// Mirrors `QuantTask.to_dict` (oq_manager.py:79). The `status` field is a
/// string in the JSON; we expose `statusEnum` for callers that switch on it.
struct OQTaskDTO: Codable, Equatable, Sendable, Identifiable {
    let taskId: String
    let modelName: String
    let modelPath: String
    let oqLevel: Double
    let outputName: String
    let outputPath: String
    let status: String
    let progress: Double
    let phase: String
    let error: String
    let createdAt: Double
    let startedAt: Double
    let completedAt: Double
    let sourceSize: Int64
    let outputSize: Int64
    let dtype: String

    var id: String { taskId }

    enum Status: String {
        case pending, loading, quantizing, saving, completed, failed, cancelled
    }

    var statusEnum: Status? { Status(rawValue: status) }

    /// True while the task occupies the quantization slot (and the screen
    /// should keep polling).
    var isActive: Bool {
        switch statusEnum {
        case .pending, .loading, .quantizing, .saving: return true
        default: return false
        }
    }
}

struct OQTasksResponse: Codable, Sendable {
    let tasks: [OQTaskDTO]
}
