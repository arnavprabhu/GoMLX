// Shared memory-fit evaluator for macOS Downloads surfaces.
//
// Mirrors the web dashboard's reference formula in
// `apps/omlx-web/omlx_web/static/js/dashboard.js` (`getUsableMemoryBudgetBytes`,
// `estimateModelMemoryBytes`, `getMemoryFitStatus`, `getMemoryFitTooltip`):
//   • Usable budget: `system.usable_memory_bytes`, falling back to
//     `floor(system.total_memory_bytes * 0.75)` on older servers.
//   • Estimated memory: `round(sizeBytes * 1.05) + 512 MiB` (5% weight /
//     allocator overhead plus a conservative 512 MiB 8K KV cache allowance).
//   • Thresholds: `<= 0.80` safe ("Fits"), `> 0.80 && <= 1.00` warning
//     ("Tight fit"), `> 1.00` danger ("Won't fit").

import Foundation

/// Memory budget snapshot captured from `GET /admin/api/global-settings`.
struct MemoryFitBudget: Equatable, Sendable {
    let usableMemoryBytes: Int64?
    let usableMemoryFormatted: String?
    let totalMemoryBytes: Int64?
    let memoryCeilingBytes: Int64?
    let memoryBindingLimit: String?
    let memoryGuardTier: String?

    init(
        usableMemoryBytes: Int64? = nil,
        usableMemoryFormatted: String? = nil,
        totalMemoryBytes: Int64? = nil,
        memoryCeilingBytes: Int64? = nil,
        memoryBindingLimit: String? = nil,
        memoryGuardTier: String? = nil
    ) {
        self.usableMemoryBytes = usableMemoryBytes
        self.usableMemoryFormatted = usableMemoryFormatted
        self.totalMemoryBytes = totalMemoryBytes
        self.memoryCeilingBytes = memoryCeilingBytes
        self.memoryBindingLimit = memoryBindingLimit
        self.memoryGuardTier = memoryGuardTier
    }

    init(settings: GlobalSettingsDTO) {
        self.usableMemoryBytes = settings.system?.usableMemoryBytes
        self.usableMemoryFormatted = settings.system?.usableMemoryFormatted
        self.totalMemoryBytes = settings.system?.totalMemoryBytes
        self.memoryCeilingBytes = settings.system?.memoryCeilingBytes
        self.memoryBindingLimit = settings.system?.memoryBindingLimit
        self.memoryGuardTier = settings.memory?.memoryGuardTier
    }

    /// Effective usable memory budget in bytes.
    var effectiveUsableBytes: Int64 {
        MemoryFitEvaluator.usableMemoryBudgetBytes(for: self)
    }

    /// Display-ready usable memory label (e.g. `"24.0 GB"`), or `nil` when unknown.
    var displayUsableMemory: String? {
        if let formatted = usableMemoryFormatted?.trimmingCharacters(in: .whitespacesAndNewlines),
           !formatted.isEmpty,
           (usableMemoryBytes ?? 0) > 0 {
            return formatted
        }
        let bytes = effectiveUsableBytes
        guard bytes > 0 else { return nil }
        return MemoryFitEvaluator.formatMemoryBytes(bytes)
    }
}

enum MemoryFitStatus: String, Equatable, Sendable {
    case safe
    case warning
    case danger
    case unknown
}

struct MemoryFitAssessment: Equatable, Sendable {
    let status: MemoryFitStatus
    let estimatedBytes: Int64
    let usableBytes: Int64
    let ratio: Double?
    let bindingLimit: String?
    let guardTier: String
}

struct MemoryFitEvaluator: Sendable {
    /// 5% weight/allocator overhead plus a conservative 512 MiB 8K KV cache allowance.
    static let overheadMultiplier: Double = 1.05
    static let kvCacheAllowanceBytes: Int64 = 512 * 1024 * 1024
    static let fallbackTotalMultiplier: Double = 0.75
    static let safeRatioThreshold: Double = 0.80
    static let warningRatioThreshold: Double = 1.00

    /// Effective usable memory budget in bytes. Prefers server-reported
    /// `usable_memory_bytes`, falling back to `floor(total_memory_bytes * 0.75)`.
    static func usableMemoryBudgetBytes(for budget: MemoryFitBudget?) -> Int64 {
        guard let budget else { return 0 }
        if let usable = budget.usableMemoryBytes, usable > 0 {
            return usable
        }
        if let total = budget.totalMemoryBytes, total > 0 {
            return Int64(floor(Double(total) * fallbackTotalMultiplier))
        }
        return 0
    }

    /// Estimated unified memory footprint for a model of `sizeBytes` on disk.
    static func estimateModelMemoryBytes(sizeBytes: Int64?) -> Int64 {
        guard let sizeBytes, sizeBytes > 0 else { return 0 }
        return Int64((Double(sizeBytes) * overheadMultiplier).rounded()) + kvCacheAllowanceBytes
    }

    /// Classifies an estimated-to-usable memory ratio into the tri-state fit status.
    static func classify(ratio: Double) -> MemoryFitStatus {
        if ratio > warningRatioThreshold { return .danger }
        if ratio > safeRatioThreshold { return .warning }
        return .safe
    }

    /// Evaluates whether a model of `sizeBytes` fits in `budget`.
    static func evaluate(sizeBytes: Int64?, budget: MemoryFitBudget?) -> MemoryFitAssessment {
        let usable = usableMemoryBudgetBytes(for: budget)
        let tier = normalizedTier(budget?.memoryGuardTier)
        guard let sizeBytes, sizeBytes > 0, usable > 0 else {
            return MemoryFitAssessment(
                status: .unknown,
                estimatedBytes: 0,
                usableBytes: usable,
                ratio: nil,
                bindingLimit: budget?.memoryBindingLimit,
                guardTier: tier
            )
        }
        let estimated = estimateModelMemoryBytes(sizeBytes: sizeBytes)
        let ratio = Double(estimated) / Double(usable)
        return MemoryFitAssessment(
            status: classify(ratio: ratio),
            estimatedBytes: estimated,
            usableBytes: usable,
            ratio: ratio,
            bindingLimit: budget?.memoryBindingLimit,
            guardTier: tier
        )
    }

    static func status(sizeBytes: Int64?, budget: MemoryFitBudget?) -> MemoryFitStatus {
        evaluate(sizeBytes: sizeBytes, budget: budget).status
    }

    /// Localized tooltip explaining estimated footprint vs usable budget and binding limit.
    static func tooltip(for assessment: MemoryFitAssessment) -> String {
        guard assessment.status != .unknown,
              assessment.estimatedBytes > 0,
              assessment.usableBytes > 0 else {
            return ""
        }
        let estimated = formatMemoryBytes(assessment.estimatedBytes)
        let usable = formatMemoryBytes(assessment.usableBytes)
        if assessment.bindingLimit == "metal" {
            return String(
                localized: "downloads.memory_fit.tooltip.metal",
                defaultValue: "Est. \(estimated) vs \(usable) usable (Metal wired limit)",
                comment: "Tooltip on a memory fit badge when the Metal wired memory limit is binding. Placeholders: estimated model memory, usable memory budget."
            )
        }
        let tier = assessment.guardTier
        return String(
            localized: "downloads.memory_fit.tooltip.guard",
            defaultValue: "Est. \(estimated) vs \(usable) usable (Memory guard: \(tier))",
            comment: "Tooltip on a memory fit badge when the memory guard tier is binding. Placeholders: estimated model memory, usable memory budget, guard tier name."
        )
    }

    /// Formats a byte count using binary GB/MB units with consistent US decimal formatting.
    static func formatMemoryBytes(_ bytes: Int64) -> String {
        guard bytes > 0 else { return "0 GB" }
        let gib = Double(bytes) / 1_073_741_824.0
        if gib >= 1.0 {
            return String(
                format: gib >= 10.0 ? "%.1f GB" : "%.2f GB",
                locale: Locale(identifier: "en_US_POSIX"),
                gib
            )
        }
        let mib = Double(bytes) / 1_048_576.0
        return String(
            format: "%.0f MB",
            locale: Locale(identifier: "en_US_POSIX"),
            mib
        )
    }

    private static func normalizedTier(_ raw: String?) -> String {
        let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? "balanced" : trimmed
    }
}
