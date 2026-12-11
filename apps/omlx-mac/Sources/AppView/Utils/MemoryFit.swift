import Foundation

enum MemoryFitStatus: Equatable, Sendable {
    case safe
    case warning
    case danger
    case unknown
}

struct MemoryBudgetContext: Equatable, Sendable {
    let totalMemoryBytes: Int64?
    let totalMemoryFormatted: String?
    let usableMemoryBytes: Int64?
    let usableMemoryFormatted: String?
    let memoryBindingLimit: String?
    let memoryGuardTier: String?

    static let empty = MemoryBudgetContext(
        totalMemoryBytes: nil,
        totalMemoryFormatted: nil,
        usableMemoryBytes: nil,
        usableMemoryFormatted: nil,
        memoryBindingLimit: nil,
        memoryGuardTier: nil
    )

    init(
        totalMemoryBytes: Int64?,
        totalMemoryFormatted: String?,
        usableMemoryBytes: Int64?,
        usableMemoryFormatted: String?,
        memoryBindingLimit: String?,
        memoryGuardTier: String?
    ) {
        self.totalMemoryBytes = totalMemoryBytes
        self.totalMemoryFormatted = totalMemoryFormatted
        self.usableMemoryBytes = usableMemoryBytes
        self.usableMemoryFormatted = usableMemoryFormatted
        self.memoryBindingLimit = memoryBindingLimit
        self.memoryGuardTier = memoryGuardTier
    }

    init(settings: GlobalSettingsDTO?) {
        self.init(
            totalMemoryBytes: settings?.system?.totalMemoryBytes,
            totalMemoryFormatted: settings?.system?.totalMemory,
            usableMemoryBytes: settings?.system?.usableMemoryBytes,
            usableMemoryFormatted: settings?.system?.usableMemoryFormatted,
            memoryBindingLimit: settings?.system?.memoryBindingLimit,
            memoryGuardTier: settings?.memory?.memoryGuardTier
        )
    }

    /// Usable memory budget in bytes, falling back to 75% of total RAM when
    /// `usable_memory_bytes` is absent or non-positive.
    var usableMemoryBudgetBytes: Int64 {
        if let usable = usableMemoryBytes, usable > 0 {
            return usable
        }
        if let total = totalMemoryBytes, total > 0 {
            return Int64(floor(Double(total) * 0.75))
        }
        return 0
    }

    /// 5% weight/allocator overhead plus a 512 MiB 8K KV cache allowance.
    static func estimateModelMemoryBytes(_ sizeBytes: Int64?) -> Int64 {
        guard let sizeBytes, sizeBytes > 0 else { return 0 }
        let kvAllowance: Int64 = 512 * 1024 * 1024
        return Int64((Double(sizeBytes) * 1.05).rounded()) + kvAllowance
    }

    func status(for sizeBytes: Int64?) -> MemoryFitStatus {
        guard let sizeBytes, sizeBytes > 0 else { return .unknown }
        let usableBytes = usableMemoryBudgetBytes
        guard usableBytes > 0 else { return .unknown }
        let ratio = Double(Self.estimateModelMemoryBytes(sizeBytes)) / Double(usableBytes)
        if ratio > 1.0 { return .danger }
        if ratio > 0.80 { return .warning }
        return .safe
    }

    static func formatGB(_ bytes: Int64) -> String {
        let gb = Double(max(0, bytes)) / Double(1024 * 1024 * 1024)
        if gb >= 100 {
            return String(format: "%.0f GB", gb.rounded())
        }
        return String(format: "%.1f GB", gb)
    }

    func tooltip(for sizeBytes: Int64?) -> String {
        guard let sizeBytes, sizeBytes > 0 else { return "" }
        let usableBytes = usableMemoryBudgetBytes
        guard usableBytes > 0 else { return "" }
        let estimated = Self.formatGB(Self.estimateModelMemoryBytes(sizeBytes))
        let usable = Self.formatGB(usableBytes)
        if memoryBindingLimit == "metal" {
            return String(
                localized: "models.fit.tooltip.metal",
                defaultValue: "Est. \(estimated) vs \(usable) usable (Metal wired limit)",
                comment: "Tooltip on a memory-fit badge when the Metal wired cap is the binding limit"
            )
        }
        let tier = (memoryGuardTier?.isEmpty == false) ? memoryGuardTier! : "balanced"
        return String(
            localized: "models.fit.tooltip.guard",
            defaultValue: "Est. \(estimated) vs \(usable) usable (Memory guard: \(tier))",
            comment: "Tooltip on a memory-fit badge showing estimated vs usable memory and the active memory guard tier"
        )
    }

    /// Compact usable-of-total summary, e.g. "21.00 GB usable of 32.00 GB".
    var usableOfTotalLabel: String? {
        guard let usableBytes = usableMemoryBytes, usableBytes > 0,
              let total = totalMemoryFormatted, !total.isEmpty else {
            return nil
        }
        let usable = (usableMemoryFormatted?.isEmpty == false)
            ? usableMemoryFormatted!
            : Self.formatGB(usableBytes)
        return String(
            localized: "models.memory.usable_of_total",
            defaultValue: "\(usable) usable of \(total)",
            comment: "Memory budget summary showing usable memory out of total system RAM"
        )
    }

    /// Browse/Suggested header summary, falling back to "for <total> system".
    var browseMemoryLabel: String? {
        if let usableLabel = usableOfTotalLabel {
            return usableLabel
        }
        guard let total = totalMemoryFormatted, !total.isEmpty else {
            return nil
        }
        return String(
            localized: "models.memory.system_suffix",
            defaultValue: "for \(total) system",
            comment: "Fallback memory summary showing total system RAM when usable budget is unavailable"
        )
    }
}

enum SymBlockFormatter {
    private static func normalizedPreset(_ rawPreset: String?) -> String {
        let trimmed = (rawPreset ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if trimmed.range(of: "^w\\d+s$", options: [.regularExpression, .caseInsensitive]) != nil {
            return trimmed.uppercased()
        }
        return trimmed
    }

    private static func resolvedGroupSize(_ symBlock: SymBlockMetadataDTO) -> Int {
        if let gs = symBlock.groupSize, gs > 0 {
            return gs
        }
        return 128
    }

    static func badgeLabel(for symBlock: SymBlockMetadataDTO?) -> String {
        guard let symBlock else { return "" }
        let prefix = String(
            localized: "models.sym_block.badge_prefix",
            defaultValue: "SymBlock",
            comment: "Prefix for GoMLX SymBlock quantization badge"
        )
        let preset = normalizedPreset(symBlock.preset)
        return preset.isEmpty ? prefix : "\(prefix) \(preset)"
    }

    static func hadamardLabel(for symBlock: SymBlockMetadataDTO?) -> String {
        guard let symBlock, symBlock.hadamard == true else { return "" }
        return "FWHT-\(resolvedGroupSize(symBlock))"
    }

    static func tooltip(for symBlock: SymBlockMetadataDTO?) -> String {
        guard let symBlock else { return "" }
        let gs = resolvedGroupSize(symBlock)
        let preset = normalizedPreset(symBlock.preset)
        let prefix = String(
            localized: "models.sym_block.tooltip_prefix",
            defaultValue: "GoMLX SymBlock",
            comment: "Prefix for GoMLX SymBlock quantization tooltip"
        )
        let header = preset.isEmpty ? prefix : "\(prefix) \(preset)"
        var parts = [header]
        if symBlock.hadamard == true {
            parts.append("FWHT-\(gs)")
        }
        parts.append("GS=\(gs)")
        parts.append(
            String(
                localized: "models.sym_block.nax_prefill",
                defaultValue: "NAX prefill",
                comment: "Kernel acceleration label in the GoMLX SymBlock tooltip"
            )
        )
        return parts.joined(separator: " · ")
    }
}
