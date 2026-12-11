import SwiftUI

struct MemoryFitBadge: View {
    let sizeBytes: Int64?
    let budget: MemoryBudgetContext
    var dense: Bool = false

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let fit = budget.status(for: sizeBytes)
        if fit != .unknown, let spec = badgeSpec(for: fit) {
            let tip = budget.tooltip(for: sizeBytes)
            StatusPill(
                status: .custom(color: spec.color, label: spec.label, fillBg: true),
                dense: dense
            )
            .fixedSize()
            .help(tip)
            .accessibilityLabel(Text(tip.isEmpty ? spec.label : "\(spec.label). \(tip)"))
        }
    }

    private func badgeSpec(for status: MemoryFitStatus) -> (color: Color, label: String)? {
        switch status {
        case .safe:
            return (
                theme.successText,
                String(
                    localized: "models.fit.safe",
                    defaultValue: "Fits",
                    comment: "Memory-fit badge label when a model fits comfortably within usable memory"
                )
            )
        case .warning:
            return (
                theme.warningText,
                String(
                    localized: "models.fit.warning",
                    defaultValue: "Tight fit",
                    comment: "Memory-fit badge label when a model uses most of usable memory"
                )
            )
        case .danger:
            return (
                theme.redDot,
                String(
                    localized: "models.fit.danger",
                    defaultValue: "Won't fit",
                    comment: "Memory-fit badge label when a model exceeds usable memory"
                )
            )
        case .unknown:
            return nil
        }
    }
}

struct SymBlockBadge: View {
    let symBlock: SymBlockMetadataDTO?

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        if let symBlock {
            let label = SymBlockFormatter.badgeLabel(for: symBlock)
            let fwht = SymBlockFormatter.hadamardLabel(for: symBlock)
            let tip = SymBlockFormatter.tooltip(for: symBlock)
            HStack(spacing: 4) {
                Text(label)
                    .font(.omlxMono(DesignTokens.FontSize.caption, weight: .medium))
                    .foregroundStyle(theme.accent)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(theme.accentSoft)
                    .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
                if !fwht.isEmpty {
                    Text(fwht)
                        .font(.omlxMono(DesignTokens.FontSize.caption, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(theme.codeBg)
                        .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
                }
            }
            .fixedSize()
            .help(tip)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(Text(tip))
        }
    }
}
