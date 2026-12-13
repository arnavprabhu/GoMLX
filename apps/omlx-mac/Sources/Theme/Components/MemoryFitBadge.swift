// Reusable tri-state memory fit badge for macOS Downloads surfaces.
//
// Uses `OMLXTheme` semantic tokens so light mode, dark mode, and Enhanced
// Readability contrast overrides apply automatically.

import SwiftUI

struct MemoryFitBadge: View {
    let assessment: MemoryFitAssessment

    @Environment(\.omlxTheme) private var theme

    init(assessment: MemoryFitAssessment) {
        self.assessment = assessment
    }

    init(sizeBytes: Int64?, budget: MemoryFitBudget?) {
        self.assessment = MemoryFitEvaluator.evaluate(sizeBytes: sizeBytes, budget: budget)
    }

    var body: some View {
        if let style = badgeStyle {
            HStack(spacing: 4) {
                if style.showDot {
                    Circle()
                        .fill(style.dotColor)
                        .frame(width: 5, height: 5)
                }
                Text(style.label)
                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
                    .foregroundStyle(style.textColor)
            }
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(
                Capsule().fill(style.backgroundColor)
            )
            .overlay(
                Capsule().strokeBorder(style.borderColor, lineWidth: 0.5)
            )
            .fixedSize()
            .help(MemoryFitEvaluator.tooltip(for: assessment))
        }
    }

    private struct BadgeStyle {
        let label: String
        let textColor: Color
        let backgroundColor: Color
        let borderColor: Color
        let dotColor: Color
        let showDot: Bool
    }

    private var badgeStyle: BadgeStyle? {
        switch assessment.status {
        case .safe:
            return BadgeStyle(
                label: String(
                    localized: "downloads.memory_fit.badge.fits",
                    defaultValue: "Fits",
                    comment: "Compact badge label indicating a model fits comfortably in unified memory"
                ),
                textColor: theme.successText,
                backgroundColor: theme.successBg,
                borderColor: theme.successText.opacity(0.28),
                dotColor: theme.greenDot,
                showDot: true
            )
        case .warning:
            return BadgeStyle(
                label: String(
                    localized: "downloads.memory_fit.badge.tight",
                    defaultValue: "Tight fit",
                    comment: "Compact badge label indicating a model fits tightly in unified memory"
                ),
                textColor: theme.warningText,
                backgroundColor: theme.warningBg,
                borderColor: theme.warningText.opacity(0.28),
                dotColor: theme.amberDot,
                showDot: false
            )
        case .danger:
            return BadgeStyle(
                label: String(
                    localized: "downloads.memory_fit.badge.wont_fit",
                    defaultValue: "Won't fit",
                    comment: "Compact badge label indicating a model exceeds usable unified memory"
                ),
                textColor: theme.redDot,
                backgroundColor: theme.redDot.opacity(0.16),
                borderColor: theme.redDot.opacity(0.30),
                dotColor: theme.redDot,
                showDot: false
            )
        case .unknown:
            return nil
        }
    }
}

#Preview("MemoryFitBadge") {
    let budget = MemoryFitBudget(
        usableMemoryBytes: 24 * 1_073_741_824,
        usableMemoryFormatted: "24.0 GB",
        totalMemoryBytes: 36 * 1_073_741_824,
        memoryCeilingBytes: 28 * 1_073_741_824,
        memoryBindingLimit: "dynamic",
        memoryGuardTier: "balanced"
    )
    return HStack(spacing: 8) {
        MemoryFitBadge(sizeBytes: 5 * 1_073_741_824, budget: budget)
        MemoryFitBadge(sizeBytes: 20 * 1_073_741_824, budget: budget)
        MemoryFitBadge(sizeBytes: 40 * 1_073_741_824, budget: budget)
        MemoryFitBadge(sizeBytes: nil, budget: budget)
    }
    .padding(20)
    .omlxThemed()
}
