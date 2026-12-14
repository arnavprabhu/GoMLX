// Top-of-screen header + inline status banner shared by the bench /
// quantization screens. Each screen's scaffolding was originally a private
// `HeaderSection` + `BannerSection` pair; centralising them keeps the
// padding/typography in sync.

import SwiftUI

/// Three-line title block rendered at the top of a screen: an uppercase
/// eyebrow, a 20pt title, and an 11.5pt subtitle paragraph.
struct ScreenHeader: View {
    let eyebrow: String
    let title: String
    let subtitle: String

    @Environment(\.omlxTheme) private var theme

    init(eyebrow: String, title: String, subtitle: String) {
        self.eyebrow = eyebrow
        self.title = title
        self.subtitle = subtitle
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(eyebrow)
                .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
                .foregroundStyle(theme.textSecondary)
                .textCase(.uppercase)
                .kerning(0.6)
            Text(title)
                .font(.omlxText(20, weight: .semibold))
                .foregroundStyle(theme.text)
            Text(subtitle)
                .font(.omlxText(11.5))
                .foregroundStyle(theme.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 14)
        .padding(.top, 18)
        .padding(.bottom, 10)
    }
}

/// Inline error/success message strip rendered just below `ScreenHeader`.
/// Either field can be nil/empty; the view collapses to nothing when both
/// are absent, matching the original per-screen behaviour.
struct MessageBanner: View {
    let error: String?
    let success: String?

    @Environment(\.omlxTheme) private var theme

    init(error: String? = nil, success: String? = nil) {
        self.error = error
        self.success = success
    }

    var body: some View {
        let hasError   = !(error   ?? "").isEmpty
        let hasSuccess = !(success ?? "").isEmpty
        VStack(alignment: .leading, spacing: 6) {
            if hasError, let error {
                row(icon: "exclamationmark.triangle.fill", text: error, color: theme.redDot)
            }
            if hasSuccess, let success {
                row(icon: "checkmark.circle.fill", text: success, color: theme.greenDot)
            }
        }
        .padding(.horizontal, 14)
        .padding(.top, (hasError || hasSuccess) ? 6 : 0)
    }

    private func row(icon: String, text: String, color: Color) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: icon)
                .foregroundStyle(color)
                .font(.system(size: 11))
                .padding(.top, 1)
            Text(text)
                .font(.omlxText(11.5))
                .foregroundStyle(theme.text)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(10)
        .background(color.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}

/// Top-of-screen alert banner with status icon, message, optional Retry
/// action, and optional Dismiss button. Collapses to nothing when `message`
/// is nil or empty.
struct ErrorBanner: View {
    enum Tone: Sendable {
        case error
        case warning
        case info
    }

    let message: String?
    var tone: Tone = .error
    var icon: String? = nil
    var retryLabel: String = String(localized: "common.retry",
                                    defaultValue: "Retry",
                                    comment: "Button label to retry a failed operation")
    var onRetry: (() -> Void)? = nil
    var onDismiss: (() -> Void)? = nil

    @Environment(\.omlxTheme) private var theme

    private var trimmedMessage: String? {
        guard let message else { return nil }
        let trimmed = message.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private var tint: Color {
        switch tone {
        case .error:   return theme.redDot
        case .warning: return theme.amberDot
        case .info:    return theme.blueDot
        }
    }

    private var resolvedIcon: String {
        if let icon { return icon }
        switch tone {
        case .error, .warning: return "exclamationmark.triangle.fill"
        case .info:            return "info.circle.fill"
        }
    }

    var body: some View {
        if let text = trimmedMessage {
            HStack(alignment: .center, spacing: 10) {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: resolvedIcon)
                        .foregroundStyle(tint)
                        .font(.system(size: 13, weight: .semibold))
                        .padding(.top, 1)
                    Text(text)
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.text)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                if onRetry != nil || onDismiss != nil {
                    HStack(spacing: 6) {
                        if let onRetry {
                            Button(retryLabel, action: onRetry)
                                .buttonStyle(.omlx(.normal, size: .small))
                        }
                        if let onDismiss {
                            Button(String(localized: "common.dismiss",
                                          defaultValue: "Dismiss",
                                          comment: "Button label to dismiss a top alert banner"),
                                   action: onDismiss)
                                .buttonStyle(.omlx(.plain, size: .small))
                        }
                    }
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .background(tint.opacity(0.09))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(tint.opacity(0.28), lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .padding(.horizontal, 14)
            .padding(.top, 4)
            .padding(.bottom, 10)
        }
    }
}

/// Single-line tertiary hint with a leading info icon. Used wherever a
/// screen wants to drop an inline tip below a section (Welcome's
/// Storage/API-key reminders, ServerScreen's "restart to apply" note,
/// QuantizationScreen's empty-state pointer to Downloads).
struct HintLine: View {
    let text: String
    var icon: String = "info.circle"

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Image(systemName: icon)
                .font(.system(size: 11))
                .foregroundStyle(theme.textTertiary)
            Text(text)
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Bottom action bar shared by screens with a trailing primary action
/// (Apply and friends): optional hint on the left that wraps under width
/// pressure, action buttons flush right.
struct FooterBar<Actions: View>: View {
    var hint: String? = nil
    @ViewBuilder var actions: () -> Actions

    private var hasHint: Bool { !(hint ?? "").isEmpty }
    private var hasActions: Bool { Actions.self != EmptyView.self }

    var body: some View {
        if hasHint || hasActions {
            HStack(alignment: .center, spacing: 12) {
                if let hint, hasHint {
                    HintLine(text: hint)
                }
                Spacer(minLength: 0)
                actions()
            }
            .padding(.horizontal, 14)
            .padding(.top, 8)
        }
    }
}

extension FooterBar where Actions == EmptyView {
    /// Hint-only footer. Renders nothing while there is no hint to show.
    init(hint: String? = nil) {
        self.init(hint: hint) { EmptyView() }
    }
}

/// Footer button shared by settings screens that stage default values before
/// Apply.
struct ResetDefaultsButton: View {
    let action: () -> Void

    var body: some View {
        Button(String(localized: "settings.button.reset_defaults",
                      defaultValue: "Reset Defaults",
                      comment: "Fill this screen with defaults before applying"),
               action: action)
            .buttonStyle(.omlx(.normal))
            .help(String(localized: "settings.reset_defaults.help",
                         defaultValue: "Restore default values. Paths and API keys are kept. Click Apply to save."))
    }
}

extension View {
    /// Confirmation alert shown after staging default values on a settings
    /// screen, allowing the user to undo or keep the staged drafts.
    func settingsResetAlert(
        isPresented: Binding<Bool>,
        onCancel: @escaping () -> Void,
        onConfirm: @escaping () -> Void
    ) -> some View {
        alert(
            String(localized: "settings.reset_defaults.title",
                   defaultValue: "Settings Reset"),
            isPresented: isPresented
        ) {
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {
                onCancel()
            }
            Button(String(localized: "common.ok", defaultValue: "OK")) {
                onConfirm()
            }
        } message: {
            Text(String(localized: "settings.reset_defaults.message",
                        defaultValue: "Settings have been reset to defaults. Click Apply to save the changes."))
        }
    }
}
