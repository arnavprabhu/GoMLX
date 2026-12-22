// PR 3 — inline monospaced chip with click-to-copy. Used for endpoint URLs,
// shell commands, and aliases throughout the design.

import SwiftUI

struct CodeChip: View {
    let value: String
    var maxWidth: CGFloat? = nil

    @Environment(\.omlxTheme) private var theme
    @State private var copyFeedback = CopyFeedbackState()

    var body: some View {
        Button(action: copy) {
            HStack(spacing: 6) {
                Text(value)
                    .font(.omlxMono(11.5, weight: .medium))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Image(systemName: copyFeedback.isCopied ? "checkmark" : "document.on.document")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(copyFeedback.isCopied ? theme.successText : theme.textSecondary)
                    .animation(.easeOut(duration: 0.12), value: copyFeedback.isCopied)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .frame(maxWidth: maxWidth, alignment: .leading)
            .background(theme.codeBg)
            .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
        }
        .buttonStyle(.plain)
        .help(String(localized: "common.copy.help",
                     defaultValue: "Click to copy",
                     comment: "Tooltip on the code chip explaining that clicking copies the value"))
    }

    private func copy() {
        copyFeedback.copy(value)
    }
}

struct CopyIconButton: View {
    let value: String
    var valueLoader: (() async throws -> String)? = nil
    var helpText = String(localized: "common.copy_model_id",
                          defaultValue: "Copy model ID",
                          comment: "Tooltip and accessibility label for a button that copies a model identifier")

    @Environment(\.omlxTheme) private var theme
    @State private var copyFeedback = CopyFeedbackState()

    var body: some View {
        Button(action: copy) {
            Image(systemName: copyFeedback.isCopied ? "checkmark" : "document.on.document")
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(copyFeedback.isCopied ? theme.successText : theme.textSecondary)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
                .animation(.easeOut(duration: 0.12), value: copyFeedback.isCopied)
        }
        .buttonStyle(.plain)
        .help(helpText)
        .accessibilityLabel(Text(helpText))
    }

    private func copy() {
        guard let valueLoader else {
            paste(value)
            return
        }
        Task {
            if let text = try? await valueLoader() { paste(text) }
        }
    }

    private func paste(_ text: String) {
        copyFeedback.copy(text)
    }
}

#Preview("CodeChip") {
    VStack(alignment: .leading, spacing: 10) {
        CodeChip(value: "http://127.0.0.1:8000/v1")
        CodeChip(value: "http://127.0.0.1:8000/health")
        CodeChip(value: "OPENAI_BASE_URL=http://127.0.0.1:8000/v1", maxWidth: 280)
        CopyIconButton(value: "mlx-community/Qwen3-8B-4bit")
    }
    .padding(24)
    .omlxThemed()
}
