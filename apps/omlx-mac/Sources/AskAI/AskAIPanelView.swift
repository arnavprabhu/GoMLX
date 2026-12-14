// Content of the Ask AI panel: prompt field, preset suggestions, the
// conversation, and a footer with the target model and key hints.

import MarkdownUI
import SwiftUI

enum AskAIStrings {
    static var copyBlock: String {
        String(localized: "askai.copy.block", defaultValue: "Copy",
               comment: "Tooltip on the copy button of a code block or quote in an Ask AI answer")
    }
    static var copyAnswer: String {
        String(localized: "askai.copy.answer", defaultValue: "Copy answer",
               comment: "Tooltip on the button that copies a whole Ask AI answer")
    }
    static var copied: String {
        String(localized: "askai.copied", defaultValue: "Copied to clipboard",
               comment: "Notice after an Ask AI answer was copied")
    }
    static var openSettings: String {
        String(localized: "askai.open_settings", defaultValue: "Open Settings",
               comment: "Button in the Ask AI panel that opens the Ask AI settings")
    }
    static var showErrorDetails: String {
        String(localized: "askai.error.show_details", defaultValue: "Show details",
               comment: "Button that expands a long error message on a failed Ask AI turn")
    }
    static var hideErrorDetails: String {
        String(localized: "askai.error.hide_details", defaultValue: "Hide details",
               comment: "Button that collapses an expanded error message on a failed Ask AI turn")
    }
    static var copyError: String {
        String(localized: "askai.error.copy", defaultValue: "Copy error",
               comment: "Button that copies the full error message of a failed Ask AI turn")
    }
    static var copiedShort: String {
        String(localized: "askai.error.copied", defaultValue: "Copied",
               comment: "Short confirmation label shown briefly after copying an error message")
    }
    static var modelsLoaded: String {
        String(localized: "askai.models.section.loaded", defaultValue: "Loaded",
               comment: "Section header in the Ask AI footer model menu for loaded models")
    }
    static var modelsAvailable: String {
        String(localized: "askai.models.section.available", defaultValue: "Available",
               comment: "Section header in the Ask AI footer model menu for unloaded available models")
    }
    static var resetToDefault: String {
        String(localized: "askai.models.reset_default", defaultValue: "Reset to Default",
               comment: "Menu item in the Ask AI footer model menu that clears the session model override")
    }
    static var noModelsAvailable: String {
        String(localized: "askai.models.empty", defaultValue: "No models available",
               comment: "Disabled placeholder in the Ask AI footer model menu when no chat models are available")
    }
    static var selectModel: String {
        String(localized: "askai.models.select", defaultValue: "Select model…",
               comment: "Label in the Ask AI footer model menu when no default or session model is selected")
    }
    static func switchToModel(_ name: String) -> String {
        String(localized: "askai.notice.switch_to_model", defaultValue: "Switch to \(name)",
               comment: "Button in the Ask AI image refusal notice that switches the session model to a vision model")
    }
}

struct AskAIPanelView: View {
    @Bindable var controller: AskAIController
    let chrome: AskAIPanelChrome

    @Environment(\.omlxTheme) private var theme
    @State private var inputHeight: CGFloat = 22
    @State private var transcriptHeight: CGFloat = 0
    /// Panel height minus the transcript: input, attachments, notices,
    /// suggestions, and footer. The transcript gets what is left.
    @State private var chromeHeight: CGFloat = 100
    @State private var scrollPosition = ScrollPosition(edge: .bottom)
    /// Follows streamed text until the user scrolls up, then again once
    /// they scroll back to the bottom.
    @State private var followsBottom = true

    private var conversation: AskAIConversation { controller.conversation }

    var body: some View {
        let suggestions = controller.visibleSuggestions
        VStack(spacing: 0) {
            inputRow(suggestionsVisible: !suggestions.isEmpty)
            if !controller.attachments.isEmpty {
                AttachmentStrip(images: controller.attachments) { controller.removeAttachment($0) }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 12)
            }
            if !suggestions.isEmpty {
                separator
                SuggestionList(presets: suggestions, selected: controller.selectedSuggestion) { index in
                    controller.acceptSuggestion(at: index)
                }
            }
            if let notice = controller.notice {
                separator
                noticeRow(notice)
            }
            if !conversation.isEmpty {
                separator
                transcript
            }
            separator
            footer
        }
        .frame(width: controller.panelWidth)
        .appGlass(.regular, in: RoundedRectangle(cornerRadius: AskAIPanelController.cornerRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AskAIPanelController.cornerRadius, style: .continuous)
                .strokeBorder(theme.separator.opacity(0.6), lineWidth: 0.5)
        )
        .overlay(alignment: .leading) {
            AskAIPanelResizeHandle(edge: .leading, chrome: chrome).frame(width: 6)
        }
        .overlay(alignment: .trailing) {
            AskAIPanelResizeHandle(edge: .trailing, chrome: chrome).frame(width: 6)
        }
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { total in
            chrome.heightChanged(total)
            let rest = total - (conversation.isEmpty ? 0 : transcriptFrameHeight)
            if abs(rest - chromeHeight) > 0.5 { chromeHeight = rest }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    private var separator: some View {
        Rectangle().fill(theme.separator).frame(height: 0.5)
    }

    // MARK: Input

    private func inputRow(suggestionsVisible: Bool) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "text.bubble")
                .font(.system(size: 16, weight: .medium))
                .foregroundStyle(theme.textSecondary)
                .frame(width: 24, height: 24)
                .overlay { AskAIPanelDragHandle(chrome: chrome) }
                .padding(.top, -1)
            ZStack(alignment: .topLeading) {
                if controller.draft.isEmpty {
                    Text(String(localized: "askai.input.placeholder",
                                defaultValue: "Ask anything, or type / for a preset",
                                comment: "Placeholder in the Ask AI prompt field"))
                        .font(.system(size: 15))
                        .foregroundStyle(theme.textTertiary)
                        .padding(.top, 2)
                        .allowsHitTesting(false)
                }
                AskAIInputView(
                    text: $controller.draft,
                    height: $inputHeight,
                    suggestionsVisible: suggestionsVisible,
                    sendOnEnter: controller.store.prefs.sendOnEnter,
                    focus: controller.inputFocus,
                    onCommand: controller.handle,
                    onPasteImages: controller.attachImages
                )
                .frame(height: inputHeight)
            }
            if !conversation.isStreaming, controller.store.prefs.talk.enabled {
                Button {
                    controller.switchToVoice()
                } label: {
                    Image(systemName: "mic")
                        .font(.system(size: 16))
                        .foregroundStyle(theme.textSecondary)
                }
                .buttonStyle(.plain)
                .help(String(localized: "askai.voice.help", defaultValue: "Talk Instead",
                             comment: "Tooltip on the Ask AI bar button that switches to the voice card"))
            }
            if conversation.isStreaming {
                Button {
                    controller.handle(.stop)
                } label: {
                    Image(systemName: "stop.circle.fill")
                        .font(.system(size: 16))
                        .foregroundStyle(theme.textSecondary)
                }
                .buttonStyle(.plain)
                .help(String(localized: "askai.stop.help", defaultValue: "Stop (⌘.)",
                             comment: "Tooltip on the stop button while an Ask AI answer streams"))
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
    }

    private func noticeRow(_ notice: AskAIController.Notice) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.circle")
                .foregroundStyle(theme.warningText)
            Text(notice.text)
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.text)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            if let visionModel = notice.suggestedVisionModel {
                Button {
                    controller.switchToVisionModel(visionModel)
                } label: {
                    Text(AskAIStrings.switchToModel(controller.modelDisplayTitle(for: visionModel)))
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                .buttonStyle(.omlx(.normal, size: .small))
            }
            if notice.offersSettings {
                Button(AskAIStrings.openSettings) { controller.openSettings() }
                    .buttonStyle(.omlx(.normal, size: .small))
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }

    // MARK: Transcript

    private var transcriptFrameHeight: CGFloat {
        min(transcriptHeight, max(controller.maxPanelHeight - chromeHeight, 80))
    }

    private var transcript: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                ForEach(conversation.turns) { turn in
                    TurnView(
                        turn: turn,
                        autoCopied: conversation.autoCopiedTurnID == turn.id,
                        canRetry: !conversation.isStreaming,
                        onRetry: { controller.retryTurn(turn.id) }
                    )
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { transcriptHeight = $0 }
        }
        .scrollPosition($scrollPosition)
        .onScrollGeometryChange(for: ScrollGeometry.self) { $0 } action: { old, new in
            // Content or viewport size changed: growth, not a user scroll.
            if new.contentSize != old.contentSize || new.containerSize != old.containerSize {
                if followsBottom { scrollPosition.scrollTo(edge: .bottom) }
                return
            }
            if new.visibleRect.maxY >= new.contentSize.height - 24 {
                followsBottom = true
            } else if new.contentOffset.y < old.contentOffset.y - 0.5 {
                followsBottom = false
            }
        }
        .onChange(of: conversation.turns.count) {
            followsBottom = true
            scrollPosition.scrollTo(edge: .bottom)
        }
        .frame(height: transcriptFrameHeight)
        // Keeps the scroller clear of the edge resize strips.
        .padding(.horizontal, 6)
    }

    // MARK: Footer

    private var isPresetDraft: Bool {
        if case .preset = AskAIInput.parse(controller.draft, presets: controller.store.prefs.presets) {
            return true
        }
        return false
    }

    private var isUnknownCommandDraft: Bool {
        if case .unknownCommand = AskAIInput.parse(controller.draft, presets: controller.store.prefs.presets) {
            return true
        }
        return false
    }

    private var footer: some View {
        HStack(spacing: 12) {
            if let target = controller.pendingTarget {
                HStack(spacing: 6) {
                    if let command = target.command {
                        Text("/\(command)")
                            .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .medium))
                            .foregroundStyle(theme.accent)
                    }
                    modelSelectorMenu(activeModelID: target.model)
                }
            } else if !isUnknownCommandDraft, !controller.availableModels.isEmpty {
                modelSelectorMenu(activeModelID: nil)
            }
            Spacer(minLength: 8)
            if controller.showsCopied {
                Label(AskAIStrings.copied, systemImage: "checkmark")
                    .foregroundStyle(theme.successText)
            }
            Text(hintText)
                .foregroundStyle(theme.textTertiary)
                .lineLimit(1)
                .layoutPriority(1)
            Button {
                controller.openSettings()
            } label: {
                Image(systemName: "gearshape")
            }
            .buttonStyle(.plain)
            .foregroundStyle(theme.textTertiary)
            .help(AskAIStrings.openSettings)
        }
        .font(.omlxText(DesignTokens.FontSize.subheadline))
        .padding(.horizontal, 16)
        .padding(.vertical, 7)
    }

    @ViewBuilder
    private func modelSelectorMenu(activeModelID: String?) -> some View {
        let labelText = activeModelID.map { controller.modelDisplayTitle(for: $0) } ?? AskAIStrings.selectModel
        Menu {
            modelMenuContent(activeModelID: activeModelID)
        } label: {
            HStack(spacing: 4) {
                Text(labelText)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(theme.textTertiary)
            }
            .foregroundStyle(theme.textSecondary)
            .padding(.horizontal, 7)
            .padding(.vertical, 2.5)
            .background(
                theme.controlBg.opacity(0.65),
                in: RoundedRectangle(cornerRadius: 6, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(theme.separator.opacity(0.6), lineWidth: 0.5)
            )
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .disabled(conversation.isStreaming || isPresetDraft)
    }

    @ViewBuilder
    private func modelMenuContent(activeModelID: String?) -> some View {
        let (loaded, available) = AskAIController.partitionModels(controller.availableModels)
        if loaded.isEmpty && available.isEmpty {
            Text(AskAIStrings.noModelsAvailable)
        } else {
            if !loaded.isEmpty {
                Section(AskAIStrings.modelsLoaded) {
                    ForEach(loaded) { model in
                        modelMenuItem(model, isSelected: activeModelID == model.id)
                    }
                }
            }
            if !available.isEmpty {
                Section(AskAIStrings.modelsAvailable) {
                    ForEach(available) { model in
                        modelMenuItem(model, isSelected: activeModelID == model.id)
                    }
                }
            }
        }
        if controller.sessionModelOverride != nil {
            Divider()
            Button(AskAIStrings.resetToDefault) {
                controller.resetSessionModel()
            }
        }
    }

    @ViewBuilder
    private func modelMenuItem(_ model: ModelDTO, isSelected: Bool) -> some View {
        Toggle(isOn: Binding(
            get: { isSelected },
            set: { _ in controller.selectSessionModel(model.id) }
        )) {
            if model.modelType == "vlm" {
                Label(model.displayTitle, systemImage: "eye")
            } else {
                Text(model.displayTitle)
            }
        }
    }

    private var hintText: String {
        if conversation.isStreaming {
            return String(localized: "askai.hint.streaming", defaultValue: "Esc Stop",
                          comment: "Key hint in the Ask AI footer while an answer streams")
        }
        if controller.store.prefs.sendOnEnter {
            if conversation.isEmpty {
                return String(localized: "askai.hint.idle.enter",
                              defaultValue: "↩ Send   ⇧↩ Newline   Esc Close",
                              comment: "Key hints in the Ask AI footer before the first question when Enter sends")
            }
            return String(localized: "askai.hint.conversation.enter",
                          defaultValue: "↩ Follow up   ⇧↩ Newline   ⌘N New   ⇧⌘C Copy",
                          comment: "Key hints in the Ask AI footer after an answer when Enter sends")
        }
        if conversation.isEmpty {
            return String(localized: "askai.hint.idle", defaultValue: "⌘↩ Send   Esc Close",
                          comment: "Key hints in the Ask AI footer before the first question")
        }
        return String(localized: "askai.hint.conversation",
                      defaultValue: "⌘↩ Follow up   ⌘N New   ⇧⌘C Copy",
                      comment: "Key hints in the Ask AI footer after an answer")
    }
}

// MARK: - Attachments

private struct AttachmentStrip: View {
    let images: [AskAIImage]
    let onRemove: (UUID) -> Void

    var body: some View {
        HStack(spacing: 8) {
            ForEach(images) { image in
                ImageThumbnail(image: image, size: 56)
                    .overlay(alignment: .topTrailing) {
                        Button {
                            onRemove(image.id)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 14))
                                .symbolRenderingMode(.palette)
                                .foregroundStyle(.white, Color.black.opacity(0.6))
                        }
                        .buttonStyle(.plain)
                        .padding(3)
                        .help(String(localized: "askai.attachment.remove",
                                     defaultValue: "Remove image",
                                     comment: "Tooltip on the button that removes a pasted image"))
                    }
            }
            Spacer(minLength: 0)
        }
    }
}

private struct ImageThumbnail: View {
    let image: AskAIImage
    let size: CGFloat

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        Image(decorative: image.thumbnail, scale: 1)
            .resizable()
            .scaledToFill()
            .frame(width: size, height: size)
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(theme.separator, lineWidth: 0.5)
            )
    }
}

// MARK: - Suggestions

private struct SuggestionList: View {
    let presets: [AskAIPreset]
    let selected: Int
    let onPick: (Int) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(spacing: 2) {
            ForEach(Array(presets.enumerated()), id: \.element.id) { index, preset in
                HStack(spacing: 10) {
                    Text("/\(preset.command)")
                        .font(.omlxMono(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                    Text(preset.model)
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Text(preset.promptPreview)
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textTertiary)
                        .lineLimit(1)
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(index == selected ? theme.accentSoft : .clear)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                .contentShape(Rectangle())
                .onTapGesture { onPick(index) }
            }
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 6)
    }
}

// MARK: - Turn

private struct TurnView: View {
    let turn: AskAIConversation.Turn
    let autoCopied: Bool
    let canRetry: Bool
    let onRetry: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !turn.images.isEmpty {
                HStack(spacing: 6) {
                    ForEach(turn.images) { image in
                        ImageThumbnail(image: image, size: 40)
                    }
                }
            }
            if !turn.question.isEmpty {
                Text(turn.question)
                    .font(.omlxText(DesignTokens.FontSize.body))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(4)
                    .textSelection(.enabled)
            }

            if !turn.activities.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(Array(turn.activities.enumerated()), id: \.offset) { _, activity in
                        ToolActivityRow(activity: activity)
                    }
                }
            }

            if !turn.reasoning.isEmpty {
                ThinkingView(text: turn.reasoning,
                             isThinking: turn.isStreaming && turn.answer.isEmpty && !toolRunning)
            }

            if !turn.answer.isEmpty {
                Markdown(turn.answer)
                    .markdownTheme(.askAI)
                    .textSelection(.enabled)
            } else if turn.isStreaming && turn.reasoning.isEmpty && !toolRunning {
                ProgressView()
                    .controlSize(.small)
            }

            if let error = turn.error {
                TurnErrorView(
                    error: error,
                    canRetry: canRetry,
                    onRetry: onRetry
                )
            }

            if !turn.isStreaming && !turn.reply.isEmpty {
                HStack(spacing: 8) {
                    if turn.wasStopped {
                        Text(String(localized: "askai.turn.stopped", defaultValue: "Stopped",
                                    comment: "Marker under an Ask AI answer that was stopped early"))
                            .foregroundStyle(theme.textTertiary)
                    }
                    if autoCopied {
                        Label(AskAIStrings.copied, systemImage: "checkmark")
                            .foregroundStyle(theme.successText)
                    }
                    Spacer(minLength: 0)
                    CopyIconButton(
                        value: turn.reply.trimmingCharacters(in: .whitespacesAndNewlines),
                        helpText: AskAIStrings.copyAnswer
                    )
                }
                .font(.omlxText(DesignTokens.FontSize.subheadline))
            }
        }
    }
}

private extension TurnView {
    var toolRunning: Bool { turn.activities.contains(where: \.isRunning) }
}

private struct TurnErrorView: View {
    let error: String
    let canRetry: Bool
    let onRetry: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var expanded = false
    @State private var copied = false

    private var isLongError: Bool {
        error.count > 140 || error.contains("\n")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.redDot)
                    .padding(.top, 2)
                Text(error)
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .lineLimit(expanded ? nil : 2)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack(spacing: 6) {
                if isLongError {
                    Button {
                        withAnimation(.easeOut(duration: 0.15)) {
                            expanded.toggle()
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: expanded ? "chevron.up" : "chevron.down")
                                .font(.system(size: 9, weight: .semibold))
                            Text(expanded ? AskAIStrings.hideErrorDetails : AskAIStrings.showErrorDetails)
                        }
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                }
                Spacer(minLength: 4)
                Button {
                    copyError()
                } label: {
                    Text(copied ? AskAIStrings.copiedShort : AskAIStrings.copyError)
                }
                .buttonStyle(.omlx(.normal, size: .small))
                .help(AskAIStrings.copyError)
                Button(String(localized: "common.retry",
                              defaultValue: "Retry",
                              comment: "Button label to retry a failed operation"),
                       action: onRetry)
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(!canRetry)
            }
        }
        .padding(10)
        .background(theme.redDot.opacity(theme.isDark ? 0.14 : 0.08))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(theme.redDot.opacity(0.32), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private func copyError() {
        AskAIClipboard.copy(error)
        copied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
            copied = false
        }
    }
}

private struct ToolActivityRow: View {
    let activity: AskAIToolActivity

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 6) {
            if activity.isRunning {
                ProgressView().controlSize(.mini)
            } else {
                Image(systemName: activity.failed ? "exclamationmark.triangle" : icon)
                    .foregroundStyle(activity.failed ? theme.redDot : theme.textTertiary)
            }
            Text(activity.text)
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .font(.omlxText(DesignTokens.FontSize.callout))
        .foregroundStyle(theme.textSecondary)
        .help(activity.detail)
    }

    private var icon: String {
        switch activity.kind {
        case .search: "magnifyingglass"
        case .read: "link"
        case .screen: "camera.viewfinder"
        }
    }

}

private struct ThinkingView: View {
    let text: String
    let isThinking: Bool

    @State private var expanded = false
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            Text(text)
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.top, 4)
        } label: {
            HStack(spacing: 6) {
                Text(isThinking
                     ? String(localized: "askai.thinking.active", defaultValue: "Thinking…",
                              comment: "Label while the model is still reasoning")
                     : String(localized: "askai.thinking.done", defaultValue: "Thought process",
                              comment: "Label of the collapsed reasoning section after the answer"))
                if isThinking {
                    ProgressView().controlSize(.mini)
                }
            }
            .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
            .foregroundStyle(theme.textSecondary)
        }
    }
}
