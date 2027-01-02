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
    static var regenerate: String {
        String(localized: "askai.regenerate", defaultValue: "Regenerate",
               comment: "Tooltip and accessibility label on the button that regenerates an Ask AI answer")
    }
    static var editPrompt: String {
        String(localized: "askai.edit.prompt", defaultValue: "Edit prompt",
               comment: "Tooltip and accessibility label on the button that edits an Ask AI user prompt")
    }
    static var save: String {
        String(localized: "common.save", defaultValue: "Save",
               comment: "Button label to save an edited Ask AI prompt")
    }
    static var cancel: String {
        String(localized: "common.cancel", defaultValue: "Cancel",
               comment: "Button label to cancel editing an Ask AI prompt")
    }
    static func editTruncateWarning(count: Int) -> String {
        if count == 1 {
            return String(localized: "askai.edit.truncate_warning.one",
                          defaultValue: "Saving will discard 1 later turn.",
                          comment: "Warning inside the inline prompt editor when saving discards one later turn")
        }
        return String(localized: "askai.edit.truncate_warning.many",
                      defaultValue: "Saving will discard \(count) later turns.",
                      comment: "Warning inside the inline prompt editor when saving discards multiple later turns")
    }
    static var attachFiles: String {
        String(localized: "askai.attach.help", defaultValue: "Attach files",
               comment: "Tooltip on the paperclip button that attaches images or documents")
    }
    static var history: String {
        String(localized: "askai.history.title", defaultValue: "History",
               comment: "Title and tooltip for the Ask AI conversation history popover")
    }
    static var deleteThread: String {
        String(localized: "askai.history.delete", defaultValue: "Delete conversation",
               comment: "Tooltip and menu item for deleting a saved Ask AI conversation")
    }
    static var threadDeleted: String {
        String(localized: "askai.history.deleted_notice", defaultValue: "Conversation deleted",
               comment: "Inline banner label in the Ask AI History popover after deleting a conversation")
    }
    static var undoDelete: String {
        String(localized: "askai.history.undo", defaultValue: "Undo",
               comment: "Button in the Ask AI History popover inline banner that restores a deleted conversation")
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
    static var parameters: String {
        String(localized: "askai.parameters.title", defaultValue: "Parameters",
               comment: "Title and tooltip for the Ask AI sampling and structured output popover")
    }
    static var clearToDefault: String {
        String(localized: "askai.sampling.clear", defaultValue: "Clear to default",
               comment: "Tooltip on the button that clears an Ask AI sampling parameter back to model default")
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
            if controller.hasAttachments {
                AttachmentStrip(
                    images: controller.attachments,
                    files: controller.fileAttachments,
                    onRemoveImage: { controller.removeAttachment($0) },
                    onRemoveFile: { controller.removeFileAttachment($0) }
                )
                .padding(.horizontal, 16)
                .padding(.bottom, 12)
            }
            if !suggestions.isEmpty {
                separator
                SuggestionList(
                    presets: suggestions,
                    selected: controller.selectedSuggestion,
                    displayName: controller.displayName(for:)
                ) { index in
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
                    onPasteAttachments: controller.attach
                )
                .frame(height: inputHeight)
            }
            HStack(spacing: 4) {
                Button {
                    controller.pickAttachments()
                } label: {
                    Image(systemName: "paperclip")
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                        .frame(width: 26, height: 26)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(conversation.isStreaming)
                .help(AskAIStrings.attachFiles)
                .accessibilityLabel(Text(AskAIStrings.attachFiles))

                Button {
                    controller.toggleHistory()
                } label: {
                    Image(systemName: "clock.arrow.circlepath")
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(controller.showsHistory ? theme.accent : theme.textSecondary)
                        .frame(width: 26, height: 26)
                        .background(controller.showsHistory ? theme.accentSoft : .clear)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(AskAIStrings.history)
                .accessibilityLabel(Text(AskAIStrings.history))
                .popover(isPresented: $controller.showsHistory, arrowEdge: .trailing) {
                    AskAIHistoryPopoverView(controller: controller)
                }

                if !conversation.isStreaming, controller.store.prefs.talk.enabled {
                    Button {
                        controller.switchToVoice()
                    } label: {
                        Image(systemName: "mic")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                            .frame(width: 26, height: 26)
                            .contentShape(Rectangle())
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
                            .frame(width: 26, height: 26)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help(String(localized: "askai.stop.help", defaultValue: "Stop (⌘.)",
                                 comment: "Tooltip on the stop button while an Ask AI answer streams"))
                }
            }
            .padding(.top, -2)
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

    private var maxTranscriptHeight: CGFloat {
        max(controller.maxPanelHeight - chromeHeight, 80)
    }

    private var transcriptFrameHeight: CGFloat {
        AskAITranscriptSizing.frameHeight(
            trackedHeight: transcriptHeight,
            maxHeight: maxTranscriptHeight,
            isEmpty: conversation.isEmpty
        )
    }

    private var transcript: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 18) {
                let rows = conversation.turnRows
                let canModify = !conversation.isStreaming && !controller.isSubmitting
                ForEach(Array(rows.enumerated()), id: \.element.id) { index, turn in
                    TurnView(
                        turn: turn,
                        laterTurnsCount: rows.count - index - 1,
                        autoCopied: conversation.autoCopiedTurnID == turn.id,
                        canModify: canModify,
                        isEditing: controller.editingTurnID == turn.id,
                        editingText: $controller.editingText,
                        sendOnEnter: controller.store.prefs.sendOnEnter,
                        editFocus: controller.editInputFocus,
                        onBeginEdit: { controller.beginEditingTurn(turn.id) },
                        onSaveEdit: { controller.submitEdit() },
                        onCancelEdit: { controller.cancelEditing() },
                        onRetry: { controller.retryTurn(turn.id) },
                        onRegenerate: { controller.regenerateTurn(turn.id) }
                    )
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { measured in
                let next = AskAITranscriptSizing.nextHeight(
                    current: transcriptHeight,
                    measured: measured,
                    maxHeight: maxTranscriptHeight,
                    isStreaming: conversation.isStreaming,
                    turnCount: conversation.turnRows.count
                )
                if abs(next - transcriptHeight) > 0.5 {
                    transcriptHeight = next
                }
            }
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
        .onChange(of: conversation.id) {
            transcriptHeight = 0
            followsBottom = true
            scrollPosition.scrollTo(edge: .bottom)
        }
        .onChange(of: conversation.turnRows.count) { oldCount, newCount in
            if newCount < oldCount {
                transcriptHeight = 0
            }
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
                            .allowsHitTesting(false)
                    }
                    modelSelectorMenu(activeModelID: target.model)
                    parametersPopoverButton
                }
            } else if !isUnknownCommandDraft, !controller.availableModels.isEmpty {
                HStack(spacing: 6) {
                    modelSelectorMenu(activeModelID: nil)
                    parametersPopoverButton
                }
            }
            Spacer(minLength: 8)
            if controller.showsCopied {
                Label(AskAIStrings.copied, systemImage: "checkmark")
                    .foregroundStyle(theme.successText)
                    .allowsHitTesting(false)
            }
            Text(hintText)
                .foregroundStyle(theme.textTertiary)
                .lineLimit(1)
                .layoutPriority(1)
                .allowsHitTesting(false)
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
        .background {
            AskAIPanelDragHandle(chrome: chrome)
                .padding(.horizontal, 6)
        }
    }

    private var parametersPopoverButton: some View {
        let hasOverrides = controller.hasSessionParameterOverrides
        let hasActive = controller.hasActiveSamplingOrSchema
        let isInvalid = !controller.effectiveParametersProfile.structuredOutput.isValid
        return Button {
            controller.toggleParameters()
        } label: {
            HStack(spacing: 4) {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 10.5, weight: .semibold))
                if hasOverrides {
                    Text("\(controller.sessionParameterOverrides.activeCount)")
                        .font(.omlxMono(10, weight: .semibold))
                } else if hasActive {
                    Circle()
                        .fill(isInvalid ? theme.redDot : theme.accent)
                        .frame(width: 5, height: 5)
                }
            }
            .foregroundStyle(
                isInvalid ? theme.redDot
                : (controller.showsParameters || hasOverrides ? theme.accent : theme.textSecondary)
            )
            .padding(.horizontal, 7)
            .padding(.vertical, 2.5)
            .background(
                (controller.showsParameters || hasOverrides ? theme.accentSoft : theme.controlBg.opacity(0.65)),
                in: RoundedRectangle(cornerRadius: 6, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(
                        isInvalid ? theme.redDot.opacity(0.7)
                        : (hasOverrides ? theme.accent.opacity(0.5) : theme.separator.opacity(0.6)),
                        lineWidth: 0.5
                    )
            )
        }
        .buttonStyle(.plain)
        .disabled(conversation.isStreaming || isPresetDraft)
        .help(AskAIStrings.parameters)
        .accessibilityLabel(Text(AskAIStrings.parameters))
        .popover(isPresented: $controller.showsParameters, arrowEdge: .bottom) {
            AskAIParametersPopoverView(controller: controller)
        }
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
    let files: [AskAIFile]
    let onRemoveImage: (UUID) -> Void
    let onRemoveFile: (UUID) -> Void

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(images) { image in
                    ImageThumbnail(image: image, size: 56)
                        .overlay(alignment: .topTrailing) {
                            Button {
                                onRemoveImage(image.id)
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
                ForEach(files) { file in
                    FileAttachmentChip(file: file, onRemove: { onRemoveFile(file.id) })
                }
            }
        }
    }
}

private struct FileAttachmentChip: View {
    let file: AskAIFile
    var onRemove: (() -> Void)? = nil

    @Environment(\.omlxTheme) private var theme

    private var iconName: String {
        switch file.kind {
        case .document: "doc.text"
        case .code: "chevron.left.forwardslash.chevron.right"
        case .text: "doc.plaintext"
        }
    }

    private var iconColor: Color {
        switch file.kind {
        case .document: theme.amberDot
        case .code: theme.accent
        case .text: theme.textSecondary
        }
    }

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: iconName)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(iconColor)
            Text(file.filename)
                .font(.omlxMono(11.5))
                .foregroundStyle(theme.text)
                .lineLimit(1)
                .truncationMode(.middle)
                .frame(maxWidth: 200, alignment: .leading)
            if let onRemove {
                Button(action: onRemove) {
                    Image(systemName: "xmark")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(theme.textSecondary)
                        .frame(width: 16, height: 16)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(String(localized: "askai.file.remove",
                             defaultValue: "Remove \(file.filename)",
                             comment: "Tooltip on the button that removes an attached file"))
                .accessibilityLabel(Text(String(localized: "askai.file.remove",
                                                defaultValue: "Remove \(file.filename)",
                                                comment: "Accessibility label on the button that removes an attached file")))
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(theme.controlBg)
        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 7, style: .continuous)
                .strokeBorder(theme.separator.opacity(0.8), lineWidth: 0.5)
        )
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
    let displayName: (String) -> String
    let onPick: (Int) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(spacing: 2) {
            ForEach(Array(presets.enumerated()), id: \.element.id) { index, preset in
                HStack(spacing: 10) {
                    Text("/\(preset.command)")
                        .font(.omlxMono(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                    Text(displayName(preset.model))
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
    let turn: AskAIConversation.TurnRow
    let laterTurnsCount: Int
    let autoCopied: Bool
    let canModify: Bool
    let isEditing: Bool
    let editingText: Binding<String>
    let sendOnEnter: Bool
    let editFocus: AskAIInputFocus
    let onBeginEdit: () -> Void
    let onSaveEdit: () -> Void
    let onCancelEdit: () -> Void
    let onRetry: () -> Void
    let onRegenerate: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var editorHeight: CGFloat = 22

    private var canSaveEdit: Bool {
        canModify
            && (!editingText.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || !turn.images.isEmpty
                || !turn.files.isEmpty)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !turn.images.isEmpty || !turn.files.isEmpty {
                HStack(alignment: .center, spacing: 6) {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(turn.images) { image in
                                ImageThumbnail(image: image, size: 40)
                            }
                            ForEach(turn.files) { file in
                                FileAttachmentChip(file: file)
                            }
                        }
                    }
                    if turn.question.isEmpty && !isEditing && !turn.isStreaming {
                        editButton
                    }
                }
            }
            if isEditing {
                inlineEditor
            } else if !turn.question.isEmpty {
                HStack(alignment: .top, spacing: 6) {
                    Text(turn.question)
                        .font(.omlxText(DesignTokens.FontSize.body))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(4)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if !turn.isStreaming {
                        editButton
                    }
                }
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
                             isThinking: turn.isStreaming && !turn.hasAnswer && !toolRunning)
            }

            if turn.hasAnswer {
                TurnAnswerMarkdownView(turn: turn)
            } else if turn.isStreaming && turn.reasoning.isEmpty && !toolRunning {
                ProgressView()
                    .controlSize(.small)
            }

            if let error = turn.error {
                TurnErrorView(
                    error: error,
                    canRetry: canModify,
                    onRetry: onRetry
                )
            }

            if !turn.isStreaming && turn.error == nil && (!turn.reply.isEmpty || turn.wasStopped) {
                HStack(spacing: 6) {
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
                    if !turn.reply.isEmpty {
                        CopyIconButton(
                            value: turn.reply.trimmingCharacters(in: .whitespacesAndNewlines),
                            helpText: AskAIStrings.copyAnswer
                        )
                    }
                    Button(action: onRegenerate) {
                        Image(systemName: "arrow.clockwise")
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                            .frame(width: 22, height: 22)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .disabled(!canModify)
                    .help(AskAIStrings.regenerate)
                    .accessibilityLabel(Text(AskAIStrings.regenerate))
                }
                .font(.omlxText(DesignTokens.FontSize.subheadline))
            }
        }
    }

    private var editButton: some View {
        Button(action: onBeginEdit) {
            Image(systemName: "pencil")
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(theme.textSecondary)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!canModify)
        .help(AskAIStrings.editPrompt)
        .accessibilityLabel(Text(AskAIStrings.editPrompt))
    }

    private var inlineEditor: some View {
        VStack(alignment: .leading, spacing: 8) {
            AskAIInputView(
                text: editingText,
                height: $editorHeight,
                suggestionsVisible: false,
                sendOnEnter: sendOnEnter,
                focus: editFocus,
                onCommand: { command in
                    switch command {
                    case .submit:
                        if canSaveEdit { onSaveEdit() }
                    case .escape:
                        onCancelEdit()
                    default:
                        break
                    }
                },
                onPasteAttachments: { _ in false },
                fontSize: DesignTokens.FontSize.body
            )
            .frame(height: editorHeight)
            .onAppear {
                DispatchQueue.main.async {
                    editFocus.focus()
                }
            }

            if laterTurnsCount > 0 {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(theme.warningText)
                    Text(AskAIStrings.editTruncateWarning(count: laterTurnsCount))
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.warningText)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            HStack(spacing: 6) {
                Spacer(minLength: 0)
                Button(AskAIStrings.cancel, action: onCancelEdit)
                    .buttonStyle(.omlx(.normal, size: .small))
                Button(AskAIStrings.save, action: onSaveEdit)
                    .buttonStyle(.omlx(.primary, size: .small))
                    .disabled(!canSaveEdit)
            }
        }
        .padding(10)
        .background(theme.inputBg)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(theme.inputBorder, lineWidth: 0.5)
        )
    }
}

private extension TurnView {
    var toolRunning: Bool { turn.activities.contains(where: \.isRunning) }
}

/// Renders an Ask AI turn's Markdown answer: immutable completed blocks plus an
/// isolated active tail during streaming, followed by a single canonical
/// `Markdown` pass once streaming finishes or stops.
private struct TurnAnswerMarkdownView: View {
    let turn: AskAIConversation.TurnRow

    var body: some View {
        if let canonical = turn.canonicalMarkdown {
            Markdown(canonical)
                .markdownTheme(.askAI)
                .textSelection(.enabled)
        } else {
            VStack(alignment: .leading, spacing: 10) {
                CompletedMarkdownBlocksView(turn: turn)
                ActiveMarkdownTailView(turn: turn)
            }
            .textSelection(.enabled)
        }
    }
}

private struct CompletedMarkdownBlocksView: View {
    let turn: AskAIConversation.TurnRow

    var body: some View {
        ForEach(turn.completedMarkdownBlocks) { block in
            CompletedMarkdownBlockView(block: block)
                .equatable()
        }
    }
}

private struct CompletedMarkdownBlockView: View, Equatable {
    let block: AskAIMarkdownBlock

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.block == rhs.block
    }

    var body: some View {
        Markdown(block.markdown)
            .markdownTheme(.askAI)
    }
}

private struct ActiveMarkdownTailView: View {
    let turn: AskAIConversation.TurnRow

    var body: some View {
        let tail = turn.activeMarkdownTail
        if !tail.isEmpty {
            Markdown(tail)
                .markdownTheme(.askAI)
        }
    }
}

private struct TurnErrorView: View {
    let error: String
    let canRetry: Bool
    let onRetry: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var expanded = false
    @State private var copyFeedback = CopyFeedbackState()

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
                    Text(copyFeedback.isCopied ? AskAIStrings.copiedShort : AskAIStrings.copyError)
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
        copyFeedback.copy(error)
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
        case .mcp: "wrench.and.screwdriver"
        }
    }

}

// MARK: - Parameters Popover

private struct AskAIParametersPopoverView: View {
    @Bindable var controller: AskAIController

    @Environment(\.omlxTheme) private var theme
    @State private var temperatureText = ""
    @State private var topPText = ""
    @State private var maxTokensText = ""

    private var effectiveProfile: AskAIProfile {
        controller.effectiveParametersProfile
    }

    private var structuredOutputBinding: Binding<AskAIStructuredOutput> {
        Binding(
            get: { controller.effectiveParametersProfile.structuredOutput },
            set: { controller.setSessionStructuredOutput($0) }
        )
    }

    private var modeBinding: Binding<AskAIResponseFormatMode> {
        Binding(
            get: { controller.effectiveParametersProfile.structuredOutput.mode },
            set: { newMode in
                var next = controller.effectiveParametersProfile.structuredOutput
                next.mode = newMode
                if newMode == .jsonSchema,
                   next.schemaText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                   let first = AskAIStructuredOutput.starterTemplates.first {
                    next.applyTemplate(first)
                }
                controller.setSessionStructuredOutput(next)
            }
        )
    }

    var body: some View {
        let output = effectiveProfile.structuredOutput
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(AskAIStrings.parameters)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    .foregroundStyle(theme.text)
                Spacer(minLength: 8)
                if controller.hasSessionParameterOverrides {
                    Button(AskAIStrings.resetToDefault) {
                        controller.resetSessionParameters()
                        syncFieldsFromProfile()
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                }
            }
            .padding(.horizontal, 12)
            .padding(.top, 11)
            .padding(.bottom, 8)

            Rectangle().fill(theme.separator).frame(height: 0.5)

            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    samplingFieldRow(
                        label: String(localized: "askai.row.temperature", defaultValue: "Temperature",
                                      comment: "Row label for the Ask AI temperature parameter"),
                        text: $temperatureText,
                        hasValue: effectiveProfile.temperature != nil,
                        range: AskAISampling.temperatureRange,
                        step: 0.1,
                        onTextChange: { raw in
                            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                            if trimmed.isEmpty {
                                controller.setSessionTemperature(nil)
                            } else if let parsed = Double(trimmed), parsed.isFinite {
                                controller.setSessionTemperature(parsed)
                            }
                        },
                        onCommit: commitTemperature,
                        onClear: {
                            controller.setSessionTemperature(nil)
                            temperatureText = ""
                        }
                    )

                    samplingFieldRow(
                        label: String(localized: "askai.row.top_p", defaultValue: "Top P",
                                      comment: "Row label for the Ask AI top_p parameter"),
                        text: $topPText,
                        hasValue: effectiveProfile.topP != nil,
                        range: AskAISampling.topPRange,
                        step: 0.05,
                        onTextChange: { raw in
                            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                            if trimmed.isEmpty {
                                controller.setSessionTopP(nil)
                            } else if let parsed = Double(trimmed), parsed.isFinite {
                                controller.setSessionTopP(parsed)
                            }
                        },
                        onCommit: commitTopP,
                        onClear: {
                            controller.setSessionTopP(nil)
                            topPText = ""
                        }
                    )

                    samplingFieldRow(
                        label: String(localized: "askai.row.max_tokens", defaultValue: "Max Tokens",
                                      comment: "Row label for the Ask AI max_tokens parameter"),
                        text: $maxTokensText,
                        hasValue: effectiveProfile.maxTokens != nil,
                        range: Double(AskAISampling.minMaxTokens)...1_000_000,
                        step: 64,
                        onTextChange: { raw in
                            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                            if trimmed.isEmpty {
                                controller.setSessionMaxTokens(nil)
                            } else if let parsed = Int(trimmed) {
                                controller.setSessionMaxTokens(parsed)
                            }
                        },
                        onCommit: commitMaxTokens,
                        onClear: {
                            controller.setSessionMaxTokens(nil)
                            maxTokensText = ""
                        }
                    )

                    Rectangle().fill(theme.separator).frame(height: 0.5)
                        .padding(.vertical, 2)

                    VStack(alignment: .leading, spacing: 6) {
                        Text(String(localized: "askai.row.response_format", defaultValue: "Response Format",
                                    comment: "Row label for the Ask AI response format selector"))
                            .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                            .foregroundStyle(theme.text)
                        Segmented(selection: modeBinding, options: [
                            (value: AskAIResponseFormatMode.text,
                             label: String(localized: "askai.response_format.text", defaultValue: "Text",
                                           comment: "Response format option for standard plain text output")),
                            (value: AskAIResponseFormatMode.jsonObject,
                             label: String(localized: "askai.response_format.json_object", defaultValue: "JSON Object",
                                           comment: "Response format option for generic JSON object output")),
                            (value: AskAIResponseFormatMode.jsonSchema,
                             label: String(localized: "askai.response_format.json_schema", defaultValue: "JSON Schema",
                                           comment: "Response format option for schema-constrained JSON output")),
                        ])
                    }

                    if output.mode == .jsonSchema {
                        HStack(spacing: 8) {
                            TextInput(
                                text: Binding(
                                    get: { structuredOutputBinding.wrappedValue.schemaName },
                                    set: {
                                        var next = structuredOutputBinding.wrappedValue
                                        next.schemaName = $0
                                        structuredOutputBinding.wrappedValue = next
                                    }
                                ),
                                placeholder: AskAIStructuredOutput.defaultSchemaName,
                                mono: true
                            )
                            Text(String(localized: "askai.structured_output.strict", defaultValue: "Strict",
                                        comment: "Label for the JSON Schema strict mode switch"))
                                .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                                .foregroundStyle(theme.textSecondary)
                            RowSwitch(isOn: Binding(
                                get: { structuredOutputBinding.wrappedValue.strict },
                                set: {
                                    var next = structuredOutputBinding.wrappedValue
                                    next.strict = $0
                                    structuredOutputBinding.wrappedValue = next
                                }
                            ))
                        }

                        HStack {
                            Text(String(localized: "askai.structured_output.schema", defaultValue: "JSON Schema",
                                        comment: "Label above the JSON Schema text editor"))
                                .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                                .foregroundStyle(theme.textSecondary)
                            Spacer(minLength: 8)
                            Menu {
                                ForEach(AskAIStructuredOutput.starterTemplates) { template in
                                    Button(template.label) {
                                        var next = structuredOutputBinding.wrappedValue
                                        next.applyTemplate(template)
                                        structuredOutputBinding.wrappedValue = next
                                    }
                                }
                            } label: {
                                Text(String(localized: "askai.structured_output.templates", defaultValue: "Starter Templates",
                                            comment: "Menu label for inserting a starter JSON Schema template"))
                                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                            }
                            .menuStyle(.borderlessButton)
                            .fixedSize()
                        }

                        TextEditor(text: Binding(
                            get: { structuredOutputBinding.wrappedValue.schemaText },
                            set: {
                                var next = structuredOutputBinding.wrappedValue
                                next.schemaText = $0
                                structuredOutputBinding.wrappedValue = next
                            }
                        ))
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .scrollContentBackground(.hidden)
                        .frame(height: 104)
                        .padding(6)
                        .background(theme.inputBg)
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(
                                    output.validationError != nil ? theme.redDot : theme.inputBorder,
                                    lineWidth: output.validationError != nil ? 1 : 0.5
                                )
                        )

                        if let error = output.validationError {
                            Label(error.message, systemImage: "exclamationmark.triangle.fill")
                                .font(.omlxText(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.redDot)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .padding(12)
            }
            .frame(maxHeight: 380)
        }
        .frame(width: 320)
        .omlxThemed()
        .onAppear { syncFieldsFromProfile() }
        .onChange(of: controller.sessionParameterOverrides) { _, _ in
            syncFieldsFromProfile()
        }
    }

    @ViewBuilder
    private func samplingFieldRow(
        label: String,
        text: Binding<String>,
        hasValue: Bool,
        range: ClosedRange<Double>,
        step: Double,
        onTextChange: @escaping (String) -> Void,
        onCommit: @escaping () -> Void,
        onClear: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 8) {
            Text(label)
                .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                .foregroundStyle(theme.text)
            Spacer(minLength: 8)
            TextInput(
                text: text,
                placeholder: String(localized: "askai.sampling.default_placeholder", defaultValue: "Default",
                                    comment: "Placeholder for an unset Ask AI sampling parameter"),
                mono: true,
                isNumeric: true,
                range: range,
                step: step,
                width: .controlCompact,
                onStep: onCommit,
                onBlur: onCommit
            )
            .onChange(of: text.wrappedValue) { _, newValue in
                onTextChange(newValue)
            }
            Button(action: onClear) {
                Image(systemName: "xmark.circle.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(theme.textTertiary)
            }
            .buttonStyle(.plain)
            .opacity(hasValue ? 1 : 0)
            .disabled(!hasValue)
            .help(AskAIStrings.clearToDefault)
            .accessibilityLabel(Text(AskAIStrings.clearToDefault))
        }
    }

    private func syncFieldsFromProfile() {
        let profile = effectiveProfile
        let tempStr = profile.temperature.map(AskAISampling.formatDecimal) ?? ""
        if let temp = profile.temperature,
           let parsed = Double(temperatureText.trimmingCharacters(in: .whitespacesAndNewlines)),
           abs(parsed - temp) < 1e-9 {
            // Keep active typing intact.
        } else if temperatureText != tempStr {
            temperatureText = tempStr
        }

        let topPStr = profile.topP.map(AskAISampling.formatDecimal) ?? ""
        if let topP = profile.topP,
           let parsed = Double(topPText.trimmingCharacters(in: .whitespacesAndNewlines)),
           abs(parsed - topP) < 1e-9 {
            // Keep active typing intact.
        } else if topPText != topPStr {
            topPText = topPStr
        }

        let maxStr = profile.maxTokens.map(String.init) ?? ""
        if let maxTokens = profile.maxTokens,
           let parsed = Int(maxTokensText.trimmingCharacters(in: .whitespacesAndNewlines)),
           parsed == maxTokens {
            // Keep active typing intact.
        } else if maxTokensText != maxStr {
            maxTokensText = maxStr
        }
    }

    private func commitTemperature() {
        let trimmed = temperatureText.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            controller.setSessionTemperature(nil)
            temperatureText = ""
        } else if let parsed = Double(trimmed), parsed.isFinite {
            controller.setSessionTemperature(parsed)
            temperatureText = controller.effectiveParametersProfile.temperature.map(AskAISampling.formatDecimal) ?? ""
        } else {
            temperatureText = effectiveProfile.temperature.map(AskAISampling.formatDecimal) ?? ""
        }
    }

    private func commitTopP() {
        let trimmed = topPText.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            controller.setSessionTopP(nil)
            topPText = ""
        } else if let parsed = Double(trimmed), parsed.isFinite {
            controller.setSessionTopP(parsed)
            topPText = controller.effectiveParametersProfile.topP.map(AskAISampling.formatDecimal) ?? ""
        } else {
            topPText = effectiveProfile.topP.map(AskAISampling.formatDecimal) ?? ""
        }
    }

    private func commitMaxTokens() {
        let trimmed = maxTokensText.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            controller.setSessionMaxTokens(nil)
            maxTokensText = ""
        } else if let parsed = Int(trimmed) {
            controller.setSessionMaxTokens(parsed)
            maxTokensText = controller.effectiveParametersProfile.maxTokens.map(String.init) ?? ""
        } else if let parsedDouble = Double(trimmed), parsedDouble.isFinite {
            controller.setSessionMaxTokens(Int(parsedDouble.rounded()))
            maxTokensText = controller.effectiveParametersProfile.maxTokens.map(String.init) ?? ""
        } else {
            maxTokensText = effectiveProfile.maxTokens.map(String.init) ?? ""
        }
    }
}

// MARK: - History Popover

private struct AskAIHistoryPopoverView: View {
    @Bindable var controller: AskAIController

    @Environment(\.omlxTheme) private var theme
    @State private var searchText = ""

    private var filteredThreads: [AskAIHistoryThread] {
        controller.historyStore.threads.filter { $0.matches(query: searchText) }
    }

    private var threadCountLabel: String {
        let count = controller.historyStore.threads.count
        if count == 1 {
            return String(localized: "askai.history.count.one", defaultValue: "1 thread",
                          comment: "Singular count label in the Ask AI History popover header")
        }
        return String(localized: "askai.history.count.many", defaultValue: "\(count) threads",
                      comment: "Plural count label in the Ask AI History popover header")
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(AskAIStrings.history)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    .foregroundStyle(theme.text)
                Spacer(minLength: 8)
                Text(threadCountLabel)
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
            }
            .padding(.horizontal, 12)
            .padding(.top, 11)
            .padding(.bottom, 8)

            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 12))
                    .foregroundStyle(theme.textSecondary)
                TextField(
                    String(localized: "askai.history.search", defaultValue: "Search history…",
                           comment: "Placeholder in the Ask AI History popover search field"),
                    text: $searchText
                )
                .textFieldStyle(.plain)
                .font(.omlxText(DesignTokens.FontSize.callout))
                if !searchText.isEmpty {
                    Button {
                        searchText = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(theme.textTertiary)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .background(theme.inputBg)
            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(theme.inputBorder, lineWidth: 0.5)
            )
            .padding(.horizontal, 10)
            .padding(.bottom, 10)

            Rectangle().fill(theme.separator).frame(height: 0.5)

            if filteredThreads.isEmpty {
                VStack(spacing: 6) {
                    Image(systemName: "clock.arrow.circlepath")
                        .font(.system(size: 18))
                        .foregroundStyle(theme.textTertiary)
                    Text(controller.historyStore.threads.isEmpty
                         ? String(localized: "askai.history.empty",
                                  defaultValue: "No saved conversations yet",
                                  comment: "Empty state in the Ask AI History popover")
                         : String(localized: "askai.history.no_matches",
                                  defaultValue: "No matching conversations",
                                  comment: "Empty search state in the Ask AI History popover"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 28)
                .padding(.horizontal, 12)
            } else {
                ScrollView {
                    VStack(spacing: 2) {
                        ForEach(filteredThreads) { thread in
                            HistoryThreadRow(
                                thread: thread,
                                isActive: !controller.conversation.isEmpty && controller.conversation.id == thread.id,
                                onSelect: { controller.selectHistoryThread(thread.id) },
                                onDelete: { controller.deleteHistoryThread(thread.id) }
                            )
                        }
                    }
                    .padding(6)
                }
                .frame(maxHeight: 280)
            }

            if let pending = controller.historyStore.pendingDeletion {
                Rectangle().fill(theme.separator).frame(height: 0.5)
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(AskAIStrings.threadDeleted)
                            .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                            .foregroundStyle(theme.text)
                        Text(pending.thread.title)
                            .font(.omlxText(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }
                    Spacer(minLength: 4)
                    Button(AskAIStrings.undoDelete) {
                        controller.undoHistoryDeletion()
                    }
                    .buttonStyle(.plain)
                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
                    .foregroundStyle(theme.accent)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(theme.accentSoft)
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(theme.hoverBg)
            }
        }
        .frame(width: 272)
        .omlxThemed()
        .onDisappear {
            controller.commitPendingHistoryDeletion()
        }
    }
}

private struct HistoryThreadRow: View {
    let thread: AskAIHistoryThread
    let isActive: Bool
    let onSelect: () -> Void
    let onDelete: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var isHovering = false

    var body: some View {
        HStack(spacing: 6) {
            Button(action: onSelect) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(thread.title)
                        .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                        .foregroundStyle(isActive ? theme.accent : theme.text)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    HStack(spacing: 4) {
                        Text(AskAIHistoryThread.relativeTimestamp(for: thread.updatedAt))
                        if !thread.modelName.isEmpty {
                            Text("•")
                            Text(thread.modelName)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                    }
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(isActive ? theme.accent.opacity(0.85) : theme.textSecondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Button(action: onDelete) {
                Image(systemName: "trash")
                    .font(.system(size: 11))
                    .foregroundStyle(theme.textTertiary)
                    .frame(width: 22, height: 22)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .opacity(isHovering ? 1 : 0.45)
            .help(AskAIStrings.deleteThread)
            .accessibilityLabel(Text(AskAIStrings.deleteThread))
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(isActive ? theme.accentSoft : (isHovering ? theme.hoverBg : .clear))
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .onHover { isHovering = $0 }
        .contextMenu {
            Button(role: .destructive, action: onDelete) {
                Label(AskAIStrings.deleteThread, systemImage: "trash")
            }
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
