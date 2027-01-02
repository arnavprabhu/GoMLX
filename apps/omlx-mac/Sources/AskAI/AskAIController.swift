// Owns the Ask AI feature at runtime: preferences, the global hotkey, the
// floating panel, and the current conversation. AppServices holds one
// instance; AppDelegate calls `start` outside unit tests.

import AppKit
import Foundation
import Observation
import UniformTypeIdentifiers

/// Temporary sampling and structured output overrides for the current Ask AI session.
struct AskAISessionParameterOverrides: Equatable, Sendable {
    /// `nil` inherits from the profile; `.some(nil)` explicitly clears to model default.
    var temperature: Double?? = nil
    var topP: Double?? = nil
    var maxTokens: Int?? = nil
    var structuredOutput: AskAIStructuredOutput? = nil

    var hasOverrides: Bool {
        temperature != nil || topP != nil || maxTokens != nil || structuredOutput != nil
    }

    var activeCount: Int {
        var count = 0
        if temperature != nil { count += 1 }
        if topP != nil { count += 1 }
        if maxTokens != nil { count += 1 }
        if structuredOutput != nil { count += 1 }
        return count
    }

    func applying(to profile: AskAIProfile) -> AskAIProfile {
        var out = profile
        if let temperature { out.temperature = AskAISampling.clampedTemperature(temperature) }
        if let topP { out.topP = AskAISampling.clampedTopP(topP) }
        if let maxTokens { out.maxTokens = AskAISampling.clampedMaxTokens(maxTokens) }
        if let structuredOutput { out.structuredOutput = structuredOutput }
        return out
    }
}

@MainActor
@Observable
final class AskAIController {
    struct Notice: Equatable {
        let text: String
        var offersSettings = false
        var suggestedVisionModel: String? = nil
    }

    let store: AskAIStore
    let historyStore: AskAIHistoryStore
    let conversation = AskAIConversation()
    /// Voice mode shares this store and hears about its preference changes.
    let talk: TalkAIController

    private struct DeletedActiveConversation {
        let threadID: UUID
        let hydrated: AskAIHydratedThread
        let sessionModelOverride: String?
        let sessionParameterOverrides: AskAISessionParameterOverrides
    }

    var draft = "" {
        didSet {
            guard draft != oldValue else { return }
            suggestionsDismissed = false
            selectedSuggestion = 0
        }
    }
    var selectedSuggestion = 0
    var sessionModelOverride: String?
    var sessionParameterOverrides = AskAISessionParameterOverrides()
    private(set) var availableModels: [ModelDTO] = []
    private(set) var attachments: [AskAIImage] = []
    private(set) var fileAttachments: [AskAIFile] = []
    var showsHistory = false {
        didSet {
            if oldValue && !showsHistory {
                commitPendingHistoryDeletion()
            }
        }
    }
    var showsParameters = false
    private(set) var isPickingFiles = false
    private(set) var isSubmitting = false
    private(set) var editingTurnID: UUID?
    var editingText = ""
    private(set) var notice: Notice?
    private(set) var hotKeyError: String?
    var showsCopied: Bool { copyFeedback.isCopied }
    var isEditingTurn: Bool { editingTurnID != nil }
    /// Panel size limits for the current screen and position, set by the
    /// panel controller.
    private(set) var panelWidth = CGFloat(AskAIPrefs.defaultPanelWidth)
    private(set) var maxPanelHeight: CGFloat = 600
    private var modelNames: [String: String] = [:]

    /// True while a popover or file picker owns focus over the floating panel.
    var suppressesAutoHide: Bool { showsHistory || showsParameters || isPickingFiles }
    var hasAttachments: Bool { !attachments.isEmpty || !fileAttachments.isEmpty }

    @ObservationIgnored let inputFocus = AskAIInputFocus()
    @ObservationIgnored var endpointOverride: AskAIEndpoint?
    @ObservationIgnored var chatClientFactory: ((AskAIEndpoint, URL) -> any ChatStreaming)?
    @ObservationIgnored let editInputFocus = AskAIInputFocus()
    @ObservationIgnored private let hotKey = GlobalHotKey()
    @ObservationIgnored private var panel: AskAIPanelController?
    @ObservationIgnored private weak var services: AppServices?
    @ObservationIgnored private var openSettingsAction: (() -> Void)?
    @ObservationIgnored private var hotKeySuspended = false
    @ObservationIgnored private let copyFeedback = CopyFeedbackState()
    /// Model id -> `model_type` from the server's model list, for the image check.
    @ObservationIgnored private var modelTypes: [String: String] = [:]
    @ObservationIgnored private var modelTypesSource: AskAIEndpoint?
    /// Discovered MCP tools from `/v1/mcp/tools`, cached per endpoint.
    @ObservationIgnored private(set) var mcpTools: [ChatTool] = []
    @ObservationIgnored private var mcpToolsSource: AskAIEndpoint?
    @ObservationIgnored private var lastClosedAt = Date.distantPast
    /// The app in front when the panel opened, for the `{app}` placeholder.
    @ObservationIgnored private var sourceApp: String?
    /// Pastes or picks whose images/files are still being checked or encoded.
    @ObservationIgnored private var loadingAttachments = 0
    @ObservationIgnored private var submitAfterAttachments = false
    @ObservationIgnored private var didAttemptInitialHistoryRestore = false
    @ObservationIgnored private var historyRestoreGeneration = 0
    @ObservationIgnored private var deletedActiveConversation: DeletedActiveConversation?
    private var suggestionsDismissed = false

    init(store: AskAIStore = AskAIStore(), historyStore: AskAIHistoryStore = AskAIHistoryStore()) {
        self.store = store
        self.historyStore = historyStore
        talk = TalkAIController(store: store)
        talk.willOpen = { [weak self] in self?.panel?.hide(animated: true) }
        talk.openText = { [weak self] in self?.showPanel(animated: true) }
        conversation.onChange = { [weak self] in
            self?.historyRestoreGeneration += 1
            self?.archiveCurrentConversation()
        }
    }

    func start(services: AppServices, openSettings: @escaping () -> Void) {
        self.services = services
        self.openSettingsAction = openSettings
        store.onChange = { [weak self] old, new in
            guard let self else { return }
            if old.enabled != new.enabled || old.hotKey != new.hotKey {
                self.applyHotKey()
            }
            if !new.enabled {
                self.hidePanel()
            }
            if old.talk != new.talk {
                self.talk.prefsChanged(old: old.talk, new: new.talk)
            }
        }
        applyHotKey()
        talk.start(services: services, openSettings: openSettings)
    }

    func shutdown() {
        archiveCurrentConversation()
        historyStore.flush()
        talk.shutdown()
        store.flush()
        hotKey.invalidate()
    }

    /// The recorder releases the hotkey while it listens, so pressing the
    /// current combo reaches the recorder instead of opening the panel.
    func setHotKeySuspended(_ suspended: Bool) {
        hotKeySuspended = suspended
        applyHotKey()
        talk.setHotKeySuspended(suspended)
    }

    private func applyHotKey() {
        guard services != nil, store.prefs.enabled, !hotKeySuspended else {
            hotKey.unregister()
            if !store.prefs.enabled { hotKeyError = nil }
            return
        }
        let combo = store.prefs.hotKey
        let status = hotKey.register(combo) { [weak self] in
            self?.togglePanel()
        }
        hotKeyError = status == noErr ? nil : String(
            localized: "askai.hotkey.error.in_use",
            defaultValue: "\(combo.displayString) is already used by macOS or another app. Choose a different shortcut.",
            comment: "Shown when the Ask AI hotkey cannot be registered; the argument is the shortcut"
        )
    }

    // MARK: - Panel

    var isPanelVisible: Bool { panel?.isVisible == true }

    func togglePanel() {
        // The text hotkey over the voice card switches to the bar.
        if talk.isActive {
            talk.switchToText()
            return
        }
        if isPanelVisible {
            hidePanel()
        } else {
            showPanel()
        }
    }

    func switchToVoice() {
        talk.open()
    }

    func showPanel(animated: Bool = false) {
        guard store.prefs.enabled else { return }
        applyIdleResetIfNeeded()
        notice = nil
        // The panel never activates oMLX, so the user's app is still in front.
        sourceApp = NSWorkspace.shared.frontmostApplication?.localizedName
        let panel = self.panel ?? AskAIPanelController(controller: self)
        self.panel = panel
        panel.show(animated: animated)
        inputFocus.focus()
        dropModelTypesIfServerChanged()
        Task { [weak self] in await self?.loadHistoryIfNeeded(restoreLatest: true) }
        Task {
            await refreshAvailableModels()
            await refreshMCPTools(force: true)
        }
    }

    /// Archives and resets the conversation when the idle timeout has elapsed,
    /// unless the user chose "Never" (`newConversationAfter < 0`).
    func applyIdleResetIfNeeded(now: Date = Date()) {
        let idleTimeout = store.prefs.newConversationAfter
        guard idleTimeout >= 0, !conversation.isStreaming else { return }
        // Idle time counts from the last send, answer, or close.
        let lastUse = max(conversation.lastActivity, lastClosedAt)
        if now.timeIntervalSince(lastUse) > idleTimeout {
            historyRestoreGeneration += 1
            archiveCurrentConversation()
            clearEditingState()
            sessionModelOverride = nil
            sessionParameterOverrides = AskAISessionParameterOverrides()
            conversation.reset()
        }
    }

    func hidePanel() {
        showsHistory = false
        showsParameters = false
        panel?.hide()
    }

    /// Called by the panel controller on every hide, whatever the cause.
    func panelDidHide() {
        showsHistory = false
        showsParameters = false
        lastClosedAt = Date()
    }

    // MARK: - History

    func loadHistoryIfNeeded(restoreLatest: Bool = true) async {
        let shouldAttemptRestore = restoreLatest && !didAttemptInitialHistoryRestore
        if shouldAttemptRestore {
            didAttemptInitialHistoryRestore = true
        }
        let restoreGen = historyRestoreGeneration
        await historyStore.loadIfNeeded()
        guard shouldAttemptRestore,
              restoreGen == historyRestoreGeneration,
              conversation.isEmpty,
              !conversation.isStreaming,
              !isSubmitting,
              let latest = historyStore.threads.first
        else { return }
        let idleTimeout = store.prefs.newConversationAfter
        guard idleTimeout < 0 || Date().timeIntervalSince(latest.updatedAt) <= idleTimeout else { return }
        await applyHydratedRestore(latest.id, generation: restoreGen, onlyIfConversationEmpty: true)
    }

    func archiveCurrentConversation() {
        if let thread = conversation.snapshot() {
            historyStore.upsert(thread)
        }
    }

    func toggleHistory() {
        archiveCurrentConversation()
        showsParameters = false
        showsHistory.toggle()
        if showsHistory {
            Task { [weak self] in await self?.loadHistoryIfNeeded(restoreLatest: false) }
        }
    }

    func toggleParameters() {
        showsHistory = false
        showsParameters.toggle()
    }

    func selectHistoryThread(_ id: UUID) {
        guard historyStore.threads.contains(where: { $0.id == id }) else { return }
        historyRestoreGeneration += 1
        let restoreGen = historyRestoreGeneration
        if conversation.id != id {
            archiveCurrentConversation()
        }
        notice = nil
        showsHistory = false
        showsParameters = false
        clearEditingState()
        inputFocus.focus()

        if let immediate = historyStore.immediateHydratedThread(for: id) {
            conversation.restore(from: immediate)
            sessionModelOverride = immediate.thread.profile.model.isEmpty ? nil : immediate.thread.profile.model
            sessionParameterOverrides = AskAISessionParameterOverrides()
            return
        }
        Task { [weak self] in
            await self?.applyHydratedRestore(id, generation: restoreGen, onlyIfConversationEmpty: false)
        }
    }

    /// Loads and restores a history thread asynchronously, hydrating blobs and
    /// thumbnails off `@MainActor`.
    func restoreHistoryThread(_ id: UUID) async {
        if !historyStore.hasLoaded {
            await historyStore.loadIfNeeded()
        }
        guard historyStore.threads.contains(where: { $0.id == id }) else { return }
        historyRestoreGeneration += 1
        let restoreGen = historyRestoreGeneration
        if conversation.id != id {
            archiveCurrentConversation()
        }
        notice = nil
        showsHistory = false
        clearEditingState()
        inputFocus.focus()
        await applyHydratedRestore(id, generation: restoreGen, onlyIfConversationEmpty: false)
    }

    private func applyHydratedRestore(
        _ id: UUID,
        generation: Int,
        onlyIfConversationEmpty: Bool
    ) async {
        guard let hydrated = await historyStore.loadHydratedThread(id: id) else { return }
        guard generation == historyRestoreGeneration else { return }
        if onlyIfConversationEmpty {
            guard conversation.isEmpty, !conversation.isStreaming, !isSubmitting else { return }
        }
        conversation.restore(from: hydrated)
        sessionModelOverride = hydrated.thread.profile.model.isEmpty ? nil : hydrated.thread.profile.model
        sessionParameterOverrides = AskAISessionParameterOverrides()
    }

    func deleteHistoryThread(_ id: UUID) {
        historyRestoreGeneration += 1
        let activeSnapshot: DeletedActiveConversation?
        if conversation.id == id, !conversation.isStreaming,
           let hydrated = conversation.hydratedSnapshot() {
            activeSnapshot = DeletedActiveConversation(
                threadID: id,
                hydrated: hydrated,
                sessionModelOverride: sessionModelOverride,
                sessionParameterOverrides: sessionParameterOverrides
            )
        } else {
            activeSnapshot = nil
        }

        historyStore.delete(id)
        if historyStore.pendingDeletion?.thread.id == id {
            deletedActiveConversation = activeSnapshot
        } else {
            deletedActiveConversation = nil
        }

        if conversation.id == id, !conversation.isStreaming {
            clearEditingState()
            sessionModelOverride = nil
            sessionParameterOverrides = AskAISessionParameterOverrides()
            conversation.reset()
        }
    }

    func undoHistoryDeletion() {
        guard let restored = historyStore.undoPendingDeletion() else { return }
        defer { deletedActiveConversation = nil }
        guard let active = deletedActiveConversation,
              active.threadID == restored.id,
              conversation.isEmpty,
              !conversation.isStreaming,
              !isSubmitting
        else { return }
        historyRestoreGeneration += 1
        conversation.restore(from: active.hydrated)
        sessionModelOverride = active.sessionModelOverride
        sessionParameterOverrides = active.sessionParameterOverrides
    }

    func commitPendingHistoryDeletion() {
        deletedActiveConversation = nil
        historyStore.commitPendingDeletion()
    }

    // MARK: - Model Selection

    func updatePanelLayout(width: CGFloat, maxHeight: CGFloat) {
        panelWidth = width
        maxPanelHeight = maxHeight
    }

    func savePanelPosition(_ topLeft: NSPoint?) {
        store.prefs.panelPosition = topLeft.map { AskAIPanelPosition(x: $0.x, y: $0.y) }
    }

    func savePanelWidth(_ width: CGFloat) {
        store.prefs.panelWidth = width
    }

    func openSettings() {
        hidePanel()
        openSettingsAction?()
    }

    // MARK: - Model Selection

    private var effectiveSessionModel: String? {
        guard let override = sessionModelOverride?.trimmingCharacters(in: .whitespacesAndNewlines),
              !override.isEmpty else { return nil }
        return override
    }

    func selectSessionModel(_ model: String?) {
        guard let model = model?.trimmingCharacters(in: .whitespacesAndNewlines),
              !model.isEmpty else {
            sessionModelOverride = nil
            return
        }
        if conversation.command == nil, model == store.prefs.defaultModel {
            sessionModelOverride = nil
        } else {
            sessionModelOverride = model
        }
    }

    func resetSessionModel() {
        sessionModelOverride = nil
    }

    // MARK: - Session Parameter Overrides

    /// Active base profile before per-session parameter overrides.
    var effectiveBaseProfile: AskAIProfile {
        if case .preset(let preset, _) = AskAIInput.parse(draft, presets: store.prefs.presets) {
            return preset.profile
        }
        if let profile = conversation.profile {
            let latest = if let command = conversation.command {
                store.prefs.presets.first { $0.command == command }?.profile
            } else {
                store.prefs.defaultProfile
            }
            return (latest.flatMap { !$0.model.isEmpty ? $0 : nil }) ?? profile
        }
        return store.prefs.defaultProfile
    }

    /// Active profile with per-session sampling and structured output overrides applied.
    var effectiveParametersProfile: AskAIProfile {
        sessionParameterOverrides.applying(to: effectiveBaseProfile)
    }

    var hasSessionParameterOverrides: Bool {
        sessionParameterOverrides.hasOverrides
    }

    var hasActiveSamplingOrSchema: Bool {
        let profile = effectiveParametersProfile
        return profile.temperature != nil
            || profile.topP != nil
            || profile.maxTokens != nil
            || profile.structuredOutput.isActive
    }

    func setSessionTemperature(_ value: Double?) {
        let clamped = AskAISampling.clampedTemperature(value)
        if clamped == effectiveBaseProfile.temperature {
            sessionParameterOverrides.temperature = nil
        } else {
            sessionParameterOverrides.temperature = .some(clamped)
        }
    }

    func setSessionTopP(_ value: Double?) {
        let clamped = AskAISampling.clampedTopP(value)
        if clamped == effectiveBaseProfile.topP {
            sessionParameterOverrides.topP = nil
        } else {
            sessionParameterOverrides.topP = .some(clamped)
        }
    }

    func setSessionMaxTokens(_ value: Int?) {
        let clamped = AskAISampling.clampedMaxTokens(value)
        if clamped == effectiveBaseProfile.maxTokens {
            sessionParameterOverrides.maxTokens = nil
        } else {
            sessionParameterOverrides.maxTokens = .some(clamped)
        }
    }

    func setSessionStructuredOutput(_ value: AskAIStructuredOutput) {
        if value == effectiveBaseProfile.structuredOutput {
            sessionParameterOverrides.structuredOutput = nil
        } else {
            sessionParameterOverrides.structuredOutput = value
        }
    }

    func resetSessionParameters() {
        sessionParameterOverrides = AskAISessionParameterOverrides()
    }

    func switchToVisionModel(_ modelID: String) {
        selectSessionModel(modelID)
        notice = nil
        if editingTurnID != nil {
            editInputFocus.focus()
        } else {
            inputFocus.focus()
        }
    }

    func modelDisplayTitle(for id: String) -> String {
        availableModels.first(where: { $0.id == id })?.displayTitle ?? id
    }

    nonisolated static func isChatModel(_ model: ModelDTO) -> Bool {
        let type = model.modelType ?? ""
        return (type.isEmpty || type == "llm" || type == "vlm") && model.virtual != true
    }

    nonisolated static func partitionModels(
        _ models: [ModelDTO]
    ) -> (loaded: [ModelDTO], available: [ModelDTO]) {
        func alphabetical(_ group: [ModelDTO]) -> [ModelDTO] {
            group.sorted {
                $0.displayTitle.localizedCaseInsensitiveCompare($1.displayTitle) == .orderedAscending
            }
        }
        let chatModels = models.filter { isChatModel($0) }
        let loaded = chatModels.filter { $0.loaded || $0.isLoading }
        let available = chatModels.filter { !$0.loaded && !$0.isLoading }
        return (loaded: alphabetical(loaded), available: alphabetical(available))
    }

    nonisolated static func preferredVisionModel(in models: [ModelDTO]) -> ModelDTO? {
        let (loaded, available) = partitionModels(models)
        return loaded.first(where: { $0.modelType == "vlm" })
            ?? available.first(where: { $0.modelType == "vlm" })
    }

    // MARK: - Input

    var visibleSuggestions: [AskAIPreset] {
        guard !suggestionsDismissed else { return [] }
        return Array(AskAIInput.suggestions(for: draft, presets: store.prefs.presets).prefix(6))
    }

    /// Preset command and model the next send would use, for the footer.
    var pendingTarget: (command: String?, model: String)? {
        switch AskAIInput.parse(draft, presets: store.prefs.presets) {
        case .preset(let preset, _):
            return (preset.command, preset.model)
        case .unknownCommand:
            return nil
        case .plain:
            if let profile = conversation.profile {
                let resolved = currentProfile(command: conversation.command, fallback: profile)
                return (conversation.command, resolved.model)
            }
            let model = effectiveSessionModel ?? store.prefs.defaultModel
            return model.isEmpty ? nil : (nil, model)
        }
    }

    func handle(_ command: AskAIInputCommand) {
        switch command {
        case .submit: submit()
        case .stop: conversation.stop()
        case .newConversation:
            historyRestoreGeneration += 1
            archiveCurrentConversation()
            clearEditingState()
            sessionModelOverride = nil
            sessionParameterOverrides = AskAISessionParameterOverrides()
            conversation.reset()
            notice = nil
        case .copyLastAnswer: copyLastAnswer()
        case .escape: escape()
        case .suggestionUp: moveSuggestion(by: -1)
        case .suggestionDown: moveSuggestion(by: 1)
        case .acceptSuggestion: acceptSuggestion()
        }
    }

    /// What a submit resolved to before any async check.
    private struct PendingSend {
        let profile: AskAIProfile
        let command: String?
        let text: String
        let startsConversation: Bool
    }

    func submit() {
        guard !conversation.isStreaming, !isSubmitting else { return }
        if loadingAttachments > 0 {
            // Send once the pasted/picked attachments are ready.
            submitAfterAttachments = true
            return
        }
        notice = nil
        dropModelTypesIfServerChanged()
        let images = attachments
        let files = fileAttachments
        let submittedDraft = draft
        guard let pending = resolveSend(hasAttachments: !images.isEmpty || !files.isEmpty) else { return }
        clearEditingState()
        let model = pending.profile.model
        let endpoint = currentEndpoint()
        // Screen capture is offered only to models known to read images.
        let needsModelType = pending.profile.tools.enabled && pending.profile.tools.screenCapture
            && modelTypes[model] == nil
        let needsMCPTools = pending.profile.tools.enabled && pending.profile.tools.mcpTools
            && endpoint != nil && mcpToolsSource != endpoint
        guard !images.isEmpty || needsModelType || needsMCPTools else {
            start(pending, images: [], files: files, submittedDraft: submittedDraft)
            return
        }
        isSubmitting = true
        Task {
            defer { isSubmitting = false }
            // The server drops image parts for text-only models without an
            // error, so refuse before sending, like the web chat does.
            if !images.isEmpty, let refusal = await imageRefusal(model: model) {
                notice = refusal
                return
            }
            if needsModelType, modelTypes[model] == nil {
                await refreshAvailableModels()
            }
            if needsMCPTools {
                await refreshMCPTools()
            }
            start(pending, images: images, files: files, submittedDraft: submittedDraft)
        }
    }

    private func resolveSend(hasAttachments: Bool) -> PendingSend? {
        switch AskAIInput.parse(draft, presets: store.prefs.presets) {
        case .unknownCommand(let command):
            notice = Self.unknownPresetNotice(command)
            return nil
        case .preset(let preset, let body):
            guard !body.isEmpty || hasAttachments else {
                notice = Notice(text: String(
                    localized: "askai.notice.empty_body",
                    defaultValue: "Type the text to send after /\(preset.command).",
                    comment: "Shown when a slash command has no text after it"
                ))
                return nil
            }
            guard !preset.model.isEmpty else {
                notice = Self.missingModelNotice
                return nil
            }
            if let schemaError = preset.structuredOutput.validationError {
                notice = Notice(text: schemaError.message, offersSettings: true)
                return nil
            }
            return PendingSend(profile: preset.profile, command: preset.command,
                               text: body, startsConversation: true)
        case .plain(let text):
            guard !text.isEmpty || hasAttachments else { return nil }
            if let profile = conversation.profile {
                let resolved = currentProfile(command: conversation.command, fallback: profile)
                if let schemaError = resolved.structuredOutput.validationError {
                    notice = Notice(text: schemaError.message)
                    return nil
                }
                return PendingSend(profile: resolved,
                                   command: conversation.command, text: text, startsConversation: false)
            }
            var profile = sessionParameterOverrides.applying(to: store.prefs.defaultProfile)
            if let override = effectiveSessionModel {
                profile.model = override
            }
            guard !profile.model.isEmpty else {
                notice = Self.noDefaultModelNotice
                return nil
            }
            if let schemaError = profile.structuredOutput.validationError {
                notice = Notice(text: schemaError.message)
                return nil
            }
            return PendingSend(profile: profile, command: nil, text: text, startsConversation: true)
        }
    }

    /// Latest settings for the conversation's preset, or the default profile
    /// for a plain conversation, so a toggle such as Auto Copy changed
    /// mid-conversation applies to the next follow-up while respecting inline
    /// footer overrides.
    private func currentProfile(command: String?, fallback: AskAIProfile) -> AskAIProfile {
        let latest = if let command {
            store.prefs.presets.first { $0.command == command }?.profile
        } else {
            store.prefs.defaultProfile
        }
        var resolved = (latest.flatMap { !$0.model.isEmpty ? $0 : nil }) ?? fallback
        if let override = effectiveSessionModel {
            resolved.model = override
        }
        return sessionParameterOverrides.applying(to: resolved)
    }

    /// Nil when "another server" is chosen but its address is empty or invalid.
    func currentEndpoint() -> AskAIEndpoint? {
        if let endpointOverride { return endpointOverride }
        guard let config = services?.config else { return nil }
        return store.prefs.currentEndpoint(local: config)
    }

    private func makeChatClient(endpoint: AskAIEndpoint, url: URL) -> any ChatStreaming {
        chatClientFactory?(endpoint, url) ?? ChatCompletionClient(url: url, apiKey: endpoint.apiKey)
    }

    func listModels(on endpoint: AskAIEndpoint) async throws -> [ModelDTO] {
        if endpoint.isRemote { return try await endpoint.remoteModels() }
        guard let client = services?.client else { throw OMLXClientError.invalidURL }
        return try await client.listModels().models
    }

    func displayName(for modelID: String) -> String {
        modelNames[modelID] ?? modelID
    }

    func updateModelMetadata(from models: [ModelDTO]) {
        modelTypes = Dictionary(models.map { ($0.id, $0.modelType ?? "") },
                                uniquingKeysWith: { first, _ in first })
        modelNames = Dictionary(models.map { ($0.id, $0.apiModelName) },
                                uniquingKeysWith: { first, _ in first })
    }

    private func dropModelTypesIfServerChanged() {
        let current = currentEndpoint()
        if current != modelTypesSource {
            modelTypes = [:]
            modelNames = [:]
            availableModels = []
            modelTypesSource = current
        }
        if current != mcpToolsSource {
            mcpTools = []
            mcpToolsSource = nil
        }
    }

    private func resolvedTools(for profile: AskAIProfile) -> (tools: [ChatTool], mcpToolNames: Set<String>) {
        let tools = AskAITool.tools(
            for: profile.tools,
            vision: modelTypes[profile.model] == "vlm",
            mcpTools: mcpTools
        )
        let mcpToolNames = Set(tools.map(\.name)).subtracting(AskAITool.builtInToolNames)
        return (tools, mcpToolNames)
    }

    private func start(_ pending: PendingSend, images: [AskAIImage], files: [AskAIFile], submittedDraft: String) {
        guard let endpoint = currentEndpoint(),
              let url = endpoint.httpURL(path: "/v1/chat/completions")
        else {
            if store.prefs.serverMode == .remote { notice = Self.noServerAddressNotice }
            return
        }
        if pending.startsConversation {
            historyRestoreGeneration += 1
            archiveCurrentConversation()
            if pending.command != nil {
                sessionParameterOverrides = AskAISessionParameterOverrides()
            }
            conversation.begin(profile: pending.profile, command: pending.command,
                               context: PromptContext(app: sourceApp))
        } else {
            conversation.updateProfile(pending.profile, context: PromptContext(app: sourceApp))
        }
        let (tools, mcpToolNames) = resolvedTools(for: pending.profile)
        let runner = tools.isEmpty ? nil : AskAIToolRunner(endpoint: endpoint, mcpToolNames: mcpToolNames)
        // A reset during the image check leaves nothing to follow up on.
        // Keep the input so the user can send again.
        guard conversation.send(pending.text, images: images, files: files,
                                gpuPowerLimitW: store.prefs.requestGPUPowerLimit,
                                tools: tools,
                                using: makeChatClient(endpoint: endpoint, url: url),
                                runner: runner)
        else { return }
        if draft == submittedDraft { draft = "" }
        attachments.removeAll { images.contains($0) }
        fileAttachments.removeAll { files.contains($0) }
    }

    func retryTurn(_ turnID: UUID) {
        guard !conversation.isStreaming, !isSubmitting,
              let profile = conversation.profile,
              conversation.turns.contains(where: { $0.id == turnID && $0.error != nil })
        else { return }
        guard let endpoint = currentEndpoint(),
              let url = endpoint.httpURL(path: "/v1/chat/completions")
        else {
            if store.prefs.serverMode == .remote { notice = Self.noServerAddressNotice }
            return
        }
        notice = nil
        clearEditingState()
        dropModelTypesIfServerChanged()
        let latestProfile = currentProfile(command: conversation.command, fallback: profile)
        if let schemaError = latestProfile.structuredOutput.validationError {
            notice = Notice(text: schemaError.message)
            return
        }
        let performRetry: @MainActor () -> Void = {
            self.conversation.updateProfile(latestProfile, context: PromptContext(app: self.sourceApp))
            let (tools, mcpToolNames) = self.resolvedTools(for: latestProfile)
            let runner = tools.isEmpty ? nil : AskAIToolRunner(endpoint: endpoint, mcpToolNames: mcpToolNames)
            self.conversation.retry(
                turnID,
                gpuPowerLimitW: self.store.prefs.requestGPUPowerLimit,
                tools: tools,
                using: self.makeChatClient(endpoint: endpoint, url: url),
                runner: runner
            )
        }
        let needsMCPTools = latestProfile.tools.enabled && latestProfile.tools.mcpTools
            && mcpToolsSource != endpoint
        guard needsMCPTools else {
            performRetry()
            return
        }
        isSubmitting = true
        Task {
            defer { isSubmitting = false }
            await refreshMCPTools()
            performRetry()
        }
    }

    func beginEditingTurn(_ turnID: UUID) {
        guard !conversation.isStreaming, !isSubmitting,
              let turn = conversation.turns.first(where: { $0.id == turnID && !$0.isStreaming })
        else { return }
        notice = nil
        editingTurnID = turn.id
        editingText = turn.question
    }

    func cancelEditing() {
        guard editingTurnID != nil else { return }
        clearEditingState()
        inputFocus.focus()
    }

    func submitEdit() {
        guard let turnID = editingTurnID else { return }
        editTurn(turnID, question: editingText)
    }

    func editTurn(_ turnID: UUID, question: String) {
        guard !conversation.isStreaming, !isSubmitting,
              let profile = conversation.profile,
              let turn = conversation.turns.first(where: { $0.id == turnID && !$0.isStreaming })
        else { return }
        let trimmed = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !turn.images.isEmpty || !turn.files.isEmpty else { return }
        runTurnPreflight(for: turn, profile: profile) { latestProfile, url, endpoint, tools, runner in
            self.conversation.updateProfile(latestProfile, context: PromptContext(app: self.sourceApp))
            if self.conversation.edit(
                turnID,
                question: trimmed,
                gpuPowerLimitW: self.store.prefs.requestGPUPowerLimit,
                tools: tools,
                using: self.makeChatClient(endpoint: endpoint, url: url),
                runner: runner
            ) {
                self.clearEditingState()
                self.inputFocus.focus()
            }
        }
    }

    func regenerateTurn(_ turnID: UUID) {
        guard !conversation.isStreaming, !isSubmitting,
              let profile = conversation.profile,
              let turn = conversation.turns.first(where: { $0.id == turnID && !$0.isStreaming && $0.error == nil })
        else { return }
        clearEditingState()
        runTurnPreflight(for: turn, profile: profile) { latestProfile, url, endpoint, tools, runner in
            self.conversation.updateProfile(latestProfile, context: PromptContext(app: self.sourceApp))
            self.conversation.regenerate(
                turnID,
                gpuPowerLimitW: self.store.prefs.requestGPUPowerLimit,
                tools: tools,
                using: self.makeChatClient(endpoint: endpoint, url: url),
                runner: runner
            )
        }
    }

    private func runTurnPreflight(
        for turn: AskAIConversation.Turn,
        profile: AskAIProfile,
        action: @escaping @MainActor (AskAIProfile, URL, AskAIEndpoint, [ChatTool], (any AskAIToolRunning)?) -> Void
    ) {
        guard let endpoint = currentEndpoint(),
              let url = endpoint.httpURL(path: "/v1/chat/completions")
        else {
            if store.prefs.serverMode == .remote { notice = Self.noServerAddressNotice }
            return
        }
        notice = nil
        dropModelTypesIfServerChanged()
        let latestProfile = currentProfile(command: conversation.command, fallback: profile)
        if let schemaError = latestProfile.structuredOutput.validationError {
            notice = Notice(text: schemaError.message)
            return
        }
        let model = latestProfile.model
        let needsModelType = latestProfile.tools.enabled && latestProfile.tools.screenCapture
            && modelTypes[model] == nil
        let needsMCPTools = latestProfile.tools.enabled && latestProfile.tools.mcpTools
            && mcpToolsSource != endpoint
        let performAction: @MainActor () -> Void = {
            let (tools, mcpToolNames) = self.resolvedTools(for: latestProfile)
            let runner = tools.isEmpty ? nil : AskAIToolRunner(endpoint: endpoint, mcpToolNames: mcpToolNames)
            action(latestProfile, url, endpoint, tools, runner)
        }
        guard !turn.images.isEmpty || needsModelType || needsMCPTools else {
            performAction()
            return
        }
        isSubmitting = true
        Task {
            defer { isSubmitting = false }
            if !turn.images.isEmpty, let refusal = await imageRefusal(model: model) {
                notice = refusal
                return
            }
            if needsModelType, modelTypes[model] == nil {
                await refreshAvailableModels()
            }
            if needsMCPTools {
                await refreshMCPTools()
            }
            performAction()
        }
    }

    private func clearEditingState() {
        editingTurnID = nil
        editingText = ""
    }

    /// Nil for a vision model, otherwise the notice that explains why images
    /// cannot go to `model`.
    func imageRefusal(model: String) async -> Notice? {
        if modelTypes[model] == nil {
            await refreshAvailableModels()
        }
        let name = displayName(for: model)
        switch modelTypes[model] {
        case .some("vlm"):
            return nil
        case .none:
            return Notice(text: String(
                localized: "askai.notice.model_type_unknown",
                defaultValue: "Couldn't check whether \(name) reads images. Make sure the server is running.",
                comment: "Shown when the model list cannot be loaded to check image support"
            ))
        default:
            let visionModel = Self.preferredVisionModel(in: availableModels)?.id
            return Notice(text: String(
                localized: "askai.notice.model_no_images",
                defaultValue: "\(name) can't read images. Use a vision (VLM) model for questions with images.",
                comment: "Shown when an image is pasted or sent but the target model is not a vision model"
            ), offersSettings: visionModel == nil, suggestedVisionModel: visionModel)
        }
    }

    func applyFetchedModels(_ models: [ModelDTO]) {
        availableModels = models.filter { Self.isChatModel($0) }
        updateModelMetadata(from: models)
    }

    func refreshAvailableModels() async {
        dropModelTypesIfServerChanged()
        guard let endpoint = currentEndpoint(),
              let models = try? await listModels(on: endpoint) else { return }
        guard currentEndpoint() == endpoint else { return }
        modelTypesSource = endpoint
        applyFetchedModels(models)
    }

    func refreshMCPTools(force: Bool = false, session: URLSession = AskAIToolRunner.defaultSession) async {
        dropModelTypesIfServerChanged()
        guard let endpoint = currentEndpoint() else { return }
        if !force, mcpToolsSource == endpoint { return }
        guard let fetched = await AskAITool.fetchMCPTools(from: endpoint, session: session) else { return }
        guard currentEndpoint() == endpoint else { return }
        mcpTools = fetched
        mcpToolsSource = endpoint
    }

    private static func unknownPresetNotice(_ command: String) -> Notice {
        Notice(
            text: String(localized: "askai.notice.unknown_preset",
                         defaultValue: "No preset named /\(command). Add it in Ask AI settings.",
                         comment: "Shown when the typed slash command matches no preset"),
            offersSettings: true
        )
    }

    private static var noServerAddressNotice: Notice {
        Notice(
            text: String(localized: "askai.notice.no_server_address",
                         defaultValue: "Enter the other server's address in Ask AI settings.",
                         comment: "Shown when Ask AI is set to use another server but its address is empty or not valid"),
            offersSettings: true
        )
    }

    private static var noDefaultModelNotice: Notice {
        Notice(
            text: String(localized: "askai.notice.no_default_model",
                         defaultValue: "Choose a default model in Ask AI settings.",
                         comment: "Shown when a plain question is sent with no default model"),
            offersSettings: true
        )
    }

    private static var missingModelNotice: Notice {
        Notice(text: AskAIPresetValidation.missingModel.message, offersSettings: true)
    }

    // MARK: - Attachments

    /// Handles a paste or drop that carries images or supported document/code files.
    /// Returns false to let the text view paste normally. Images require a vision
    /// model; document and code files are allowed on text-only models.
    func attach(from pasteboard: NSPasteboard) -> Bool {
        let imageSources = AskAIImage.sources(on: pasteboard)
        let fileURLs = AskAIFile.urls(on: pasteboard)
        guard !imageSources.isEmpty || !fileURLs.isEmpty else { return false }
        notice = nil
        if !fileURLs.isEmpty {
            loadFiles(from: fileURLs)
        }
        if !imageSources.isEmpty {
            loadImages(from: imageSources)
        }
        return true
    }

    /// Opens a file picker for images, PDFs, Office documents, Markdown, and source code.
    func pickAttachments() {
        guard !isPickingFiles else { return }
        isPickingFiles = true
        let openPanel = NSOpenPanel()
        openPanel.canChooseFiles = true
        openPanel.canChooseDirectories = false
        openPanel.allowsMultipleSelection = true
        openPanel.allowedContentTypes = AskAIFile.allowedPickerContentTypes
        openPanel.prompt = String(
            localized: "askai.attach.picker.prompt",
            defaultValue: "Attach",
            comment: "NSOpenPanel button label for attaching files to Ask AI"
        )
        Task { @MainActor [weak self] in
            guard let self else { return }
            let response = await openPanel.begin()
            self.isPickingFiles = false
            if response == .OK {
                self.attachURLs(openPanel.urls)
            }
            self.panel?.refocus()
            self.inputFocus.focus()
        }
    }

    func attachURLs(_ urls: [URL]) {
        guard !urls.isEmpty else { return }
        notice = nil
        var imageSources: [AskAIImage.Source] = []
        var fileURLs: [URL] = []
        for url in urls {
            if let type = UTType(filenameExtension: url.pathExtension), type.conforms(to: .image) {
                imageSources.append(.file(url))
            } else {
                fileURLs.append(url)
            }
        }
        if !fileURLs.isEmpty {
            loadFiles(from: fileURLs)
        }
        if !imageSources.isEmpty {
            loadImages(from: imageSources)
        }
    }

    private func loadImages(from sources: [AskAIImage.Source]) {
        guard let model = imageTargetModel() else { return }
        loadingAttachments += 1
        Task {
            defer { finishAttachmentLoad() }
            if let refusal = await imageRefusal(model: model) {
                notice = refusal
                submitAfterAttachments = false
                return
            }
            for source in sources {
                guard let image = await AskAIImage.make(from: source) else { continue }
                guard attachments.count < AskAIImage.maxCount else {
                    notice = Notice(text: String(
                        localized: "askai.notice.too_many_images",
                        defaultValue: "You can attach up to \(AskAIImage.maxCount) images.",
                        comment: "Shown when more images are pasted than the Ask AI limit"
                    ))
                    break
                }
                attachments.append(image)
            }
        }
    }

    private func loadFiles(from urls: [URL]) {
        loadingAttachments += 1
        Task {
            defer { finishAttachmentLoad() }
            for url in urls {
                guard fileAttachments.count < AskAIFile.maxCount else {
                    notice = Notice(text: String(
                        localized: "askai.notice.too_many_files",
                        defaultValue: "You can attach up to \(AskAIFile.maxCount) files.",
                        comment: "Shown when more files are attached than the Ask AI limit"
                    ))
                    break
                }
                switch await AskAIFile.make(from: url) {
                case .success(let file):
                    fileAttachments.append(file)
                case .failure(let error):
                    notice = Notice(text: error.localizedDescription)
                }
            }
        }
    }

    /// Model the next send would go to. Nil after setting the notice that
    /// says why there is none.
    private func imageTargetModel() -> String? {
        switch AskAIInput.parse(draft, presets: store.prefs.presets) {
        case .unknownCommand(let command):
            notice = Self.unknownPresetNotice(command)
            return nil
        case .preset(let preset, _):
            guard !preset.model.isEmpty else {
                notice = Self.missingModelNotice
                return nil
            }
            return preset.model
        case .plain:
            let model: String
            if let profile = conversation.profile {
                model = currentProfile(command: conversation.command, fallback: profile).model
            } else {
                model = effectiveSessionModel ?? store.prefs.defaultModel
            }
            guard !model.isEmpty else {
                notice = Self.noDefaultModelNotice
                return nil
            }
            return model
        }
    }

    private func finishAttachmentLoad() {
        loadingAttachments -= 1
        guard loadingAttachments == 0, submitAfterAttachments else { return }
        submitAfterAttachments = false
        submit()
    }

    func removeAttachment(_ id: UUID) {
        attachments.removeAll { $0.id == id }
    }

    func removeFileAttachment(_ id: UUID) {
        fileAttachments.removeAll { $0.id == id }
    }

    private func escape() {
        if showsParameters {
            showsParameters = false
        } else if showsHistory {
            showsHistory = false
        } else if editingTurnID != nil {
            cancelEditing()
        } else if !visibleSuggestions.isEmpty {
            suggestionsDismissed = true
        } else if conversation.isStreaming {
            conversation.stop()
        } else {
            hidePanel()
        }
    }

    private func moveSuggestion(by delta: Int) {
        let count = visibleSuggestions.count
        guard count > 0 else { return }
        selectedSuggestion = (selectedSuggestion + delta + count) % count
    }

    func acceptSuggestion(at index: Int? = nil) {
        let list = visibleSuggestions
        guard !list.isEmpty else { return }
        let preset = list[min(index ?? selectedSuggestion, list.count - 1)]
        draft = "/\(preset.command) "
        inputFocus.focus()
    }

    private func copyLastAnswer() {
        guard let answer = conversation.lastAnswer?.trimmingCharacters(in: .whitespacesAndNewlines),
              !answer.isEmpty else { return }
        copyFeedback.copy(answer)
    }
}
