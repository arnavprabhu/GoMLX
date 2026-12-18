// First-run welcome wizard. Three-step flow: product intro, setup, and
// success. The setup step persists config and spawns the server.
//
// Architecture
//   • `WelcomeWindowController` is the AppKit owner of the NSWindow + the
//     SwiftUI `WelcomeView`. AppDelegate creates one on first run only —
//     returning users never see this window.
//   • `WelcomeViewModel` is a @MainActor @Observable class holding the wizard
//     state across pages, the validation, and the "Start Server" action.
//
// First-run trigger lives in `AppDelegate` (PR 10 addition). When settings.json
// already exists (re-entry), the Welcome page is skipped via app boot flow.

import AppKit
import SwiftUI

// MARK: - Window controller

@MainActor
final class WelcomeWindowController: NSObject, NSWindowDelegate {
    static let willCloseNotification = Notification.Name("OMLXWelcomeWillClose")

    private var window: NSWindow?
    private var vm: WelcomeViewModel?
    private weak var services: AppServices?
    private weak var server: ServerProcess?
    private let openAppView: () -> Void
    private let didFinish: (AppConfig, ServerProcess?) -> Void

    init(
        services: AppServices,
        server: ServerProcess?,
        openAppView: @escaping () -> Void = {},
        didFinish: @escaping (AppConfig, ServerProcess?) -> Void
    ) {
        self.services = services
        self.server = server
        self.openAppView = openAppView
        self.didFinish = didFinish
        super.init()
    }

    func show() {
        if let window {
            window.makeKeyAndOrderFront(self)
            NSApp.activate()
            return
        }
        guard let services else { return }

        let vm = WelcomeViewModel(services: services, server: server)
        vm.onFinish = { [weak self] config, server in
            guard let self else { return }
            self.didFinish(config, server)
        }
        vm.onOpenAppView = { [weak self] in
            self?.openAppView()
            self?.close()
        }
        vm.onOpenDashboard = { [weak self] in
            self?.close()
        }
        vm.onClose = { [weak self] in
            self?.close()
        }
        self.vm = vm

        let root = WelcomeView(vm: vm)
            .environment(services)

        let hosting = NSHostingController(rootView: root)
        hosting.view.frame = NSRect(x: 0, y: 0, width: 680, height: 620)

        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 680, height: 620),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        win.title = String(localized: "welcome.window.title",
                           defaultValue: "Welcome to \(DistributionConfig.productName())",
                           comment: "Window title bar text for the Welcome wizard")
        win.titleVisibility = .hidden
        win.titlebarAppearsTransparent = true
        win.titlebarSeparatorStyle = .none
        win.backgroundColor = .windowBackgroundColor
        win.isMovableByWindowBackground = true
        win.contentViewController = hosting
        win.center()
        win.delegate = self
        win.isReleasedWhenClosed = false
        self.window = win

        win.makeKeyAndOrderFront(self)
        NSApp.activate()
    }

    func close() {
        window?.close()
    }

    // NSWindowDelegate

    nonisolated func windowWillClose(_ notification: Notification) {
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                self.handleWillClose()
            }
        }
    }

    /// Closing before Start Server opens the native app in an unconfigured
    /// state rather than terminating.
    private func handleWillClose() {
        NotificationCenter.default.post(
            name: WelcomeWindowController.willCloseNotification,
            object: nil
        )
    }
}

// MARK: - View model

enum WelcomeStep: Equatable, Sendable {
    case intro
    case setup
    case starterModel
    case complete
}

enum StartupHealthResult: Equatable, Sendable {
    case healthy
    case failed(String)
    case timedOut
}

@MainActor
@Observable
final class WelcomeViewModel {
    var step: WelcomeStep = .intro
    var basePath: String
    var modelDir: String
    var ollamaStorePath: String? = nil
    var ollamaModelCount: Int = 0
    var ollamaModelsEnabled: Bool = false
    var lmstudioStorePath: String? = nil
    var lmstudioModelCount: Int = 0
    var lmstudioModelsEnabled: Bool = false
    var portText: String
    var apiKey: String = ""
    var keylessLocalMode: Bool = false
    var lastError: String?
    var apiKeyWarning: String?
    var startupFailed: Bool = false
    var isStarting: Bool = false
    var startCompleted: Bool = false

    // Starter model step state
    var starterRecommendations: HFRecommendationsResponse?
    var starterModels: [RecommendationItemDTO] = []
    var isLoadingStarterModels: Bool = false
    var starterError: String?
    var activeDownloadRepoID: String?
    var activeDownloadTask: HFTaskDTO?
    var isStartingDownload: Bool = false
    var downloadedStarterModelID: String?
    var downloadedStarterModelName: String?

    @ObservationIgnored var onFinish: ((AppConfig, ServerProcess?) -> Void)?
    @ObservationIgnored var onOpenAppView: (() -> Void)?
    @ObservationIgnored var onOpenDashboard: (() -> Void)?
    @ObservationIgnored var onClose: (() -> Void)?

    @ObservationIgnored private weak var services: AppServices?
    @ObservationIgnored private weak var server: ServerProcess?
    @ObservationIgnored private var starterPollTask: Task<Void, Never>?
    @ObservationIgnored private var lastFailedDownloadItem: RecommendationItemDTO?

    init(services: AppServices, server: ServerProcess?) {
        self.services = services
        self.server = server
        let cfg = services.config
        self.basePath = cfg.basePath.isEmpty ? AppConfig.defaultBasePath() : cfg.basePath
        self.modelDir = cfg.modelDir
        self.portText = String(cfg.port)
        let existingKey = cfg.apiKey?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        self.apiKey = existingKey.isEmpty ? APIKeyGenerator.random() : existingKey
        let ollamaDir = AppConfig.defaultOllamaModelsDir()
        if let count = AppConfig.detectedOllamaModelCount(at: ollamaDir) {
            self.ollamaStorePath = ollamaDir
            self.ollamaModelCount = count
            self.ollamaModelsEnabled = cfg.ollamaModelsEnabled
        }
        let lmstudioDir = AppConfig.defaultLMStudioModelsDir()
        if let count = AppConfig.detectedLMStudioModelCount(at: lmstudioDir) {
            self.lmstudioStorePath = lmstudioDir
            self.lmstudioModelCount = count
            self.lmstudioModelsEnabled = cfg.lmstudioModelsEnabled
        }
    }

    /// Non-empty API key configured for this server, or `nil` in keyless mode.
    var configuredApiKey: String? {
        guard !keylessLocalMode else { return nil }
        let trimmed = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Single-page validation gate — runs Storage + API-key checks in
    /// sequence and surfaces the first failure into `lastError`.
    func validateSetup() -> Bool {
        if keylessLocalMode {
            return validateStorage()
        }
        return validateStorage() && validateApiKey()
    }

    func beginSetup() {
        step = .setup
        lastError = nil
    }

    func backToIntro() {
        guard !isStarting else { return }
        step = .intro
        lastError = nil
    }

    func backToSetup() {
        guard !isStarting && !isDownloadingStarterModel else { return }
        step = .setup
        starterError = nil
    }

    var isDownloadingStarterModel: Bool {
        if isStartingDownload { return true }
        return activeDownloadTask?.isActive ?? false
    }

    func skipStarterModel() {
        starterPollTask?.cancel()
        starterPollTask = nil
        starterError = nil
        step = .complete
    }

    func requestClose() {
        starterPollTask?.cancel()
        starterPollTask = nil
        onClose?()
    }

    // MARK: Starter models

    /// Selects up to `limit` unique chat-capable starter models from the
    /// hardware recommendations response, ordered best -> faster -> bigger -> precise.
    static func selectStarterModels(
        from response: HFRecommendationsResponse,
        limit: Int = 3
    ) -> [RecommendationItemDTO] {
        guard limit > 0 else { return [] }
        let candidates = response.sections.best
            + response.sections.faster
            + response.sections.bigger
            + response.sections.precise
        var seen = Set<String>()
        var selected: [RecommendationItemDTO] = []
        for item in candidates {
            let type = item.modelType.lowercased()
            guard type.isEmpty || type == "llm" || type == "vlm" else { continue }
            guard seen.insert(item.repoId).inserted else { continue }
            selected.append(item)
            if selected.count == limit { break }
        }
        return selected
    }

    /// Evaluates how comfortably a recommended starter model fits in usable memory.
    static func starterFitStatus(
        for item: RecommendationItemDTO,
        usableBytes: Int64
    ) -> MemoryFitStatus {
        guard usableBytes > 0, item.residentBytes > 0 else { return .unknown }
        let ratio = Double(item.residentBytes) / Double(usableBytes)
        return MemoryFitEvaluator.classify(ratio: ratio)
    }

    func loadStarterModels() async {
        guard let services else { return }
        isLoadingStarterModels = true
        starterError = nil
        lastFailedDownloadItem = nil
        defer { isLoadingStarterModels = false }
        do {
            let response = try await services.client.getHFRecommendations()
            starterRecommendations = response
            starterModels = Self.selectStarterModels(from: response, limit: 3)
        } catch {
            starterError = String(
                localized: "welcome.starter.error.load",
                defaultValue: "Could not load starter model recommendations: \(error.omlxDescription)",
                comment: "Inline error banner when fetching starter model recommendations fails"
            )
        }
    }

    func downloadStarterModel(_ item: RecommendationItemDTO) async {
        guard let services, !isDownloadingStarterModel else { return }
        isStartingDownload = true
        starterError = nil
        lastFailedDownloadItem = nil
        activeDownloadRepoID = item.repoId
        do {
            let response = try await services.client.startHFDownload(repoId: item.repoId, files: nil)
            activeDownloadTask = response.task
            isStartingDownload = false
            startPollingStarterDownload(repoId: item.repoId, displayName: item.name, taskId: response.task?.taskId)
        } catch {
            isStartingDownload = false
            activeDownloadRepoID = nil
            activeDownloadTask = nil
            lastFailedDownloadItem = item
            starterError = String(
                localized: "welcome.starter.error.download",
                defaultValue: "Could not start download for \(item.name): \(error.omlxDescription)",
                comment: "Inline error banner when starting a starter model download fails"
            )
        }
    }

    func retryStarterAction() {
        if let failedItem = lastFailedDownloadItem {
            Task { await downloadStarterModel(failedItem) }
        } else {
            Task { await loadStarterModels() }
        }
    }

    private func startPollingStarterDownload(repoId: String, displayName: String, taskId: String?) {
        starterPollTask?.cancel()
        starterPollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, let services = self.services else { return }
                if let tasks = try? await services.client.listHFTasks().tasks {
                    let matched = tasks.first { task in
                        if let taskId, !taskId.isEmpty {
                            return task.taskId == taskId
                        }
                        return task.repoId == repoId
                    }
                    if let matched {
                        self.activeDownloadTask = matched
                        switch matched.statusEnum {
                        case .completed:
                            let resolvedID = await self.resolveDownloadedModelID(repoId: repoId)
                            self.downloadedStarterModelID = resolvedID
                            self.downloadedStarterModelName = displayName
                            self.activeDownloadRepoID = nil
                            self.starterPollTask = nil
                            if self.step == .starterModel {
                                self.step = .complete
                            }
                            return
                        case .failed:
                            let reason = matched.error.isEmpty
                                ? String(localized: "welcome.starter.error.unknown",
                                         defaultValue: "Download failed.",
                                         comment: "Fallback error when a starter model download fails without details")
                                : matched.error
                            self.starterError = reason
                            self.activeDownloadRepoID = nil
                            self.lastFailedDownloadItem = self.starterModels.first { $0.repoId == repoId }
                            self.starterPollTask = nil
                            return
                        case .cancelled:
                            self.activeDownloadRepoID = nil
                            self.activeDownloadTask = nil
                            self.starterPollTask = nil
                            return
                        case .pending, .downloading, .paused, .none:
                            break
                        }
                    }
                }
                try? await Task.sleep(for: .milliseconds(500))
            }
        }
    }

    private func resolveDownloadedModelID(repoId: String) async -> String {
        guard let services else { return repoId }
        let suffix = repoId.split(separator: "/").last.map(String.init)
        if let models = try? await services.client.listModels().models {
            if let exact = models.first(where: { $0.id == repoId }) {
                return exact.id
            }
            if let suffix, let bySuffix = models.first(where: { $0.id == suffix || $0.id.hasSuffix("/\(suffix)") }) {
                return bySuffix.id
            }
        }
        return repoId
    }

    // MARK: Validation

    func validateStorage() -> Bool {
        let trimmedBase = basePath.trimmingCharacters(in: .whitespaces)
        guard !trimmedBase.isEmpty else {
            lastError = String(localized: "welcome.error.base_dir_required",
                               defaultValue: "Base directory is required.",
                               comment: "Welcome wizard validation: empty base path")
            return false
        }
        guard let port = Int(portText.trimmingCharacters(in: .whitespaces)),
              (1...65535).contains(port) else {
            lastError = String(localized: "welcome.error.port_out_of_range",
                               defaultValue: "Port must be a number between 1 and 65535.",
                               comment: "Welcome wizard validation: port not in valid range")
            return false
        }
        _ = port
        lastError = nil
        return true
    }

    func validateApiKey() -> Bool {
        let key = apiKey.trimmingCharacters(in: .whitespaces)
        guard key.count >= 4 else {
            lastError = String(localized: "welcome.error.key_too_short",
                               defaultValue: "API key must be at least 4 characters.",
                               comment: "Welcome wizard validation: api key below min length")
            return false
        }
        guard !key.contains(where: { $0.isWhitespace }) else {
            lastError = String(localized: "welcome.error.key_whitespace",
                               defaultValue: "API key must not contain whitespace.",
                               comment: "Welcome wizard validation: api key contains spaces")
            return false
        }
        guard key.unicodeScalars.allSatisfy({ $0.value >= 0x20 && $0.value < 0x7F }) else {
            lastError = String(localized: "welcome.error.key_non_ascii",
                               defaultValue: "API key must contain only printable ASCII.",
                               comment: "Welcome wizard validation: api key has non-printable or non-ASCII chars")
            return false
        }
        lastError = nil
        return true
    }

    // MARK: Folder picker

    func browseBaseDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = String(localized: "welcome.browse.prompt",
                              defaultValue: "Select",
                              comment: "NSOpenPanel button label for the Welcome wizard's folder pickers")
        panel.message = String(localized: "welcome.browse.base_message",
                               defaultValue: "Choose a parent folder. An .omlx directory will be created inside it.",
                               comment: "NSOpenPanel message when picking the Base Directory in Welcome wizard")
        if panel.runModal() == .OK, let url = panel.url {
            basePath = url.appendingPathComponent(".omlx", isDirectory: true).path
        }
    }

    func browseModelDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = String(localized: "welcome.browse.prompt",
                              defaultValue: "Select",
                              comment: "NSOpenPanel button label for the Welcome wizard's folder pickers")
        panel.message = String(localized: "welcome.browse.model_message",
                               defaultValue: "Choose the directory containing your model files.",
                               comment: "NSOpenPanel message when picking the Model Directory in Welcome wizard")
        if panel.runModal() == .OK, let url = panel.url {
            modelDir = url.path
        }
    }

    // MARK: Finish

    func startServer() async -> Bool {
        guard let services else { return false }
        isStarting = true
        lastError = nil
        apiKeyWarning = nil
        startupFailed = false
        defer { isStarting = false }

        // 1. Persist AppConfig.
        guard let port = Int(portText.trimmingCharacters(in: .whitespaces)) else {
            lastError = String(localized: "welcome.error.invalid_port",
                               defaultValue: "Invalid port.",
                               comment: "Welcome wizard: port field couldn't be parsed as an integer")
            return false
        }
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespaces)
        let resolvedBase = ((basePath.trimmingCharacters(in: .whitespaces)
                             as NSString).expandingTildeInPath as NSString)
            .standardizingPath
        var config = services.config
        config.bindAddress = "127.0.0.1"
        config.basePath = resolvedBase
        config.port = port
        // modelDir is always a literal path. The wizard's "Reset" button
        // clears the field — interpret that as "use the default for the
        // basePath I just picked" rather than persisting an empty string.
        let trimmedDir = modelDir.trimmingCharacters(in: .whitespaces)
        let resolvedModelDir = trimmedDir.isEmpty
            ? AppConfig.defaultModelDir(forBasePath: resolvedBase)
            : trimmedDir
        config.setModelDirs([resolvedModelDir])
        config.ollamaModelsEnabled = ollamaStorePath != nil && ollamaModelsEnabled
        config.lmstudioModelsEnabled = lmstudioStorePath != nil && lmstudioModelsEnabled
        // hf_endpoint is set later from Downloads → "HF Mirror" — we don't
        // touch the existing value here so a returning user's mirror choice
        // survives a re-entry into the wizard.
        config.apiKey = keylessLocalMode ? nil : trimmedKey

        // Ensure the base directory exists before spawning the server. The
        // Python child creates `<base>/settings.json` on first start; if the
        // directory is missing, it bails with "Cannot create directory".
        do {
            try FileManager.default.createDirectory(
                at: URL(fileURLWithPath: resolvedBase),
                withIntermediateDirectories: true
            )
        } catch {
            lastError = String(localized: "welcome.error.mkdir_failed",
                               defaultValue: "Cannot create base directory: \(error.localizedDescription)",
                               comment: "Welcome wizard: mkdir on the base path failed; placeholder is the system error message")
            return false
        }

        // When the user kept the default ~/.omlx, clear every override.
        let isDefault = (resolvedBase == AppConfig.defaultBasePath())
        AppConfig.persistBasePath(isDefault ? nil : resolvedBase)

        do {
            try config.save()
        } catch {
            lastError = String(localized: "welcome.error.save_config_failed",
                               defaultValue: "Failed to save config: \(error.localizedDescription)",
                               comment: "Welcome wizard: writing settings.json failed; placeholder is the system error message")
            return false
        }
        services.updateConfig(config)

        // 2. Build a ServerProcess if AppDelegate didn't already pre-stage one
        // (first-run path defers spawning until the wizard finishes).
        let proc: ServerProcess
        if let existing = server {
            proc = existing
        } else {
            do {
                let runtime = try PythonRuntime.resolve()
                proc = ServerProcess(
                    runtime: runtime,
                    bindAddress: config.bindAddress,
                    port: config.port,
                    basePath: URL(fileURLWithPath: config.basePath, isDirectory: true)
                )
            } catch {
                lastError = String(localized: "welcome.error.python_runtime_failed",
                                   defaultValue: "Failed to locate Python runtime: \(error.localizedDescription)",
                                   comment: "Welcome wizard: PythonRuntime.resolve() threw; placeholder is the system error message")
                return false
            }
        }
        self.server = proc
        services.bind(server: proc)

        // 3. Start the server (port-conflict surfaces inline; user can edit
        // the port and tap again).
        do {
            switch try proc.start() {
            case .started, .alreadyRunning:
                break
            case .portConflict(let conflict):
                startupFailed = true
                lastError = conflict.isOMLX
                    ? String(localized: "welcome.error.port_in_use_omlx",
                             defaultValue: "Port \(String(config.port)) is already in use (\(DistributionConfig.productName()) server already running).",
                             comment: "Welcome wizard: bind() failed because another oMLX instance owns the port")
                    : String(localized: "welcome.error.port_in_use",
                             defaultValue: "Port \(String(config.port)) is already in use.",
                             comment: "Welcome wizard: bind() failed because some other process owns the port")
                return false
            }
        } catch {
            startupFailed = true
            lastError = String(localized: "welcome.error.start_server_failed",
                               defaultValue: "Failed to start server: \(error.localizedDescription)",
                               comment: "Welcome wizard: ServerProcess.start() threw; placeholder is the system error message")
            return false
        }

        // 4. Verify the server becomes healthy before advancing to completion.
        // Give the server a beat to bind, then wait until /health confirms
        // `.running` (cap 8s so a hung server doesn't freeze the wizard).
        try? await Task.sleep(for: .milliseconds(500))
        let health = await waitUntilHealthyOrTimeout(proc: proc, timeout: 8)
        switch health {
        case .healthy:
            break
        case .failed(let reason):
            await proc.stop()
            startupFailed = true
            lastError = String(localized: "welcome.error.startup_failed",
                               defaultValue: "Server failed to start: \(reason)",
                               comment: "Welcome wizard: server crashed or failed during startup; placeholder is the failure reason")
            return false
        case .timedOut:
            await proc.stop()
            startupFailed = true
            lastError = String(localized: "welcome.error.startup_timeout",
                               defaultValue: "Server did not become healthy within 8 seconds. Check the server logs or try another port.",
                               comment: "Welcome wizard: server did not answer /health before timeout")
            return false
        }

        if keylessLocalMode {
            let keylessConfigured = await setupServerKeylessLocal(client: services.client)
            if !keylessConfigured {
                apiKeyWarning = String(localized: "welcome.warning.keyless_setup_failed",
                                       defaultValue: "The server started, but enabling localhost keyless access failed. You can enable it in Security settings.",
                                       comment: "Warning shown on the Welcome completion step when setup-keyless-local failed")
            }
        } else {
            let apiKeyConfigured = await setupServerApiKey(client: services.client, key: trimmedKey)
            if !apiKeyConfigured {
                apiKeyWarning = String(localized: "welcome.warning.api_key_setup_failed",
                                       defaultValue: "The server started, but applying the API key failed. You can verify or update it in Security settings.",
                                       comment: "Warning shown on the Welcome completion step when setup-api-key failed")
            }
        }

        startCompleted = true
        step = .starterModel
        onFinish?(config, proc)
        Task { await loadStarterModels() }
        return true
    }

    func openApp() {
        onOpenAppView?()
    }

    func openServerLogs() {
        MenubarController.openLogFile(server?.serverLogURL ?? ServerProcess.defaultLogURL())
    }

    /// Opens web chat with the downloaded starter model pre-selected.
    /// Uses `MenubarController.webAdminURL` to mint a one-time auto-login code.
    @discardableResult
    func openChat(modelID: String? = nil) -> Bool {
        guard let services else { return false }
        let host = services.config.host
        let port = services.config.port
        let apiKey = services.config.apiKey
        let targetModel = modelID ?? downloadedStarterModelID
        let redirect = MenubarController.chatRedirectPath(forModelID: targetModel)
        guard MenubarController.webAdminURL(host: host, port: port, redirect: redirect) != nil else {
            return false
        }
        Task { @MainActor in
            guard let url = await MenubarController.webAdminURL(
                host: host, port: port, apiKey: apiKey, redirect: redirect
            ) else { return }
            NSWorkspace.shared.open(url)
        }
        onOpenDashboard?()
        return true
    }

    /// Opens the admin dashboard after the setup step has started the server.
    /// Signs in with the key set in the setup step, like the menubar item.
    @discardableResult
    func openWebDashboard() -> Bool {
        guard let services else { return false }
        let host = services.config.host
        let port = services.config.port
        let apiKey = services.config.apiKey
        guard MenubarController.webAdminURL(host: host, port: port) != nil else {
            return false
        }
        Task { @MainActor in
            guard let url = await MenubarController.webAdminURL(
                host: host, port: port, apiKey: apiKey
            ) else { return }
            NSWorkspace.shared.open(url)
        }
        onOpenDashboard?()
        return true
    }

    private func setupServerApiKey(client: OMLXClient, key: String) async -> Bool {
        // Try setup-api-key (fresh install). When the server already has a
        // key set, the endpoint returns 400 — we swallow that and let
        // `OMLXClient`'s 401 auto-login handle the next authenticated call.
        // The server is local-only on first run, so we don't need an
        // explicit login round-trip here.
        do {
            _ = try await client.setupApiKey(key, confirm: key)
            return true
        } catch {
            return false
        }
    }

    private func setupServerKeylessLocal(client: OMLXClient) async -> Bool {
        do {
            _ = try await client.setupKeylessLocal()
            return true
        } catch {
            return false
        }
    }

    static func evaluateHealthState(_ state: ServerProcess.State) -> StartupHealthResult? {
        switch state {
        case .running:
            return .healthy
        case .failed(let message):
            return .failed(message)
        case .stopped:
            return .failed(String(localized: "welcome.error.server_exited",
                                  defaultValue: "The server process exited before becoming ready.",
                                  comment: "Welcome wizard: server process stopped during startup"))
        case .starting, .stopping, .unresponsive:
            return nil
        }
    }

    private func waitUntilHealthyOrTimeout(proc: ServerProcess, timeout: TimeInterval) async -> StartupHealthResult {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if let result = Self.evaluateHealthState(proc.state) {
                return result
            }
            try? await Task.sleep(for: .milliseconds(200))
        }
        if let result = Self.evaluateHealthState(proc.state) {
            return result
        }
        return .timedOut
    }
}

// MARK: - View

struct WelcomeView: View {
    let vm: WelcomeViewModel

    var body: some View {
        ZStack {
            WelcomeBackdrop()
                .ignoresSafeArea()

            VStack(spacing: 0) {
                Group {
                    switch vm.step {
                    case .intro:
                        WelcomeIntroBody()
                    case .setup:
                        WelcomeSetupBody(vm: vm)
                    case .starterModel:
                        WelcomeStarterModelBody(vm: vm)
                    case .complete:
                        WelcomeCompleteBody(vm: vm)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                WelcomeFooter(vm: vm)
            }
        }
        .omlxThemed()
        .frame(width: 680, height: 620)
    }
}

// MARK: - Welcome redesign

private enum WelcomeStyle {
    static let bg = Color(nsColor: .windowBackgroundColor)
    static let panel = Color(nsColor: .controlBackgroundColor)
    static let panelBorder = Color(nsColor: .separatorColor)
    static let text = Color(nsColor: .labelColor)
    static let muted = Color(nsColor: .secondaryLabelColor)
    static let faint = Color(nsColor: .tertiaryLabelColor)
    static let fill = Color(nsColor: .quaternaryLabelColor).opacity(0.16)
    static let accent = Color.accentColor
}

private struct WelcomeBackdrop: View {
    var body: some View {
        WelcomeStyle.bg
    }
}

private struct WelcomeIntroBody: View {
    var body: some View {
        VStack(spacing: 24) {
            Spacer(minLength: 18)
            WelcomeIcon(size: 88)

            VStack(spacing: 14) {
                Text(String(localized: "welcome.header.title",
                            defaultValue: "\(DistributionConfig.productName())",
                            comment: "Main heading shown on the Welcome wizard"))
                    .font(.omlxDisplay(DesignTokens.FontSize.hero, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                Text(String(localized: "welcome.header.subtitle",
                            defaultValue: "Local AI, no more waiting.",
                            comment: "Short tagline under the Welcome wizard's main heading"))
                    .font(.omlxDisplay(25, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                    .multilineTextAlignment(.center)
                Text(String(localized: "welcome.header.tagline",
                            defaultValue: "macOS-native MLX server with smart caching.\nClaude Code, OpenClaw, and Cursor respond in 5 seconds, not 90.",
                            comment: "Sub-tagline under the Welcome wizard's main heading"))
                    .font(.omlxText(DesignTokens.FontSize.title3))
                    .foregroundStyle(WelcomeStyle.muted)
                    .multilineTextAlignment(.center)
                    .lineSpacing(5)
                    .frame(maxWidth: 540)
                    .padding(.top, 6)
            }

            HStack(spacing: 10) {
                FeaturePill(icon: "lock.fill", title: "Localhost")
                FeaturePill(icon: "memorychip", title: "MLX")
                FeaturePill(icon: "bolt.fill", title: "Smart caching")
            }
            .padding(.top, 8)

            Text(String(localized: "welcome.header.meta",
                        defaultValue: "Apple Silicon · macOS-native · Apache 2.0",
                        comment: "Short metadata line on the Welcome intro page"))
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(WelcomeStyle.faint)

            Spacer(minLength: 28)
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 54)
    }
}

private struct WelcomeSetupBody: View {
    @Bindable var vm: WelcomeViewModel
    @State private var keyVisible: Bool = false
    @State private var keyCopied: Bool = false

    private var trimmedKey: String {
        vm.apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        VStack(spacing: 16) {
            WelcomeIcon(size: 58)

            VStack(spacing: 6) {
                Text(String(localized: "welcome.setup.title",
                            defaultValue: "Set up your local server",
                            comment: "Heading on the Welcome setup page"))
                    .font(.omlxDisplay(24, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(String(localized: "welcome.intro",
                            defaultValue: "Choose where models live, pick a port, and configure authentication for apps and the web dashboard.",
                            comment: "Intro paragraph at the top of the Welcome wizard's setup body"))
                    .font(.omlxText(DesignTokens.FontSize.body))
                    .foregroundStyle(WelcomeStyle.muted)
                    .multilineTextAlignment(.center)
                    .lineSpacing(2)
                    .frame(maxWidth: 480)
            }

            VStack(alignment: .leading, spacing: 14) {
                WelcomeNotice(
                    icon: "memorychip.fill",
                    title: String(localized: "welcome.setup.local.title",
                                  defaultValue: "Local server",
                                  comment: "Title for the local server setup card"),
                    text: String(localized: "welcome.setup.local.body",
                                 defaultValue: "\(DistributionConfig.productName()) binds to 127.0.0.1 on first run, so clients on this Mac can use it without exposing the server to your network.",
                                 comment: "Body for the local server setup card")
                )

                VStack(spacing: 0) {
                    SettingRow(
                        icon: "number",
                        title: String(localized: "welcome.storage.port.label",
                                      defaultValue: "Port",
                                      comment: "Row label for the server port field in Welcome wizard"),
                        subtitle: String(localized: "welcome.storage.port.sub",
                                         defaultValue: "Default 8000. Change this only if the port is already in use.",
                                         comment: "Sublabel for the port field with the recommended default")
                    ) {
                        TextInput(text: $vm.portText, mono: true, width: .controlNarrow)
                    }

                    WelcomeDivider()

                    SettingRow(
                        icon: "folder",
                        title: String(localized: "welcome.storage.model_dir.label",
                                      defaultValue: "Model Directory",
                                      comment: "Row label for the Model Directory picker in Welcome wizard"),
                        subtitle: String(localized: "welcome.storage.model_dir.sub",
                                         defaultValue: "Where downloaded models are stored.",
                                         comment: "Sublabel explaining the model directory")
                    ) {
                        HStack(spacing: 8) {
                            Text(vm.modelDir.isEmpty
                                 ? AppConfig.defaultModelDir(forBasePath: vm.basePath)
                                 : vm.modelDir)
                                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(WelcomeStyle.muted)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .frame(width: 232, alignment: .trailing)
                            Button {
                                vm.browseModelDirectory()
                            } label: {
                                Image(systemName: "folder")
                                    .font(.system(size: 13, weight: .semibold))
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                            .disabled(vm.isStarting)
                            .help(String(localized: "welcome.button.browse",
                                         defaultValue: "Browse...",
                                         comment: "Folder picker trigger button in Welcome wizard"))
                        }
                    }

                    if let ollamaPath = vm.ollamaStorePath {
                        WelcomeDivider()

                        SettingRow(
                            icon: "externaldrive",
                            title: String(localized: "welcome.storage.ollama.label",
                                          defaultValue: "Use Ollama model store (\(vm.ollamaModelCount) detected)",
                                          comment: "Opt-in toggle for detected Ollama model store in Welcome wizard"),
                            subtitle: String(localized: "welcome.storage.ollama.sub",
                                             defaultValue: "Read-only discovery from \(ollamaPath) without copying weights.",
                                             comment: "Sublabel showing resolved Ollama model store path")
                        ) {
                            Toggle("", isOn: $vm.ollamaModelsEnabled)
                                .labelsHidden()
                                .toggleStyle(.switch)
                                .disabled(vm.isStarting)
                        }
                    }

                    if let lmstudioPath = vm.lmstudioStorePath {
                        WelcomeDivider()

                        SettingRow(
                            icon: "externaldrive",
                            title: String(localized: "welcome.storage.lmstudio.label",
                                          defaultValue: "Use LM Studio model store (\(vm.lmstudioModelCount) detected)",
                                          comment: "Opt-in toggle for detected LM Studio model store in Welcome wizard"),
                            subtitle: String(localized: "welcome.storage.lmstudio.sub",
                                             defaultValue: "Read-only discovery from \(lmstudioPath) without copying weights.",
                                             comment: "Sublabel showing resolved LM Studio model store path")
                        ) {
                            Toggle("", isOn: $vm.lmstudioModelsEnabled)
                                .labelsHidden()
                                .toggleStyle(.switch)
                                .disabled(vm.isStarting)
                        }
                    }

                    WelcomeDivider()

                    SettingRow(
                        icon: "lock.open",
                        title: String(localized: "welcome.keyless.label",
                                      defaultValue: "Continue without API key (localhost only)",
                                      comment: "Toggle label allowing keyless localhost-only setup in Welcome wizard"),
                        subtitle: String(localized: "welcome.keyless.sub",
                                         defaultValue: "Allow keyless local requests on 127.0.0.1. An API key is still required for LAN access.",
                                         comment: "Sublabel explaining localhost-only keyless mode")
                    ) {
                        // Safe because beginSetup() always binds the server to 127.0.0.1.
                        Toggle("", isOn: $vm.keylessLocalMode)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .disabled(vm.isStarting)
                    }

                    if !vm.keylessLocalMode {
                        WelcomeDivider()

                        SettingRow(
                            icon: "key",
                            title: String(localized: "welcome.api_key.label",
                                      defaultValue: "API Key",
                                      comment: "Row label for the primary API key field in Welcome wizard"),
                            subtitle: String(localized: "welcome.api_key.sub",
                                             defaultValue: "This key is also your Web Dashboard login password.",
                                             comment: "Sublabel explaining API key usage")
                        ) {
                            HStack(spacing: 4) {
                                TextInput("welcome.api_key.placeholder", text: $vm.apiKey, placeholder: "sk-omlx-…", isSecure: !keyVisible, mono: true, width: 146)
                                Button {
                                    keyVisible.toggle()
                                } label: {
                                    Image(systemName: keyVisible ? "eye.slash" : "eye")
                                        .font(.system(size: 13, weight: .semibold))
                                }
                                .buttonStyle(.omlx(.plain, size: .small))
                                .disabled(vm.isStarting)
                                .help(keyVisible
                                      ? String(localized: "welcome.api_key.hide",
                                               defaultValue: "Hide key",
                                               comment: "Tooltip on the eye-slash button that masks the API key field")
                                      : String(localized: "welcome.api_key.show",
                                               defaultValue: "Show key",
                                               comment: "Tooltip on the eye button that unmasks the API key field"))

                                Button {
                                    copyApiKey()
                                } label: {
                                    Image(systemName: keyCopied ? "checkmark" : "document.on.document")
                                        .font(.system(size: 13, weight: .semibold))
                                        .foregroundStyle(keyCopied ? Color(nsColor: .systemGreen) : WelcomeStyle.muted)
                                }
                                .buttonStyle(.omlx(.plain, size: .small))
                                .disabled(vm.isStarting || trimmedKey.isEmpty)
                                .help(keyCopied
                                      ? String(localized: "welcome.api_key.copied",
                                               defaultValue: "Copied!",
                                               comment: "Tooltip shown after copying the API key")
                                      : String(localized: "welcome.api_key.copy",
                                               defaultValue: "Copy to clipboard",
                                               comment: "Tooltip on the API key copy button in Welcome wizard"))

                                Button {
                                    vm.apiKey = APIKeyGenerator.random()
                                    keyVisible = true
                                    keyCopied = false
                                } label: {
                                    Label(String(localized: "welcome.api_key.generate_button",
                                                 defaultValue: "Generate",
                                                 comment: "Button label to generate a new random API key in the Welcome wizard"),
                                          systemImage: "arrow.triangle.2.circlepath")
                                        .labelStyle(.titleAndIcon)
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                                .disabled(vm.isStarting)
                                .help(String(localized: "security.api_key.generate",
                                             defaultValue: "Generate a random key",
                                             comment: "Tooltip on the API key regenerate button"))
                            }
                        }
                    }
                }
                .background(WelcomeStyle.panel)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(WelcomeStyle.panelBorder.opacity(0.45), lineWidth: 0.5)
                )

                Text(String(localized: "welcome.hint.settings_path",
                            defaultValue: "Settings are stored in ~/.omlx/settings.json.",
                            comment: "Hint line under the API key section pointing to settings.json"))
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(WelcomeStyle.faint)
                    .frame(maxWidth: .infinity, alignment: .center)
            }
            .frame(width: 560)
        }
        .padding(.horizontal, 48)
        .padding(.top, 14)
        .padding(.bottom, 6)
        .disabled(vm.isStarting)
    }

    private func copyApiKey() {
        let value = trimmedKey
        guard !value.isEmpty else { return }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(value, forType: .string)
        keyCopied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
            keyCopied = false
        }
    }
}

private struct WelcomeStarterModelBody: View {
    let vm: WelcomeViewModel
    @Environment(\.omlxTheme) private var theme

    private var hardwareSubtitle: String {
        if let rec = vm.starterRecommendations {
            let usable = formatBytes(rec.memory.scenarios.now.usableBytes)
            return String(
                localized: "welcome.starter.subtitle_matched",
                defaultValue: "Matched to your \(rec.device.chip) (\(usable) usable memory)",
                comment: "Subtitle on the starter model wizard step showing detected Apple Silicon chip and usable memory"
            )
        }
        return String(
            localized: "welcome.starter.subtitle_default",
            defaultValue: "Download a memory-matched model to start chatting right away, or skip for now.",
            comment: "Fallback subtitle on the starter model wizard step before hardware recommendations load"
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            WelcomeStepBreadcrumb(current: .starterModel)

            VStack(alignment: .leading, spacing: 5) {
                Text(String(localized: "welcome.starter.title",
                            defaultValue: "Choose a Starter Model",
                            comment: "Heading on the Welcome starter model page"))
                    .font(.omlxDisplay(22, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(hardwareSubtitle)
                    .font(.omlxText(DesignTokens.FontSize.body))
                    .foregroundStyle(WelcomeStyle.muted)
            }

            if let error = vm.starterError {
                StarterErrorBanner(
                    message: error,
                    onRetry: { vm.retryStarterAction() },
                    onSkip: { vm.skipStarterModel() }
                )
            }

            if vm.isLoadingStarterModels && vm.starterModels.isEmpty {
                VStack(spacing: 12) {
                    ProgressView()
                        .controlSize(.regular)
                    Text(String(localized: "welcome.starter.loading",
                                defaultValue: "Finding models that fit your Mac...",
                                comment: "Loading label while fetching hardware-matched starter models"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(WelcomeStyle.muted)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if vm.starterModels.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "square.stack.3d.up")
                        .font(.system(size: 28, weight: .medium))
                        .foregroundStyle(WelcomeStyle.faint)
                    Text(String(localized: "welcome.starter.empty",
                                defaultValue: "No starter models are available right now. You can skip this step and download models later.",
                                comment: "Empty state when no starter model recommendations could be shown"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(WelcomeStyle.muted)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 420)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                VStack(spacing: 10) {
                    let usableBytes = vm.starterRecommendations?.memory.scenarios.now.usableBytes ?? 0
                    ForEach(Array(vm.starterModels.enumerated()), id: \.element.id) { idx, item in
                        StarterModelCard(
                            item: item,
                            isPrimarySuggestion: idx == 0,
                            fitStatus: WelcomeViewModel.starterFitStatus(for: item, usableBytes: usableBytes),
                            activeTask: vm.activeDownloadRepoID == item.repoId ? vm.activeDownloadTask : nil,
                            isStartingThisDownload: vm.isStartingDownload && vm.activeDownloadRepoID == item.repoId,
                            isDownloaded: vm.downloadedStarterModelName == item.name || vm.downloadedStarterModelID == item.repoId,
                            disableDownload: vm.isDownloadingStarterModel,
                            onDownload: {
                                Task { await vm.downloadStarterModel(item) }
                            }
                        )
                    }
                }
                Spacer(minLength: 0)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(.horizontal, 36)
        .padding(.top, 24)
        .padding(.bottom, 16)
    }
}

private struct WelcomeStepBreadcrumb: View {
    let current: WelcomeStep

    private var steps: [(WelcomeStep, String)] {
        [
            (.intro, String(localized: "welcome.step.intro", defaultValue: "Intro", comment: "Breadcrumb step label for Intro")),
            (.setup, String(localized: "welcome.step.setup", defaultValue: "Setup", comment: "Breadcrumb step label for Setup")),
            (.starterModel, String(localized: "welcome.step.starter_model", defaultValue: "Starter Model", comment: "Breadcrumb step label for Starter Model")),
            (.complete, String(localized: "welcome.step.complete", defaultValue: "Complete", comment: "Breadcrumb step label for Complete")),
        ]
    }

    var body: some View {
        HStack(spacing: 6) {
            ForEach(Array(steps.enumerated()), id: \.offset) { idx, entry in
                if idx > 0 {
                    Text("/")
                        .foregroundStyle(WelcomeStyle.faint)
                }
                Text(entry.1)
                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: entry.0 == current ? .semibold : .regular))
                    .foregroundStyle(entry.0 == current ? WelcomeStyle.text : WelcomeStyle.muted)
            }
        }
    }
}

private struct StarterErrorBanner: View {
    let message: String
    let onRetry: () -> Void
    let onSkip: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(theme.redDot)
                    .font(.system(size: 13, weight: .semibold))
                    .padding(.top, 1)
                Text(message)
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            HStack(spacing: 6) {
                Button(String(localized: "common.retry",
                              defaultValue: "Retry",
                              comment: "Button label to retry a failed operation"),
                       action: onRetry)
                    .buttonStyle(.omlx(.normal, size: .small))
                Button(String(localized: "welcome.starter.skip",
                              defaultValue: "Skip for now",
                              comment: "Button label to skip downloading a starter model during onboarding"),
                       action: onSkip)
                    .buttonStyle(.omlx(.plain, size: .small))
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(theme.redDot.opacity(0.10))
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(theme.redDot.opacity(0.35), lineWidth: 0.75)
        )
    }
}

private struct StarterModelCard: View {
    let item: RecommendationItemDTO
    let isPrimarySuggestion: Bool
    let fitStatus: MemoryFitStatus
    let activeTask: HFTaskDTO?
    let isStartingThisDownload: Bool
    let isDownloaded: Bool
    let disableDownload: Bool
    let onDownload: () -> Void

    @Environment(\.omlxTheme) private var theme

    private var isDownloading: Bool {
        isStartingThisDownload || (activeTask?.isActive ?? false)
    }

    private var progressFraction: Double {
        guard let raw = activeTask?.progress else { return 0 }
        if raw > 1.0 {
            return min(max(raw / 100.0, 0), 1)
        }
        return min(max(raw, 0), 1)
    }

    private var progressPercent: Int {
        Int((progressFraction * 100).rounded())
    }

    private var metadataLine: String {
        let sizeBytes = item.downloadBytes > 0 ? item.downloadBytes : item.residentBytes
        let contextLabel: String
        if item.maxContext >= 1024 {
            contextLabel = "\(item.maxContext / 1024)K context"
        } else if item.maxContext > 0 {
            contextLabel = "\(item.maxContext) context"
        } else {
            contextLabel = item.displayQuantLabel
        }
        return "\(formatBytes(sizeBytes)) · \(contextLabel)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(item.name)
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                            .foregroundStyle(WelcomeStyle.text)
                            .lineLimit(1)
                        fitPill
                    }
                    Text(metadataLine)
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(WelcomeStyle.muted)
                        .monospacedDigit()
                }
                Spacer(minLength: 10)
                if isDownloading {
                    Text(String(localized: "welcome.starter.downloading_pct",
                                defaultValue: "Downloading... \(progressPercent)%",
                                comment: "Inline download progress percentage on a starter model card"))
                        .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .medium))
                        .foregroundStyle(theme.greenDot)
                        .monospacedDigit()
                } else if isDownloaded {
                    Label(String(localized: "welcome.starter.ready",
                                 defaultValue: "Ready",
                                 comment: "Badge shown on a starter model card after its download completes"),
                          systemImage: "checkmark.circle.fill")
                        .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                        .foregroundStyle(theme.greenDot)
                } else {
                    Button(String(localized: "welcome.starter.download",
                                  defaultValue: "Download",
                                  comment: "Button label to download a starter model during onboarding"),
                           action: onDownload)
                        .buttonStyle(.omlx(isPrimarySuggestion ? .primary : .normal, size: .small))
                        .disabled(disableDownload)
                }
            }

            if isDownloading {
                ProgressView(value: progressFraction)
                    .progressViewStyle(.linear)
                    .tint(theme.greenDot)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .background(WelcomeStyle.panel)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(WelcomeStyle.panelBorder.opacity(0.65), lineWidth: 0.75)
        )
    }

    @ViewBuilder
    private var fitPill: some View {
        switch fitStatus {
        case .safe:
            Text(String(localized: "welcome.starter.fit.fits",
                        defaultValue: "Fits",
                        comment: "Memory fit badge indicating a starter model fits comfortably in memory"))
                .font(.omlxMono(DesignTokens.FontSize.caption, weight: .medium))
                .foregroundStyle(theme.greenDot)
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background(theme.greenDot.opacity(0.14))
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        case .warning:
            Text(String(localized: "welcome.starter.fit.tight",
                        defaultValue: "Tight fit",
                        comment: "Memory fit badge indicating a starter model is a tight fit in memory"))
                .font(.omlxMono(DesignTokens.FontSize.caption, weight: .medium))
                .foregroundStyle(theme.amberDot)
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background(theme.amberDot.opacity(0.14))
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        case .danger:
            Text(String(localized: "welcome.starter.fit.tight",
                        defaultValue: "Tight fit",
                        comment: "Memory fit badge indicating a starter model is a tight fit in memory"))
                .font(.omlxMono(DesignTokens.FontSize.caption, weight: .medium))
                .foregroundStyle(theme.redDot)
                .padding(.horizontal, 7)
                .padding(.vertical, 2)
                .background(theme.redDot.opacity(0.14))
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        case .unknown:
            EmptyView()
        }
    }
}

private struct WelcomeCompleteBody: View {
    let vm: WelcomeViewModel
    @State private var keyVisible: Bool = false
    @State private var keyCopied: Bool = false

    var body: some View {
        VStack(spacing: 20) {
            Spacer(minLength: 24)
            WelcomeIcon(size: 76)

            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 40, weight: .semibold))
                .foregroundStyle(WelcomeStyle.accent)
                .accessibilityHidden(true)

            VStack(spacing: 10) {
                Text(String(localized: "welcome.complete.title",
                            defaultValue: "All set!",
                            comment: "Heading on the Welcome completion page"))
                    .font(.omlxDisplay(30, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(vm.downloadedStarterModelName.map { modelName in
                    String(localized: "welcome.complete.description_with_model",
                           defaultValue: "\(DistributionConfig.productName()) is running locally at http://127.0.0.1:\(vm.portText). \(modelName) is ready — start chatting now, or open the dashboard and native app.",
                           comment: "Description on the Welcome completion page when a starter model was downloaded")
                } ?? String(localized: "welcome.complete.description",
                            defaultValue: "\(DistributionConfig.productName()) is running locally at http://127.0.0.1:\(vm.portText). Open \(DistributionConfig.productName()) to download your first model, manage settings, and connect your coding tools.",
                            comment: "Description on the Welcome completion page"))
                    .font(.omlxText(14))
                    .foregroundStyle(WelcomeStyle.muted)
                    .multilineTextAlignment(.center)
                    .lineSpacing(3)
                    .frame(maxWidth: 500)
                if let configuredKey = vm.configuredApiKey {
                    HStack(spacing: 10) {
                        Image(systemName: "key")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(WelcomeStyle.muted)
                        Text(keyVisible ? configuredKey : String(repeating: "•", count: min(max(configuredKey.count, 12), 20)))
                            .font(.omlxMono(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(WelcomeStyle.text)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                        Spacer(minLength: 8)
                        Button {
                            keyVisible.toggle()
                        } label: {
                            Image(systemName: keyVisible ? "eye.slash" : "eye")
                                .font(.system(size: 13, weight: .semibold))
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        .help(keyVisible
                              ? String(localized: "welcome.api_key.hide",
                                       defaultValue: "Hide key",
                                       comment: "Tooltip on the eye-slash button that masks the API key field")
                              : String(localized: "welcome.api_key.show",
                                       defaultValue: "Show key",
                                       comment: "Tooltip on the eye button that unmasks the API key field"))

                        Button {
                            copyKey(configuredKey)
                        } label: {
                            Label(keyCopied
                                  ? String(localized: "welcome.api_key.copied",
                                           defaultValue: "Copied!",
                                           comment: "Button label shown after copying the API key")
                                  : String(localized: "welcome.api_key.copy_button",
                                           defaultValue: "Copy",
                                           comment: "Button label to copy the API key on the Welcome completion page"),
                                  systemImage: keyCopied ? "checkmark" : "document.on.document")
                                .labelStyle(.titleAndIcon)
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .frame(width: 460)
                    .background(WelcomeStyle.panel)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(WelcomeStyle.panelBorder.opacity(0.45), lineWidth: 0.5)
                    )
                    .padding(.top, 4)
                }
                if let warning = vm.apiKeyWarning {
                    ErrorBanner(
                        message: warning,
                        tone: .warning
                    )
                    .frame(maxWidth: 520)
                    .padding(.top, 6)
                } else {
                    Text(vm.keylessLocalMode
                         ? String(localized: "welcome.complete.status_keyless",
                                  defaultValue: "Running on localhost without an API key.",
                                  comment: "Short success status on the Welcome completion page when keyless localhost mode is enabled")
                         : String(localized: "welcome.complete.status",
                                  defaultValue: "Server started. Ready to use.",
                                  comment: "Short success status on the Welcome completion page"))
                        .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                        .foregroundStyle(WelcomeStyle.faint)
                        .padding(.top, 4)
                }
            }
            Spacer(minLength: 28)
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 54)
    }

    private func copyKey(_ value: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(value, forType: .string)
        keyCopied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
            keyCopied = false
        }
    }
}

private struct WelcomeFooter: View {
    let vm: WelcomeViewModel

    var body: some View {
        HStack(alignment: .center, spacing: 18) {
            if vm.step == .setup {
                Button {
                    vm.backToIntro()
                } label: {
                    Label(String(localized: "common.back",
                                 defaultValue: "Back",
                                 comment: "Back button label"),
                          systemImage: "chevron.left")
                }
                .buttonStyle(.omlx(.plain))
                .disabled(vm.isStarting)
            } else if vm.step == .starterModel {
                Button {
                    vm.backToSetup()
                } label: {
                    Label(String(localized: "common.back",
                                 defaultValue: "Back",
                                 comment: "Back button label"),
                          systemImage: "chevron.left")
                }
                .buttonStyle(.omlx(.plain))
                .disabled(vm.isDownloadingStarterModel)
            } else {
                Spacer()
                    .frame(width: 90)
            }

            Spacer()

            if let error = vm.lastError {
                HStack(spacing: 8) {
                    Text(error)
                        .font(.omlxText(11.5))
                        .foregroundStyle(Color(nsColor: .systemRed))
                        .lineLimit(2)
                        .multilineTextAlignment(.trailing)
                        .frame(maxWidth: vm.startupFailed ? 240 : 320, alignment: .trailing)
                    if vm.startupFailed {
                        Button(String(localized: "welcome.button.view_logs",
                                      defaultValue: "View Logs",
                                      comment: "Footer button shown when server startup fails in Welcome wizard")) {
                            vm.openServerLogs()
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .disabled(vm.isStarting)
                    }
                }
            }

            primaryButton
        }
        .padding(.horizontal, 28)
        .frame(height: 72)
        .background(WelcomeStyle.panel.opacity(0.68))
        .overlay(alignment: .top) {
            Rectangle()
                .fill(WelcomeStyle.panelBorder.opacity(0.5))
                .frame(height: 0.5)
        }
    }

    @ViewBuilder
    private var primaryButton: some View {
        switch vm.step {
        case .intro:
            WelcomeCTA(
                title: String(localized: "welcome.button.get_started",
                              defaultValue: "Get Started",
                              comment: "Primary footer button that advances from the intro to setup"),
                systemImage: "arrow.right",
                width: 142
            ) {
                vm.beginSetup()
            }

        case .setup:
            WelcomeCTA(
                title: vm.isStarting
                    ? String(localized: "welcome.button.starting",
                             defaultValue: "Starting Server...",
                             comment: "Footer button label shown while the server is being spawned")
                    : (vm.startupFailed
                       ? String(localized: "common.retry",
                                defaultValue: "Retry",
                                comment: "Button label to retry a failed operation")
                       : String(localized: "welcome.button.start_server",
                                defaultValue: "Start Server",
                                comment: "Primary footer button that spawns the server")),
                systemImage: vm.isStarting ? nil : (vm.startupFailed ? "arrow.clockwise" : "arrow.right"),
                isBusy: vm.isStarting,
                width: 160
            ) {
                Task {
                    guard vm.validateSetup() else { return }
                    _ = await vm.startServer()
                }
            }
            .disabled(vm.isStarting)

        case .starterModel:
            HStack(spacing: 10) {
                Button(String(localized: "welcome.starter.skip",
                              defaultValue: "Skip for now",
                              comment: "Button label to skip downloading a starter model during onboarding")) {
                    vm.skipStarterModel()
                }
                .buttonStyle(.omlx(.plain))

                WelcomeCTA(
                    title: String(localized: "welcome.button.start_chat",
                                  defaultValue: "Start Chat",
                                  comment: "Primary footer button that opens web chat with the starter model selected"),
                    systemImage: "arrow.right",
                    width: 132
                ) {
                    _ = vm.openChat()
                }
                .disabled(vm.downloadedStarterModelID == nil)
            }

        case .complete:
            HStack(spacing: 10) {
                Button(String(localized: "welcome.button.open_dashboard",
                              defaultValue: "Open Web Dashboard",
                              comment: "Secondary footer button that opens the local web dashboard")) {
                    _ = vm.openWebDashboard()
                }
                .buttonStyle(.omlx(.normal))

                if vm.downloadedStarterModelID != nil {
                    Button(String(localized: "welcome.button.open_app",
                                  defaultValue: "Open \(DistributionConfig.productName())",
                                  comment: "Footer button that opens the native oMLX window")) {
                        vm.openApp()
                    }
                    .buttonStyle(.omlx(.normal))

                    WelcomeCTA(
                        title: String(localized: "welcome.button.start_chat",
                                      defaultValue: "Start Chat",
                                      comment: "Primary footer button that opens web chat with the starter model selected"),
                        systemImage: "arrow.right",
                        width: 132
                    ) {
                        _ = vm.openChat()
                    }
                } else {
                    WelcomeCTA(
                        title: String(localized: "welcome.button.open_app",
                                      defaultValue: "Open \(DistributionConfig.productName())",
                                      comment: "Primary footer button that opens the native oMLX window"),
                        systemImage: "arrow.right",
                        width: 148
                    ) {
                        vm.openApp()
                    }
                }
            }
        }
    }
}

private struct WelcomeCTA: View {
    let title: String
    var systemImage: String?
    var isBusy: Bool = false
    var width: CGFloat
    let action: () -> Void

    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                if isBusy {
                    ProgressView()
                        .controlSize(.small)
                }
                Text(title)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                    .lineLimit(1)
                    .minimumScaleFactor(0.86)
                if let systemImage {
                    Image(systemName: systemImage)
                        .font(.system(size: 12, weight: .semibold))
                }
            }
            .foregroundStyle(Color.white)
            .frame(width: width, height: 32)
            .background(WelcomeStyle.accent)
            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            .opacity(isEnabled ? 1.0 : 0.55)
        }
        .buttonStyle(.plain)
    }
}

private struct WelcomeIcon: View {
    let size: CGFloat

    var body: some View {
        Image("AppLogo")
            .resizable()
            .interpolation(.high)
            .frame(width: size, height: size)
            .clipShape(RoundedRectangle(cornerRadius: size * 0.22, style: .continuous))
            .shadow(color: Color.black.opacity(0.10), radius: 12, y: 6)
            .accessibilityLabel(String(localized: "common.app_name",
                                       defaultValue: "\(DistributionConfig.productName())",
                                       comment: "Product name used as the app logo accessibility label"))
    }
}

private struct FeaturePill: View {
    let icon: String
    let title: String

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .font(.system(size: 11, weight: .semibold))
            Text(title)
                .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
        }
        .foregroundStyle(WelcomeStyle.muted)
        .padding(.horizontal, 11)
        .padding(.vertical, 7)
        .background(WelcomeStyle.fill)
        .clipShape(Capsule())
    }
}

private struct WelcomeNotice: View {
    let icon: String
    let title: String
    let text: String

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(WelcomeStyle.accent)
                .frame(width: 24, height: 24)
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(text)
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(WelcomeStyle.muted)
                    .lineSpacing(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(14)
        .background(WelcomeStyle.fill)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }
}

private struct SettingRow<Content: View>: View {
    let icon: String
    let title: String
    let subtitle: String
    let content: () -> Content

    init(
        icon: String,
        title: String,
        subtitle: String,
        @ViewBuilder content: @escaping () -> Content
    ) {
        self.icon = icon
        self.title = title
        self.subtitle = subtitle
        self.content = content
    }

    var body: some View {
        HStack(alignment: .center, spacing: 14) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .medium))
                .foregroundStyle(WelcomeStyle.muted)
                .frame(width: 22)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                    .foregroundStyle(WelcomeStyle.text)
                Text(subtitle)
                    .font(.omlxText(11.5))
                    .foregroundStyle(WelcomeStyle.faint)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 16)
            content()
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 13)
    }
}

private struct WelcomeDivider: View {
    var body: some View {
        Rectangle()
            .fill(WelcomeStyle.panelBorder.opacity(0.42))
            .frame(height: 0.5)
            .padding(.leading, 52)
    }
}
