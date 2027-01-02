import SwiftUI

@MainActor
@Observable
final class DownloadsScreenVM {
    // MARK: - Active source

    /// Currently selected download source. Drives which form, task list,
    /// and recommended set the view shows. Switching the source kicks a
    /// fresh load of that source's tasks + recommended on first activation.
    var source: DownloadSource = .recommended {
        didSet { sourceDidChange() }
    }

    /// `true` when the server reports the modelscope SDK is importable. The
    /// switcher disables the MS option when false so we never start a flow
    /// that will only ever 503.
    private(set) var msAvailable: Bool = false

    // MARK: - HF state (pre-existing)

    var repoText: String = ""
    private(set) var tasks: [HFTaskDTO] = []
    private(set) var recommended: [HFModelInfo] = []

    /// Repo format the HF search and suggestions show. The view reloads
    /// the suggestions when it changes.
    var hfModelFormat: HFModelFormat = HFModelFormat(
        rawValue: UserDefaults.standard.string(forKey: DownloadsScreenVM.hfModelFormatKey) ?? ""
    ) ?? .mlx {
        didSet {
            UserDefaults.standard.set(hfModelFormat.rawValue, forKey: Self.hfModelFormatKey)
            searchResults = []
            lastSearchQuery = ""
        }
    }
    static let hfModelFormatKey = "downloads.hfModelFormat"

    /// Configured HF mirror endpoint. Empty when using the HF default
    /// (huggingface.co). Loaded once on screen start, kept in sync with
    /// PATCH /admin/api/global-settings (`hf_endpoint`).
    private(set) var mirrorEndpoint: String = ""
    var isEditingMirror: Bool = false
    var mirrorDraft: String = ""
    private(set) var mirrorBusy: Bool = false

    /// Auto-complete suggestions for the manual repo input. Cleared when
    /// the input is empty, exactly matches a chosen repo, or the user
    /// dismisses the dropdown with Esc.
    private(set) var searchResults: [HFModelInfo] = []
    private(set) var searchLoading: Bool = false
    private(set) var searchError: String?
    var searchDismissed: Bool = false
    @ObservationIgnored
    private var searchTask: Task<Void, Never>?
    @ObservationIgnored
    private var lastSearchQuery: String = ""

    // MARK: - MS state (Phase 2)

    var msRepoText: String = ""
    private(set) var msTasks: [MSTaskDTO] = []
    private(set) var msRecommended: [MSModelInfo] = []

    /// Configured MS mirror endpoint. Empty = ModelScope default
    /// (modelscope.cn). Kept in sync with PATCH /admin/api/global-settings
    /// (`ms_endpoint`).
    private(set) var msMirrorEndpoint: String = ""
    var isEditingMsMirror: Bool = false
    var msMirrorDraft: String = ""
    private(set) var msMirrorBusy: Bool = false

    private(set) var msSearchResults: [MSModelInfo] = []
    private(set) var msSearchLoading: Bool = false
    private(set) var msSearchError: String?
    var msSearchDismissed: Bool = false
    @ObservationIgnored
    private var msSearchTask: Task<Void, Never>?
    @ObservationIgnored
    private var lastMsSearchQuery: String = ""

    // MARK: - Hardware-aware recommendations state

    private(set) var hardwareRecommendations: HFRecommendationsResponse?
    private(set) var hardwareRecommendationsLoading: Bool = false
    private(set) var hardwareRecommendationsError: String?

    // MARK: - Cross-source

    /// Usable memory budget and active guard tier loaded from
    /// `/admin/api/global-settings`. Shared across search autocomplete,
    /// Suggested Models, and `ModelCardSheet` with zero extra HTTP requests.
    private(set) var memoryFitBudget: MemoryFitBudget?
    private(set) var isStarting: Bool = false
    private(set) var recommendedLoading: Bool = false
    var recommendedSort: SuggestedSort = .downloads
    var actionError: String?
    var pollError: String?
    @ObservationIgnored
    private var lastFailedAction: (@MainActor (OMLXClient) -> Void)?

    /// Top-of-screen banner error. Action errors take priority over transient
    /// polling errors and stay visible across 500 ms polls until retried or dismissed.
    var displayedError: String? { actionError ?? pollError }

    func dismissError() {
        actionError = nil
        pollError = nil
        lastFailedAction = nil
    }

    func retryLastError(client: OMLXClient) {
        if let retry = lastFailedAction {
            actionError = nil
            lastFailedAction = nil
            retry(client)
        } else if pollError != nil {
            if self.client == nil {
                self.client = client
            }
            pollError = nil
            Task { [weak self] in
                await self?.refreshTasks()
            }
        }
    }

    /// Target for the model-card sheet. Non-nil while the sheet is open;
    /// `ModelCardSheet` updates it back to nil on dismiss via `.sheet(item:)`.
    /// Identifiable on `repoId+source`, so re-tapping the same row while a
    /// sheet for a different row was open re-fires the fetch task.
    var modelCardTarget: ModelCardTarget?

    /// Open the model-card sheet for a row. Source is resolved from the
    /// active tab — `.hf` rows always belong to the HF tab and vice versa.
    func showModelCard(repoId: String) {
        let resolvedSource: ModelCardSource = (source == .ms) ? .modelScope : .huggingFace
        modelCardTarget = ModelCardTarget(repoId: repoId, source: resolvedSource)
    }

    /// Hugging Face downloads pick their files in the model-card sheet
    /// first; Recommended and ModelScope downloads start right away.
    func requestDownload(repo: String? = nil, client: OMLXClient) {
        guard source == .hf else {
            startDownload(repo: repo, client: client)
            return
        }
        let target = (repo ?? repoText).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else { return }
        modelCardTarget = ModelCardTarget(repoId: target, source: .huggingFace, startTab: .files)
    }

    /// Host the user sees on the Downloads screen. Strips scheme so the
    /// inline label reads like `huggingface.co` / `hf-mirror.com` per design.
    var mirrorHost: String { hostString(mirrorEndpoint, fallback: "huggingface.co") }
    var mirrorIsCustom: Bool {
        !mirrorEndpoint.trimmingCharacters(in: .whitespaces).isEmpty
    }

    var msMirrorHost: String { hostString(msMirrorEndpoint, fallback: "modelscope.cn") }
    var msMirrorIsCustom: Bool {
        !msMirrorEndpoint.trimmingCharacters(in: .whitespaces).isEmpty
    }

    private func hostString(_ raw: String, fallback: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty { return fallback }
        if let url = URL(string: trimmed), let host = url.host { return host }
        return trimmed
    }

    /// Re-sorted view of the active source's recommended list. Always
    /// descending; entries missing the sort key fall to the bottom so
    /// they don't shove valid models out of the top 15 the section shows.
    var sortedRecommended: [HFModelInfo] {
        let pool = (source == .hf) ? recommended : msRecommended
        switch recommendedSort {
        case .downloads:
            return pool.sorted { ($0.downloads ?? -1) > ($1.downloads ?? -1) }
        case .params:
            return pool.sorted { ($0.params ?? -1) > ($1.params ?? -1) }
        case .size:
            return pool.sorted { ($0.size ?? -1) > ($1.size ?? -1) }
        }
    }

    @ObservationIgnored
    private let pollInterval: Duration
    @ObservationIgnored
    private weak var client: OMLXClient?
    @ObservationIgnored
    private var isStarted: Bool = false
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?
    @ObservationIgnored
    private var sourceSwitchTask: Task<Void, Never>?
    @ObservationIgnored
    private var foregroundRefreshTask: Task<Void, Never>?
    @ObservationIgnored
    private var hasLoadedHardwareRecommendations = false
    @ObservationIgnored
    private var hasLoadedHFRecommended = false
    @ObservationIgnored
    private var hasLoadedMSRecommended = false

    init(pollInterval: Duration = .milliseconds(500)) {
        self.pollInterval = pollInterval
    }

    var isPolling: Bool {
        pollTask != nil
    }

    private var activeSourceTasks: [HFTaskDTO] {
        source == .ms ? msTasks : tasks
    }

    private var activeSourceNeedsPolling: Bool {
        activeSourceTasks.contains(where: { $0.requiresPolling })
    }

    var activeTasks: [HFTaskDTO] {
        activeSourceTasks.filter { $0.isActive }
    }
    var terminalTasks: [HFTaskDTO] {
        activeSourceTasks.filter { !$0.isActive }
    }

    func start(client: OMLXClient) async {
        self.client = client
        self.isStarted = true
        stopPolling()
        await refreshTasks()
        await refreshMirrors(client: client)
        await refreshMsAvailability(client: client)
        await loadActiveRecommendedIfNeeded(client: client)
    }

    /// Refreshes the active source task list once when the macOS app returns
    /// to foreground while the Downloads screen is mounted, starting 500 ms
    /// polling if an active download was started externally (e.g. Web UI).
    func handleAppDidBecomeActive() {
        guard isStarted, client != nil else { return }
        foregroundRefreshTask?.cancel()
        foregroundRefreshTask = Task { [weak self] in
            await self?.refreshTasks()
        }
    }

    /// Source-switch hook. When the user picks the other source, kick a
    /// task refresh + lazy recommended load for that source. Mirror state
    /// already lives in the VM, so the new form's preview values are ready
    /// instantly.
    private func sourceDidChange() {
        guard isStarted, let client else { return }
        sourceSwitchTask?.cancel()
        syncPollingState()
        sourceSwitchTask = Task { [weak self] in
            await self?.refreshTasks()
            guard !Task.isCancelled else { return }
            await self?.loadActiveRecommendedIfNeeded(client: client)
        }
    }

    private func loadActiveRecommendedIfNeeded(client: OMLXClient) async {
        switch source {
        case .recommended:
            if !hasLoadedHardwareRecommendations {
                hasLoadedHardwareRecommendations = true
                await loadHardwareRecommendations(client: client)
            }
        case .hf:
            if !hasLoadedHFRecommended {
                hasLoadedHFRecommended = true
                await loadRecommended(client: client)
            }
        case .ms:
            if !hasLoadedMSRecommended {
                hasLoadedMSRecommended = true
                await loadRecommended(client: client)
            }
        }
    }

    func loadHardwareRecommendations(client: OMLXClient) async {
        self.hardwareRecommendationsLoading = true
        defer { self.hardwareRecommendationsLoading = false }
        do {
            self.hardwareRecommendations = try await client.getHFRecommendations()
            self.hardwareRecommendationsError = nil
        } catch {
            self.hardwareRecommendationsError = error.omlxDescription
        }
    }

    private func refreshMirrors(client: OMLXClient) async {
        // Load both mirror endpoints and the usable memory budget once so the
        // inactive source's form and memory-fit badges read correctly immediately.
        do {
            let settings = try await client.getGlobalSettings()
            self.mirrorEndpoint = settings.huggingface?.endpoint ?? ""
            self.msMirrorEndpoint = settings.modelscope?.endpoint ?? ""
            self.memoryFitBudget = MemoryFitBudget(settings: settings)
        } catch {
            // Non-fatal — leave mirrors as defaults and badges hidden.
        }
    }

    private func refreshMsAvailability(client: OMLXClient) async {
        do {
            let resp = try await client.getMSStatus()
            self.msAvailable = resp.available
            if !resp.available && source == .ms {
                self.source = .hf
            }
        } catch {
            self.msAvailable = false
        }
    }

    private enum FormSource: Sendable {
        case hf, ms
    }

    private enum TaskMutation: Sendable {
        case pause, resume, cancel, retry, remove
    }

    func saveMirror(client: OMLXClient) {
        saveMirror(for: .hf, client: client)
    }

    func resetMirror(client: OMLXClient) {
        resetMirror(for: .hf, client: client)
    }

    func saveMsMirror(client: OMLXClient) {
        saveMirror(for: .ms, client: client)
    }

    func resetMsMirror(client: OMLXClient) {
        resetMirror(for: .ms, client: client)
    }

    private func saveMirror(for formSource: FormSource, client: OMLXClient) {
        let draft = (formSource == .hf ? mirrorDraft : msMirrorDraft)
            .trimmingCharacters(in: .whitespaces)
        // Server treats empty string as "reset to default" -- pass it through.
        Task { [weak self] in
            guard let self else { return }
            self.setMirrorBusy(true, for: formSource)
            defer { Task { @MainActor [weak self] in self?.setMirrorBusy(false, for: formSource) } }
            do {
                let patch = formSource == .hf
                    ? GlobalSettingsPatch(hfEndpoint: draft)
                    : GlobalSettingsPatch(msEndpoint: draft)
                _ = try await client.updateGlobalSettings(patch)
                switch formSource {
                case .hf:
                    self.mirrorEndpoint = draft
                    self.isEditingMirror = false
                    self.mirrorDraft = ""
                case .ms:
                    self.msMirrorEndpoint = draft
                    self.isEditingMsMirror = false
                    self.msMirrorDraft = ""
                }
                self.actionError = nil
                self.lastFailedAction = nil
            } catch {
                self.actionError = error.omlxDescription
                self.lastFailedAction = { [weak self] client in
                    guard let self else { return }
                    switch formSource {
                    case .hf: self.mirrorDraft = draft
                    case .ms: self.msMirrorDraft = draft
                    }
                    self.saveMirror(for: formSource, client: client)
                }
            }
        }
    }

    private func resetMirror(for formSource: FormSource, client: OMLXClient) {
        switch formSource {
        case .hf: mirrorDraft = ""
        case .ms: msMirrorDraft = ""
        }
        saveMirror(for: formSource, client: client)
    }

    private func setMirrorBusy(_ busy: Bool, for formSource: FormSource) {
        switch formSource {
        case .hf: mirrorBusy = busy
        case .ms: msMirrorBusy = busy
        }
    }

    // MARK: Autocomplete

    func updateSearch(query rawQuery: String, client: OMLXClient) {
        updateSearch(for: .hf, query: rawQuery, client: client)
    }

    func retrySearch(client: OMLXClient) {
        retrySearch(for: .hf, client: client)
    }

    func pickSearchResult(_ model: HFModelInfo) {
        pickSearchResult(model, for: .hf)
    }

    func dismissSearch() {
        dismissSearch(for: .hf)
    }

    func updateMsSearch(query rawQuery: String, client: OMLXClient) {
        updateSearch(for: .ms, query: rawQuery, client: client)
    }

    func retryMsSearch(client: OMLXClient) {
        retrySearch(for: .ms, client: client)
    }

    func pickMsSearchResult(_ model: MSModelInfo) {
        pickSearchResult(model, for: .ms)
    }

    func dismissMsSearch() {
        dismissSearch(for: .ms)
    }

    private func updateSearch(for formSource: FormSource, query rawQuery: String, client: OMLXClient) {
        let q = rawQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        cancelSearchTask(for: formSource)
        if q.isEmpty {
            setSearchResults([], for: formSource)
            setSearchLoading(false, for: formSource)
            setSearchError(nil, for: formSource)
            setSearchDismissed(false, for: formSource)
            setLastSearchQuery("", for: formSource)
            return
        }
        let isCached: Bool
        switch formSource {
        case .hf: isCached = q == lastSearchQuery && !searchResults.isEmpty && searchError == nil
        case .ms: isCached = q == lastMsSearchQuery && !msSearchResults.isEmpty && msSearchError == nil
        }
        if isCached { return }
        if q.count < 2 {
            setSearchError(nil, for: formSource)
            return
        }
        setSearchDismissed(false, for: formSource)
        setSearchError(nil, for: formSource)
        let task = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(300))
            if Task.isCancelled { return }
            guard let self else { return }
            self.setSearchLoading(true, for: formSource)
            defer { Task { @MainActor [weak self] in self?.setSearchLoading(false, for: formSource) } }
            do {
                let resp: HFSearchResponse
                switch formSource {
                case .hf:
                    resp = try await client.searchHFModels(
                        query: q, limit: 20, modelFormat: self.hfModelFormat
                    )
                case .ms:
                    resp = try await client.searchMSModels(query: q, limit: 20)
                }
                if Task.isCancelled { return }
                self.setSearchResults(resp.models, for: formSource)
                self.setSearchError(nil, for: formSource)
                self.setLastSearchQuery(q, for: formSource)
            } catch is CancellationError {
                return
            } catch {
                self.setSearchResults([], for: formSource)
                self.setSearchError(error.omlxDescription, for: formSource)
            }
        }
        switch formSource {
        case .hf: searchTask = task
        case .ms: msSearchTask = task
        }
    }

    private func retrySearch(for formSource: FormSource, client: OMLXClient) {
        setLastSearchQuery("", for: formSource)
        setSearchError(nil, for: formSource)
        setSearchDismissed(false, for: formSource)
        let currentQuery = formSource == .hf ? repoText : msRepoText
        updateSearch(for: formSource, query: currentQuery, client: client)
    }

    private func pickSearchResult(_ model: HFModelInfo, for formSource: FormSource) {
        switch formSource {
        case .hf: repoText = model.repoId
        case .ms: msRepoText = model.repoId
        }
        // Store the picked repo as the satisfied query so reopening does not re-query.
        setLastSearchQuery(model.repoId, for: formSource)
        setSearchResults([], for: formSource)
        setSearchError(nil, for: formSource)
        setSearchDismissed(true, for: formSource)
    }

    private func dismissSearch(for formSource: FormSource) {
        cancelSearchTask(for: formSource)
        setSearchResults([], for: formSource)
        setSearchError(nil, for: formSource)
        setSearchDismissed(true, for: formSource)
    }

    private func setSearchResults(_ value: [HFModelInfo], for formSource: FormSource) {
        switch formSource {
        case .hf: searchResults = value
        case .ms: msSearchResults = value
        }
    }

    private func setSearchLoading(_ value: Bool, for formSource: FormSource) {
        switch formSource {
        case .hf: searchLoading = value
        case .ms: msSearchLoading = value
        }
    }

    private func setSearchError(_ value: String?, for formSource: FormSource) {
        switch formSource {
        case .hf: searchError = value
        case .ms: msSearchError = value
        }
    }

    private func setSearchDismissed(_ value: Bool, for formSource: FormSource) {
        switch formSource {
        case .hf: searchDismissed = value
        case .ms: msSearchDismissed = value
        }
    }

    private func setLastSearchQuery(_ value: String, for formSource: FormSource) {
        switch formSource {
        case .hf: lastSearchQuery = value
        case .ms: lastMsSearchQuery = value
        }
    }

    private func cancelSearchTask(for formSource: FormSource) {
        switch formSource {
        case .hf: searchTask?.cancel()
        case .ms: msSearchTask?.cancel()
        }
    }

    func stop() {
        isStarted = false
        stopPolling()
        sourceSwitchTask?.cancel()
        sourceSwitchTask = nil
        foregroundRefreshTask?.cancel()
        foregroundRefreshTask = nil
    }

    private func stopPolling() {
        pollTask?.cancel()
        pollTask = nil
    }

    private func syncPollingState() {
        guard isStarted, client != nil, activeSourceNeedsPolling else {
            stopPolling()
            return
        }
        guard pollTask == nil else { return }
        let interval = pollInterval
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: interval)
                if Task.isCancelled { break }
                guard let self else { return }
                await self.refreshTasks()
                if !self.activeSourceNeedsPolling {
                    break
                }
            }
        }
    }

    // MARK: - Source-routed CRUD

    /// Starts a download against the active source. `repo` lets the
    /// suggested-models grid pass a repo id without having to first stuff
    /// it into the input box.
    func startDownload(repo: String? = nil, files: [String]? = nil, client: OMLXClient) {
        let target = (repo ?? (source == .ms ? msRepoText : repoText))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else { return }
        isStarting = true
        let activeSource = source
        Task { [weak self] in
            defer { Task { @MainActor in self?.isStarting = false } }
            do {
                switch activeSource {
                case .recommended, .hf:
                    _ = try await client.startHFDownload(repoId: target, files: files)
                    if self?.repoText.trimmingCharacters(in: .whitespacesAndNewlines)
                        .caseInsensitiveCompare(target) == .orderedSame {
                        self?.repoText = ""
                    }
                case .ms:
                    _ = try await client.startMSDownload(modelId: target)
                    if repo == nil { self?.msRepoText = "" }
                }
                self?.actionError = nil
                self?.lastFailedAction = nil
                await self?.refreshTasks()
            } catch {
                guard let self else { return }
                self.actionError = error.omlxDescription
                self.lastFailedAction = { [weak self] client in
                    self?.startDownload(repo: target, files: files, client: client)
                }
            }
        }
    }

    func pause(taskId: String, client: OMLXClient) {
        mutateTask(.pause, taskId: taskId, client: client)
    }

    func resume(taskId: String, client: OMLXClient) {
        mutateTask(.resume, taskId: taskId, client: client)
    }

    func cancel(taskId: String, client: OMLXClient) {
        mutateTask(.cancel, taskId: taskId, client: client)
    }

    func retry(taskId: String, client: OMLXClient) {
        mutateTask(.retry, taskId: taskId, client: client)
    }

    func remove(taskId: String, client: OMLXClient) {
        mutateTask(.remove, taskId: taskId, client: client)
    }

    private func mutateTask(_ mutation: TaskMutation, taskId: String, client: OMLXClient) {
        let activeSource = source
        Task { [weak self] in
            do {
                switch (activeSource, mutation) {
                case (.recommended, .pause), (.hf, .pause):
                    _ = try await client.pauseHFDownload(taskId: taskId)
                case (.ms, .pause):
                    _ = try await client.pauseMSDownload(taskId: taskId)
                case (.recommended, .resume), (.hf, .resume):
                    _ = try await client.resumeHFDownload(taskId: taskId)
                case (.ms, .resume):
                    _ = try await client.resumeMSDownload(taskId: taskId)
                case (.recommended, .cancel), (.hf, .cancel):
                    _ = try await client.cancelHFDownload(taskId: taskId)
                case (.ms, .cancel):
                    _ = try await client.cancelMSDownload(taskId: taskId)
                case (.recommended, .retry), (.hf, .retry):
                    _ = try await client.retryHFDownload(taskId: taskId)
                case (.ms, .retry):
                    _ = try await client.retryMSDownload(taskId: taskId)
                case (.recommended, .remove), (.hf, .remove):
                    _ = try await client.removeHFTask(taskId: taskId)
                case (.ms, .remove):
                    _ = try await client.removeMSTask(taskId: taskId)
                }
                self?.actionError = nil
                self?.lastFailedAction = nil
                await self?.refreshTasks()
            } catch {
                guard let self else { return }
                self.actionError = error.omlxDescription
                self.lastFailedAction = { [weak self] client in
                    self?.mutateTask(mutation, taskId: taskId, client: client)
                }
            }
        }
    }

    func loadRecommended(client: OMLXClient) async {
        self.recommendedLoading = true
        defer { self.recommendedLoading = false }
        do {
            // Trending-first, then popular, deduped by repoId. Mirrors how
            // the original dashboard surfaces both lists side-by-side.
            switch source {
            case .recommended:
                await loadHardwareRecommendations(client: client)
                return
            case .hf:
                let resp = try await client.getHFRecommended(modelFormat: hfModelFormat)
                self.recommended = Self.merge(trending: resp.trending, popular: resp.popular)
            case .ms:
                let resp = try await client.getMSRecommended()
                self.msRecommended = Self.merge(trending: resp.trending, popular: resp.popular)
            }
            self.actionError = nil
            self.lastFailedAction = nil
        } catch {
            // 502/504 are common (mirror unreachable, dev offline). Surface
            // but keep UI usable.
            self.actionError = error.omlxDescription
            self.lastFailedAction = { [weak self] client in
                Task { await self?.loadRecommended(client: client) }
            }
        }
    }

    private static func merge(trending: [HFModelInfo], popular: [HFModelInfo]) -> [HFModelInfo] {
        var seen = Set<String>()
        var merged: [HFModelInfo] = []
        for m in trending + popular where seen.insert(m.repoId).inserted {
            merged.append(m)
        }
        return merged
    }

    func refreshTasks() async {
        guard let client else {
            stopPolling()
            return
        }
        let requestedSource = source
        do {
            switch requestedSource {
            case .recommended, .hf:
                let fetched = try await client.listHFTasks().tasks
                if self.tasks != fetched {
                    self.tasks = fetched
                }
            case .ms:
                let fetched = try await client.listMSTasks().tasks
                if self.msTasks != fetched {
                    self.msTasks = fetched
                }
            }
            if (requestedSource == .ms) == (self.source == .ms), self.pollError != nil {
                self.pollError = nil
            }
        } catch is CancellationError {
            return
        } catch {
            if (requestedSource == .ms) == (self.source == .ms) {
                let message = error.omlxDescription
                if self.pollError != message {
                    self.pollError = message
                }
            }
        }
        syncPollingState()
    }

}
