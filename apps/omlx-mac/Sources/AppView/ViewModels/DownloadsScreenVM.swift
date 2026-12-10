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
    private weak var client: OMLXClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?
    @ObservationIgnored
    private var hasLoadedHardwareRecommendations = false
    @ObservationIgnored
    private var hasLoadedHFRecommended = false
    @ObservationIgnored
    private var hasLoadedMSRecommended = false

    var activeTasks: [HFTaskDTO] {
        (source == .ms ? msTasks : tasks).filter { $0.isActive }
    }
    var terminalTasks: [HFTaskDTO] {
        (source == .ms ? msTasks : tasks).filter { !$0.isActive }
    }

    func start(client: OMLXClient) async {
        self.client = client
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refreshTasks()
                try? await Task.sleep(for: .milliseconds(500))
            }
        }
        await refreshMirrors(client: client)
        await refreshMsAvailability(client: client)
        await loadActiveRecommendedIfNeeded(client: client)
    }

    /// Source-switch hook. When the user picks the other source, kick a
    /// task refresh + lazy recommended load for that source. Mirror state
    /// already lives in the VM, so the new form's preview values are ready
    /// instantly.
    private func sourceDidChange() {
        guard let client else { return }
        Task { [weak self] in
            await self?.refreshTasks()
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

    func saveMirror(client: OMLXClient) {
        let draft = mirrorDraft.trimmingCharacters(in: .whitespaces)
        // Server treats empty string as "reset to default" — pass it through.
        Task { [weak self] in
            guard let self else { return }
            self.mirrorBusy = true
            defer { Task { @MainActor [weak self] in self?.mirrorBusy = false } }
            do {
                _ = try await client.updateGlobalSettings(
                    GlobalSettingsPatch(hfEndpoint: draft)
                )
                self.mirrorEndpoint = draft
                self.isEditingMirror = false
                self.mirrorDraft = ""
                self.actionError = nil
                self.lastFailedAction = nil
            } catch {
                self.actionError = error.omlxDescription
                self.lastFailedAction = { [weak self] client in
                    guard let self else { return }
                    self.mirrorDraft = draft
                    self.saveMirror(client: client)
                }
            }
        }
    }

    func resetMirror(client: OMLXClient) {
        mirrorDraft = ""
        saveMirror(client: client)
    }

    func saveMsMirror(client: OMLXClient) {
        let draft = msMirrorDraft.trimmingCharacters(in: .whitespaces)
        Task { [weak self] in
            guard let self else { return }
            self.msMirrorBusy = true
            defer { Task { @MainActor [weak self] in self?.msMirrorBusy = false } }
            do {
                _ = try await client.updateGlobalSettings(
                    GlobalSettingsPatch(msEndpoint: draft)
                )
                self.msMirrorEndpoint = draft
                self.isEditingMsMirror = false
                self.msMirrorDraft = ""
                self.actionError = nil
                self.lastFailedAction = nil
            } catch {
                self.actionError = error.omlxDescription
                self.lastFailedAction = { [weak self] client in
                    guard let self else { return }
                    self.msMirrorDraft = draft
                    self.saveMsMirror(client: client)
                }
            }
        }
    }

    func resetMsMirror(client: OMLXClient) {
        msMirrorDraft = ""
        saveMsMirror(client: client)
    }

    // MARK: Autocomplete

    /// Driven by .onChange(of: vm.repoText) in the view. Cancels any in-
    /// flight search, debounces 300 ms, then fires GET /admin/api/hf/search.
    /// Stays quiet when input is < 2 chars or matches the previous result
    /// (avoids hammering the API for trivial keystrokes).
    func updateSearch(query rawQuery: String, client: OMLXClient) {
        let q = rawQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        searchTask?.cancel()
        if q.isEmpty {
            searchResults = []
            searchLoading = false
            searchError = nil
            searchDismissed = false
            lastSearchQuery = ""
            return
        }
        if q == lastSearchQuery && !searchResults.isEmpty && searchError == nil {
            return
        }
        if q.count < 2 {
            searchError = nil
            return
        }
        searchDismissed = false
        searchError = nil
        searchTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(300))
            if Task.isCancelled { return }
            guard let self else { return }
            self.searchLoading = true
            defer { Task { @MainActor [weak self] in self?.searchLoading = false } }
            do {
                let resp = try await client.searchHFModels(
                    query: q, limit: 20, modelFormat: self.hfModelFormat
                )
                if Task.isCancelled { return }
                self.searchResults = resp.models
                self.searchError = nil
                self.lastSearchQuery = q
            } catch is CancellationError {
                return
            } catch {
                self.searchResults = []
                self.searchError = error.omlxDescription
            }
        }
    }

    func retrySearch(client: OMLXClient) {
        lastSearchQuery = ""
        searchError = nil
        searchDismissed = false
        updateSearch(query: repoText, client: client)
    }

    func pickSearchResult(_ model: HFModelInfo) {
        repoText = model.repoId
        // Picking a result means we don't want a popup again for the same
        // string — store it as the satisfied query.
        lastSearchQuery = model.repoId
        searchResults = []
        searchError = nil
        searchDismissed = true
    }

    func dismissSearch() {
        searchTask?.cancel()
        searchResults = []
        searchError = nil
        searchDismissed = true
    }

    // MARK: - MS autocomplete

    /// Mirror of `updateSearch` for the ModelScope source. Same debounce,
    /// same min-length, same cancel semantics — only the endpoint changes.
    func updateMsSearch(query rawQuery: String, client: OMLXClient) {
        let q = rawQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        msSearchTask?.cancel()
        if q.isEmpty {
            msSearchResults = []
            msSearchLoading = false
            msSearchError = nil
            msSearchDismissed = false
            lastMsSearchQuery = ""
            return
        }
        if q == lastMsSearchQuery && !msSearchResults.isEmpty && msSearchError == nil { return }
        if q.count < 2 {
            msSearchError = nil
            return
        }
        msSearchDismissed = false
        msSearchError = nil
        msSearchTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(300))
            if Task.isCancelled { return }
            guard let self else { return }
            self.msSearchLoading = true
            defer { Task { @MainActor [weak self] in self?.msSearchLoading = false } }
            do {
                let resp = try await client.searchMSModels(query: q, limit: 20)
                if Task.isCancelled { return }
                self.msSearchResults = resp.models
                self.msSearchError = nil
                self.lastMsSearchQuery = q
            } catch is CancellationError {
                return
            } catch {
                self.msSearchResults = []
                self.msSearchError = error.omlxDescription
            }
        }
    }

    func retryMsSearch(client: OMLXClient) {
        lastMsSearchQuery = ""
        msSearchError = nil
        msSearchDismissed = false
        updateMsSearch(query: msRepoText, client: client)
    }

    func pickMsSearchResult(_ model: MSModelInfo) {
        msRepoText = model.repoId
        lastMsSearchQuery = model.repoId
        msSearchResults = []
        msSearchError = nil
        msSearchDismissed = true
    }

    func dismissMsSearch() {
        msSearchTask?.cancel()
        msSearchResults = []
        msSearchError = nil
        msSearchDismissed = true
    }

    func stop() {
        pollTask?.cancel()
        pollTask = nil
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

    func cancel(taskId: String, client: OMLXClient) {
        let activeSource = source
        Task { [weak self] in
            do {
                switch activeSource {
                case .recommended, .hf: _ = try await client.cancelHFDownload(taskId: taskId)
                case .ms: _ = try await client.cancelMSDownload(taskId: taskId)
                }
                self?.actionError = nil
                self?.lastFailedAction = nil
                await self?.refreshTasks()
            } catch {
                guard let self else { return }
                self.actionError = error.omlxDescription
                self.lastFailedAction = { [weak self] client in
                    self?.cancel(taskId: taskId, client: client)
                }
            }
        }
    }

    func retry(taskId: String, client: OMLXClient) {
        let activeSource = source
        Task { [weak self] in
            do {
                switch activeSource {
                case .recommended, .hf: _ = try await client.retryHFDownload(taskId: taskId)
                case .ms: _ = try await client.retryMSDownload(taskId: taskId)
                }
                self?.actionError = nil
                self?.lastFailedAction = nil
                await self?.refreshTasks()
            } catch {
                guard let self else { return }
                self.actionError = error.omlxDescription
                self.lastFailedAction = { [weak self] client in
                    self?.retry(taskId: taskId, client: client)
                }
            }
        }
    }

    func remove(taskId: String, client: OMLXClient) {
        let activeSource = source
        Task { [weak self] in
            do {
                switch activeSource {
                case .recommended, .hf: _ = try await client.removeHFTask(taskId: taskId)
                case .ms: _ = try await client.removeMSTask(taskId: taskId)
                }
                self?.actionError = nil
                self?.lastFailedAction = nil
                await self?.refreshTasks()
            } catch {
                guard let self else { return }
                self.actionError = error.omlxDescription
                self.lastFailedAction = { [weak self] client in
                    self?.remove(taskId: taskId, client: client)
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

    private func refreshTasks() async {
        guard let client else { return }
        do {
            switch source {
            case .recommended, .hf: self.tasks = try await client.listHFTasks().tasks
            case .ms: self.msTasks = try await client.listMSTasks().tasks
            }
            self.pollError = nil
        } catch {
            self.pollError = error.omlxDescription
        }
    }

}
