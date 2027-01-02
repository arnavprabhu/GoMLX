import SwiftUI

@MainActor
@Observable
final class ModelsScreenVM {
    private(set) var allModels: [ModelDTO] = []
    var librarySearch = ""
    /// Top-level error for list fetches and non-load/unload library actions.
    var pollError: String?
    /// Error from the last Reload models action, preserved across 2 s polls.
    private(set) var reloadError: String?
    var lastError: String? { pollError ?? reloadError }
    /// Per-model action errors (load, unload, favorite, remove) keyed by model ID, preserved across 2 s polls.
    private(set) var actionErrors: [String: ModelActionError] = [:]
    /// Library row the user just clicked "trash" on; non-nil drives the
    /// confirmation dialog. Cleared on cancel or after delete completes.
    var pendingRemoveID: String?
    /// While a delete is in flight, the row shows a spinner instead of the
    /// trash glyph and the whole row's button-stack is disabled to prevent
    /// double-tap deletes against a model the server is still unloading.
    private(set) var deletingID: String?
    @ObservationIgnored
    private var favoritingIDs: Set<String> = []

    /// Files tab of the model card opened from an update badge.
    var updateTarget: ModelCardTarget?
    private(set) var isCheckingUpdates = false
    private(set) var isReloading = false
    private(set) var updateStatus: String?
    /// Results of the last update check, keyed by lowercased repo id.
    private var updates: [String: HFModelUpdateDTO] = [:]
    private var repoByModel: [String: String] = [:]

    @ObservationIgnored
    private weak var client: OMLXClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?

    var activeModels: [ModelDTO] {
        allModels.filter { $0.loaded || $0.isLoading }
    }
    var libraryModels: [ModelDTO] { allModels }

    func update(for id: String) -> HFModelUpdateDTO? {
        repoByModel[id].flatMap { updates[$0.lowercased()] }
    }

    func showUpdate(for id: String) {
        guard let repo = repoByModel[id] else { return }
        updateTarget = ModelCardTarget(repoId: repo, source: .huggingFace, startTab: .files)
    }

    func reload(client: OMLXClient) async {
        guard !isReloading else { return }
        reloadError = nil
        isReloading = true
        self.client = client
        defer { isReloading = false }
        do {
            _ = try await client.reloadModels()
            await refresh(client: client)
        } catch {
            reloadError = error.omlxDescription
        }
    }

    func dismissLastError() {
        pollError = nil
        reloadError = nil
    }

    func checkForUpdates(client: OMLXClient) async {
        isCheckingUpdates = true
        defer { isCheckingUpdates = false }
        do {
            // The server skips repos it did not download or still downloads.
            var repos: [String: String] = [:]
            for m in try await client.listHFLocalModels().models where m.sourceType == "local" {
                if let repo = m.repoId { repos[m.name] = repo }
            }
            repoByModel = repos
            let result = try await client.checkHFModelUpdates(repoIds: Set(repos.values).sorted())
            if result.checked == 0 {
                updates = [:]
                updateStatus = String(localized: "models.updates.nothing",
                                      defaultValue: "No eligible models to check.")
            } else if result.failed.count == result.checked {
                updateStatus = String(localized: "models.updates.check_failed",
                                      defaultValue: "Could not check for model updates. Previous results are last known results.")
            } else {
                updates = Dictionary(result.updates.map { ($0.key.lowercased(), $0.value) },
                                     uniquingKeysWith: { first, _ in first })
                updateStatus = String(localized: "models.updates.result",
                                      defaultValue: "Updates available: \(updates.count) · Checked: \(result.checked) · Failed: \(result.failed.count)")
            }
        } catch {
            updateStatus = String(localized: "models.updates.check_error",
                                  defaultValue: "Could not check for model updates: \(error.omlxDescription)")
        }
    }

    func startUpdate(repo: String, files: [String]?, client: OMLXClient) async -> Bool {
        do {
            _ = try await client.startHFDownload(repoId: repo, files: files)
            updates.removeValue(forKey: repo.lowercased())
            return true
        } catch {
            updateStatus = String(localized: "models.updates.start_error",
                                  defaultValue: "Could not start the model update: \(error.omlxDescription)")
            return false
        }
    }

    func start(client: OMLXClient) async {
        self.client = client
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refresh()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    func stop() {
        pollTask?.cancel()
        pollTask = nil
    }

    func actionError(for id: String) -> ModelActionError? {
        actionErrors[id]
    }

    func dismissActionError(for id: String) {
        actionErrors.removeValue(forKey: id)
    }

    func retryAction(for id: String, client: OMLXClient) {
        guard let failed = actionErrors.removeValue(forKey: id) else { return }
        switch failed.action {
        case .load:
            load(id: id, client: client)
        case .unload:
            unload(id: id, client: client)
        case .setFavorite(let favorite):
            setFavorite(id: id, favorite: favorite, client: client)
        case .remove:
            remove(id: id, client: client)
        }
    }

    func load(id: String, client: OMLXClient) {
        actionErrors.removeValue(forKey: id)
        Task { [weak self] in
            await self?.performLoad(id: id, client: client)
        }
    }

    func unload(id: String, client: OMLXClient) {
        actionErrors.removeValue(forKey: id)
        Task { [weak self] in
            await self?.performUnload(id: id, client: client)
        }
    }

    func performLoad(id: String, client: OMLXClient) async {
        self.client = client
        actionErrors.removeValue(forKey: id)
        do {
            _ = try await client.loadModel(id: id)
            actionErrors.removeValue(forKey: id)
            await refresh(client: client)
        } catch {
            actionErrors[id] = ModelActionError(action: .load, message: error.omlxDescription)
        }
    }

    func performUnload(id: String, client: OMLXClient) async {
        self.client = client
        actionErrors.removeValue(forKey: id)
        do {
            _ = try await client.unloadModel(id: id)
            actionErrors.removeValue(forKey: id)
            await refresh(client: client)
        } catch {
            actionErrors[id] = ModelActionError(action: .unload, message: error.omlxDescription)
        }
    }

    func setFavorite(id: String, favorite: Bool, client: OMLXClient) {
        actionErrors.removeValue(forKey: id)
        Task { [weak self] in
            await self?.performSetFavorite(id: id, favorite: favorite, client: client)
        }
    }

    func performSetFavorite(id: String, favorite: Bool, client: OMLXClient) async {
        guard !favoritingIDs.contains(id) else { return }
        self.client = client
        favoritingIDs.insert(id)
        defer { favoritingIDs.remove(id) }
        actionErrors.removeValue(forKey: id)
        do {
            var patch = ModelSettingsPatch()
            patch.isFavorite = favorite
            _ = try await client.updateModelSettings(id: id, patch: patch)
            actionErrors.removeValue(forKey: id)
            await refresh(client: client)
        } catch {
            actionErrors[id] = ModelActionError(
                action: .setFavorite(favorite),
                message: error.omlxDescription
            )
        }
    }

    func remove(id: String, client: OMLXClient) {
        pendingRemoveID = nil
        actionErrors.removeValue(forKey: id)
        Task { [weak self] in
            await self?.performRemove(id: id, client: client)
        }
    }

    func performRemove(id: String, client: OMLXClient) async {
        guard deletingID != id else { return }
        self.client = client
        pendingRemoveID = nil
        deletingID = id
        defer { if deletingID == id { deletingID = nil } }
        actionErrors.removeValue(forKey: id)
        do {
            _ = try await client.deleteHFModel(modelName: id)
            actionErrors.removeValue(forKey: id)
            await refresh(client: client)
        } catch {
            actionErrors[id] = ModelActionError(
                action: .remove,
                message: error.omlxDescription
            )
        }
    }

    func refresh(client overrideClient: OMLXClient? = nil) async {
        guard let activeClient = overrideClient ?? client else { return }
        do {
            let models = sortModelsByName(try await activeClient.listModels().models)
            self.allModels = models
            self.pollError = nil
            self.actionErrors = ModelActionError.reconcile(self.actionErrors, against: models)
        } catch {
            self.pollError = error.omlxDescription
        }
    }

}
