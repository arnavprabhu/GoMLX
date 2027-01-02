import SwiftUI

@MainActor
@Observable
final class QuantizationScreenVM {
    enum QuantFormat: String, Hashable, CaseIterable, Sendable {
        case oq = "oq"
        case gomlxSym = "gomlx_sym"
    }

    enum ModelsLoadState: Equatable, Sendable {
        case idle
        case loading
        case loaded
        case failed(String)
    }

    enum EstimateState: Equatable, Sendable {
        case idle
        case loading
        case loaded(OQEstimateResponse)
        case failed(String)
    }

    // Form state
    var quantFormat: QuantFormat = .oq
    var selectedModelPath: String = ""
    var sensitivityModelPath: String = ""
    var oqLevel: Double = 4
    var symPreset: String = "w6s"
    var symHadamard: Bool = true
    var symMseClip: Bool = true
    var symQuantizeExperts: Bool = false
    var symHessianRefine: Bool = false
    var textOnly: Bool = false
    var preserveMtp: Bool = false
    var preserveNgram: Bool = false
    var dtype: String = "bfloat16"
    var enhanced: Bool = false
    var hadamard: Bool = false
    var imatrixReuseCache: Bool = true
    var imatrixCachePath: String = ""
    var imatrixStrict: Bool = false
    var advancedOpen: Bool = false
    var allowLowMemory: Bool = false

    // Server state
    private(set) var models: [OQModelInfo] = []
    private(set) var allModels: [OQModelInfo] = []
    private(set) var symPresets: [OQSymPresetInfo] = OQSymPresetInfo.fallbackManifest
    private(set) var modelsLoadState: ModelsLoadState = .idle
    private(set) var tasks: [OQTaskDTO] = []
    private(set) var estimateState: EstimateState = .idle

    var estimate: OQEstimateResponse? {
        if case .loaded(let est) = estimateState { return est }
        return nil
    }

    var uploadTasks: [HFUploadTaskDTO] = []
    var uploadTarget: OQTaskDTO?
    var uploadCandidateModels: [HFUploadModelInfo] = []
    var uploadValidatedUsername: String?
    var uploadOrgs: [HFOrgInfo] = []
    var uploadNamespace: String = ""
    var isValidatingToken: Bool = false
    var lastUploadError: String?

    // UI state
    private(set) var isStarting: Bool = false
    var lastError: String?
    var lastSuccess: String?

    @ObservationIgnored
    private weak var client: OMLXClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?
    @ObservationIgnored
    private var estimateDebounceTask: Task<Void, Never>?
    @ObservationIgnored
    private var successClearTask: Task<Void, Never>?
    @ObservationIgnored
    private var lastModelsLoadError: String?

    // Settings (no Codable persistence — form lives only while screen is open).
    private static let groupSize = 64

    // MARK: Derived

    var isModelsLoadFailed: Bool {
        if case .failed = modelsLoadState { return true }
        return false
    }

    /// Retry is only valid while the banner is still showing the models-load
    /// error. Once another action overwrites `lastError` (or the user dismisses
    /// the banner), the Retry button must not trigger a models reload.
    var canRetryModelsLoad: Bool {
        isModelsLoadFailed && lastModelsLoadError != nil && lastError == lastModelsLoadError
    }

    var currentSymPresetInfo: OQSymPresetInfo? {
        symPresets.first(where: { $0.id == symPreset }) ?? symPresets.first
    }

    var symIsHybridPreset: Bool {
        currentSymPresetInfo?.isHybrid ?? false
    }

    var activeSourceModels: [OQModelInfo] {
        if quantFormat == .gomlxSym && symIsHybridPreset {
            return allModels.filter { $0.isMlxQuantized == true }
        }
        return models
    }

    var selectedModelHasExperts: Bool {
        (activeSourceModels.first(where: { $0.path == selectedModelPath })?.numExperts ?? 0) > 0
    }

    var selectedPresetSupportsExperts: Bool {
        currentSymPresetInfo?.supportsExperts ?? true
    }

    var symExpertsLockedOn: Bool {
        currentSymPresetInfo?.defaults.quantizeExperts == true
    }

    var effectiveSymQuantizeExperts: Bool {
        symQuantizeExperts || symExpertsLockedOn
    }

    var fitsDisk: Bool {
        estimate?.effectiveFitsDisk ?? true
    }

    var fitsRam: Bool {
        estimate?.effectiveFitsRam ?? true
    }

    var canStartQuantization: Bool {
        guard !isStarting, !selectedModelPath.isEmpty else { return false }
        if !fitsDisk { return false }
        if !fitsRam && !allowLowMemory { return false }
        return true
    }

    func symPresetLabel(for preset: OQSymPresetInfo) -> String {
        switch preset.id {
        case "w6s":
            return String(localized: "quant.sym.preset.w6s",
                          defaultValue: "W6S — Balanced quality (beats FP8)",
                          comment: "GoMLX SymBlock preset picker option")
        case "w8s":
            return String(localized: "quant.sym.preset.w8s",
                          defaultValue: "W8S — Near-lossless (8-bit)",
                          comment: "GoMLX SymBlock preset picker option")
        case "w5n":
            return String(localized: "quant.sym.preset.w5n",
                          defaultValue: "W5N — High quality non-uniform (5-bit)",
                          comment: "GoMLX SymBlock preset picker option")
        case "w4s":
            return String(localized: "quant.sym.preset.w4s",
                          defaultValue: "W4S — Compact footprint (4-bit)",
                          comment: "GoMLX SymBlock preset picker option")
        case "w4n":
            return String(localized: "quant.sym.preset.w4n",
                          defaultValue: "W4N — Compact non-uniform (4-bit)",
                          comment: "GoMLX SymBlock preset picker option")
        case "w3n":
            return String(localized: "quant.sym.preset.w3n",
                          defaultValue: "W3N — Ultra-compact non-uniform (3-bit)",
                          comment: "GoMLX SymBlock preset picker option")
        case "w2n":
            return String(localized: "quant.sym.preset.w2n",
                          defaultValue: "W2N — Extreme compression (2-bit)",
                          comment: "GoMLX SymBlock preset picker option")
        case "hybrid_w6_w4":
            return String(localized: "quant.sym.preset.hybrid_w6_w4",
                          defaultValue: "Hybrid W6/W4 — 6-bit attention, 4-bit MLP",
                          comment: "GoMLX SymBlock preset picker option")
        case "hybrid_w8_w4":
            return String(localized: "quant.sym.preset.hybrid_w8_w4",
                          defaultValue: "Hybrid W8/W4 — 8-bit attention, 4-bit MLP",
                          comment: "GoMLX SymBlock preset picker option")
        case "moe_w6_w4":
            return String(localized: "quant.sym.preset.moe_w6_w4",
                          defaultValue: "MoE W6/W4 — 6-bit dense, 4-bit experts",
                          comment: "GoMLX SymBlock preset picker option")
        case "moe_w8_w4":
            return String(localized: "quant.sym.preset.moe_w8_w4",
                          defaultValue: "MoE W8/W4 — 8-bit dense, 4-bit experts",
                          comment: "GoMLX SymBlock preset picker option")
        case "dense_w6s":
            return String(localized: "quant.sym.preset.dense_w6s",
                          defaultValue: "Dense W6S — Upgrade MLX-quantized MoE (6-bit)",
                          comment: "GoMLX SymBlock preset picker option")
        case "dense_w8s":
            return String(localized: "quant.sym.preset.dense_w8s",
                          defaultValue: "Dense W8S — Upgrade MLX-quantized MoE (8-bit)",
                          comment: "GoMLX SymBlock preset picker option")
        case "auto_45":
            return String(localized: "quant.sym.preset.auto_45",
                          defaultValue: "Auto 4.5 bpw — Target 4.5 bits per weight",
                          comment: "GoMLX SymBlock preset picker option")
        case "auto_47":
            return String(localized: "quant.sym.preset.auto_47",
                          defaultValue: "Auto 4.7 bpw — Target 4.7 bits per weight",
                          comment: "GoMLX SymBlock preset picker option")
        case "auto_50":
            return String(localized: "quant.sym.preset.auto_50",
                          defaultValue: "Auto 5.0 bpw — Target 5.0 bits per weight",
                          comment: "GoMLX SymBlock preset picker option")
        case "auto_60":
            return String(localized: "quant.sym.preset.auto_60",
                          defaultValue: "Auto 6.0 bpw — Target 6.0 bits per weight",
                          comment: "GoMLX SymBlock preset picker option")
        case "v4_2bpw":
            return String(localized: "quant.sym.preset.v4_2bpw",
                          defaultValue: "V4 ~2.5 bpw — Ultra-compact mixed precision",
                          comment: "GoMLX SymBlock preset picker option")
        case "v4_4bpw":
            return String(localized: "quant.sym.preset.v4_4bpw",
                          defaultValue: "V4 ~4.1 bpw — Compact mixed precision",
                          comment: "GoMLX SymBlock preset picker option")
        case "v4_8bpw":
            return String(localized: "quant.sym.preset.v4_8bpw",
                          defaultValue: "V4 8-bit — Maximum quality",
                          comment: "GoMLX SymBlock preset picker option")
        default:
            return preset.id
        }
    }

    func handleFormatChange() {
        selectedModelPath = ""
        sensitivityModelPath = ""
        allowLowMemory = false
        estimateDebounceTask?.cancel()
        estimateState = .idle
    }

    func handleSymPresetChange() {
        allowLowMemory = false
        symQuantizeExperts = currentSymPresetInfo?.defaults.quantizeExperts ?? false
        if !activeSourceModels.contains(where: { $0.path == selectedModelPath }) {
            selectedModelPath = ""
            estimateDebounceTask?.cancel()
            estimateState = .idle
        }
    }

    func resetLowMemoryOverride() {
        allowLowMemory = false
    }

    /// True iff the source model offers sensible sensitivity candidates
    /// (same model family at lower precision, etc.). The HTML hides the
    /// dropdown entirely when this is empty.
    var sensitivityCandidates: [OQModelInfo] {
        guard let source = models.first(where: { $0.path == selectedModelPath })
        else { return [] }
        return allModels.filter { m in
            m.path != selectedModelPath
            && m.isQuantized
            && m.modelType == source.modelType
        }
    }

    var selectedIsVLM: Bool {
        models.first(where: { $0.path == selectedModelPath })?.isVlm ?? false
    }

    var selectedSupportsOqh: Bool {
        guard let model = models.first(where: { $0.path == selectedModelPath }),
              model.oqhSupported == true
        else { return false }
        return model.oqhMaxLevel.map { oqLevel < $0 } ?? true
    }

    /// oQh rides on the oQe calibration, so it applies only with oQe on.
    var hadamardActive: Bool {
        enhanced && hadamard && selectedSupportsOqh
    }

    /// Output-name suffix of the selected variant, as `resolve_output_name` adds it.
    var variantSuffix: String {
        hadamardActive ? "h" : (enhanced ? "e" : "")
    }

    var selectedHasMTP: Bool {
        models.first(where: { $0.path == selectedModelPath })?.hasMtpHeads ?? false
    }

    var selectedHasBundledDspark: Bool {
        models.first(where: { $0.path == selectedModelPath })?.hasBundledDspark ?? false
    }

    var selectedHasEngram: Bool {
        models.first(where: { $0.path == selectedModelPath })?.modelType == "deepseek_v41"
    }

    /// Estimate strip — memory pill. Mirrors `oqEstimatedMemory` in JS:
    /// if a sensitivity model is picked memory ≈ sens.size × 1.5 + 5 GB,
    /// else the `memory_streaming_formatted` from the API, else the source
    /// model's static `memory_streaming.peak_formatted`.
    var memoryText: String {
        if let est = estimate {
            if quantFormat == .oq,
               !sensitivityModelPath.isEmpty,
               let sens = allModels.first(where: { $0.path == sensitivityModelPath }) {
                let bytes = Int64(Double(sens.size) * 1.5) + 5 * 1024 * 1024 * 1024
                return ByteFormat.binary(bytes)
            }
            if let ram = est.ramRequiredFormatted, !ram.isEmpty { return ram }
            if let m = est.memoryStreamingFormatted, !m.isEmpty { return m }
        }
        return activeSourceModels.first(where: { $0.path == selectedModelPath })?
            .memoryStreaming?.peakFormatted ?? ""
    }

    var bpwText: String {
        guard let est = estimate else { return "" }
        return String(format: "%.1f", est.effectiveBpw)
    }

    var outputSizeText: String {
        estimate?.outputSizeFormatted ?? ""
    }

    // MARK: Lifecycle

    func start(client: OMLXClient) async {
        self.client = client
        await loadModels()
        await loadUploadCandidates()
        await loadTasks()
        await loadUploadTasks()
        startPollingIfNeeded()
    }

    func stop() {
        pollTask?.cancel(); pollTask = nil
        estimateDebounceTask?.cancel(); estimateDebounceTask = nil
        successClearTask?.cancel(); successClearTask = nil
    }

    // MARK: Loaders

    func loadModels(client overrideClient: OMLXClient? = nil) async {
        if let overrideClient {
            self.client = overrideClient
        }
        guard let client else { return }
        let previousLoadError = lastModelsLoadError
        self.modelsLoadState = .loading
        do {
            let resp = try await client.listOQModels()
            self.models = resp.models
            self.allModels = resp.allModels
            if let manifest = resp.symPresets, !manifest.isEmpty {
                self.symPresets = manifest
                if !manifest.contains(where: { $0.id == self.symPreset }) {
                    self.symPreset = manifest[0].id
                }
            }
            self.modelsLoadState = .loaded
            self.lastModelsLoadError = nil
            if let previousLoadError, self.lastError == previousLoadError {
                self.lastError = nil
            }
        } catch {
            let description = error.omlxDescription
            self.modelsLoadState = .failed(description)
            let message = String(localized: "quant.error.load_models",
                                 defaultValue: "Failed to load models: \(description)",
                                 comment: "Banner error message when listing OQ models fails. Placeholder is the underlying error")
            self.lastModelsLoadError = message
            self.lastError = message
        }
    }

    func retryLoadModels(client overrideClient: OMLXClient? = nil) async {
        await loadModels(client: overrideClient)
    }

    private func loadTasks() async {
        guard let client else { return }
        do {
            let resp = try await client.listOQTasks()
            // If a task just transitioned from active → completed, refresh
            // the model list (so the new quantized model shows up as a
            // sensitivity candidate) and the upload candidate list (so the
            // README picker can copy from it). No manual reload required.
            let hadActive = self.tasks.contains(where: { $0.isActive })
            let hasActiveNow = resp.tasks.contains(where: { $0.isActive })
            self.tasks = resp.tasks
            if hadActive && !hasActiveNow {
                await loadModels()
                await loadUploadCandidates()
            }
        } catch {
            // Polling failure is expected during server restarts — don't
            // clobber the user-facing banner with transient errors.
        }
    }

    /// Loads local oQ models that can serve as a README source when the user
    /// picks "Copy from <model>" in the upload sheet. Filtered to oQ output
    /// (matching the HTML panel's `oq_models` slot) so the dropdown stays
    /// short.
    func loadUploadCandidates() async {
        guard let client else { return }
        do {
            let resp = try await client.listHFUploadModels()
            self.uploadCandidateModels = resp.oqModels
        } catch {
            // Soft-fail — the auto-generate path still works without
            // candidates, so we don't block the sheet on this.
        }
    }

    private func loadUploadTasks() async {
        guard let client else { return }
        do {
            let resp = try await client.listHFUploadTasks()
            self.uploadTasks = resp.tasks
        } catch {
            // Polling failure: stay quiet (same rationale as loadTasks).
        }
    }

    // MARK: Polling

    private func startPollingIfNeeded() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let hasActive = await MainActor.run {
                    self.tasks.contains(where: { $0.isActive })
                    || self.uploadTasks.contains(where: { $0.isActive })
                }
                if hasActive {
                    try? await Task.sleep(for: .seconds(2))
                    if Task.isCancelled { return }
                    await self.loadTasks()
                    await self.loadUploadTasks()
                } else {
                    // Idle poll cadence — 6 s while no work is queued.
                    try? await Task.sleep(for: .seconds(6))
                    if Task.isCancelled { return }
                    await self.loadTasks()
                    await self.loadUploadTasks()
                }
            }
        }
    }

    // MARK: Estimate (debounced)

    /// Schedules a 300 ms debounced fetch — matches the JS dashboard. Each
    /// call cancels the previous timer so rapid changes (typing in a select,
    /// keyboard arrows) collapse to a single network round-trip.
    func scheduleEstimateRefresh(client: OMLXClient) {
        estimateDebounceTask?.cancel()
        allowLowMemory = false
        guard !selectedModelPath.isEmpty else {
            estimateState = .idle
            return
        }
        estimateState = .loading
        estimateDebounceTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(300))
            guard let self, !Task.isCancelled else { return }
            await self.performEstimateFetch(client: client)
        }
    }

    func performEstimateFetch(client: OMLXClient) async {
        guard !selectedModelPath.isEmpty else {
            estimateState = .idle
            return
        }
        estimateState = .loading
        let path = selectedModelPath
        let format = quantFormat
        let level = oqLevel
        let preset = symPreset
        let quantizeExperts = effectiveSymQuantizeExperts
        let includeQuantized = symIsHybridPreset
        let hessianRefine = symHessianRefine
        let preserve = selectedHasMTP && preserveMtp
        let preserveTables = selectedHasEngram && preserveNgram
        let onlyText = textOnly
        let outputDtype = dtype
        do {
            let est = try await client.estimateOQ(
                modelPath: path,
                oqLevel: level,
                quantFormat: format.rawValue,
                symPreset: preset,
                symQuantizeExperts: quantizeExperts,
                symIncludeQuantized: includeQuantized,
                symHessianRefine: hessianRefine,
                preserveMtp: preserve,
                preserveNgramTable: preserveTables,
                textOnly: onlyText,
                dtype: outputDtype
            )
            guard !Task.isCancelled,
                  self.selectedModelPath == path,
                  self.quantFormat == format else {
                return
            }
            self.estimateState = .loaded(est)
        } catch is CancellationError {
            return
        } catch {
            guard !Task.isCancelled,
                  self.selectedModelPath == path,
                  self.quantFormat == format else {
                return
            }
            self.estimateState = .failed(error.omlxDescription)
        }
    }

    // MARK: Actions

    func startQuantization(client: OMLXClient) {
        guard canStartQuantization else { return }
        Task { [weak self] in
            await self?.submitQuantization(client: client)
        }
    }

    func submitQuantization(client: OMLXClient) async {
        guard canStartQuantization else { return }
        isStarting = true
        defer { isStarting = false }
        lastError = nil
        lastSuccess = nil
        let isSym = quantFormat == .gomlxSym
        let body = OQStartRequest(
            modelPath: selectedModelPath,
            quantFormat: quantFormat.rawValue,
            oqLevel: oqLevel,
            groupSize: Self.groupSize,
            sensitivityModelPath: isSym ? "" : sensitivityModelPath,
            textOnly: isSym ? false : textOnly,
            dtype: dtype,
            preserveMtp: isSym ? false : (selectedHasMTP && preserveMtp),
            preserveNgramTable: isSym ? false : (selectedHasEngram && preserveNgram),
            enhanced: isSym ? false : enhanced,
            hadamard: isSym ? symHadamard : hadamardActive,
            imatrixCachePath: isSym ? "" : imatrixCachePath.trimmingCharacters(in: .whitespacesAndNewlines),
            imatrixReuseCache: imatrixReuseCache,
            imatrixStrict: isSym ? false : imatrixStrict,
            symPreset: symPreset,
            symMseClip: symMseClip,
            symQuantizeExperts: effectiveSymQuantizeExperts,
            symHessianRefine: symHessianRefine,
            symIncludeQuantized: symIsHybridPreset,
            allowLowMemory: allowLowMemory
        )
        let displayName = activeSourceModels.first(where: { $0.path == selectedModelPath })?.name
            ?? selectedModelPath
        let levelLabel: String
        if isSym {
            levelLabel = currentSymPresetInfo.map { symPresetLabel(for: $0) } ?? symPreset
        } else {
            levelLabel = ((oqLevel.rounded() == oqLevel)
                ? "oQ\(Int(oqLevel))" : "oQ\(oqLevel)")
                + variantSuffix
        }
        do {
            let resp = try await client.startOQQuantization(body)
            if resp.success {
                self.allowLowMemory = false
                self.lastSuccess = String(localized: "quant.success.started",
                                          defaultValue: "Quantization started: \(displayName) → \(levelLabel)",
                                          comment: "Success banner after a quant job starts. Placeholders: source model name, target oQ level")
                self.scheduleSuccessClear()
            } else {
                self.lastError = String(localized: "quant.error.server_refused",
                                        defaultValue: "Server refused the request",
                                        comment: "Banner error when the server returned success=false for a quant start")
            }
            await self.loadTasks()
        } catch {
            self.lastError = String(localized: "quant.error.start_failed",
                                    defaultValue: "Failed to start: \(error.omlxDescription)",
                                    comment: "Banner error when starting a quant job throws. Placeholder is the underlying error")
        }
    }

    func cancelTask(taskId: String, client: OMLXClient) {
        Task { [weak self] in
            await self?.performCancelTask(taskId: taskId, client: client)
        }
    }

    func performCancelTask(taskId: String, client: OMLXClient) async {
        do {
            _ = try await client.cancelOQTask(taskId: taskId)
            await self.loadTasks()
        } catch {
            self.lastError = String(localized: "quant.error.cancel_failed",
                                    defaultValue: "Cancel failed: \(error.omlxDescription)",
                                    comment: "Banner error when cancelling a quant task throws. Placeholder is the underlying error")
        }
    }

    func removeTask(taskId: String, client: OMLXClient) {
        Task { [weak self] in
            await self?.performRemoveTask(taskId: taskId, client: client)
        }
    }

    func performRemoveTask(taskId: String, client: OMLXClient) async {
        do {
            _ = try await client.removeOQTask(taskId: taskId)
            await self.loadTasks()
        } catch {
            self.lastError = String(localized: "quant.error.remove_failed",
                                    defaultValue: "Remove failed: \(error.omlxDescription)",
                                    comment: "Banner error when removing a quant task throws. Placeholder is the underlying error")
        }
    }

    private func scheduleSuccessClear() {
        successClearTask?.cancel()
        successClearTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(5))
            if Task.isCancelled { return }
            await MainActor.run { self?.lastSuccess = nil }
        }
    }

    // MARK: Upload actions

    /// Validates the server's stored HF token against `/api/upload/validate-token`.
    /// On success the namespace defaults to the returned username (with orgs
    /// available via the Popup in the sheet).
    func validateUploadToken(client: OMLXClient) async {
        isValidatingToken = true
        lastUploadError = nil
        defer { isValidatingToken = false }
        do {
            let resp = try await client.validateHFUploadToken()
            self.uploadValidatedUsername = resp.username
            self.uploadOrgs = resp.orgs
            self.uploadNamespace = resp.username
        } catch {
            self.uploadValidatedUsername = nil
            self.uploadOrgs = []
            self.uploadNamespace = ""
            let failed = String(localized: "quant.upload.error.validate_failed",
                                defaultValue: "Validate failed: \(error.omlxDescription)",
                                comment: "Error message when HF token validation throws. Placeholder is the underlying error description")
            let hint = String(localized: "quant.upload.error.validate_hint",
                              defaultValue: "Set the Hugging Face token in Settings > Server.",
                              comment: "Appended to the validation error to point at the screen where the HF token is set")
            self.lastUploadError = "\(failed) \(hint)"
        }
    }

    /// Submits a configured upload job. The caller (the sheet) clears
    /// `uploadTarget` on success; on failure we surface the message via
    /// `lastUploadError` and leave the sheet open so the user can correct
    /// the body and retry without losing their inputs.
    func startUpload(body: HFUploadStartRequest, client: OMLXClient) async {
        lastUploadError = nil
        do {
            let resp = try await client.startHFUpload(body)
            if resp.success == false {
                lastUploadError = String(localized: "quant.upload.error.server_refused",
                                         defaultValue: "Server refused the request",
                                         comment: "Error when the server returned success=false for an upload start")
            }
            await loadUploadTasks()
            // Make sure the polling loop picks up the new active task even
            // if nothing else was running before this submission.
            startPollingIfNeeded()
        } catch {
            lastUploadError = String(localized: "quant.upload.error.start_failed",
                                     defaultValue: "Upload failed: \(error.omlxDescription)",
                                     comment: "Error when an upload start request throws. Placeholder is the underlying error description")
        }
    }

    func cancelUpload(taskId: String, client: OMLXClient) {
        Task { [weak self] in
            await self?.performCancelUpload(taskId: taskId, client: client)
        }
    }

    func performCancelUpload(taskId: String, client: OMLXClient) async {
        do {
            _ = try await client.cancelHFUploadTask(taskId: taskId)
            await self.loadUploadTasks()
        } catch {
            self.lastError = String(localized: "quant.upload.error.cancel_failed",
                                    defaultValue: "Cancel failed: \(error.omlxDescription)",
                                    comment: "Error when cancelling an upload task throws. Placeholder is the underlying error")
        }
    }

    func removeUpload(taskId: String, client: OMLXClient) {
        Task { [weak self] in
            await self?.performRemoveUpload(taskId: taskId, client: client)
        }
    }

    func performRemoveUpload(taskId: String, client: OMLXClient) async {
        do {
            _ = try await client.removeHFUploadTask(taskId: taskId)
            await self.loadUploadTasks()
        } catch {
            self.lastError = String(localized: "quant.upload.error.remove_failed",
                                    defaultValue: "Remove failed: \(error.omlxDescription)",
                                    comment: "Error when removing an upload task throws. Placeholder is the underlying error")
        }
    }

}
