import XCTest
@testable import oMLX

@MainActor
final class BannerErrorStateTests: XCTestCase {
    private var stub: BannerErrorStubServer { BannerErrorStubURLProtocol.server }

    nonisolated override func tearDown() {
        BannerErrorStubURLProtocol.server.reset()
        super.tearDown()
    }

    private func makeClient() -> (OMLXClient, URLSession) {
        stub.reset()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [BannerErrorStubURLProtocol.self]
        let session = URLSession(configuration: configuration)
        return (OMLXClient(host: "127.0.0.1", port: 18191, apiKey: nil, session: session), session)
    }

    // MARK: - BannerErrorState Core

    func testActionErrorTakesPriorityOverPollErrorAndSurvivesClearPollError() {
        let state = BannerErrorState()

        state.setPollError("Poll failed") {}
        XCTAssertEqual(state.displayedError, "Poll failed")
        XCTAssertTrue(state.canRetry)

        state.setActionError("Save failed") {}
        XCTAssertEqual(state.displayedError, "Save failed")
        XCTAssertEqual(state.actionError, "Save failed")
        XCTAssertEqual(state.pollError, "Poll failed")
        XCTAssertTrue(state.canRetry)

        // Successful background poll clears pollError without touching actionError.
        state.clearPollError()
        XCTAssertNil(state.pollError)
        XCTAssertEqual(state.displayedError, "Save failed")
        XCTAssertTrue(state.canRetry)

        // A new poll error does not displace the active action error.
        state.setPollError("Poll failed again") {}
        XCTAssertEqual(state.displayedError, "Save failed")

        // Clearing actionError falls back to the active pollError.
        state.clearActionError()
        XCTAssertEqual(state.displayedError, "Poll failed again")
        XCTAssertTrue(state.canRetry)

        // Dismiss clears both slots.
        state.setActionError("Another action error") {}
        state.dismiss()
        XCTAssertNil(state.displayedError)
        XCTAssertNil(state.actionError)
        XCTAssertNil(state.pollError)
        XCTAssertFalse(state.canRetry)
    }

    func testValidationErrorHidesRetryEvenWithUnderlyingPollError() async {
        let state = BannerErrorState()
        var pollRetried = false

        state.setPollError("Initial load failed") {
            pollRetried = true
        }
        XCTAssertTrue(state.canRetry)

        state.setValidationError("Idle Timeout must be >= 60 seconds.")
        XCTAssertEqual(state.displayedError, "Idle Timeout must be >= 60 seconds.")
        XCTAssertFalse(state.canRetry)

        // Calling retry while a validation error is displayed must be a no-op.
        await state.retryAsync()
        XCTAssertFalse(pollRetried)
        XCTAssertEqual(state.displayedError, "Idle Timeout must be >= 60 seconds.")

        // Clearing the validation error reveals the underlying retryable poll error.
        state.clearActionError()
        XCTAssertEqual(state.displayedError, "Initial load failed")
        XCTAssertTrue(state.canRetry)

        await state.retryAsync()
        XCTAssertTrue(pollRetried)
        XCTAssertNil(state.displayedError)
    }

    func testConcurrentRetryGuardPreventsDuplicateInvocation() async {
        let state = BannerErrorState()
        var invocations = 0
        var continuation: CheckedContinuation<Void, Never>?
        let started = expectation(description: "retry started")

        state.setActionError("Transient failure") {
            invocations += 1
            started.fulfill()
            await withCheckedContinuation { cont in
                continuation = cont
            }
        }

        state.retry()
        await fulfillment(of: [started], timeout: 2.0)
        XCTAssertTrue(state.isRetrying)

        // Second retry while first is still running must be ignored.
        state.retry()
        XCTAssertEqual(invocations, 1)

        continuation?.resume()
        // Wait for the retry task to finish and clear `isRetrying`.
        for _ in 0..<50 where state.isRetrying {
            await Task.yield()
        }

        XCTAssertFalse(state.isRetrying)
        XCTAssertEqual(invocations, 1)
    }

    func testWeakCaptureInRetryClosureDoesNotRetainOwner() {
        final class DummyOwner {}

        let state = BannerErrorState()
        weak var weakOwner: DummyOwner?

        do {
            let owner = DummyOwner()
            weakOwner = owner
            state.setActionError("Save failed") { [weak owner] in
                _ = owner
            }
        }

        XCTAssertNil(weakOwner, "BannerErrorState retry closure must not strongly retain owner")
    }

    // MARK: - Settings ViewModels

    func testServerScreenSaveHostRetryAsyncAwaitsCompletion() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let root = FileManager.default.temporaryDirectory
            .appending(path: "omlx-banner-retry-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let invalidBase = root.appending(path: "not-a-directory", directoryHint: .notDirectory)
        try Data("not a directory".utf8).write(to: invalidBase)

        func config(basePath: String) -> AppConfig {
            let models = root.appending(path: "models", directoryHint: .isDirectory)
            return AppConfig(
                bindAddress: "127.0.0.1",
                port: 8000,
                apiKey: nil,
                basePath: basePath,
                modelDir: models.path,
                modelDirs: [models.path],
                hfEndpoint: ""
            )
        }

        let services = AppServices(config: config(basePath: invalidBase.path), server: nil)
        let vm = ServerScreenVM()
        await vm.load(client: client)
        XCTAssertNil(vm.bannerError.displayedError)

        vm.host = "0.0.0.0"
        await vm.performSaveHost(services: services)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        XCTAssertEqual(vm.appliedBindAddress, "127.0.0.1")
        XCTAssertEqual(stub.globalSettingsPostCount, 1)

        // Retry must await both the settings commit and the endpoint apply.
        services.config = config(basePath: root.path)
        stub.setGlobalSettingsPostDelay(0.3)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.globalSettingsPostCount, 2)
        XCTAssertEqual(vm.appliedBindAddress, "0.0.0.0")
        XCTAssertNil(vm.bannerError.displayedError)
        XCTAssertFalse(vm.bannerError.isRetrying)
    }

    func testPerformanceSaveFailurePreservesDraftAndRetries() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = PerformanceScreenVM()
        await vm.load(client: client)
        XCTAssertNil(vm.bannerError.displayedError)

        vm.idleTimeoutText = "900"
        stub.setGlobalSettingsPostStatus(503, detail: "Engine busy")

        await vm.save(client: client)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        XCTAssertEqual(vm.idleTimeoutText, "900", "Failed save must preserve user draft")
        XCTAssertEqual(stub.globalSettingsPostCount, 1)

        // Retry repeats the failed save without overwriting drafts.
        stub.setGlobalSettingsPostStatus(200)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.globalSettingsPostCount, 2)
        XCTAssertNil(vm.bannerError.displayedError)
        XCTAssertEqual(vm.idleTimeoutText, "900")
    }

    func testPerformanceValidationErrorHidesRetry() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = PerformanceScreenVM()
        await vm.load(client: client)

        vm.idleTimeoutText = "10"
        await vm.save(client: client)

        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertFalse(vm.bannerError.canRetry)
        XCTAssertEqual(stub.globalSettingsPostCount, 0)
    }

    func testNetworkSaveFailurePreservesDraftsAndRetries() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = NetworkScreenVM()
        await vm.load(client: client)
        XCTAssertNil(vm.bannerError.displayedError)

        vm.httpProxy = "http://proxy.internal:8080"
        stub.setGlobalSettingsPostStatus(503, detail: "Upstream timeout")

        await vm.save(client: client)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        XCTAssertEqual(vm.httpProxy, "http://proxy.internal:8080")
        XCTAssertEqual(stub.globalSettingsPostCount, 1)

        stub.setGlobalSettingsPostStatus(200)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.globalSettingsPostCount, 2)
        XCTAssertNil(vm.bannerError.displayedError)
        XCTAssertEqual(vm.httpProxy, "http://proxy.internal:8080")
    }

    func testIntegrationsValidationHidesRetryAndTransientSaveRetries() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = IntegrationsScreenVM()
        await vm.load(client: client)

        // Validation error hides Retry.
        vm.markitdownMaxFileSizeText = "not-a-number"
        await vm.save(.markitdownMaxFileSize, client: client)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertFalse(vm.bannerError.canRetry)
        XCTAssertEqual(stub.globalSettingsPostCount, 0)

        // Transient save failure preserves draft and enables Retry.
        vm.markitdownMaxFileSizeText = "64"
        stub.setGlobalSettingsPostStatus(503, detail: "Temporary failure")
        await vm.save(.markitdownMaxFileSize, client: client)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        XCTAssertEqual(vm.markitdownMaxFileSizeText, "64")
        XCTAssertEqual(stub.globalSettingsPostCount, 1)

        stub.setGlobalSettingsPostStatus(200)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.globalSettingsPostCount, 2)
        XCTAssertNil(vm.bannerError.displayedError)
        XCTAssertEqual(vm.markitdownMaxFileSizeText, "64")
    }

    func testSecurityMutationFailureRetriesAction() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = SecurityScreenVM()
        await vm.load(client: client)
        XCTAssertFalse(vm.skipApiKeyVerification)

        stub.setGlobalSettingsPostStatus(503, detail: "Server restarting")
        await vm.setSkipApiKeyVerification(true, client: client)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        XCTAssertEqual(stub.globalSettingsPostCount, 1)

        stub.setGlobalSettingsPostStatus(200)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.globalSettingsPostCount, 2)
        XCTAssertTrue(vm.skipApiKeyVerification)
        XCTAssertNil(vm.bannerError.displayedError)
    }

    func testModelSettingsValidationHidesRetryAndTransientSavePreservesDraft() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = ModelSettingsScreenVM()
        vm.modelID = "qwen-7b"

        // Validation error hides Retry.
        vm.temperature = "9.9"
        await vm.saveWorkingToModel(client: client)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertFalse(vm.bannerError.canRetry)
        XCTAssertEqual(stub.modelSettingsPutCount, 0)

        // Transient 503 save failure preserves draft and retries cleanly.
        vm.temperature = "0.7"
        stub.setModelSettingsPutStatus(503, detail: "Model busy")
        await vm.saveWorkingToModel(client: client)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        XCTAssertEqual(vm.temperature, "0.7")
        XCTAssertEqual(stub.modelSettingsPutCount, 1)

        stub.setModelSettingsPutStatus(200)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.modelSettingsPutCount, 2)
        XCTAssertNil(vm.bannerError.displayedError)
        XCTAssertEqual(vm.temperature, "0.7")
    }

    // MARK: - Polling ViewModels

    func testStatusClearActionsSurviveTicksAndRetry() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = StatusScreenVM()
        await vm.start(client: client)
        vm.stop()

        // 1. clearStats()
        stub.setClearStatsStatus(500, detail: "Stats clear failed")
        await vm.clearStats()
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        XCTAssertEqual(stub.clearStatsCount, 1)

        // Multiple successful 5-second ticks must NOT wipe the action error.
        await vm.tick()
        await vm.tick()
        XCTAssertNil(vm.bannerError.pollError)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)

        stub.setClearStatsStatus(200)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.clearStatsCount, 2)
        XCTAssertNil(vm.bannerError.displayedError)

        // 2. clearSsdCache()
        stub.setClearSsdCacheStatus(500, detail: "SSD cache clear failed")
        await vm.clearSsdCache()
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        await vm.tick()
        XCTAssertNotNil(vm.bannerError.actionError)

        stub.setClearSsdCacheStatus(200)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.clearSsdCacheCount, 2)
        XCTAssertNil(vm.bannerError.displayedError)

        // 3. clearHotCache()
        stub.setClearHotCacheStatus(500, detail: "Hot cache clear failed")
        await vm.clearHotCache()
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)
        await vm.tick()
        XCTAssertNotNil(vm.bannerError.actionError)

        stub.setClearHotCacheStatus(200)
        await vm.bannerError.retryAsync()
        XCTAssertEqual(stub.clearHotCacheCount, 2)
        XCTAssertNil(vm.bannerError.displayedError)
    }

    func testLogsExportDiagnosticsFailureSurvivesTicksAndRetries() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = LogsScreenVM()
        var exportAttempts = 0
        vm.diagnosticsExporter = { _, _, _, _ in
            exportAttempts += 1
            if exportAttempts == 1 {
                throw OMLXClientError.http(status: 500, body: "Export failed")
            }
            return true
        }

        await vm.start(client: client, serverState: .running(pid: 42))
        vm.stop()

        await vm.exportDiagnostics()
        XCTAssertEqual(exportAttempts, 1)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)

        // Subsequent successful 5-second log ticks must NOT wipe the export error.
        await vm.tick()
        await vm.tick()
        XCTAssertNil(vm.bannerError.pollError)
        XCTAssertNotNil(vm.bannerError.actionError)
        XCTAssertTrue(vm.bannerError.canRetry)

        // Retry re-runs exportDiagnostics() and clears the banner on success.
        await vm.bannerError.retryAsync()
        XCTAssertEqual(exportAttempts, 2)
        XCTAssertNil(vm.bannerError.displayedError)
    }

    func testModelsFavoriteAndRemoveErrorsPersistAcrossRefreshesAndReconcile() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        stub.setModelsJSON(#"""
        {"models":[
          {"id":"qwen-7b","loaded":false,"is_loading":false,"estimated_size":1000,"settings":{"is_favorite":false}}
        ]}
        """#)
        stub.setModelSettingsPutStatus(500, detail: "Favorite failed")

        let vm = ModelsScreenVM()
        await vm.refresh(client: client)
        await vm.performSetFavorite(id: "qwen-7b", favorite: true, client: client)

        XCTAssertNil(vm.pollError)
        XCTAssertEqual(vm.actionError(for: "qwen-7b")?.action, .setFavorite(true))

        // 2-second poll refreshes must preserve the favorite error until reconciled.
        await vm.refresh(client: client)
        await vm.refresh(client: client)
        XCTAssertNil(vm.pollError)
        XCTAssertEqual(vm.actionError(for: "qwen-7b")?.action, .setFavorite(true))

        // Server reports matching favorite state -> refresh reconciles and clears error.
        stub.setModelsJSON(#"""
        {"models":[
          {"id":"qwen-7b","loaded":false,"is_loading":false,"estimated_size":1000,"settings":{"is_favorite":true}}
        ]}
        """#)
        await vm.refresh(client: client)
        XCTAssertNil(vm.actionError(for: "qwen-7b"))

        // Remove failure routes into actionErrors and survives polls while model exists.
        stub.setDeleteModelStatus(500, detail: "Remove failed")
        await vm.performRemove(id: "qwen-7b", client: client)
        XCTAssertNil(vm.pollError)
        XCTAssertEqual(vm.actionError(for: "qwen-7b")?.action, .remove)

        await vm.refresh(client: client)
        XCTAssertEqual(vm.actionError(for: "qwen-7b")?.action, .remove)

        // Model disappears from list -> refresh reconciles and clears remove error.
        stub.setModelsJSON(#"{"models":[]}"#)
        await vm.refresh(client: client)
        XCTAssertNil(vm.actionError(for: "qwen-7b"))
    }
}

// MARK: - URLProtocol Stub

private final class BannerErrorStubServer: @unchecked Sendable {
    private let lock = NSLock()

    private var globalSettingsPostStatus = 200
    private var globalSettingsPostDetail = ""
    private var globalSettingsPostDelay: TimeInterval = 0
    private var _globalSettingsPostCount = 0

    private var modelSettingsPutStatus = 200
    private var modelSettingsPutDetail = ""
    private var _modelSettingsPutCount = 0

    private var clearStatsStatus = 200
    private var clearStatsDetail = ""
    private var _clearStatsCount = 0

    private var clearSsdCacheStatus = 200
    private var clearSsdCacheDetail = ""
    private var _clearSsdCacheCount = 0

    private var clearHotCacheStatus = 200
    private var clearHotCacheDetail = ""
    private var _clearHotCacheCount = 0

    private var deleteModelStatus = 200
    private var deleteModelDetail = ""

    private var modelsJSON = #"{"models":[]}"#
    private var skipApiKeyVerification = false

    var globalSettingsPostCount: Int { lock.withLock { _globalSettingsPostCount } }
    var modelSettingsPutCount: Int { lock.withLock { _modelSettingsPutCount } }
    var clearStatsCount: Int { lock.withLock { _clearStatsCount } }
    var clearSsdCacheCount: Int { lock.withLock { _clearSsdCacheCount } }
    var clearHotCacheCount: Int { lock.withLock { _clearHotCacheCount } }

    func reset() {
        lock.withLock {
            globalSettingsPostStatus = 200
            globalSettingsPostDetail = ""
            globalSettingsPostDelay = 0
            _globalSettingsPostCount = 0
            modelSettingsPutStatus = 200
            modelSettingsPutDetail = ""
            _modelSettingsPutCount = 0
            clearStatsStatus = 200
            clearStatsDetail = ""
            _clearStatsCount = 0
            clearSsdCacheStatus = 200
            clearSsdCacheDetail = ""
            _clearSsdCacheCount = 0
            clearHotCacheStatus = 200
            clearHotCacheDetail = ""
            _clearHotCacheCount = 0
            deleteModelStatus = 200
            deleteModelDetail = ""
            modelsJSON = #"{"models":[]}"#
            skipApiKeyVerification = false
        }
    }

    func setGlobalSettingsPostStatus(_ status: Int, detail: String = "") {
        lock.withLock {
            globalSettingsPostStatus = status
            globalSettingsPostDetail = detail
        }
    }

    func setGlobalSettingsPostDelay(_ delay: TimeInterval) {
        lock.withLock {
            globalSettingsPostDelay = delay
        }
    }

    func setModelSettingsPutStatus(_ status: Int, detail: String = "") {
        lock.withLock {
            modelSettingsPutStatus = status
            modelSettingsPutDetail = detail
        }
    }

    func setClearStatsStatus(_ status: Int, detail: String = "") {
        lock.withLock {
            clearStatsStatus = status
            clearStatsDetail = detail
        }
    }

    func setClearSsdCacheStatus(_ status: Int, detail: String = "") {
        lock.withLock {
            clearSsdCacheStatus = status
            clearSsdCacheDetail = detail
        }
    }

    func setClearHotCacheStatus(_ status: Int, detail: String = "") {
        lock.withLock {
            clearHotCacheStatus = status
            clearHotCacheDetail = detail
        }
    }

    func setDeleteModelStatus(_ status: Int, detail: String = "") {
        lock.withLock {
            deleteModelStatus = status
            deleteModelDetail = detail
        }
    }

    func setModelsJSON(_ json: String) {
        lock.withLock { modelsJSON = json }
    }

    func response(for request: URLRequest) -> (Int, Data) {
        lock.withLock {
            let method = request.httpMethod ?? "GET"
            let path = request.url?.path ?? ""

            switch (method, path) {
            case ("GET", "/admin/api/global-settings"):
                let body: [String: Any] = [
                    "server": [
                        "host": "127.0.0.1",
                        "port": 8000,
                        "log_level": "INFO",
                        "server_aliases": [String](),
                    ],
                    "auth": [
                        "api_key_set": true,
                        "skip_api_key_verification": skipApiKeyVerification,
                        "allow_unauthenticated_inference": false,
                        "sub_keys": [[String: Any]](),
                    ],
                    "performance": [
                        "max_concurrent_requests": 4,
                        "embedding_batch_size": 32,
                    ],
                    "network": [
                        "http_proxy": "",
                        "https_proxy": "",
                        "no_proxy": "",
                        "ca_bundle": "",
                    ],
                ]
                return (200, (try? JSONSerialization.data(withJSONObject: body)) ?? Data("{}".utf8))

            case ("POST", "/admin/api/global-settings"):
                _globalSettingsPostCount += 1
                if globalSettingsPostDelay > 0 {
                    Thread.sleep(forTimeInterval: globalSettingsPostDelay)
                }
                if globalSettingsPostStatus != 200 {
                    let detail = globalSettingsPostDetail.isEmpty ? "Error" : globalSettingsPostDetail
                    return (globalSettingsPostStatus, Data(#"{"detail":"\#(detail)"}"#.utf8))
                }
                if let bodyData = readBody(request),
                   let patch = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any],
                   let skip = patch["skip_api_key_verification"] as? Bool {
                    skipApiKeyVerification = skip
                }
                return (200, Data(#"{"success":true}"#.utf8))

            case ("GET", "/admin/api/stats"):
                let statsJSON = #"""
                {
                  "total_tokens_served": 100,
                  "total_cached_tokens": 50,
                  "cache_efficiency": 0.5,
                  "total_prompt_tokens": 60,
                  "total_completion_tokens": 40,
                  "total_requests": 2,
                  "avg_prefill_tps": 100.0,
                  "avg_generation_tps": 40.0,
                  "uptime_seconds": 120.0,
                  "host": "127.0.0.1",
                  "port": 8000
                }
                """#
                return (200, Data(statsJSON.utf8))

            case ("POST", "/admin/api/stats/clear"):
                _clearStatsCount += 1
                if clearStatsStatus != 200 {
                    return (clearStatsStatus, Data(#"{"detail":"\#(clearStatsDetail)"}"#.utf8))
                }
                return (200, Data(#"{"status":"ok"}"#.utf8))

            case ("POST", "/admin/api/ssd-cache/clear"):
                _clearSsdCacheCount += 1
                if clearSsdCacheStatus != 200 {
                    return (clearSsdCacheStatus, Data(#"{"detail":"\#(clearSsdCacheDetail)"}"#.utf8))
                }
                return (200, Data(#"{"status":"ok","total_deleted":0}"#.utf8))

            case ("POST", "/admin/api/hot-cache/clear"):
                _clearHotCacheCount += 1
                if clearHotCacheStatus != 200 {
                    return (clearHotCacheStatus, Data(#"{"detail":"\#(clearHotCacheDetail)"}"#.utf8))
                }
                return (200, Data(#"{"status":"ok","total_cleared":0}"#.utf8))

            case ("GET", "/admin/api/logs"):
                let logsJSON = #"""
                {
                  "logs": "2026-01-01 00:00:00 INFO Server ready\n",
                  "total_lines": 1,
                  "log_file": "server.log",
                  "available_files": ["server.log"]
                }
                """#
                return (200, Data(logsJSON.utf8))

            case ("GET", "/admin/api/models"):
                return (200, Data(modelsJSON.utf8))

            case ("GET", "/admin/api/mcp/status"):
                return (200, Data(#"{"enabled":false,"servers":[]}"#.utf8))

            default:
                if method == "PUT", path.hasPrefix("/admin/api/models/"), path.hasSuffix("/settings") {
                    _modelSettingsPutCount += 1
                    if modelSettingsPutStatus != 200 {
                        return (modelSettingsPutStatus, Data(#"{"detail":"\#(modelSettingsPutDetail)"}"#.utf8))
                    }
                    return (200, Data(#"{"status":"ok"}"#.utf8))
                }
                if method == "DELETE", path.hasPrefix("/admin/api/hf/models/") {
                    if deleteModelStatus != 200 {
                        return (deleteModelStatus, Data(#"{"detail":"\#(deleteModelDetail)"}"#.utf8))
                    }
                    return (200, Data(#"{"status":"ok"}"#.utf8))
                }
                return (404, Data(#"{"detail":"Not found"}"#.utf8))
            }
        }
    }

    private func readBody(_ request: URLRequest) -> Data? {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return nil }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 1024)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count <= 0 { break }
            data.append(contentsOf: buffer.prefix(count))
        }
        return data
    }
}

private final class BannerErrorStubURLProtocol: URLProtocol, @unchecked Sendable {
    static let server = BannerErrorStubServer()

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "127.0.0.1" && request.url?.port == 18191
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let (status, data) = Self.server.response(for: request)
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: status,
            httpVersion: nil,
            headerFields: nil
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
