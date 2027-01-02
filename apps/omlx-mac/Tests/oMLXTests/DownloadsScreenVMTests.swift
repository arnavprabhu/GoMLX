import Observation
import XCTest
@testable import oMLX

@MainActor
final class DownloadsScreenVMTests: XCTestCase {

    override func tearDown() {
        DownloadsMockURLProtocol.server.reset()
        super.tearDown()
    }

    private func makeClient() -> (OMLXClient, URLSession) {
        DownloadsMockURLProtocol.server.reset()
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [DownloadsMockURLProtocol.self]
        cfg.httpMaximumConnectionsPerHost = 8
        let session = URLSession(configuration: cfg)
        return (OMLXClient(host: "127.0.0.1", port: 18164, session: session), session)
    }

    private func makeTask(
        id: String = "task-1",
        repoId: String = "mlx-community/Llama-3.2-3B-Instruct-4bit",
        status: String,
        progress: Double = 0,
        downloadedSize: Int64 = 0,
        totalSize: Int64 = 1000,
        error: String = ""
    ) -> HFTaskDTO {
        HFTaskDTO(
            taskId: id,
            repoId: repoId,
            status: status,
            progress: progress,
            totalSize: totalSize,
            downloadedSize: downloadedSize,
            speedBps: status == "downloading" ? 1_048_576 : nil,
            etaSeconds: status == "downloading" ? 30 : nil,
            error: error,
            createdAt: 1.0,
            startedAt: 1.0,
            completedAt: status == "completed" ? 2.0 : 0.0,
            retryCount: 0,
            files: nil,
            ggufFiles: nil
        )
    }

    private func waitUntil(
        timeout: Duration = .seconds(2),
        condition: @escaping @MainActor () -> Bool
    ) async -> Bool {
        let clock = ContinuousClock()
        let deadline = clock.now + timeout
        while clock.now < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    // MARK: - Polling Predicate vs Display Grouping

    func testRequiresPollingPreservesIsActiveSemantics() {
        let pending = makeTask(status: "pending")
        let downloading = makeTask(status: "downloading")
        let paused = makeTask(status: "paused")
        let completed = makeTask(status: "completed")
        let failed = makeTask(status: "failed")
        let cancelled = makeTask(status: "cancelled")

        XCTAssertTrue(pending.isActive)
        XCTAssertTrue(pending.requiresPolling)

        XCTAssertTrue(downloading.isActive)
        XCTAssertTrue(downloading.requiresPolling)

        // Paused remains in ActiveDownloadsSection, but does not trigger polling.
        XCTAssertTrue(paused.isActive)
        XCTAssertFalse(paused.requiresPolling)

        XCTAssertFalse(completed.isActive)
        XCTAssertFalse(completed.requiresPolling)

        XCTAssertFalse(failed.isActive)
        XCTAssertFalse(failed.requiresPolling)

        XCTAssertFalse(cancelled.isActive)
        XCTAssertFalse(cancelled.requiresPolling)
    }

    // MARK: - Idle Polling Stops Automatically

    func testIdleStartWithEmptyPausedOrTerminalTasksPollsOnceThenStops() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let paused = makeTask(id: "t-paused", status: "paused", progress: 40, downloadedSize: 400)
        let completed = makeTask(id: "t-done", status: "completed", progress: 100, downloadedSize: 1000)
        DownloadsMockURLProtocol.server.setHFTasks([paused, completed])

        let vm = DownloadsScreenVM(pollInterval: .milliseconds(25))
        defer { vm.stop() }

        await vm.start(client: client)

        XCTAssertEqual(vm.activeTasks, [paused])
        XCTAssertEqual(vm.terminalTasks, [completed])
        XCTAssertFalse(vm.isPolling)
        XCTAssertEqual(DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks"), 1)

        // Wait several poll intervals to confirm zero idle background requests.
        try await Task.sleep(for: .milliseconds(150))
        XCTAssertFalse(vm.isPolling)
        XCTAssertEqual(DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks"), 1)
    }

    // MARK: - Active Polling Lifecycle & Mutations

    func testStartDownloadActivatesPollingAndStopsWhenTasksReachPausedOrTerminal() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        DownloadsMockURLProtocol.server.setHFTasks([])

        let vm = DownloadsScreenVM(pollInterval: .milliseconds(25))
        defer { vm.stop() }

        await vm.start(client: client)
        XCTAssertFalse(vm.isPolling)
        XCTAssertEqual(DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks"), 1)

        // Starting a download makes the server return a downloading task; polling activates.
        let downloading = makeTask(id: "t-1", status: "downloading", progress: 25, downloadedSize: 250)
        DownloadsMockURLProtocol.server.setOnMutation { _, path in
            if path == "/admin/api/hf/download" {
                DownloadsMockURLProtocol.server.setHFTasks([downloading])
            }
        }

        vm.startDownload(repo: "mlx-community/Llama-3.2-3B-Instruct-4bit", client: client)

        let startedPolling = await waitUntil {
            vm.isPolling && DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks") >= 3
        }
        XCTAssertTrue(startedPolling, "Expected active download to trigger immediate refresh and repeated polling")
        XCTAssertEqual(vm.activeTasks, [downloading])

        // Transition task to completed; polling should stop automatically after the next tick.
        let completed = makeTask(id: "t-1", status: "completed", progress: 100, downloadedSize: 1000)
        DownloadsMockURLProtocol.server.setHFTasks([completed])

        let stoppedPolling = await waitUntil {
            !vm.isPolling && vm.terminalTasks == [completed]
        }
        XCTAssertTrue(stoppedPolling, "Expected polling to stop automatically once task completes")

        let countAfterStop = DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks")
        try await Task.sleep(for: .milliseconds(120))
        XCTAssertEqual(
            DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks"),
            countAfterStop,
            "Expected zero further polls after task reached terminal state"
        )
    }

    func testPauseResumeAndRetryMutationsControlPolling() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let downloading = makeTask(id: "t-1", status: "downloading", progress: 50, downloadedSize: 500)
        let paused = makeTask(id: "t-1", status: "paused", progress: 50, downloadedSize: 500)
        let failed = makeTask(id: "t-1", status: "failed", error: "network error")
        let pending = makeTask(id: "t-1", status: "pending")

        DownloadsMockURLProtocol.server.setHFTasks([downloading])
        DownloadsMockURLProtocol.server.setOnMutation { _, path in
            switch path {
            case "/admin/api/hf/pause/t-1":
                DownloadsMockURLProtocol.server.setHFTasks([paused])
            case "/admin/api/hf/resume/t-1":
                DownloadsMockURLProtocol.server.setHFTasks([downloading])
            case "/admin/api/hf/cancel/t-1":
                DownloadsMockURLProtocol.server.setHFTasks([failed])
            case "/admin/api/hf/retry/t-1":
                DownloadsMockURLProtocol.server.setHFTasks([pending])
            case "/admin/api/hf/task/t-1":
                DownloadsMockURLProtocol.server.setHFTasks([])
            default:
                break
            }
        }

        let vm = DownloadsScreenVM(pollInterval: .milliseconds(25))
        defer { vm.stop() }

        await vm.start(client: client)
        XCTAssertTrue(vm.isPolling)

        // Pause -> stops polling while keeping task in activeTasks.
        vm.pause(taskId: "t-1", client: client)
        let didPause = await waitUntil { !vm.isPolling && vm.activeTasks == [paused] }
        XCTAssertTrue(didPause)

        // Resume -> restarts polling.
        vm.resume(taskId: "t-1", client: client)
        let didResume = await waitUntil { vm.isPolling && vm.activeTasks == [downloading] }
        XCTAssertTrue(didResume)

        // Cancel -> stops polling.
        vm.cancel(taskId: "t-1", client: client)
        let didCancel = await waitUntil { !vm.isPolling && vm.terminalTasks == [failed] }
        XCTAssertTrue(didCancel)

        // Retry -> pending task restarts polling.
        vm.retry(taskId: "t-1", client: client)
        let didRetry = await waitUntil { vm.isPolling && vm.activeTasks == [pending] }
        XCTAssertTrue(didRetry)

        // Remove -> empties list and stops polling.
        vm.remove(taskId: "t-1", client: client)
        let didRemove = await waitUntil { !vm.isPolling && vm.tasks.isEmpty }
        XCTAssertTrue(didRemove)
    }

    // MARK: - Equality-Guarded Observable Updates

    func testRefreshTasksSkipsRedundantObservableAssignments() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let initial = [makeTask(id: "t-1", status: "completed", progress: 100, downloadedSize: 1000)]
        DownloadsMockURLProtocol.server.setHFTasks(initial)

        let vm = DownloadsScreenVM(pollInterval: .milliseconds(50))
        defer { vm.stop() }

        await vm.start(client: client)
        XCTAssertEqual(vm.tasks, initial)
        XCTAssertNil(vm.pollError)

        // Identical snapshot must not invalidate @Observable observers.
        let invalidatedOnIdenticalSnapshot = AtomicFlag()
        withObservationTracking {
            _ = vm.activeTasks
            _ = vm.terminalTasks
            _ = vm.displayedError
        } onChange: {
            invalidatedOnIdenticalSnapshot.set()
        }

        await vm.refreshTasks()
        XCTAssertFalse(
            invalidatedOnIdenticalSnapshot.isSet,
            "Identical task snapshot should not trigger @Observable invalidation"
        )

        // Different snapshot must invalidate observers.
        let updated = [makeTask(id: "t-1", status: "completed", progress: 100, downloadedSize: 1000),
                       makeTask(id: "t-2", status: "paused", progress: 10, downloadedSize: 100)]
        DownloadsMockURLProtocol.server.setHFTasks(updated)

        let invalidatedOnChangedSnapshot = AtomicFlag()
        withObservationTracking {
            _ = vm.activeTasks
            _ = vm.terminalTasks
        } onChange: {
            invalidatedOnChangedSnapshot.set()
        }

        await vm.refreshTasks()
        XCTAssertTrue(
            invalidatedOnChangedSnapshot.isSet,
            "Changed task snapshot should trigger @Observable invalidation"
        )
        XCTAssertEqual(vm.tasks, updated)

        // Repeated identical poll error must not invalidate observers.
        DownloadsMockURLProtocol.server.setHFTasksStatus(500)
        await vm.refreshTasks()
        XCTAssertNotNil(vm.pollError)

        let invalidatedOnIdenticalError = AtomicFlag()
        withObservationTracking {
            _ = vm.displayedError
        } onChange: {
            invalidatedOnIdenticalError.set()
        }

        await vm.refreshTasks()
        XCTAssertFalse(
            invalidatedOnIdenticalError.isSet,
            "Identical pollError should not trigger @Observable invalidation"
        )
    }

    // MARK: - Tab Switching & Foreground Refresh

    func testTabSwitchRefreshesOnceAndStopsPollingWhenSwitchingToIdleSource() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let hfActive = makeTask(id: "hf-1", status: "downloading", progress: 20, downloadedSize: 200)
        DownloadsMockURLProtocol.server.setHFTasks([hfActive])
        DownloadsMockURLProtocol.server.setMSTasks([])

        let vm = DownloadsScreenVM(pollInterval: .milliseconds(25))
        defer { vm.stop() }

        await vm.start(client: client)
        XCTAssertTrue(vm.isPolling)

        // Switch to idle ModelScope tab -> polling stops and /ms/tasks is fetched once.
        vm.source = .ms
        let switchedToMS = await waitUntil {
            !vm.isPolling && DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/ms/tasks") == 1
        }
        XCTAssertTrue(switchedToMS)

        try await Task.sleep(for: .milliseconds(120))
        XCTAssertFalse(vm.isPolling)
        XCTAssertEqual(DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/ms/tasks"), 1)
    }

    func testForegroundActivationRefreshesOnceAndStartsPollingForExternalDownload() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        DownloadsMockURLProtocol.server.setHFTasks([])

        let vm = DownloadsScreenVM(pollInterval: .milliseconds(25))
        defer { vm.stop() }

        await vm.start(client: client)
        XCTAssertFalse(vm.isPolling)
        XCTAssertEqual(DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks"), 1)

        // Simulate a download started in the Web UI while the macOS app was in the background.
        let external = makeTask(id: "web-1", status: "downloading", progress: 15, downloadedSize: 150)
        DownloadsMockURLProtocol.server.setHFTasks([external])

        vm.handleAppDidBecomeActive()
        let resumedPolling = await waitUntil {
            vm.isPolling && vm.activeTasks == [external]
        }
        XCTAssertTrue(resumedPolling)

        // After stop(), foreground notifications must not restart polling or fetch.
        vm.stop()
        let countAtStop = DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks")
        vm.handleAppDidBecomeActive()
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertFalse(vm.isPolling)
        XCTAssertEqual(DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks"), countAtStop)
    }

    func testRetryFailedPollRefreshesOnceAndClearsError() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        DownloadsMockURLProtocol.server.setHFTasksStatus(500)

        let vm = DownloadsScreenVM(pollInterval: .milliseconds(25))
        defer { vm.stop() }

        await vm.start(client: client)
        XCTAssertNotNil(vm.pollError)
        XCTAssertFalse(vm.isPolling)
        XCTAssertEqual(DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks"), 1)

        // Recover server and retry failed poll.
        DownloadsMockURLProtocol.server.setHFTasksStatus(200)
        DownloadsMockURLProtocol.server.setHFTasks([])

        vm.retryLastError(client: client)
        let recovered = await waitUntil {
            vm.pollError == nil && DownloadsMockURLProtocol.server.requestCount(for: "/admin/api/hf/tasks") == 2
        }
        XCTAssertTrue(recovered)
        XCTAssertFalse(vm.isPolling)
    }
}

// MARK: - Helpers & Mock Server

private final class AtomicFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false

    func set() {
        lock.withLock { value = true }
    }

    var isSet: Bool {
        lock.withLock { value }
    }
}

private final class DownloadsMockServer: @unchecked Sendable {
    private let lock = NSLock()
    private var hfTasks: [HFTaskDTO] = []
    private var msTasks: [HFTaskDTO] = []
    private var hfTasksStatus: Int = 200
    private var requestCounts: [String: Int] = [:]
    private var onMutation: (@Sendable (String, String) -> Void)?

    func reset() {
        lock.withLock {
            hfTasks = []
            msTasks = []
            hfTasksStatus = 200
            requestCounts = [:]
            onMutation = nil
        }
    }

    func setOnMutation(_ handler: (@Sendable (String, String) -> Void)?) {
        lock.withLock { onMutation = handler }
    }

    func setHFTasks(_ tasks: [HFTaskDTO]) {
        lock.withLock { hfTasks = tasks }
    }

    func setMSTasks(_ tasks: [HFTaskDTO]) {
        lock.withLock { msTasks = tasks }
    }

    func setHFTasksStatus(_ status: Int) {
        lock.withLock { hfTasksStatus = status }
    }

    func requestCount(for path: String) -> Int {
        lock.withLock { requestCounts[path, default: 0] }
    }

    func handle(request: URLRequest) -> (Int, Data) {
        let method = request.httpMethod ?? "GET"
        let path = request.url?.path ?? ""

        let mutationHook: (@Sendable (String, String) -> Void)? = lock.withLock {
            requestCounts[path, default: 0] += 1
            return onMutation
        }

        if method == "POST" || method == "DELETE" {
            mutationHook?(method, path)
        }

        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase

        switch (method, path) {
        case ("GET", "/admin/api/hf/tasks"):
            let (status, tasks) = lock.withLock { (hfTasksStatus, hfTasks) }
            if status != 200 {
                return (status, Data(#"{"detail": "server error"}"#.utf8))
            }
            let data = (try? encoder.encode(HFTaskListResponse(tasks: tasks))) ?? Data(#"{"tasks": []}"#.utf8)
            return (200, data)

        case ("GET", "/admin/api/ms/tasks"):
            let tasks = lock.withLock { msTasks }
            let data = (try? encoder.encode(HFTaskListResponse(tasks: tasks))) ?? Data(#"{"tasks": []}"#.utf8)
            return (200, data)

        case ("GET", "/admin/api/ms/status"):
            return (200, Data(#"{"available": true}"#.utf8))

        case ("GET", "/admin/api/hf/recommended"), ("GET", "/admin/api/ms/recommended"):
            return (200, Data(#"{"trending": [], "popular": []}"#.utf8))

        case ("POST", "/admin/api/hf/download"),
             ("POST", "/admin/api/ms/download"):
            return (200, Data(#"{"success": true, "task": null}"#.utf8))

        case ("POST", _) where path.hasPrefix("/admin/api/hf/resume/")
            || path.hasPrefix("/admin/api/hf/retry/")
            || path.hasPrefix("/admin/api/ms/resume/")
            || path.hasPrefix("/admin/api/ms/retry/"):
            return (200, Data(#"{"success": true, "task": null}"#.utf8))

        case ("POST", _) where path.hasPrefix("/admin/api/hf/pause/")
            || path.hasPrefix("/admin/api/hf/cancel/")
            || path.hasPrefix("/admin/api/ms/pause/")
            || path.hasPrefix("/admin/api/ms/cancel/"):
            return (200, Data(#"{"success": true}"#.utf8))

        case ("DELETE", _) where path.hasPrefix("/admin/api/hf/task/")
            || path.hasPrefix("/admin/api/ms/task/"):
            return (200, Data(#"{"success": true}"#.utf8))

        default:
            return (404, Data(#"{"detail": "not found"}"#.utf8))
        }
    }
}

private final class DownloadsMockURLProtocol: URLProtocol, @unchecked Sendable {
    static let server = DownloadsMockServer()

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "127.0.0.1" && request.url?.port == 18164
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }
        let (status, data) = Self.server.handle(request: request)
        let response = HTTPURLResponse(
            url: url,
            statusCode: status,
            httpVersion: nil,
            headerFields: ["Content-Type": "application/json"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
