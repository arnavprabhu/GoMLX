import XCTest
@testable import oMLX

@MainActor
final class ClusterScreenVMTests: XCTestCase {

    override func tearDown() {
        ClusterMockURLProtocol.server.reset()
        super.tearDown()
    }

    private func makeClient() -> (OMLXClient, URLSession) {
        ClusterMockURLProtocol.server.reset()
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [ClusterMockURLProtocol.self]
        cfg.httpMaximumConnectionsPerHost = 8
        let session = URLSession(configuration: cfg)
        return (OMLXClient(host: "127.0.0.1", port: 18163, session: session), session)
    }

    // MARK: - Deployment Actions Scope

    func testDeploymentActionsRefreshOnlyDeploymentsAndRuntime() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = ClusterScreenVM()
        await vm.load(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertEqual(vm.deployments.count, 1)

        let sshPaths: Set<String> = [
            "/admin/api/cluster/node-budgets",
            "/admin/api/cluster/models",
            "/admin/api/cluster/catalogue",
        ]

        // 1. loadDeployment
        ClusterMockURLProtocol.server.clearRecordedRequests()
        await vm.loadDeployment(id: "dep-1", client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertTrue(vm.busyDeploymentIDs.isEmpty)
        assertDeploymentActionRefresh(
            expectedMutation: ("POST", "/admin/api/cluster/deployments/dep-1/load"),
            sshPaths: sshPaths
        )

        // 2. unloadDeployment
        ClusterMockURLProtocol.server.clearRecordedRequests()
        await vm.unloadDeployment(id: "dep-1", client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertTrue(vm.busyDeploymentIDs.isEmpty)
        assertDeploymentActionRefresh(
            expectedMutation: ("POST", "/admin/api/cluster/deployments/dep-1/unload"),
            sshPaths: sshPaths
        )

        // 3. deactivateDeployment
        ClusterMockURLProtocol.server.clearRecordedRequests()
        await vm.deactivateDeployment(id: "dep-1", client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertTrue(vm.busyDeploymentIDs.isEmpty)
        assertDeploymentActionRefresh(
            expectedMutation: ("DELETE", "/admin/api/cluster/deployments/dep-1"),
            sshPaths: sshPaths
        )

        // 4. activatePreviewedPlan
        vm.showingAutoconfigure = true
        await vm.loadCatalogueIfNeeded(client: client)
        await vm.runAutoconfigure(client: client)
        XCTAssertNotNil(vm.autoconfigureResult?.activation)

        ClusterMockURLProtocol.server.clearRecordedRequests()
        await vm.activatePreviewedPlan(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertFalse(vm.isActivating)
        XCTAssertFalse(vm.showingAutoconfigure)
        assertDeploymentActionRefresh(
            expectedMutation: ("POST", "/admin/api/cluster/deployments"),
            sshPaths: sshPaths
        )

        // 5. applyReplan
        await vm.previewReplan(id: "dep-1", client: client)
        XCTAssertNotNil(vm.replanPreview?.plan?.placementSignature)

        ClusterMockURLProtocol.server.clearRecordedRequests()
        await vm.applyReplan(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertFalse(vm.isReplanning)
        XCTAssertTrue(vm.busyDeploymentIDs.isEmpty)
        assertDeploymentActionRefresh(
            expectedMutation: ("POST", "/admin/api/cluster/replan"),
            sshPaths: sshPaths
        )
    }

    private func assertDeploymentActionRefresh(
        expectedMutation: (String, String),
        sshPaths: Set<String>,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let records = ClusterMockURLProtocol.server.recordedRequests
        let paths = records.map(\.path)
        XCTAssertEqual(records.first?.method, expectedMutation.0, file: file, line: line)
        XCTAssertEqual(records.first?.path, expectedMutation.1, file: file, line: line)

        let postMutation = Array(records.dropFirst())
        let postMutationPaths = Set(postMutation.map { "\($0.method) \($0.path)" })
        XCTAssertEqual(
            postMutationPaths,
            [
                "GET /admin/api/cluster/deployments",
                "GET /admin/api/cluster/runtime",
            ],
            "Expected only GET /deployments and GET /runtime after \(expectedMutation.1), got \(paths)",
            file: file,
            line: line
        )
        for sshPath in sshPaths {
            XCTAssertFalse(
                paths.contains(sshPath),
                "Unexpected SSH-backed call to \(sshPath) during \(expectedMutation.1)",
                file: file,
                line: line
            )
        }
    }

    // MARK: - Parallel Budgets & Models Before Catalogue

    func testFullRefreshAndProbePeerRunBudgetsAndModelsConcurrentlyBeforeCatalogue() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        ClusterMockURLProtocol.server.setLatencies([
            "/admin/api/cluster/node-budgets": 0.15,
            "/admin/api/cluster/models": 0.15,
            "/admin/api/cluster/catalogue": 0.05,
        ])

        let vm = ClusterScreenVM()
        vm.showingAutoconfigure = true
        await vm.load(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertFalse(vm.needsCatalogueRefresh)
        XCTAssertEqual(vm.inventoryModels.count, 1)
        XCTAssertEqual(vm.catalogueModels.count, 1)

        try assertBudgetsAndModelsOverlappedBeforeCatalogue(context: "refreshClusterState")

        // Verify probePeer also runs node-budgets and models concurrently before catalogue.
        ClusterMockURLProtocol.server.clearRecordedRequests()
        vm.probeHostText = "user@mac-mini.local"
        await vm.probePeer(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertFalse(vm.needsCatalogueRefresh)

        try assertBudgetsAndModelsOverlappedBeforeCatalogue(context: "probePeer")
    }

    private func assertBudgetsAndModelsOverlappedBeforeCatalogue(
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let records = ClusterMockURLProtocol.server.recordedRequests
        let budgets = try XCTUnwrap(
            records.last(where: { $0.path == "/admin/api/cluster/node-budgets" }),
            "Missing /node-budgets in \(context)",
            file: file,
            line: line
        )
        let models = try XCTUnwrap(
            records.last(where: { $0.path == "/admin/api/cluster/models" }),
            "Missing /models in \(context)",
            file: file,
            line: line
        )
        let catalogue = try XCTUnwrap(
            records.last(where: { $0.path == "/admin/api/cluster/catalogue" }),
            "Missing /catalogue in \(context)",
            file: file,
            line: line
        )

        let overlapStart = max(budgets.startTime, models.startTime)
        let overlapEnd = min(budgets.endTime, models.endTime)
        XCTAssertLessThan(
            overlapStart,
            overlapEnd,
            "\(context): expected /node-budgets and /models to overlap concurrently "
                + "(budgets: \(budgets.startTime)...\(budgets.endTime), models: \(models.startTime)...\(models.endTime))",
            file: file,
            line: line
        )

        let waveEnd = max(budgets.endTime, models.endTime)
        XCTAssertGreaterThanOrEqual(
            catalogue.startTime,
            waveEnd - 0.005,
            "\(context): expected /catalogue (\(catalogue.startTime)) to start after both /node-budgets and /models finished (\(waveEnd))",
            file: file,
            line: line
        )
    }

    // MARK: - Deferred Catalogue Loading

    func testLoadDefersCatalogueUntilAutoconfigureOpens() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = ClusterScreenVM()
        XCTAssertFalse(vm.showingAutoconfigure)

        await vm.load(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertTrue(vm.needsCatalogueRefresh)
        XCTAssertTrue(vm.inventoryModels.isEmpty)
        XCTAssertTrue(vm.catalogueModels.isEmpty)

        let initialPaths = ClusterMockURLProtocol.server.recordedRequests.map(\.path)
        XCTAssertTrue(initialPaths.contains("/admin/api/cluster/node-budgets"))
        XCTAssertFalse(initialPaths.contains("/admin/api/cluster/models"))
        XCTAssertFalse(initialPaths.contains("/admin/api/cluster/catalogue"))

        // Opening Auto-Configure triggers the deferred fetch once.
        ClusterMockURLProtocol.server.clearRecordedRequests()
        vm.showingAutoconfigure = true
        await vm.loadCatalogueIfNeeded(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertFalse(vm.needsCatalogueRefresh)
        XCTAssertEqual(vm.inventoryModels.count, 1)
        XCTAssertEqual(vm.catalogueModels.count, 1)

        let deferredPaths = ClusterMockURLProtocol.server.recordedRequests.map(\.path)
        XCTAssertEqual(deferredPaths, ["/admin/api/cluster/models", "/admin/api/cluster/catalogue"])

        // Re-invoking loadCatalogueIfNeeded when already clean issues 0 requests.
        ClusterMockURLProtocol.server.clearRecordedRequests()
        await vm.loadCatalogueIfNeeded(client: client)
        XCTAssertTrue(ClusterMockURLProtocol.server.recordedRequests.isEmpty)

        // Changing executionProfile marks catalogue dirty again.
        vm.executionProfile = "interactive"
        XCTAssertTrue(vm.needsCatalogueRefresh)
        await vm.loadCatalogueIfNeeded(client: client)
        XCTAssertFalse(vm.needsCatalogueRefresh)
        XCTAssertEqual(
            ClusterMockURLProtocol.server.recordedRequests.map(\.path),
            ["/admin/api/cluster/models", "/admin/api/cluster/catalogue"]
        )
    }

    // MARK: - Runtime Poll Deduplication

    func testInitialLoadAndPollRuntimeIssueSingleRuntimeRequest() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = ClusterScreenVM()
        let loadTask = Task {
            await vm.load(client: client)
        }
        let pollTask = Task {
            await vm.pollRuntime(client: client)
        }

        await loadTask.value
        try await Task.sleep(for: .seconds(1))
        pollTask.cancel()
        await pollTask.value

        let runtimeRequests = ClusterMockURLProtocol.server.recordedRequests.filter {
            $0.path == "/admin/api/cluster/runtime"
        }
        XCTAssertEqual(
            runtimeRequests.count,
            1,
            "Expected exactly 1 /admin/api/cluster/runtime request during initial 1-second window"
        )
    }

    // MARK: - Critical-Path Timing Benchmark

    func testCriticalPathTimingBenchmark() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        // Baseline model latencies:
        // node-budgets: 700ms, models: 1100ms, catalogue: 2400ms, deployments: 20ms, runtime: 20ms.
        // Serial baseline: 20 + 700 + 1100 + 2400 = 4220ms (~4.23s).
        let latencies: [String: TimeInterval] = [
            "/admin/api/cluster/node-budgets": 0.70,
            "/admin/api/cluster/models": 1.10,
            "/admin/api/cluster/catalogue": 2.40,
            "/admin/api/cluster/deployments": 0.02,
            "/admin/api/cluster/runtime": 0.02,
        ]
        ClusterMockURLProtocol.server.setLatencies(latencies)

        let vm = ClusterScreenVM()
        await vm.load(client: client)
        XCTAssertNil(vm.lastError)

        // 1. Post-action refresh (loadDeployment -> refreshRuntimeAndDeployments):
        // Expected < 50ms (~20ms) vs ~4.23s serial baseline (>98% reduction).
        ClusterMockURLProtocol.server.clearRecordedRequests()
        let actionStart = CFAbsoluteTimeGetCurrent()
        await vm.loadDeployment(id: "dep-1", client: client)
        let actionDuration = CFAbsoluteTimeGetCurrent() - actionStart
        XCTAssertNil(vm.lastError)

        let serialBaseline = 0.02 + 0.70 + 1.10 + 2.40 // 4.22s
        let actionReduction = 1.0 - (actionDuration / serialBaseline)
        XCTAssertLessThan(
            actionDuration,
            0.08,
            "Post-action refresh took \(String(format: "%.3f", actionDuration))s; expected < 0.08s (~20ms)"
        )
        XCTAssertGreaterThan(
            actionReduction,
            0.98,
            "Expected >98% reduction vs 4.22s baseline, got \(String(format: "%.1f", actionReduction * 100))%"
        )

        // 2. Full Autoconfigure refresh (refreshClusterState with showingAutoconfigure == true):
        // Expected ~3.53s (20ms + max(700ms, 1100ms) + 2400ms = 3520ms) vs ~4.23s (~16% reduction).
        ClusterMockURLProtocol.server.clearRecordedRequests()
        vm.showingAutoconfigure = true
        let fullStart = CFAbsoluteTimeGetCurrent()
        await vm.refreshClusterState(client: client)
        let fullDuration = CFAbsoluteTimeGetCurrent() - fullStart
        XCTAssertNil(vm.lastError)

        let fullReduction = 1.0 - (fullDuration / serialBaseline)
        XCTAssertLessThan(
            fullDuration,
            3.85,
            "Full Autoconfigure refresh took \(String(format: "%.3f", fullDuration))s; expected ~3.53s (< 3.85s)"
        )
        XCTAssertGreaterThan(
            fullDuration,
            3.35,
            "Full Autoconfigure refresh finished too early (\(String(format: "%.3f", fullDuration))s); verify /models and /catalogue ran"
        )
        XCTAssertGreaterThan(
            fullReduction,
            0.08,
            "Expected parallel full refresh to beat serial 4.22s baseline, got \(String(format: "%.1f", fullReduction * 100))% reduction"
        )
    }
}

// MARK: - Thread-Safe Mock Cluster Server & URLProtocol

private struct RecordedClusterRequest: Sendable {
    let method: String
    let path: String
    let startTime: CFAbsoluteTime
    let endTime: CFAbsoluteTime
}

private final class ClusterMockServer: @unchecked Sendable {
    private let lock = NSLock()
    private let responseQueue = DispatchQueue(label: "com.omlx.tests.cluster.mock", attributes: .concurrent)
    private var latencies: [String: TimeInterval] = [:]
    private var records: [RecordedClusterRequest] = []

    var recordedRequests: [RecordedClusterRequest] {
        lock.withLock { records }
    }

    func reset() {
        lock.withLock {
            latencies = [:]
            records = []
        }
    }

    func clearRecordedRequests() {
        lock.withLock {
            records = []
        }
    }

    func setLatencies(_ map: [String: TimeInterval]) {
        lock.withLock {
            latencies = map
        }
    }

    func handle(
        request: URLRequest,
        isCancelled: @escaping @Sendable () -> Bool,
        completion: @escaping @Sendable (Int, Data) -> Void
    ) {
        let method = request.httpMethod ?? "GET"
        let path = request.url?.path ?? ""
        let startTime = CFAbsoluteTimeGetCurrent()
        let delay = lock.withLock { latencies[path] ?? 0 }
        let bodyData = Self.readBody(from: request)

        let finish: @Sendable () -> Void = { [self] in
            if isCancelled() { return }
            let (status, payload) = Self.responsePayload(method: method, path: path, bodyData: bodyData)
            let endTime = CFAbsoluteTimeGetCurrent()
            lock.withLock {
                records.append(
                    RecordedClusterRequest(
                        method: method,
                        path: path,
                        startTime: startTime,
                        endTime: endTime
                    )
                )
            }
            if isCancelled() { return }
            completion(status, payload)
        }

        if delay > 0 {
            responseQueue.asyncAfter(deadline: .now() + delay, execute: finish)
        } else {
            responseQueue.async(execute: finish)
        }
    }

    private static func readBody(from request: URLRequest) -> Data? {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return nil }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count <= 0 { break }
            data.append(buffer, count: count)
        }
        return data
    }

    private static func responsePayload(method: String, path: String, bodyData: Data?) -> (Int, Data) {
        let jsonString: String
        switch (method, path) {
        case ("GET", "/admin/api/global-settings"):
            jsonString = """
            {
                "server": {
                    "host": "127.0.0.1",
                    "port": 18163,
                    "log_level": "info",
                    "server_aliases": [],
                    "distributed_inference_enabled": true,
                    "distributed_inference_active": true
                },
                "system": {
                    "total_memory_bytes": 68719476736
                }
            }
            """
        case ("GET", "/admin/api/cluster/node-roles"):
            jsonString = """
            {
                "default": "headless",
                "roles": [
                    {
                        "key": "headless",
                        "label": "Headless",
                        "summary": "Dedicated compute node",
                        "reserve_bytes": 4294967296
                    },
                    {
                        "key": "coordinator",
                        "label": "Coordinator",
                        "summary": "Primary node",
                        "reserve_bytes": 8589934592
                    }
                ]
            }
            """
        case ("GET", "/admin/api/cluster/deployments"):
            jsonString = """
            {
                "schema_version": 2,
                "deployments": [
                    {
                        "deployment_id": "dep-1",
                        "model": "/models/Qwen3-32B",
                        "backend": "mlx-jaccl",
                        "tensor_parallel_size": 1,
                        "target_context_tokens": 8192,
                        "hosts": [
                            {"node_id": "local", "ssh": "127.0.0.1", "ips": ["127.0.0.1"]},
                            {"node_id": "mac-studio", "ssh": "user@mac-studio.local", "ips": ["10.0.0.2"]}
                        ],
                        "assignments": [
                            {"node_id": "local", "rank": 0, "layer_count": 40, "capacity_bytes": 68719476736, "reserve_bytes": 8589934592, "role": "coordinator"},
                            {"node_id": "mac-studio", "rank": 1, "layer_count": 40, "capacity_bytes": 137438953472, "reserve_bytes": 4294967296, "role": "headless"}
                        ]
                    }
                ]
            }
            """
        case ("GET", "/admin/api/cluster/runtime"):
            jsonString = """
            {
                "jobs": [
                    {
                        "deployment_id": "dep-1",
                        "model": "Qwen3-32B",
                        "phase": "ready",
                        "live": true,
                        "ownership": "loaded",
                        "endpoint": "http://127.0.0.1:8123",
                        "rank": 0,
                        "world_size": 2
                    }
                ],
                "warnings": [],
                "launchers": [
                    {
                        "deployment_id": "dep-1",
                        "model_id": "Qwen3-32B",
                        "phase": "ready",
                        "world_size": 2
                    }
                ]
            }
            """
        case ("POST", "/admin/api/cluster/node-budgets"):
            if let bodyData,
               let dict = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any],
               let hosts = dict["hosts"] as? [[String: Any]] {
                let roles = dict["roles"] as? [String: String] ?? [:]
                let nodes: [[String: Any]] = hosts.compactMap { host in
                    guard let nodeId = host["node_id"] as? String,
                          let ssh = host["ssh"] as? String else { return nil }
                    let role = roles[nodeId] ?? "headless"
                    let capacity: Int64 = 68_719_476_736
                    let reserve: Int64 = 8_589_934_592
                    return [
                        "node_id": nodeId,
                        "ssh": ssh,
                        "capacity_bytes": capacity,
                        "reserve_bytes": reserve,
                        "usable_bytes": capacity - reserve,
                        "role": role,
                    ]
                }
                if let encoded = try? JSONSerialization.data(withJSONObject: ["nodes": nodes]) {
                    return (200, encoded)
                }
            }
            jsonString = #"{"nodes": []}"#
        case ("POST", "/admin/api/cluster/models"):
            jsonString = """
            {
                "models": [
                    {
                        "id": "Qwen3-32B",
                        "display_name": "Qwen3-32B",
                        "model_path": "/models/Qwen3-32B",
                        "model_source": "127.0.0.1",
                        "source_node_id": "local",
                        "model_context_length": 32768
                    }
                ],
                "model_count": 1
            }
            """
        case ("POST", "/admin/api/cluster/catalogue"):
            jsonString = """
            {
                "cluster_capacity_bytes": 137438953472,
                "node_count": 2,
                "models": [
                    {
                        "model_id": "Qwen3-32B",
                        "model_path": "/models/Qwen3-32B",
                        "weight_bytes": 21474836480,
                        "fits": true,
                        "strategy": "pipeline",
                        "summary": "Fits across 2 Macs"
                    }
                ],
                "runnable_count": 1
            }
            """
        case ("POST", "/admin/api/cluster/peer-probe"):
            jsonString = """
            {
                "node": {
                    "hostname": "mac-mini",
                    "chip_name": "Apple M4 Pro",
                    "admission_ceiling_bytes": 48318382080
                },
                "runtime": {
                    "python_executable": "/usr/local/bin/python3"
                },
                "transport": {
                    "state": "ready",
                    "rdma": {
                        "enabled": false,
                        "addresses": {}
                    }
                }
            }
            """
        case ("POST", "/admin/api/cluster/autoconfigure"):
            jsonString = """
            {
                "backend": "mlx-jaccl",
                "fabric_ready": true,
                "summary": "2 Macs · 80 layers",
                "ready_to_activate": true,
                "plan": {
                    "placement_signature": "v1:sha256:test-signature",
                    "plan_hash": "hash-1",
                    "total_layers": 80
                },
                "activation": {
                    "deployment_id": "dep-1",
                    "model_path": "/models/Qwen3-32B",
                    "backend": "mlx-jaccl",
                    "nodes": [
                        {
                            "node_id": "local",
                            "capacity_bytes": 68719476736,
                            "reserve_bytes": 8589934592,
                            "manual_memory_limit": false,
                            "max_weight_bytes": 0,
                            "target_weight_bytes": 0,
                            "role": "coordinator",
                            "memory_guard_tier": "balanced"
                        }
                    ],
                    "hosts": [
                        {
                            "node_id": "local",
                            "ssh": "127.0.0.1",
                            "ips": ["127.0.0.1"]
                        }
                    ],
                    "approved_placement": "v1:sha256:test-signature",
                    "preflight": true,
                    "execution_profile": "balanced",
                    "allocation": "balanced",
                    "auto_tune": true,
                    "tensor_parallel_size": 1,
                    "sampling_rank_only": true,
                    "async_overlap": true,
                    "cache_affinity": true,
                    "prompt_cache_ssd": true,
                    "prompt_cache_ssd_max_bytes": 21474836480,
                    "mtp": false,
                    "target_context_tokens": 8192
                }
            }
            """
        case ("POST", "/admin/api/cluster/deployments"):
            jsonString = """
            {
                "ok": true,
                "deployment_id": "dep-1",
                "model_id": "Qwen3-32B",
                "backend": "mlx-jaccl",
                "loaded": true
            }
            """
        case ("POST", "/admin/api/cluster/deployments/dep-1/load"):
            jsonString = """
            {
                "ok": true,
                "deployment_id": "dep-1",
                "model_id": "Qwen3-32B",
                "loaded": true
            }
            """
        case ("POST", "/admin/api/cluster/deployments/dep-1/unload"):
            jsonString = """
            {
                "ok": true,
                "deployment_id": "dep-1",
                "model_id": "Qwen3-32B",
                "stopped": true,
                "configured": true
            }
            """
        case ("DELETE", "/admin/api/cluster/deployments/dep-1"):
            jsonString = """
            {
                "ok": true,
                "deployment_id": "dep-1",
                "stopped": true,
                "local_only": false
            }
            """
        case ("POST", "/admin/api/cluster/replan"):
            jsonString = """
            {
                "ok": true,
                "mode": "preview",
                "deployment_id": "dep-1",
                "backend": "mlx-jaccl",
                "plan": {
                    "placement_signature": "v1:sha256:replan-signature"
                }
            }
            """
        default:
            return (404, Data(#"{"detail": "not found"}"#.utf8))
        }
        return (200, Data(jsonString.utf8))
    }
}

private final class ClusterMockURLProtocol: URLProtocol, @unchecked Sendable {
    static let server = ClusterMockServer()

    private let stateLock = NSLock()
    private var cancelled = false

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "127.0.0.1" && request.url?.port == 18163
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }
        Self.server.handle(
            request: request,
            isCancelled: { [self] in
                stateLock.withLock { cancelled }
            },
            completion: { [self] status, data in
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
        )
    }

    override func stopLoading() {
        stateLock.withLock {
            cancelled = true
        }
    }
}
