// Covers snake_case decoding/encoding contracts for Distributed Inference
// global settings and /admin/api/cluster/* DTOs, including verbatim
// round-trip preservation of `approved_placement` from autoconfigure
// preview into deployment activation.

import XCTest
@testable import oMLX

final class ClusterDTODecodeTests: XCTestCase {

    private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    private let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.keyEncodingStrategy = .convertToSnakeCase
        return e
    }()

    func testDecodeGlobalSettingsDistributedInferenceFields() throws {
        let json = """
        {
            "server": {
                "host": "127.0.0.1",
                "port": 8000,
                "log_level": "info",
                "server_aliases": [],
                "distributed_inference_enabled": true,
                "distributed_inference_active": false
            }
        }
        """.data(using: .utf8)!

        let dto = try decoder.decode(GlobalSettingsDTO.self, from: json)
        XCTAssertEqual(dto.server.distributedInferenceEnabled, true)
        XCTAssertEqual(dto.server.distributedInferenceActive, false)
    }

    func testEncodeGlobalSettingsPatchDistributedInference() throws {
        var patch = GlobalSettingsPatch()
        patch.distributedInferenceEnabled = true

        let data = try encoder.encode(patch)
        let dict = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(dict["distributed_inference_enabled"] as? Bool, true)
    }

    func testDecodeAutoconfigureAndPreserveApprovedPlacementSignature() throws {
        let signature = "v1:sha256:abcdef0123456789:layers=0-40,40-80"
        let json = """
        {
            "backend": "mlx-jaccl",
            "backend_reason": "Thunderbolt RDMA ready",
            "fabric_ready": true,
            "tensor_parallel_size": 1,
            "pipeline_stages": 2,
            "summary": "2 Macs · 80 layers",
            "link": "rdma",
            "placement": "pipeline",
            "strategy": "pipeline",
            "ready_to_activate": true,
            "ready_to_stage": true,
            "staging": {
                "ready": false,
                "summary": "20 GB missing on mac-studio",
                "missing_bytes": 21474836480
            },
            "plan": {
                "placement_signature": "\(signature)",
                "plan_hash": "hash123",
                "total_layers": 80,
                "total_weight_bytes": 42949672960,
                "max_context_tokens": 32768,
                "assignments": [
                    {
                        "node_id": "local",
                        "rank": 0,
                        "start_layer": 0,
                        "end_layer": 40,
                        "layer_count": 40,
                        "planned_weight_bytes": 21474836480,
                        "capacity_bytes": 68719476736,
                        "utilization": 0.45,
                        "role": "coordinator"
                    }
                ]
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
                        "ips": ["127.0.0.1"],
                        "rdma": ["rdma_en2", null]
                    }
                ],
                "approved_placement": "\(signature)",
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
        """.data(using: .utf8)!

        let preview = try decoder.decode(ClusterAutoconfigureResponse.self, from: json)
        XCTAssertEqual(preview.backend, "mlx-jaccl")
        XCTAssertEqual(preview.fabricReady, true)
        XCTAssertEqual(preview.plan?.placementSignature, signature)

        let activation = try XCTUnwrap(preview.activation)
        XCTAssertEqual(activation.approvedPlacement, signature)

        // Verify re-encoding for POST /admin/api/cluster/deployments keeps exact signature.
        let encoded = try encoder.encode(activation)
        let dict = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertEqual(dict["approved_placement"] as? String, signature)
        XCTAssertEqual(dict["model_path"] as? String, "/models/Qwen3-32B")
    }

    func testDecodeStageJobAndProgressFraction() throws {
        let json = """
        {
            "job_id": "stage-42",
            "status": "running",
            "ready": false,
            "model_path": "/models/Llama-70B",
            "nodes": {
                "mac-studio": {
                    "node_id": "mac-studio",
                    "rank": 1,
                    "status": "running",
                    "files_total": 10,
                    "files_completed": 5,
                    "bytes_total": 1000,
                    "bytes_completed": 500
                }
            }
        }
        """.data(using: .utf8)!

        let job = try decoder.decode(ClusterStageJobDTO.self, from: json)
        XCTAssertEqual(job.jobId, "stage-42")
        XCTAssertFalse(job.isTerminal)
        XCTAssertEqual(job.overallFraction, 0.5, accuracy: 0.0001)
    }

    func testDecodeRuntimeAndDeployments() throws {
        let runtimeJSON = """
        {
            "jobs": [
                {
                    "deployment_id": "dep-1",
                    "model": "Qwen3-32B",
                    "phase": "ready",
                    "live": true,
                    "ownership": "managed",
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
        """.data(using: .utf8)!

        let runtime = try decoder.decode(ClusterRuntimeResponse.self, from: runtimeJSON)
        XCTAssertEqual(runtime.jobs.count, 1)
        XCTAssertEqual(runtime.jobs.first?.live, true)
        XCTAssertEqual(runtime.launchers?.first?.worldSize, 2)

        let deploymentsJSON = """
        {
            "schema_version": 2,
            "deployments": [
                {
                    "deployment_id": "dep-1",
                    "model": "/models/Qwen3-32B",
                    "backend": "mlx-jaccl",
                    "tensor_parallel_size": 1,
                    "target_context_tokens": 16384
                }
            ]
        }
        """.data(using: .utf8)!

        let deployments = try decoder.decode(ClusterDeploymentsResponse.self, from: deploymentsJSON)
        XCTAssertEqual(deployments.deployments.count, 1)
        XCTAssertEqual(deployments.deployments.first?.displayName, "Qwen3-32B")
    }

    func testDecodeNodeRolesAndBudgets() throws {
        let rolesJSON = """
        {
            "default": "headless",
            "roles": [
                {
                    "key": "headless",
                    "label": "Headless",
                    "summary": "Dedicated compute node",
                    "reserve_bytes": 4294967296
                }
            ]
        }
        """.data(using: .utf8)!

        let roles = try decoder.decode(ClusterNodeRolesResponse.self, from: rolesJSON)
        XCTAssertEqual(roles.default, "headless")
        XCTAssertEqual(roles.roles.first?.label, "Headless")

        let budgetsJSON = """
        {
            "nodes": [
                {
                    "node_id": "local",
                    "ssh": "127.0.0.1",
                    "capacity_bytes": 68719476736,
                    "reserve_bytes": 8589934592,
                    "usable_bytes": 60129542144,
                    "role": "coordinator"
                }
            ]
        }
        """.data(using: .utf8)!

        let budgets = try decoder.decode(ClusterNodeBudgetsResponse.self, from: budgetsJSON)
        XCTAssertEqual(budgets.nodes.first?.usableBytes, 60129542144)
    }
}

// MARK: - ClusterScreenVM Tests

@MainActor
final class ClusterScreenVMTests: XCTestCase {
    nonisolated override func tearDown() {
        ClusterStubURLProtocol.reset()
        super.tearDown()
    }

    private func makeClient() -> OMLXClient {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ClusterStubURLProtocol.self]
        let session = URLSession(configuration: configuration)
        return OMLXClient(host: "127.0.0.1", port: 8000, apiKey: nil, session: session)
    }

    private func decodeAutoconfigure(
        readyToActivate: Bool,
        stagingReady: Bool = true,
        includeActivation: Bool = true,
        preflightIssueMessage: String? = nil
    ) throws -> ClusterAutoconfigureResponse {
        let issuesJSON: String
        if let message = preflightIssueMessage {
            issuesJSON = #"[{"node_id":"mac-studio","code":"missing_weights","message":"\#(message)"}]"#
        } else {
            issuesJSON = "[]"
        }
        let activationJSON: String
        if includeActivation {
            activationJSON = #"""
            {
                "deployment_id": "dep-1",
                "model_path": "/models/Qwen3-32B",
                "backend": "mlx-jaccl",
                "nodes": [
                    {
                        "node_id": "local",
                        "capacity_bytes": 68719476736,
                        "reserve_bytes": 8589934592,
                        "role": "headless"
                    }
                ],
                "hosts": [
                    {
                        "node_id": "local",
                        "ssh": "127.0.0.1",
                        "ips": ["127.0.0.1"]
                    }
                ],
                "approved_placement": "v1:sig"
            }
            """#
        } else {
            activationJSON = "null"
        }

        let json = """
        {
            "backend": "mlx-jaccl",
            "fabric_ready": true,
            "ready_to_activate": \(readyToActivate ? "true" : "false"),
            "ready_to_stage": true,
            "staging": {
                "ready": \(stagingReady ? "true" : "false"),
                "summary": "Weights missing on peer"
            },
            "preflight_issues": \(issuesJSON),
            "activation": \(activationJSON)
        }
        """
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ClusterAutoconfigureResponse.self, from: Data(json.utf8))
    }

    func testAppServicesOwnsLongLivedClusterVMAndRetainsProbedPeersAcrossLoad() async {
        let services = AppServices()
        let vm = services.cluster
        let client = makeClient()

        ClusterStubURLProtocol.setGlobalSettingsResponses([(200, ClusterStubURLProtocol.activeSettingsJSON)])
        ClusterStubURLProtocol.setPeerProbeJSON(#"""
        {
            "node": {
                "hostname": "Mac Studio",
                "chip_name": "Apple M3 Ultra",
                "admission_ceiling_bytes": 103079215104
            },
            "transport": {
                "rdma": {
                    "enabled": true,
                    "addresses": {"en2": "169.254.1.2"}
                }
            }
        }
        """#)

        await vm.load(client: client)
        vm.probeHostText = "user@mac-studio.local"
        await vm.probePeer(client: client)

        XCTAssertEqual(vm.statusNotice, "Connected to Mac Studio.")
        XCTAssertTrue(vm.members.contains(where: { $0.nodeId == "Mac Studio" }))

        // Simulate returning to Cluster tab where `.task` re-runs `load(client:)`.
        await services.cluster.load(client: client)
        XCTAssertTrue(services.cluster.members.contains(where: { $0.nodeId == "Mac Studio" }))
    }

    func testCanActivatePreviewEnforcesReadinessPreflightAndStagingGuards() throws {
        let vm = ClusterScreenVM()

        let ready = try decodeAutoconfigure(readyToActivate: true, stagingReady: true, includeActivation: true)
        XCTAssertTrue(vm.canActivatePreview(ready))
        XCTAssertNil(vm.activationBlockerNote(for: ready))

        let needsStaging = try decodeAutoconfigure(readyToActivate: false, stagingReady: false, includeActivation: true)
        XCTAssertFalse(vm.canActivatePreview(needsStaging))
        XCTAssertEqual(vm.activationBlockerNote(for: needsStaging), "Complete weight staging to activate")

        let preflightBlocked = try decodeAutoconfigure(
            readyToActivate: true,
            stagingReady: true,
            includeActivation: true,
            preflightIssueMessage: "RDMA link down"
        )
        XCTAssertFalse(vm.canActivatePreview(preflightBlocked))
        XCTAssertEqual(vm.activationBlockerNote(for: preflightBlocked), "Resolve preflight issues to activate")

        let missingActivation = try decodeAutoconfigure(readyToActivate: true, stagingReady: true, includeActivation: false)
        XCTAssertFalse(vm.canActivatePreview(missingActivation))
        XCTAssertNotNil(vm.activationBlockerNote(for: missingActivation))
    }

    func testReloadAfterRestartRetriesUntilHealthyAndPreservesFinalFailure() async {
        let client = makeClient()
        let vm = ClusterScreenVM()

        // Transient 503 followed by 200 clears lastError on recovery.
        ClusterStubURLProtocol.setGlobalSettingsResponses([
            (503, #"{"detail":"Starting"}"#),
            (200, ClusterStubURLProtocol.activeSettingsJSON),
        ])
        await vm.reloadAfterRestart(client: client, maxAttempts: 3, retryDelay: .milliseconds(1))
        XCTAssertNil(vm.lastError)
        XCTAssertTrue(vm.distributedInferenceActive)

        // Persistent 503 leaves lastError populated after bounded retries exhaust.
        ClusterStubURLProtocol.setGlobalSettingsResponses([
            (503, #"{"detail":"Server crashed"}"#),
            (503, #"{"detail":"Server crashed"}"#),
        ])
        await vm.reloadAfterRestart(client: client, maxAttempts: 2, retryDelay: .milliseconds(1))
        XCTAssertNotNil(vm.lastError)
        XCTAssertTrue(vm.lastError?.contains("Server crashed") == true)
    }

    func testStageCompletionAutomaticallyRerunsAutoconfigure() async throws {
        let client = makeClient()
        let vm = ClusterScreenVM()

        ClusterStubURLProtocol.setGlobalSettingsResponses([(200, ClusterStubURLProtocol.activeSettingsJSON)])
        ClusterStubURLProtocol.setAutoconfigureResponses([
            (200, ClusterStubURLProtocol.autoconfigureJSON(readyToActivate: false, stagingReady: false)),
            (200, ClusterStubURLProtocol.autoconfigureJSON(readyToActivate: true, stagingReady: true)),
        ])
        ClusterStubURLProtocol.setStageStartJSON(#"""
        {"job_id":"stage-1","status":"running","ready":false,"nodes":{}}
        """#)
        ClusterStubURLProtocol.setStageStatusResponses([
            (200, #"{"job_id":"stage-1","status":"completed","ready":true,"nodes":{}}"#),
        ])

        await vm.load(client: client)
        vm.selectedModelPath = "/models/Qwen3-32B"
        await vm.runAutoconfigure(client: client)
        XCTAssertEqual(vm.autoconfigureResult?.readyToActivate, false)

        await vm.startStaging(client: client, pollInterval: .milliseconds(5))
        // Wait briefly for background pollStageLoop to observe "completed" and re-run autoconfigure.
        for _ in 0..<50 {
            if !vm.isStaging && vm.autoconfigureResult?.readyToActivate == true {
                break
            }
            try? await Task.sleep(for: .milliseconds(10))
        }

        XCTAssertFalse(vm.isStaging)
        XCTAssertEqual(vm.autoconfigureResult?.readyToActivate, true)
        XCTAssertEqual(ClusterStubURLProtocol.autoconfigureCallCount(), 2)
    }
}

private final class ClusterStubState: @unchecked Sendable {
    private let lock = NSLock()
    private var globalSettingsResponses: [(Int, String)] = []
    private var autoconfigureResponses: [(Int, String)] = []
    private var stageStatusResponses: [(Int, String)] = []
    private var peerProbeJSON = #"{"node":{"hostname":"Mac Studio"}}"#
    private var stageStartJSON = #"{"job_id":"stage-1","status":"completed","ready":true,"nodes":{}}"#
    private var autoconfigureCalls = 0

    func reset() {
        lock.withLock {
            globalSettingsResponses = []
            autoconfigureResponses = []
            stageStatusResponses = []
            peerProbeJSON = #"{"node":{"hostname":"Mac Studio"}}"#
            stageStartJSON = #"{"job_id":"stage-1","status":"completed","ready":true,"nodes":{}}"#
            autoconfigureCalls = 0
        }
    }

    func setGlobalSettingsResponses(_ responses: [(Int, String)]) {
        lock.withLock { globalSettingsResponses = responses }
    }

    func setAutoconfigureResponses(_ responses: [(Int, String)]) {
        lock.withLock { autoconfigureResponses = responses }
    }

    func setStageStatusResponses(_ responses: [(Int, String)]) {
        lock.withLock { stageStatusResponses = responses }
    }

    func setPeerProbeJSON(_ json: String) {
        lock.withLock { peerProbeJSON = json }
    }

    func setStageStartJSON(_ json: String) {
        lock.withLock { stageStartJSON = json }
    }

    func autoconfigureCallCount() -> Int {
        lock.withLock { autoconfigureCalls }
    }

    func response(for path: String) -> (Int, Data) {
        lock.withLock {
            if path == "/admin/api/global-settings" {
                if !globalSettingsResponses.isEmpty {
                    let next = globalSettingsResponses.count > 1
                        ? globalSettingsResponses.removeFirst()
                        : globalSettingsResponses[0]
                    return (next.0, Data(next.1.utf8))
                }
                return (200, Data(ClusterStubURLProtocol.activeSettingsJSON.utf8))
            }
            if path == AdminAPI.clusterNodeRoles {
                return (200, Data(#"{"default":"headless","roles":[{"key":"headless","label":"Headless","summary":"Dedicated"}]}"#.utf8))
            }
            if path == AdminAPI.clusterDeployments {
                return (200, Data(#"{"schema_version":2,"deployments":[]}"#.utf8))
            }
            if path == AdminAPI.clusterRuntime {
                return (200, Data(#"{"jobs":[],"warnings":[],"launchers":[]}"#.utf8))
            }
            if path == AdminAPI.clusterNodeBudgets {
                return (200, Data(#"{"nodes":[]}"#.utf8))
            }
            if path == AdminAPI.clusterModels {
                return (200, Data(#"{"models":[{"id":"qwen","display_name":"Qwen3-32B","model_path":"/models/Qwen3-32B"}]}"#.utf8))
            }
            if path == AdminAPI.clusterCatalogue {
                return (200, Data(#"{"models":[]}"#.utf8))
            }
            if path == AdminAPI.clusterPeerProbe {
                return (200, Data(peerProbeJSON.utf8))
            }
            if path == AdminAPI.clusterAutoconfigure {
                autoconfigureCalls += 1
                if !autoconfigureResponses.isEmpty {
                    let next = autoconfigureResponses.count > 1
                        ? autoconfigureResponses.removeFirst()
                        : autoconfigureResponses[0]
                    return (next.0, Data(next.1.utf8))
                }
                return (200, Data(ClusterStubURLProtocol.autoconfigureJSON(readyToActivate: true, stagingReady: true).utf8))
            }
            if path == AdminAPI.clusterStage {
                return (200, Data(stageStartJSON.utf8))
            }
            if path.hasPrefix("\(AdminAPI.clusterStage)/") {
                if !stageStatusResponses.isEmpty {
                    let next = stageStatusResponses.count > 1
                        ? stageStatusResponses.removeFirst()
                        : stageStatusResponses[0]
                    return (next.0, Data(next.1.utf8))
                }
                return (200, Data(#"{"job_id":"stage-1","status":"completed","ready":true,"nodes":{}}"#.utf8))
            }
            return (404, Data())
        }
    }
}

private final class ClusterStubURLProtocol: URLProtocol, @unchecked Sendable {
    private static let state = ClusterStubState()

    static let activeSettingsJSON = #"""
    {
        "server": {
            "host": "127.0.0.1",
            "port": 8000,
            "log_level": "info",
            "server_aliases": [],
            "distributed_inference_enabled": true,
            "distributed_inference_active": true
        },
        "system": {
            "total_memory_bytes": 68719476736
        }
    }
    """#

    static func autoconfigureJSON(readyToActivate: Bool, stagingReady: Bool) -> String {
        """
        {
            "backend": "mlx-jaccl",
            "fabric_ready": true,
            "ready_to_activate": \(readyToActivate ? "true" : "false"),
            "ready_to_stage": true,
            "staging": {
                "ready": \(stagingReady ? "true" : "false")
            },
            "preflight_issues": [],
            "activation": {
                "deployment_id": "dep-1",
                "model_path": "/models/Qwen3-32B",
                "backend": "mlx-jaccl",
                "nodes": [
                    {
                        "node_id": "local",
                        "capacity_bytes": 68719476736,
                        "reserve_bytes": 8589934592,
                        "role": "headless"
                    }
                ],
                "hosts": [
                    {
                        "node_id": "local",
                        "ssh": "127.0.0.1",
                        "ips": ["127.0.0.1"]
                    }
                ],
                "approved_placement": "v1:sig"
            }
        }
        """
    }

    static func reset() { state.reset() }
    static func setGlobalSettingsResponses(_ responses: [(Int, String)]) { state.setGlobalSettingsResponses(responses) }
    static func setAutoconfigureResponses(_ responses: [(Int, String)]) { state.setAutoconfigureResponses(responses) }
    static func setStageStatusResponses(_ responses: [(Int, String)]) { state.setStageStatusResponses(responses) }
    static func setPeerProbeJSON(_ json: String) { state.setPeerProbeJSON(json) }
    static func setStageStartJSON(_ json: String) { state.setStageStartJSON(json) }
    static func autoconfigureCallCount() -> Int { state.autoconfigureCallCount() }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let path = request.url?.path ?? ""
        let (status, body) = Self.state.response(for: path)
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: status,
            httpVersion: nil,
            headerFields: nil
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
