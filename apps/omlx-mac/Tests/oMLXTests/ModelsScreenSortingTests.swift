import XCTest
@testable import oMLX

@MainActor
final class ModelsScreenSortingTests: XCTestCase {

    func testSortModelsByNameIgnoresCase() throws {
        let models = try [
            makeModel("Qwen"),
            makeModel("gpt"),
            makeModel("Llama"),
            makeModel("mistral"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["gpt", "Llama", "mistral", "Qwen"])
    }

    func testSortModelsByNamePreservesInputOrderForCaseOnlyTies() throws {
        let models = try [
            makeModel("qwen"),
            makeModel("Qwen"),
            makeModel("QWEN"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["qwen", "Qwen", "QWEN"])
    }

    func testSortModelsByNameUsesDisplayNameWhenPresent() throws {
        let models = try [
            makeModel("llama", displayName: "Meta/llama"),
            makeModel("Qwen", displayName: "deepsweet/Qwen"),
            makeModel("gemma", displayName: "Google/gemma"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["Qwen", "gemma", "llama"])
    }

    func testAliasIsDisplayedAndCopiedWithoutChangingIdentity() throws {
        let id = "Qwen3.8-27B-oQ6e-mtp"
        let model = try makeModel(
            id, displayName: "Jundot/\(id)", settings: ["model_alias": "test"]
        )

        XCTAssertEqual(model.displayAlias, "test")
        XCTAssertEqual(model.apiModelName, "test")
        XCTAssertEqual(model.id, id)
        XCTAssertEqual(model.displayTitle, "Jundot/\(id)")
    }

    func testAbsentAliasesHideBadgeAndCopyModelID() throws {
        let settingsCases: [Any?] = [
            nil, NSNull(), [String: String](),
            ["model_alias": NSNull()], ["model_alias": ""],
        ]
        for settings in settingsCases {
            let model = try makeModel("model-id", displayName: "Display name", settings: settings)

            XCTAssertNil(model.displayAlias)
            XCTAssertEqual(model.apiModelName, "model-id")
            XCTAssertEqual(model.displayTitle, "Display name")
        }
    }

    func testSortModelsByNameDoesNotUseAliases() throws {
        let models = try [
            makeModel("first", displayName: "Alpha", settings: ["model_alias": "zulu"]),
            makeModel("second", displayName: "Zulu", settings: ["model_alias": "alpha"]),
        ]

        XCTAssertEqual(sortModelsByName(Array(models.reversed())).map(\.id), ["first", "second"])
    }

    func testFilterModelsByNameMatchesIDDisplayNameAndAliasInInputOrder() throws {
        let models = try [
            makeModel("alias-match", displayName: "Zulu", settings: ["model_alias": "My-QWEN"]),
            makeModel("unrelated"),
            makeModel("qwen-id", displayName: "Alpha"),
            makeModel("display-match", displayName: "Vendor/Qwen"),
        ]

        XCTAssertEqual(
            filterModelsByName(models, query: " \nQwEn \t").map(\.id),
            ["alias-match", "qwen-id", "display-match"]
        )
    }

    func testFilterModelsByNameHandlesEmptyAndUnmatchedQueries() throws {
        let models = try [makeModel("Qwen"), makeModel("Llama")]

        XCTAssertEqual(filterModelsByName(models, query: ""), models)
        XCTAssertEqual(filterModelsByName(models, query: " \n\t"), models)
        XCTAssertTrue(filterModelsByName(models, query: "missing").isEmpty)
    }

    func testIsChatCapableAllowsOnlyLLMAndVLMNonVirtualNonLoRAModels() throws {
        XCTAssertTrue(try makeModel("llm-model", modelType: "llm").isChatCapable)
        XCTAssertTrue(try makeModel("vlm-model", modelType: "vlm").isChatCapable)
        XCTAssertTrue(try makeModel("untyped-model", modelType: nil).isChatCapable)

        XCTAssertFalse(try makeModel("embed-model", modelType: "embedding").isChatCapable)
        XCTAssertFalse(try makeModel("rerank-model", modelType: "reranker").isChatCapable)
        XCTAssertFalse(try makeModel("tts-model", modelType: "audio_tts").isChatCapable)
        XCTAssertFalse(try makeModel("stt-model", modelType: "audio_stt").isChatCapable)
        XCTAssertFalse(try makeModel("lora-model", modelType: "llm", modelFormat: "lora").isChatCapable)
        XCTAssertFalse(try makeModel("virtual-model", modelType: "llm", virtual: true).isChatCapable)
    }

    func testReloadRefreshesModelsAndKeepsReloadError() async {
        ModelsReloadURLProtocol.reset()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ModelsReloadURLProtocol.self]
        let session = URLSession(configuration: configuration)
        let client = OMLXClient(host: "127.0.0.1", port: 18162, session: session)
        let vm = ModelsScreenVM()
        defer {
            vm.stop()
            session.invalidateAndCancel()
            ModelsReloadURLProtocol.reset()
        }

        await vm.reload(client: client)

        XCTAssertEqual(vm.allModels.map(\.id), ["after"])
        XCTAssertNil(vm.lastError)
        XCTAssertFalse(vm.isReloading)
        XCTAssertEqual(ModelsReloadURLProtocol.reloadRequestCount, 1)
        XCTAssertEqual(ModelsReloadURLProtocol.modelListRequestCount, 1)
        XCTAssertEqual(ModelsReloadURLProtocol.reloadTimeout, 600.0)

        ModelsReloadURLProtocol.reloadStatus = 500
        ModelsReloadURLProtocol.modelsJSON = #"{"models":[]}"#

        await vm.reload(client: client)

        let reloadError = #"HTTP 500: {"detail":"Engine pool not initialized"}"#
        XCTAssertEqual(vm.lastError, reloadError)
        XCTAssertFalse(vm.isReloading)
        XCTAssertEqual(ModelsReloadURLProtocol.reloadRequestCount, 2)
        XCTAssertEqual(ModelsReloadURLProtocol.modelListRequestCount, 1)

        let polling = XCTestExpectation(description: "polling model list requests")
        polling.expectedFulfillmentCount = 2
        polling.assertForOverFulfill = false
        ModelsReloadURLProtocol.modelListExpectation = polling
        await vm.start(client: client)
        let result = await XCTWaiter.fulfillment(of: [polling], timeout: 5)
        XCTAssertEqual(result, .completed)
        vm.stop()

        XCTAssertEqual(vm.lastError, reloadError)
        XCTAssertGreaterThanOrEqual(ModelsReloadURLProtocol.modelListRequestCount, 3)

        _ = try? await client.loadModel(id: "after")
        XCTAssertEqual(ModelsReloadURLProtocol.loadTimeout, 600.0)
    }

    private func makeModel(
        _ id: String,
        displayName: String? = nil,
        settings: Any? = nil,
        modelType: String? = nil,
        modelFormat: String? = nil,
        virtual: Bool? = nil
    ) throws -> ModelDTO {
        var json: [String: Any] = [
            "id": id, "loaded": false, "is_loading": false, "estimated_size": 0,
        ]
        json["display_name"] = displayName
        json["settings"] = settings
        json["model_type"] = modelType
        json["model_format"] = modelFormat
        json["virtual"] = virtual
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ModelDTO.self, from: JSONSerialization.data(withJSONObject: json))
    }
}

@MainActor
final class ModelsScreenVMTests: XCTestCase {
    nonisolated override func tearDown() {
        ModelsScreenStubURLProtocol.reset()
        super.tearDown()
    }

    private func makeClient() -> OMLXClient {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ModelsScreenStubURLProtocol.self]
        let session = URLSession(configuration: configuration)
        return OMLXClient(host: "127.0.0.1", port: 8000, apiKey: nil, session: session)
    }

    func testFailedLoadPersistsAcrossRefreshesUntilLoadedOrDismissed() async {
        ModelsScreenStubURLProtocol.setModelsJSON(#"""
        {"models":[
          {"id":"llama-70b","loaded":false,"is_loading":false,"estimated_size":1000},
          {"id":"qwen-14b","loaded":false,"is_loading":false,"estimated_size":500}
        ]}
        """#)
        ModelsScreenStubURLProtocol.setLoadResult(
            id: "llama-70b",
            status: 500,
            body: #"{"detail":"Insufficient unified memory"}"#
        )
        ModelsScreenStubURLProtocol.setLoadResult(
            id: "qwen-14b",
            status: 503,
            body: #"{"detail":"Engine busy"}"#
        )

        let client = makeClient()
        let vm = ModelsScreenVM()

        await vm.refresh(client: client)
        await vm.performLoad(id: "llama-70b", client: client)
        await vm.performLoad(id: "qwen-14b", client: client)

        XCTAssertNil(vm.pollError)
        XCTAssertEqual(vm.actionError(for: "llama-70b")?.action, .load)
        XCTAssertTrue(vm.actionError(for: "llama-70b")?.message.contains("Insufficient unified memory") == true)
        XCTAssertEqual(vm.actionError(for: "qwen-14b")?.action, .load)
        XCTAssertTrue(vm.actionError(for: "qwen-14b")?.message.contains("Engine busy") == true)

        // Subsequent 2-second poll refreshes must preserve unresolved row errors.
        await vm.refresh(client: client)
        XCTAssertNil(vm.pollError)
        XCTAssertNotNil(vm.actionError(for: "llama-70b"))
        XCTAssertNotNil(vm.actionError(for: "qwen-14b"))

        // Poll failures populate pollError without erasing per-model errors.
        ModelsScreenStubURLProtocol.setListStatus(502)
        await vm.refresh(client: client)
        XCTAssertNotNil(vm.pollError)
        XCTAssertNotNil(vm.actionError(for: "llama-70b"))
        XCTAssertNotNil(vm.actionError(for: "qwen-14b"))

        // Dismiss clears only the targeted model.
        vm.dismissActionError(for: "qwen-14b")
        XCTAssertNil(vm.actionError(for: "qwen-14b"))
        XCTAssertNotNil(vm.actionError(for: "llama-70b"))

        // Once the server reports the model loaded, refresh clears its load error automatically.
        ModelsScreenStubURLProtocol.setListStatus(200)
        ModelsScreenStubURLProtocol.setModelsJSON(#"""
        {"models":[
          {"id":"llama-70b","loaded":true,"is_loading":false,"estimated_size":1000},
          {"id":"qwen-14b","loaded":false,"is_loading":false,"estimated_size":500}
        ]}
        """#)
        await vm.refresh(client: client)
        XCTAssertNil(vm.pollError)
        XCTAssertNil(vm.actionError(for: "llama-70b"))
    }

    func testFailedUnloadPersistsAcrossRefreshesUntilUnloaded() async {
        ModelsScreenStubURLProtocol.setModelsJSON(#"""
        {"models":[
          {"id":"qwen-32b","loaded":true,"is_loading":false,"estimated_size":1000}
        ]}
        """#)
        ModelsScreenStubURLProtocol.setUnloadResult(
            id: "qwen-32b",
            status: 500,
            body: #"{"detail":"Unload timed out"}"#
        )

        let client = makeClient()
        let vm = ModelsScreenVM()

        await vm.refresh(client: client)
        await vm.performUnload(id: "qwen-32b", client: client)

        XCTAssertEqual(vm.actionError(for: "qwen-32b")?.action, .unload)
        XCTAssertTrue(vm.actionError(for: "qwen-32b")?.message.contains("Unload timed out") == true)

        // Still loaded on next poll -> error remains visible.
        await vm.refresh(client: client)
        XCTAssertEqual(vm.actionError(for: "qwen-32b")?.action, .unload)

        // Server reports unloaded -> error clears automatically.
        ModelsScreenStubURLProtocol.setModelsJSON(#"""
        {"models":[
          {"id":"qwen-32b","loaded":false,"is_loading":false,"estimated_size":1000}
        ]}
        """#)
        await vm.refresh(client: client)
        XCTAssertNil(vm.actionError(for: "qwen-32b"))
    }
}

private final class ModelsScreenStubState: @unchecked Sendable {
    private let lock = NSLock()
    private var modelsJSON: String = #"{"models":[]}"#
    private var listStatus: Int = 200
    private var loadResults: [String: (status: Int, body: String)] = [:]
    private var unloadResults: [String: (status: Int, body: String)] = [:]

    func reset() {
        lock.withLock {
            modelsJSON = #"{"models":[]}"#
            listStatus = 200
            loadResults = [:]
            unloadResults = [:]
        }
    }

    func setModelsJSON(_ json: String) {
        lock.withLock { modelsJSON = json }
    }

    func setListStatus(_ status: Int) {
        lock.withLock { listStatus = status }
    }

    func setLoadResult(id: String, status: Int, body: String) {
        lock.withLock { loadResults[id] = (status, body) }
    }

    func setUnloadResult(id: String, status: Int, body: String) {
        lock.withLock { unloadResults[id] = (status, body) }
    }

    func response(for path: String) -> (Int, Data) {
        lock.withLock {
            if path == "/admin/api/models" {
                if listStatus != 200 {
                    return (listStatus, Data(#"{"detail":"Server unavailable"}"#.utf8))
                }
                return (200, Data(modelsJSON.utf8))
            }
            if path.hasPrefix("/admin/api/models/") && path.hasSuffix("/load") {
                let id = String(path.dropFirst("/admin/api/models/".count).dropLast("/load".count))
                if let result = loadResults[id] {
                    return (result.status, Data(result.body.utf8))
                }
                return (200, Data(#"{"status":"ok"}"#.utf8))
            }
            if path.hasPrefix("/admin/api/models/") && path.hasSuffix("/unload") {
                let id = String(path.dropFirst("/admin/api/models/".count).dropLast("/unload".count))
                if let result = unloadResults[id] {
                    return (result.status, Data(result.body.utf8))
                }
                return (200, Data(#"{"status":"ok"}"#.utf8))
            }
            return (404, Data())
        }
    }
}

private final class ModelsScreenStubURLProtocol: URLProtocol, @unchecked Sendable {
    private static let state = ModelsScreenStubState()

    static func reset() {
        state.reset()
    }

    static func setModelsJSON(_ json: String) {
        state.setModelsJSON(json)
    }

    static func setListStatus(_ status: Int) {
        state.setListStatus(status)
    }

    static func setLoadResult(id: String, status: Int, body: String) {
        state.setLoadResult(id: id, status: status, body: body)
    }

    static func setUnloadResult(id: String, status: Int, body: String) {
        state.setUnloadResult(id: id, status: status, body: body)
    }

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

private final class ModelsReloadURLProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var reloadStatus = 200
    nonisolated(unsafe) static var modelsJSON = ""
    nonisolated(unsafe) static var reloadRequestCount = 0
    nonisolated(unsafe) static var modelListRequestCount = 0
    nonisolated(unsafe) static var reloadTimeout: TimeInterval?
    nonisolated(unsafe) static var loadTimeout: TimeInterval?
    nonisolated(unsafe) static var modelListExpectation: XCTestExpectation?

    static func reset() {
        reloadStatus = 200
        modelsJSON = #"{"models":[{"id":"after","loaded":false,"is_loading":false,"estimated_size":0}]}"#
        reloadRequestCount = 0
        modelListRequestCount = 0
        reloadTimeout = nil
        loadTimeout = nil
        modelListExpectation = nil
    }

    override class func canInit(with request: URLRequest) -> Bool { true }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let path = request.url?.path ?? ""
        var status = 200
        let body: Data
        switch path {
        case "/admin/api/reload":
            Self.reloadRequestCount += 1
            Self.reloadTimeout = request.timeoutInterval
            status = Self.reloadStatus
            body = status == 200
                ? Data(#"{"status":"ok"}"#.utf8)
                : Data(#"{"detail":"Engine pool not initialized"}"#.utf8)
        case "/admin/api/models/after/load":
            Self.loadTimeout = request.timeoutInterval
            body = Data(#"{"status":"ok"}"#.utf8)
        case "/admin/api/models":
            Self.modelListRequestCount += 1
            Self.modelListExpectation?.fulfill()
            body = Data(Self.modelsJSON.utf8)
        default:
            status = 404
            body = Data()
        }
        let response = HTTPURLResponse(url: request.url!, statusCode: status,
                                       httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
