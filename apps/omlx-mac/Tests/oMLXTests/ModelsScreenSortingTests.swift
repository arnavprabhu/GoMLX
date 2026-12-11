import XCTest
@testable import oMLX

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

    private func makeModel(
        _ id: String, displayName: String? = nil, settings: Any? = nil
    ) throws -> ModelDTO {
        var json: [String: Any] = [
            "id": id, "loaded": false, "is_loading": false, "estimated_size": 0,
        ]
        json["display_name"] = displayName
        json["settings"] = settings
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ModelDTO.self, from: JSONSerialization.data(withJSONObject: json))
    }

    @MainActor
    func testActionErrorSurvivesSuccessfulPollingAndRetriesExactAction() async throws {
        let server = ModelsScreenStubURLProtocol.server
        server.reset()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ModelsScreenStubURLProtocol.self]
        let session = URLSession(configuration: configuration)
        defer { session.invalidateAndCancel() }
        let client = OMLXClient(port: 18162, session: session)

        let vm = ModelsScreenVM()
        await vm.refresh(client: client)
        XCTAssertNil(vm.pollError)
        XCTAssertEqual(vm.allModels.map(\.id), ["Llama-3.3-70B"])

        // Failing load sets a per-model action error and leaves pollError nil.
        server.setFlags(failLoad: true)
        vm.load(id: "Llama-3.3-70B", client: client)
        try await waitUntil { vm.actionError(for: "Llama-3.3-70B") != nil }
        XCTAssertEqual(vm.actionError(for: "Llama-3.3-70B")?.action, .load)
        XCTAssertNil(vm.pollError)

        // Subsequent successful polling refreshes do NOT clear actionErrors.
        for _ in 0..<3 {
            await vm.refresh(client: client)
        }
        XCTAssertNil(vm.pollError)
        XCTAssertEqual(vm.actionError(for: "Llama-3.3-70B")?.action, .load)

        // A polling failure sets pollError without clobbering actionErrors.
        server.setFlags(failList: true)
        await vm.refresh(client: client)
        XCTAssertNotNil(vm.pollError)
        XCTAssertEqual(vm.actionError(for: "Llama-3.3-70B")?.action, .load)

        // Polling recovery clears pollError while keeping actionErrors intact.
        server.setFlags(failList: false)
        await vm.refresh(client: client)
        XCTAssertNil(vm.pollError)
        XCTAssertEqual(vm.actionError(for: "Llama-3.3-70B")?.action, .load)

        // Retrying calls the exact failed load action and clears the error on success.
        server.setFlags(failLoad: false)
        let loadCallsBefore = server.currentLoadCalls
        vm.retryAction(for: "Llama-3.3-70B", client: client)
        try await waitUntil { server.currentLoadCalls == loadCallsBefore + 1 }
        XCTAssertNil(vm.actionError(for: "Llama-3.3-70B"))

        // Failing unload sets .unload error and can be dismissed.
        server.setFlags(failUnload: true)
        vm.unload(id: "Llama-3.3-70B", client: client)
        try await waitUntil { vm.actionError(for: "Llama-3.3-70B") != nil }
        XCTAssertEqual(vm.actionError(for: "Llama-3.3-70B")?.action, .unload)
        vm.dismissActionError(for: "Llama-3.3-70B")
        XCTAssertNil(vm.actionError(for: "Llama-3.3-70B"))
    }

    @MainActor
    private func waitUntil(_ condition: @escaping () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(3)
        while !condition(), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(condition())
    }
}

private final class ModelsScreenStubServer: @unchecked Sendable {
    private let lock = NSLock()
    private var failList = false
    private var failLoad = false
    private var failUnload = false
    private var loadCalls = 0
    private var unloadCalls = 0

    var currentLoadCalls: Int { lock.withLock { loadCalls } }

    func reset() {
        lock.withLock {
            failList = false
            failLoad = false
            failUnload = false
            loadCalls = 0
            unloadCalls = 0
        }
    }

    func setFlags(failList: Bool? = nil, failLoad: Bool? = nil, failUnload: Bool? = nil) {
        lock.withLock {
            if let failList { self.failList = failList }
            if let failLoad { self.failLoad = failLoad }
            if let failUnload { self.failUnload = failUnload }
        }
    }

    func handle(_ request: URLRequest) -> (Int, Data) {
        lock.withLock {
            let path = request.url?.path ?? ""
            if path.hasSuffix("/load") {
                loadCalls += 1
                if failLoad {
                    return (500, Data(#"{"detail":"insufficient unified memory"}"#.utf8))
                }
                return (200, Data(#"{"status":"ok"}"#.utf8))
            }
            if path.hasSuffix("/unload") {
                unloadCalls += 1
                if failUnload {
                    return (500, Data(#"{"detail":"unload busy"}"#.utf8))
                }
                return (200, Data(#"{"status":"ok"}"#.utf8))
            }
            if failList {
                return (503, Data(#"{"detail":"server unavailable"}"#.utf8))
            }
            return (200, Data(#"{"models":[{"id":"Llama-3.3-70B","loaded":false,"is_loading":false,"estimated_size":1024}]}"#.utf8))
        }
    }
}

private final class ModelsScreenStubURLProtocol: URLProtocol, @unchecked Sendable {
    static let server = ModelsScreenStubServer()

    override class func canInit(with request: URLRequest) -> Bool { request.url?.port == 18162 }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let (status, body) = Self.server.handle(request)
        let response = HTTPURLResponse(
            url: request.url ?? URL(string: "http://127.0.0.1:18162")!,
            statusCode: status,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "application/json"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
