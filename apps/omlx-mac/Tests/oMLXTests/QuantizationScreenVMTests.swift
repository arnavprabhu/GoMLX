import XCTest
@testable import oMLX

@MainActor
final class QuantizationScreenVMTests: XCTestCase {

    override func tearDown() {
        QuantizationMockURLProtocol.reset()
        super.tearDown()
    }

    private func makeClient() -> (OMLXClient, URLSession) {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [QuantizationMockURLProtocol.self]
        let session = URLSession(configuration: cfg)
        return (OMLXClient(host: "127.0.0.1", port: 18162, session: session), session)
    }

    private func makeEstimate(
        fitsDisk: Bool? = true,
        fitsRam: Bool? = true,
        memoryStreamingFormatted: String? = "18.5 GB",
        ramRequiredFormatted: String? = "142.0 GB",
        memoryMode: String? = "full_model"
    ) -> OQEstimateResponse {
        OQEstimateResponse(
            effectiveBpw: 4.3,
            outputSizeBytes: 137_868_456_755,
            outputSizeFormatted: "128.4 GB",
            memoryStreamingFormatted: memoryStreamingFormatted,
            fitsDisk: fitsDisk,
            fitsRam: fitsRam,
            diskFreeBytes: 263_066_746_880,
            diskRequiredBytes: 144_740_397_875,
            diskFreeFormatted: "245.0 GB",
            diskRequiredFormatted: "134.8 GB",
            ramAvailableBytes: 103_079_215_104,
            ramRequiredBytes: 152_471_339_008,
            ramAvailableFormatted: "96.0 GB",
            ramRequiredFormatted: ramRequiredFormatted,
            memoryMode: memoryMode
        )
    }

    private func encodeEstimate(_ est: OQEstimateResponse) throws -> Data {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        return try encoder.encode(est)
    }

    func testCanStartQuantizationGating() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = QuantizationScreenVM()
        XCTAssertFalse(vm.canStartQuantization)

        vm.selectedModelPath = "/Users/test/models/Qwen3-235B"
        XCTAssertTrue(vm.canStartQuantization)

        // Insufficient disk space blocks start even when allowLowMemory is true.
        let diskBlocked = try encodeEstimate(makeEstimate(fitsDisk: false, fitsRam: true))
        QuantizationMockURLProtocol.setHandler { _ in
            (200, diskBlocked)
        }
        await vm.performEstimateFetch(client: client)
        XCTAssertFalse(vm.fitsDisk)
        XCTAssertFalse(vm.canStartQuantization)
        vm.allowLowMemory = true
        XCTAssertFalse(vm.canStartQuantization)

        // Tight RAM with sufficient disk blocks start until allowLowMemory is checked.
        vm.allowLowMemory = false
        let ramBlocked = try encodeEstimate(makeEstimate(fitsDisk: true, fitsRam: false))
        QuantizationMockURLProtocol.setHandler { _ in
            (200, ramBlocked)
        }
        await vm.performEstimateFetch(client: client)
        XCTAssertTrue(vm.fitsDisk)
        XCTAssertFalse(vm.fitsRam)
        XCTAssertFalse(vm.canStartQuantization)

        vm.allowLowMemory = true
        XCTAssertTrue(vm.canStartQuantization)

        // Legacy estimate without fit fields defaults to fit-passing.
        vm.allowLowMemory = false
        let legacy = try encodeEstimate(OQEstimateResponse(
            effectiveBpw: 4.0,
            outputSizeBytes: 20_000_000_000,
            outputSizeFormatted: "20.0 GB",
            memoryStreamingFormatted: "4.2 GB"
        ))
        QuantizationMockURLProtocol.setHandler { _ in
            (200, legacy)
        }
        await vm.performEstimateFetch(client: client)
        XCTAssertTrue(vm.fitsDisk)
        XCTAssertTrue(vm.fitsRam)
        XCTAssertTrue(vm.canStartQuantization)
    }

    func testAllowLowMemoryResetsOnChangesAndSuccessfulStart() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = QuantizationScreenVM()
        vm.quantFormat = .gomlxSym
        vm.selectedModelPath = "/Users/test/models/Qwen3-235B"

        vm.allowLowMemory = true
        vm.resetLowMemoryOverride()
        XCTAssertFalse(vm.allowLowMemory)

        vm.allowLowMemory = true
        vm.handleSymPresetChange()
        XCTAssertFalse(vm.allowLowMemory)

        vm.selectedModelPath = "/Users/test/models/Qwen3-235B"
        vm.allowLowMemory = true
        vm.handleFormatChange()
        XCTAssertFalse(vm.allowLowMemory)
        XCTAssertEqual(vm.estimateState, .idle)

        // Verify scheduleEstimateRefresh clears allowLowMemory.
        vm.quantFormat = .gomlxSym
        vm.selectedModelPath = "/Users/test/models/Qwen3-235B"
        vm.allowLowMemory = true
        vm.scheduleEstimateRefresh(client: client)
        XCTAssertFalse(vm.allowLowMemory)
        XCTAssertEqual(vm.estimateState, .loading)
        vm.stop()

        // Verify submitQuantization sends allow_low_memory=true and resets it on success.
        let ramBlocked = try encodeEstimate(makeEstimate(fitsDisk: true, fitsRam: false))
        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/oq/estimate" {
                return (200, ramBlocked)
            }
            if req.url?.path == "/admin/api/oq/start" {
                return (200, Data(#"{"success": true, "task": null}"#.utf8))
            }
            if req.url?.path == "/admin/api/oq/tasks" {
                return (200, Data(#"{"tasks": []}"#.utf8))
            }
            return (404, Data())
        }

        await vm.performEstimateFetch(client: client)
        vm.allowLowMemory = true
        await vm.submitQuantization(client: client)

        let startBodyData = QuantizationMockURLProtocol.capturedBody(forPath: "/admin/api/oq/start")
        let capturedStartBody = try startBodyData.flatMap {
            try JSONSerialization.jsonObject(with: $0) as? [String: Any]
        }
        XCTAssertEqual(capturedStartBody?["allow_low_memory"] as? Bool, true)
        XCTAssertFalse(vm.allowLowMemory)
        XCTAssertNil(vm.lastError)
    }

    func testEstimateStateTransitionsErrorAndRetryWithHessianRefine() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = QuantizationScreenVM()
        vm.quantFormat = .gomlxSym
        vm.symPreset = "moe_w6_w4"
        vm.symHessianRefine = true
        vm.selectedModelPath = "/Users/test/models/Qwen3-235B"

        QuantizationMockURLProtocol.setHandler { _ in
            (500, Data("backend unavailable".utf8))
        }

        await vm.performEstimateFetch(client: client)

        let estimateURL = try XCTUnwrap(QuantizationMockURLProtocol.capturedURL(forPath: "/admin/api/oq/estimate"))
        let observedQueryItems = URLComponents(url: estimateURL, resolvingAgainstBaseURL: false)?.queryItems ?? []
        XCTAssertEqual(observedQueryItems.first(where: { $0.name == "sym_hessian_refine" })?.value, "true")
        XCTAssertEqual(observedQueryItems.first(where: { $0.name == "sym_quantize_experts" })?.value, "true")
        if case .failed(let message) = vm.estimateState {
            XCTAssertTrue(message.contains("HTTP 500"))
        } else {
            XCTFail("Expected .failed estimateState, got \(vm.estimateState)")
        }

        // Retry recovers to .loaded.
        let expected = makeEstimate(
            fitsDisk: true,
            fitsRam: false,
            ramRequiredFormatted: "142.0 GB",
            memoryMode: "full_model"
        )
        let payload = try encodeEstimate(expected)
        QuantizationMockURLProtocol.setHandler { _ in
            (200, payload)
        }

        await vm.performEstimateFetch(client: client)
        XCTAssertEqual(vm.estimateState, .loaded(expected))
        XCTAssertEqual(vm.memoryText, "142.0 GB")
    }

    func testMemoryTextPrefersRamRequiredFormattedOverStreaming() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = QuantizationScreenVM()
        vm.quantFormat = .oq
        vm.selectedModelPath = "/Users/test/models/Llama-70B"

        let withRam = try encodeEstimate(makeEstimate(
            memoryStreamingFormatted: "18.5 GB",
            ramRequiredFormatted: "142.0 GB"
        ))
        QuantizationMockURLProtocol.setHandler { _ in (200, withRam) }
        await vm.performEstimateFetch(client: client)
        XCTAssertEqual(vm.memoryText, "142.0 GB")

        let withoutRam = try encodeEstimate(makeEstimate(
            memoryStreamingFormatted: "18.5 GB",
            ramRequiredFormatted: nil
        ))
        QuantizationMockURLProtocol.setHandler { _ in (200, withoutRam) }
        await vm.performEstimateFetch(client: client)
        XCTAssertEqual(vm.memoryText, "18.5 GB")
    }

    func testSymExpertsLockedOnForMoEPresets() {
        let vm = QuantizationScreenVM()
        vm.quantFormat = .gomlxSym

        vm.symPreset = "moe_w6_w4"
        vm.symQuantizeExperts = false
        XCTAssertTrue(vm.symExpertsLockedOn)
        XCTAssertTrue(vm.effectiveSymQuantizeExperts)

        vm.symPreset = "moe_w8_w4"
        vm.symQuantizeExperts = false
        XCTAssertTrue(vm.symExpertsLockedOn)
        XCTAssertTrue(vm.effectiveSymQuantizeExperts)

        vm.symPreset = "w6s"
        vm.symQuantizeExperts = false
        XCTAssertFalse(vm.symExpertsLockedOn)
        XCTAssertFalse(vm.effectiveSymQuantizeExperts)
    }
}

private final class QuantizationMockURLProtocol: URLProtocol, @unchecked Sendable {
    private final class State: @unchecked Sendable {
        let lock = NSLock()
        var handler: (@Sendable (URLRequest) -> (Int, Data))?
        var requests: [(url: URL, body: Data?)] = []
    }

    private static let state = State()

    static func setHandler(_ handler: @escaping @Sendable (URLRequest) -> (Int, Data)) {
        state.lock.withLock {
            state.handler = handler
        }
    }

    static func capturedURL(forPath path: String) -> URL? {
        state.lock.withLock {
            state.requests.last(where: { $0.url.path == path })?.url
        }
    }

    static func capturedBody(forPath path: String) -> Data? {
        state.lock.withLock {
            state.requests.last(where: { $0.url.path == path })?.body
        }
    }

    static func reset() {
        state.lock.withLock {
            state.handler = nil
            state.requests.removeAll()
        }
    }

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "127.0.0.1" && request.url?.port == 18162
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }
        let body = request.bodyData()
        let handler: (@Sendable (URLRequest) -> (Int, Data))? = Self.state.lock.withLock {
            Self.state.requests.append((url: url, body: body))
            return Self.state.handler
        }
        guard let handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
            return
        }
        let (statusCode, data) = handler(request)
        let response = HTTPURLResponse(
            url: url,
            statusCode: statusCode,
            httpVersion: nil,
            headerFields: ["Content-Type": "application/json"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

private extension URLRequest {
    func bodyData() -> Data? {
        if let httpBody { return httpBody }
        guard let stream = httpBodyStream else { return nil }
        stream.open()
        defer { stream.close() }
        var data = Data()
        let bufferSize = 4096
        var buffer = [UInt8](repeating: 0, count: bufferSize)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: bufferSize)
            if count <= 0 { break }
            data.append(buffer, count: count)
        }
        return data
    }
}
