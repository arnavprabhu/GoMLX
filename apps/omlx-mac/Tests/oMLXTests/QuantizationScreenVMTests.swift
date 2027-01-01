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

    func testLoadModelsFailureAndRetryRecovery() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = QuantizationScreenVM()
        XCTAssertEqual(vm.modelsLoadState, .idle)
        XCTAssertFalse(vm.isModelsLoadFailed)

        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/oq/models" {
                return (503, Data("server restarting".utf8))
            }
            return (404, Data())
        }

        await vm.loadModels(client: client)

        if case .failed(let message) = vm.modelsLoadState {
            XCTAssertTrue(message.contains("HTTP 503"))
            XCTAssertTrue(message.contains("server restarting"))
        } else {
            XCTFail("Expected .failed modelsLoadState, got \(vm.modelsLoadState)")
        }
        XCTAssertTrue(vm.isModelsLoadFailed)
        XCTAssertTrue(vm.activeSourceModels.isEmpty)
        let loadError = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(loadError.contains("HTTP 503"))
        XCTAssertTrue(loadError.contains("server restarting"))
        XCTAssertFalse(loadError.contains("http(status:"))

        // Retry recovers to .loaded, populates activeSourceModels, and clears lastError.
        let modelsPayload = Data("""
        {
          "models": [
            {
              "path": "/Users/test/models/Qwen3-32B",
              "name": "Qwen3-32B",
              "source_repo_id": "Qwen/Qwen3-32B",
              "size": 65000000000,
              "size_formatted": "60.5 GB",
              "model_type": "qwen3",
              "is_quantized": false,
              "is_mlx_quantized": false,
              "is_vlm": false,
              "has_mtp_heads": false
            }
          ],
          "all_models": [
            {
              "path": "/Users/test/models/Qwen3-32B",
              "name": "Qwen3-32B",
              "source_repo_id": "Qwen/Qwen3-32B",
              "size": 65000000000,
              "size_formatted": "60.5 GB",
              "model_type": "qwen3",
              "is_quantized": false,
              "is_mlx_quantized": false,
              "is_vlm": false,
              "has_mtp_heads": false
            }
          ]
        }
        """.utf8)
        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/oq/models" {
                return (200, modelsPayload)
            }
            return (404, Data())
        }

        await vm.retryLoadModels()

        XCTAssertEqual(vm.modelsLoadState, .loaded)
        XCTAssertFalse(vm.isModelsLoadFailed)
        XCTAssertEqual(vm.activeSourceModels.count, 1)
        XCTAssertEqual(vm.activeSourceModels.first?.path, "/Users/test/models/Qwen3-32B")
        XCTAssertNil(vm.lastError)
    }

    func testCanRetryModelsLoadClearsWhenBannerErrorIsOverwrittenOrDismissed() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = QuantizationScreenVM()
        XCTAssertFalse(vm.canRetryModelsLoad)

        // Initial models load failure enables Retry.
        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/oq/models" {
                return (503, Data("server restarting".utf8))
            }
            return (404, Data())
        }
        await vm.loadModels(client: client)
        XCTAssertTrue(vm.isModelsLoadFailed)
        XCTAssertTrue(vm.canRetryModelsLoad)

        // Another action failing overwrites lastError: Retry must disappear even
        // though modelsLoadState is still .failed.
        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/upload/cancel/upload-1" {
                return (500, Data("cancel rejected".utf8))
            }
            return (404, Data())
        }
        await vm.performCancelUpload(taskId: "upload-1", client: client)
        XCTAssertTrue(vm.isModelsLoadFailed)
        XCTAssertTrue(vm.lastError?.contains("Cancel failed") == true)
        XCTAssertFalse(vm.canRetryModelsLoad)

        // Re-failing loadModels restores the load error banner and Retry.
        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/oq/models" {
                return (503, Data("server restarting".utf8))
            }
            return (404, Data())
        }
        await vm.loadModels(client: client)
        XCTAssertTrue(vm.canRetryModelsLoad)

        // Dismissing the banner clears Retry eligibility while the load state
        // remains .failed.
        vm.lastError = nil
        XCTAssertTrue(vm.isModelsLoadFailed)
        XCTAssertFalse(vm.canRetryModelsLoad)

        // Successful retry leaves Retry disabled.
        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/oq/models" {
                return (200, Data(#"{"models": [], "all_models": []}"#.utf8))
            }
            return (404, Data())
        }
        await vm.retryLoadModels()
        XCTAssertEqual(vm.modelsLoadState, .loaded)
        XCTAssertFalse(vm.isModelsLoadFailed)
        XCTAssertFalse(vm.canRetryModelsLoad)
    }

    func testUploadCancelAndRemoveRouteErrorsToLastError() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = QuantizationScreenVM()

        // Cancel upload failure routes to lastError with omlxDescription and leaves lastUploadError nil.
        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/upload/cancel/upload-1" {
                return (500, Data("cancel rejected".utf8))
            }
            return (404, Data())
        }

        await vm.performCancelUpload(taskId: "upload-1", client: client)

        let cancelError = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(cancelError.contains("HTTP 500"))
        XCTAssertTrue(cancelError.contains("cancel rejected"))
        XCTAssertFalse(cancelError.contains("http(status:"))
        XCTAssertNil(vm.lastUploadError)

        // Remove upload failure routes to lastError with omlxDescription and leaves lastUploadError nil.
        vm.lastError = nil
        QuantizationMockURLProtocol.setHandler { req in
            if req.url?.path == "/admin/api/upload/task/upload-2" {
                return (502, Data("remove rejected".utf8))
            }
            return (404, Data())
        }

        await vm.performRemoveUpload(taskId: "upload-2", client: client)

        let removeError = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(removeError.contains("HTTP 502"))
        XCTAssertTrue(removeError.contains("remove rejected"))
        XCTAssertFalse(removeError.contains("http(status:"))
        XCTAssertNil(vm.lastUploadError)
    }

    func testAllSixCatchBlocksFormatErrorsWithOmlxDescription() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = QuantizationScreenVM()
        vm.selectedModelPath = "/Users/test/models/Qwen3-32B"
        let expectedDescription = "Could not connect to the server."
        let networkError = NSError(
            domain: NSURLErrorDomain,
            code: NSURLErrorCannotConnectToHost,
            userInfo: [NSLocalizedDescriptionKey: expectedDescription]
        )

        // Using an NSError with NSLocalizedDescriptionKey proves error.omlxDescription is used
        // instead of raw "\(error)" (which would contain "Error Domain=" and "UserInfo=").
        QuantizationMockURLProtocol.setError(networkError)

        // 1. loadModels
        await vm.loadModels(client: client)
        let loadErr = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(loadErr.contains(expectedDescription))
        XCTAssertFalse(loadErr.contains("Error Domain="))
        XCTAssertFalse(loadErr.contains("UserInfo="))
        XCTAssertEqual(vm.modelsLoadState, .failed(expectedDescription))

        // 2. submitQuantization
        vm.lastError = nil
        await vm.submitQuantization(client: client)
        let startErr = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(startErr.contains(expectedDescription))
        XCTAssertFalse(startErr.contains("Error Domain="))
        XCTAssertFalse(startErr.contains("UserInfo="))

        // 3. cancelTask
        vm.lastError = nil
        await vm.performCancelTask(taskId: "task-1", client: client)
        let cancelTaskErr = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(cancelTaskErr.contains(expectedDescription))
        XCTAssertFalse(cancelTaskErr.contains("Error Domain="))
        XCTAssertFalse(cancelTaskErr.contains("UserInfo="))

        // 4. removeTask
        vm.lastError = nil
        await vm.performRemoveTask(taskId: "task-2", client: client)
        let removeTaskErr = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(removeTaskErr.contains(expectedDescription))
        XCTAssertFalse(removeTaskErr.contains("Error Domain="))
        XCTAssertFalse(removeTaskErr.contains("UserInfo="))

        // 5. cancelUpload
        vm.lastError = nil
        await vm.performCancelUpload(taskId: "upload-1", client: client)
        let cancelUploadErr = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(cancelUploadErr.contains(expectedDescription))
        XCTAssertFalse(cancelUploadErr.contains("Error Domain="))
        XCTAssertFalse(cancelUploadErr.contains("UserInfo="))
        XCTAssertNil(vm.lastUploadError)

        // 6. removeUpload
        vm.lastError = nil
        await vm.performRemoveUpload(taskId: "upload-2", client: client)
        let removeUploadErr = try XCTUnwrap(vm.lastError)
        XCTAssertTrue(removeUploadErr.contains(expectedDescription))
        XCTAssertFalse(removeUploadErr.contains("Error Domain="))
        XCTAssertFalse(removeUploadErr.contains("UserInfo="))
        XCTAssertNil(vm.lastUploadError)
    }
}

private final class QuantizationMockURLProtocol: URLProtocol, @unchecked Sendable {
    private final class State: @unchecked Sendable {
        let lock = NSLock()
        var handler: (@Sendable (URLRequest) -> (Int, Data))?
        var error: Error?
        var requests: [(url: URL, body: Data?)] = []
    }

    private static let state = State()

    static func setHandler(_ handler: @escaping @Sendable (URLRequest) -> (Int, Data)) {
        state.lock.withLock {
            state.error = nil
            state.handler = handler
        }
    }

    static func setError(_ error: Error) {
        state.lock.withLock {
            state.handler = nil
            state.error = error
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
            state.error = nil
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
        let (handler, configuredError): ((@Sendable (URLRequest) -> (Int, Data))?, Error?) = Self.state.lock.withLock {
            Self.state.requests.append((url: url, body: body))
            return (Self.state.handler, Self.state.error)
        }
        if let configuredError {
            client?.urlProtocol(self, didFailWithError: configuredError)
            return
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
