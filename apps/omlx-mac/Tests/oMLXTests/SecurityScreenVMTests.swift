import XCTest
@testable import oMLX

@MainActor
final class SecurityScreenVMTests: XCTestCase {
    private var server: SecuritySettingsServer { SecuritySettingsURLProtocol.server }

    private func makeClient() -> (OMLXClient, URLSession) {
        server.reset()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [SecuritySettingsURLProtocol.self]
        let session = URLSession(configuration: configuration)
        return (OMLXClient(port: 18166, session: session), session)
    }

    func testLoopbackBindHostDetectionMatchesServerRules() {
        for host in [
            "127.0.0.1",
            "127.0.1.1",
            "localhost",
            "LOCALHOST.",
            "::1",
            "0:0:0:0:0:0:0:1",
            "::ffff:127.0.0.1",
            "127.0.0.1, ::1",
            "localhost,127.0.0.1",
        ] {
            XCTAssertTrue(SecurityScreenVM.isLoopbackBind(host), "expected loopback for \(host)")
        }

        for host in [
            "",
            "   ",
            "0.0.0.0",
            "::",
            "192.168.1.10",
            "10.0.0.5",
            "127.0.0.1,0.0.0.0",
            "example.local",
        ] {
            XCTAssertFalse(SecurityScreenVM.isLoopbackBind(host), "expected non-loopback for \(host)")
        }
    }

    func testLoadDerivesIsLoopbackBindHostFromServerHost() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        server.setServerHost("0.0.0.0")
        let vm = SecurityScreenVM()
        await vm.load(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertFalse(vm.isLoopbackBindHost)

        server.setServerHost("127.0.0.1")
        await vm.load(client: client)
        XCTAssertNil(vm.lastError)
        XCTAssertTrue(vm.isLoopbackBindHost)
    }

    func testSetSkipApiKeyVerificationRollsBackOnFailure() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let vm = SecurityScreenVM()
        await vm.load(client: client)
        XCTAssertFalse(vm.skipApiKeyVerification)

        server.setRejectSaves(true)
        await vm.setSkipApiKeyVerification(true, client: client)
        XCTAssertFalse(vm.skipApiKeyVerification)
        XCTAssertNotNil(vm.lastError)

        server.setRejectSaves(false)
        await vm.setSkipApiKeyVerification(true, client: client)
        XCTAssertTrue(vm.skipApiKeyVerification)
        XCTAssertNil(vm.lastError)

        await vm.setSkipApiKeyVerification(false, client: client)
        XCTAssertFalse(vm.skipApiKeyVerification)
        XCTAssertNil(vm.lastError)
    }

    func testDeleteSubKeyTracksInFlightRevocationAndClearsOnCompletion() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let targetKey = "sk-omlx-sub-1234"
        server.setSubKeys([
            ["key": targetKey, "name": "Laptop", "created_at": "2026-01-01T00:00:00Z"],
        ])
        let vm = SecurityScreenVM()
        await vm.load(client: client)
        XCTAssertEqual(vm.subKeys.map(\.key), [targetKey])

        let deleteStarted = expectation(description: "delete request started")
        server.holdNextDelete(started: deleteStarted)

        let task = Task {
            await vm.deleteSubKey(key: targetKey, client: client)
        }
        await fulfillment(of: [deleteStarted], timeout: 2.0)
        XCTAssertTrue(vm.revokingSubKeys.contains(targetKey))

        server.finishHeldDelete()
        await task.value

        XCTAssertFalse(vm.revokingSubKeys.contains(targetKey))
        XCTAssertTrue(vm.subKeys.isEmpty)
        XCTAssertNil(vm.lastError)
    }

    func testSubKeyDisplayLabelUsesNameOrMaskedKey() {
        let named = SubKeyDTO(key: "sk-omlx-sub-9f2a", name: "Claude Code on laptop", createdAt: "")
        XCTAssertEqual(SecurityScreenVM.subKeyDisplayLabel(named), "Claude Code on laptop")

        let unnamed = SubKeyDTO(key: "sk-omlx-sub-9f2a", name: "   ", createdAt: "")
        XCTAssertEqual(SecurityScreenVM.subKeyDisplayLabel(unnamed), "sk-o…9f2a")

        let shortKey = SubKeyDTO(key: "abcd12", name: "", createdAt: "")
        XCTAssertEqual(SecurityScreenVM.subKeyDisplayLabel(shortKey), "…cd12")
    }
}

private final class SecuritySettingsServer: @unchecked Sendable {
    private let lock = NSLock()
    private var host = "127.0.0.1"
    private var skipApiKeyVerification = false
    private var subKeys: [[String: Any]] = []
    private var rejectSaves = false
    private var deleteStarted: XCTestExpectation?
    private var heldDelete: (@Sendable () -> Void)?

    func reset() {
        lock.withLock {
            host = "127.0.0.1"
            skipApiKeyVerification = false
            subKeys = []
            rejectSaves = false
            deleteStarted = nil
            heldDelete = nil
        }
    }

    func setServerHost(_ newHost: String) {
        lock.withLock { host = newHost }
    }

    func setRejectSaves(_ reject: Bool) {
        lock.withLock { rejectSaves = reject }
    }

    func setSubKeys(_ keys: [[String: Any]]) {
        lock.withLock { subKeys = keys }
    }

    func holdNextDelete(started: XCTestExpectation) {
        lock.withLock { deleteStarted = started }
    }

    func finishHeldDelete() {
        let completion = lock.withLock {
            let next = heldDelete
            heldDelete = nil
            return next
        }
        completion?()
    }

    func respond(to request: URLRequest, completion: @escaping @Sendable (Int, Data) -> Void) throws {
        lock.lock()
        defer { lock.unlock() }

        var status = 200
        var body: [String: Any] = [:]

        switch (request.httpMethod, request.url?.path) {
        case ("GET", "/admin/api/global-settings"):
            body = [
                "server": [
                    "host": host,
                    "port": 8000,
                    "log_level": "INFO",
                    "server_aliases": [String](),
                ],
                "auth": [
                    "api_key_set": true,
                    "skip_api_key_verification": skipApiKeyVerification,
                    "allow_unauthenticated_inference": false,
                    "sub_keys": subKeys,
                ],
            ]
        case ("POST", "/admin/api/global-settings"):
            if rejectSaves {
                status = 400
                body = ["detail": "API key verification cannot be skipped on non-loopback host"]
            } else {
                let patch = try JSONSerialization.jsonObject(with: requestBody(request)) as? [String: Any] ?? [:]
                if let skip = patch["skip_api_key_verification"] as? Bool {
                    skipApiKeyVerification = skip
                }
                body = ["success": true]
            }
        case ("DELETE", "/admin/api/sub-keys"):
            let payload = try JSONSerialization.jsonObject(with: requestBody(request)) as? [String: Any] ?? [:]
            if let key = payload["key"] as? String {
                subKeys.removeAll { ($0["key"] as? String) == key }
            }
            body = ["success": true]
        default:
            status = 404
            body = ["detail": "Not found"]
        }

        let data = try JSONSerialization.data(withJSONObject: body)
        if request.httpMethod == "DELETE", let started = deleteStarted {
            deleteStarted = nil
            let responseStatus = status
            heldDelete = { completion(responseStatus, data) }
            started.fulfill()
        } else {
            completion(status, data)
        }
    }

    private func requestBody(_ request: URLRequest) throws -> Data {
        if let data = request.httpBody { return data }
        let stream = try XCTUnwrap(request.httpBodyStream)
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 1024)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count < 0 { throw stream.streamError ?? URLError(.cannotDecodeRawData) }
            if count == 0 { break }
            data.append(contentsOf: buffer.prefix(count))
        }
        return data
    }
}

private final class SecuritySettingsURLProtocol: URLProtocol, @unchecked Sendable {
    static let server = SecuritySettingsServer()

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "127.0.0.1" && request.url?.port == 18166
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        do {
            try Self.server.respond(to: request) { [self] status, data in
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
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}
