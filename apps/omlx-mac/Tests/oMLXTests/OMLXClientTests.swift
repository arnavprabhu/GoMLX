import XCTest
@testable import oMLX

@MainActor
final class OMLXClientTests: XCTestCase {
    private var server: MockOMLXServer { MockOMLXURLProtocol.server }

    private func makeClient(apiKey: String? = nil) -> (OMLXClient, URLSession) {
        server.reset()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [MockOMLXURLProtocol.self]
        let session = URLSession(configuration: configuration)
        return (OMLXClient(port: 18177, apiKey: apiKey, session: session), session)
    }

    func testJSONGetRequestSetsAcceptWithoutContentType() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let payload = try JSONSerialization.data(withJSONObject: [
            "configured": false,
            "expose_tools": false,
            "connected_count": 0,
            "total_count": 0,
            "tools_count": 0,
            "servers": [],
            "tools": [],
        ])
        server.enqueue(status: 200, data: payload)

        let status = try await client.getMCPStatus()
        XCTAssertFalse(status.configured)
        XCTAssertFalse(status.exposeTools)
        XCTAssertEqual(status.connectedCount, 0)
        XCTAssertEqual(status.totalCount, 0)
        XCTAssertEqual(status.toolsCount, 0)
        XCTAssertEqual(status.servers, [])
        XCTAssertEqual(status.tools, [])

        let requests = server.recordedRequests()
        XCTAssertEqual(requests.count, 1)
        XCTAssertEqual(requests[0].method, "GET")
        XCTAssertEqual(requests[0].path, "/admin/api/mcp/status")
        XCTAssertEqual(requests[0].accept, "application/json")
        XCTAssertNil(requests[0].contentType)
        XCTAssertNil(requests[0].body)
    }

    func testJSONPostRequestSetsContentTypeAndEncodesBody() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let payload = try JSONSerialization.data(withJSONObject: [
            "success": true,
            "sub_key": [
                "key": "sk-sub-1",
                "name": "Laptop",
                "created_at": "2026-01-01T00:00:00Z",
            ],
        ])
        server.enqueue(status: 200, data: payload)

        let response = try await client.createSubKey(key: "sk-sub-1", name: "Laptop")
        XCTAssertTrue(response.success)
        XCTAssertEqual(response.subKey?.key, "sk-sub-1")
        XCTAssertEqual(response.subKey?.name, "Laptop")

        let requests = server.recordedRequests()
        XCTAssertEqual(requests.count, 1)
        XCTAssertEqual(requests[0].method, "POST")
        XCTAssertEqual(requests[0].path, "/admin/api/sub-keys")
        XCTAssertEqual(requests[0].accept, "application/json")
        XCTAssertEqual(requests[0].contentType, "application/json")
        let bodyData = try XCTUnwrap(requests[0].body)
        let bodyJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: bodyData) as? [String: String])
        XCTAssertEqual(bodyJSON, ["key": "sk-sub-1", "name": "Laptop"])
    }

    func testBinaryDownloadPreservesHeadersQueryTimeoutAndRawData() async throws {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let zipBytes = Data([0x50, 0x4B, 0x03, 0x04, 0x14, 0x00])
        server.enqueue(status: 200, data: zipBytes)

        let downloaded = try await client.downloadDiagnosticBundle(lines: 500, includeLogs: false)
        XCTAssertEqual(downloaded, zipBytes)

        let requests = server.recordedRequests()
        XCTAssertEqual(requests.count, 1)
        XCTAssertEqual(requests[0].method, "GET")
        XCTAssertEqual(requests[0].path, AdminAPI.diagnosticsBundle)
        XCTAssertEqual(requests[0].queryItems, [
            URLQueryItem(name: "lines", value: "500"),
            URLQueryItem(name: "include_logs", value: "false"),
        ])
        XCTAssertEqual(requests[0].accept, "application/zip")
        XCTAssertNil(requests[0].contentType)
        XCTAssertNil(requests[0].body)
        XCTAssertEqual(requests[0].timeoutInterval, 60)
    }

    func testJSONRequestWithBodyRetriesOnceAfter401Login() async throws {
        let (client, session) = makeClient(apiKey: "secret-key")
        defer { session.invalidateAndCancel() }

        let successPayload = try JSONSerialization.data(withJSONObject: ["success": true])
        server.enqueue(status: 401, data: Data("unauthorized".utf8))
        server.enqueue(status: 200, data: Data("{\"ok\":true}".utf8))
        server.enqueue(status: 200, data: successPayload)

        let response = try await client.deleteSubKey(key: "sk-sub-9")
        XCTAssertEqual(response.success, true)

        let requests = server.recordedRequests()
        XCTAssertEqual(requests.count, 3)

        XCTAssertEqual(requests[0].method, "DELETE")
        XCTAssertEqual(requests[0].path, "/admin/api/sub-keys")
        XCTAssertEqual(requests[0].accept, "application/json")
        XCTAssertEqual(requests[0].contentType, "application/json")

        XCTAssertEqual(requests[1].method, "POST")
        XCTAssertEqual(requests[1].path, "/admin/api/login")
        XCTAssertEqual(requests[1].contentType, "application/json")
        let loginBody = try XCTUnwrap(requests[1].body)
        let loginJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: loginBody) as? [String: Any])
        XCTAssertEqual(loginJSON["api_key"] as? String, "secret-key")
        XCTAssertEqual(loginJSON["remember"] as? Bool, true)

        XCTAssertEqual(requests[2].method, "DELETE")
        XCTAssertEqual(requests[2].path, "/admin/api/sub-keys")
        XCTAssertEqual(requests[2].accept, "application/json")
        XCTAssertEqual(requests[2].contentType, "application/json")
        let retryBody = try XCTUnwrap(requests[2].body)
        let retryJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: retryBody) as? [String: String])
        XCTAssertEqual(retryJSON, ["key": "sk-sub-9"])
    }

    func testBinaryDownloadRetriesOnceAfter401Login() async throws {
        let (client, session) = makeClient(apiKey: "secret-key")
        defer { session.invalidateAndCancel() }

        let zipBytes = Data([0x50, 0x4B, 0x05, 0x06])
        server.enqueue(status: 401, data: Data("unauthorized".utf8))
        server.enqueue(status: 200, data: Data("{\"ok\":true}".utf8))
        server.enqueue(status: 200, data: zipBytes)

        let downloaded = try await client.downloadDiagnosticBundle(lines: 100, includeLogs: true)
        XCTAssertEqual(downloaded, zipBytes)

        let requests = server.recordedRequests()
        XCTAssertEqual(requests.count, 3)
        XCTAssertEqual(requests[0].path, AdminAPI.diagnosticsBundle)
        XCTAssertEqual(requests[1].path, "/admin/api/login")
        XCTAssertEqual(requests[2].path, AdminAPI.diagnosticsBundle)
        XCTAssertEqual(requests[2].accept, "application/zip")
        XCTAssertNil(requests[2].contentType)
    }

    func testMissingOrEmptyApiKeyThrowsUnauthenticatedWithoutLogin() async {
        for apiKey in [nil, ""] as [String?] {
            let (client, session) = makeClient(apiKey: apiKey)
            defer { session.invalidateAndCancel() }

            server.enqueue(status: 401, data: Data("unauthorized".utf8))

            do {
                _ = try await client.getMCPStatus()
                XCTFail("Expected OMLXClientError.unauthenticated for apiKey=\(String(describing: apiKey))")
            } catch OMLXClientError.unauthenticated {
                // Expected
            } catch {
                XCTFail("Unexpected error: \(error)")
            }

            XCTAssertEqual(server.recordedRequests().map(\.path), ["/admin/api/mcp/status"])
        }
    }

    func testSecond401AfterLoginThrowsHTTPErrorWithoutLooping() async {
        let (client, session) = makeClient(apiKey: "secret-key")
        defer { session.invalidateAndCancel() }

        server.enqueue(status: 401, data: Data("expired".utf8))
        server.enqueue(status: 200, data: Data("{\"ok\":true}".utf8))
        server.enqueue(status: 401, data: Data("still unauthorized".utf8))

        do {
            _ = try await client.getMCPStatus()
            XCTFail("Expected OMLXClientError.http(status: 401, ...)")
        } catch let OMLXClientError.http(status, body) {
            XCTAssertEqual(status, 401)
            XCTAssertEqual(body, "still unauthorized")
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        XCTAssertEqual(
            server.recordedRequests().map(\.path),
            ["/admin/api/mcp/status", "/admin/api/login", "/admin/api/mcp/status"]
        )
    }

    func testLogin401DoesNotRecurse() async {
        let (client, session) = makeClient(apiKey: "wrong-key")
        defer { session.invalidateAndCancel() }

        server.enqueue(status: 401, data: Data("unauthorized".utf8))
        server.enqueue(status: 401, data: Data("bad api key".utf8))

        do {
            _ = try await client.getMCPStatus()
            XCTFail("Expected OMLXClientError.http(status: 401, ...)")
        } catch let OMLXClientError.http(status, body) {
            XCTAssertEqual(status, 401)
            XCTAssertEqual(body, "bad api key")
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        XCTAssertEqual(
            server.recordedRequests().map(\.path),
            ["/admin/api/mcp/status", "/admin/api/login"]
        )
    }

    func testNon2xxResponsesMapToHTTPErrorForJSONAndBinary() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        server.enqueue(status: 500, data: Data("internal error".utf8))
        do {
            _ = try await client.getMCPStatus()
            XCTFail("Expected OMLXClientError.http(status: 500, ...)")
        } catch let OMLXClientError.http(status, body) {
            XCTAssertEqual(status, 500)
            XCTAssertEqual(body, "internal error")
        } catch {
            XCTFail("Unexpected error: \(error)")
        }

        server.enqueue(status: 404, data: Data("bundle missing".utf8))
        do {
            _ = try await client.downloadDiagnosticBundle()
            XCTFail("Expected OMLXClientError.http(status: 404, ...)")
        } catch let OMLXClientError.http(status, body) {
            XCTAssertEqual(status, 404)
            XCTAssertEqual(body, "bundle missing")
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }
}

private struct RecordedRequest: Sendable {
    let method: String?
    let path: String?
    let queryItems: [URLQueryItem]
    let accept: String?
    let contentType: String?
    let body: Data?
    let timeoutInterval: TimeInterval
}

private final class MockOMLXServer: @unchecked Sendable {
    private let lock = NSLock()
    private var responses: [(Int, Data)] = []
    private var requests: [RecordedRequest] = []

    func reset() {
        lock.withLock {
            responses.removeAll()
            requests.removeAll()
        }
    }

    func enqueue(status: Int, data: Data) {
        lock.withLock {
            responses.append((status, data))
        }
    }

    func recordedRequests() -> [RecordedRequest] {
        lock.withLock { requests }
    }

    func respond(to request: URLRequest) throws -> (Int, Data) {
        let body = try readRequestBody(request)
        let components = request.url.flatMap { URLComponents(url: $0, resolvingAgainstBaseURL: false) }
        let recorded = RecordedRequest(
            method: request.httpMethod,
            path: components?.path,
            queryItems: components?.queryItems ?? [],
            accept: request.value(forHTTPHeaderField: "Accept"),
            contentType: request.value(forHTTPHeaderField: "Content-Type"),
            body: body,
            timeoutInterval: request.timeoutInterval
        )

        return lock.withLock {
            requests.append(recorded)
            if responses.isEmpty {
                return (500, Data("no queued response".utf8))
            }
            return responses.removeFirst()
        }
    }

    private func readRequestBody(_ request: URLRequest) throws -> Data? {
        if let data = request.httpBody { return data }
        guard let stream = request.httpBodyStream else { return nil }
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

private final class MockOMLXURLProtocol: URLProtocol, @unchecked Sendable {
    static let server = MockOMLXServer()

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "127.0.0.1" && request.url?.port == 18177
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        do {
            let (status, data) = try Self.server.respond(to: request)
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: status,
                httpVersion: nil,
                headerFields: nil
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}
