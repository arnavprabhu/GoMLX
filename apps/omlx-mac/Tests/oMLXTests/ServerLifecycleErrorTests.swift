import Foundation
import XCTest
@testable import oMLX

@MainActor
final class ServerLifecycleErrorTests: XCTestCase {

    nonisolated override func tearDown() {
        PrefillLendingStubURLProtocol.reset()
        super.tearDown()
    }

    private func makeTempBasePath() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "oMLX-lifecycle-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock {
            try? FileManager.default.removeItem(at: dir)
        }
        return dir
    }

    private func makeServerProcess(port: Int, basePath: URL) -> ServerProcess {
        let runtime = PythonRuntime(
            executable: URL(filePath: "/usr/bin/false", directoryHint: .notDirectory),
            homebrewPaths: [],
            pythonPath: [],
            pythonHome: nil,
            isBundled: false
        )
        return ServerProcess(
            runtime: runtime,
            bindAddress: "127.0.0.1",
            port: port,
            basePath: basePath
        )
    }

    private func makeServices(port: Int, basePath: URL) -> (AppServices, ServerProcess) {
        let proc = makeServerProcess(port: port, basePath: basePath)
        var config = AppConfig.default
        config.basePath = basePath.path
        config.port = port
        return (AppServices(config: config, server: proc), proc)
    }

    private func makeClient() -> (OMLXClient, URLSession) {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [PrefillLendingStubURLProtocol.self]
        let session = URLSession(configuration: cfg)
        return (OMLXClient(host: "127.0.0.1", port: 18165, apiKey: nil, session: session), session)
    }

    func testHeroStartFailureSurfacesErrorAndClearsStaleErrorOnRetry() throws {
        let basePath = try makeTempBasePath()
        let (services, proc) = makeServices(port: 0, basePath: basePath)
        services.serverActionError = "Stale failure"

        ServerHeroCard.performStart(services: services)

        XCTAssertEqual(
            services.serverActionError,
            ServerProcess.StartError.invalidPort.omlxDescription
        )

        let noServerServices = AppServices(server: nil)
        noServerServices.serverActionError = "Stale failure"
        ServerHeroCard.performStart(services: noServerServices)
        XCTAssertNil(noServerServices.serverActionError)
        withExtendedLifetime(proc) {}
    }

    func testHeroRestartWithoutViewModelSurfacesErrorAndClearsStaleError() async throws {
        let basePath = try makeTempBasePath()
        let (services, proc) = makeServices(port: 0, basePath: basePath)

        await ServerHeroCard.performRestart(services: services)

        XCTAssertEqual(
            services.serverActionError,
            ServerProcess.StartError.invalidPort.omlxDescription
        )

        let noServerServices = AppServices(server: nil)
        noServerServices.serverActionError = "Stale restart failure"
        await ServerHeroCard.performRestart(services: noServerServices)
        XCTAssertNil(noServerServices.serverActionError)
        withExtendedLifetime(proc) {}
    }

    func testServerActionErrorClearsAutomaticallyWhenServerBecomesRunning() throws {
        let basePath = try makeTempBasePath()
        let (services, proc) = makeServices(port: 0, basePath: basePath)

        ServerHeroCard.performStart(services: services)
        XCTAssertEqual(
            services.serverActionError,
            ServerProcess.StartError.invalidPort.omlxDescription
        )

        let adopted = proc.adoptExternal(PortConflict(pid: 999_999, isOMLX: true))
        XCTAssertTrue(adopted)
        XCTAssertEqual(services.serverState, .running(pid: 999_999))
        XCTAssertNil(services.serverActionError)
    }

    func testPrefillLendingStopFailurePreservesBannerAndClearsOnRetrySuccess() async {
        let (client, session) = makeClient()
        defer { session.invalidateAndCancel() }

        let active = PrefillLendingDTO(
            active: true,
            host: "studio.local",
            model: "mlx-community/Qwen3",
            layers: 16,
            activeGib: 4.5
        )

        PrefillLendingStubURLProtocol.setHandler { _ in
            (503, Data("helper busy".utf8))
        }
        let failed = await PrefillLendingBanner.performStop(client: client, currentLending: active)
        XCTAssertEqual(failed.lending, active)
        XCTAssertEqual(failed.stopError, "HTTP 503: helper busy")

        PrefillLendingStubURLProtocol.setHandler { _ in
            (200, Data(#"{"active":false}"#.utf8))
        }
        let succeeded = await PrefillLendingBanner.performStop(
            client: client,
            currentLending: failed.lending
        )
        XCTAssertNil(succeeded.lending)
        XCTAssertNil(succeeded.stopError)
    }

    func testPrefillLendingPollClearsStopErrorWhenInactive() {
        let active = PrefillLendingDTO(
            active: true,
            host: "studio.local",
            model: "mlx-community/Qwen3",
            layers: 16,
            activeGib: 4.5
        )

        let stillActive = PrefillLendingBanner.reconcilePoll(
            active,
            currentError: "HTTP 503: helper busy"
        )
        XCTAssertEqual(stillActive.lending, active)
        XCTAssertEqual(stillActive.stopError, "HTTP 503: helper busy")

        let inactiveDTO = PrefillLendingDTO(active: false)
        let inactive = PrefillLendingBanner.reconcilePoll(
            inactiveDTO,
            currentError: "HTTP 503: helper busy"
        )
        XCTAssertEqual(inactive.lending, inactiveDTO)
        XCTAssertNil(inactive.stopError)

        let missing = PrefillLendingBanner.reconcilePoll(
            nil,
            currentError: "HTTP 503: helper busy"
        )
        XCTAssertNil(missing.lending)
        XCTAssertNil(missing.stopError)
    }
}

private final class PrefillLendingStubURLProtocol: URLProtocol, @unchecked Sendable {
    private final class State: @unchecked Sendable {
        let lock = NSLock()
        var handler: (@Sendable (URLRequest) -> (Int, Data))?
    }

    private static let state = State()

    static func setHandler(_ handler: @escaping @Sendable (URLRequest) -> (Int, Data)) {
        state.lock.withLock {
            state.handler = handler
        }
    }

    static func reset() {
        state.lock.withLock {
            state.handler = nil
        }
    }

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "127.0.0.1" && request.url?.port == 18165
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }
        let handler: (@Sendable (URLRequest) -> (Int, Data))? = Self.state.lock.withLock {
            Self.state.handler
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
