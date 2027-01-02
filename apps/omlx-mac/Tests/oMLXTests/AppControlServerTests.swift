import Darwin
import Foundation
import XCTest
@testable import oMLX

@MainActor
private final class StubAppControlHandler: AppControlHandling {
    var responses: [AppControlServer.Command: AppControlServer.Response] = [:]
    var receivedCommands: [AppControlServer.Command] = []

    func handleAppControl(_ command: AppControlServer.Command) async -> AppControlServer.Response {
        receivedCommands.append(command)
        return responses[command] ?? .failure(
            status: "error",
            state: .stopped,
            server: nil,
            message: "Unexpected command: \(command.rawValue)"
        )
    }
}

private struct DecodedControlResponse: Decodable, Sendable {
    let ok: Bool
    let status: String
    let state: String
    let pid: Int32?
    let host: String
    let port: Int
    let message: String?
}

@MainActor
final class AppControlServerTests: XCTestCase {

    func testResponseSuccessIncludesFailedStateMessageInEncodedJSON() throws {
        let response = AppControlServer.Response.success(
            status: "ok",
            state: .failed(message: "Port 8000 in use"),
            server: nil
        )

        let data = try JSONEncoder().encode(response)
        let decoded = try JSONDecoder().decode(DecodedControlResponse.self, from: data)
        XCTAssertTrue(decoded.ok)
        XCTAssertEqual(decoded.status, "ok")
        XCTAssertEqual(decoded.state, "failed")
        XCTAssertEqual(decoded.message, "Port 8000 in use")
    }

    func testResponseSuccessOmitsMessageForRunningStateAndRespectsExplicitMessage() throws {
        let running = AppControlServer.Response.success(
            status: "ok",
            state: .running(pid: 4242),
            server: nil
        )
        let runningDecoded = try JSONDecoder().decode(
            DecodedControlResponse.self,
            from: JSONEncoder().encode(running)
        )
        XCTAssertEqual(runningDecoded.state, "running")
        XCTAssertNil(runningDecoded.message)

        let explicit = AppControlServer.Response.success(
            status: "ok",
            state: .failed(message: "internal reason"),
            server: nil,
            message: "explicit message"
        )
        let explicitDecoded = try JSONDecoder().decode(
            DecodedControlResponse.self,
            from: JSONEncoder().encode(explicit)
        )
        XCTAssertEqual(explicitDecoded.state, "failed")
        XCTAssertEqual(explicitDecoded.message, "explicit message")
    }

    func testSocketStatusForwardsFailedStateMessage() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appending(path: "omlx-ctl-\(UUID().uuidString.prefix(8))", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let socketURL = tempDir.appending(path: "c.sock", directoryHint: .notDirectory)
        let handler = StubAppControlHandler()
        handler.responses[.status] = .success(
            status: "ok",
            state: .failed(message: "spawn failed: python not found"),
            server: nil
        )

        let controlServer = AppControlServer(socketURL: socketURL)
        controlServer.handler = handler
        try controlServer.start()
        defer { controlServer.stop() }

        let path = socketURL.path
        let rawReply = try await Task.detached(priority: .userInitiated) {
            try Self.sendControlCommand(socketPath: path, command: "status")
        }.value

        let decoded = try JSONDecoder().decode(DecodedControlResponse.self, from: rawReply)
        XCTAssertTrue(decoded.ok)
        XCTAssertEqual(decoded.status, "ok")
        XCTAssertEqual(decoded.state, "failed")
        XCTAssertEqual(decoded.message, "spawn failed: python not found")
        XCTAssertEqual(handler.receivedCommands, [.status])
    }

    func testHandleAppControlStatusWithoutServerReturnsUnavailable() async throws {
        let response = await AppDelegate.handleAppControl(.status, server: nil)
        let decoded = try JSONDecoder().decode(
            DecodedControlResponse.self,
            from: JSONEncoder().encode(response)
        )
        XCTAssertFalse(decoded.ok)
        XCTAssertEqual(decoded.status, "unavailable")
        XCTAssertEqual(decoded.state, "stopped")
        XCTAssertNotNil(decoded.message)
    }

    func testHandleAppControlStatusForwardsServerFailedMessage() async throws {
        let tempBase = FileManager.default.temporaryDirectory
            .appending(path: "omlx-ctl-srv-\(UUID().uuidString.prefix(8))", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: tempBase, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempBase) }

        let port = Self.findFreePort()
        XCTAssertGreaterThan(port, 0)

        let runtime = PythonRuntime(
            executable: URL(filePath: "/nonexistent/omlx-test-python", directoryHint: .notDirectory),
            homebrewPaths: [],
            pythonPath: [],
            pythonHome: nil,
            isBundled: false
        )
        let server = ServerProcess(
            runtime: runtime,
            bindAddress: "127.0.0.1",
            port: port,
            basePath: tempBase
        )

        let startResponse = await AppDelegate.handleAppControl(.start, server: server)
        XCTAssertFalse(startResponse.ok)

        let statusResponse = await AppDelegate.handleAppControl(.status, server: server)
        let decoded = try JSONDecoder().decode(
            DecodedControlResponse.self,
            from: JSONEncoder().encode(statusResponse)
        )
        XCTAssertTrue(decoded.ok)
        XCTAssertEqual(decoded.status, "ok")
        XCTAssertEqual(decoded.state, "failed")
        let message = try XCTUnwrap(decoded.message)
        XCTAssertTrue(message.contains("spawn failed:"), "Expected spawn failure message, got: \(message)")
    }

    private nonisolated static func sendControlCommand(
        socketPath: String,
        command: String
    ) throws -> Data {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw POSIXError(.init(rawValue: errno) ?? .EIO)
        }
        defer { close(fd) }

        var tv = timeval(tv_sec: 5, tv_usec: 0)
        _ = withUnsafePointer(to: &tv) { ptr in
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, ptr, socklen_t(MemoryLayout<timeval>.size))
        }
        _ = withUnsafePointer(to: &tv) { ptr in
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, ptr, socklen_t(MemoryLayout<timeval>.size))
        }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let maxPath = MemoryLayout.size(ofValue: addr.sun_path)
        guard socketPath.utf8.count < maxPath else {
            throw POSIXError(.ENAMETOOLONG)
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { rawBuffer in
            let raw = rawBuffer.baseAddress!.assumingMemoryBound(to: CChar.self)
            _ = socketPath.withCString { cstr in
                strncpy(raw, cstr, maxPath - 1)
            }
        }

        let connectResult = withUnsafePointer(to: &addr) { ptr -> Int32 in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard connectResult == 0 else {
            throw POSIXError(.init(rawValue: errno) ?? .EIO)
        }

        let payload = Data("{\"command\":\"\(command)\"}\n".utf8)
        let written = payload.withUnsafeBytes {
            Darwin.write(fd, $0.baseAddress, payload.count)
        }
        guard written == payload.count else {
            throw POSIXError(.init(rawValue: errno) ?? .EIO)
        }

        var out = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while true {
            let n = Darwin.read(fd, &buffer, buffer.count)
            if n <= 0 { break }
            if let newline = buffer[..<n].firstIndex(of: 10) {
                out.append(contentsOf: buffer[..<newline])
                break
            }
            out.append(buffer, count: n)
        }
        return out
    }

    private nonisolated static func findFreePort() -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return 0 }
        defer { close(fd) }

        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")

        let size = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, size)
            }
        }
        guard bound == 0 else { return 0 }

        var picked = sockaddr_in()
        var pickedSize = socklen_t(MemoryLayout<sockaddr_in>.size)
        let got = withUnsafeMutablePointer(to: &picked) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { ptr in
                Darwin.getsockname(fd, ptr, &pickedSize)
            }
        }
        guard got == 0 else { return 0 }
        return Int(UInt16(bigEndian: picked.sin_port))
    }
}
