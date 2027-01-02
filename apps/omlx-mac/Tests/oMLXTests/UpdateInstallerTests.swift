import Darwin
import XCTest
@testable import oMLX

final class UpdateInstallerTests: XCTestCase {
    private var temporaryDirectory: URL!

    override func setUpWithError() throws {
        temporaryDirectory = FileManager.default.temporaryDirectory
            .appending(path: "omlx update $HOME \"quoted\" \(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(
            at: temporaryDirectory,
            withIntermediateDirectories: true
        )
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: temporaryDirectory)
    }

    func testWorkerRequestPreservesPathsWithoutShellParsing() throws {
        let live = temporaryDirectory.appending(path: "oMLX.app", directoryHint: .checkFileSystem)
        let staged = temporaryDirectory.appending(
            path: UpdateInstaller.stagedAppName,
            directoryHint: .checkFileSystem
        )

        let request = try XCTUnwrap(UpdateInstaller.workerRequest(from: [
            "/Applications/oMLX.app/Contents/MacOS/oMLX",
            UpdateInstaller.workerModeArgument,
            "1234",
            live.path,
            staged.path,
        ]))

        XCTAssertEqual(request.parentPID, 1234)
        XCTAssertEqual(request.liveApp, live.standardizedFileURL)
        XCTAssertEqual(request.stagedApp, staged.standardizedFileURL)
    }

    func testAtomicSwapExchangesCompleteBundles() throws {
        let live = try makeBundle(name: "oMLX.app", marker: "old")
        let staged = try makeBundle(
            name: UpdateInstaller.stagedAppName,
            marker: "new"
        )

        try UpdateInstaller.atomicSwap(liveApp: live, stagedApp: staged)

        XCTAssertEqual(try marker(in: live), "new")
        XCTAssertEqual(try marker(in: staged), "old")
    }

    func testAtomicSwapFailureLeavesLiveBundleUntouched() throws {
        let live = try makeBundle(name: "oMLX.app", marker: "old")
        let missingStaged = temporaryDirectory.appending(
            path: UpdateInstaller.stagedAppName,
            directoryHint: .checkFileSystem
        )

        XCTAssertThrowsError(
            try UpdateInstaller.atomicSwap(
                liveApp: live,
                stagedApp: missingStaged
            )
        )
        XCTAssertEqual(try marker(in: live), "old")
        XCTAssertFalse(FileManager.default.fileExists(atPath: missingStaged.path))
    }

    func testWaitForProcessExitObservesIndependentProcess() throws {
        let process = Process()
        process.executableURL = URL(filePath: "/bin/sleep", directoryHint: .notDirectory)
        process.arguments = ["0.2"]
        try process.run()

        XCTAssertTrue(
            UpdateInstaller.waitForProcessExit(
                process.processIdentifier,
                timeout: 2
            )
        )
    }

    func testRunProcessDrainsBothPipesBeforeExit() throws {
        let byteCount = 262_144
        let script = #"""
        alarm 5;
        print STDERR "e" x $ARGV[0];
        print "o" x $ARGV[0];
        exit 23;
        """#
        let result = try UpdateInstaller.runProcess(
            "/usr/bin/perl",
            arguments: ["-e", script, String(byteCount)]
        )

        XCTAssertEqual(result.status, 23)
        XCTAssertTrue(result.stdout == String(repeating: "o", count: byteCount))
        XCTAssertTrue(result.stderr == String(repeating: "e", count: byteCount))
    }

    private func makeBundle(name: String, marker: String) throws -> URL {
        let bundle = temporaryDirectory.appending(path: name, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(
            at: bundle,
            withIntermediateDirectories: true
        )
        try Data(marker.utf8).write(to: bundle.appending(path: "marker", directoryHint: .notDirectory))
        return bundle
    }

    private func marker(in bundle: URL) throws -> String {
        try String(
            contentsOf: bundle.appending(path: "marker", directoryHint: .notDirectory),
            encoding: .utf8
        )
    }
}
