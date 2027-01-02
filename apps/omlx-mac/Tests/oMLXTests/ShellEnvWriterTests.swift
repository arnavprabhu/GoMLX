import XCTest
@testable import oMLX

final class ShellEnvWriterTests: XCTestCase {
    private var tempHome: URL!
    private var oldPath: String?

    override func setUpWithError() throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "ShellEnvWriterTests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        tempHome = dir
        oldPath = getenv("PATH").map { String(cString: $0) }
        ShellEnvWriter.homeOverrideForTests = dir
        ShellEnvWriter.shellOverrideForTests = "/bin/zsh"
        ShellEnvWriter.publicBinDirsOverrideForTests = []
        ShellEnvWriter.cliPathPrefsURLOverrideForTests = dir
            .appending(path: "prefs", directoryHint: .isDirectory)
            .appending(path: "cli-path-prefs.json", directoryHint: .notDirectory)
        setenv("PATH", "/usr/bin", 1)
    }

    override func tearDownWithError() throws {
        ShellEnvWriter.homeOverrideForTests = nil
        ShellEnvWriter.shellOverrideForTests = nil
        ShellEnvWriter.publicBinDirsOverrideForTests = nil
        ShellEnvWriter.cliPathPrefsURLOverrideForTests = nil
        if let oldPath {
            setenv("PATH", oldPath, 1)
        }
        if let tempHome {
            try? FileManager.default.removeItem(at: tempHome)
        }
    }

    func testEnsureCLIShimWritesExecutableWrapperWithoutEditingShellFiles() throws {
        let appURL = try makeFakeAppURL()

        let result = try ShellEnvWriter.ensureCLIShim(appBundleURL: appURL)

        let shim = tempHome
            .appending(path: ".omlx", directoryHint: .isDirectory)
            .appending(path: "bin", directoryHint: .isDirectory)
            .appending(path: "omlx", directoryHint: .notDirectory)
        XCTAssertTrue(FileManager.default.isExecutableFile(atPath: shim.path))
        let shimText = try String(contentsOf: shim, encoding: .utf8)
        XCTAssertTrue(shimText.contains("Contents/MacOS/omlx-cli"))
        XCTAssertTrue(shimText.contains("exec "))

        let zshrc = tempHome.appending(path: ".zshrc", directoryHint: .notDirectory)
        XCTAssertFalse(FileManager.default.fileExists(atPath: zshrc.path))
        if case .needsShellPathPrompt = result {
            // Expected: rc edits require an explicit prompt now.
        } else {
            XCTFail("Expected shell PATH prompt when no public bin dir is available")
        }
    }

    /// #2680 — the coordinator probes ~/.omlx/bin/omlx-cluster-python before
    /// anything else. Nothing shipped it, so a peer with the app installed
    /// failed every discovery candidate and was reported as "worker runtime is
    /// not installed".
    func testEnsureCLIShimAlsoPublishesTheClusterInterpreter() throws {
        let appURL = try makeFakeAppURL()

        try ShellEnvWriter.ensureCLIShim(appBundleURL: appURL)

        let shim = tempHome
            .appending(path: ".omlx", directoryHint: .isDirectory)
            .appending(path: "bin", directoryHint: .isDirectory)
            .appending(path: "omlx-cluster-python", directoryHint: .notDirectory)
        XCTAssertTrue(FileManager.default.isExecutableFile(atPath: shim.path))
        let shimText = try String(contentsOf: shim, encoding: .utf8)
        XCTAssertTrue(shimText.contains("Contents/MacOS/omlx-cluster-python"))
        XCTAssertTrue(shimText.contains("\"$@\""))
        // It must not be the CLI launcher: that one forces -m omlx.cli and can
        // never answer `-c 'import omlx'`.
        XCTAssertFalse(shimText.contains("MacOS/omlx-cli"))
    }

    func testClusterInterpreterShimForwardsArgumentsVerbatim() throws {
        let appURL = try makeFakeAppURL()
        let output = tempHome.appending(path: "cluster-python-args.txt", directoryHint: .notDirectory)
        let wrapper = appURL
            .appending(path: "Contents", directoryHint: .isDirectory)
            .appending(path: "MacOS", directoryHint: .isDirectory)
            .appending(path: "omlx-cluster-python", directoryHint: .notDirectory)
        try """
        #!/bin/sh
        printf "%s" "$*" > \(shellQuote(output.path))
        """.write(to: wrapper, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: wrapper.path
        )

        try ShellEnvWriter.ensureCLIShim(appBundleURL: appURL)

        let shim = tempHome
            .appending(path: ".omlx", directoryHint: .isDirectory)
            .appending(path: "bin", directoryHint: .isDirectory)
            .appending(path: "omlx-cluster-python", directoryHint: .notDirectory)
        let process = Process()
        process.executableURL = shim
        process.arguments = ["-c", "import omlx"]
        process.environment = ["HOME": tempHome.path, "PATH": "/usr/bin:/bin"]
        try process.run()
        process.waitUntilExit()

        XCTAssertEqual(process.terminationStatus, 0)
        XCTAssertEqual(
            try String(contentsOf: output, encoding: .utf8),
            "-c import omlx"
        )
    }

    /// An older bundle has no cluster wrapper; installing the CLI shim must
    /// still succeed rather than throwing the whole app launch.
    func testMissingClusterInterpreterDoesNotBlockCLIShimInstall() throws {
        let appURL = try makeFakeAppURL(includeClusterPython: false)

        try ShellEnvWriter.ensureCLIShim(appBundleURL: appURL)

        let bin = tempHome
            .appending(path: ".omlx", directoryHint: .isDirectory)
            .appending(path: "bin", directoryHint: .isDirectory)
        XCTAssertTrue(
            FileManager.default.isExecutableFile(
                atPath: bin.appending(path: "omlx", directoryHint: .notDirectory).path
            )
        )
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: bin.appending(path: "omlx-cluster-python", directoryHint: .notDirectory).path
            )
        )
    }

    /// #4341: shared bin dirs such as /opt/homebrew/bin belong to package
    /// managers, so a writable one on PATH must stay untouched.
    func testEnsureCLIShimNeverWritesToPublicBin() throws {
        let publicBin = tempHome.appending(path: "public-bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: publicBin, withIntermediateDirectories: true)
        ShellEnvWriter.publicBinDirsOverrideForTests = [publicBin]
        setenv("PATH", "\(publicBin.path):/usr/bin", 1)

        let result = try ShellEnvWriter.ensureCLIShim(appBundleURL: try makeFakeAppURL())

        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: publicBin.path), [])
        XCTAssertEqual(result, .needsShellPathPrompt(reason: ""))
        XCTAssertFalse(FileManager.default.fileExists(atPath: tempHome.appending(path: ".zshrc", directoryHint: .notDirectory).path))
    }

    /// A Homebrew cask `binary` stanza links the bundle CLI into Homebrew's
    /// bin. A GUI launch does not see that dir on PATH, but must not prompt.
    func testEnsureCLIShimAcceptsCaskLinkToBundleCLI() throws {
        let publicBin = tempHome.appending(path: "public-bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: publicBin, withIntermediateDirectories: true)
        ShellEnvWriter.publicBinDirsOverrideForTests = [publicBin]
        let appURL = try makeFakeAppURL()
        let caskLink = publicBin.appending(path: "omlx", directoryHint: .notDirectory)
        try FileManager.default.createSymbolicLink(
            at: caskLink,
            withDestinationURL: appURL.appending(path: "Contents/MacOS/omlx-cli", directoryHint: .notDirectory)
        )

        let result = try ShellEnvWriter.ensureCLIShim(appBundleURL: appURL)
        try ShellEnvWriter.removeLegacyPublicLink(atPath: caskLink.path)

        XCTAssertEqual(result, .publicCommandReady(path: caskLink.path))
        XCTAssertNotNil(try? FileManager.default.destinationOfSymbolicLink(atPath: caskLink.path))
    }

    /// Older app versions linked the shim into a shared bin dir. The link is
    /// reported for a prompt and removed only on request.
    func testLegacyPublicLinkIsReportedAndRemovedOnRequest() throws {
        let publicBin = tempHome.appending(path: "public-bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: publicBin, withIntermediateDirectories: true)
        ShellEnvWriter.publicBinDirsOverrideForTests = [publicBin]
        let shim = tempHome
            .appending(path: ".omlx", directoryHint: .isDirectory)
            .appending(path: "bin", directoryHint: .isDirectory)
            .appending(path: "omlx", directoryHint: .notDirectory)
        let legacyLink = publicBin.appending(path: "omlx", directoryHint: .notDirectory)
        try FileManager.default.createSymbolicLink(at: legacyLink, withDestinationURL: shim)

        let result = try ShellEnvWriter.ensureCLIShim(appBundleURL: try makeFakeAppURL())

        XCTAssertEqual(result, .legacyPublicLink(path: legacyLink.path, shellPathInstalled: false))
        XCTAssertNotNil(try? FileManager.default.destinationOfSymbolicLink(atPath: legacyLink.path))

        try ShellEnvWriter.removeLegacyPublicLink(atPath: legacyLink.path)

        XCTAssertNil(try? FileManager.default.destinationOfSymbolicLink(atPath: legacyLink.path))
        XCTAssertTrue(FileManager.default.isExecutableFile(atPath: shim.path))
    }

    func testEnsureCLIShimDoesNotOverwriteExistingPublicCommand() throws {
        let publicBin = tempHome.appending(path: "public-bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: publicBin, withIntermediateDirectories: true)
        ShellEnvWriter.publicBinDirsOverrideForTests = [publicBin]
        setenv("PATH", "\(publicBin.path):/usr/bin", 1)
        let existing = publicBin.appending(path: "omlx", directoryHint: .notDirectory)
        try "#!/bin/sh\n".write(to: existing, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: existing.path)

        let result = try ShellEnvWriter.ensureCLIShim(appBundleURL: try makeFakeAppURL())

        let text = try String(contentsOf: existing, encoding: .utf8)
        XCTAssertEqual(text, "#!/bin/sh\n")
        if case .needsShellPathPrompt(let reason) = result {
            XCTAssertTrue(reason.contains("different omlx install"))
        } else {
            XCTFail("Expected shell PATH prompt when public command conflicts")
        }
    }

    func testExplicitShellPathExportIsIdempotent() throws {
        try ShellEnvWriter.ensureShellPathExport()
        try ShellEnvWriter.ensureShellPathExport()

        let zshrc = tempHome.appending(path: ".zshrc", directoryHint: .notDirectory)
        let rcText = try String(contentsOf: zshrc, encoding: .utf8)
        XCTAssertTrue(rcText.contains("# oMLX: CLI shim path begin"))
        XCTAssertTrue(rcText.contains("$HOME/.omlx/bin"))
        let count = rcText.components(separatedBy: "# oMLX: CLI shim path begin").count - 1
        XCTAssertEqual(count, 1)
    }

    func testShimExportsBootstrapBasePath() throws {
        let appURL = try makeFakeAppURL()
        let output = tempHome.appending(path: "base-path-output.txt", directoryHint: .notDirectory)
        let cli = appURL
            .appending(path: "Contents", directoryHint: .isDirectory)
            .appending(path: "MacOS", directoryHint: .isDirectory)
            .appending(path: "omlx-cli", directoryHint: .notDirectory)
        try """
        #!/bin/sh
        printf "%s" "$OMLX_BASE_PATH" > \(shellQuote(output.path))
        """.write(to: cli, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: cli.path)

        try ShellEnvWriter.ensureCLIShim(appBundleURL: appURL)

        let support = tempHome
            .appending(path: "Library", directoryHint: .isDirectory)
            .appending(path: "Application Support", directoryHint: .isDirectory)
            .appending(path: "oMLX", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        try "/tmp/custom-omlx\n".write(
            to: support.appending(path: "base-path", directoryHint: .notDirectory),
            atomically: true,
            encoding: .utf8
        )

        let shim = tempHome
            .appending(path: ".omlx", directoryHint: .isDirectory)
            .appending(path: "bin", directoryHint: .isDirectory)
            .appending(path: "omlx", directoryHint: .notDirectory)
        let process = Process()
        process.executableURL = shim
        process.environment = [
            "HOME": tempHome.path,
            "PATH": "/usr/bin:/bin",
        ]
        try process.run()
        process.waitUntilExit()

        XCTAssertEqual(process.terminationStatus, 0)
        XCTAssertEqual(try String(contentsOf: output, encoding: .utf8), "/tmp/custom-omlx")
    }

    func testEnsureCLIShimSkipsPromptWhenShellExportInstalled() throws {
        try ShellEnvWriter.ensureShellPathExport()

        let result = try ShellEnvWriter.ensureCLIShim(appBundleURL: try makeFakeAppURL())

        let shim = tempHome
            .appending(path: ".omlx", directoryHint: .isDirectory)
            .appending(path: "bin", directoryHint: .isDirectory)
            .appending(path: "omlx", directoryHint: .notDirectory)
        XCTAssertEqual(result, .publicCommandReady(path: shim.path))
    }

    func testDismissForeverPreferenceRoundTrips() throws {
        XCTAssertFalse(ShellEnvWriter.shouldSuppressCLIPathPrompt())

        ShellEnvWriter.suppressCLIPathPromptForever()

        XCTAssertTrue(ShellEnvWriter.shouldSuppressCLIPathPrompt())
    }

    private func makeFakeAppURL(includeClusterPython: Bool = true) throws -> URL {
        let appURL = tempHome
            .appending(path: "Apps", directoryHint: .isDirectory)
            .appending(path: "oMLX.app", directoryHint: .isDirectory)
        let macOS = appURL
            .appending(path: "Contents", directoryHint: .isDirectory)
            .appending(path: "MacOS", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(
            at: macOS,
            withIntermediateDirectories: true
        )
        var names = ["omlx-cli"]
        if includeClusterPython {
            names.append("omlx-cluster-python")
        }
        for name in names {
            let executable = macOS.appending(path: name, directoryHint: .notDirectory)
            try "#!/bin/sh\n".write(to: executable, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes(
                [.posixPermissions: 0o755],
                ofItemAtPath: executable.path
            )
        }
        return appURL
    }

    private func shellQuote(_ value: String) -> String {
        if value.isEmpty { return "''" }
        return "'" + value.replacingOccurrences(of: "'", with: "'\"'\"'") + "'"
    }
}
