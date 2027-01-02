import XCTest

@testable import oMLX

final class LogRecordsTests: XCTestCase {
    private func line(_ level: String, _ message: String, second: Int = 0) -> String {
        "2026-09-24 00:00:\(String(format: "%02d", second)),000 - omlx.server - \(level) - [-] - \(message)"
    }

    func testRecordsKeepTheirFileLineAsTheWindowSlides() throws {
        let file = [
            "Traceback (most recent call last):",
            line("ERROR", "boom", second: 1),
            "  frame one",
            line("INFO", "queued", second: 2),
            "2026-09-24 00:00:03,000 - omlx.engine - WARNING - no request id",
        ]
        let records = LogParser.parse(file.joined(separator: "\n") + "\n", totalLines: 10)

        XCTAssertEqual(records.map(\.line), [5, 6, 8, 9])
        XCTAssertNil(records[0].level, "lines before the first header are kept as a fragment")
        XCTAssertEqual(records[1].message, "boom\n  frame one")
        XCTAssertEqual(records[1].lineCount, 2)
        XCTAssertEqual(records[3].level, .warning)
        XCTAssertEqual(records[3].module, "omlx.engine")
        XCTAssertEqual(records[3].message, "no request id")

        let grown = file + [line("INFO", "next", second: 4), line("INFO", "more", second: 5)]
        let later = LogParser.parse(grown.suffix(5).joined(separator: "\n") + "\n", totalLines: 12)
        XCTAssertEqual(later.map(\.line), [7, 8, 9, 10, 11])
    }

    func testRowsCollapseRepeatedWarningsOnly() {
        let text = [
            line("WARNING", "slow"), line("WARNING", "slow"), line("DEBUG", "tick"),
            line("WARNING", "slow"), line("INFO", "ok"), line("INFO", "ok"),
        ].joined(separator: "\n")
        let records = LogParser.parse(text, totalLines: 6)

        let all = LogParser.rows(records, minLevel: .trace)
        XCTAssertEqual(all.map(\.times.count), [2, 1, 1, 1, 1])

        // A hidden record still ends the run.
        let info = LogParser.rows(records, minLevel: .info)
        XCTAssertEqual(info.map(\.times.count), [2, 1, 1, 1])

        let fragment = LogParser.parse("tail of a traceback\n" + line("INFO", "ok"), totalLines: 2)
        XCTAssertEqual(LogParser.rows(fragment, minLevel: .error).count, 1)
    }

    func testRawFilterDropsARecordWithItsLines() {
        let text = ["cut off", line("DEBUG", "quiet"), "  detail", line("ERROR", "loud")]
            .joined(separator: "\n")
        XCTAssertEqual(LogParser.filter(text, minLevel: .error), "cut off\n" + line("ERROR", "loud"))
        XCTAssertEqual(LogParser.filter(text, minLevel: .trace), text)
    }

    func testMemoryGuardNumbers() {
        let abort = "Request aborted: process memory limit exceeded (usage 91.2 GB, abort "
            + "threshold (hard watermark) 88.0 GB, dynamic ceiling 96.0 GB). Retry later."
        XCTAssertEqual(LogParser.memoryGuard(abort),
                       [.usage: "91.2", .watermark: "88.0", .ceiling: "96.0"])

        let prefill = "Prefill would require ~41.20 GB peak (current 30.00 GB + KV+SDPA "
            + "11.20 GB) but dynamic ceiling is 40.00 GB (usage 29.1 GB, ceiling 40.0 GB)."
        XCTAssertEqual(LogParser.memoryGuard(prefill),
                       [.usage: "29.1", .ceiling: "40.00", .peak: "41.20"])

        XCTAssertNil(LogParser.memoryGuard("Loaded model in 3.1 GB"))
    }

    // MARK: - LocalLogReader

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "omlx-log-tests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testLocalLogReaderTailsLinesWithAndWithoutTrailingNewline() throws {
        let dir = try makeTempDir()
        let logURL = dir.appending(path: "server.log", directoryHint: .notDirectory)

        let contentWithNewline = (1...10).map { line("INFO", "msg-\($0)", second: $0) }
            .joined(separator: "\n") + "\n"
        try contentWithNewline.write(to: logURL, atomically: true, encoding: .utf8)

        let (tail3, total3) = try LocalLogReader.tail(fileURL: logURL, lines: 3)
        XCTAssertEqual(total3, 10)
        XCTAssertEqual(
            tail3.split(separator: "\n", omittingEmptySubsequences: true).count,
            3
        )
        XCTAssertTrue(tail3.contains("msg-8"))
        XCTAssertTrue(tail3.contains("msg-10"))
        XCTAssertFalse(tail3.contains("msg-7"))

        // Without trailing newline.
        let noTrailing = (1...5).map { "line-\($0)" }.joined(separator: "\n")
        try noTrailing.write(to: logURL, atomically: true, encoding: .utf8)
        let (tail2, total2) = try LocalLogReader.tail(fileURL: logURL, lines: 2)
        XCTAssertEqual(total2, 5)
        XCTAssertEqual(tail2, "line-4\nline-5")
    }

    func testLocalLogReaderRespectsMaxBytesBound() throws {
        let dir = try makeTempDir()
        let logURL = dir.appending(path: "server.log", directoryHint: .notDirectory)

        let payload = (1...200)
            .map { String(format: "2026-09-24 00:00:00,000 - omlx.server - INFO - [-] - entry-%03d-%@", $0, String(repeating: "x", count: 80)) }
            .joined(separator: "\n") + "\n"
        try payload.write(to: logURL, atomically: true, encoding: .utf8)

        let (bounded, _) = try LocalLogReader.tail(fileURL: logURL, lines: 500, maxBytes: 1024)
        XCTAssertLessThanOrEqual(bounded.utf8.count, 1024)
        XCTAssertTrue(bounded.contains("entry-200-"))
        XCTAssertFalse(bounded.contains("entry-001-"))
    }

    func testLocalLogReaderDiscoversRotatedArchivesAndRejectsTraversal() throws {
        let dir = try makeTempDir()
        let active = dir.appending(path: "server.log", directoryHint: .notDirectory)
        let older = dir.appending(path: "server.log.2026-09-23-100000", directoryHint: .notDirectory)
        let newer = dir.appending(path: "server.log.2026-09-24-120000", directoryHint: .notDirectory)
        let unrelated = dir.appending(path: "notes.txt", directoryHint: .notDirectory)

        try "active\n".write(to: active, atomically: true, encoding: .utf8)
        try "older\n".write(to: older, atomically: true, encoding: .utf8)
        try "newer\n".write(to: newer, atomically: true, encoding: .utf8)
        try "ignore\n".write(to: unrelated, atomically: true, encoding: .utf8)

        let t1 = Date(timeIntervalSince1970: 1_700_000_000)
        let t2 = Date(timeIntervalSince1970: 1_700_001_000)
        try FileManager.default.setAttributes([.modificationDate: t1], ofItemAtPath: older.path)
        try FileManager.default.setAttributes([.modificationDate: t2], ofItemAtPath: newer.path)

        let files = LocalLogReader.listLogFiles(in: dir)
        XCTAssertEqual(files, ["server.log", "server.log.2026-09-24-120000", "server.log.2026-09-23-100000"])

        XCTAssertFalse(LocalLogReader.validateFilename("../secret.log", in: dir))
        XCTAssertFalse(LocalLogReader.validateFilename("sub/server.log", in: dir))
        XCTAssertTrue(LocalLogReader.validateFilename("server.log.2026-09-24-120000", in: dir))

        let dto = try LocalLogReader.loadLogs(logURL: active, lines: 100, file: "server.log.2026-09-23-100000")
        XCTAssertEqual(dto.logFile, "server.log.2026-09-23-100000")
        XCTAssertEqual(dto.logs, "older\n")
        XCTAssertEqual(dto.totalLines, 1)
        XCTAssertEqual(dto.availableFiles, files)
    }

    // MARK: - DiagnosticRedactor & OfflineDiagnosticBundleBuilder

    func testDiagnosticRedactorStripsSecretsTokensCredentialsAndHomePath() {
        let sample = """
        Authorization: Bearer my-secret-bearer-token
        x-api-key: custom-header-key
        HF_TOKEN=hf_1234567890abcdef123456
        OPENAI_API_KEY="sk-1234567890abcdef123456"
        BRAVE_API_KEY=BSA1234567890abcdef1234
        proxy=https://alice:supersecret@proxy.example.com:8080/v1
        path=/Users/alice/models/qwen and /Users/alice2/other
        explicit=my-configured-api-key-value
        """

        let redacted = DiagnosticRedactor.redactText(
            sample,
            extraSecrets: ["my-configured-api-key-value"],
            homeDirectory: "/Users/alice"
        )

        XCTAssertFalse(redacted.contains("my-secret-bearer-token"))
        XCTAssertFalse(redacted.contains("custom-header-key"))
        XCTAssertFalse(redacted.contains("hf_1234567890abcdef123456"))
        XCTAssertFalse(redacted.contains("sk-1234567890abcdef123456"))
        XCTAssertFalse(redacted.contains("BSA1234567890abcdef1234"))
        XCTAssertFalse(redacted.contains("alice:supersecret"))
        XCTAssertFalse(redacted.contains("my-configured-api-key-value"))
        XCTAssertTrue(redacted.contains("path=~/models/qwen"))
        XCTAssertTrue(redacted.contains("/Users/alice2/other"))
        XCTAssertTrue(redacted.contains(DiagnosticRedactor.redacted))
    }

    func testOfflineDiagnosticBundleProducesValidRedactedZipArchive() throws {
        let dir = try makeTempDir()
        let baseDir = dir.appending(path: "omlx-base", directoryHint: .isDirectory)
        let logDir = dir.appending(path: "logs", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)

        let secretAPIKey = "omlx-super-secret-api-key-999"
        let secretHFToken = "hf_supersecrettoken1234567890"
        let settingsPayload: [String: Any] = [
            "auth": ["api_key": secretAPIKey, "secret_key": "internal-signing-secret"],
            "huggingface": ["token": secretHFToken, "endpoint": "https://huggingface.co"],
            "integrations": ["web_search_brave_api_key": "BSAsecretbravekey12345678"],
        ]
        let settingsData = try JSONSerialization.data(withJSONObject: settingsPayload, options: [.prettyPrinted])
        try settingsData.write(to: AppConfig.settingsURL(basePath: baseDir.path))

        let logURL = logDir.appending(path: "server.log", directoryHint: .notDirectory)
        let logContent = [
            line("INFO", "Starting server with HF_TOKEN=\(secretHFToken)", second: 1),
            line("ERROR", "Crash loading /Users/alice/models/foo with key \(secretAPIKey)", second: 2),
        ].joined(separator: "\n") + "\n"
        try logContent.write(to: logURL, atomically: true, encoding: .utf8)

        let config = AppConfig(
            bindAddress: "127.0.0.1",
            port: 8000,
            apiKey: secretAPIKey,
            basePath: baseDir.path,
            modelDir: "/Users/alice/models",
            hfEndpoint: ""
        )

        let zipData = try OfflineDiagnosticBundleBuilder.build(
            config: config,
            serverState: .failed(message: "Startup failed with key \(secretAPIKey)"),
            logURL: logURL,
            lines: 500,
            includeLogs: true,
            environment: ["HF_TOKEN": secretHFToken],
            homeDirectory: "/Users/alice"
        )

        // Standard PKZIP header.
        XCTAssertGreaterThan(zipData.count, 32)
        XCTAssertEqual(Array(zipData.prefix(4)), [0x50, 0x4B, 0x03, 0x04])

        // Extract using ditto and verify archive contents and redaction.
        let zipFile = dir.appending(path: "out.zip", directoryHint: .notDirectory)
        let extractDir = dir.appending(path: "extracted", directoryHint: .isDirectory)
        try zipData.write(to: zipFile)
        let unpack = try UpdateInstaller.runProcess(
            "/usr/bin/ditto",
            arguments: ["-x", "-k", zipFile.path, extractDir.path]
        )
        XCTAssertEqual(unpack.status, 0, "Expected ditto to unpack offline bundle: \(unpack.stderr)")

        let manifestText = try String(contentsOf: extractDir.appending(path: "manifest.json", directoryHint: .notDirectory), encoding: .utf8)
        let systemText = try String(contentsOf: extractDir.appending(path: "system.json", directoryHint: .notDirectory), encoding: .utf8)
        let settingsText = try String(contentsOf: extractDir.appending(path: "settings.redacted.json", directoryHint: .notDirectory), encoding: .utf8)
        let serverLogText = try String(contentsOf: extractDir.appending(path: "logs/server.log", directoryHint: .notDirectory), encoding: .utf8)

        XCTAssertTrue(manifestText.contains("\"macos_offline\""))
        XCTAssertTrue(systemText.contains("\"failed\""))
        XCTAssertTrue(systemText.contains("Startup failed with key [REDACTED]"))

        for payload in [manifestText, systemText, settingsText, serverLogText] {
            XCTAssertFalse(payload.contains(secretAPIKey))
            XCTAssertFalse(payload.contains(secretHFToken))
            XCTAssertFalse(payload.contains("internal-signing-secret"))
            XCTAssertFalse(payload.contains("BSAsecretbravekey12345678"))
            XCTAssertFalse(payload.contains("/Users/alice/"))
        }
        XCTAssertTrue(serverLogText.contains("~/models/foo"))
    }
}
