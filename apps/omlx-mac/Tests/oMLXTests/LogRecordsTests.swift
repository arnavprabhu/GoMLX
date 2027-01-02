import AppKit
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

    // MARK: - Record-Based Raw Filtering & Case-Insensitive Matching

    func testRecordBasedRawFilterMatchesLegacyFilterAcrossCases() {
        let lines = [
            "Traceback (most recent call last):",
            "  File \"server.py\", line 42, in handle",
            "2026-09-24 00:00:01,000 - omlx.server - TRACE - [req-alpha-1] - trace payload",
            "2026-09-24 00:00:02,000 - omlx.server - DEBUG - [req-beta-2] - debug detail",
            "2026-09-24 00:00:03,000 - omlx.engine - INFO - no request id info",
            "  continuation line for info",
            "2026-09-24 00:00:04,000 - omlx.server - WARNING - [req-gamma-3] - slow prefill",
            "2026-09-24 00:00:05,000 - omlx.server - ERROR - [req-delta-4] - Timeout exceeded",
            "  stack frame detail",
            "2026-09-24 00:00:06,000 - omlx.server - CRITICAL - [req-omega-5] - fatal crash",
        ]

        let variants = [
            lines.joined(separator: "\n"),
            lines.joined(separator: "\n") + "\n",
            "",
            "\n",
        ]

        let filterCases: [(LogLevel, String)] = [
            (.trace, ""),
            (.debug, ""),
            (.warning, ""),
            (.error, ""),
            (.critical, ""),
            (.trace, "req-gamma-3"),
            (.trace, "REQ-DELTA-4"),
            (.warning, "req-delta-4"),
            (.info, "traceback"),
            (.trace, "stack frame detail"),
            (.trace, "  TIMEOUT  "),
            (.error, "no request id"),
            (.trace, "nonexistent-keyword"),
        ]

        for text in variants {
            let lineCount = text.isEmpty ? 0 : text.split(separator: "\n", omittingEmptySubsequences: false).count
            let records = LogParser.parse(text, totalLines: lineCount)
            for (level, query) in filterCases {
                let expected = LogParser.filter(text, minLevel: level, query: query)
                let actual = LogParser.filter(
                    records,
                    originalText: text,
                    minLevel: level,
                    query: query
                )
                XCTAssertEqual(
                    actual,
                    expected,
                    "Mismatch for level=\(level.rawValue), query='\(query)', trailingNewline=\(text.hasSuffix("\n"))"
                )
            }
        }
    }

    func testCaseInsensitiveRowMatchingAcrossFields() {
        let text = [
            "2026-09-24 12:34:56,789 - omlx.Scheduler - INFO - [req-1] - Batch Completed",
            "2026-09-24 12:34:57,000 - omlx.Engine - WARNING - [-] - Memory High",
        ].joined(separator: "\n")
        let records = LogParser.parse(text, totalLines: 2)

        // Match message case-insensitively
        XCTAssertEqual(LogParser.rows(records, minLevel: .trace, query: "  batch completed ").count, 1)
        // Match module case-insensitively
        XCTAssertEqual(LogParser.rows(records, minLevel: .trace, query: "OMLX.SCHEDULER").count, 1)
        // Match level case-insensitively
        XCTAssertEqual(LogParser.rows(records, minLevel: .trace, query: "warning").count, 1)
        // Match timestamp
        XCTAssertEqual(LogParser.rows(records, minLevel: .trace, query: "12:34:56,789").count, 1)
    }
}

// MARK: - LogsScreenVM Async Offloading, Debounce, Lazy Raw Text & Benchmark

@MainActor
final class LogsScreenVMTests: XCTestCase {
    private func makeLine(
        _ level: String,
        _ message: String,
        second: Int = 0,
        requestID: String = "-"
    ) -> String {
        let hh = (second / 3600) % 24
        let mm = (second / 60) % 60
        let ss = second % 60
        return String(
            format: "2026-09-24 %02d:%02d:%02d,000 - omlx.server - %@ - [%@] - %@",
            hh, mm, ss, level, requestID, message
        )
    }

    private func makeLargeLogPayload(lineCount: Int) -> String {
        let levels = ["TRACE", "DEBUG", "INFO", "WARNING", "ERROR"]
        var lines: [String] = []
        lines.reserveCapacity(lineCount)
        lines.append("Traceback (most recent call last):")
        var i = 1
        while i < lineCount {
            let level = levels[i % levels.count]
            let reqID = "req-\(i % 250)"
            if i % 100 == 0 {
                lines.append(makeLine("ERROR", "Request timeout after 30s on batch \(i)", second: i, requestID: reqID))
                if i + 1 < lineCount {
                    lines.append("  at omlx.scheduler.step(batch=\(i))")
                    i += 1
                }
            } else {
                lines.append(makeLine(level, "Processed token batch \(i) latency=12.4ms", second: i, requestID: reqID))
            }
            i += 1
        }
        return lines.joined(separator: "\n") + "\n"
    }

    func testRapidSearchQueryCoalescesViaDebounceAndClearAndMinLevelApplyImmediately() async {
        let sample = [
            makeLine("INFO", "boot complete", second: 1),
            makeLine("WARNING", "slow disk", second: 2),
            makeLine("ERROR", "error reading socket", second: 3),
            makeLine("ERROR", "fatal error occurred", second: 4),
        ].joined(separator: "\n") + "\n"

        let vm = LogsScreenVM(searchDebounceInterval: .milliseconds(150))
        vm.apply(logs: sample, totalLines: 4)
        await vm.waitForPendingUpdates()
        XCTAssertEqual(vm.rows.count, 4)

        let baselineRowBuilds = vm.rowsBuildCount

        // Rapidly type a multi-character keyword within the 150ms debounce window.
        let partials = ["e", "er", "err", "erro", "error"]
        for (index, partial) in partials.enumerated() {
            vm.searchQuery = partial
            if index < partials.count - 1 {
                try? await Task.sleep(for: .milliseconds(10))
            }
        }

        // Still inside debounce window after the final keystroke: no redundant passes ran.
        XCTAssertEqual(vm.rowsBuildCount, baselineRowBuilds)

        await vm.waitForPendingUpdates()
        XCTAssertEqual(
            vm.rowsBuildCount,
            baselineRowBuilds + 1,
            "Rapid search keystrokes should coalesce into a single background filter pass"
        )
        XCTAssertEqual(vm.rows.count, 2)

        // Empty-query clear applies without the 150ms debounce delay.
        let clearStart = ContinuousClock.now
        vm.searchQuery = ""
        await vm.waitForPendingUpdates()
        let clearElapsed = ContinuousClock.now - clearStart
        XCTAssertLessThan(clearElapsed, .milliseconds(140), "Clearing searchQuery should not wait for debounce")
        XCTAssertEqual(vm.rows.count, 4)

        // minLevel change applies without artificial delay.
        let levelStart = ContinuousClock.now
        vm.minLevel = .error
        await vm.waitForPendingUpdates()
        let levelElapsed = ContinuousClock.now - levelStart
        XCTAssertLessThan(levelElapsed, .milliseconds(140), "minLevel changes should not wait for debounce")
        XCTAssertEqual(vm.rows.count, 2)
    }

    func testStaleBackgroundFilterResultsAreDiscarded() async {
        let sample = [
            makeLine("INFO", "alpha event", second: 1),
            makeLine("INFO", "beta event", second: 2),
            makeLine("INFO", "gamma event", second: 3),
        ].joined(separator: "\n") + "\n"

        let vm = LogsScreenVM(searchDebounceInterval: .zero)
        vm.apply(logs: sample, totalLines: 3)
        await vm.waitForPendingUpdates()
        XCTAssertEqual(vm.rows.count, 3)

        // Delay the older "alpha" filter so the newer "beta" filter finishes first.
        vm.backgroundWorkHook = { label in
            if label == "filter:alpha" {
                try? await Task.sleep(for: .milliseconds(120))
            }
        }

        vm.searchQuery = "alpha"
        try? await Task.sleep(for: .milliseconds(20))
        vm.searchQuery = "beta"

        await vm.waitForPendingUpdates()
        XCTAssertEqual(vm.rows.map(\.record.message), ["beta event"])

        // Wait past the slow "alpha" task's completion to verify it is discarded.
        try? await Task.sleep(for: .milliseconds(150))
        XCTAssertEqual(
            vm.rows.map(\.record.message),
            ["beta event"],
            "Older background filter result must never overwrite newer state"
        )
        XCTAssertGreaterThanOrEqual(vm.discardedUpdateCount, 1)
    }

    func testTableModeSkipsRawTextComputationUntilSwitchingToRaw() async {
        let sample = [
            "leading fragment line",
            makeLine("DEBUG", "quiet line", second: 1, requestID: "req-10"),
            makeLine("WARNING", "slow prefill", second: 2, requestID: "req-42"),
            makeLine("ERROR", "timeout", second: 3, requestID: "req-42"),
        ].joined(separator: "\n") + "\n"

        let vm = LogsScreenVM(searchDebounceInterval: .zero)
        XCTAssertEqual(vm.viewMode, .table)

        vm.apply(logs: sample, totalLines: 4)
        await vm.waitForPendingUpdates()
        vm.minLevel = .warning
        await vm.waitForPendingUpdates()
        vm.searchQuery = "req-42"
        await vm.waitForPendingUpdates()

        // Regression guards: table mode must never eagerly build rawText or reparse logs.
        XCTAssertEqual(vm.rawTextBuildCount, 0, "Table-mode updates must not compute rawText")
        XCTAssertEqual(vm.rawText, "", "rawText must stay empty in table mode before switching to raw")
        XCTAssertEqual(vm.parseExecutionCount, 1, "Filtering must reuse parsed records without reparsing")

        // Switching to .raw materializes rawText lazily from parsed records.
        vm.viewMode = .raw
        await vm.waitForPendingUpdates()

        XCTAssertEqual(vm.rawTextBuildCount, 1)
        XCTAssertEqual(vm.parseExecutionCount, 1, "Switching to raw mode must not reparse logs")
        XCTAssertEqual(
            vm.rawText,
            LogParser.filter(sample, minLevel: .warning, query: "req-42")
        )
    }

    func testCopyToPasteboardComputesRawTextLazilyInRawModeOnly() async {
        let previous = NSPasteboard.general.string(forType: .string)
        defer {
            if let previous {
                Clipboard.copy(previous)
            }
        }

        let sample = [
            makeLine("INFO", "ignored info", second: 1, requestID: "req-1"),
            makeLine("ERROR", "important error", second: 2, requestID: "req-2"),
        ].joined(separator: "\n") + "\n"

        let vm = LogsScreenVM(searchDebounceInterval: .zero)
        vm.apply(logs: sample, totalLines: 2)
        await vm.waitForPendingUpdates()
        vm.minLevel = .error
        await vm.waitForPendingUpdates()

        // In .table mode, copyToPasteboard copies logText without building rawText.
        vm.copyToPasteboard()
        XCTAssertEqual(NSPasteboard.general.string(forType: .string), sample)
        XCTAssertEqual(vm.rawTextBuildCount, 0)

        // Switching to .raw and copying immediately materializes filtered rawText on demand.
        vm.viewMode = .raw
        vm.copyToPasteboard()
        let expectedRaw = LogParser.filter(sample, minLevel: .error)
        XCTAssertEqual(NSPasteboard.general.string(forType: .string), expectedRaw)
        XCTAssertEqual(vm.rawText, expectedRaw)
        XCTAssertGreaterThanOrEqual(vm.rawTextBuildCount, 1)
    }

    func testSelectedRowInvalidationAndStopCancelsInFlightTasks() async {
        let sample = [
            makeLine("INFO", "first", second: 1),
            makeLine("ERROR", "second", second: 2),
        ].joined(separator: "\n") + "\n"

        let vm = LogsScreenVM(searchDebounceInterval: .milliseconds(200))
        vm.apply(logs: sample, totalLines: 2)
        await vm.waitForPendingUpdates()
        XCTAssertEqual(vm.rows.count, 2)

        let firstRow = vm.rows[0]
        vm.toggleSelection(firstRow)
        XCTAssertEqual(vm.selectedRowID, firstRow.id)

        // Poll with updated logs where the selected line disappeared invalidates selection.
        let rotated = [
            makeLine("INFO", "third", second: 3),
            makeLine("ERROR", "fourth", second: 4),
        ].joined(separator: "\n") + "\n"
        vm.apply(logs: rotated, totalLines: 10)
        await vm.waitForPendingUpdates()
        XCTAssertNil(vm.selectedRowID)

        // stop() cancels a pending debounced search before it executes.
        let buildsBeforeStop = vm.rowsBuildCount
        vm.searchQuery = "fourth"
        vm.stop()
        try? await Task.sleep(for: .milliseconds(250))
        XCTAssertEqual(vm.rowsBuildCount, buildsBeforeStop)
    }

    func testStopDuringInFlightParseThenIdenticalReapplyParsesRows() async {
        let sample = [
            makeLine("INFO", "first", second: 1),
            makeLine("ERROR", "second", second: 2),
        ].joined(separator: "\n") + "\n"

        let (parseStarted, continuation) = AsyncStream<Void>.makeStream()
        let vm = LogsScreenVM(searchDebounceInterval: .zero)
        vm.backgroundWorkHook = { label in
            if label.hasPrefix("parse:") {
                continuation.yield(())
                try? await Task.sleep(for: .seconds(5))
            }
        }

        vm.apply(logs: sample, totalLines: 2)
        var iterator = parseStarted.makeAsyncIterator()
        _ = await iterator.next()

        // Cancel the parse while it is in flight; logText/totalLines are already
        // updated, so a later identical apply must not early-return and leave rows empty.
        vm.stop()
        vm.backgroundWorkHook = nil
        vm.apply(logs: sample, totalLines: 2)
        await vm.waitForPendingUpdates()

        XCTAssertEqual(vm.rows.map(\.record.message), ["first", "second"])

        // Filtering must work on the re-parsed records rather than staying inert.
        vm.minLevel = .error
        await vm.waitForPendingUpdates()
        XCTAssertEqual(vm.rows.map(\.record.message), ["second"])
    }

    func testBenchmark20kLinesMainThreadAndFilterPerformance() async {
        let lineCount = 20_000
        let payload = makeLargeLogPayload(lineCount: lineCount)

        // Baseline: synchronous parse + rows + raw filter on @MainActor (previous implementation).
        let baselineApplyStart = CFAbsoluteTimeGetCurrent()
        let baselineRecords = LogParser.parse(payload, totalLines: lineCount)
        let baselineRows = LogParser.rows(baselineRecords, minLevel: .trace, query: "")
        _ = LogParser.filter(payload, minLevel: .trace, query: "")
        let baselineApplyMs = (CFAbsoluteTimeGetCurrent() - baselineApplyStart) * 1000.0

        let baselineFilterStart = CFAbsoluteTimeGetCurrent()
        let baselineFilteredRows = LogParser.rows(baselineRecords, minLevel: .warning, query: "timeout")
        let baselineFilteredRaw = LogParser.filter(payload, minLevel: .warning, query: "timeout")
        let baselineFilterMs = (CFAbsoluteTimeGetCurrent() - baselineFilterStart) * 1000.0

        // After: offloaded LogsScreenVM in .table mode with lazy rawText.
        let vm = LogsScreenVM(searchDebounceInterval: .zero)

        let afterApplyMainStart = CFAbsoluteTimeGetCurrent()
        vm.apply(logs: payload, totalLines: lineCount)
        let afterApplyMainMs = (CFAbsoluteTimeGetCurrent() - afterApplyMainStart) * 1000.0
        await vm.waitForPendingUpdates()

        XCTAssertEqual(vm.rows.count, baselineRows.count)
        XCTAssertEqual(vm.parseExecutionCount, 1)
        XCTAssertEqual(vm.rawTextBuildCount, 0)

        let afterKeystrokeMainStart = CFAbsoluteTimeGetCurrent()
        vm.searchQuery = "timeout"
        let afterKeystrokeMainMs = (CFAbsoluteTimeGetCurrent() - afterKeystrokeMainStart) * 1000.0
        await vm.waitForPendingUpdates()

        let afterFilterTotalStart = CFAbsoluteTimeGetCurrent()
        vm.minLevel = .warning
        await vm.waitForPendingUpdates()
        let afterFilterTotalMs = (CFAbsoluteTimeGetCurrent() - afterFilterTotalStart) * 1000.0

        XCTAssertEqual(vm.rows.count, baselineFilteredRows.count)
        XCTAssertEqual(vm.parseExecutionCount, 1, "Table-mode filter must not reparse raw logs")
        XCTAssertEqual(vm.rawTextBuildCount, 0, "Table-mode filter must not eagerly rebuild rawText")
        XCTAssertLessThan(afterApplyMainMs, 5.0, "Main-thread work for 20k-line apply should stay under 5 ms")
        XCTAssertLessThan(afterKeystrokeMainMs, 5.0, "Main-thread work per search keystroke should stay under 5 ms")

        // Verify lazy raw projection matches legacy LogParser.filter on 20,000 lines.
        let lazyRawStart = CFAbsoluteTimeGetCurrent()
        vm.viewMode = .raw
        await vm.waitForPendingUpdates()
        let lazyRawMs = (CFAbsoluteTimeGetCurrent() - lazyRawStart) * 1000.0

        XCTAssertEqual(vm.rawText, baselineFilteredRaw)
        XCTAssertEqual(vm.parseExecutionCount, 1)
        XCTAssertEqual(vm.rawTextBuildCount, 1)

        print(
            String(
                format: "[LogsBenchmark 20k] baselineApply=%.2fms afterApplyMain=%.3fms afterKeystrokeMain=%.3fms baselineFilter=%.2fms afterTableFilter=%.2fms lazyRaw=%.2fms",
                baselineApplyMs,
                afterApplyMainMs,
                afterKeystrokeMainMs,
                baselineFilterMs,
                afterFilterTotalMs,
                lazyRawMs
            )
        )
    }
}
