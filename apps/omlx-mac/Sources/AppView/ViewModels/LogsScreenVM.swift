import SwiftUI
import AppKit
import Darwin
import UniformTypeIdentifiers

// MARK: - Offline diagnostic redaction & zip packaging

/// Redacts secrets, auth headers, credentials, and user home paths matching
/// `omlx/diagnostics.py` so offline diagnostic bundles obey the same contract.
enum DiagnosticRedactor {
    static let redacted = "[REDACTED]"

    private static let sensitiveKeyNames: Set<String> = [
        "api_key",
        "secret_key",
        "web_search_brave_api_key",
        "password",
        "passwd",
        "private_key",
        "access_token",
        "refresh_token",
        "auth_token",
        "bearer_token",
        "hf_token",
    ]

    private static let sensitiveContextKeys: [String: Set<String>] = [
        "huggingface": ["token"],
        "sub_keys": ["key"],
    ]

    private static let sensitiveEnvVars: [String] = [
        "OMLX_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "BRAVE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ]

    private static let authHeaderRegex = try! NSRegularExpression(
        pattern: #"(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)([^\s"',;}\]]+)"#
    )
    private static let bearerTokenRegex = try! NSRegularExpression(
        pattern: #"(?i)(\bbearer\s+)([A-Za-z0-9._~+/=-]{4,})"#
    )
    private static let xApiKeyRegex = try! NSRegularExpression(
        pattern: #"(?i)(x-api-key\s*[:=]\s*)([^\s"',;}\]]+)"#
    )
    private static let kvSecretRegex = try! NSRegularExpression(
        pattern: #"(?i)(\b(?:OMLX_API_KEY|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|BRAVE_API_KEY|web_search_brave_api_key|api_key|secret_key|access_token|refresh_token|auth_token|bearer_token|hf_token)\b\s*[:=]\s*)(["']?)([^"'\s,;}\]]+)(\2)"#
    )
    private static let urlCredentialsRegex = try! NSRegularExpression(
        pattern: #"(https?://)([^:@/\s]+:[^@/\s]+)(@)"#
    )
    private static let knownTokenPrefixRegex = try! NSRegularExpression(
        pattern: #"\b(?:sk-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{12,}|BSA[A-Za-z0-9_-]{12,})\b"#
    )

    static func collectKnownSecrets(
        config: AppConfig?,
        settingsJSON: [String: Any]? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [String] {
        var found = Set<String>()
        if let apiKey = config?.apiKey, !apiKey.isEmpty {
            found.insert(apiKey)
        }
        if let json = settingsJSON {
            if let auth = json["auth"] as? [String: Any] {
                for key in ["api_key", "secret_key"] {
                    if let val = auth[key] as? String, !val.isEmpty {
                        found.insert(val)
                    }
                }
                if let subKeys = auth["sub_keys"] as? [[String: Any]] {
                    for sub in subKeys {
                        if let val = sub["key"] as? String, !val.isEmpty {
                            found.insert(val)
                        }
                    }
                }
            }
            if let hf = json["huggingface"] as? [String: Any],
               let token = hf["token"] as? String, !token.isEmpty {
                found.insert(token)
            }
            if let integrations = json["integrations"] as? [String: Any],
               let brave = integrations["web_search_brave_api_key"] as? String, !brave.isEmpty {
                found.insert(brave)
            }
        }
        for envVar in sensitiveEnvVars {
            if let val = environment[envVar], !val.isEmpty {
                found.insert(val)
            }
        }
        return found
            .filter { $0 != redacted }
            .sorted { $0.count > $1.count }
    }

    static func redactText(
        _ text: String,
        extraSecrets: [String] = [],
        homeDirectory: String = FileManager.default.homeDirectoryForCurrentUser.path
    ) -> String {
        guard !text.isEmpty else { return text }

        var result = text
        let secrets = Array(Set(extraSecrets.filter { !$0.isEmpty && $0 != redacted }))
            .sorted { $0.count > $1.count }
        for secret in secrets where result.contains(secret) {
            result = result.replacingOccurrences(of: secret, with: redacted)
        }

        result = replaceMatches(in: result, regex: authHeaderRegex, template: "$1\(redacted)")
        result = replaceMatches(in: result, regex: bearerTokenRegex, template: "$1\(redacted)")
        result = replaceMatches(in: result, regex: xApiKeyRegex, template: "$1\(redacted)")
        result = redactKeyValueSecrets(in: result)
        result = replaceMatches(in: result, regex: urlCredentialsRegex, template: "$1\(redacted)$3")
        result = replaceMatches(in: result, regex: knownTokenPrefixRegex, template: redacted)
        return redactHomePrefix(in: result, homeDirectory: homeDirectory)
    }

    static func redactSettingsObject(
        _ dict: [String: Any],
        parentKey: String = ""
    ) -> [String: Any] {
        let contextKeys = sensitiveContextKeys[parentKey.lowercased()] ?? []
        var out: [String: Any] = [:]
        for (key, value) in dict {
            let lower = key.lowercased()
            if (sensitiveKeyNames.contains(lower) || contextKeys.contains(lower)),
               let str = value as? String, !str.isEmpty {
                out[key] = redacted
            } else {
                out[key] = redactNode(value, parentKey: lower)
            }
        }
        return out
    }

    private static func redactNode(_ node: Any, parentKey: String) -> Any {
        if let dict = node as? [String: Any] {
            return redactSettingsObject(dict, parentKey: parentKey)
        }
        if let array = node as? [Any] {
            return array.map { redactNode($0, parentKey: parentKey) }
        }
        if let str = node as? String {
            return replaceMatches(in: str, regex: urlCredentialsRegex, template: "$1\(redacted)$3")
        }
        return node
    }

    private static func replaceMatches(
        in text: String,
        regex: NSRegularExpression,
        template: String
    ) -> String {
        let range = NSRange(text.startIndex..., in: text)
        return regex.stringByReplacingMatches(in: text, range: range, withTemplate: template)
    }

    private static func redactKeyValueSecrets(in text: String) -> String {
        let ns = text as NSString
        let matches = kvSecretRegex.matches(in: text, range: NSRange(location: 0, length: ns.length))
        guard !matches.isEmpty else { return text }

        let mutable = NSMutableString(string: text)
        for match in matches.reversed() {
            let valueRange = match.range(at: 3)
            guard valueRange.location != NSNotFound else { continue }
            let currentValue = ns.substring(with: valueRange)
            if currentValue == redacted { continue }
            let prefix = ns.substring(with: match.range(at: 1))
            let quote = ns.substring(with: match.range(at: 2))
            let closeQuote = ns.substring(with: match.range(at: 4))
            mutable.replaceCharacters(in: match.range, with: "\(prefix)\(quote)\(redacted)\(closeQuote)")
        }
        return mutable as String
    }

    private static func redactHomePrefix(in text: String, homeDirectory: String) -> String {
        let home = homeDirectory.hasSuffix("/") && homeDirectory.count > 1
            ? String(homeDirectory.dropLast())
            : homeDirectory
        guard !home.isEmpty, home != "~", home != "/" else { return text }
        let escaped = NSRegularExpression.escapedPattern(for: home)
        guard let regex = try? NSRegularExpression(pattern: escaped + #"(?=$|[/\\\s"':,;)\]])"#) else {
            return text
        }
        return replaceMatches(in: text, regex: regex, template: "~")
    }
}

/// Builds a redacted `.zip` diagnostic bundle completely offline from local
/// logs, `AppConfig` / `settings.json`, app metadata, macOS hardware summary,
/// and the last `ServerProcess.State`. Intended to run off `@MainActor`.
enum OfflineDiagnosticBundleBuilder {
    static let defaultLogLines = 2000
    static let maxLogLines = 10_000
    static let maxLogFiles = 5
    static let defaultMaxArchiveBytes = 20 * 1024 * 1024

    enum BuildError: LocalizedError {
        case zipFailed(String)

        var errorDescription: String? {
            switch self {
            case .zipFailed(let details):
                return "Failed to package offline diagnostic archive: \(details)"
            }
        }
    }

    static func build(
        config: AppConfig,
        serverState: ServerProcess.State,
        logURL: URL = ServerProcess.defaultLogURL(),
        lines: Int = defaultLogLines,
        includeLogs: Bool = true,
        maxArchiveBytes: Int = defaultMaxArchiveBytes,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: String = FileManager.default.homeDirectoryForCurrentUser.path
    ) throws -> Data {
        let cappedLines = min(max(1, lines), maxLogLines)
        let sizeCap = max(64 * 1024, maxArchiveBytes)

        let settingsURL = AppConfig.settingsURL(basePath: config.basePath)
        var rawSettingsJSON: [String: Any]?
        if FileManager.default.fileExists(atPath: settingsURL.path),
           let data = try? Data(contentsOf: settingsURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            rawSettingsJSON = obj
        }

        let extraSecrets = DiagnosticRedactor.collectKnownSecrets(
            config: config,
            settingsJSON: rawSettingsJSON,
            environment: environment
        )

        var redactedSettings: [String: Any]
        if let rawSettingsJSON {
            redactedSettings = DiagnosticRedactor.redactSettingsObject(rawSettingsJSON)
        } else {
            redactedSettings = [:]
        }
        redactedSettings["app_config"] = [
            "bind_address": config.bindAddress,
            "host": config.host,
            "port": config.port,
            "tls_enabled": config.tlsEnabled,
            "auto_start_on_launch": config.autoStartOnLaunch,
            "api_key_configured": !(config.apiKey ?? "").isEmpty,
            "base_path": config.basePath,
            "model_dir": config.modelDir,
            "model_dirs": config.effectiveModelDirs,
            "hf_endpoint": config.hfEndpoint,
            "ollama_models_enabled": config.ollamaModelsEnabled,
            "lmstudio_models_enabled": config.lmstudioModelsEnabled,
        ]

        let systemInfo = collectSystemInfo(serverState: serverState)
        let systemPayload = try serializedRedactedJSON(
            systemInfo, extraSecrets: extraSecrets, homeDirectory: homeDirectory
        )
        let settingsPayload = try serializedRedactedJSON(
            redactedSettings, extraSecrets: extraSecrets, homeDirectory: homeDirectory
        )

        var entries: [(path: String, data: Data, lines: Int?)] = [
            ("system.json", systemPayload, nil),
            ("settings.redacted.json", settingsPayload, nil),
        ]

        var usedBytes = entries.reduce(0) { $0 + $1.data.count }
        var truncated = false

        let logDir = logURL.deletingLastPathComponent()
        if includeLogs, FileManager.default.fileExists(atPath: logDir.path) {
            let logFiles = Array(
                LocalLogReader.listLogFiles(in: logDir, activeFilename: logURL.lastPathComponent)
                    .prefix(maxLogFiles)
            )
            for fname in logFiles {
                guard LocalLogReader.validateFilename(fname, in: logDir) else { continue }
                let remaining = sizeCap - usedBytes
                if remaining <= 0 {
                    truncated = true
                    break
                }
                let fileURL = logDir.appending(path: fname, directoryHint: .notDirectory)
                let (rawContent, _) = (try? LocalLogReader.tail(
                    fileURL: fileURL, lines: cappedLines, countTotal: false
                )) ?? ("", 0)
                let redactedLog = DiagnosticRedactor.redactText(
                    rawContent, extraSecrets: extraSecrets, homeDirectory: homeDirectory
                )
                var logBytes = Data(redactedLog.utf8)
                if logBytes.count > remaining {
                    truncated = true
                    let notice = Data("[TRUNCATED: diagnostic bundle size cap reached]\n".utf8)
                    let keep = max(0, remaining - notice.count)
                    if keep == 0 { break }
                    let slice = logBytes.suffix(keep)
                    let safeTail = String(decoding: slice, as: UTF8.self)
                    logBytes = notice + Data(safeTail.utf8)
                }
                let newlineCount = logBytes.reduce(0) { $0 + ($1 == 0x0A ? 1 : 0) }
                let lineCount = logBytes.isEmpty ? 0 : newlineCount + (logBytes.last == 0x0A ? 0 : 1)
                entries.append(("logs/\(fname)", logBytes, lineCount))
                usedBytes += logBytes.count
            }
        }

        let manifestFiles: [[String: Any]] = entries.map { entry in
            var item: [String: Any] = [
                "path": entry.path,
                "bytes": entry.data.count,
            ]
            if let entryLines = entry.lines {
                item["lines"] = entryLines
            }
            return item
        }

        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let appVersion = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.0.0"
        let manifest: [String: Any] = [
            "schema_version": 1,
            "source": "macos_offline",
            "generated_at": formatter.string(from: Date()),
            "app_version": appVersion,
            "redacted": true,
            "include_logs": includeLogs,
            "lines_per_log_file": includeLogs ? cappedLines : 0,
            "max_archive_bytes": sizeCap,
            "truncated": truncated,
            "files": manifestFiles,
        ]
        let manifestPayload = try serializedRedactedJSON(
            manifest, extraSecrets: extraSecrets, homeDirectory: homeDirectory
        )

        return try packageZip(entries: [("manifest.json", manifestPayload)] + entries.map { ($0.path, $0.data) })
    }

    private static func collectSystemInfo(serverState: ServerProcess.State) -> [String: Any] {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "0.0.0"
        let build = info?["CFBundleVersion"] as? String ?? "0"
        let os = ProcessInfo.processInfo.operatingSystemVersion
        let osVersion = "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)"

        #if arch(arm64)
        let arch = "arm64"
        #elseif arch(x86_64)
        let arch = "x86_64"
        #else
        let arch = "unknown"
        #endif

        var serverSummary: [String: Any] = [
            "state": stateLabel(for: serverState),
        ]
        if case .failed(let message) = serverState {
            serverSummary["last_error"] = message
        }

        var hardware: [String: Any] = [
            "architecture": arch,
            "cpu_count": ProcessInfo.processInfo.processorCount,
            "active_cpu_count": ProcessInfo.processInfo.activeProcessorCount,
            "memory_bytes": ProcessInfo.processInfo.physicalMemory,
        ]
        if let model = sysctlString("hw.model") {
            hardware["model"] = model
        }
        if let cpuBrand = sysctlString("machdep.cpu.brand_string") {
            hardware["cpu_brand"] = cpuBrand
        }

        return [
            "app": [
                "product_name": DistributionConfig.productName(info: info),
                "bundle_id": DistributionConfig.bundleIdentifier(info: info),
                "version": version,
                "build": build,
            ],
            "os": [
                "system": "Darwin",
                "macos_version": osVersion,
                "version_string": ProcessInfo.processInfo.operatingSystemVersionString,
            ],
            "hardware": hardware,
            "server": serverSummary,
        ]
    }

    private static func stateLabel(for state: ServerProcess.State) -> String {
        switch state {
        case .stopped:          return "stopped"
        case .starting:         return "starting"
        case .running(let pid): return "running (pid \(pid))"
        case .stopping:         return "stopping"
        case .unresponsive(let pid): return "unresponsive (pid \(pid))"
        case .failed:           return "failed"
        }
    }

    private static func sysctlString(_ name: String) -> String? {
        var size: Int = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 1 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        let value = String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    private static func serializedRedactedJSON(
        _ object: [String: Any],
        extraSecrets: [String],
        homeDirectory: String
    ) throws -> Data {
        let raw = try JSONSerialization.data(
            withJSONObject: object,
            options: [.prettyPrinted, .sortedKeys]
        )
        let text = String(decoding: raw, as: UTF8.self) + "\n"
        let redacted = DiagnosticRedactor.redactText(
            text, extraSecrets: extraSecrets, homeDirectory: homeDirectory
        )
        return Data(redacted.utf8)
    }

    private static func packageZip(entries: [(String, Data)]) throws -> Data {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appending(
            path: "omlx-offline-diag-\(UUID().uuidString)", directoryHint: .isDirectory
        )
        let stagingDir = tempRoot.appending(path: "bundle", directoryHint: .isDirectory)
        let zipURL = tempRoot.appending(path: "diagnostics.zip", directoryHint: .notDirectory)
        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempRoot) }

        for (relativePath, data) in entries {
            let destURL = stagingDir.appending(path: relativePath, directoryHint: .notDirectory)
            try fm.createDirectory(
                at: destURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try data.write(to: destURL, options: .atomic)
        }

        let result = try UpdateInstaller.runProcess(
            "/usr/bin/ditto",
            arguments: ["-c", "-k", "--norsrc", stagingDir.path, zipURL.path]
        )
        guard result.status == 0 else {
            let detail = result.stderr.isEmpty ? result.stdout : result.stderr
            throw BuildError.zipFailed(detail.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return try Data(contentsOf: zipURL)
    }
}

@MainActor
enum DiagnosticBundleExporter {
    static func defaultFilename(now: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return "omlx-diagnostics-\(formatter.string(from: now)).zip"
    }

    @discardableResult
    static func export(
        client: OMLXClient,
        lines: Int = 2000,
        serverState: ServerProcess.State? = nil,
        config: AppConfig = .load(),
        logURL: URL = ServerProcess.defaultLogURL()
    ) async throws -> Bool {
        let data: Data
        let shouldTryHTTP: Bool
        switch serverState {
        case .running, .none:
            shouldTryHTTP = true
        case .stopped, .starting, .stopping, .unresponsive, .failed:
            shouldTryHTTP = false
        }

        if shouldTryHTTP {
            do {
                data = try await client.downloadDiagnosticBundle(lines: lines, includeLogs: true)
            } catch {
                let fallbackState = serverState ?? .stopped
                data = try await Task.detached(priority: .userInitiated) {
                    try OfflineDiagnosticBundleBuilder.build(
                        config: config,
                        serverState: fallbackState,
                        logURL: logURL,
                        lines: lines,
                        includeLogs: true
                    )
                }.value
            }
        } else {
            let resolvedState = serverState ?? .stopped
            data = try await Task.detached(priority: .userInitiated) {
                try OfflineDiagnosticBundleBuilder.build(
                    config: config,
                    serverState: resolvedState,
                    logURL: logURL,
                    lines: lines,
                    includeLogs: true
                )
            }.value
        }

        let panel = NSSavePanel()
        panel.allowedContentTypes = [.zip]
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = defaultFilename()
        panel.title = String(
            localized: "diagnostics.export.panel.title",
            defaultValue: "Export Diagnostic Bundle",
            comment: "Title of the macOS save panel when saving a redacted diagnostic .zip archive"
        )
        let response = await panel.begin()
        guard response == .OK, let url = panel.url else {
            return false
        }
        try await Task.detached(priority: .userInitiated) {
            try data.write(to: url, options: .atomic)
        }.value
        return true
    }
}

enum LogViewMode: Sendable {
    case table, raw
}

@MainActor
@Observable
final class LogsScreenVM {
    static let defaultSearchDebounce: Duration = .milliseconds(150)

    // Defaults match the web UI log viewer.
    var lines: Int = 500
    var selectedFile: String = "" {
        didSet { if selectedFile != oldValue { selectedRowID = nil } }
    }
    var viewMode: LogViewMode = .table {
        didSet {
            guard viewMode != oldValue else { return }
            if viewMode == .raw {
                if rawTextDirty, parseTask == nil, filterTask == nil {
                    scheduleRawTextRebuild()
                }
            } else {
                rawTask?.cancel()
                rawTask = nil
            }
        }
    }
    var minLevel: LogLevel = .trace {
        didSet {
            guard minLevel != oldValue else { return }
            selectedRowID = nil
            filterGeneration &+= 1
            rawGeneration &+= 1
            rawTextDirty = !logText.isEmpty || !rawText.isEmpty
            pendingSearchDebounce = false
            rawTask?.cancel()
            rawTask = nil
            scheduleFilter(debounce: false)
        }
    }
    var searchQuery: String = "" {
        didSet {
            guard searchQuery != oldValue else { return }
            selectedRowID = nil
            filterGeneration &+= 1
            rawGeneration &+= 1
            rawTextDirty = !logText.isEmpty || !rawText.isEmpty
            let shouldDebounce = !searchQuery.isEmpty
            pendingSearchDebounce = shouldDebounce
            rawTask?.cancel()
            rawTask = nil
            scheduleFilter(debounce: shouldDebounce)
        }
    }
    var autoScroll = true
    var selectedRowID: Int?
    private(set) var logText: String = ""
    private(set) var rawText: String = ""
    private(set) var rows: [LogRow] = []
    var availableFiles: [String] = []
    let bannerError = BannerErrorState()
    var lastError: String? {
        get { bannerError.displayedError }
        set {
            if let newValue {
                bannerError.setValidationError(newValue)
            } else {
                bannerError.dismiss()
            }
        }
    }
    private(set) var isOfflineMode: Bool = false
    private(set) var isLoading: Bool = false
    private(set) var isExportingDiagnostics: Bool = false
    private(set) var totalLines: Int = 0
    private(set) var refreshKey: Int = 0

    @ObservationIgnored
    var diagnosticsExporter: @MainActor (OMLXClient, ServerProcess.State, AppConfig, URL) async throws -> Bool = {
        client, serverState, config, logURL in
        try await DiagnosticBundleExporter.export(
            client: client,
            serverState: serverState,
            config: config,
            logURL: logURL
        )
    }

    @ObservationIgnored
    private var records: [LogRecord] = []
    @ObservationIgnored
    private var dataGeneration: UInt64 = 0
    @ObservationIgnored
    private var recordsDataGeneration: UInt64 = 0
    @ObservationIgnored
    private var filterGeneration: UInt64 = 0
    @ObservationIgnored
    private var rawGeneration: UInt64 = 0
    @ObservationIgnored
    private var rawTextDirty: Bool = false
    @ObservationIgnored
    private var pendingSearchDebounce: Bool = false
    @ObservationIgnored
    private weak var client: OMLXClient?
    private var serverState: ServerProcess.State = .stopped
    @ObservationIgnored
    private var logURL: URL = ServerProcess.defaultLogURL()
    @ObservationIgnored
    private var config: AppConfig = .default
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?
    @ObservationIgnored
    private var parseTask: Task<Void, Never>?
    @ObservationIgnored
    private var filterTask: Task<Void, Never>?
    @ObservationIgnored
    private var rawTask: Task<Void, Never>?

    @ObservationIgnored
    private let searchDebounceInterval: Duration
    @ObservationIgnored
    var backgroundWorkHook: (@Sendable (String) async -> Void)?

    // Internal counters for regression tests and benchmarks.
    @ObservationIgnored
    private(set) var parseExecutionCount: Int = 0
    @ObservationIgnored
    private(set) var rowsBuildCount: Int = 0
    @ObservationIgnored
    private(set) var rawTextBuildCount: Int = 0
    @ObservationIgnored
    private(set) var discardedUpdateCount: Int = 0

    init(searchDebounceInterval: Duration = LogsScreenVM.defaultSearchDebounce) {
        self.searchDebounceInterval = searchDebounceInterval
    }

    var selectedRow: LogRow? {
        rows.first { $0.id == selectedRowID }
    }

    var subtitle: String {
        guard !logText.isEmpty else { return "" }
        return String(localized: "logs.subtitle.line_count",
                      defaultValue: "Lines: \(totalLines)",
                      comment: "Section header subtitle on the Logs screen; placeholder is the total number of log lines")
    }

    var offlineNoticeMessage: String? {
        guard isOfflineMode else { return nil }
        if case .failed(let message) = serverState {
            let trimmed = message.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                return String(
                    localized: "logs.offline.failed_notice",
                    defaultValue: "Server failed to start (\(trimmed)). Showing local logs from disk.",
                    comment: "Non-error status notice shown on the Logs screen when reading local disk logs after a server startup failure; placeholder is the failure message"
                )
            }
        }
        return String(
            localized: "logs.offline.notice",
            defaultValue: "Server is offline. Showing local logs from disk.",
            comment: "Non-error status notice shown on the Logs screen when reading local disk logs while the server is offline"
        )
    }

    var activeLogFileURL: URL {
        let logDir = logURL.deletingLastPathComponent()
        let trimmed = selectedFile.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty, LocalLogReader.isValidFilename(trimmed) {
            return logDir.appending(path: trimmed, directoryHint: .notDirectory)
        }
        return logURL
    }

    var emptyMessage: String {
        if totalLines > 0 {
            if !searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return String(localized: "logs.empty.search",
                              defaultValue: "No log entries match your search.",
                              comment: "Empty-state text shown when the keyword search hides every log line")
            }
            return String(localized: "logs.empty.filtered",
                          defaultValue: "No lines at this level. Lower the level filter to see more.",
                          comment: "Empty-state text shown when the level filter hides every log line")
        }
        return String(localized: "logs.empty",
                      defaultValue: "No log entries.",
                      comment: "Empty-state text shown inside the log pane when the server has no log entries")
    }

    var fileOptions: [(String, String)] {
        availableFiles.map { name in
            let label = name == "server.log"
                ? String(localized: "logs.file.current",
                         defaultValue: "server.log (current)",
                         comment: "Popup label for the active server log file in the Logs screen file selector")
                : name
            return (name, label)
        }
    }

    func start(
        client: OMLXClient,
        serverState: ServerProcess.State = .running(pid: 0),
        logURL: URL = ServerProcess.defaultLogURL(),
        config: AppConfig = .default
    ) async {
        self.client = client
        self.serverState = serverState
        self.logURL = logURL
        self.config = config
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.tick()
                try? await Task.sleep(for: .seconds(5))
            }
        }
    }

    func handleServerStateChange(_ nextState: ServerProcess.State) {
        guard nextState != serverState else { return }
        serverState = nextState
        bumpRefreshKey()
    }

    func stop() {
        pollTask?.cancel()
        pollTask = nil
        parseTask?.cancel()
        parseTask = nil
        filterTask?.cancel()
        filterTask = nil
        rawTask?.cancel()
        rawTask = nil
    }

    func reload() async {
        await tick()
    }

    func bumpRefreshKey() {
        refreshKey &+= 1
    }

    func toggleSelection(_ row: LogRow) {
        selectedRowID = selectedRowID == row.id ? nil : row.id
    }

    func copyToPasteboard() {
        if viewMode == .raw {
            if rawTextDirty {
                materializeRawTextSynchronously()
            }
            Clipboard.copy(rawText)
        } else {
            Clipboard.copy(logText)
        }
    }

    func revealInFinder() {
        MenubarController.openLogFile(activeLogFileURL)
    }

    func exportDiagnostics() async {
        guard let client, !isExportingDiagnostics else { return }
        isExportingDiagnostics = true
        defer { isExportingDiagnostics = false }
        do {
            _ = try await diagnosticsExporter(client, serverState, config, logURL)
            bannerError.clearActionError()
        } catch {
            bannerError.setActionError(error.omlxDescription) { [weak self] in
                await self?.exportDiagnostics()
            }
        }
    }

    func apply(logs: String, totalLines: Int) {
        guard logs != logText
            || totalLines != self.totalLines
            || (recordsDataGeneration != dataGeneration && parseTask == nil)
        else { return }
        logText = logs
        self.totalLines = totalLines
        dataGeneration &+= 1
        filterGeneration &+= 1
        rawGeneration &+= 1
        rawTextDirty = true
        pendingSearchDebounce = false

        let dataGen = dataGeneration
        let filterGen = filterGeneration
        let rawGen = rawGeneration
        let minLevelSnapshot = minLevel
        let querySnapshot = searchQuery
        let includeRaw = viewMode == .raw
        let hook = backgroundWorkHook

        parseTask?.cancel()
        filterTask?.cancel()
        filterTask = nil
        rawTask?.cancel()
        rawTask = nil

        parseTask = Task.detached(priority: .userInitiated) { [weak self] in
            if let hook {
                await hook("parse:\(totalLines)")
            }
            guard !Task.isCancelled else { return }
            let parsedRecords = LogParser.parse(logs, totalLines: totalLines)
            guard !Task.isCancelled else { return }
            let computedRows = LogParser.rows(
                parsedRecords,
                minLevel: minLevelSnapshot,
                query: querySnapshot
            )
            let computedRaw: String?
            if includeRaw {
                guard !Task.isCancelled else { return }
                computedRaw = LogParser.filter(
                    parsedRecords,
                    originalText: logs,
                    minLevel: minLevelSnapshot,
                    query: querySnapshot
                )
            } else {
                computedRaw = nil
            }
            await self?.applyParseSnapshot(
                records: parsedRecords,
                rows: computedRows,
                rawText: computedRaw,
                dataGen: dataGen,
                filterGen: filterGen,
                rawGen: rawGen
            )
        }
    }

    /// Awaits all currently scheduled parse, filter, and raw-text tasks.
    /// Intended for deterministic async verification in unit tests.
    func waitForPendingUpdates() async {
        while true {
            let pendingParse = parseTask
            let pendingFilter = filterTask
            let pendingRaw = rawTask
            if pendingParse == nil && pendingFilter == nil && pendingRaw == nil {
                return
            }
            await pendingParse?.value
            await pendingFilter?.value
            await pendingRaw?.value
        }
    }

    private var isServerRunning: Bool {
        if case .running = serverState { return true }
        return false
    }

    private func invalidateSelectionIfNeeded() {
        if let id = selectedRowID, !rows.contains(where: { $0.id == id }) {
            selectedRowID = nil
        }
    }

    private func materializeRawTextSynchronously() {
        rawTask?.cancel()
        rawTask = nil
        rawGeneration &+= 1
        if recordsDataGeneration == dataGeneration {
            rawText = LogParser.filter(
                records,
                originalText: logText,
                minLevel: minLevel,
                query: searchQuery
            )
        } else {
            rawText = LogParser.filter(
                logText,
                minLevel: minLevel,
                query: searchQuery
            )
        }
        rawTextBuildCount += 1
        rawTextDirty = false
    }

    private func scheduleFilter(debounce: Bool) {
        filterTask?.cancel()
        filterTask = nil

        // Wait for the in-flight parse of the latest payload to finish before
        // filtering; `applyParseSnapshot` will kick off filtering on the fresh records.
        guard recordsDataGeneration == dataGeneration else { return }

        let dataGen = dataGeneration
        let filterGen = filterGeneration
        let rawGen = rawGeneration
        let recordsSnapshot = records
        let logTextSnapshot = logText
        let minLevelSnapshot = minLevel
        let querySnapshot = searchQuery
        let includeRaw = viewMode == .raw
        let delay: Duration? = debounce ? searchDebounceInterval : nil
        let hook = backgroundWorkHook

        filterTask = Task.detached(priority: .userInitiated) { [weak self] in
            if let delay, delay > .zero {
                do {
                    try await Task.sleep(for: delay)
                } catch {
                    return
                }
            }
            guard !Task.isCancelled else { return }
            if let hook {
                await hook("filter:\(querySnapshot)")
            }
            let computedRows = LogParser.rows(
                recordsSnapshot,
                minLevel: minLevelSnapshot,
                query: querySnapshot
            )
            let computedRaw: String?
            if includeRaw {
                computedRaw = LogParser.filter(
                    recordsSnapshot,
                    originalText: logTextSnapshot,
                    minLevel: minLevelSnapshot,
                    query: querySnapshot
                )
            } else {
                computedRaw = nil
            }
            await self?.applyFilterSnapshot(
                rows: computedRows,
                rawText: computedRaw,
                dataGen: dataGen,
                filterGen: filterGen,
                rawGen: rawGen
            )
        }
    }

    private func scheduleRawTextRebuild() {
        rawTask?.cancel()
        rawTask = nil

        guard recordsDataGeneration == dataGeneration else { return }

        rawGeneration &+= 1
        let dataGen = dataGeneration
        let filterGen = filterGeneration
        let rawGen = rawGeneration
        let recordsSnapshot = records
        let logTextSnapshot = logText
        let minLevelSnapshot = minLevel
        let querySnapshot = searchQuery
        let hook = backgroundWorkHook

        rawTask = Task.detached(priority: .userInitiated) { [weak self] in
            if let hook {
                await hook("raw:\(querySnapshot)")
            }
            guard !Task.isCancelled else { return }
            let computedRaw = LogParser.filter(
                recordsSnapshot,
                originalText: logTextSnapshot,
                minLevel: minLevelSnapshot,
                query: querySnapshot
            )
            await self?.applyRawSnapshot(
                rawText: computedRaw,
                dataGen: dataGen,
                filterGen: filterGen,
                rawGen: rawGen
            )
        }
    }

    private func applyParseSnapshot(
        records parsedRecords: [LogRecord],
        rows computedRows: [LogRow],
        rawText computedRaw: String?,
        dataGen: UInt64,
        filterGen: UInt64,
        rawGen: UInt64
    ) {
        parseExecutionCount += 1
        rowsBuildCount += 1
        if computedRaw != nil {
            rawTextBuildCount += 1
        }

        guard dataGen == dataGeneration else {
            discardedUpdateCount += 1
            return
        }

        parseTask = nil
        self.records = parsedRecords
        self.recordsDataGeneration = dataGen

        if filterGen == filterGeneration {
            self.rows = computedRows
            invalidateSelectionIfNeeded()
            if let computedRaw, rawGen == rawGeneration {
                self.rawText = computedRaw
                self.rawTextDirty = false
            } else if viewMode == .raw && rawTextDirty {
                scheduleRawTextRebuild()
            }
        } else {
            discardedUpdateCount += 1
            scheduleFilter(debounce: pendingSearchDebounce)
        }
    }

    private func applyFilterSnapshot(
        rows computedRows: [LogRow],
        rawText computedRaw: String?,
        dataGen: UInt64,
        filterGen: UInt64,
        rawGen: UInt64
    ) {
        rowsBuildCount += 1
        if computedRaw != nil {
            rawTextBuildCount += 1
        }

        guard dataGen == dataGeneration, filterGen == filterGeneration else {
            discardedUpdateCount += 1
            return
        }

        filterTask = nil
        pendingSearchDebounce = false
        self.rows = computedRows
        invalidateSelectionIfNeeded()

        if let computedRaw, rawGen == rawGeneration {
            self.rawText = computedRaw
            self.rawTextDirty = false
        } else if viewMode == .raw && rawTextDirty {
            scheduleRawTextRebuild()
        }
    }

    private func applyRawSnapshot(
        rawText computedRaw: String,
        dataGen: UInt64,
        filterGen: UInt64,
        rawGen: UInt64
    ) {
        rawTextBuildCount += 1

        guard dataGen == dataGeneration, filterGen == filterGeneration, rawGen == rawGeneration else {
            discardedUpdateCount += 1
            return
        }

        rawTask = nil
        self.rawText = computedRaw
        self.rawTextDirty = false
    }

    private func loadFromDisk(file: String?) async {
        let targetLogURL = logURL
        let requestedLines = lines
        do {
            let dto = try await Task.detached(priority: .userInitiated) {
                try LocalLogReader.loadLogs(logURL: targetLogURL, lines: requestedLines, file: file)
            }.value
            apply(logs: dto.logs, totalLines: dto.totalLines)
            self.availableFiles = dto.availableFiles
            if selectedFile.isEmpty {
                self.selectedFile = dto.logFile
            }
            self.isOfflineMode = true
            bannerError.clearPollError()
            await parseTask?.value
        } catch {
            self.isOfflineMode = true
            bannerError.setPollError(error.omlxDescription) { [weak self] in
                await self?.reload()
            }
        }
    }

    func tick() async {
        guard let client else { return }
        isLoading = true
        defer { isLoading = false }

        let file = selectedFile.isEmpty ? nil : selectedFile
        if isServerRunning {
            do {
                let dto = try await client.getLogs(lines: lines, file: file)
                apply(logs: dto.logs, totalLines: dto.totalLines)
                self.availableFiles = dto.availableFiles
                if selectedFile.isEmpty {
                    self.selectedFile = dto.logFile
                }
                self.isOfflineMode = false
                bannerError.clearPollError()
                await parseTask?.value
                return
            } catch {
                // Server HTTP call failed while running; fall back to local disk logs
                // rather than surfacing a connection error banner.
                await loadFromDisk(file: file)
                return
            }
        }

        await loadFromDisk(file: file)
    }

}
