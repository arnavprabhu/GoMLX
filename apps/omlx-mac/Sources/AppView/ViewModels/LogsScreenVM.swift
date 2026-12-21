import SwiftUI
import AppKit
import UniformTypeIdentifiers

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
    static func export(client: OMLXClient, lines: Int = 2000) async throws -> Bool {
        let data = try await client.downloadDiagnosticBundle(lines: lines, includeLogs: true)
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
        try data.write(to: url, options: .atomic)
        return true
    }
}

enum LogViewMode: Sendable {
    case table, raw
}

@MainActor
@Observable
final class LogsScreenVM {
    // Defaults match the web UI log viewer.
    var lines: Int = 500
    var selectedFile: String = "" {
        didSet { if selectedFile != oldValue { selectedRowID = nil } }
    }
    var viewMode: LogViewMode = .table
    var minLevel: LogLevel = .trace {
        didSet {
            selectedRowID = nil
            rebuildRows()
        }
    }
    var searchQuery: String = "" {
        didSet {
            selectedRowID = nil
            rebuildRows()
        }
    }
    var autoScroll = true
    var selectedRowID: Int?
    private(set) var logText: String = ""
    private(set) var rawText: String = ""
    private(set) var rows: [LogRow] = []
    var availableFiles: [String] = []
    var lastError: String?
    private(set) var isLoading: Bool = false
    private(set) var isExportingDiagnostics: Bool = false
    private(set) var totalLines: Int = 0
    private(set) var refreshKey: Int = 0

    @ObservationIgnored
    private var records: [LogRecord] = []
    @ObservationIgnored
    private weak var client: OMLXClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?

    var selectedRow: LogRow? {
        rows.first { $0.id == selectedRowID }
    }

    var subtitle: String {
        guard !logText.isEmpty else { return "" }
        return String(localized: "logs.subtitle.line_count",
                      defaultValue: "Lines: \(totalLines)",
                      comment: "Section header subtitle on the Logs screen; placeholder is the total number of log lines")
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

    func start(client: OMLXClient) async {
        self.client = client
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.tick()
                try? await Task.sleep(for: .seconds(5))
            }
        }
    }

    func stop() {
        pollTask?.cancel()
        pollTask = nil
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
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(viewMode == .raw ? rawText : logText, forType: .string)
    }

    func exportDiagnostics() async {
        guard let client, !isExportingDiagnostics else { return }
        isExportingDiagnostics = true
        defer { isExportingDiagnostics = false }
        do {
            _ = try await DiagnosticBundleExporter.export(client: client)
            self.lastError = nil
        } catch {
            self.lastError = error.omlxDescription
        }
    }

    func apply(logs: String, totalLines: Int) {
        guard logs != logText || totalLines != self.totalLines else { return }
        logText = logs
        self.totalLines = totalLines
        records = LogParser.parse(logs, totalLines: totalLines)
        rebuildRows()
    }

    private func rebuildRows() {
        rows = LogParser.rows(records, minLevel: minLevel, query: searchQuery)
        rawText = LogParser.filter(logText, minLevel: minLevel, query: searchQuery)
        if let id = selectedRowID, !rows.contains(where: { $0.id == id }) {
            selectedRowID = nil
        }
    }

    private func tick() async {
        guard let client else { return }
        isLoading = true
        defer { isLoading = false }

        let file = selectedFile.isEmpty ? nil : selectedFile
        do {
            let dto = try await client.getLogs(lines: lines, file: file)
            apply(logs: dto.logs, totalLines: dto.totalLines)
            self.availableFiles = dto.availableFiles
            if selectedFile.isEmpty {
                self.selectedFile = dto.logFile
            }
            self.lastError = nil
        } catch {
            self.lastError = error.omlxDescription
        }
    }

}
