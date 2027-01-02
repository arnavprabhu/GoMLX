// Record view of the Logs screen. Same rules as the web UI's logs.js.

import Foundation

enum LogLevel: String, CaseIterable, Comparable, Sendable {
    case trace = "TRACE"
    case debug = "DEBUG"
    case info = "INFO"
    case warning = "WARNING"
    case error = "ERROR"
    case critical = "CRITICAL"

    static func < (lhs: LogLevel, rhs: LogLevel) -> Bool {
        allCases.firstIndex(of: lhs)! < allCases.firstIndex(of: rhs)!
    }
}

/// One header line and the lines under it.
struct LogRecord: Sendable {
    /// Absolute line number in the file, so it stays the same while the
    /// record is in the window.
    let line: Int
    let time: String
    let module: String
    /// Nil for the lines before the first header: the window cut that record.
    let level: LogLevel?
    var message: String
    /// Original unparsed lines for this record (header + continuations), preserving
    /// any optional `[request_id]` prefix so raw-mode filtering reuses parsed records.
    var rawText: String = ""
    var lineCount = 1

    var firstLine: Substring { message.prefix { $0 != "\n" } }
}

struct LogRow: Identifiable, Sendable {
    let record: LogRecord
    /// One time per consecutive identical record.
    var times: [String]

    var id: Int { record.line }
}

enum LogMemoryField: CaseIterable, Sendable {
    case usage, watermark, ceiling, peak
}

enum LogParser {
    static let aggregateFrom = LogLevel.warning
    static let occurrenceLimit = 200

    private static let stamp = Array("0000-00-00 00:00:00,000".utf8)

    /// `totalLines` is the line count of the file that `text` is the tail of.
    static func parse(_ text: String, totalLines: Int) -> [LogRecord] {
        var lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        if lines.last?.isEmpty == true { lines.removeLast() }
        let first = max(0, totalLines - lines.count)
        var records: [LogRecord] = []
        records.reserveCapacity(lines.count)
        var open: LogRecord?
        for (index, line) in lines.enumerated() {
            if let header = header(line) {
                if let open { records.append(open) }
                open = LogRecord(
                    line: first + index,
                    time: String(header.time),
                    module: String(header.module),
                    level: header.level,
                    message: String(header.message),
                    rawText: String(line)
                )
            } else if open != nil {
                open?.message.append("\n")
                open?.message.append(contentsOf: line)
                open?.rawText.append("\n")
                open?.rawText.append(contentsOf: line)
                open?.lineCount += 1
            } else {
                open = LogRecord(
                    line: first + index,
                    time: "",
                    module: "",
                    level: nil,
                    message: String(line),
                    rawText: String(line)
                )
            }
        }
        if let open { records.append(open) }
        return records
    }

    private static func normalizedQuery(_ query: String) -> String {
        query.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func matches(_ record: LogRecord, needle: String) -> Bool {
        guard !needle.isEmpty else { return true }
        return record.message.range(of: needle, options: .caseInsensitive) != nil
            || record.module.range(of: needle, options: .caseInsensitive) != nil
            || (record.level?.rawValue.range(of: needle, options: .caseInsensitive) != nil)
            || record.time.range(of: needle, options: .caseInsensitive) != nil
    }

    /// Consecutive identical records from WARNING up become one row. A hidden
    /// record ends a run.
    static func rows(_ records: [LogRecord], minLevel: LogLevel, query: String = "") -> [LogRow] {
        let needle = normalizedQuery(query)
        var rows: [LogRow] = []
        rows.reserveCapacity(records.count)
        var runOpen = false
        for record in records {
            if let level = record.level, level < minLevel {
                runOpen = false
                continue
            }
            if !matches(record, needle: needle) {
                runOpen = false
                continue
            }
            if runOpen, let level = record.level, level >= aggregateFrom,
               let last = rows.last?.record, last.level == level,
               last.module == record.module, last.message == record.message {
                rows[rows.count - 1].times.append(record.time)
                continue
            }
            rows.append(LogRow(record: record, times: [record.time]))
            runOpen = true
        }
        return rows
    }

    /// Projects filtered raw log text directly from already-parsed `records`,
    /// avoiding re-splitting and re-parsing headers.
    static func filter(
        _ records: [LogRecord],
        originalText: String? = nil,
        minLevel: LogLevel,
        query: String = ""
    ) -> String {
        let needle = normalizedQuery(query)
        if minLevel == .trace && needle.isEmpty {
            if let originalText {
                return originalText
            }
            return records.map(\.rawText).joined(separator: "\n")
        }

        let hasTrailingNewline = originalText?.hasSuffix("\n") ?? false
        var out: [String] = []
        out.reserveCapacity(records.count)
        var includedLast = false
        let lastIndex = records.count - 1
        for (index, record) in records.enumerated() {
            if let level = record.level, level < minLevel { continue }
            if !needle.isEmpty, record.rawText.range(of: needle, options: .caseInsensitive) == nil {
                continue
            }
            out.append(record.rawText)
            if index == lastIndex {
                includedLast = true
            }
        }
        var result = out.joined(separator: "\n")
        if includedLast && hasTrailingNewline {
            result.append("\n")
        }
        return result
    }

    /// The window without the records below `minLevel` or not matching `query`.
    /// Lines before the first header are kept when level-only filtering is active.
    static func filter(_ text: String, minLevel: LogLevel, query: String = "") -> String {
        let needle = normalizedQuery(query)
        guard minLevel > .trace || !needle.isEmpty else { return text }

        var groups: [(level: LogLevel?, lines: [Substring])] = []
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            if let header = header(line) {
                groups.append((level: header.level, lines: [line]))
            } else if !groups.isEmpty {
                groups[groups.count - 1].lines.append(line)
            } else {
                groups.append((level: nil, lines: [line]))
            }
        }

        var out: [Substring] = []
        for group in groups {
            if let level = group.level, level < minLevel { continue }
            if !needle.isEmpty {
                let joined = group.lines.joined(separator: "\n")
                if joined.range(of: needle, options: .caseInsensitive) == nil { continue }
            }
            out.append(contentsOf: group.lines)
        }
        return out.joined(separator: "\n")
    }

    /// The numbers in a memory-guard message, as the server wrote them.
    static func memoryGuard(_ message: String) -> [LogMemoryField: String]? {
        let markers = ["process memory limit exceeded", "Prefill would require",
                       "Hard memory pressure", "due to memory pressure", "raise memory_guard_tier"]
        guard markers.contains(where: { message.contains($0) }) else { return nil }

        func number(_ regex: Regex<(Substring, Substring)>) -> String? {
            message.firstMatch(of: regex).map { String($0.1) }
        }
        var fields: [LogMemoryField: String] = [:]
        fields[.usage] = number(/\(usage ([\d.]+) GB/) ?? number(/\(current ([\d.]+) GB/)
        fields[.watermark] = number(/abort threshold \(hard watermark\) ([\d.]+) GB/)
        fields[.ceiling] = number(/\b[a-z_\/]+ ceiling (?:is )?([\d.]+) GB/)
        fields[.peak] = number(/require ~?([\d.]+) GB peak/)
        return fields.isEmpty ? nil : fields
    }

    /// `asctime - name - LEVEL - [request_id] - message`, request id optional.
    private static func header(_ line: Substring)
        -> (time: Substring, module: Substring, level: LogLevel, message: Substring)?
    {
        let fields = line.split(separator: " - ", maxSplits: 3, omittingEmptySubsequences: false)
        guard fields.count == 4,
              fields[0].utf8.elementsEqual(stamp, by: { byte, mask in
                  mask == UInt8(ascii: "0") ? (0x30...0x39).contains(byte) : byte == mask
              }),
              let level = LogLevel(rawValue: String(fields[2]))
        else { return nil }
        var message = fields[3]
        if message.hasPrefix("["), let end = message.range(of: "] - ") {
            message = message[end.upperBound...]
        }
        return (fields[0], fields[1], level, message)
    }
}

// MARK: - Local disk log reader

/// Reads `server.log` and rotated `server.log.*` archives directly from disk
/// when the local HTTP server is offline or unreachable. All methods are pure
/// `nonisolated` file I/O intended to run off `@MainActor`.
enum LocalLogReader {
    static let minLines = 1
    static let maxLines = 20_000
    static let chunkSize = 64 * 1024
    static let defaultMaxBytes: UInt64 = 16 * 1024 * 1024
    static let maxTotalCountFileBytes: UInt64 = 32 * 1024 * 1024

    static func clampLines(_ lines: Int) -> Int {
        min(max(minLines, lines), maxLines)
    }

    static func isValidFilename(_ filename: String) -> Bool {
        guard !filename.isEmpty,
              !filename.contains("/"),
              !filename.contains("\\"),
              !filename.contains(".."),
              !filename.contains("\0")
        else { return false }
        return true
    }

    static func validateFilename(_ filename: String, in directory: URL) -> Bool {
        guard isValidFilename(filename) else { return false }
        let resolvedDir = directory.resolvingSymlinksInPath().standardizedFileURL
        let candidate = directory.appending(path: filename, directoryHint: .notDirectory).resolvingSymlinksInPath().standardizedFileURL
        return candidate.deletingLastPathComponent().path == resolvedDir.path
    }

    /// Returns available server log filenames in `directory`, with the active
    /// `server.log` first (when present) and rotated `server.log.*` archives
    /// sorted newest-first.
    static func listLogFiles(in directory: URL, activeFilename: String = "server.log") -> [String] {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey, .contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        var matched: [(name: String, modified: Date)] = []
        for url in entries {
            let name = url.lastPathComponent
            guard isValidFilename(name),
                  name == activeFilename || name.hasPrefix(activeFilename + ".")
                      || (name.hasPrefix("server") && (name.hasSuffix(".log") || name.contains(".log.")))
            else { continue }
            let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .contentModificationDateKey])
            guard values?.isRegularFile == true else { continue }
            matched.append((name: name, modified: values?.contentModificationDate ?? .distantPast))
        }

        matched.sort { lhs, rhs in
            if lhs.name == activeFilename && rhs.name != activeFilename { return true }
            if rhs.name == activeFilename && lhs.name != activeFilename { return false }
            if lhs.modified != rhs.modified {
                return lhs.modified > rhs.modified
            }
            return lhs.name > rhs.name
        }
        return matched.map(\.name)
    }

    /// Reads the last `lines` lines from `fileURL` using reverse-seek chunk reads
    /// from EOF with a hard `maxBytes` memory bound.
    static func tail(
        fileURL: URL,
        lines: Int,
        maxBytes: UInt64 = defaultMaxBytes,
        countTotal: Bool = true
    ) throws -> (content: String, totalLines: Int) {
        let capped = clampLines(lines)
        let fm = FileManager.default
        guard fm.fileExists(atPath: fileURL.path) else {
            return ("", 0)
        }

        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }

        let fileSize = try handle.seekToEnd()
        guard fileSize > 0 else {
            return ("", 0)
        }

        var pos = fileSize
        var bytesRead: UInt64 = 0
        var chunks: [Data] = []
        var neededNewlines: Int?
        var endedWithNewline = false
        var newlinesFound = 0
        var reachedBOF = true
        var hitByteLimit = false

        while pos > 0 {
            let remainingBudget = maxBytes > bytesRead ? maxBytes - bytesRead : 0
            if remainingBudget == 0 {
                reachedBOF = false
                hitByteLimit = true
                break
            }
            let step = min(UInt64(chunkSize), min(pos, remainingBudget))
            let readStart = pos - step
            try handle.seek(toOffset: readStart)
            guard let chunk = try handle.read(upToCount: Int(step)), !chunk.isEmpty else {
                break
            }
            bytesRead += UInt64(chunk.count)

            if neededNewlines == nil {
                endedWithNewline = chunk.last == 0x0A
                neededNewlines = endedWithNewline ? capped + 1 : capped
            }

            let chunkNewlines = countNewlines(in: chunk)
            if let needed = neededNewlines, newlinesFound + chunkNewlines >= needed {
                var remaining = needed - newlinesFound
                var splitIndex = chunk.endIndex
                var idx = chunk.endIndex
                while idx > chunk.startIndex && remaining > 0 {
                    idx = chunk.index(before: idx)
                    if chunk[idx] == 0x0A {
                        remaining -= 1
                        if remaining == 0 {
                            splitIndex = chunk.index(after: idx)
                        }
                    }
                }
                chunks.append(chunk[splitIndex...])
                reachedBOF = false
                break
            }

            chunks.append(chunk)
            newlinesFound += chunkNewlines
            pos = readStart
        }

        var combined = Data()
        combined.reserveCapacity(chunks.reduce(0) { $0 + $1.count })
        for chunk in chunks.reversed() {
            combined.append(chunk)
        }

        if hitByteLimit, let firstNewline = combined.firstIndex(of: 0x0A) {
            let after = combined.index(after: firstNewline)
            if after < combined.endIndex {
                combined = Data(combined[after...])
            }
        }

        let content = String(decoding: combined, as: UTF8.self)
        guard countTotal else {
            return (content, 0)
        }

        if reachedBOF {
            let total = newlinesFound + (endedWithNewline ? 0 : 1)
            return (content, total)
        }

        if fileSize <= maxTotalCountFileBytes {
            try handle.seek(toOffset: 0)
            var totalNewlines = 0
            while let chunk = try handle.read(upToCount: chunkSize), !chunk.isEmpty {
                totalNewlines += countNewlines(in: chunk)
            }
            let total = totalNewlines + (endedWithNewline ? 0 : 1)
            return (content, total)
        }

        let tailNewlines = countNewlines(in: combined)
        let tailLines = combined.isEmpty ? 0 : tailNewlines + (combined.last == 0x0A ? 0 : 1)
        return (content, tailLines)
    }

    /// Loads `LogsDTO` directly from the local log directory.
    static func loadLogs(logURL: URL, lines: Int, file: String? = nil) throws -> LogsDTO {
        let logDir = logURL.deletingLastPathComponent()
        let activeName = logURL.lastPathComponent
        let available = listLogFiles(in: logDir, activeFilename: activeName)

        let requested = file?.trimmingCharacters(in: .whitespacesAndNewlines)
        let targetName: String
        if let requested, !requested.isEmpty, validateFilename(requested, in: logDir) {
            targetName = requested
        } else if available.contains(activeName) {
            targetName = activeName
        } else if let first = available.first {
            targetName = first
        } else {
            targetName = activeName
        }

        let targetURL = logDir.appending(path: targetName, directoryHint: .notDirectory)
        let (content, totalLines) = try tail(fileURL: targetURL, lines: lines, countTotal: true)
        return LogsDTO(
            logs: content,
            totalLines: totalLines,
            logFile: targetName,
            availableFiles: available
        )
    }

    private static func countNewlines(in data: Data) -> Int {
        var count = 0
        for byte in data where byte == 0x0A {
            count += 1
        }
        return count
    }
}
