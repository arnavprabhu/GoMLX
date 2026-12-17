// Persistent Ask AI conversation history stored as JSON under Application
// Support alongside ask-ai.json. Threads are archived automatically whenever
// turns finish or a conversation resets so nothing is silently lost.

import Foundation
import Observation

struct AskAIHistoryImage: Codable, Equatable, Sendable {
    let id: UUID
    let jpegData: Data
}

struct AskAIHistoryTurn: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    let question: String
    var images: [AskAIHistoryImage] = []
    var files: [AskAIFile] = []
    var answer: String = ""
    var reasoning: String = ""
    var error: String?
    var wasStopped: Bool = false
    var activities: [AskAIToolActivity] = []
    var exchanges: [ChatMessage] = []
    var replyStart: Int = 0
}

struct AskAIHistoryThread: Identifiable, Codable, Equatable, Sendable {
    let id: UUID
    var title: String
    var createdAt: Date
    var updatedAt: Date
    var profile: AskAIProfile
    var command: String?
    var turns: [AskAIHistoryTurn]

    var modelName: String { profile.model }

    static func derivedTitle(from turns: [AskAIConversation.Turn]) -> String {
        if let first = turns.first {
            let trimmed = first.question.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                let firstLine = trimmed.prefix { !$0.isNewline }
                return String(firstLine.prefix(80))
            }
            if let file = first.files.first {
                return file.filename
            }
            if !first.images.isEmpty {
                return String(
                    localized: "askai.history.image_title",
                    defaultValue: "Image conversation",
                    comment: "Fallback history title for an image-only Ask AI thread"
                )
            }
        }
        return String(
            localized: "askai.history.untitled",
            defaultValue: "Untitled conversation",
            comment: "Fallback history title for an Ask AI thread with no prompt text"
        )
    }

    static func relativeTimestamp(for date: Date, now: Date = Date()) -> String {
        let elapsed = max(0, now.timeIntervalSince(date))
        if elapsed < 60 {
            return String(
                localized: "askai.history.time.just_now",
                defaultValue: "Just now",
                comment: "Relative timestamp for an Ask AI thread updated less than a minute ago"
            )
        }
        let minutes = Int(elapsed / 60)
        if minutes < 60 {
            return String(
                localized: "askai.history.time.minutes",
                defaultValue: "\(minutes)m ago",
                comment: "Relative timestamp in minutes for an Ask AI history thread"
            )
        }
        let hours = Int(elapsed / 3600)
        if hours < 24 {
            return String(
                localized: "askai.history.time.hours",
                defaultValue: "\(hours)h ago",
                comment: "Relative timestamp in hours for an Ask AI history thread"
            )
        }
        let days = Int(elapsed / 86400)
        if days == 1 {
            return String(
                localized: "askai.history.time.yesterday",
                defaultValue: "Yesterday",
                comment: "Relative timestamp for an Ask AI history thread from yesterday"
            )
        }
        return String(
            localized: "askai.history.time.days",
            defaultValue: "\(days)d ago",
            comment: "Relative timestamp in days for an Ask AI history thread"
        )
    }

    func matches(query: String) -> Bool {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !needle.isEmpty else { return true }
        if title.localizedCaseInsensitiveContains(needle) { return true }
        if modelName.localizedCaseInsensitiveContains(needle) { return true }
        return turns.contains { turn in
            turn.question.localizedCaseInsensitiveContains(needle)
                || turn.answer.localizedCaseInsensitiveContains(needle)
                || turn.files.contains { $0.filename.localizedCaseInsensitiveContains(needle) }
        }
    }
}

@MainActor
@Observable
final class AskAIHistoryStore {
    static let maxThreads = 50

    private(set) var threads: [AskAIHistoryThread] = []

    @ObservationIgnored private let url: URL
    @ObservationIgnored private var saveTask: Task<Void, Never>?

    init(url: URL = AppConfig.appSupportURL().appendingPathComponent("ask-ai-history.json")) {
        self.url = url
        if let loaded = Self.read(from: url) {
            self.threads = Self.normalized(loaded)
        } else {
            Self.backUpUnreadable(url)
            self.threads = []
        }
    }

    func upsert(_ thread: AskAIHistoryThread) {
        guard !thread.turns.isEmpty else { return }
        if let index = threads.firstIndex(where: { $0.id == thread.id }) {
            guard threads[index] != thread else { return }
            threads[index] = thread
        } else {
            threads.insert(thread, at: 0)
        }
        threads = Self.normalized(threads)
        scheduleSave()
    }

    func delete(_ id: UUID) {
        let before = threads.count
        threads.removeAll { $0.id == id }
        guard threads.count != before else { return }
        scheduleSave()
    }

    /// Writes pending changes now. Called on termination.
    func flush() {
        guard saveTask != nil else { return }
        saveTask?.cancel()
        saveTask = nil
        write()
    }

    private func scheduleSave() {
        saveTask?.cancel()
        saveTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(400))
            guard !Task.isCancelled, let self else { return }
            self.saveTask = nil
            self.write()
        }
    }

    private func write() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(threads) else { return }
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        try? data.write(to: url, options: [.atomic])
    }

    private static func read(from url: URL) -> [AskAIHistoryThread]? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode([AskAIHistoryThread].self, from: data)
    }

    private static func normalized(_ threads: [AskAIHistoryThread]) -> [AskAIHistoryThread] {
        var seen = Set<UUID>()
        let unique = threads
            .filter { !$0.turns.isEmpty && seen.insert($0.id).inserted }
            .sorted { $0.updatedAt > $1.updatedAt }
        return Array(unique.prefix(maxThreads))
    }

    private static func backUpUnreadable(_ url: URL) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path) else { return }
        let backup = url.appendingPathExtension("bak")
        try? fm.removeItem(at: backup)
        try? fm.copyItem(at: url, to: backup)
    }
}
