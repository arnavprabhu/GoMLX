// Persistent Ask AI conversation history stored under Application Support in
// an `ask-ai-history/` directory alongside `ask-ai-history.json`. Each thread
// lives in its own compact JSON file with binary attachments stored as raw
// immutable blob files, and all disk I/O and thumbnail decoding run off
// `@MainActor` on `AskAIHistoryPersistence`.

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

    fileprivate var hasBinaryAttachments: Bool {
        turns.contains { !$0.images.isEmpty || !$0.files.isEmpty }
    }

    fileprivate var hasImages: Bool {
        turns.contains { !$0.images.isEmpty }
    }

    fileprivate func dehydratedSummary() -> AskAIHistoryThread {
        AskAIHistoryThread(
            id: id,
            title: title,
            createdAt: createdAt,
            updatedAt: updatedAt,
            profile: profile,
            command: command,
            turns: turns.map { turn in
                AskAIHistoryTurn(
                    id: turn.id,
                    question: turn.question,
                    images: turn.images.map { AskAIHistoryImage(id: $0.id, jpegData: Data()) },
                    files: turn.files.map { AskAIFile(id: $0.id, filename: $0.filename, mimeType: $0.mimeType, data: Data()) },
                    answer: turn.answer
                )
            }
        )
    }
}

struct AskAIHydratedTurn: Identifiable, Equatable, Sendable {
    let id: UUID
    let question: String
    var images: [AskAIImage]
    var files: [AskAIFile]
    var answer: String
    var reasoning: String
    var error: String?
    var wasStopped: Bool
    var activities: [AskAIToolActivity]
    var exchanges: [ChatMessage]
    var replyStart: Int
}

struct AskAIHydratedThread: Identifiable, Equatable, Sendable {
    let thread: AskAIHistoryThread
    let turns: [AskAIHydratedTurn]

    var id: UUID { thread.id }
}

fileprivate struct StoredImageRef: Codable, Equatable, Sendable {
    let id: UUID
}

fileprivate struct StoredFileRef: Codable, Equatable, Sendable {
    let id: UUID
    let filename: String
    let mimeType: String
}

fileprivate struct StoredTurn: Codable, Equatable, Sendable {
    let id: UUID
    let question: String
    var images: [StoredImageRef]
    var files: [StoredFileRef]
    var answer: String
    var reasoning: String
    var error: String?
    var wasStopped: Bool
    var activities: [AskAIToolActivity]
    var exchanges: [ChatMessage]
    var replyStart: Int
}

fileprivate struct StoredThread: Codable, Equatable, Sendable {
    let id: UUID
    var title: String
    var createdAt: Date
    var updatedAt: Date
    var profile: AskAIProfile
    var command: String?
    var turns: [StoredTurn]

    init(from thread: AskAIHistoryThread) {
        self.id = thread.id
        self.title = thread.title
        self.createdAt = thread.createdAt
        self.updatedAt = thread.updatedAt
        self.profile = thread.profile
        self.command = thread.command
        self.turns = thread.turns.map { turn in
            StoredTurn(
                id: turn.id,
                question: turn.question,
                images: turn.images.map { StoredImageRef(id: $0.id) },
                files: turn.files.map { StoredFileRef(id: $0.id, filename: $0.filename, mimeType: $0.mimeType) },
                answer: turn.answer,
                reasoning: turn.reasoning,
                error: turn.error,
                wasStopped: turn.wasStopped,
                activities: turn.activities,
                exchanges: turn.exchanges,
                replyStart: turn.replyStart
            )
        }
    }

    func indexEntry() -> IndexEntry {
        IndexEntry(
            id: id,
            title: title,
            createdAt: createdAt,
            updatedAt: updatedAt,
            profile: profile,
            command: command,
            turns: turns.map { turn in
                IndexTurn(
                    id: turn.id,
                    question: turn.question,
                    answer: turn.answer,
                    imageIDs: turn.images.map(\.id),
                    files: turn.files
                )
            }
        )
    }
}

fileprivate struct IndexTurn: Codable, Equatable, Sendable {
    let id: UUID
    let question: String
    var answer: String
    var imageIDs: [UUID]
    var files: [StoredFileRef]
}

fileprivate struct IndexEntry: Codable, Equatable, Sendable {
    let id: UUID
    var title: String
    var createdAt: Date
    var updatedAt: Date
    var profile: AskAIProfile
    var command: String?
    var turns: [IndexTurn]

    init(
        id: UUID,
        title: String,
        createdAt: Date,
        updatedAt: Date,
        profile: AskAIProfile,
        command: String?,
        turns: [IndexTurn]
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.profile = profile
        self.command = command
        self.turns = turns
    }

    init(from thread: AskAIHistoryThread) {
        self.id = thread.id
        self.title = thread.title
        self.createdAt = thread.createdAt
        self.updatedAt = thread.updatedAt
        self.profile = thread.profile
        self.command = thread.command
        self.turns = thread.turns.map { turn in
            IndexTurn(
                id: turn.id,
                question: turn.question,
                answer: turn.answer,
                imageIDs: turn.images.map(\.id),
                files: turn.files.map { StoredFileRef(id: $0.id, filename: $0.filename, mimeType: $0.mimeType) }
            )
        }
    }

    func summaryThread() -> AskAIHistoryThread {
        AskAIHistoryThread(
            id: id,
            title: title,
            createdAt: createdAt,
            updatedAt: updatedAt,
            profile: profile,
            command: command,
            turns: turns.map { turn in
                AskAIHistoryTurn(
                    id: turn.id,
                    question: turn.question,
                    images: turn.imageIDs.map { AskAIHistoryImage(id: $0, jpegData: Data()) },
                    files: turn.files.map { AskAIFile(id: $0.id, filename: $0.filename, mimeType: $0.mimeType, data: Data()) },
                    answer: turn.answer
                )
            }
        )
    }

    var referencedBlobNames: [String] {
        var names: [String] = []
        for turn in turns {
            for imageID in turn.imageIDs {
                names.append("\(imageID.uuidString).jpg")
            }
            for file in turn.files {
                names.append("\(file.id.uuidString).bin")
            }
        }
        return names
    }
}

fileprivate struct HistoryIndex: Codable, Sendable {
    var version: Int = 1
    var threads: [IndexEntry]
}

fileprivate struct PersistenceBatch: Sendable {
    let upserts: [AskAIHistoryThread]
    let deletes: Set<UUID>
    let indexEntries: [IndexEntry]
    let isPartialIndex: Bool
}

actor AskAIHistoryPersistence {
    nonisolated let legacyURL: URL
    nonisolated let directoryURL: URL
    nonisolated let indexURL: URL
    nonisolated let threadsDirectoryURL: URL
    nonisolated let blobsDirectoryURL: URL

    private let maxThreads: Int
    private var directoriesEnsured = false

    init(legacyURL: URL, maxThreads: Int = AskAIHistoryStore.maxThreads) {
        if legacyURL.pathExtension.lowercased() == "json" {
            self.legacyURL = legacyURL
            self.directoryURL = legacyURL.deletingPathExtension()
        } else {
            self.legacyURL = legacyURL.appendingPathExtension("json")
            self.directoryURL = legacyURL
        }
        self.indexURL = self.directoryURL.appending(path: "index.json", directoryHint: .notDirectory)
        self.threadsDirectoryURL = self.directoryURL.appending(path: "threads", directoryHint: .isDirectory)
        self.blobsDirectoryURL = self.directoryURL.appending(path: "blobs", directoryHint: .isDirectory)
        self.maxThreads = maxThreads
    }

    func loadIndex() -> [AskAIHistoryThread] {
        loadIndexEntries().map { $0.summaryThread() }
    }

    fileprivate func apply(_ batch: PersistenceBatch) {
        guard !batch.upserts.isEmpty || !batch.deletes.isEmpty || !batch.isPartialIndex else { return }
        ensureDirectories()

        let previousEntries: [IndexEntry]
        let finalEntries: [IndexEntry]
        var deletedIDs = batch.deletes

        if batch.isPartialIndex {
            previousEntries = loadIndexEntries()
            var merged = previousEntries
            merged.removeAll { deletedIDs.contains($0.id) }
            for thread in batch.upserts {
                let entry = IndexEntry(from: thread)
                if let index = merged.firstIndex(where: { $0.id == thread.id }) {
                    merged[index] = entry
                } else {
                    merged.insert(entry, at: 0)
                }
            }
            let beforeIDs = Set(merged.map(\.id))
            finalEntries = normalizeEntries(merged)
            let afterIDs = Set(finalEntries.map(\.id))
            deletedIDs.formUnion(beforeIDs.subtracting(afterIDs))
        } else {
            previousEntries = (deletedIDs.isEmpty && !batch.upserts.isEmpty) ? readExistingIndexEntries() : []
            finalEntries = normalizeEntries(batch.indexEntries)
        }

        let previousByID = Dictionary(
            previousEntries.map { ($0.id, $0) },
            uniquingKeysWith: { first, _ in first }
        )
        let droppedBlobs = batch.upserts.contains { thread in
            guard let previous = previousByID[thread.id] else { return false }
            let previousBlobs = Set(previous.referencedBlobNames)
            guard !previousBlobs.isEmpty else { return false }
            let currentBlobs = Set(IndexEntry(from: thread).referencedBlobNames)
            return !previousBlobs.isSubset(of: currentBlobs)
        }

        let activeIDs = Set(finalEntries.map(\.id))
        for thread in batch.upserts where activeIDs.contains(thread.id) {
            writeThreadAndNewBlobs(thread)
        }

        let fm = FileManager.default
        for id in deletedIDs where !activeIDs.contains(id) {
            try? fm.removeItem(at: threadURL(for: id))
        }

        writeIndex(finalEntries)

        if !deletedIDs.isEmpty || droppedBlobs {
            garbageCollect(activeEntries: finalEntries, activeIDs: activeIDs)
        }
    }

    func loadThread(id: UUID) -> AskAIHydratedThread? {
        let url = threadURL(for: id)
        guard let data = try? Data(contentsOf: url),
              let stored = try? makeDecoder().decode(StoredThread.self, from: data)
        else { return nil }

        var hydratedTurns: [AskAIHydratedTurn] = []
        var historyTurns: [AskAIHistoryTurn] = []
        hydratedTurns.reserveCapacity(stored.turns.count)
        historyTurns.reserveCapacity(stored.turns.count)

        for turn in stored.turns {
            var images: [AskAIImage] = []
            var historyImages: [AskAIHistoryImage] = []
            for imageRef in turn.images {
                let blobURL = imageBlobURL(for: imageRef.id)
                guard let jpegData = try? Data(contentsOf: blobURL),
                      let image = AskAIImage(id: imageRef.id, jpegData: jpegData)
                else { continue }
                images.append(image)
                historyImages.append(AskAIHistoryImage(id: imageRef.id, jpegData: jpegData))
            }

            var files: [AskAIFile] = []
            for fileRef in turn.files {
                let blobURL = fileBlobURL(for: fileRef.id)
                guard let fileData = try? Data(contentsOf: blobURL) else { continue }
                files.append(AskAIFile(
                    id: fileRef.id,
                    filename: fileRef.filename,
                    mimeType: fileRef.mimeType,
                    data: fileData
                ))
            }

            hydratedTurns.append(AskAIHydratedTurn(
                id: turn.id,
                question: turn.question,
                images: images,
                files: files,
                answer: turn.answer,
                reasoning: turn.reasoning,
                error: turn.error,
                wasStopped: turn.wasStopped,
                activities: turn.activities,
                exchanges: turn.exchanges,
                replyStart: turn.replyStart
            ))
            historyTurns.append(AskAIHistoryTurn(
                id: turn.id,
                question: turn.question,
                images: historyImages,
                files: files,
                answer: turn.answer,
                reasoning: turn.reasoning,
                error: turn.error,
                wasStopped: turn.wasStopped,
                activities: turn.activities,
                exchanges: turn.exchanges,
                replyStart: turn.replyStart
            ))
        }

        let thread = AskAIHistoryThread(
            id: stored.id,
            title: stored.title,
            createdAt: stored.createdAt,
            updatedAt: stored.updatedAt,
            profile: stored.profile,
            command: stored.command,
            turns: historyTurns
        )
        return AskAIHydratedThread(thread: thread, turns: hydratedTurns)
    }

    func hydrate(_ thread: AskAIHistoryThread) -> AskAIHydratedThread {
        let turns = thread.turns.map { saved in
            AskAIHydratedTurn(
                id: saved.id,
                question: saved.question,
                images: saved.images.compactMap { AskAIImage(id: $0.id, jpegData: $0.jpegData) },
                files: saved.files,
                answer: saved.answer,
                reasoning: saved.reasoning,
                error: saved.error,
                wasStopped: saved.wasStopped,
                activities: saved.activities,
                exchanges: saved.exchanges,
                replyStart: saved.replyStart
            )
        }
        return AskAIHydratedThread(thread: thread, turns: turns)
    }

    func barrier() {}

    // MARK: - Private Disk Helpers

    private func readExistingIndexEntries() -> [IndexEntry] {
        let fm = FileManager.default
        guard fm.fileExists(atPath: indexURL.path),
              let data = try? Data(contentsOf: indexURL),
              let index = try? makeDecoder().decode(HistoryIndex.self, from: data)
        else { return [] }
        return normalizeEntries(index.threads)
    }

    private func loadIndexEntries() -> [IndexEntry] {
        let fm = FileManager.default
        if fm.fileExists(atPath: indexURL.path) {
            if let data = try? Data(contentsOf: indexURL),
               let index = try? makeDecoder().decode(HistoryIndex.self, from: data) {
                return normalizeEntries(index.threads)
            }
            backUpUnreadable(indexURL)
            let rebuilt = rebuildIndexFromThreadsDirectory()
            if !rebuilt.isEmpty {
                writeIndex(rebuilt)
                return rebuilt
            }
        }

        if fm.fileExists(atPath: legacyURL.path) {
            return migrateLegacyFile()
        }

        let rebuilt = rebuildIndexFromThreadsDirectory()
        if !rebuilt.isEmpty {
            writeIndex(rebuilt)
        }
        return rebuilt
    }

    private func migrateLegacyFile() -> [IndexEntry] {
        let fm = FileManager.default
        guard let data = try? Data(contentsOf: legacyURL),
              let decoded = try? makeDecoder().decode([AskAIHistoryThread].self, from: data)
        else {
            backUpUnreadable(legacyURL)
            return []
        }

        let normalized = normalizeThreads(decoded)
        ensureDirectories()
        var entries: [IndexEntry] = []
        entries.reserveCapacity(normalized.count)
        for thread in normalized {
            writeThreadAndNewBlobs(thread)
            entries.append(IndexEntry(from: thread))
        }
        writeIndex(entries)

        let migratedURL = legacyURL.appendingPathExtension("migrated")
        try? fm.removeItem(at: migratedURL)
        try? fm.moveItem(at: legacyURL, to: migratedURL)
        return entries
    }

    private func rebuildIndexFromThreadsDirectory() -> [IndexEntry] {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(
            at: threadsDirectoryURL,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else { return [] }

        let decoder = makeDecoder()
        var entries: [IndexEntry] = []
        for url in urls where url.pathExtension.lowercased() == "json" {
            guard let data = try? Data(contentsOf: url),
                  let stored = try? decoder.decode(StoredThread.self, from: data)
            else { continue }
            entries.append(stored.indexEntry())
        }
        return normalizeEntries(entries)
    }

    private func writeThreadAndNewBlobs(_ thread: AskAIHistoryThread) {
        let fm = FileManager.default
        for turn in thread.turns {
            for image in turn.images {
                let blobURL = imageBlobURL(for: image.id)
                if !fm.fileExists(atPath: blobURL.path) {
                    try? image.jpegData.write(to: blobURL, options: [.atomic])
                }
            }
            for file in turn.files {
                let blobURL = fileBlobURL(for: file.id)
                if !fm.fileExists(atPath: blobURL.path) {
                    try? file.data.write(to: blobURL, options: [.atomic])
                }
            }
        }

        let stored = StoredThread(from: thread)
        guard let data = try? makeEncoder().encode(stored) else { return }
        try? data.write(to: threadURL(for: thread.id), options: [.atomic])
    }

    private func writeIndex(_ entries: [IndexEntry]) {
        ensureDirectories()
        let index = HistoryIndex(threads: entries)
        guard let data = try? makeEncoder().encode(index) else { return }
        try? data.write(to: indexURL, options: [.atomic])
    }

    private func garbageCollect(activeEntries: [IndexEntry], activeIDs: Set<UUID>) {
        let fm = FileManager.default
        var referencedBlobs = Set<String>()
        for entry in activeEntries {
            for name in entry.referencedBlobNames {
                referencedBlobs.insert(name)
            }
        }

        if let blobURLs = try? fm.contentsOfDirectory(
            at: blobsDirectoryURL,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) {
            for url in blobURLs where !referencedBlobs.contains(url.lastPathComponent) {
                try? fm.removeItem(at: url)
            }
        }

        let activeThreadFilenames = Set(activeIDs.map { "\($0.uuidString).json" })
        if let threadURLs = try? fm.contentsOfDirectory(
            at: threadsDirectoryURL,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) {
            for url in threadURLs where !activeThreadFilenames.contains(url.lastPathComponent) {
                try? fm.removeItem(at: url)
            }
        }
    }

    private func ensureDirectories() {
        let fm = FileManager.default
        if directoriesEnsured,
           fm.fileExists(atPath: threadsDirectoryURL.path),
           fm.fileExists(atPath: blobsDirectoryURL.path) {
            return
        }
        try? fm.createDirectory(at: threadsDirectoryURL, withIntermediateDirectories: true)
        try? fm.createDirectory(at: blobsDirectoryURL, withIntermediateDirectories: true)
        directoriesEnsured = true
    }

    private func threadURL(for id: UUID) -> URL {
        threadsDirectoryURL.appending(path: "\(id.uuidString).json", directoryHint: .notDirectory)
    }

    private func imageBlobURL(for id: UUID) -> URL {
        blobsDirectoryURL.appending(path: "\(id.uuidString).jpg", directoryHint: .notDirectory)
    }

    private func fileBlobURL(for id: UUID) -> URL {
        blobsDirectoryURL.appending(path: "\(id.uuidString).bin", directoryHint: .notDirectory)
    }

    private func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        return encoder
    }

    private func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }

    private func normalizeEntries(_ entries: [IndexEntry]) -> [IndexEntry] {
        var seen = Set<UUID>()
        let unique = entries
            .filter { !$0.turns.isEmpty && seen.insert($0.id).inserted }
            .sorted { $0.updatedAt > $1.updatedAt }
        return Array(unique.prefix(maxThreads))
    }

    private func normalizeThreads(_ threads: [AskAIHistoryThread]) -> [AskAIHistoryThread] {
        var seen = Set<UUID>()
        let unique = threads
            .filter { !$0.turns.isEmpty && seen.insert($0.id).inserted }
            .sorted { $0.updatedAt > $1.updatedAt }
        return Array(unique.prefix(maxThreads))
    }

    private func backUpUnreadable(_ url: URL) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path) else { return }
        let backup = url.appendingPathExtension("bak")
        try? fm.removeItem(at: backup)
        try? fm.copyItem(at: url, to: backup)
    }
}

@MainActor
@Observable
final class AskAIHistoryStore {
    struct PendingDeletion: Equatable, Sendable {
        let thread: AskAIHistoryThread
        let originalIndex: Int
        fileprivate let wasHydrated: Bool
        fileprivate let pendingUpsert: AskAIHistoryThread?
    }

    nonisolated static let maxThreads = 50
    nonisolated static let defaultUndoGraceDuration: Duration = .seconds(6)

    private(set) var threads: [AskAIHistoryThread] = []
    private(set) var hasLoaded = false
    private(set) var pendingDeletion: PendingDeletion?

    @ObservationIgnored let url: URL
    @ObservationIgnored let persistence: AskAIHistoryPersistence
    @ObservationIgnored let undoGraceDuration: Duration
    @ObservationIgnored private var saveTask: Task<Void, Never>?
    @ObservationIgnored private var undoTimerTask: Task<Void, Never>?
    @ObservationIgnored private var loadTask: Task<Void, Never>?
    @ObservationIgnored private var hydratedThreadIDs = Set<UUID>()
    @ObservationIgnored private var threadVersions: [UUID: Int] = [:]
    @ObservationIgnored private var pendingUpserts: [UUID: AskAIHistoryThread] = [:]
    @ObservationIgnored private var pendingDeletes = Set<UUID>()
    @ObservationIgnored private var deletedBeforeLoad = Set<UUID>()
    @ObservationIgnored private var indexDirty = false
    @ObservationIgnored private var inFlightWriteCount = 0

    init(
        url: URL = AppConfig.appSupportURL().appending(path: "ask-ai-history.json", directoryHint: .notDirectory),
        undoGraceDuration: Duration = AskAIHistoryStore.defaultUndoGraceDuration
    ) {
        self.url = url
        self.undoGraceDuration = undoGraceDuration
        self.persistence = AskAIHistoryPersistence(legacyURL: url, maxThreads: Self.maxThreads)
    }

    func loadIfNeeded() async {
        if hasLoaded { return }
        if let existing = loadTask {
            await existing.value
            return
        }
        let persistence = self.persistence
        let task = Task { [weak self] in
            let diskThreads = await persistence.loadIndex()
            self?.finishLoad(with: diskThreads)
        }
        loadTask = task
        await task.value
    }

    func upsert(_ thread: AskAIHistoryThread) {
        guard !thread.turns.isEmpty else { return }
        if pendingDeletion?.thread.id == thread.id {
            undoTimerTask?.cancel()
            undoTimerTask = nil
            pendingDeletion = nil
        }
        if let index = threads.firstIndex(where: { $0.id == thread.id }) {
            if hydratedThreadIDs.contains(thread.id), threads[index] == thread {
                return
            }
            threads[index] = thread
        } else {
            threads.insert(thread, at: 0)
        }

        let beforeIDs = Set(threads.map(\.id))
        threads = Self.normalized(threads)
        let afterIDs = Set(threads.map(\.id))
        let evictedIDs = beforeIDs.subtracting(afterIDs)

        for evictedID in evictedIDs {
            hydratedThreadIDs.remove(evictedID)
            pendingUpserts.removeValue(forKey: evictedID)
            pendingDeletes.insert(evictedID)
            if !hasLoaded {
                deletedBeforeLoad.insert(evictedID)
            }
        }

        if afterIDs.contains(thread.id) {
            hydratedThreadIDs.insert(thread.id)
            threadVersions[thread.id, default: 0] += 1
            pendingUpserts[thread.id] = thread
            pendingDeletes.remove(thread.id)
            deletedBeforeLoad.remove(thread.id)
        }

        indexDirty = true
        scheduleSave()
    }

    func delete(_ id: UUID) {
        commitPendingDeletion()
        guard let index = threads.firstIndex(where: { $0.id == id }) else { return }
        let removed = threads.remove(at: index)
        let wasHydrated = hydratedThreadIDs.remove(id) != nil
        let stagedUpsert = pendingUpserts.removeValue(forKey: id)
        pendingDeletion = PendingDeletion(
            thread: removed,
            originalIndex: index,
            wasHydrated: wasHydrated,
            pendingUpsert: stagedUpsert
        )
        let graceDuration = undoGraceDuration
        undoTimerTask?.cancel()
        undoTimerTask = Task { [weak self] in
            do {
                try await Task.sleep(for: graceDuration)
            } catch {
                return
            }
            guard !Task.isCancelled, let self else { return }
            self.undoTimerTask = nil
            guard self.stagePendingDeletionForDisk() else { return }
            self.saveTask?.cancel()
            self.saveTask = nil
            await self.writePendingInBackground()
        }
    }

    @discardableResult
    func undoPendingDeletion() -> AskAIHistoryThread? {
        undoTimerTask?.cancel()
        undoTimerTask = nil
        guard let staged = pendingDeletion else { return nil }
        pendingDeletion = nil

        let insertIndex = min(staged.originalIndex, threads.count)
        threads.insert(staged.thread, at: insertIndex)
        threads = Self.normalized(threads)

        if staged.wasHydrated {
            hydratedThreadIDs.insert(staged.thread.id)
        }
        if let upsert = staged.pendingUpsert {
            pendingUpserts[staged.thread.id] = upsert
            indexDirty = true
            scheduleSave()
        }
        return staged.thread
    }

    func commitPendingDeletion() {
        undoTimerTask?.cancel()
        undoTimerTask = nil
        guard stagePendingDeletionForDisk() else { return }
        saveTask?.cancel()
        saveTask = nil
        Task { [weak self] in
            await self?.writePendingInBackground()
        }
    }

    private func stagePendingDeletionForDisk() -> Bool {
        guard let staged = pendingDeletion else { return false }
        pendingDeletion = nil
        let id = staged.thread.id
        threadVersions[id, default: 0] += 1
        pendingUpserts.removeValue(forKey: id)
        pendingDeletes.insert(id)
        if !hasLoaded {
            deletedBeforeLoad.insert(id)
        }
        indexDirty = true
        return true
    }

    /// Returns a hydrated thread immediately when it is already in memory and
    /// requires neither disk reads nor image thumbnail decoding.
    func immediateHydratedThread(for id: UUID) -> AskAIHydratedThread? {
        guard hydratedThreadIDs.contains(id),
              let thread = threads.first(where: { $0.id == id }),
              !thread.hasImages
        else { return nil }
        let turns = thread.turns.map { saved in
            AskAIHydratedTurn(
                id: saved.id,
                question: saved.question,
                images: [],
                files: saved.files,
                answer: saved.answer,
                reasoning: saved.reasoning,
                error: saved.error,
                wasStopped: saved.wasStopped,
                activities: saved.activities,
                exchanges: saved.exchanges,
                replyStart: saved.replyStart
            )
        }
        return AskAIHydratedThread(thread: thread, turns: turns)
    }

    /// Loads full thread payload and decodes image thumbnails off `@MainActor`.
    func loadHydratedThread(id: UUID) async -> AskAIHydratedThread? {
        if hydratedThreadIDs.contains(id),
           let inMemory = threads.first(where: { $0.id == id }) {
            return await persistence.hydrate(inMemory)
        }
        return await persistence.loadThread(id: id)
    }

    /// Writes pending changes now. Called synchronously on app termination.
    func flush() {
        undoTimerTask?.cancel()
        undoTimerTask = nil
        _ = stagePendingDeletionForDisk()
        saveTask?.cancel()
        saveTask = nil
        let snapshot = takePendingBatch()
        guard snapshot != nil || inFlightWriteCount > 0 else { return }

        let persistence = self.persistence
        let batch = snapshot?.batch
        let semaphore = DispatchSemaphore(value: 0)
        Task.detached(priority: .userInitiated) {
            if let batch {
                await persistence.apply(batch)
            } else {
                await persistence.barrier()
            }
            semaphore.signal()
        }
        semaphore.wait()

        if let versions = snapshot?.flushedVersions {
            dehydrateFlushedBinaryThreads(versions)
        }
    }

    /// Async flush for callers and tests that can await background persistence.
    func flushAsync() async {
        undoTimerTask?.cancel()
        undoTimerTask = nil
        _ = stagePendingDeletionForDisk()
        saveTask?.cancel()
        saveTask = nil
        let snapshot = takePendingBatch()
        guard snapshot != nil || inFlightWriteCount > 0 else { return }

        inFlightWriteCount += 1
        defer { inFlightWriteCount -= 1 }

        if let batch = snapshot?.batch {
            await persistence.apply(batch)
        } else {
            await persistence.barrier()
        }

        if let versions = snapshot?.flushedVersions {
            dehydrateFlushedBinaryThreads(versions)
        }
    }

    private func finishLoad(with diskThreads: [AskAIHistoryThread]) {
        loadTask = nil
        hasLoaded = true

        let localByID = Dictionary(uniqueKeysWithValues: threads.map { ($0.id, $0) })
        var merged = threads
        var diskIDs = Set<UUID>()
        for diskThread in diskThreads {
            diskIDs.insert(diskThread.id)
            if deletedBeforeLoad.contains(diskThread.id)
                || pendingDeletion?.thread.id == diskThread.id
                || localByID[diskThread.id] != nil {
                continue
            }
            merged.append(diskThread)
        }
        deletedBeforeLoad.removeAll()

        let normalized = Self.normalized(merged)
        var keptIDs = Set(normalized.map(\.id))
        if let stagedID = pendingDeletion?.thread.id {
            keptIDs.insert(stagedID)
        }
        let evictedDiskIDs = diskIDs.subtracting(keptIDs)
        threads = normalized

        if !evictedDiskIDs.isEmpty {
            pendingDeletes.formUnion(evictedDiskIDs)
            indexDirty = true
            scheduleSave()
        }
    }

    private func scheduleSave() {
        saveTask?.cancel()
        saveTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(400))
            guard !Task.isCancelled, let self else { return }
            self.saveTask = nil
            await self.writePendingInBackground()
        }
    }

    private func writePendingInBackground() async {
        guard let snapshot = takePendingBatch() else { return }
        inFlightWriteCount += 1
        defer { inFlightWriteCount -= 1 }
        await persistence.apply(snapshot.batch)
        dehydrateFlushedBinaryThreads(snapshot.flushedVersions)
    }

    private func takePendingBatch() -> (batch: PersistenceBatch, flushedVersions: [UUID: Int])? {
        guard !pendingUpserts.isEmpty || !pendingDeletes.isEmpty || indexDirty else { return nil }
        let upserts = Array(pendingUpserts.values)
        let deletes = pendingDeletes
        var persistedThreads = threads
        if let staged = pendingDeletion {
            persistedThreads.append(staged.thread)
        }
        let entries = persistedThreads.map { IndexEntry(from: $0) }
        var versions: [UUID: Int] = [:]
        for thread in upserts {
            versions[thread.id] = threadVersions[thread.id, default: 0]
        }

        pendingUpserts.removeAll(keepingCapacity: true)
        pendingDeletes.removeAll(keepingCapacity: true)
        indexDirty = false

        let batch = PersistenceBatch(
            upserts: upserts,
            deletes: deletes,
            indexEntries: entries,
            isPartialIndex: !hasLoaded
        )
        return (batch, versions)
    }

    private func dehydrateFlushedBinaryThreads(_ flushedVersions: [UUID: Int]) {
        for (id, version) in flushedVersions {
            guard threadVersions[id, default: 0] == version,
                  let index = threads.firstIndex(where: { $0.id == id }),
                  threads[index].hasBinaryAttachments
            else { continue }
            threads[index] = threads[index].dehydratedSummary()
            hydratedThreadIDs.remove(id)
        }
    }

    private static func normalized(_ threads: [AskAIHistoryThread]) -> [AskAIHistoryThread] {
        var seen = Set<UUID>()
        let unique = threads
            .filter { !$0.turns.isEmpty && seen.insert($0.id).inserted }
            .sorted { $0.updatedAt > $1.updatedAt }
        return Array(unique.prefix(maxThreads))
    }
}
