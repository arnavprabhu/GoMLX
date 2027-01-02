// Incremental top-level Markdown block splitter for streaming Ask AI answers,
// plus height-clamping helpers for the lazy transcript viewport.

import CoreGraphics
import Foundation

/// One immutable completed Markdown block produced while an Ask AI answer streams.
struct AskAIMarkdownBlock: Identifiable, Equatable, Sendable {
    let id: Int
    let markdown: String
}

/// Incrementally splits a streaming Markdown string into immutable completed
/// top-level blocks plus one mutable active tail block.
///
/// Boundaries are committed at blank lines outside open fenced code blocks,
/// pipe tables, and blockquotes so partial constructs stay in `activeTail`
/// until closed. When streaming finishes or stops, `finalize(fullText:)`
/// switches to a single canonical full-document pass so cross-block syntax
/// (such as reference-style links or loose lists) matches `MarkdownUI` output.
struct AskAIMarkdownBlockStream: Equatable, Sendable {
    struct AppendResult: Equatable, Sendable {
        let newCompletedBlocks: [AskAIMarkdownBlock]
    }

    private struct FenceState: Equatable, Sendable {
        let marker: Character
        let length: Int
    }

    private(set) var completedBlocks: [AskAIMarkdownBlock] = []
    private(set) var activeTail: String = ""
    private(set) var canonicalDocument: String? = nil

    private var nextBlockID: Int = 0
    private var pendingBlockText: String = ""
    private var partialLine: String = ""
    private var openFence: FenceState? = nil
    private var hasNonBlankContent: Bool = false

    init() {}

    /// Initializes a stream already in finalized canonical mode (e.g. restored history).
    init(finalizedText: String) {
        self.canonicalDocument = finalizedText.isEmpty ? nil : finalizedText
    }

    /// Appends a streamed text delta in O(|chunk|) line-scanning time.
    /// Existing `completedBlocks` are never mutated; only newly closed blocks
    /// are appended and `activeTail` is updated.
    @discardableResult
    mutating func append(_ chunk: String) -> AppendResult {
        guard !chunk.isEmpty else { return AppendResult(newCompletedBlocks: []) }
        canonicalDocument = nil

        var newlyCompleted: [AskAIMarkdownBlock] = []
        var lineStart = chunk.startIndex

        while let newlineIndex = chunk[lineStart...].firstIndex(of: "\n") {
            let segment = chunk[lineStart..<newlineIndex]
            let completeLine: String
            if partialLine.isEmpty {
                completeLine = String(segment)
            } else {
                completeLine = partialLine + segment
                partialLine = ""
            }
            if let committed = processCompleteLine(completeLine) {
                newlyCompleted.append(committed)
            }
            lineStart = chunk.index(after: newlineIndex)
        }

        if lineStart < chunk.endIndex {
            partialLine += chunk[lineStart...]
        }

        updateActiveTail()
        return AppendResult(newCompletedBlocks: newlyCompleted)
    }

    /// Switches to canonical full-document mode once streaming finishes or stops.
    mutating func finalize(fullText: String) {
        canonicalDocument = fullText.isEmpty ? nil : fullText
        completedBlocks = []
        activeTail = ""
        pendingBlockText = ""
        partialLine = ""
        openFence = nil
        hasNonBlankContent = false
    }

    /// Clears all blocks and parser state (used when regenerating or editing a turn).
    mutating func reset() {
        completedBlocks = []
        activeTail = ""
        canonicalDocument = nil
        nextBlockID = 0
        pendingBlockText = ""
        partialLine = ""
        openFence = nil
        hasNonBlankContent = false
    }

    private mutating func processCompleteLine(_ rawLine: String) -> AskAIMarkdownBlock? {
        let line = Self.strippingTrailingCR(rawLine)

        if let fence = openFence {
            pendingBlockText += rawLine
            pendingBlockText += "\n"
            hasNonBlankContent = true
            if Self.isClosingFence(line, matching: fence) {
                openFence = nil
            }
            return nil
        }

        if Self.isBlankLine(line) {
            guard hasNonBlankContent else {
                // Absorb leading or consecutive blank lines without emitting empty blocks.
                return nil
            }
            let markdown = Self.trimmingTrailingNewlines(pendingBlockText)
            pendingBlockText = ""
            hasNonBlankContent = false
            guard !markdown.isEmpty else { return nil }
            let block = AskAIMarkdownBlock(id: nextBlockID, markdown: markdown)
            nextBlockID += 1
            completedBlocks.append(block)
            return block
        }

        if let opened = Self.openingFence(for: line) {
            openFence = opened
        }
        pendingBlockText += rawLine
        pendingBlockText += "\n"
        hasNonBlankContent = true
        return nil
    }

    private mutating func updateActiveTail() {
        if pendingBlockText.isEmpty {
            let trimmedPartial = Self.strippingTrailingCR(partialLine)
            activeTail = Self.isBlankLine(trimmedPartial) ? "" : partialLine
        } else if partialLine.isEmpty {
            activeTail = Self.trimmingTrailingNewlines(pendingBlockText)
        } else {
            activeTail = pendingBlockText + partialLine
        }
    }

    private static func strippingTrailingCR(_ line: String) -> Substring {
        if line.hasSuffix("\r") {
            return line.dropLast()
        }
        return line[...]
    }

    private static func isBlankLine(_ line: Substring) -> Bool {
        line.allSatisfy { $0 == " " || $0 == "\t" }
    }

    private static func trimmingTrailingNewlines(_ text: String) -> String {
        var end = text.endIndex
        while end > text.startIndex {
            let prev = text.index(before: end)
            let ch = text[prev]
            if ch == "\n" || ch == "\r" {
                end = prev
            } else {
                break
            }
        }
        return String(text[..<end])
    }

    /// CommonMark §4.5 opening code fence: 0-3 leading spaces followed by >=3
    /// backticks (with no backticks in the info string) or >=3 tildes.
    private static func openingFence(for line: Substring) -> FenceState? {
        var index = line.startIndex
        var leadingSpaces = 0
        while index < line.endIndex && line[index] == " " {
            leadingSpaces += 1
            if leadingSpaces > 3 { return nil }
            index = line.index(after: index)
        }
        guard index < line.endIndex else { return nil }
        let marker = line[index]
        guard marker == "`" || marker == "~" else { return nil }

        var count = 0
        while index < line.endIndex && line[index] == marker {
            count += 1
            index = line.index(after: index)
        }
        guard count >= 3 else { return nil }

        if marker == "`" && line[index...].contains("`") {
            return nil
        }
        return FenceState(marker: marker, length: count)
    }

    /// CommonMark §4.5 closing code fence: 0-3 leading spaces, at least as many
    /// matching fence characters as the opening fence, followed only by spaces/tabs.
    private static func isClosingFence(_ line: Substring, matching fence: FenceState) -> Bool {
        var index = line.startIndex
        var leadingSpaces = 0
        while index < line.endIndex && line[index] == " " {
            leadingSpaces += 1
            if leadingSpaces > 3 { return false }
            index = line.index(after: index)
        }
        guard index < line.endIndex && line[index] == fence.marker else { return false }

        var count = 0
        while index < line.endIndex && line[index] == fence.marker {
            count += 1
            index = line.index(after: index)
        }
        guard count >= fence.length else { return false }
        return line[index...].allSatisfy { $0 == " " || $0 == "\t" }
    }
}

/// Height-clamping rules for the floating Ask AI panel when the transcript uses
/// `LazyVStack` (which defers off-screen turn measurement).
enum AskAITranscriptSizing {
    /// Minimum non-zero viewport height when the transcript is non-empty so
    /// `LazyVStack` always materializes visible turns instead of collapsing.
    static let minimumViewportHeight: CGFloat = 44

    /// Computes the next tracked transcript height from a measured content
    /// height, preventing collapse or downward flicker while streaming or when
    /// off-screen turns are virtualized.
    static func nextHeight(
        current: CGFloat,
        measured: CGFloat,
        maxHeight: CGFloat,
        isStreaming: Bool,
        turnCount: Int
    ) -> CGFloat {
        guard turnCount > 0 else { return 0 }
        let clampedMeasured = max(measured, 0)
        if isStreaming {
            return min(max(current, clampedMeasured), maxHeight)
        }
        if turnCount > 1, current >= maxHeight, clampedMeasured < maxHeight {
            return maxHeight
        }
        return min(clampedMeasured, maxHeight)
    }

    /// Computes the clamped `ScrollView` frame height for the transcript.
    static func frameHeight(trackedHeight: CGFloat, maxHeight: CGFloat, isEmpty: Bool) -> CGFloat {
        guard !isEmpty else { return 0 }
        let floor = min(minimumViewportHeight, maxHeight)
        return min(max(trackedHeight, floor), maxHeight)
    }
}
