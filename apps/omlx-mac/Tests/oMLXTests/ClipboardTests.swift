import AppKit
import XCTest
@testable import oMLX

@MainActor
final class ClipboardTests: XCTestCase {

    func testClipboardCopyReplacesPasteboardContents() {
        let previous = NSPasteboard.general.string(forType: .string)
        defer {
            if let previous {
                Clipboard.copy(previous)
            }
        }

        let first = "omlx-clipboard-first-\(UUID().uuidString)"
        let second = "omlx-clipboard-second-\(UUID().uuidString)"

        Clipboard.copy(first)
        XCTAssertEqual(NSPasteboard.general.string(forType: .string), first)

        Clipboard.copy(second)
        XCTAssertEqual(NSPasteboard.general.string(forType: .string), second)
    }

    func testCopyFeedbackCopiesAndResetsAfterDuration() async {
        let previous = NSPasteboard.general.string(forType: .string)
        defer {
            if let previous {
                Clipboard.copy(previous)
            }
        }

        let state = CopyFeedbackState()
        XCTAssertFalse(state.isCopied)

        let payload = "omlx-feedback-\(UUID().uuidString)"
        state.copy(payload, duration: .milliseconds(40))

        XCTAssertEqual(NSPasteboard.general.string(forType: .string), payload)
        XCTAssertTrue(state.isCopied)

        await waitUntil { !state.isCopied }
        XCTAssertFalse(state.isCopied)
    }

    func testCopyFeedbackRepeatCallCancelsPriorResetTimer() async {
        let state = CopyFeedbackState()

        state.trigger(duration: .milliseconds(100))
        XCTAssertTrue(state.isCopied)

        try? await Task.sleep(for: .milliseconds(50))
        XCTAssertTrue(state.isCopied)

        // Second click extends the feedback window and must cancel the first 100ms timer.
        state.trigger(duration: .milliseconds(250))

        // Wait past the first timer's deadline (50 + 110 = 160ms > 100ms) while still inside the second window.
        try? await Task.sleep(for: .milliseconds(110))
        XCTAssertTrue(state.isCopied)

        await waitUntil { !state.isCopied }
        XCTAssertFalse(state.isCopied)
    }

    func testCopyFeedbackResetClearsImmediatelyAndCancelsTimer() async {
        let state = CopyFeedbackState()

        state.trigger(duration: .seconds(5))
        XCTAssertTrue(state.isCopied)

        state.reset()
        XCTAssertFalse(state.isCopied)

        try? await Task.sleep(for: .milliseconds(30))
        XCTAssertFalse(state.isCopied)
    }

    private func waitUntil(
        timeout: Duration = .seconds(1),
        condition: () -> Bool
    ) async {
        let deadline = ContinuousClock.now + timeout
        while !condition(), ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(10))
        }
    }
}
