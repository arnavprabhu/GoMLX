import AppKit
import Observation

enum Clipboard {
    static func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}

@MainActor
@Observable
final class CopyFeedbackState {
    static let defaultDuration: Duration = .seconds(1.5)

    private(set) var isCopied = false

    @ObservationIgnored private var resetTask: Task<Void, Never>?
    @ObservationIgnored private var generation: UInt64 = 0

    deinit {
        resetTask?.cancel()
    }

    func copy(_ text: String, duration: Duration = defaultDuration) {
        Clipboard.copy(text)
        trigger(duration: duration)
    }

    func trigger(duration: Duration = defaultDuration) {
        resetTask?.cancel()
        generation &+= 1
        let current = generation
        isCopied = true
        resetTask = Task { [weak self] in
            do {
                try await Task.sleep(for: duration)
            } catch {
                return
            }
            guard let self, !Task.isCancelled, self.generation == current else { return }
            self.isCopied = false
            self.resetTask = nil
        }
    }

    func reset() {
        resetTask?.cancel()
        resetTask = nil
        generation &+= 1
        isCopied = false
    }
}
