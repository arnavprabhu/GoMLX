import Observation

/// Shared `@MainActor` banner error coordinator that separates background
/// poll/load errors from user-triggered action errors and non-retryable
/// client-side validation errors.
///
/// Precedence & lifecycle:
/// - `actionError` (including validation errors) takes priority over `pollError`.
/// - Successful background polls call `clearPollError()`, leaving any active
///   `actionError` visible until the user retries, resolves, or dismisses it.
/// - Validation errors set `canRetry == false` so `ErrorBanner` hides `Retry`.
/// - `retry()` guards against duplicate concurrent retries while a retry is in flight.
/// - Stored retry closures should capture ViewModels and `OMLXClient` weakly.
@MainActor
@Observable
final class BannerErrorState {
    fileprivate struct Slot: Equatable {
        let message: String
        let isRetryable: Bool
    }

    struct Snapshot {
        fileprivate let pollSlot: Slot?
        fileprivate let actionSlot: Slot?
        fileprivate let pollRetry: (@MainActor () async -> Void)?
        fileprivate let actionRetry: (@MainActor () async -> Void)?
    }

    private var pollSlot: Slot?
    private var actionSlot: Slot?
    private(set) var isRetrying: Bool = false

    @ObservationIgnored
    private var pollRetry: (@MainActor () async -> Void)?
    @ObservationIgnored
    private var actionRetry: (@MainActor () async -> Void)?
    @ObservationIgnored
    private var retryTask: Task<Void, Never>?

    var pollError: String? { pollSlot?.message }
    var actionError: String? { actionSlot?.message }

    /// Banner message to display. Action and validation errors take priority
    /// over transient load/poll errors.
    var displayedError: String? {
        actionSlot?.message ?? pollSlot?.message
    }

    /// Whether the currently displayed error supports a Retry button.
    var canRetry: Bool {
        if let actionSlot {
            return actionSlot.isRetryable
        }
        if let pollSlot {
            return pollSlot.isRetryable
        }
        return false
    }

    /// Record a background poll or initial load failure. Does not displace an
    /// active action or validation error.
    func setPollError(
        _ message: String,
        retry: (@MainActor () async -> Void)? = nil
    ) {
        pollSlot = Slot(message: message, isRetryable: retry != nil)
        pollRetry = retry
    }

    /// Clear only the poll/load error after a successful refresh. Any active
    /// user action or validation error stays visible.
    func clearPollError() {
        pollSlot = nil
        pollRetry = nil
    }

    /// Record a user-initiated action or save failure. Takes priority over
    /// `pollError` and survives subsequent successful background polls.
    func setActionError(
        _ message: String,
        retry: (@MainActor () async -> Void)? = nil
    ) {
        actionSlot = Slot(message: message, isRetryable: retry != nil)
        actionRetry = retry
    }

    /// Record a client-side validation error. Takes priority over `pollError`
    /// and hides the `Retry` button because repeating invalid input cannot succeed.
    func setValidationError(_ message: String) {
        actionSlot = Slot(message: message, isRetryable: false)
        actionRetry = nil
    }

    /// Clear only the active action/validation error.
    func clearActionError() {
        actionSlot = nil
        actionRetry = nil
    }

    /// Dismiss all displayed banner errors (both action and poll).
    func dismiss() {
        actionSlot = nil
        actionRetry = nil
        pollSlot = nil
        pollRetry = nil
    }

    /// Repeat the failed operation for the currently displayed error.
    /// No-op when `canRetry` is false or a retry is already in flight.
    func retry() {
        guard !isRetrying, let handler = popRetryHandler() else { return }
        isRetrying = true
        retryTask = Task { [weak self] in
            defer {
                self?.isRetrying = false
                self?.retryTask = nil
            }
            await handler()
        }
    }

    /// Async entry point for awaiting a retry to completion (e.g., in tests
    /// or callers already inside an async context).
    func retryAsync() async {
        retry()
        await retryTask?.value
    }

    func snapshot() -> Snapshot {
        Snapshot(
            pollSlot: pollSlot,
            actionSlot: actionSlot,
            pollRetry: pollRetry,
            actionRetry: actionRetry
        )
    }

    func restore(_ snapshot: Snapshot) {
        pollSlot = snapshot.pollSlot
        actionSlot = snapshot.actionSlot
        pollRetry = snapshot.pollRetry
        actionRetry = snapshot.actionRetry
    }

    private func popRetryHandler() -> (@MainActor () async -> Void)? {
        if let actionSlot {
            guard actionSlot.isRetryable, let handler = actionRetry else { return nil }
            self.actionSlot = nil
            self.actionRetry = nil
            return handler
        }
        if let pollSlot {
            guard pollSlot.isRetryable, let handler = pollRetry else { return nil }
            self.pollSlot = nil
            self.pollRetry = nil
            return handler
        }
        return nil
    }
}
