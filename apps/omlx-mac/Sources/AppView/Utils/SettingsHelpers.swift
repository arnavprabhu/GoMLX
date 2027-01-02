import SwiftUI

/// Shared reset-to-defaults lifecycle for settings view models that stage
/// defaults in draft fields and allow undoing via the reset notice alert.
@MainActor
protocol SettingsResettable: AnyObject {
    var restoreBeforeReset: (@MainActor () -> Void)? { get set }
    var showResetNotice: Bool { get set }
    var isLoading: Bool { get }
    var isResetting: Bool { get set }
    var bannerError: BannerErrorState { get }
    var lastError: String? { get set }
    func resetDefaults(client: OMLXClient) async
}

extension SettingsResettable {
    func performResetDefaults(
        client: OMLXClient,
        snapshot: () -> (@MainActor () -> Void),
        apply: (GlobalSettingsDTO) -> Void
    ) async {
        guard !isLoading, !isResetting, !showResetNotice else { return }
        isResetting = true
        defer { isResetting = false }
        let previousError = bannerError.snapshot()
        let restore = snapshot()
        do {
            let settings = try await client.getGlobalSettingsDefaults()
            restoreBeforeReset = { [weak self] in
                restore()
                self?.bannerError.restore(previousError)
            }
            apply(settings)
            bannerError.clearActionError()
            showResetNotice = true
        } catch {
            bannerError.setActionError(error.omlxDescription) { [weak self, weak client] in
                guard let self, let client else { return }
                await self.resetDefaults(client: client)
            }
        }
    }

    func cancelReset() {
        restoreBeforeReset?()
        confirmReset()
    }

    func confirmReset() {
        restoreBeforeReset = nil
        showResetNotice = false
    }
}

/// Shared auto-save binding wrapper for settings view models whose controls
/// persist immediately when their value changes.
@MainActor
protocol SettingsBindable: AnyObject {
    var allowsImmediateAutoSave: Bool { get }
}

extension SettingsBindable {
    var allowsImmediateAutoSave: Bool { true }

    func bind<T: Equatable>(
        _ binding: Binding<T>,
        save: @escaping () -> Void
    ) -> Binding<T> {
        Binding(
            get: { binding.wrappedValue },
            set: { newValue in
                let changed = binding.wrappedValue != newValue
                binding.wrappedValue = newValue
                if changed && self.allowsImmediateAutoSave { save() }
            }
        )
    }
}
