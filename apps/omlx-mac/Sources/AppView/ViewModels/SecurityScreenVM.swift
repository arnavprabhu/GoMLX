import Darwin
import SwiftUI

@MainActor
@Observable
final class SecurityScreenVM {
    var apiKeySet: Bool = false
    var skipApiKeyVerification: Bool = false
    var allowUnauthenticatedInference: Bool = false
    var isLoopbackBindHost: Bool = true
    var subKeys: [SubKeyDTO] = []
    var revokingSubKeys: Set<String> = []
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

    func load(client: OMLXClient) async {
        do {
            let settings = try await client.getGlobalSettings()
            self.apiKeySet = settings.auth?.apiKeySet ?? false
            self.skipApiKeyVerification = settings.auth?.skipApiKeyVerification ?? false
            self.allowUnauthenticatedInference =
                settings.auth?.allowUnauthenticatedInference ?? false
            self.isLoopbackBindHost = Self.isLoopbackBind(settings.server.host)
            self.subKeys = settings.auth?.subKeys ?? []
            bannerError.clearPollError()
        } catch {
            bannerError.setPollError(error.omlxDescription) { [weak self, weak client] in
                guard let self, let client else { return }
                await self.load(client: client)
            }
        }
    }

    func setupApiKey(key: String, confirm: String, client: OMLXClient) async -> Bool {
        do {
            _ = try await client.setupApiKey(key, confirm: confirm)
            // Re-bootstrap the client so subsequent /admin/api/* calls auth
            // with the new key.
            client.configure(host: client.host, port: client.port, apiKey: key)
            bannerError.clearActionError()
            await load(client: client)
            return true
        } catch {
            bannerError.setActionError(error.omlxDescription) { [weak self, weak client] in
                guard let self, let client else { return }
                _ = await self.setupApiKey(key: key, confirm: confirm, client: client)
            }
            return false
        }
    }

    /// Unified write path for the editor row. Routes through /setup-api-key
    /// for first-time setup (server rejects the PATCH path when no key is
    /// configured) and through PATCH /global-settings for updates.
    func applyApiKey(_ key: String, client: OMLXClient) async -> Bool {
        if apiKeySet {
            do {
                _ = try await client.updateGlobalSettings(
                    GlobalSettingsPatch(apiKey: key)
                )
                client.configure(host: client.host, port: client.port, apiKey: key)
                bannerError.clearActionError()
                await load(client: client)
                return true
            } catch {
                bannerError.setActionError(error.omlxDescription) { [weak self, weak client] in
                    guard let self, let client else { return }
                    _ = await self.applyApiKey(key, client: client)
                }
                return false
            }
        } else {
            // First-time setup: the dedicated endpoint requires a confirm
            // value, which the editor row collapses into a single field. We
            // mirror the draft as the confirm so the server-side equality
            // check passes — typo protection lives in the field's own
            // show/copy affordances now, not in a duplicate input.
            return await setupApiKey(key: key, confirm: key, client: client)
        }
    }

    func setSkipApiKeyVerification(_ enabled: Bool, client: OMLXClient) async {
        let previous = skipApiKeyVerification
        skipApiKeyVerification = enabled
        do {
            _ = try await client.updateGlobalSettings(
                GlobalSettingsPatch(skipApiKeyVerification: enabled)
            )
            bannerError.clearActionError()
        } catch {
            skipApiKeyVerification = previous
            bannerError.setActionError(error.omlxDescription) { [weak self, weak client] in
                guard let self, let client else { return }
                await self.setSkipApiKeyVerification(enabled, client: client)
            }
        }
    }

    func setAllowUnauthenticatedInference(_ enabled: Bool, client: OMLXClient) async {
        let previous = allowUnauthenticatedInference
        allowUnauthenticatedInference = enabled
        do {
            _ = try await client.updateGlobalSettings(
                GlobalSettingsPatch(allowUnauthenticatedInference: enabled)
            )
            bannerError.clearActionError()
        } catch {
            allowUnauthenticatedInference = previous
            bannerError.setActionError(error.omlxDescription) { [weak self, weak client] in
                guard let self, let client else { return }
                await self.setAllowUnauthenticatedInference(enabled, client: client)
            }
        }
    }

    func createSubKey(key: String, name: String, client: OMLXClient) async -> Bool {
        do {
            _ = try await client.createSubKey(key: key, name: name)
            bannerError.clearActionError()
            await load(client: client)
            return true
        } catch {
            bannerError.setActionError(error.omlxDescription) { [weak self, weak client] in
                guard let self, let client else { return }
                _ = await self.createSubKey(key: key, name: name, client: client)
            }
            return false
        }
    }

    func deleteSubKey(key: String, client: OMLXClient) async {
        guard !revokingSubKeys.contains(key) else { return }
        revokingSubKeys.insert(key)
        defer { revokingSubKeys.remove(key) }
        do {
            _ = try await client.deleteSubKey(key: key)
            bannerError.clearActionError()
            await load(client: client)
        } catch {
            bannerError.setActionError(error.omlxDescription) { [weak self, weak client] in
                guard let self, let client else { return }
                await self.deleteSubKey(key: key, client: client)
            }
        }
    }

    /// Mirrors `omlx.utils.network.is_loopback_bind`: every comma-separated
    /// host must be `localhost`, IPv4 `127.0.0.0/8`, IPv6 `::1`, or
    /// IPv4-mapped IPv6 `::ffff:127.0.0.0/8`.
    nonisolated static func isLoopbackBind(_ value: String) -> Bool {
        let hosts = value
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !hosts.isEmpty else { return false }
        return hosts.allSatisfy(isLoopbackBindHost)
    }

    private nonisolated static func isLoopbackBindHost(_ host: String) -> Bool {
        var trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        while trimmed.hasSuffix(".") {
            trimmed.removeLast()
        }
        if trimmed.lowercased() == "localhost" {
            return true
        }

        var addr4 = in_addr()
        if inet_pton(AF_INET, host, &addr4) == 1 {
            return (UInt32(bigEndian: addr4.s_addr) >> 24) == 127
        }

        var addr6 = in6_addr()
        if inet_pton(AF_INET6, host, &addr6) == 1 {
            let bytes = withUnsafeBytes(of: &addr6) { Array($0) }
            guard bytes.count == 16 else { return false }
            let isIPv6Loopback = bytes[0..<15].allSatisfy { $0 == 0 } && bytes[15] == 1
            let isIPv4MappedLoopback =
                bytes[0..<10].allSatisfy { $0 == 0 }
                && bytes[10] == 0xff
                && bytes[11] == 0xff
                && bytes[12] == 127
            return isIPv6Loopback || isIPv4MappedLoopback
        }

        return false
    }

    nonisolated static func subKeyDisplayLabel(_ subKey: SubKeyDTO) -> String {
        let trimmedName = subKey.name.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedName.isEmpty {
            return trimmedName
        }
        if subKey.key.count > 8 {
            return "\(subKey.key.prefix(4))…\(subKey.key.suffix(4))"
        }
        if subKey.key.count > 4 {
            return "…\(subKey.key.suffix(4))"
        }
        return subKey.key
    }

}
