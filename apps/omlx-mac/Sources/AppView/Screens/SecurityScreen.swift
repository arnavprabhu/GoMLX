// PR 9 — Security.
//
// Three sections:
//   • API Key — editable masked field with show/regenerate/copy/save.
//                Routes through /admin/api/setup-api-key for first-time
//                setup, and /admin/api/global-settings (`api_key` field)
//                for updates to an already-configured key.
//   • Authentication — `skip_api_key_verification` toggle (no-auth mode)
//                and `allow_unauthenticated_inference` (keyless /v1 only)
//   • Sub Keys — list + create + delete via /admin/api/sub-keys (POST/DELETE)
//
// The main key is rendered as a SecureField with an explicit show toggle
// rather than the always-visible CodeChip — administrators routinely have
// this screen open over shoulder-surfable displays, and the copy button
// covers the "stash it into a client config" case without exposing the
// plaintext.

import SwiftUI
import AppKit

struct SecurityScreen: View {
    @Environment(AppServices.self) private var services
    @State private var vm = SecurityScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ErrorBanner(
                message: vm.lastError,
                onRetry: { Task { await vm.load(client: services.client) } },
                onDismiss: { vm.lastError = nil }
            )
            APIKeySection(vm: vm, client: services.client)
            AuthenticationSection(vm: vm, client: services.client)
            SubKeysSection(vm: vm, client: services.client)
        }
        .task { await vm.load(client: services.client) }
    }
}

// MARK: - API key section

private struct APIKeySection: View {
    var vm: SecurityScreenVM
    let client: OMLXClient

    var body: some View {
        SectionHeader(
            String(localized: "security.section.api_key",
                   defaultValue: "API Key",
                   comment: "Section header for the API key editor"),
            subtitle: String(localized: "security.section.api_key.sub",
                             defaultValue: "Required to authenticate /v1 requests and admin sessions",
                             comment: "Subtitle for the API key section header")
        )

        ListGroup {
            APIKeyEditorRow(vm: vm, client: client)
        }
    }
}

private struct APIKeyEditorRow: View {
    var vm: SecurityScreenVM
    let client: OMLXClient

    @State private var draft: String = ""
    @State private var revealedStored: String = ""
    @State private var showKey: Bool = false
    @State private var copied: Bool = false
    @State private var saving: Bool = false

    @Environment(\.omlxTheme) private var theme
    @Environment(AppServices.self) private var services

    private var validation: APIKeyValidationResult { APIKeyValidator.validate(draft) }
    private var isDirty: Bool { !draft.isEmpty }
    private var canSave: Bool { validation.isValid && !saving }

    private var fieldText: Binding<String> {
        Binding(
            get: { draft.isEmpty && showKey ? revealedStored : draft },
            set: { newValue in
                draft = newValue
                revealedStored = ""
            }
        )
    }

    private var sublabel: String {
        vm.apiKeySet
            ? String(localized: "security.api_key.sublabel.set",
                     defaultValue: "Used to authenticate /v1 and admin requests. ≥ 4 printable chars, no whitespace.",
                     comment: "Sublabel below the API key field when a key is already configured")
            : String(localized: "security.api_key.sublabel.unset",
                     defaultValue: "Set one before exposing the server. ≥ 4 printable chars, no whitespace.",
                     comment: "Sublabel below the API key field when no key is configured")
    }

    var body: some View {
        Row(label: String(localized: "security.api_key.row_label",
                          defaultValue: "API Key",
                          comment: "Row label for the API key editor"),
            sublabel: sublabel,
            warning: validation.errorMessage,
            isLast: true) {
            HStack(spacing: 6) {
                TextInput("security.api_key.row_label", text: fieldText, placeholder: "sk-omlx-…", isSecure: !showKey, mono: true, width: .controlMedium)
                    .onSubmit { Task { await save() } }
                iconButton(systemName: showKey ? "eye.slash" : "eye",
                           help: showKey
                                ? String(localized: "security.api_key.hide",
                                          defaultValue: "Hide key",
                                          comment: "Tooltip on the eye button when the API key is visible")
                                : String(localized: "security.api_key.show",
                                          defaultValue: "Show key",
                                          comment: "Tooltip on the eye button when the API key is masked")) {
                    Task { await toggleShowKey() }
                }
                iconButton(systemName: "arrow.triangle.2.circlepath",
                           help: String(localized: "security.api_key.generate",
                                        defaultValue: "Generate a random key",
                                        comment: "Tooltip on the API key regenerate button")) {
                    draft = APIKeyGenerator.random()
                    revealedStored = ""
                    showKey = true
                }
                iconButton(systemName: copied ? "checkmark" : "document.on.document",
                           help: String(localized: "security.api_key.copy",
                                        defaultValue: "Copy to clipboard",
                                        comment: "Tooltip on the API key copy button"),
                           tint: copied ? theme.successText : theme.textSecondary,
                           disabled: draft.isEmpty && !vm.apiKeySet) {
                    Task { await copyToClipboard() }
                }
                if isDirty {
                    Button(saving
                           ? String(localized: "security.api_key.saving",
                                    defaultValue: "Saving…",
                                    comment: "API key save button label while a save is in progress")
                           : String(localized: "security.api_key.save",
                                    defaultValue: "Save",
                                    comment: "API key save button label when changes are pending")) {
                        Task { await save() }
                    }
                    .buttonStyle(.omlx(.primary, size: .small))
                    .disabled(!canSave)
                }
            }
        }
    }

    @ViewBuilder
    private func iconButton(
        systemName: String,
        help: String,
        tint: Color? = nil,
        disabled: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(tint ?? theme.textSecondary)
                .frame(width: 26, height: 26)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .help(help)
    }

    private func toggleShowKey() async {
        if showKey {
            showKey = false
            revealedStored = ""
            return
        }
        if draft.isEmpty && vm.apiKeySet {
            do {
                revealedStored = try await client.revealApiKey()
            } catch {
                vm.lastError = error.omlxDescription
                return
            }
        }
        showKey = true
    }

    private func copyToClipboard() async {
        var value = draft
        if value.isEmpty {
            do {
                value = try await client.revealApiKey()
            } catch {
                vm.lastError = error.omlxDescription
                return
            }
        }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(value, forType: .string)
        copied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copied = false }
    }

    private func save() async {
        guard case .valid(let next) = validation, !saving else { return }
        saving = true
        defer { saving = false }
        let ok = await vm.applyApiKey(next, client: client)
        if ok {
            // Server state changes reapply `services.config` to the client.
            var updated = services.config
            updated.apiKey = next
            services.updateConfig(updated)
            draft = ""
            revealedStored = ""
            showKey = false
        }
    }

}

// MARK: - Authentication

private struct AuthenticationSection: View {
    var vm: SecurityScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme
    @State private var confirmDisableAuth = false
    @State private var confirmKeylessInference = false

    var body: some View {
        SectionHeader(String(localized: "security.section.authentication",
                              defaultValue: "Authentication",
                              comment: "Section header for the authentication settings"))

        ListGroup {
            Row(
                label: String(localized: "security.auth.disable_verify",
                              defaultValue: "Disable All Authentication",
                              comment: "Row label for the toggle that disables API key verification"),
                sublabel: String(localized: "security.auth.disable_verify.sub",
                                 defaultValue: "Allow unauthenticated /v1 and admin requests. Use for development only.",
                                 comment: "Sublabel for the disable API key verification toggle"),
                warning: vm.isLoopbackBindHost
                    ? nil
                    : String(localized: "security.auth.disable_verify.loopback_warning",
                             defaultValue: "Available only when the server host is loopback (for example, 127.0.0.1 or localhost).",
                             comment: "Inline warning shown when Disable All Authentication is unavailable because the server is bound to a non-loopback host")
            ) {
                RowSwitch(isOn: Binding(
                    get: { vm.skipApiKeyVerification },
                    set: { enabled in
                        if enabled {
                            guard vm.isLoopbackBindHost else { return }
                            confirmDisableAuth = true
                        } else {
                            Task { await vm.setSkipApiKeyVerification(false, client: client) }
                        }
                    }
                ))
                .tint(theme.redDot)
                .disabled(!vm.isLoopbackBindHost)
            }
            .alert(
                String(localized: "security.auth.disable_verify.confirm_title",
                       defaultValue: "Disable all authentication?",
                       comment: "Title of the warning shown before disabling all authentication"),
                isPresented: $confirmDisableAuth
            ) {
                Button(String(localized: "common.cancel", defaultValue: "Cancel", comment: "Common cancel button label"), role: .cancel) {}
                Button(String(localized: "security.auth.disable_verify.confirm_button",
                              defaultValue: "Disable Authentication",
                              comment: "Destructive confirmation button that disables all authentication"),
                       role: .destructive) {
                    Task { await vm.setSkipApiKeyVerification(true, client: client) }
                }
            } message: {
                Text(String(localized: "security.auth.disable_verify.confirm_message",
                            defaultValue: "Anyone who can reach this local server will be able to call /v1 and /admin endpoints without an API key. Turn this on only for local development.",
                            comment: "Warning shown before disabling all authentication"))
            }
            Row(
                label: String(localized: "security.auth.keyless_inference",
                              defaultValue: "Allow Inference Without API Key",
                              comment: "Row label for the toggle that allows keyless inference"),
                sublabel: String(localized: "security.auth.keyless_inference.sub",
                                 defaultValue: "Keyless access to inference, MCP tools, and web search. Admin still requires authentication.",
                                 comment: "Sublabel for the keyless inference toggle"),
                isLast: true
            ) {
                // Turning this on goes through the warning alert first.
                RowSwitch(isOn: Binding(
                    get: { vm.allowUnauthenticatedInference },
                    set: { enabled in
                        if enabled {
                            confirmKeylessInference = true
                        } else {
                            Task { await vm.setAllowUnauthenticatedInference(false, client: client) }
                        }
                    }
                ))
                .tint(theme.redDot)
            }
            .alert(
                String(localized: "security.auth.keyless_inference.confirm_title",
                       defaultValue: "Allow inference without an API key?",
                       comment: "Title of the warning shown before enabling keyless inference"),
                isPresented: $confirmKeylessInference
            ) {
                Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
                Button(String(localized: "security.auth.keyless_inference.confirm_button",
                              defaultValue: "I Understand",
                              comment: "Button that accepts the keyless inference warning"),
                       role: .destructive) {
                    Task { await vm.setAllowUnauthenticatedInference(true, client: client) }
                }
            } message: {
                Text(String(localized: "security.auth.keyless_inference.confirm_message",
                            defaultValue: "Anyone who can reach this server will be able to use inference APIs, MCP tools, and web search without an API key.\n\nBy turning this on, you acknowledge that the server will be exposed to attacks from the network, that you understand you are removing this security protection, and that you have put appropriate security measures in place.",
                            comment: "Warning shown before enabling keyless inference"))
            }
        }
    }
}

// MARK: - Sub keys

private struct SubKeysSection: View {
    var vm: SecurityScreenVM
    let client: OMLXClient

    @State private var newName: String = ""
    @State private var newKey: String = ""
    @State private var showCreate: Bool = false
    @State private var pendingRevokeSubKey: SubKeyDTO?

    @Environment(\.omlxTheme) private var theme

    private var newKeyValidation: APIKeyValidationResult { APIKeyValidator.validate(newKey) }

    var body: some View {
        SectionHeader(
            String(localized: "security.section.sub_keys",
                   defaultValue: "Sub Keys",
                   comment: "Section header for the sub-keys list"),
            subtitle: String(localized: "security.section.sub_keys.sub",
                             defaultValue: "Issue scoped keys for individual apps or users. Sub keys cannot grant admin access.",
                             comment: "Subtitle for the Sub Keys section")
        ) {
            Button {
                showCreate = true
            } label: {
                Label(String(localized: "security.sub_keys.new",
                             defaultValue: "New",
                             comment: "Button to open the sub-key create form"),
                      systemImage: "plus")
                    .labelStyle(.titleAndIcon)
            }
            .buttonStyle(.omlx(.normal, size: .small))
        }

        ListGroup {
            if showCreate {
                Row(label: String(localized: "security.sub_keys.name_label",
                                  defaultValue: "Name",
                                  comment: "Row label for sub-key name input"),
                    sublabel: String(localized: "security.sub_keys.name_sub",
                                     defaultValue: "Optional human-readable label",
                                     comment: "Sublabel for sub-key name input")) {
                    TextInput(text: $newName,
                              placeholder: String(localized: "security.sub_keys.name_placeholder",
                                                  defaultValue: "Claude Code on laptop",
                                                  comment: "Placeholder text for sub-key name input"),
                              width: .controlMedium)
                }
                Row(label: String(localized: "security.sub_keys.key_label",
                                  defaultValue: "Key",
                                  comment: "Row label for sub-key value input"),
                    warning: newKeyValidation.errorMessage) {
                    HStack(spacing: 6) {
                        TextInput(text: $newKey,
                                  placeholder: String(localized: "security.sub_keys.key_placeholder",
                                                      defaultValue: "sk-omlx-sub-…",
                                                      comment: "Placeholder text inside the sub-key value input"),
                                  mono: true, width: .controlMedium)
                        Button {
                            newKey = APIKeyGenerator.random()
                        } label: {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .font(.system(size: 12, weight: .medium))
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        .help(String(localized: "security.api_key.generate",
                                     defaultValue: "Generate a random key",
                                     comment: "Tooltip on the API key regenerate button"))
                        CopyIconButton(
                            value: newKey,
                            helpText: String(localized: "security.api_key.copy",
                                             defaultValue: "Copy to clipboard",
                                             comment: "Tooltip on the API key copy button")
                        )
                        .disabled(newKey.isEmpty)
                    }
                }
                FreeRow(isLast: vm.subKeys.isEmpty) {
                    HStack(spacing: 6) {
                        Spacer()
                        Button(String(localized: "common.cancel",
                                      defaultValue: "Cancel",
                                      comment: "Common cancel button label")) {
                            showCreate = false
                            newName = ""
                            newKey = ""
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        Button(String(localized: "common.create",
                                      defaultValue: "Create",
                                      comment: "Common create button label")) {
                            guard case .valid(let trimmedKey) = newKeyValidation else { return }
                            let trimmedName = newName.trimmingCharacters(in: .whitespacesAndNewlines)
                            Task {
                                let ok = await vm.createSubKey(
                                    key: trimmedKey, name: trimmedName, client: client
                                )
                                if ok {
                                    showCreate = false
                                    newName = ""
                                    newKey = ""
                                }
                            }
                        }
                        .buttonStyle(.omlx(.primary, size: .small))
                        .disabled(!newKeyValidation.isValid)
                    }
                }
            }

            if vm.subKeys.isEmpty && !showCreate {
                FreeRow(isLast: true) {
                    Text(String(localized: "security.sub_keys.empty",
                                defaultValue: "No sub keys yet.",
                                comment: "Empty-state text shown when there are no sub-keys"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textTertiary)
                        .frame(maxWidth: .infinity, alignment: .center)
                        .padding(.vertical, 14)
                }
            } else {
                ForEach(Array(vm.subKeys.enumerated()), id: \.element.id) { idx, sub in
                    let isLast = idx == vm.subKeys.count - 1
                    let isRevoking = vm.revokingSubKeys.contains(sub.key)
                    FreeRow(isLast: isLast) {
                        HStack(spacing: 10) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(sub.name.isEmpty
                                     ? String(localized: "security.sub_keys.unnamed",
                                              defaultValue: "(unnamed)",
                                              comment: "Fallback display name for a sub-key with no name set")
                                     : sub.name)
                                    .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                    .foregroundStyle(theme.text)
                                Text(formatCreatedAt(sub.createdAt))
                                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                                    .foregroundStyle(theme.textTertiary)
                            }
                            Spacer(minLength: 8)
                            CodeChip(value: sub.key, maxWidth: 220)
                            Button {
                                pendingRevokeSubKey = sub
                            } label: {
                                Image(systemName: "trash")
                                    .font(.system(size: 12))
                                    .foregroundStyle(theme.redDot)
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                            .disabled(isRevoking)
                            .help(String(localized: "security.sub_keys.revoke",
                                         defaultValue: "Revoke",
                                         comment: "Tooltip on the sub-key delete button"))
                        }
                    }
                }
            }
        }
        .alert(
            String(localized: "security.sub_keys.revoke.confirm_title",
                   defaultValue: "Revoke sub key?",
                   comment: "Title of the confirmation alert before revoking a sub-key"),
            isPresented: Binding(
                get: { pendingRevokeSubKey != nil },
                set: { if !$0 { pendingRevokeSubKey = nil } }
            ),
            presenting: pendingRevokeSubKey
        ) { sub in
            Button(String(localized: "common.cancel", defaultValue: "Cancel", comment: "Common cancel button label"), role: .cancel) {}
            Button(String(localized: "security.sub_keys.revoke",
                          defaultValue: "Revoke",
                          comment: "Tooltip on the sub-key delete button"),
                   role: .destructive) {
                Task { await vm.deleteSubKey(key: sub.key, client: client) }
            }
        } message: { sub in
            let label = SecurityScreenVM.subKeyDisplayLabel(sub)
            Text(String(localized: "security.sub_keys.revoke.confirm_message",
                        defaultValue: "Revoke \"\(label)\"? Clients using this sub key will immediately lose access.",
                        comment: "Confirmation message shown before revoking a sub-key; placeholder is the sub-key name or masked key value"))
        }
    }

    private func formatCreatedAt(_ iso: String) -> String {
        guard !iso.isEmpty else {
            return String(localized: "security.sub_keys.created_unknown",
                          defaultValue: "Created · unknown",
                          comment: "Sub-key created-at text when the timestamp is unavailable")
        }
        let isoFormatter = ISO8601DateFormatter()
        isoFormatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let date = isoFormatter.date(from: iso) ?? ISO8601DateFormatter().date(from: iso)
        guard let date else {
            return String(localized: "security.sub_keys.created_raw",
                          defaultValue: "Created · \(iso)",
                          comment: "Sub-key created-at text when the timestamp can't be parsed; placeholder is the raw ISO string")
        }
        let f = DateFormatter()
        f.dateStyle = .medium
        f.timeStyle = .short
        return String(localized: "security.sub_keys.created_at",
                      defaultValue: "Created · \(f.string(from: date))",
                      comment: "Sub-key created-at text; placeholder is the formatted date and time")
    }
}
