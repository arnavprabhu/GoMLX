// PR 9 — Integrations.
//
// One Applications card holds every tool that talks to oMLX. Selecting a tile
// opens its panel with the default model and launcher command. The model
// popups read their options from /admin/api/models so the user can only pick
// something the server actually has on disk.
//
// The OpenAI Compatibility section + Connected Apps from the design canvas
// are skipped: there are no matching server fields. We keep every shipped
// row honestly wired.

import SwiftUI

struct IntegrationsScreen: View {
    @Environment(AppServices.self) private var services
    @State private var vm = IntegrationsScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ErrorBanner(
                message: vm.bannerError.displayedError,
                onRetry: vm.bannerError.canRetry ? { vm.bannerError.retry() } : nil,
                onDismiss: { vm.bannerError.dismiss() }
            )
            ExternalEnginesSection(vm: vm, client: services.client)
            TransformersEngineSection(vm: vm, client: services.client)
            MarkItDownSection(vm: vm, client: services.client)
            WebSearchSection(vm: vm, client: services.client)
            ApplicationsSection(vm: vm, client: services.client)
            MCPSection(vm: vm, client: services.client)
        }
        .task { await vm.load(client: services.client) }
    }
}

// MARK: - External engines

/// Engines that serve a model from their own process. Each model picks its
/// engine in Model Settings > Advanced; this section holds what they share.
private struct ExternalEnginesSection: View {
    @Bindable var vm: IntegrationsScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "integrations.section.external_engines",
                   defaultValue: "External Engines",
                   comment: "Section header for engines that serve models from their own process"),
            subtitle: String(localized: "integrations.section.external_engines.sub",
                             defaultValue: "Serve a model with another inference engine in its own process. Choose the engine per model in Model Settings → Advanced.",
                             comment: "Subtitle for the External Engines section")
        )

        ListGroup {
            if vm.showsSplashPathField {
                Row(
                    label: String(localized: "integrations.splash.binary",
                                  defaultValue: "Splash",
                                  comment: "Row label for the Splash launcher"),
                    sublabel: vm.splash?.available == true
                        ? String(localized: "integrations.splash.binary.sub",
                                 defaultValue: "Path to the splash or splash-m1 launcher.",
                                 comment: "Sublabel for the Splash launcher path field")
                        : (vm.splash?.reason ?? "")
                ) {
                    VStack(alignment: .trailing, spacing: 7) {
                        HStack(spacing: 7) {
                            TextInput(text: $vm.splashPathDraft,
                                      placeholder: "/opt/homebrew/bin/splash",
                                      mono: true,
                                      width: .controlMedium)
                            Button {
                                vm.chooseSplashLauncher()
                            } label: {
                                Image(systemName: "folder")
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                            .help(String(localized: "integrations.splash.browse.help",
                                         defaultValue: "Choose launcher",
                                         comment: "Tooltip for choosing the Splash launcher"))
                        }
                        HStack(spacing: 7) {
                            Button(String(localized: "integrations.splash.apply",
                                          defaultValue: "Apply",
                                          comment: "Apply button for the Splash launcher path")) {
                                Task { await vm.save(.splashPath, client: client) }
                            }
                            .buttonStyle(.omlx(.primary, size: .small))
                            .disabled(vm.splashPathDraft.trimmingCharacters(in: .whitespaces).isEmpty)
                            if !vm.splashPathSetting.isEmpty {
                                Button(String(localized: "integrations.splash.use_auto",
                                              defaultValue: "Detect Automatically",
                                              comment: "Button that clears the Splash path so the server detects the launcher")) {
                                    vm.splashPathDraft = ""
                                    Task { await vm.save(.splashPath, client: client) }
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                            }
                            if vm.editingSplashPath {
                                Button(String(localized: "integrations.splash.cancel",
                                              defaultValue: "Cancel",
                                              comment: "Cancel editing the Splash launcher path")) {
                                    vm.editingSplashPath = false
                                }
                                .buttonStyle(.omlx(.plain, size: .small))
                            }
                        }
                        .fixedSize()
                    }
                }
            } else if let splash = vm.splash {
                Row(
                    label: String(localized: "integrations.splash.binary",
                                  defaultValue: "Splash",
                                  comment: "Row label for the Splash launcher"),
                    sublabel: splash.path ?? ""
                ) {
                    HStack(spacing: 7) {
                        StatusPill(status: .custom(
                            color: theme.greenDot,
                            label: "\(splash.label ?? "Splash") \(splash.version ?? "")",
                            fillBg: true
                        ))
                        .help(splash.autoDetected == true
                              ? String(localized: "integrations.splash.detected",
                                       defaultValue: "Found automatically",
                                       comment: "Tooltip when the Splash launcher was detected")
                              : String(localized: "integrations.splash.configured",
                                       defaultValue: "Set by path",
                                       comment: "Tooltip when the Splash launcher path was set by the user"))
                        Button(String(localized: "integrations.splash.change",
                                      defaultValue: "Change",
                                      comment: "Button to edit the detected Splash launcher path")) {
                            vm.beginEditingSplashPath()
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                    }
                }
            }

            Row(label: String(localized: "integrations.splash.kv_format",
                              defaultValue: "KV Cache Precision",
                              comment: "Row label for the Splash KV cache format"),
                sublabel: String(localized: "integrations.splash.kv_format.sub",
                                 defaultValue: "int8 holds about twice the context of bf16 in the same memory. nvfp4 holds about 1.7 times int8's on Qwen4-35B-A3B alone, the KV that model was trained with; other Splash models stay on int8. Needs Splash 1.8.0 or later.",
                                 comment: "Sublabel for the Splash KV cache format")) {
                Popup(selection: vm.bind($vm.splashKvFormat, save: {
                    Task { await vm.save(.splashKvFormat, client: client) }
                }), width: .controlCompact, options: [
                    ("int8", "int8"), ("bf16", "bf16"), ("nvfp4", "nvfp4")
                ])
            }

            Row(label: String(localized: "integrations.splash.activations",
                              defaultValue: "Activation Precision",
                              comment: "Row label for the Splash attention activation precision"),
                sublabel: String(localized: "integrations.splash.activations.sub",
                                 defaultValue: "bf16 keeps attention in bf16 on M5 and later; auto lets Splash use int8 where it is faster. Applies to Splash 1.6.1 and later.",
                                 comment: "Sublabel for the Splash attention activation precision")) {
                Popup(selection: vm.bind($vm.splashActivations, save: {
                    Task { await vm.save(.splashActivations, client: client) }
                }), width: .controlCompact, options: [("bf16", "bf16"), ("auto", "auto")])
            }

            Row(label: String(localized: "integrations.splash.max_memory",
                              defaultValue: "Memory Limit",
                              comment: "Row label for the Splash memory limit"),
                sublabel: String(localized: "integrations.splash.max_memory.sub",
                                 defaultValue: "Empty gives Splash enough for the full context window; a larger limit gives its prefix cache more room.",
                                 comment: "Sublabel for the Splash memory limit")) {
                TextInput(text: $vm.splashMaxMemoryGb,
                          placeholder: String(localized: "integrations.splash.auto",
                                              defaultValue: "Auto",
                                              comment: "Placeholder for an automatic Splash size"),
                          suffix: "GB",
                          width: .controlNarrow)
            }

            Row(label: String(localized: "integrations.splash.ssd_cache",
                              defaultValue: "SSD Cache",
                              comment: "Row label for the Splash SSD cache size"),
                sublabel: String(localized: "integrations.splash.ssd_cache.sub",
                                 defaultValue: "Splash's prefix cache in the \(DistributionConfig.productName()) SSD cache folder. Empty uses the \(DistributionConfig.productName()) SSD cache size; 0 turns it off.",
                                 comment: "Sublabel for the Splash SSD cache size"),
                warning: String(localized: "integrations.splash.ssd_cache.warning",
                                defaultValue: "Applies to each Splash model, and a model's cache stays after it unloads, so the total can grow to this size times the number of Splash models you use. Set a size when you use more than one.",
                                comment: "Warning under the Splash SSD cache size about its per-model limit")) {
                TextInput(text: $vm.splashSsdCacheGb,
                          placeholder: String(localized: "integrations.splash.auto",
                                              defaultValue: "Auto",
                                              comment: "Placeholder for an automatic Splash size"),
                          suffix: "GB",
                          width: .controlNarrow)
            }

            Row(label: String(localized: "integrations.splash.sparse_kv_memory",
                              defaultValue: "Sparse KV Memory",
                              comment: "Row label for the Splash sparse KV memory cache size"),
                sublabel: String(localized: "integrations.splash.sparse_kv_memory.sub",
                                 defaultValue: "RAM that Qwen3.8-Flash-Next and Qwen4-35B-A3B keep for KV blocks they read back from the SSD. Empty uses Splash's minimum. Applies to Splash 1.4.0 and later.",
                                 comment: "Sublabel for the Splash sparse KV memory cache size")) {
                TextInput(text: $vm.splashSparseKvMemoryGb,
                          placeholder: String(localized: "integrations.splash.auto",
                                              defaultValue: "Auto",
                                              comment: "Placeholder for an automatic Splash size"),
                          suffix: "GB",
                          width: .controlNarrow)
            }

            Row(label: String(localized: "integrations.splash.max_concurrent",
                              defaultValue: "Concurrent Requests",
                              comment: "Row label for the Splash concurrent request limit"),
                sublabel: String(localized: "integrations.splash.max_concurrent.sub",
                                 defaultValue: "How many requests each Splash model serves at once. Auto uses Splash's default of 4. Applies to Splash 1.7.1 and later.",
                                 comment: "Sublabel for the Splash concurrent request limit")) {
                Popup(selection: vm.bind($vm.splashMaxConcurrentRequests, save: {
                    Task { await vm.save(.splashMaxConcurrentRequests, client: client) }
                }), width: .controlCompact,
                      options: [("", String(localized: "integrations.splash.auto",
                                            defaultValue: "Auto",
                                            comment: "Placeholder for an automatic Splash size"))]
                          + (1...8).map { (String($0), String($0)) })
            }

            let running = vm.splash?.models ?? []
            Row(label: String(localized: "integrations.splash.ane_prefill",
                              defaultValue: "Neural Engine Prefill",
                              comment: "Row label for Splash Neural Engine prefill"),
                sublabel: String(localized: "integrations.splash.ane_prefill.sub",
                                 defaultValue: "Let Splash run part of long prompts on the Neural Engine when that is faster.",
                                 comment: "Sublabel for Splash Neural Engine prefill"),
                isLast: false) {
                RowSwitch(isOn: vm.bind($vm.splashAnePrefill, save: {
                    Task { await vm.save(.splashAnePrefill, client: client) }
                }))
            }

            Row(label: String(localized: "integrations.splash.exact_cached_states",
                              defaultValue: "Exact Cached States",
                              comment: "Row label for Splash exact cached states"),
                sublabel: String(localized: "integrations.splash.exact_cached_states.sub",
                                 defaultValue: "Restore cached conversations bit for bit instead of from 8-bit codes. Each cached state takes about four times the memory and SSD space. Needs Splash 1.7.0 or later and applies the next time the model loads.",
                                 comment: "Sublabel for Splash exact cached states"),
                isLast: running.isEmpty) {
                RowSwitch(isOn: vm.bind($vm.splashExactCachedStates, save: {
                    Task { await vm.save(.splashExactCachedStates, client: client) }
                }))
            }

            ForEach(Array(running.enumerated()), id: \.element.id) { index, model in
                Row(label: model.id,
                    sublabel: model.logPath,
                    isLast: index == running.count - 1) {
                    let used = ByteFormat.binary(UInt64(max(0, model.memoryBytes ?? 0)), units: .gb ... .gb, precision: .fixed(1), includeUnit: false)
                    let budget = ByteFormat.binary(UInt64(max(0, model.memoryBudgetBytes ?? 0)), units: .gb ... .gb, precision: .fixed(1), includeUnit: false)
                    Text("\(used) / \(budget) GB")
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                }
            }
        }
        FooterBar {
            Button(String(localized: "integrations.splash.limits.apply",
                          defaultValue: "Apply",
                          comment: "Apply button for the Splash memory and SSD cache sizes")) {
                Task { await vm.save(.splashLimits, client: client) }
            }
            .buttonStyle(.omlx(.primary))
            .disabled(!vm.hasPendingSplashLimits)
        }
    }
}

private struct TransformersEngineSection: View {
    @Bindable var vm: IntegrationsScreenVM
    let client: OMLXClient

    @Environment(AppServices.self) private var services
    @State private var confirmingTorchRemoval = false

    private var torchRemovalMessage: String {
        if let sizeBytes = vm.transformers?.runtime.sizeBytes, sizeBytes > 0 {
            let size = ByteFormat.binary(Int64(sizeBytes))
            return String(localized: "integrations.transformers.remove.confirm_message_size",
                          defaultValue: "This will delete the downloaded PyTorch runtime (\(size)) from disk. You will need to download it again to use the Transformers engine.",
                          comment: "Body text inside the remove PyTorch runtime confirmation dialog when disk size is known; placeholder is formatted size")
        }
        return String(localized: "integrations.transformers.remove.confirm_message",
                      defaultValue: "This will delete the downloaded PyTorch runtime from disk. You will need to download it again to use the Transformers engine.",
                      comment: "Body text inside the remove PyTorch runtime confirmation dialog when disk size is unknown")
    }

    private var runtimeText: String {
        guard let status = vm.transformers else { return "" }
        let runtime = status.runtime
        if let version = status.torchVersion, !runtime.active {
            return String(localized: "integrations.transformers.runtime.system",
                          defaultValue: "Uses PyTorch \(version) from this Python environment.",
                          comment: "PyTorch runtime row when the server already has PyTorch; placeholder is its version")
        }
        switch runtime.state {
        case "installing":
            let done = ByteFormat.binary(Int64(runtime.downloadedBytes))
            let total = ByteFormat.binary(Int64(runtime.downloadBytes))
            return String(localized: "integrations.transformers.runtime.downloading",
                          defaultValue: "Downloading \(done) of \(total)…",
                          comment: "PyTorch runtime download progress; placeholders are downloaded and total sizes")
        case "installed":
            let size = ByteFormat.binary(Int64(runtime.sizeBytes ?? 0))
            return String(localized: "integrations.transformers.runtime.installed",
                          defaultValue: "PyTorch \(runtime.version) installed, \(size) on disk.",
                          comment: "PyTorch runtime row when installed; placeholders are the version and disk size")
        default:
            let size = ByteFormat.binary(Int64(runtime.downloadBytes))
            return String(localized: "integrations.transformers.runtime.not_installed",
                          defaultValue: "PyTorch \(runtime.version) is not included in the app. The download is \(size).",
                          comment: "PyTorch runtime row before download; placeholders are the version and download size")
        }
    }

    var body: some View {
        SectionHeader(
            "Transformers",
            subtitle: String(localized: "integrations.transformers.sub",
                             defaultValue: "Experimental. Runs chat models (with image input on supported vision models), embedding models and rerankers with Hugging Face Transformers on PyTorch instead of MLX, inside the \(DistributionConfig.productName()) server. Choose it per model in Model Settings → Advanced.",
                             comment: "Subtitle for the Transformers engine section")
        )

        let runtime = vm.transformers?.runtime
        let restartRequired = vm.transformers?.restartRequired == true
        ListGroup {
            Row(label: String(localized: "integrations.transformers.runtime",
                              defaultValue: "PyTorch Runtime",
                              comment: "Row label for the downloadable PyTorch runtime"),
                sublabel: runtimeText,
                warning: runtime?.state == "error" ? runtime?.error : nil) {
                if runtime?.state == "installing" {
                    ProgressView(value: Double(runtime?.downloadedBytes ?? 0),
                                 total: Double(runtime?.downloadBytes ?? 0))
                        .frame(width: 120)
                } else if runtime?.state == "installed" {
                    Button {
                        confirmingTorchRemoval = true
                    } label: {
                        HStack(spacing: 5) {
                            if vm.removingTorchRuntime {
                                ProgressView().controlSize(.mini)
                            }
                            Text(String(localized: "integrations.transformers.remove",
                                        defaultValue: "Remove",
                                        comment: "Button that deletes the PyTorch runtime"))
                        }
                    }
                    .buttonStyle(.omlx(.destructive, size: .small))
                    .disabled(runtime?.active == true || vm.removingTorchRuntime)
                    .help(runtime?.active == true
                          ? String(localized: "integrations.transformers.remove.in_use",
                                   defaultValue: "The server is using it. Turn off the engine and restart the server to remove it.",
                                   comment: "Tooltip on the disabled Remove button while the server uses the PyTorch runtime")
                          : "")
                } else if vm.transformers?.torchVersion == nil {
                    Button(String(localized: "integrations.transformers.download",
                                  defaultValue: "Download",
                                  comment: "Button that downloads the PyTorch runtime")) {
                        Task { await vm.downloadTorchRuntime(client: client) }
                    }
                    .buttonStyle(.omlx(.primary, size: .small))
                }
            }

            Row(label: String(localized: "integrations.transformers.enabled",
                              defaultValue: "Enable Transformers Engine",
                              comment: "Row label for the Transformers engine switch"),
                sublabel: vm.canEnableTransformersEngine
                    ? String(localized: "integrations.transformers.enabled.sub",
                             defaultValue: "PyTorch loads when the server starts.",
                             comment: "Sublabel for the Transformers engine switch")
                    : String(localized: "integrations.transformers.enabled.needs_runtime",
                             defaultValue: "Download the PyTorch runtime first.",
                             comment: "Sublabel for the Transformers engine switch before the runtime is downloaded"),
                warning: restartRequired
                    ? String(localized: "integrations.transformers.restart_notice",
                             defaultValue: "Restart the server to apply this change.",
                             comment: "Warning after the Transformers engine switch or runtime changes")
                    : nil) {
                HStack(spacing: 7) {
                    if restartRequired {
                        Button(String(localized: "integrations.transformers.restart",
                                      defaultValue: "Restart Server",
                                      comment: "Button that restarts the server to apply the Transformers engine switch")) {
                            Task { await vm.restartServer(services: services, client: client) }
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                    }
                    RowSwitch(isOn: vm.bind($vm.transformersEngineEnabled, save: {
                        Task { await vm.save(.transformersEngineEnabled, client: client) }
                    }))
                    .disabled(!vm.canEnableTransformersEngine)
                }
            }

            LatestTransformersRows(vm: vm, client: client)
        }
        .task { await vm.loadLatestTransformersOnPyPI(client: client) }
        .confirmationDialog(
            String(localized: "integrations.transformers.remove.confirm_title",
                   defaultValue: "Remove PyTorch Runtime?",
                   comment: "Confirmation dialog title before deleting the downloaded PyTorch runtime"),
            isPresented: $confirmingTorchRemoval,
            titleVisibility: .visible
        ) {
            Button(String(localized: "integrations.transformers.remove.confirm_button",
                          defaultValue: "Remove PyTorch Runtime",
                          comment: "Destructive confirm button inside the remove PyTorch runtime dialog"),
                   role: .destructive) {
                Task { await vm.removeTorchRuntime(client: client) }
            }
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Generic cancel button"),
                   role: .cancel) {}
        } message: {
            Text(torchRemovalMessage)
        }
    }
}

private struct LatestTransformersRows: View {
    @Bindable var vm: IntegrationsScreenVM
    let client: OMLXClient

    @Environment(AppServices.self) private var services
    @State private var confirmingLatestRemoval = false

    private var latestRemovalMessage: String {
        if let version = vm.transformers?.latest.version, !version.isEmpty {
            return String(localized: "integrations.transformers.latest.remove.confirm_message_version",
                          defaultValue: "This will delete downloaded Transformers \(version) from disk. You will need to download it again to use it instead of the bundled version.",
                          comment: "Body text inside the remove Latest Transformers confirmation dialog when version is known; placeholder is version")
        }
        return String(localized: "integrations.transformers.latest.remove.confirm_message",
                      defaultValue: "This will delete the downloaded Transformers package from disk. You will need to download it again to use it instead of the bundled version.",
                      comment: "Body text inside the remove Latest Transformers confirmation dialog")
    }

    private var latestText: String {
        guard let latest = vm.transformers?.latest else { return "" }
        if latest.state == "installing" {
            if latest.downloadBytes > 0, latest.downloadedBytes >= latest.downloadBytes {
                return String(localized: "integrations.transformers.latest.checking",
                              defaultValue: "Checking that \(DistributionConfig.productName()) starts with it…",
                              comment: "Latest transformers row while the downloaded packages are import-checked")
            }
            let done = ByteFormat.binary(Int64(latest.downloadedBytes))
            let total = ByteFormat.binary(Int64(latest.downloadBytes))
            return String(localized: "integrations.transformers.runtime.downloading",
                          defaultValue: "Downloading \(done) of \(total)…",
                          comment: "PyTorch runtime download progress; placeholders are downloaded and total sizes")
        }
        var parts = [String(localized: "integrations.transformers.latest.bundled",
                            defaultValue: "Bundled \(latest.bundledVersion ?? "")",
                            comment: "Latest transformers row: the transformers version the app ships")]
        if let version = latest.version {
            parts.append(String(localized: "integrations.transformers.latest.downloaded",
                                defaultValue: "downloaded \(version)",
                                comment: "Latest transformers row: the downloaded transformers version"))
        }
        if let pypi = vm.latestTransformersOnPyPI {
            parts.append(String(localized: "integrations.transformers.latest.pypi",
                                defaultValue: "latest on PyPI \(pypi.version)",
                                comment: "Latest transformers row: the newest transformers release on PyPI"))
        }
        if !latest.packages.isEmpty {
            let packages = latest.packages.joined(separator: ", ")
            parts.append(String(localized: "integrations.transformers.latest.packages",
                                defaultValue: "with \(packages)",
                                comment: "Latest transformers row: dependencies downloaded with it"))
        }
        return parts.joined(separator: " · ")
    }

    var body: some View {
        let latest = vm.transformers?.latest
        let inUse = latest?.state == "installed" && latest?.version == latest?.activeVersion
        let pypi = vm.latestTransformersOnPyPI
        let failure = latest?.failure ?? ""
        Row(label: String(localized: "integrations.transformers.latest",
                          defaultValue: "Latest Transformers",
                          comment: "Row label for the downloadable newer transformers"),
            sublabel: latestText,
            warning: failure.isEmpty ? latest?.error : failure) {
            if latest?.state == "installing" {
                ProgressView(value: Double(latest?.downloadedBytes ?? 0),
                             total: Double(max(latest?.downloadBytes ?? 0, 1)))
                    .frame(width: 120)
            } else {
                HStack(spacing: 7) {
                    if let pypi, pypi.newer, pypi.version != latest?.version {
                        Button(String(localized: "integrations.transformers.latest.download",
                                      defaultValue: "Download Latest",
                                      comment: "Button that downloads the newest transformers from PyPI")) {
                            Task { await vm.downloadLatestTransformers(client: client) }
                        }
                        .buttonStyle(.omlx(.primary, size: .small))
                        .disabled(vm.removingLatestTransformers)
                    }
                    if latest?.state == "installed" {
                        Button {
                            confirmingLatestRemoval = true
                        } label: {
                            HStack(spacing: 5) {
                                if vm.removingLatestTransformers {
                                    ProgressView().controlSize(.mini)
                                }
                                Text(String(localized: "integrations.transformers.remove",
                                            defaultValue: "Remove",
                                            comment: "Button that deletes the PyTorch runtime"))
                            }
                        }
                        .buttonStyle(.omlx(.destructive, size: .small))
                        .disabled(inUse || vm.removingLatestTransformers)
                        .help(inUse
                              ? String(localized: "integrations.transformers.latest.in_use",
                                       defaultValue: "The server is using it. Turn it off and restart the server to remove it.",
                                       comment: "Tooltip on the disabled Remove button while the server uses the downloaded transformers")
                              : "")
                    }
                }
            }
        }
        .confirmationDialog(
            String(localized: "integrations.transformers.latest.remove.confirm_title",
                   defaultValue: "Remove Latest Transformers?",
                   comment: "Confirmation dialog title before deleting the downloaded Latest Transformers package"),
            isPresented: $confirmingLatestRemoval,
            titleVisibility: .visible
        ) {
            Button(String(localized: "integrations.transformers.latest.remove.confirm_button",
                          defaultValue: "Remove Latest Transformers",
                          comment: "Destructive confirm button inside the remove Latest Transformers dialog"),
                   role: .destructive) {
                Task { await vm.removeLatestTransformers(client: client) }
            }
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Generic cancel button"),
                   role: .cancel) {}
        } message: {
            Text(latestRemovalMessage)
        }

        Row(label: String(localized: "integrations.transformers.latest.enabled",
                          defaultValue: "Use Latest Transformers",
                          comment: "Row label for the switch that puts the downloaded transformers in front of the bundled one"),
            sublabel: vm.canEnableLatestTransformers
                ? nil
                : String(localized: "integrations.transformers.latest.needs_download",
                         defaultValue: "Download a newer transformers first.",
                         comment: "Sublabel for the latest transformers switch before a download"),
            warning: String(localized: "integrations.transformers.latest.warning",
                            defaultValue: "Experimental. Also used by MLX models. Restart required.",
                            comment: "Warning under the latest transformers switch"),
            isLast: true) {
            HStack(spacing: 7) {
                if latest?.restartRequired == true {
                    Button(String(localized: "integrations.transformers.restart",
                                  defaultValue: "Restart Server",
                                  comment: "Button that restarts the server to apply the Transformers engine switch")) {
                        Task { await vm.restartServer(services: services, client: client) }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                }
                RowSwitch(isOn: vm.bind($vm.latestTransformersEnabled, save: {
                    Task { await vm.save(.latestTransformersEnabled, client: client) }
                }))
                .disabled(!vm.canEnableLatestTransformers)
            }
        }
    }
}

// MARK: - MarkItDown

private struct MarkItDownSection: View {
    @Bindable var vm: IntegrationsScreenVM
    let client: OMLXClient

    @FocusState private var focusedLimit: IntegrationsScreenVM.Field?

    var body: some View {
        SectionHeader(
            String(localized: "integrations.section.markitdown",
                   defaultValue: "MarkItDown",
                   comment: "Section header for MarkItDown document conversion")
        )

        ListGroup {
            Row(label: String(localized: "integrations.markitdown.enabled",
                              defaultValue: "Enable MarkItDown",
                              comment: "Row label for enabling MarkItDown"),
                sublabel: String(localized: "integrations.markitdown.enabled.sub",
                                 defaultValue: "Preprocess supported file attachments before LLM requests.",
                                 comment: "Sublabel for enabling MarkItDown")) {
                RowSwitch(isOn: vm.bind($vm.markitdownEnabled, save: {
                    Task { await vm.save(.markitdownEnabled, client: client) }
                }))
                .disabled(vm.isSavingMarkitdownVisibility)
                .accessibilityLabel(Text("integrations.markitdown.enabled"))
            }

            Row(label: String(localized: "integrations.markitdown.expose_model",
                              defaultValue: "Show as model",
                              comment: "Row label for exposing MarkItDown in model lists"),
                sublabel: String(localized: "integrations.markitdown.expose_model.sub",
                                 defaultValue: "Expose MarkItDown in model lists for direct Markdown conversion requests.",
                                 comment: "Sublabel for exposing MarkItDown in model lists")) {
                RowSwitch(isOn: vm.bind($vm.markitdownModelVisible, save: {
                    Task { await vm.save(.markitdownExposeModel, client: client) }
                }))
                .disabled(!vm.markitdownEnabled || vm.isSavingMarkitdownVisibility)
                .accessibilityLabel(Text("integrations.markitdown.expose_model"))
            }

            Row(label: String(localized: "integrations.markitdown.max_file_size",
                              defaultValue: "Max file size",
                              comment: "Row label for the maximum MarkItDown file size"),
                sublabel: String(localized: "integrations.markitdown.max_file_size.sub",
                                 defaultValue: "Reject larger document attachments before conversion.",
                                 comment: "Sublabel for the maximum MarkItDown file size")) {
                TextInput(text: $vm.markitdownMaxFileSizeText, suffix: "MB", width: .controlNarrow)
                    .focused($focusedLimit, equals: .markitdownMaxFileSize)
                    .onSubmit { Task { await vm.save(.markitdownMaxFileSize, client: client) } }
                    .disabled(vm.savingMarkitdownFields.contains(.markitdownMaxFileSize))
                    .accessibilityLabel(Text("integrations.markitdown.max_file_size"))
            }

            Row(label: String(localized: "integrations.markitdown.max_files",
                              defaultValue: "Max files per request",
                              comment: "Row label for the maximum MarkItDown files per request"),
                sublabel: String(localized: "integrations.markitdown.max_files.sub",
                                 defaultValue: "Limit document attachments converted in one request.",
                                 comment: "Sublabel for the maximum MarkItDown files per request")) {
                TextInput(text: $vm.markitdownMaxFilesText, width: .controlNarrow)
                    .focused($focusedLimit, equals: .markitdownMaxFiles)
                    .onSubmit { Task { await vm.save(.markitdownMaxFiles, client: client) } }
                    .disabled(vm.savingMarkitdownFields.contains(.markitdownMaxFiles))
                    .accessibilityLabel(Text("integrations.markitdown.max_files"))
            }

            Row(label: String(localized: "integrations.markitdown.pdf_processing_engine",
                              defaultValue: "PDF processing engine",
                              comment: "Row label for the MarkItDown PDF processing engine"),
                sublabel: String(localized: "integrations.markitdown.pdf_processing_engine.sub",
                                 defaultValue: "Select whether PDF document requests are processed by MarkItDown itself or by an OCR engine.",
                                 comment: "Sublabel for the MarkItDown PDF processing engine"),
                warning: vm.markitdownPdfWarning,
                isLast: true) {
                Popup(selection: vm.bind($vm.markitdownPdfProcessingEngine, save: {
                    Task { await vm.save(.markitdownPdfProcessingEngine, client: client) }
                }), width: .controlMedium, options: vm.markitdownPdfOptions)
                .disabled(vm.savingMarkitdownFields.contains(.markitdownPdfProcessingEngine))
                .accessibilityLabel(Text("integrations.markitdown.pdf_processing_engine"))
            }
        }
        .onChange(of: focusedLimit) { previous, _ in
            if let previous { Task { await vm.save(previous, client: client) } }
        }
        .onDisappear {
            if let focusedLimit { Task { await vm.save(focusedLimit, client: client) } }
        }
    }
}

// MARK: - Web Search

private struct WebSearchSection: View {
    @Bindable var vm: IntegrationsScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme
    @FocusState private var focusedField: IntegrationsScreenVM.WebSearchField?

    var body: some View {
        SectionHeader(String(localized: "integrations.websearch.section_label", defaultValue: "Web Search", comment: "Web search settings"))
        ListGroup {
            Row(label: String(localized: "integrations.websearch.provider", defaultValue: "Search provider", comment: "Web search settings"),
                sublabel: String(localized: "integrations.websearch.provider_hint", defaultValue: "Backend used by the chat web search tool. DDGS Total queries every available engine and needs no key.", comment: "Web search settings")) {
                Popup("integrations.websearch.provider", selection: vm.bind($vm.webSearch.provider, save: { save(.provider) }),
                      width: .controlMedium, options: [
                    ("ddgs", String(localized: "integrations.websearch.provider_ddgs_total", defaultValue: "DDGS Total", comment: "Web search settings")),
                    ("ddgs_custom", String(localized: "integrations.websearch.provider_ddgs_custom", defaultValue: "DDGS Custom", comment: "Web search settings")),
                    ("duckduckgo", String(localized: "integrations.websearch.provider_duckduckgo", defaultValue: "DuckDuckGo", comment: "Web search settings")),
                    ("brave", String(localized: "integrations.websearch.provider_brave", defaultValue: "Brave Search", comment: "Web search settings")),
                    ("searxng", String(localized: "integrations.websearch.provider_searxng", defaultValue: "SearXNG", comment: "Web search settings"))
                ])
                .disabled(vm.savingWebSearchFields.contains(.provider))
                .accessibilityLabel(Text("integrations.websearch.provider"))
            }
            if vm.webSearch.provider == "ddgs_custom" {
                FreeRow {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(String(localized: "integrations.websearch.ddgs_backends", defaultValue: "Search engines", comment: "Web search settings"))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.text)
                        Text(String(localized: "integrations.websearch.ddgs_backends_hint", defaultValue: "Pick at least one engine to query. All of these work without an API key.", comment: "Web search settings"))
                            .font(.omlxText(11.5))
                            .foregroundStyle(theme.textSecondary)
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 130), alignment: .leading)], alignment: .leading) {
                            ForEach(IntegrationsScreenVM.ddgsBackends, id: \.self) { backend in
                                Toggle(backend, isOn: Binding(
                                    get: { vm.ddgsBackendChecked(backend) },
                                    set: { selected in
                                        vm.setDdgsBackend(backend, selected: selected)
                                        save(.ddgsBackends)
                                    }
                                ))
                                .toggleStyle(.checkbox)
                            }
                        }
                        .disabled(vm.savingWebSearchFields.contains(.ddgsBackends))
                    }
                }
            }
            if vm.webSearch.provider == "brave" {
                Row(label: String(localized: "integrations.websearch.brave_api_key", defaultValue: "Brave API key", comment: "Web search settings"),
                    sublabel: String(localized: "integrations.websearch.brave_api_key_hint", defaultValue: "Subscription token from the Brave Search API dashboard.", comment: "Web search settings")) {
                    TextInput("integrations.websearch.brave_api_key", text: $vm.webSearch.braveApiKey, isSecure: true, width: .controlMedium)
                        .focused($focusedField, equals: .braveApiKey)
                        .onSubmit { save(.braveApiKey) }
                        .onDisappear { save(.braveApiKey) }
                        .disabled(vm.savingWebSearchFields.contains(.braveApiKey))
                        .accessibilityLabel(Text("integrations.websearch.brave_api_key"))
                }
            }
            if vm.webSearch.provider == "searxng" {
                Row(label: String(localized: "integrations.websearch.searxng_url", defaultValue: "SearXNG instance URL", comment: "Web search settings"),
                    sublabel: String(localized: "integrations.websearch.searxng_url_hint", defaultValue: "Base URL of a SearXNG instance with the JSON output format enabled.", comment: "Web search settings")) {
                    TextInput("integrations.websearch.searxng_url", text: $vm.webSearch.searxngUrl, placeholder: "http://localhost:8888", width: .controlMedium)
                        .focused($focusedField, equals: .searxngUrl)
                        .onSubmit { save(.searxngUrl) }
                        .onDisappear { save(.searxngUrl) }
                        .disabled(vm.savingWebSearchFields.contains(.searxngUrl))
                        .accessibilityLabel(Text("integrations.websearch.searxng_url"))
                }
            }
            Row(label: String(localized: "integrations.websearch.max_results", defaultValue: "Results per search", comment: "Web search settings"),
                sublabel: String(localized: "integrations.websearch.max_results_hint", defaultValue: "How many sources one web_search call returns (1-10).", comment: "Web search settings")) {
                TextInput("integrations.websearch.max_results", text: $vm.webSearch.maxResults, isNumeric: true, range: 1...10, step: 1, width: .controlNarrow,
                          onStep: { save(.maxResults) })
                    .focused($focusedField, equals: .maxResults)
                    .onSubmit { save(.maxResults) }
                    .onDisappear { save(.maxResults) }
                    .disabled(vm.savingWebSearchFields.contains(.maxResults))
                    .accessibilityLabel(Text("integrations.websearch.max_results"))
            }
            Row(label: String(localized: "integrations.websearch.content_mode", defaultValue: "Result content", comment: "Web search settings"),
                sublabel: String(localized: "integrations.websearch.content_mode_hint", defaultValue: "Snippets keep the prompt small. Full page content fetches and inlines each result page.", comment: "Web search settings")) {
                Popup("integrations.websearch.content_mode", selection: vm.bind($vm.webSearch.contentMode, save: { save(.contentMode) }),
                      width: .controlMedium, options: [
                    ("snippet", String(localized: "integrations.websearch.content_mode_snippet", defaultValue: "Snippets only", comment: "Web search settings")),
                    ("full", String(localized: "integrations.websearch.content_mode_full", defaultValue: "Full page content", comment: "Web search settings"))
                ])
                .disabled(vm.savingWebSearchFields.contains(.contentMode))
                .accessibilityLabel(Text("integrations.websearch.content_mode"))
            }
            if vm.webSearch.contentMode == "full" {
                Row(label: String(localized: "integrations.websearch.content_truncate", defaultValue: "Truncate page content", comment: "Web search settings"),
                    sublabel: String(localized: "integrations.websearch.content_truncate_hint", defaultValue: "Cut each fetched page at the limit below. Turning this off can flood the model context.", comment: "Web search settings")) {
                    RowSwitch(isOn: vm.bind($vm.webSearch.contentTruncate, save: { save(.contentTruncate) }))
                        .disabled(vm.savingWebSearchFields.contains(.contentTruncate))
                        .accessibilityLabel(Text("integrations.websearch.content_truncate"))
                }
                if vm.webSearch.contentTruncate {
                    Row(label: String(localized: "integrations.websearch.content_max_chars", defaultValue: "Content limit", comment: "Web search settings"),
                        sublabel: String(localized: "integrations.websearch.content_max_chars_hint", defaultValue: "Maximum characters kept per fetched page.", comment: "Web search settings")) {
                        TextInput("integrations.websearch.content_max_chars", text: $vm.webSearch.contentMaxChars, isNumeric: true, range: 1...Double(Int.max), step: 1000,
                                  suffix: String(localized: "integrations.websearch.chars_suffix", defaultValue: "chars", comment: "Web search settings"), width: .controlCompact,
                                  onStep: { save(.contentMaxChars) })
                            .focused($focusedField, equals: .contentMaxChars)
                            .onSubmit { save(.contentMaxChars) }
                            .onDisappear { save(.contentMaxChars) }
                            .disabled(vm.savingWebSearchFields.contains(.contentMaxChars))
                            .accessibilityLabel(Text("integrations.websearch.content_max_chars"))
                    }
                }
            }
            FreeRow(isLast: true) {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(String(localized: "integrations.websearch.test_label", defaultValue: "Run a test search with the settings above", comment: "Web search settings"))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.text)
                        if let message = vm.webSearchTestMessage {
                            Text(message)
                                .font(.omlxText(11.5))
                                .foregroundStyle(vm.webSearchTestOK == true ? theme.successText : theme.warningText)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    Spacer(minLength: 0)
                    Button(vm.webSearchTesting ? String(localized: "integrations.websearch.testing", defaultValue: "Testing...", comment: "Web search settings") : String(localized: "integrations.websearch.test_button", defaultValue: "Test search", comment: "Web search settings")) {
                        Task { await vm.testWebSearch(client: client) }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(vm.webSearchTesting)
                }
            }
        }
        .onChange(of: focusedField) { previous, _ in
            if let previous { save(previous) }
        }
    }

    private func save(_ field: IntegrationsScreenVM.WebSearchField) {
        Task { await vm.saveWebSearch(field, client: client) }
    }
}

// MARK: - Applications

/// One tile per tool, with the selected tool's panel underneath. Mirrors the
/// web dashboard's Applications card.
private struct ApplicationsSection: View {
    @Bindable var vm: IntegrationsScreenVM
    let client: OMLXClient

    @State private var selected: IntegrationTool?
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "integrations.section.applications",
                   defaultValue: "Applications",
                   comment: "Section header for the per-tool launcher grid"),
            subtitle: String(localized: "integrations.section.applications.sub",
                             defaultValue: "Model and launcher command for each tool that talks to \(DistributionConfig.productName()).",
                             comment: "Subtitle for the Applications section")
        )

        ListGroup {
            FreeRow(verticalPadding: 12) {
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: 108, maximum: 140), spacing: 8)],
                    alignment: .leading,
                    spacing: 8
                ) {
                    ForEach(IntegrationTool.allCases) { tool in
                        ApplicationTile(tool: tool, isSelected: selected == tool) {
                            selected = selected == tool ? nil : tool
                        }
                    }
                }
            }
            if let selected {
                panel(for: selected)
            } else {
                FreeRow(isLast: true, verticalPadding: 8) {
                    Text(String(localized: "integrations.applications.hint",
                                defaultValue: "Pick a tool to see its launcher command.",
                                comment: "Hint under the tool grid while no tool is selected"))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textTertiary)
                }
            }
        }
    }

    @ViewBuilder
    private func panel(for tool: IntegrationTool) -> some View {
        switch tool {
        case .claude:
            ClaudeApplicationPanel(vm: vm, client: client)
        case .codex:
            ApplicationPanelRows(
                tool: tool,
                modelBinding: vm.bind($vm.codexModel, save: {
                    Task { await vm.save(.codexModel, client: client) }
                }),
                modelOptions: vm.modelOptions,
                commands: [
                    LauncherCommand(
                        String(localized: "integrations.codex.cli",
                               defaultValue: "CLI",
                               comment: "Label for the Codex CLI launcher command"),
                        vm.codexCommand
                    ),
                    LauncherCommand(
                        String(localized: "integrations.codex.app",
                               defaultValue: "Desktop App",
                               comment: "Label for the Codex desktop app launcher command"),
                        vm.codexAppCommand
                    ),
                ]
            )
        case .dsh:
            ApplicationPanelRows(
                tool: tool,
                modelBinding: vm.bind($vm.dshModel, save: {
                    Task { await vm.save(.dshModel, client: client) }
                }),
                modelOptions: vm.modelOptions,
                commands: [LauncherCommand(nil, vm.dshCommand)]
            )
        case .opencode:
            ApplicationPanelRows(
                tool: tool,
                modelBinding: vm.bind($vm.opencodeModel, save: {
                    Task { await vm.save(.opencodeModel, client: client) }
                }),
                modelOptions: vm.modelOptions,
                commands: [LauncherCommand(nil, vm.opencodeCommand)]
            )
        case .openclaw:
            ApplicationPanelRows(
                tool: tool,
                modelBinding: vm.bind($vm.openclawModel, save: {
                    Task { await vm.save(.openclawModel, client: client) }
                }),
                modelOptions: vm.modelOptions,
                commands: [LauncherCommand(nil, vm.openclawCommand)],
                profile: ApplicationProfilePicker(
                    label: String(localized: "integrations.openclaw.profile_label",
                                  defaultValue: "Tools profile",
                                  comment: "Row label for the OpenClaw tools-profile picker"),
                    sublabel: String(localized: "integrations.openclaw.profile_sub",
                                     defaultValue: "Built-in MCP tools the OpenClaw launcher exposes",
                                     comment: "Sublabel for the OpenClaw tools-profile picker"),
                    binding: vm.bind($vm.openclawToolsProfile, save: {
                        Task { await vm.save(.openclawToolsProfile, client: client) }
                    }),
                    options: [
                        ("minimal", String(localized: "integrations.openclaw.profile.minimal",
                                           defaultValue: "Minimal",
                                           comment: "OpenClaw tools profile option: minimal")),
                        ("coding", String(localized: "integrations.openclaw.profile.coding",
                                          defaultValue: "Coding",
                                          comment: "OpenClaw tools profile option: coding")),
                        ("messaging", String(localized: "integrations.openclaw.profile.messaging",
                                             defaultValue: "Messaging",
                                             comment: "OpenClaw tools profile option: messaging")),
                        ("full", String(localized: "integrations.openclaw.profile.full",
                                        defaultValue: "Full",
                                        comment: "OpenClaw tools profile option: full")),
                    ]
                )
            )
        case .hermes:
            ApplicationPanelRows(
                tool: tool,
                modelBinding: vm.bind($vm.hermesModel, save: {
                    Task { await vm.save(.hermesModel, client: client) }
                }),
                modelOptions: vm.modelOptions,
                commands: [LauncherCommand(nil, vm.hermesCommand)]
            )
        case .pi:
            ApplicationPanelRows(
                tool: tool,
                modelBinding: vm.bind($vm.piModel, save: {
                    Task { await vm.save(.piModel, client: client) }
                }),
                modelOptions: vm.modelOptions,
                commands: [LauncherCommand(nil, vm.piCommand)]
            )
        case .vibe:
            ApplicationPanelRows(
                tool: tool,
                modelBinding: vm.bind($vm.vibeModel, save: {
                    Task { await vm.save(.vibeModel, client: client) }
                }),
                modelOptions: vm.modelOptions,
                commands: [LauncherCommand(nil, vm.vibeCommand)]
            )
        case .copilot:
            ApplicationPanelRows(
                tool: tool,
                modelBinding: vm.bind($vm.copilotModel, save: {
                    Task { await vm.save(.copilotModel, client: client) }
                }),
                modelOptions: vm.modelOptions,
                commands: [LauncherCommand(nil, vm.copilotCommand)]
            )
        }
    }
}

/// The launcher's tools, in the web card's order.
private enum IntegrationTool: String, CaseIterable, Identifiable {
    case claude, codex, dsh, opencode, openclaw, hermes, pi, vibe, copilot

    var id: String { rawValue }

    var assetName: String {
        switch self {
        case .claude: return "IntegrationClaude"
        case .codex: return "IntegrationCodex"
        case .dsh: return "IntegrationDsh"
        case .opencode: return "IntegrationOpenCode"
        case .openclaw: return "IntegrationOpenClaw"
        case .hermes: return "IntegrationHermes"
        case .pi: return "IntegrationPi"
        case .vibe: return "IntegrationVibe"
        case .copilot: return "IntegrationCopilot"
        }
    }

    var title: String {
        switch self {
        case .claude:
            return String(localized: "integrations.tool.claude",
                          defaultValue: "Claude Code",
                          comment: "Display name for the Claude Code integration")
        case .codex:
            return String(localized: "integrations.tool.codex",
                          defaultValue: "Codex",
                          comment: "Display name for the Codex integration")
        case .dsh:
            return String(localized: "integrations.tool.dsh",
                          defaultValue: "DeepSeek Harness",
                          comment: "Display name for the DeepSeek Harness (dsh) integration")
        case .opencode:
            return String(localized: "integrations.tool.opencode",
                          defaultValue: "OpenCode",
                          comment: "Display name for the OpenCode integration")
        case .openclaw:
            return String(localized: "integrations.tool.openclaw",
                          defaultValue: "OpenClaw",
                          comment: "Display name for the OpenClaw integration")
        case .hermes:
            return String(localized: "integrations.tool.hermes",
                          defaultValue: "Hermes Agent",
                          comment: "Display name for the Hermes Agent integration")
        case .pi:
            return String(localized: "integrations.tool.pi",
                          defaultValue: "Pi",
                          comment: "Display name for the Pi integration")
        case .vibe:
            return String(localized: "integrations.tool.vibe",
                          defaultValue: "Mistral Vibe",
                          comment: "Display name for the Mistral Vibe integration")
        case .copilot:
            return String(localized: "integrations.tool.copilot",
                          defaultValue: "Copilot CLI",
                          comment: "Display name for the Copilot CLI integration")
        }
    }
}

private struct ApplicationTile: View {
    let tool: IntegrationTool
    let isSelected: Bool
    let action: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        Button(action: action) {
            VStack(spacing: 6) {
                IntegrationIcon(asset: tool.assetName, size: 40)
                Text(tool.title)
                    .font(.omlxText(11.5, weight: .medium))
                    .foregroundStyle(isSelected ? theme.text : theme.textSecondary)
                    .multilineTextAlignment(.center)
                    .lineLimit(2, reservesSpace: true)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity)
            }
            .padding(.vertical, 8)
            .padding(.horizontal, 6)
            .frame(maxWidth: .infinity)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(isSelected ? theme.selBg : Color.clear)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(isSelected ? theme.accent.opacity(0.55) : Color.clear,
                                  lineWidth: 1)
            )
            .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        }
        .buttonStyle(.plain)
        .help(tool.title)
        .accessibilityLabel(Text(tool.title))
        .accessibilityAddTraits(isSelected ? [.isSelected] : [])
    }
}

/// Rounded white chip that holds a tool mark, as in the web launcher's tiles.
private struct IntegrationIcon: View {
    let asset: String
    var size: CGFloat = 40

    @Environment(\.omlxTheme) private var theme

    /// The console draws the mark on a white chip in light appearance and on
    /// its dark tile colour in dark, and the assets carry that background, so
    /// the chip fill has to follow or the rounded corners would show a seam.
    private var chipBackground: Color {
        theme.isDark ? Color(red: 29 / 255, green: 29 / 255, blue: 32 / 255) : .white
    }

    /// The web tile rounds its chip to 8 of 36 points; keep that ratio here.
    private var cornerRadius: CGFloat { size * 8 / 36 }

    var body: some View {
        Image(asset)
            .resizable()
            .interpolation(.high)
            .scaledToFill()
            .frame(width: size, height: size)
            .background(chipBackground)
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(theme.groupBorder, lineWidth: 0.5)
            )
            .accessibilityHidden(true)
    }
}

private struct LauncherCommand {
    let caption: String?
    let command: String

    init(_ caption: String?, _ command: String) {
        self.caption = caption
        self.command = command
    }
}

private struct ApplicationProfilePicker {
    let label: String
    let sublabel: String
    let binding: Binding<String>
    let options: [(String, String)]
}

/// Panel for every tool except Claude Code.
private struct ApplicationPanelRows: View {
    let tool: IntegrationTool
    let modelBinding: Binding<String>
    let modelOptions: [(String, String)]
    let commands: [LauncherCommand]
    var profile: ApplicationProfilePicker? = nil

    var body: some View {
        FreeRow {
            ApplicationPanelHead(tool: tool)
        }
        Row(label: String(localized: "integrations.panel.model",
                          defaultValue: "Default model",
                          comment: "Row label for the per-tool default model picker")) {
            Popup(selection: modelBinding, width: .controlMedium, options: modelOptions)
                .accessibilityLabel(Text("integrations.panel.model"))
        }
        if let profile {
            Row(label: profile.label, sublabel: profile.sublabel) {
                Popup(selection: profile.binding, width: .controlMedium, options: profile.options)
                    .accessibilityLabel(Text(profile.label))
            }
        }
        ForEach(commands.indices, id: \.self) { index in
            FreeRow(isLast: index == commands.count - 1) {
                CommandBlock(
                    command: commands[index].command,
                    caption: commands[index].caption
                )
            }
        }
    }
}

/// Claude Code's panel: launcher, mode, tier models, env recipe and Desktop aliases.
private struct ClaudeApplicationPanel: View {
    @Bindable var vm: IntegrationsScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        FreeRow {
            ApplicationPanelHead(tool: .claude)
        }
        FreeRow {
            CommandBlock(command: vm.claudeLaunchCommand)
        }
        Row(label: modeLabel) {
            Segmented(
                selection: vm.bind($vm.claudeMode, save: {
                    Task { await vm.save(.claudeMode, client: client) }
                }),
                options: [
                    ("cloud", String(localized: "integrations.claude.mode.cloud",
                                     defaultValue: "Cloud",
                                     comment: "Claude Code mode option: route to cloud")),
                    ("local", String(localized: "integrations.claude.mode.local",
                                     defaultValue: "Local",
                                     comment: "Claude Code mode option: route to local server")),
                ]
            )
        }
        if vm.claudeMode == "local" {
            Row(label: opusLabel) {
                Popup(
                    selection: vm.bind($vm.opusModel, save: {
                        Task { await vm.save(.opusModel, client: client) }
                    }),
                    width: .controlMedium,
                    options: vm.modelOptions
                )
            }
            Row(label: sonnetLabel) {
                Popup(
                    selection: vm.bind($vm.sonnetModel, save: {
                        Task { await vm.save(.sonnetModel, client: client) }
                    }),
                    width: .controlMedium,
                    options: vm.modelOptions
                )
            }
            Row(label: haikuLabel, sublabel: haikuSublabel) {
                Popup(
                    selection: vm.bind($vm.haikuModel, save: {
                        Task { await vm.save(.haikuModel, client: client) }
                    }),
                    width: .controlMedium,
                    options: vm.modelOptions
                )
            }
        }
        FreeRow(isLast: vm.claudeMode != "local") {
            VStack(alignment: .leading, spacing: 6) {
                CommandBlock(command: vm.claudeEnvRecipeDisplay,
                             copyLoader: { try await vm.claudeEnvRecipeForCopy(client: client) })
                Text(vm.claudeMode == "cloud" ? envRecipeCloud : envRecipeLocal)
                    .font(.omlxText(11))
                    .foregroundStyle(theme.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        // Claude Desktop aliases the tier models, which exist only in Local mode.
        if vm.claudeMode == "local" {
            Row(label: desktopLabel, sublabel: desktopSublabel, isLast: !vm.desktopEnabled) {
                Toggle("", isOn: vm.bind($vm.desktopEnabled, save: {
                    Task { await vm.save(.desktopEnabled, client: client) }
                }))
                .labelsHidden()
                .toggleStyle(.switch)
                .accessibilityLabel(Text(desktopLabel))
            }
            if vm.desktopEnabled {
                FreeRow(isLast: true) {
                    CommandBlock(command: vm.claudeDesktopLaunchCommand, caption: desktopLabel)
                }
            }
        }
    }

    private var modeLabel: String {
        String(localized: "integrations.claude.mode",
               defaultValue: "Mode",
               comment: "Row label for the Claude Code mode segmented control")
    }

    private var opusLabel: String {
        String(localized: "integrations.claude.opus",
               defaultValue: "Opus tier",
               comment: "Row label for the Opus model picker")
    }

    private var sonnetLabel: String {
        String(localized: "integrations.claude.sonnet",
               defaultValue: "Sonnet tier",
               comment: "Row label for the Sonnet model picker")
    }

    private var haikuLabel: String {
        String(localized: "integrations.claude.haiku",
               defaultValue: "Haiku tier",
               comment: "Row label for the Haiku model picker")
    }

    private var haikuSublabel: String {
        String(localized: "integrations.claude.haiku.sub",
               defaultValue: "Used for background tasks and tool calls",
               comment: "Sublabel for the Haiku tier picker")
    }

    private var desktopLabel: String {
        String(localized: "integrations.claude.desktop",
               defaultValue: "Claude Desktop",
               comment: "Row label for the Claude Desktop tier-alias toggle")
    }

    private var desktopSublabel: String {
        String(localized: "integrations.claude.desktop.sub",
               defaultValue: "Expose claude-opus / claude-sonnet / claude-haiku as aliases of the tier models",
               comment: "Sublabel explaining the Claude Desktop tier-alias toggle")
    }

    private var envRecipeCloud: String {
        String(localized: "integrations.setup.advanced.cloud",
               defaultValue: "Resets Anthropic env vars so the real `claude` binary talks to the cloud.",
               comment: "Explanation of the advanced env recipe in cloud mode")
    }

    private var envRecipeLocal: String {
        String(localized: "integrations.setup.advanced.local",
               defaultValue: "Points the real `claude` binary at your local \(DistributionConfig.productName()) server.",
               comment: "Explanation of the advanced env recipe in local mode")
    }
}

private struct ApplicationPanelHead: View {
    let tool: IntegrationTool

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 10) {
            IntegrationIcon(asset: tool.assetName, size: 28)
            Text(tool.title)
                .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                .foregroundStyle(theme.text)
            Spacer(minLength: 0)
        }
    }
}

private struct CommandBlock: View {
    let command: String
    var copyLoader: (() async throws -> String)? = nil
    var caption: String? = nil
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            VStack(alignment: .leading, spacing: 4) {
                Text(caption ?? String(localized: "integrations.command.terminal_caption",
                                       defaultValue: "$ Terminal",
                                       comment: "Caption above each shell command block"))
                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
                    .foregroundStyle(theme.textTertiary)
                    .textCase(.uppercase)
                    .kerning(0.6)
                Text(command)
                    .font(.omlxMono(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            CopyIconButton(
                value: command,
                valueLoader: copyLoader,
                helpText: String(localized: "integrations.command.copy",
                                 defaultValue: "Copy command",
                                 comment: "Tooltip for the copy button on a shell command block")
            )
        }
        .padding(12)
        .background(theme.codeBg)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
    }
}

// MARK: - MCP

/// Path to an MCP server config file consumed by every integration launcher
/// (Claude Code, OpenClaw, Hermes, …). Lives at the bottom of Integrations
/// because it's a shared resource — putting it under any one integration
/// would mislead.
private struct MCPSection: View {
    @Bindable var vm: IntegrationsScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "integrations.section.mcp",
                   defaultValue: "MCP",
                   comment: "Section header for the MCP config path row"),
            subtitle: String(localized: "integrations.section.mcp.sub",
                             defaultValue: "Path to an MCP server config file. Changes apply live without restarting.",
                             comment: "Subtitle for the MCP section")
        ) {
            HStack(spacing: 8) {
                StatusPill(status: .custom(
                    color: theme.greenDot,
                    label: String(localized: "integrations.mcp.live_badge",
                                  defaultValue: "Live",
                                  comment: "Live badge indicating MCP config hot-reloads"),
                    fillBg: true
                ))
                Button {
                    Task { await vm.reloadMCP(client: client) }
                } label: {
                    Label(
                        vm.mcpReloading
                            ? String(localized: "integrations.mcp.reloading",
                                     defaultValue: "Reloading…",
                                     comment: "Label while MCP config is reloading")
                            : String(localized: "integrations.mcp.reload",
                                     defaultValue: "Reload",
                                     comment: "Button to reload MCP config file"),
                        systemImage: "arrow.clockwise"
                    )
                }
                .buttonStyle(.omlx(.normal, size: .small))
                .disabled(vm.mcpReloading)
            }
        }

        let servers = vm.mcpStatus?.servers ?? []
        let configured = vm.mcpStatus?.configured ?? false
        let hasErrorBanner = (vm.mcpError?.isEmpty == false)

        ListGroup {
            Row(
                label: String(localized: "integrations.mcp.config_path",
                              defaultValue: "Config Path",
                              comment: "Row label for the MCP config path input"),
                sublabel: String(localized: "integrations.mcp.config_path.sub",
                                 defaultValue: "Absolute path to an MCP JSON or YAML config file. Leave blank to disable.",
                                 comment: "Sublabel describing the MCP config path field"),
                warning: vm.mcpStatus?.envOverride.map { overridePath in
                    String(localized: "integrations.mcp.env_override",
                           defaultValue: "OMLX_MCP_CONFIG (\(overridePath)) overrides the saved settings path at startup.",
                           comment: "Inline note when OMLX_MCP_CONFIG overrides the saved settings path")
                }
            ) {
                HStack(spacing: 7) {
                    TextInput(
                        text: $vm.mcpConfigPath,
                        placeholder: "/path/to/mcp.json",
                        mono: true,
                        width: .controlWide
                    )
                    Button {
                        vm.chooseMCPConfig()
                    } label: {
                        Image(systemName: "folder")
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .help(String(localized: "integrations.mcp.browse.help",
                                 defaultValue: "Choose MCP config file",
                                 comment: "Tooltip for choosing an MCP config file"))
                }
            }

            Row(
                label: String(localized: "integrations.mcp.expose_tools",
                              defaultValue: "Expose MCP Tools",
                              comment: "Row label for exposing backend MCP tools"),
                sublabel: String(localized: "integrations.mcp.expose_tools.sub",
                                 defaultValue: "Include discovered MCP tools in chat completions.",
                                 comment: "Sublabel for exposing backend MCP tools"),
                isLast: !hasErrorBanner && !configured && servers.isEmpty
            ) {
                RowSwitch(isOn: vm.bind($vm.mcpExposeTools, save: {
                    Task { await vm.save(.mcpExposeTools, client: client) }
                }))
            }

            if let mcpError = vm.mcpError, !mcpError.isEmpty {
                FreeRow(isLast: !configured && servers.isEmpty) {
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(theme.redDot)
                        Text(mcpError)
                            .font(.omlxMono(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.redDot)
                            .textSelection(.enabled)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 6).fill(theme.warningBg))
                }
            }

            if configured || !servers.isEmpty {
                Row(
                    label: servers.isEmpty
                        ? String(localized: "integrations.mcp.servers",
                                 defaultValue: "Connected Servers",
                                 comment: "Header for MCP connected servers list")
                        : String(localized: "integrations.mcp.servers.summary",
                                 defaultValue: "Connected Servers · \(vm.mcpStatus?.connectedCount ?? 0) of \(vm.mcpStatus?.totalCount ?? servers.count)",
                                 comment: "Header showing connected MCP server count"),
                    sublabel: servers.isEmpty
                        ? String(localized: "integrations.mcp.servers.empty",
                                 defaultValue: "No MCP servers are defined in the active config file.",
                                 comment: "Empty state when active MCP config defines no servers")
                        : nil,
                    isLast: servers.isEmpty
                ) {
                    if !servers.isEmpty {
                        Button {
                            Task { await vm.refreshMCPTools(client: client) }
                        } label: {
                            Label(
                                vm.mcpRefreshingTools
                                    ? String(localized: "integrations.mcp.refreshing_tools",
                                             defaultValue: "Refreshing…",
                                             comment: "Label while MCP tools are refreshing")
                                    : String(localized: "integrations.mcp.refresh_tools",
                                             defaultValue: "Refresh Tools",
                                             comment: "Button to refresh discovered MCP tools"),
                                systemImage: "arrow.triangle.2.circlepath"
                            )
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        .disabled(vm.mcpRefreshingTools)
                    }
                }

                ForEach(Array(servers.enumerated()), id: \.element.id) { index, server in
                    FreeRow(isLast: index == servers.count - 1) {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack(spacing: 8) {
                                Text(server.name)
                                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                                    .foregroundStyle(theme.text)
                                Text(server.transport)
                                    .font(.omlxMono(DesignTokens.FontSize.caption))
                                    .foregroundStyle(theme.textSecondary)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(RoundedRectangle(cornerRadius: 4).fill(theme.controlBg))
                                StatusPill(status: mcpStatusPill(for: server.state))
                                Spacer(minLength: 8)
                                if server.toolsCount > 0 {
                                    let isExpanded = vm.mcpExpandedServers.contains(server.name)
                                    Button {
                                        vm.toggleMCPServerExpanded(server.name)
                                    } label: {
                                        HStack(spacing: 4) {
                                            Text(String(localized: "integrations.mcp.tools_count",
                                                        defaultValue: "\(server.toolsCount) tools",
                                                        comment: "Number of tools discovered on an MCP server"))
                                            Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                                                .font(.system(size: 10, weight: .semibold))
                                        }
                                    }
                                    .buttonStyle(.omlx(.plain, size: .small))
                                }
                                Button(
                                    vm.mcpReconnectingServers.contains(server.name)
                                        ? String(localized: "integrations.mcp.reconnecting",
                                                 defaultValue: "Reconnecting…",
                                                 comment: "Label while reconnecting an MCP server")
                                        : String(localized: "integrations.mcp.reconnect",
                                                 defaultValue: "Reconnect",
                                                 comment: "Button to reconnect an MCP server")
                                ) {
                                    Task { await vm.reconnectMCP(server: server.name, client: client) }
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                                .disabled(vm.mcpReconnectingServers.contains(server.name))
                            }

                            if vm.mcpExpandedServers.contains(server.name),
                               let tools = server.tools, !tools.isEmpty {
                                VStack(alignment: .leading, spacing: 5) {
                                    ForEach(tools) { tool in
                                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                                            Text(tool.name)
                                                .font(.omlxMono(DesignTokens.FontSize.caption, weight: .medium))
                                                .foregroundStyle(theme.text)
                                            if let desc = tool.description, !desc.isEmpty {
                                                Text(desc)
                                                    .font(.omlxText(DesignTokens.FontSize.caption))
                                                    .foregroundStyle(theme.textSecondary)
                                                    .lineLimit(2)
                                            }
                                        }
                                    }
                                }
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(RoundedRectangle(cornerRadius: 6).fill(theme.controlBg))
                            }

                            if let err = server.error, !err.isEmpty {
                                HStack(spacing: 6) {
                                    Image(systemName: "exclamationmark.circle.fill")
                                        .foregroundStyle(theme.redDot)
                                    Text(err)
                                        .font(.omlxMono(DesignTokens.FontSize.caption))
                                        .foregroundStyle(theme.redDot)
                                        .textSelection(.enabled)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 5)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(RoundedRectangle(cornerRadius: 6).fill(theme.warningBg))
                            }
                        }
                    }
                }
            }
        }
        FooterBar {
            Button(String(localized: "integrations.mcp.apply",
                          defaultValue: "Apply",
                          comment: "Apply button for the MCP config path")) {
                Task { await vm.save(.mcpConfig, client: client) }
            }
            .buttonStyle(.omlx(.primary))
            .disabled(!vm.hasPendingMCPChanges)
        }
    }

    private func mcpStatusPill(for state: String) -> StatusPill.Status {
        switch state {
        case "connected":
            return .custom(
                color: theme.greenDot,
                label: String(localized: "integrations.mcp.state.connected",
                              defaultValue: "Connected",
                              comment: "Connected MCP server state"),
                fillBg: true
            )
        case "connecting":
            return .starting
        case "error":
            return .error
        default:
            return .custom(
                color: theme.textTertiary,
                label: String(localized: "integrations.mcp.state.disconnected",
                              defaultValue: "Disconnected",
                              comment: "Disconnected MCP server state"),
                fillBg: true
            )
        }
    }
}
