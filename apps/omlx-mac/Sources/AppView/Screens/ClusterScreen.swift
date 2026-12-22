import SwiftUI

struct ClusterScreen: View {
    @Environment(AppServices.self) private var services
    @Environment(\.omlxTheme) private var theme
    @Bindable var vm: ClusterScreenVM

    @State private var pendingForgetMember: ClusterScreenVM.ClusterMember?
    @State private var pendingRemoveDeployment: ClusterDeploymentDTO?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ErrorBanner(
                message: vm.lastError,
                onRetry: { Task { await vm.load(client: services.client) } },
                onDismiss: { vm.lastError = nil }
            )

            ErrorBanner(
                message: vm.statusNotice,
                tone: .info,
                onDismiss: { vm.statusNotice = nil }
            )

            if services.config.tlsEnabled && vm.distributedInferenceEnabled {
                ErrorBanner(
                    message: String(localized: "cluster.warning.tls_conflict",
                                    defaultValue: "TLS cannot be enabled together with Distributed Inference. Disable TLS before restarting the server.",
                                    comment: "Warning banner on Cluster screen when TLS is enabled alongside Distributed Inference"),
                    tone: .warning
                )
            }

            if vm.needsRestart {
                ErrorBanner(
                    message: String(localized: "cluster.warning.restart_required",
                                    defaultValue: "Distributed Inference setting changed. Restart the server to apply.",
                                    comment: "Banner prompting the user to restart the server after toggling Distributed Inference"),
                    tone: .warning,
                    retryLabel: vm.isRestarting
                        ? String(localized: "cluster.button.restarting", defaultValue: "Restarting…", comment: "Button label while server is restarting")
                        : String(localized: "cluster.button.restart_server", defaultValue: "Restart Server", comment: "Button label to restart the server from Cluster screen"),
                    onRetry: vm.isRestarting ? nil : {
                        Task { await vm.restartServer(services: services) }
                    }
                )
            }

            distributedInferenceSection
            pairedMacsSection
            deploymentsSection
        }
        .padding(.bottom, 24)
        .task {
            await vm.load(client: services.client)
        }
        .task(id: vm.distributedInferenceActive) {
            guard vm.distributedInferenceActive else { return }
            await vm.pollRuntime(client: services.client)
        }
        .task(id: vm.showingAutoconfigure) {
            guard vm.showingAutoconfigure, vm.distributedInferenceActive else { return }
            await vm.loadCatalogueIfNeeded(client: services.client)
        }
        .task(id: vm.executionProfile) {
            guard vm.showingAutoconfigure, vm.distributedInferenceActive, vm.needsCatalogueRefresh else { return }
            await vm.loadCatalogueIfNeeded(client: services.client)
        }
        .onDisappear {
            vm.cancelPolling()
        }
        .confirmationDialog(
            String(localized: "cluster.forget.confirm_title",
                   defaultValue: "Forget this peer Mac?",
                   comment: "Confirmation dialog title shown before forgetting a paired peer Mac"),
            isPresented: Binding(
                get: { pendingForgetMember != nil },
                set: { if !$0 { pendingForgetMember = nil } }
            ),
            titleVisibility: .visible,
            presenting: pendingForgetMember
        ) { member in
            Button(String(localized: "cluster.forget.confirm_button",
                          defaultValue: "Forget \(member.displayName)",
                          comment: "Destructive button label inside the forget-peer confirmation dialog; placeholder is the peer display name"),
                   role: .destructive) {
                pendingForgetMember = nil
                Task { await vm.forgetMember(nodeId: member.nodeId, client: services.client) }
            }
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Cancel button label"),
                   role: .cancel) {
                pendingForgetMember = nil
            }
        } message: { member in
            Text(String(localized: "cluster.forget.confirm_message",
                        defaultValue: "Unpairs \(member.displayName) and stops or removes any distributed deployments using this Mac.",
                        comment: "Body text inside the forget-peer confirmation dialog explaining the impact"))
        }
        .confirmationDialog(
            String(localized: "cluster.remove.confirm_title",
                   defaultValue: "Remove this distributed deployment?",
                   comment: "Confirmation dialog title shown before removing a distributed deployment"),
            isPresented: Binding(
                get: { pendingRemoveDeployment != nil },
                set: { if !$0 { pendingRemoveDeployment = nil } }
            ),
            titleVisibility: .visible,
            presenting: pendingRemoveDeployment
        ) { dep in
            Button(String(localized: "cluster.remove.confirm_button",
                          defaultValue: "Remove \(dep.displayName)",
                          comment: "Destructive button label inside the remove-deployment confirmation dialog; placeholder is the deployment display name"),
                   role: .destructive) {
                pendingRemoveDeployment = nil
                Task { await vm.deactivateDeployment(id: dep.deploymentId, client: services.client) }
            }
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Cancel button label"),
                   role: .cancel) {
                pendingRemoveDeployment = nil
            }
        } message: { dep in
            Text(String(localized: "cluster.remove.confirm_message",
                        defaultValue: "Deactivates \(dep.displayName) and removes its cluster deployment configuration. Model files on disk are kept.",
                        comment: "Body text inside the remove-deployment confirmation dialog explaining the impact"))
        }
    }

    // MARK: - Distributed Inference

    private var distributedInferenceSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(String(localized: "cluster.section.distributed_inference",
                                 defaultValue: "Distributed Inference",
                                 comment: "Section heading for Distributed Inference settings on Cluster screen"))
            ListGroup {
                Row(
                    label: String(localized: "cluster.row.enable_distributed_inference",
                                  defaultValue: "Enable Distributed Inference",
                                  comment: "Row label for toggling Distributed Inference on Cluster screen"),
                    sublabel: String(localized: "cluster.row.enable_distributed_inference.sub",
                                     defaultValue: "Share prompt prefill and model layers across paired Apple Silicon Macs.",
                                     comment: "Sublabel for the Distributed Inference toggle")
                ) {
                    RowSwitch(isOn: Binding(
                        get: { vm.distributedInferenceEnabled },
                        set: { next in
                            Task { await vm.setDistributedInferenceEnabled(next, client: services.client) }
                        }
                    ))
                }

                FreeRow(isLast: !vm.showingPairForm) {
                    HStack(alignment: .center, spacing: 12) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                Text(String(localized: "cluster.row.runtime_status",
                                            defaultValue: "Runtime Status",
                                            comment: "Row label for cluster runtime status"))
                                    .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                    .foregroundStyle(theme.text)
                                StatusPill(status: runtimeStatusPill)
                            }
                            Text(vm.runtimeSummaryText)
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 8)
                        Button(String(localized: "cluster.button.pair_peer",
                                      defaultValue: "Pair Peer Mac",
                                      comment: "Button to reveal the peer Mac probe form")) {
                            vm.showingPairForm.toggle()
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .disabled(!vm.distributedInferenceActive)
                    }
                }

                if vm.showingPairForm {
                    FreeRow(isLast: true) {
                        VStack(alignment: .leading, spacing: 10) {
                            Text(String(localized: "cluster.pair.hint",
                                        defaultValue: "Probe a trusted SSH peer in known_hosts. SSH keys and credentials are never stored by \(DistributionConfig.productName()).",
                                        comment: "Security hint above peer probe inputs"))
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                            HStack(spacing: 8) {
                                TextInput(
                                    text: $vm.probeHostText,
                                    placeholder: String(localized: "cluster.pair.placeholder_ssh",
                                                        defaultValue: "user@macbook.local",
                                                        comment: "Placeholder for the SSH peer username and host"),
                                    mono: true,
                                    width: .controlWide
                                )
                                TextInput(
                                    text: $vm.probeRouteToText,
                                    placeholder: String(localized: "cluster.pair.placeholder_route",
                                                        defaultValue: "Return route IP (optional)",
                                                        comment: "Placeholder for the optional return route IP when probing a peer"),
                                    mono: true,
                                    width: .controlMedium
                                )
                                Spacer(minLength: 4)
                                Button(vm.isProbing
                                       ? String(localized: "cluster.pair.probing", defaultValue: "Probing…", comment: "Button label while probing peer Mac")
                                       : String(localized: "cluster.pair.probe", defaultValue: "Probe Peer", comment: "Button label to probe peer Mac")) {
                                    Task { await vm.probePeer(client: services.client) }
                                }
                                .buttonStyle(.omlx(.primary, size: .small))
                                .disabled(vm.isProbing || vm.probeHostText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                                Button(String(localized: "common.cancel", defaultValue: "Cancel", comment: "Cancel button label")) {
                                    vm.showingPairForm = false
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                            }
                        }
                    }
                }
            }
        }
    }

    private var runtimeStatusPill: StatusPill.Status {
        if vm.needsRestart {
            return .custom(
                color: theme.amberDot,
                label: String(localized: "cluster.status.restart_required",
                              defaultValue: "Restart Required",
                              comment: "Runtime status pill label when the server needs a restart"),
                fillBg: true
            )
        }
        if vm.distributedInferenceActive {
            return .custom(
                color: theme.greenDot,
                label: String(localized: "cluster.status.active",
                              defaultValue: "Active",
                              comment: "Status pill label when distributed inference is active"),
                fillBg: true
            )
        }
        return .stopped
    }

    // MARK: - Paired Macs

    private var pairedMacsSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(String(localized: "cluster.section.paired_macs",
                                 defaultValue: "Paired Macs",
                                 comment: "Section heading for paired Macs and memory budgets")) {
                if vm.distributedInferenceActive {
                    Button(String(localized: "cluster.button.refresh_budgets",
                                  defaultValue: "Refresh Budgets",
                                  comment: "Button to re-measure node memory budgets")) {
                        Task { await vm.refreshBudgets(client: services.client) }
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                }
            }

            ListGroup {
                if vm.members.isEmpty {
                    FreeRow(isLast: true) {
                        HintLine(text: String(localized: "cluster.paired.empty",
                                              defaultValue: "No cluster nodes detected yet.",
                                              comment: "Empty state when no cluster nodes are listed"))
                    }
                } else {
                    ForEach(Array(vm.members.enumerated()), id: \.element.id) { index, member in
                        let isLast = index == vm.members.count - 1
                        Row(
                            label: member.isLocal
                                ? String(localized: "cluster.member.this_mac",
                                         defaultValue: "\(member.displayName) (This Mac)",
                                         comment: "Row label for the local Mac in the paired Macs list")
                                : member.displayName,
                            sublabel: memberSublabel(member),
                            isLast: isLast
                        ) {
                            HStack(spacing: 8) {
                                if !vm.nodeRoles.isEmpty {
                                    Popup(
                                        selection: Binding(
                                            get: { member.role },
                                            set: { newRole in
                                                Task<Void, Never> { await vm.setRole(newRole, forNodeId: member.nodeId, client: services.client) }
                                            }
                                        ),
                                        width: .controlMedium,
                                        options: vm.nodeRoles.map {
                                            (
                                                $0.key,
                                                String(localized: "cluster.member.role",
                                                       defaultValue: "Role: \($0.label)",
                                                       comment: "Popup option label for assigning a role to a paired Mac")
                                            )
                                        }
                                    )
                                    .disabled(!vm.distributedInferenceActive)
                                }
                                if !member.isLocal {
                                    Button(String(localized: "cluster.button.forget",
                                                  defaultValue: "Forget",
                                                  comment: "Button to forget/unpair a peer Mac")) {
                                        pendingForgetMember = member
                                    }
                                    .buttonStyle(.omlx(.normal, size: .small))
                                    .disabled(!vm.distributedInferenceActive)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func memberSublabel(_ member: ClusterScreenVM.ClusterMember) -> String {
        var parts: [String] = []
        if !member.isLocal {
            parts.append(member.ssh)
        }
        parts.append(vm.roleLabel(for: member.role))
        if member.capacityBytes > 0 {
            let capacity = ByteFormat.binary(member.capacityBytes, units: .gb ... .gb, precision: .compactGB, zeroPolicy: .nonPositive("—"))
            parts.append(String(localized: "cluster.member.unified_memory",
                                defaultValue: "\(capacity) unified memory",
                                comment: "Sublabel fragment showing a Mac's unified memory capacity"))
        }
        if member.usableBytes > 0 {
            let usable = ByteFormat.binary(member.usableBytes, units: .gb ... .gb, precision: .compactGB, zeroPolicy: .nonPositive("—"))
            parts.append(String(localized: "cluster.member.budget",
                                defaultValue: "Budget \(usable)",
                                comment: "Sublabel fragment showing a Mac's usable memory budget"))
        }
        return parts.joined(separator: " · ")
    }

    // MARK: - Distributed Deployments

    private var deploymentsSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(String(localized: "cluster.section.deployments",
                                 defaultValue: "Distributed Deployments",
                                 comment: "Section heading for distributed model deployments"))
            ListGroup {
                FreeRow(isLast: false) {
                    HStack(spacing: 8) {
                        Button(String(localized: "cluster.button.autoconfigure",
                                      defaultValue: "Auto-Configure Deployment",
                                      comment: "Primary button to open or run deployment auto-configuration")) {
                            vm.showingAutoconfigure.toggle()
                        }
                        .buttonStyle(.omlx(.primary, size: .small))
                        .disabled(!vm.distributedInferenceActive)

                        Button(String(localized: "cluster.button.refresh",
                                      defaultValue: "Refresh",
                                      comment: "Button to refresh cluster deployments and runtime state")) {
                            Task { await vm.refreshClusterState(client: services.client) }
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .disabled(!vm.distributedInferenceActive || vm.isLoading)

                        Spacer(minLength: 0)
                    }
                }

                if vm.showingAutoconfigure {
                    autoconfigureBuilderRow
                }

                if vm.deployments.isEmpty {
                    FreeRow(isLast: true) {
                        HintLine(text: String(localized: "cluster.deployments.empty",
                                              defaultValue: "No distributed deployments configured yet.",
                                              comment: "Hint when no distributed deployments exist"))
                    }
                } else {
                    ForEach(Array(vm.deployments.enumerated()), id: \.element.id) { index, dep in
                        let isLast = index == vm.deployments.count - 1 && vm.replanDeploymentId != dep.deploymentId
                        deploymentRow(dep, isLast: isLast)
                        if vm.replanDeploymentId == dep.deploymentId, let preview = vm.replanPreview {
                            replanPreviewRow(preview, isLast: index == vm.deployments.count - 1)
                        }
                    }
                }
            }
        }
    }

    private var autoconfigureBuilderRow: some View {
        FreeRow(isLast: false) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    if vm.isLoadingCatalogue && vm.inventoryModels.isEmpty {
                        HStack(spacing: 6) {
                            ProgressView()
                                .controlSize(.small)
                            Text(String(localized: "cluster.autoconfigure.loading_models",
                                        defaultValue: "Scanning cluster models…",
                                        comment: "Hint while cluster model inventory and catalogue are loading"))
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                        }
                    } else if vm.inventoryModels.isEmpty {
                        Text(String(localized: "cluster.autoconfigure.no_models",
                                    defaultValue: "No cluster models discovered yet. Refresh or download a model first.",
                                    comment: "Hint when no models are available for cluster auto-configuration"))
                            .font(.omlxText(11.5))
                            .foregroundStyle(theme.textSecondary)
                    } else {
                        Popup(
                            selection: $vm.selectedModelPath,
                            width: .controlWide,
                            options: vm.inventoryModels.map { model in
                                let fit = vm.catalogueFit(for: model.resolvedPath)
                                let suffix = fit.map {
                                    $0.fits
                                        ? " · " + String(localized: "cluster.model.fits",
                                                         defaultValue: "Fits",
                                                         comment: "Model fit suffix indicating the model fits in cluster memory")
                                        : " · " + String(localized: "cluster.model.too_large",
                                                         defaultValue: "Too large",
                                                         comment: "Model fit suffix indicating the model is too large for cluster memory")
                                } ?? ""
                                return (model.resolvedPath, "\(model.resolvedName)\(suffix)")
                            }
                        )
                    }

                    Popup(
                        selection: $vm.strategy,
                        width: .controlCompact,
                        options: [
                            ("auto", String(localized: "cluster.strategy.auto", defaultValue: "Auto", comment: "Cluster placement strategy option: automatic")),
                            ("pipeline", String(localized: "cluster.strategy.pipeline", defaultValue: "Pipeline", comment: "Cluster placement strategy option: pipeline parallelism")),
                            ("tensor", String(localized: "cluster.strategy.tensor", defaultValue: "Tensor", comment: "Cluster placement strategy option: tensor parallelism")),
                        ]
                    )

                    Popup(
                        selection: $vm.executionProfile,
                        width: .controlCompact,
                        options: [
                            ("balanced", String(localized: "cluster.profile.balanced", defaultValue: "Balanced", comment: "Cluster execution profile option: balanced")),
                            ("interactive", String(localized: "cluster.profile.interactive", defaultValue: "Interactive", comment: "Cluster execution profile option: interactive")),
                            ("throughput", String(localized: "cluster.profile.throughput", defaultValue: "Throughput", comment: "Cluster execution profile option: throughput")),
                        ]
                    )

                    Spacer(minLength: 4)

                    Button(vm.isAutoconfiguring
                           ? String(localized: "cluster.autoconfigure.previewing", defaultValue: "Planning…", comment: "Button label while computing autoconfigure plan")
                           : String(localized: "cluster.autoconfigure.preview", defaultValue: "Preview Plan", comment: "Button label to preview an autoconfigured placement plan")) {
                        Task { await vm.runAutoconfigure(client: services.client) }
                    }
                    .buttonStyle(.omlx(.primary, size: .small))
                    .disabled(vm.isAutoconfiguring || vm.selectedModelPath.isEmpty)
                }

                if let fit = vm.catalogueFit(for: vm.selectedModelPath), let summary = fit.summary {
                    HintLine(text: summary)
                }

                if let result = vm.autoconfigureResult {
                    autoconfigurePreviewCard(result)
                }
            }
        }
    }

    private func autoconfigurePreviewCard(_ result: ClusterAutoconfigureResponse) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text(String(localized: "cluster.preview.title",
                            defaultValue: "Placement Preview",
                            comment: "Heading for the autoconfigure placement preview card"))
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    .foregroundStyle(theme.text)
                StatusPill(status: .custom(
                    color: (result.readyToActivate ?? false) ? theme.greenDot : theme.amberDot,
                    label: result.backend.uppercased(),
                    fillBg: true
                ))
                Spacer()
                if let link = result.link, !link.isEmpty {
                    Text(link)
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                }
            }

            if let summary = result.summary, !summary.isEmpty {
                Text(summary)
                    .font(.omlxText(11.5))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let assignments = result.plan?.assignments, !assignments.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(assignments) { assign in
                        HStack(spacing: 8) {
                            Text(String(localized: "cluster.preview.rank",
                                                defaultValue: "Rank \(assign.rank) · \(assign.nodeId)",
                                                comment: "Placement preview row with rank and node ID"))
                                .font(.omlxMono(11.5))
                                .foregroundStyle(theme.text)
                            if let layers = assign.layerCount {
                                Text(String(localized: "cluster.preview.layers",
                                                    defaultValue: "\(layers) layers",
                                                    comment: "Placement preview row showing the number of layers on a node"))
                                    .font(.omlxText(11.5))
                                    .foregroundStyle(theme.textSecondary)
                            }
                            if let weight = assign.plannedWeightBytes {
                                let formattedWeight = ByteFormat.binary(weight, units: .gb ... .gb, precision: .compactGB, zeroPolicy: .nonPositive("—"))
                                Text("· \(formattedWeight)")
                                    .font(.omlxMono(11.5))
                                    .foregroundStyle(theme.textSecondary)
                            }
                            Spacer()
                        }
                    }
                }
            }

            if let issues = result.preflightIssues, !issues.isEmpty {
                ForEach(issues) { issue in
                    Text(issue.message ?? issue.detail ?? String(localized: "cluster.preview.preflight_failed",
                                                                     defaultValue: "Preflight check failed",
                                                                     comment: "Fallback message for a preflight issue without details"))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.warningText)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            if let job = vm.stageJob {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(String(localized: "cluster.stage.status",
                                      defaultValue: "Staging weights: \(job.status)",
                                      comment: "Progress label showing the weight staging job status"))
                            .font(.omlxText(11.5, weight: .medium))
                            .foregroundStyle(theme.text)
                        Spacer()
                        Text("\(Int(job.overallFraction * 100))%")
                            .font(.omlxMono(11.5))
                            .foregroundStyle(theme.textSecondary)
                    }
                    ProgressBar(progress: job.overallFraction)
                    ForEach(job.sortedNodes) { node in
                        HStack(spacing: 8) {
                            Text(node.nodeId)
                                .font(.omlxMono(11))
                                .foregroundStyle(theme.textSecondary)
                            ProgressBar(progress: node.fractionCompleted)
                            Text("\(node.filesCompleted)/\(node.filesTotal)")
                                .font(.omlxMono(11))
                                .foregroundStyle(theme.textTertiary)
                        }
                    }
                }
            }

            HStack(spacing: 8) {
                if result.staging?.ready == false || result.readyToStage == true {
                    Button(vm.isStaging
                           ? String(localized: "cluster.stage.staging", defaultValue: "Staging…", comment: "Button label while staging weights")
                           : String(localized: "cluster.stage.start", defaultValue: "Stage Weights", comment: "Button label to stage model weights onto peers")) {
                        Task { await vm.startStaging(client: services.client) }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(vm.isStaging || result.activation == nil)
                }

                Button(vm.isActivating
                       ? String(localized: "cluster.activate.activating", defaultValue: "Activating…", comment: "Button label while activating deployment")
                       : String(localized: "cluster.activate.approve", defaultValue: "Approve & Activate", comment: "Button label to approve and activate the previewed placement")) {
                    Task { await vm.activatePreviewedPlan(client: services.client) }
                }
                .buttonStyle(.omlx(.primary, size: .small))
                .disabled(!vm.canActivatePreview(result))

                if let blockerNote = vm.activationBlockerNote(for: result) {
                    Text(blockerNote)
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Spacer()
            }
        }
        .padding(10)
        .background(theme.controlBg.opacity(0.45))
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private func deploymentRow(_ dep: ClusterDeploymentDTO, isLast: Bool) -> some View {
        let loaded = vm.isDeploymentLoaded(dep.deploymentId)
        let loading = vm.isDeploymentLoading(dep.deploymentId)
        let busy = vm.busyDeploymentIDs.contains(dep.deploymentId)

        return Row(
            label: dep.displayName,
            sublabel: deploymentSublabel(dep, loaded: loaded, loading: loading),
            isLast: isLast
        ) {
            HStack(spacing: 6) {
                if loading {
                    StatusPill(status: .starting)
                } else if loaded {
                    StatusPill(status: .custom(
                        color: theme.greenDot,
                        label: String(localized: "cluster.status.active",
                                      defaultValue: "Active",
                                      comment: "Status pill label when distributed inference is active"),
                        fillBg: true
                    ))
                } else {
                    StatusPill(status: .stopped)
                }

                if !loaded && !loading {
                    Button(String(localized: "cluster.button.load", defaultValue: "Load", comment: "Button to load a configured cluster deployment")) {
                        Task { await vm.loadDeployment(id: dep.deploymentId, client: services.client) }
                    }
                    .buttonStyle(.omlx(.primary, size: .small))
                    .disabled(busy)
                }

                Button(String(localized: "cluster.button.replan", defaultValue: "Replan", comment: "Button to preview replanning a cluster deployment")) {
                    Task { await vm.previewReplan(id: dep.deploymentId, client: services.client) }
                }
                .buttonStyle(.omlx(.normal, size: .small))
                .disabled(busy)

                if loaded {
                    Button(String(localized: "cluster.button.unload", defaultValue: "Unload", comment: "Button to unload a running cluster deployment")) {
                        Task { await vm.unloadDeployment(id: dep.deploymentId, client: services.client) }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(busy)
                } else {
                    Button(String(localized: "cluster.button.remove", defaultValue: "Remove", comment: "Button to deactivate and remove a cluster deployment")) {
                        pendingRemoveDeployment = dep
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(busy)
                }
            }
        }
    }

    private func replanPreviewRow(_ preview: ClusterReplanResponse, isLast: Bool) -> some View {
        FreeRow(isLast: isLast) {
            VStack(alignment: .leading, spacing: 8) {
                Text(String(localized: "cluster.replan.preview_title",
                            defaultValue: "Replan Preview",
                            comment: "Heading for inline replan diff preview"))
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    .foregroundStyle(theme.text)
                if let ranks = preview.changes?.ranks, !ranks.isEmpty {
                    ForEach(ranks) { rank in
                        if let summary = rank.summary {
                            Text(summary)
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                } else {
                    Text(String(localized: "cluster.replan.no_changes",
                                defaultValue: "Recomputed placement matches the current layer split.",
                                comment: "Message when replan preview produces no layer changes"))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                }
                HStack(spacing: 8) {
                    Button(vm.isReplanning
                           ? String(localized: "cluster.replan.applying", defaultValue: "Applying…", comment: "Button label while applying replan")
                           : String(localized: "cluster.replan.apply", defaultValue: "Apply Replan", comment: "Button label to apply approved replan")) {
                        Task { await vm.applyReplan(client: services.client) }
                    }
                    .buttonStyle(.omlx(.primary, size: .small))
                    .disabled(vm.isReplanning || (preview.plan?.placementSignature ?? "").isEmpty)

                    Button(String(localized: "common.cancel", defaultValue: "Cancel", comment: "Cancel button label")) {
                        vm.cancelReplan()
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(vm.isReplanning)
                }
            }
        }
    }

    private func deploymentSublabel(_ dep: ClusterDeploymentDTO, loaded: Bool, loading: Bool) -> String {
        let mode = (dep.tensorParallelSize ?? 1) > 1
            ? String(localized: "cluster.deployment.mode_tensor_split",
                     defaultValue: "Tensor split",
                     comment: "Deployment sublabel indicating tensor parallelism")
            : String(localized: "cluster.deployment.mode_pipeline_split",
                     defaultValue: "Pipeline split",
                     comment: "Deployment sublabel indicating pipeline parallelism")
        let splitParts = (dep.assignments ?? []).compactMap { assign -> String? in
            guard let layers = assign.layerCount else { return nil }
            return String(localized: "cluster.deployment.layers_on",
                          defaultValue: "\(layers) layers on \(assign.nodeId)",
                          comment: "Deployment sublabel fragment showing layers placed on a node")
        }
        var parts = [mode]
        if !splitParts.isEmpty {
            parts.append(splitParts.joined(separator: ", "))
        }
        parts.append(dep.backend.uppercased())
        if loading {
            parts.append(String(localized: "cluster.deployment.loading",
                                defaultValue: "Loading",
                                comment: "Deployment sublabel shown while a deployment is loading"))
        } else if loaded {
            parts.append(String(localized: "cluster.status.active",
                                defaultValue: "Active",
                                comment: "Status pill label when distributed inference is active"))
        }
        return parts.joined(separator: " · ")
    }
}
