import Foundation
import SwiftUI

@MainActor
@Observable
final class ClusterScreenVM {
    struct ClusterMember: Identifiable, Equatable, Sendable {
        let nodeId: String
        var displayName: String
        var ssh: String
        var isLocal: Bool
        var chipName: String?
        var capacityBytes: Int64
        var reserveBytes: Int64
        var usableBytes: Int64
        var role: String
        var ips: [String]
        var pythonExecutable: String?
        var rdmaEnabled: Bool

        var id: String { nodeId }
    }

    // MARK: - Distributed Inference Settings

    var distributedInferenceEnabled: Bool = false
    private(set) var distributedInferenceActive: Bool = false
    var needsRestart: Bool { distributedInferenceEnabled != distributedInferenceActive }

    // MARK: - Cluster Topology & Nodes

    private(set) var members: [ClusterMember] = []
    private(set) var nodeRoles: [ClusterNodeRoleDTO] = []
    private(set) var defaultRole: String = "headless"

    // MARK: - Peer Probing

    var showingPairForm: Bool = false
    var probeHostText: String = ""
    var probeRouteToText: String = ""
    private(set) var isProbing: Bool = false

    // MARK: - Models & Autoconfigure

    var showingAutoconfigure: Bool = false
    private(set) var needsCatalogueRefresh: Bool = true
    private(set) var isLoadingCatalogue: Bool = false
    private(set) var inventoryModels: [ClusterModelEntryDTO] = []
    private(set) var catalogueModels: [ClusterCatalogueModelDTO] = []
    var selectedModelPath: String = ""
    var executionProfile: String = "balanced" {
        didSet {
            if executionProfile != oldValue {
                needsCatalogueRefresh = true
            }
        }
    }
    var strategy: String = "auto"
    var targetContextText: String = "8192"

    private(set) var isAutoconfiguring: Bool = false
    private(set) var autoconfigureResult: ClusterAutoconfigureResponse?

    // MARK: - Weight Staging

    private(set) var isStaging: Bool = false
    private(set) var stageJob: ClusterStageJobDTO?
    @ObservationIgnored
    private var stagePollTask: Task<Void, Never>?

    // MARK: - Deployments & Runtime

    private(set) var deployments: [ClusterDeploymentDTO] = []
    private(set) var runtimeJobs: [ClusterRuntimeJobDTO] = []
    private(set) var runtimeLaunchers: [ClusterRuntimeLauncherDTO] = []
    private(set) var busyDeploymentIDs: Set<String> = []
    private(set) var isActivating: Bool = false
    private(set) var isRestarting: Bool = false
    private(set) var isLoading: Bool = false

    // MARK: - Replan

    private(set) var replanPreview: ClusterReplanResponse?
    private(set) var replanDeploymentId: String?
    private(set) var isReplanning: Bool = false

    // MARK: - Feedback

    var lastError: String?
    var statusNotice: String?

    // MARK: - Derived Summaries

    var connectedMacCount: Int { max(1, members.count) }

    var runtimeSummaryText: String {
        if !distributedInferenceActive {
            if needsRestart {
                return String(localized: "cluster.runtime.restart_needed",
                              defaultValue: "Restart server to activate Distributed Inference.",
                              comment: "Runtime status sublabel when distributed inference requires a restart")
            }
            return String(localized: "cluster.runtime.disabled_sub",
                          defaultValue: "Enable Distributed Inference to connect paired Apple Silicon Macs.",
                          comment: "Runtime status sublabel when distributed inference is disabled")
        }
        let rdma = members.contains(where: { !$0.isLocal && $0.rdmaEnabled })
        let transport = rdma ? "Thunderbolt RDMA" : "local network"
        if connectedMacCount == 1 {
            return String(localized: "cluster.runtime.single_mac",
                          defaultValue: "1 Mac ready · Pair a peer Mac to span layers across machines.",
                          comment: "Runtime status sublabel when only this Mac is configured")
        }
        return "\(connectedMacCount) Macs connected over \(transport)"
    }

    func isDeploymentLoaded(_ deploymentId: String) -> Bool {
        if runtimeLaunchers.contains(where: { $0.deploymentId == deploymentId && $0.phase != "stopped" }) {
            return true
        }
        return runtimeJobs.contains(where: {
            $0.deploymentId == deploymentId && ($0.ownership == "loaded" || $0.live == true)
        })
    }

    func isDeploymentLoading(_ deploymentId: String) -> Bool {
        if runtimeLaunchers.contains(where: { $0.deploymentId == deploymentId && $0.phase == "loading" }) {
            return true
        }
        return runtimeJobs.contains(where: { $0.deploymentId == deploymentId && $0.ownership == "loading" })
    }

    func roleLabel(for key: String) -> String {
        nodeRoles.first(where: { $0.key == key })?.label ?? key.capitalized
    }

    func catalogueFit(for modelPath: String) -> ClusterCatalogueModelDTO? {
        catalogueModels.first(where: { $0.modelPath == modelPath })
    }

    func canActivatePreview(_ result: ClusterAutoconfigureResponse) -> Bool {
        guard !isActivating,
              !isStaging,
              result.activation != nil,
              result.readyToActivate == true,
              (result.preflightIssues ?? []).isEmpty else {
            return false
        }
        return true
    }

    func activationBlockerNote(for result: ClusterAutoconfigureResponse) -> String? {
        guard !isActivating, !canActivatePreview(result) else { return nil }
        if isStaging {
            return String(localized: "cluster.activate.blocked_staging_in_progress",
                          defaultValue: "Wait for weight staging to finish before activating",
                          comment: "Inline note next to disabled Approve & Activate button while weight staging is running")
        }
        if !(result.preflightIssues ?? []).isEmpty {
            return String(localized: "cluster.activate.blocked_preflight",
                          defaultValue: "Resolve preflight issues to activate",
                          comment: "Inline note next to disabled Approve & Activate button when preflight checks fail")
        }
        if result.staging?.ready == false {
            return String(localized: "cluster.activate.blocked_staging_required",
                          defaultValue: "Complete weight staging to activate",
                          comment: "Inline note next to disabled Approve & Activate button when weights must be staged first")
        }
        if result.fabricReady == false, let blocker = result.fabricBlocker, !blocker.isEmpty {
            return blocker
        }
        return String(localized: "cluster.activate.blocked_not_ready",
                      defaultValue: "Placement is not ready to activate",
                      comment: "Fallback inline note next to disabled Approve & Activate button")
    }

    // MARK: - Lifecycle

    func load(client: OMLXClient) async {
        isLoading = true
        defer { isLoading = false }

        do {
            let settings = try await client.getGlobalSettings()
            distributedInferenceEnabled = settings.server.distributedInferenceEnabled ?? false
            distributedInferenceActive = settings.server.distributedInferenceActive ?? false
            ensureLocalMember(totalMemoryBytes: settings.system?.totalMemoryBytes ?? 0)
            lastError = nil
        } catch {
            lastError = error.omlxDescription
            return
        }

        guard distributedInferenceActive else { return }

        needsCatalogueRefresh = true
        await refreshClusterState(client: client)
    }

    func refreshClusterState(client: OMLXClient) async {
        do {
            async let rolesTask = client.clusterNodeRoles()
            async let deploymentsTask = client.clusterListDeployments()
            async let runtimeTask = client.clusterRuntime()

            let (rolesResp, deploymentsResp, runtimeResp) = try await (rolesTask, deploymentsTask, runtimeTask)
            nodeRoles = rolesResp.roles
            defaultRole = rolesResp.default
            deployments = deploymentsResp.deployments
            runtimeJobs = runtimeResp.jobs
            runtimeLaunchers = runtimeResp.launchers ?? []

            mergeHostsFromDeployments(deploymentsResp.deployments)
            lastError = nil
        } catch {
            lastError = error.omlxDescription
            return
        }

        needsCatalogueRefresh = true
        await refreshBudgetsAndCatalogueIfNeeded(client: client, includeCatalogue: showingAutoconfigure)
    }

    /// Lightweight refresh used after deployment lifecycle actions: fetches only
    /// local `/deployments` and `/runtime` state concurrently without triggering
    /// remote SSH-backed budget, model inventory, or catalogue scans.
    func refreshRuntimeAndDeployments(client: OMLXClient) async {
        do {
            async let deploymentsTask = client.clusterListDeployments()
            async let runtimeTask = client.clusterRuntime()

            let (deploymentsResp, runtimeResp) = try await (deploymentsTask, runtimeTask)
            deployments = deploymentsResp.deployments
            runtimeJobs = runtimeResp.jobs
            runtimeLaunchers = runtimeResp.launchers ?? []

            mergeHostsFromDeployments(deploymentsResp.deployments)
            lastError = nil
        } catch {
            lastError = error.omlxDescription
        }
    }

    /// Lightweight runtime poll invoked from `.task` while `ClusterScreen` is visible.
    func pollRuntime(client: OMLXClient) async {
        while !Task.isCancelled {
            try? await Task.sleep(for: .seconds(4))
            if Task.isCancelled { return }
            if distributedInferenceActive {
                if let resp = try? await client.clusterRuntime() {
                    runtimeJobs = resp.jobs
                    runtimeLaunchers = resp.launchers ?? []
                }
            }
        }
    }

    // MARK: - Settings Toggle & Server Restart

    func setDistributedInferenceEnabled(_ enabled: Bool, client: OMLXClient) async {
        let previous = distributedInferenceEnabled
        distributedInferenceEnabled = enabled
        do {
            _ = try await client.updateGlobalSettings(
                GlobalSettingsPatch(distributedInferenceEnabled: enabled)
            )
            lastError = nil
        } catch {
            distributedInferenceEnabled = previous
            lastError = error.omlxDescription
        }
    }

    func restartServer(services: AppServices) async {
        isRestarting = true
        defer { isRestarting = false }
        lastError = nil
        do {
            try await services.restartServer()
        } catch {
            lastError = error.omlxDescription
            return
        }
        await reloadAfterRestart(client: services.client)
    }

    func reloadAfterRestart(
        client: OMLXClient,
        maxAttempts: Int = 10,
        retryDelay: Duration = .seconds(1)
    ) async {
        let attempts = max(1, maxAttempts)
        for _ in 0..<attempts {
            try? await Task.sleep(for: retryDelay)
            if Task.isCancelled { return }
            await load(client: client)
            if lastError == nil {
                return
            }
        }
    }

    // MARK: - Peer Probing, Roles & Budgets

    func probePeer(client: OMLXClient) async {
        let ssh = probeHostText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !ssh.isEmpty else {
            lastError = String(localized: "cluster.error.ssh_required",
                               defaultValue: "Enter an SSH target (for example user@macbook.local) to probe.",
                               comment: "Error when probing a peer with an empty SSH target")
            return
        }
        let routeTo = probeRouteToText.trimmingCharacters(in: .whitespacesAndNewlines)
        isProbing = true
        defer { isProbing = false }

        do {
            let probe = try await client.clusterPeerProbe(
                ClusterPeerProbeRequest(ssh: ssh, routeTo: routeTo.isEmpty ? nil : routeTo)
            )
            let hostname = probe.node?.hostname?.trimmingCharacters(in: .whitespacesAndNewlines)
            let nodeId = (hostname?.isEmpty == false ? hostname! : ssh)
            let capacity = probe.node?.admissionCeilingBytes
                ?? probe.node?.recommendedWorkingSetBytes
                ?? probe.node?.physicalMemoryBytes
                ?? 0
            let rdmaAddrs = probe.transport?.rdma?.addresses?.values.map { $0 } ?? []
            let ips = rdmaAddrs.isEmpty ? [ssh] : Array(Set(rdmaAddrs)).sorted()
            let member = ClusterMember(
                nodeId: nodeId,
                displayName: hostname ?? ssh,
                ssh: ssh,
                isLocal: false,
                chipName: probe.node?.chipName,
                capacityBytes: capacity,
                reserveBytes: 0,
                usableBytes: capacity,
                role: defaultRole,
                ips: ips,
                pythonExecutable: probe.runtime?.pythonExecutable,
                rdmaEnabled: probe.transport?.rdma?.enabled ?? false
            )
            if let idx = members.firstIndex(where: { $0.nodeId == nodeId || $0.ssh == ssh }) {
                members[idx] = member
            } else {
                members.append(member)
            }
            showingPairForm = false
            probeHostText = ""
            probeRouteToText = ""
            lastError = nil
            statusNotice = String(localized: "cluster.notice.peer_probed",
                                  defaultValue: "Connected to \(member.displayName).",
                                  comment: "Status message after probing a peer Mac")
            needsCatalogueRefresh = true
            await refreshBudgetsAndCatalogueIfNeeded(client: client, includeCatalogue: showingAutoconfigure)
        } catch {
            lastError = error.omlxDescription
        }
    }

    func setRole(_ role: String, forNodeId nodeId: String, client: OMLXClient) async {
        guard let idx = members.firstIndex(where: { $0.nodeId == nodeId }) else { return }
        guard members[idx].role != role else { return }
        members[idx].role = role
        autoconfigureResult = nil
        needsCatalogueRefresh = true
        await refreshBudgetsAndCatalogueIfNeeded(client: client, includeCatalogue: showingAutoconfigure)
    }

    func refreshBudgets(client: OMLXClient) async {
        guard !members.isEmpty else { return }
        let hosts = members.map {
            ClusterNodeBudgetHostRequest(
                nodeId: $0.nodeId,
                ssh: $0.ssh,
                pythonExecutable: $0.pythonExecutable
            )
        }
        let roles = Dictionary(uniqueKeysWithValues: members.map { ($0.nodeId, $0.role) })
        do {
            let resp = try await client.clusterNodeBudgets(
                ClusterNodeBudgetRequest(hosts: hosts, roles: roles)
            )
            for item in resp.nodes {
                if let idx = members.firstIndex(where: { $0.nodeId == item.nodeId }) {
                    members[idx].capacityBytes = item.capacityBytes
                    members[idx].reserveBytes = item.reserveBytes
                    members[idx].usableBytes = item.usableBytes
                    members[idx].role = item.role
                }
            }
            lastError = nil
        } catch {
            lastError = error.omlxDescription
        }
    }

    func forgetMember(nodeId: String, client: OMLXClient) async {
        do {
            _ = try await client.clusterForget(nodeId: nodeId)
            stagePollTask?.cancel()
            stagePollTask = nil
            isStaging = false
            stageJob = nil
            members.removeAll { $0.nodeId == nodeId && !$0.isLocal }
            autoconfigureResult = nil
            replanPreview = nil
            needsCatalogueRefresh = true
            lastError = nil
            await refreshClusterState(client: client)
        } catch {
            lastError = error.omlxDescription
        }
    }

    // MARK: - Models, Catalogue & Autoconfigure

    /// Coordinates `/node-budgets`, `/models`, and `/catalogue`.
    /// When `includeCatalogue` is false, only node budgets are refreshed and
    /// `needsCatalogueRefresh` remains true for deferred loading when Auto-Configure opens.
    /// When `includeCatalogue` is true, `/node-budgets` and `/models` run concurrently
    /// via `async let`, and `/catalogue` runs once both complete with refreshed budgets.
    func refreshBudgetsAndCatalogueIfNeeded(client: OMLXClient, includeCatalogue: Bool) async {
        guard !members.isEmpty else { return }
        guard includeCatalogue else {
            needsCatalogueRefresh = true
            await refreshBudgets(client: client)
            return
        }

        isLoadingCatalogue = true
        defer { isLoadingCatalogue = false }

        let hosts = makeInventoryHostRequests()
        async let budgetsTask: Void = refreshBudgets(client: client)
        async let inventoryTask = client.clusterModels(ClusterModelInventoryRequest(hosts: hosts))

        await budgetsTask
        let budgetError = lastError
        do {
            let inv = try await inventoryTask
            applyInventoryModels(inv.models)
            try await fetchCatalogue(for: inv.models, client: client)
            needsCatalogueRefresh = (budgetError != nil)
            lastError = budgetError
        } catch {
            lastError = error.omlxDescription
        }
    }

    /// Triggers deferred model inventory and catalogue loading when Auto-Configure
    /// is open and catalogue data is stale or not yet populated.
    func loadCatalogueIfNeeded(client: OMLXClient) async {
        guard showingAutoconfigure else { return }
        guard !isLoadingCatalogue else { return }
        guard needsCatalogueRefresh || inventoryModels.isEmpty else { return }
        await refreshModelsAndCatalogue(client: client)
    }

    func refreshModelsAndCatalogue(client: OMLXClient) async {
        guard !members.isEmpty else { return }
        isLoadingCatalogue = true
        defer { isLoadingCatalogue = false }

        let hosts = makeInventoryHostRequests()
        do {
            let inv = try await client.clusterModels(ClusterModelInventoryRequest(hosts: hosts))
            applyInventoryModels(inv.models)
            try await fetchCatalogue(for: inv.models, client: client)
            needsCatalogueRefresh = false
            lastError = nil
        } catch {
            lastError = error.omlxDescription
        }
    }

    private func makeInventoryHostRequests() -> [ClusterInventoryHostRequest] {
        members.map {
            ClusterInventoryHostRequest(
                nodeId: $0.nodeId,
                ssh: $0.ssh,
                pythonExecutable: $0.pythonExecutable
            )
        }
    }

    private func applyInventoryModels(_ models: [ClusterModelEntryDTO]) {
        inventoryModels = models
        if selectedModelPath.isEmpty || !models.contains(where: { $0.resolvedPath == selectedModelPath }) {
            selectedModelPath = models.first?.resolvedPath ?? ""
        }
    }

    private func fetchCatalogue(for models: [ClusterModelEntryDTO], client: OMLXClient) async throws {
        let planNodes = makePlanNodes()
        guard !models.isEmpty, !planNodes.isEmpty else {
            catalogueModels = []
            return
        }
        let candidates = models.map { m in
            ClusterCatalogueModelRequest(
                id: m.id,
                modelPath: m.resolvedPath,
                modelSource: m.modelSource ?? "127.0.0.1",
                modelSourcePython: m.modelSourcePython,
                sourceNodeId: m.sourceNodeId ?? "",
                modelContextLength: m.modelContextLength
            )
        }
        let cat = try await client.clusterCatalogue(
            ClusterCatalogueRequest(
                nodes: planNodes,
                models: candidates,
                executionProfile: executionProfile
            )
        )
        catalogueModels = cat.models
    }

    func runAutoconfigure(client: OMLXClient) async {
        guard !selectedModelPath.isEmpty else {
            lastError = String(localized: "cluster.error.model_required",
                               defaultValue: "Select a model before running Auto-Configure.",
                               comment: "Error when auto-configuring without a selected model")
            return
        }
        let planNodes = makePlanNodes()
        guard !planNodes.isEmpty else {
            lastError = String(localized: "cluster.error.nodes_required",
                               defaultValue: "At least one Mac with a measured memory budget is required.",
                               comment: "Error when auto-configuring without measured nodes")
            return
        }
        isAutoconfiguring = true
        defer { isAutoconfiguring = false }

        let model = inventoryModels.first(where: { $0.resolvedPath == selectedModelPath })
        let targetCtx = max(1024, Int(targetContextText.trimmingCharacters(in: .whitespaces)) ?? 8192)
        let req = ClusterAutoconfigureRequest(
            modelPath: selectedModelPath,
            modelSource: model?.modelSource,
            modelSourcePython: model?.modelSourcePython,
            nodes: planNodes,
            hosts: makeHostRequests(),
            executionProfile: executionProfile,
            strategy: strategy,
            targetContextTokens: targetCtx
        )
        do {
            autoconfigureResult = try await client.clusterAutoconfigure(req)
            stageJob = nil
            lastError = nil
        } catch {
            lastError = error.omlxDescription
        }
    }

    // MARK: - Weight Staging & Activation

    func startStaging(client: OMLXClient, pollInterval: Duration = .seconds(2)) async {
        guard let activation = autoconfigureResult?.activation else { return }
        stagePollTask?.cancel()
        stagePollTask = nil
        isStaging = true
        do {
            let job = try await client.clusterStartStage(ClusterStageRequest(activation: activation))
            stageJob = job
            lastError = nil
            if job.isTerminal {
                if job.status == "completed" {
                    await runAutoconfigure(client: client)
                } else if job.status == "failed", let err = job.error, !err.isEmpty {
                    lastError = err
                }
                isStaging = false
                return
            }
            let jobId = job.jobId
            stagePollTask = Task { [weak self] in
                await self?.pollStageLoop(client: client, jobId: jobId, pollInterval: pollInterval)
            }
        } catch {
            isStaging = false
            lastError = error.omlxDescription
        }
    }

    private func pollStageLoop(client: OMLXClient, jobId: String, pollInterval: Duration) async {
        defer {
            isStaging = false
            stagePollTask = nil
        }
        while !Task.isCancelled {
            try? await Task.sleep(for: pollInterval)
            if Task.isCancelled { return }
            do {
                let updated = try await client.clusterStageStatus(jobId: jobId)
                stageJob = updated
                if updated.isTerminal {
                    if updated.status == "completed" {
                        await runAutoconfigure(client: client)
                    } else if updated.status == "failed", let err = updated.error, !err.isEmpty {
                        lastError = err
                    }
                    return
                }
            } catch {
                lastError = error.omlxDescription
                return
            }
        }
    }

    func activatePreviewedPlan(client: OMLXClient) async {
        // Always pass the exact signed activation block from /autoconfigure so
        // `approved_placement` matches the server-verified placement signature.
        guard let activation = autoconfigureResult?.activation else { return }
        isActivating = true
        defer { isActivating = false }

        do {
            _ = try await client.clusterActivateDeployment(activation)
            autoconfigureResult = nil
            stageJob = nil
            showingAutoconfigure = false
            lastError = nil
            await refreshRuntimeAndDeployments(client: client)
        } catch {
            lastError = error.omlxDescription
        }
    }

    // MARK: - Deployment Lifecycle (Load, Unload, Replan, Deactivate)

    func loadDeployment(id: String, client: OMLXClient) async {
        busyDeploymentIDs.insert(id)
        defer { busyDeploymentIDs.remove(id) }
        do {
            _ = try await client.clusterLoadDeployment(id: id)
            lastError = nil
            await refreshRuntimeAndDeployments(client: client)
        } catch {
            lastError = error.omlxDescription
        }
    }

    func unloadDeployment(id: String, client: OMLXClient) async {
        busyDeploymentIDs.insert(id)
        defer { busyDeploymentIDs.remove(id) }
        do {
            _ = try await client.clusterUnloadDeployment(id: id)
            lastError = nil
            await refreshRuntimeAndDeployments(client: client)
        } catch {
            lastError = error.omlxDescription
        }
    }

    func deactivateDeployment(id: String, client: OMLXClient) async {
        busyDeploymentIDs.insert(id)
        defer { busyDeploymentIDs.remove(id) }
        do {
            _ = try await client.clusterDeactivateDeployment(id: id)
            if replanDeploymentId == id {
                replanDeploymentId = nil
                replanPreview = nil
            }
            lastError = nil
            await refreshRuntimeAndDeployments(client: client)
        } catch {
            lastError = error.omlxDescription
        }
    }

    func previewReplan(id: String, client: OMLXClient) async {
        busyDeploymentIDs.insert(id)
        isReplanning = true
        defer {
            busyDeploymentIDs.remove(id)
            isReplanning = false
        }
        do {
            let resp = try await client.clusterReplan(
                ClusterReplanRequest(
                    deploymentId: id,
                    executionProfile: executionProfile,
                    approvedPlacement: nil
                )
            )
            replanDeploymentId = id
            replanPreview = resp
            lastError = nil
        } catch {
            lastError = error.omlxDescription
        }
    }

    func applyReplan(client: OMLXClient) async {
        guard let id = replanDeploymentId,
              let signature = replanPreview?.plan?.placementSignature,
              !signature.isEmpty else { return }
        busyDeploymentIDs.insert(id)
        isReplanning = true
        defer {
            busyDeploymentIDs.remove(id)
            isReplanning = false
        }
        do {
            _ = try await client.clusterReplan(
                ClusterReplanRequest(
                    deploymentId: id,
                    executionProfile: executionProfile,
                    approvedPlacement: signature
                )
            )
            replanDeploymentId = nil
            replanPreview = nil
            lastError = nil
            await refreshRuntimeAndDeployments(client: client)
        } catch {
            lastError = error.omlxDescription
        }
    }

    func cancelReplan() {
        replanDeploymentId = nil
        replanPreview = nil
    }

    // MARK: - Helpers

    private func ensureLocalMember(totalMemoryBytes: Int64) {
        let localName = Host.current().localizedName ?? "This Mac"
        let fallbackCapacity = totalMemoryBytes > 0 ? totalMemoryBytes : Int64(ProcessInfo.processInfo.physicalMemory)
        if members.isEmpty {
            members.append(
                ClusterMember(
                    nodeId: localName,
                    displayName: localName,
                    ssh: "127.0.0.1",
                    isLocal: true,
                    chipName: nil,
                    capacityBytes: fallbackCapacity,
                    reserveBytes: 0,
                    usableBytes: fallbackCapacity,
                    role: defaultRole,
                    ips: ["127.0.0.1"],
                    pythonExecutable: nil,
                    rdmaEnabled: false
                )
            )
        }
    }

    private func mergeHostsFromDeployments(_ list: [ClusterDeploymentDTO]) {
        for dep in list {
            for host in dep.hosts ?? [] {
                let isLocal = host.ssh == "127.0.0.1" || host.ssh == "localhost"
                if let idx = members.firstIndex(where: { $0.nodeId == host.nodeId || (isLocal && $0.isLocal) }) {
                    if !host.ips.isEmpty { members[idx].ips = host.ips }
                    if let py = host.pythonExecutable { members[idx].pythonExecutable = py }
                } else {
                    let assign = dep.assignments?.first(where: { $0.nodeId == host.nodeId })
                    members.append(
                        ClusterMember(
                            nodeId: host.nodeId,
                            displayName: host.nodeId,
                            ssh: host.ssh,
                            isLocal: isLocal,
                            chipName: nil,
                            capacityBytes: assign?.capacityBytes ?? 0,
                            reserveBytes: assign?.reserveBytes ?? 0,
                            usableBytes: max(0, (assign?.capacityBytes ?? 0) - (assign?.reserveBytes ?? 0)),
                            role: assign?.role ?? defaultRole,
                            ips: host.ips,
                            pythonExecutable: host.pythonExecutable,
                            rdmaEnabled: !(host.rdma?.isEmpty ?? true)
                        )
                    )
                }
            }
        }
    }

    private func makePlanNodes() -> [ClusterPlanNodeRequest] {
        members.compactMap { member in
            guard member.capacityBytes > 0 else { return nil }
            return ClusterPlanNodeRequest(
                nodeId: member.nodeId,
                capacityBytes: member.capacityBytes,
                reserveBytes: member.reserveBytes,
                role: member.role
            )
        }
    }

    private func makeHostRequests() -> [ClusterHostRequest] {
        members.map { member in
            ClusterHostRequest(
                nodeId: member.nodeId,
                ssh: member.ssh,
                ips: member.ips.isEmpty ? [member.ssh] : member.ips,
                pythonExecutable: member.pythonExecutable
            )
        }
    }
}
