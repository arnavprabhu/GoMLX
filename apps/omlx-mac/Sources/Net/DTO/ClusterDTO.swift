// Typed DTOs for the 16 /admin/api/cluster/* endpoints in omlx/cluster/routes.py.
// Encoded with .convertToSnakeCase and decoded with .convertFromSnakeCase on OMLXClient.
// SSH keys and secrets are never stored or transmitted by these models.

import Foundation

// MARK: - Requests

struct ClusterPlanNodeRequest: Codable, Equatable, Sendable {
    let nodeId: String
    let capacityBytes: Int64
    var reserveBytes: Int64 = 0
    var manualMemoryLimit: Bool = false
    var maxWeightBytes: Int64 = 0
    var targetWeightBytes: Int64 = 0
    var role: String = "headless"
    var memoryGuardTier: String = "balanced"
    var performance: [String: AnyCodable]? = nil
}

struct ClusterHostRequest: Codable, Equatable, Sendable {
    let nodeId: String
    let ssh: String
    let ips: [String]
    var rdma: [AnyCodable]? = nil
    var pythonExecutable: String? = nil
    var coordinatorIp: String? = nil
}

struct ClusterPeerProbeRequest: Encodable, Equatable, Sendable {
    let ssh: String
    var routeTo: String? = nil
}

struct ClusterNodeBudgetHostRequest: Encodable, Equatable, Sendable {
    let nodeId: String
    let ssh: String
    var pythonExecutable: String? = nil
}

struct ClusterNodeBudgetRequest: Encodable, Equatable, Sendable {
    let hosts: [ClusterNodeBudgetHostRequest]
    var roles: [String: String] = [:]
}

struct ClusterInventoryHostRequest: Encodable, Equatable, Sendable {
    let nodeId: String
    let ssh: String
    var pythonExecutable: String? = nil
}

struct ClusterModelInventoryRequest: Encodable, Equatable, Sendable {
    let hosts: [ClusterInventoryHostRequest]
}

struct ClusterCatalogueModelRequest: Encodable, Equatable, Sendable {
    let id: String
    let modelPath: String
    var modelSource: String = "127.0.0.1"
    var modelSourcePython: String? = nil
    var sourceNodeId: String = ""
    var modelContextLength: Int? = nil
}

struct ClusterCatalogueRequest: Encodable, Equatable, Sendable {
    let nodes: [ClusterPlanNodeRequest]
    var modelPaths: [String] = []
    var models: [ClusterCatalogueModelRequest] = []
    var modelDir: String? = nil
    var executionProfile: String = "balanced"
}

struct ClusterAutoconfigureRequest: Encodable, Equatable, Sendable {
    var deploymentId: String? = nil
    var pathMap: [String: String]? = nil
    var modelPath: String? = nil
    var modelSource: String? = nil
    var modelSourcePython: String? = nil
    var modelSizeBytes: Int64? = nil
    var layerCount: Int = 80
    let nodes: [ClusterPlanNodeRequest]
    var hosts: [ClusterHostRequest] = []
    var executionProfile: String = "balanced"
    var prefer: String = "speed"
    var strategy: String = "auto"
    var detectTransports: Bool = true
    var preflight: Bool = true
    var autoTune: Bool = true
    var measurePerformance: Bool = false
    var targetContextTokens: Int = 8192
    var mtp: Bool? = nil
    var tensorSplit: [String: [Int]]? = nil
    var samplingRankOnly: Bool = true
    var asyncOverlap: Bool = true
    var cacheAffinity: Bool = true
    var promptCacheSsd: Bool = true
    var promptCacheSsdMaxBytes: Int64 = 20 * 1024 * 1024 * 1024
    var maxKvSize: Int? = nil
    var ringConnectionsPerIp: Int? = nil
}

/// Signed activation payload returned by POST /admin/api/cluster/autoconfigure
/// and posted verbatim to POST /admin/api/cluster/deployments or /stage so
/// `approved_placement` always matches the previewed plan signature.
struct ClusterDeploymentRequest: Codable, Equatable, Sendable {
    var deploymentId: String? = nil
    let modelPath: String
    var modelSource: String? = nil
    var modelSourcePython: String? = nil
    let backend: String
    let nodes: [ClusterPlanNodeRequest]
    let hosts: [ClusterHostRequest]
    var preflight: Bool = true
    var executionProfile: String = "balanced"
    var allocation: String = "balanced"
    var autoTune: Bool = true
    var tensorParallelSize: Int = 1
    var tensorSplit: [String: [Int]]? = nil
    var targetContextTokens: Int = 8192
    let approvedPlacement: String
    var pathMap: [String: String]? = nil
    var mtp: Bool = false
    var samplingRankOnly: Bool = true
    var asyncOverlap: Bool = true
    var cacheAffinity: Bool = true
    var promptCacheSsd: Bool = true
    var promptCacheSsdMaxBytes: Int64 = 20 * 1024 * 1024 * 1024
    var maxKvSize: Int? = nil
    var ringConnectionsPerIp: Int? = nil
}

struct ClusterStageRequest: Encodable, Equatable, Sendable {
    let activation: ClusterDeploymentRequest
    var parallel: Int = 4
}

struct ClusterReplanRequest: Encodable, Equatable, Sendable {
    var deploymentId: String? = nil
    var modelPath: String? = nil
    var modelSource: String? = nil
    var modelSourcePython: String? = nil
    var backend: String? = nil
    var nodes: [ClusterPlanNodeRequest]? = nil
    var hosts: [ClusterHostRequest]? = nil
    var executionProfile: String = "balanced"
    var autoTune: Bool = false
    var tensorParallelSize: Int? = nil
    var targetContextTokens: Int? = nil
    var pathMap: [String: String]? = nil
    var mtp: Bool? = nil
    var approvedPlacement: String? = nil
    var samplingRankOnly: Bool = true
    var asyncOverlap: Bool = true
    var cacheAffinity: Bool = true
    var promptCacheSsd: Bool = true
    var promptCacheSsdMaxBytes: Int64 = 20 * 1024 * 1024 * 1024
    var maxKvSize: Int? = nil
    var ringConnectionsPerIp: Int? = nil
}

// MARK: - Responses

struct ClusterPeerProbeResponse: Decodable, Equatable, Sendable {
    struct NodeInfo: Decodable, Equatable, Sendable {
        let hostname: String?
        let platform: String?
        let chipName: String?
        let physicalMemoryBytes: Int64?
        let recommendedWorkingSetBytes: Int64?
        let admissionCeilingBytes: Int64?
    }

    struct RuntimeInfo: Decodable, Equatable, Sendable {
        let omlxVersion: String?
        let mlxVersion: String?
        let mlxLmVersion: String?
        let pythonVersion: String?
        let macosVersion: String?
        let pythonExecutable: String?
    }

    struct RDMAInfo: Decodable, Equatable, Sendable {
        let controlStatus: String?
        let enabled: Bool?
        let devices: [String]?
        let addresses: [String: String]?
    }

    struct ThunderboltInfo: Decodable, Equatable, Sendable {
        let peerConnected: Bool?
    }

    struct TransportInfo: Decodable, Equatable, Sendable {
        let state: String?
        let rdma: RDMAInfo?
        let thunderbolt: ThunderboltInfo?
    }

    let protocolVersion: String?
    let collectedAt: String?
    let node: NodeInfo?
    let runtime: RuntimeInfo?
    let transport: TransportInfo?
    let warnings: [String]?
}

struct ClusterNodeRoleDTO: Decodable, Equatable, Sendable, Identifiable {
    let key: String
    let label: String
    let summary: String
    let detail: String?
    let reserveBytes: Int64?
    let reserveFraction: Double?

    var id: String { key }
}

struct ClusterNodeRolesResponse: Decodable, Equatable, Sendable {
    let `default`: String
    let roles: [ClusterNodeRoleDTO]
}

struct ClusterNodeBudgetDTO: Decodable, Equatable, Sendable, Identifiable {
    let nodeId: String
    let ssh: String
    let capacityBytes: Int64
    let reserveBytes: Int64
    let usableBytes: Int64
    let role: String
    let capacitySource: String?
    let summary: String?

    var id: String { nodeId }
}

struct ClusterNodeBudgetsResponse: Decodable, Equatable, Sendable {
    let nodes: [ClusterNodeBudgetDTO]
}

struct ClusterModelLocationDTO: Decodable, Equatable, Sendable {
    let nodeId: String?
    let ssh: String?
    let path: String?
    let estimatedSize: Int64?
}

struct ClusterModelEntryDTO: Decodable, Equatable, Sendable, Identifiable {
    let id: String
    let displayName: String?
    let modelPath: String?
    let path: String?
    let modelSource: String?
    let modelSourcePython: String?
    let sourceNodeId: String?
    let estimatedSize: Int64?
    let estimatedSizeFormatted: String?
    let modelContextLength: Int?
    let locations: [ClusterModelLocationDTO]?

    var resolvedPath: String { modelPath ?? path ?? id }
    var resolvedName: String {
        if let displayName, !displayName.isEmpty { return displayName }
        return resolvedPath.split(separator: "/").last.map(String.init) ?? id
    }
}

struct ClusterModelsResponse: Decodable, Equatable, Sendable {
    struct NodeCount: Decodable, Equatable, Sendable {
        let nodeId: String
        let ssh: String
        let modelCount: Int
    }

    let models: [ClusterModelEntryDTO]
    let modelCount: Int?
    let nodes: [NodeCount]?
    let errors: [String]?
}

struct ClusterCatalogueModelDTO: Decodable, Equatable, Sendable, Identifiable {
    let modelId: String
    let modelPath: String
    let weightBytes: Int64?
    let fits: Bool
    let reason: String?
    let strategy: String?
    let tensorParallelSize: Int?
    let pipelineStages: Int?
    let nodesRequired: Int?
    let maxContextTokens: Int?
    let declaredContextTokens: Int?
    let contextIsLimited: Bool?
    let splittable: Bool?
    let headroomBytes: Int64?
    let summary: String?
    let warnings: [String]?
    let supportsPipeline: Bool?
    let supportsTensorParallel: Bool?

    var id: String { modelId }
}

struct ClusterCatalogueResponse: Decodable, Equatable, Sendable {
    let clusterCapacityBytes: Int64?
    let nodeCount: Int?
    let models: [ClusterCatalogueModelDTO]
    let runnableCount: Int?
    let largestRunnable: ClusterCatalogueModelDTO?
}

struct ClusterAssignmentDTO: Decodable, Equatable, Sendable, Identifiable {
    let nodeId: String
    let rank: Int
    let startLayer: Int?
    let endLayer: Int?
    let layerCount: Int?
    let plannedWeightBytes: Int64?
    let reserveBytes: Int64?
    let capacityBytes: Int64?
    let headroomBytes: Int64?
    let utilization: Double?
    let role: String?
    let tensorParallelRank: Int?
    let tensorParallelSize: Int?
    let maxContextTokens: Int?

    var id: String { "\(rank)-\(nodeId)" }
}

struct ClusterPlanDTO: Decodable, Equatable, Sendable {
    let placementSignature: String?
    let planHash: String?
    let totalLayers: Int?
    let totalWeightBytes: Int64?
    let maxContextTokens: Int?
    let assignments: [ClusterAssignmentDTO]?
}

struct ClusterPreflightIssueDTO: Decodable, Equatable, Sendable, Identifiable {
    let nodeId: String?
    let code: String?
    let message: String?
    let detail: String?
    let command: String?

    var id: String { "\(nodeId ?? "cluster")-\(code ?? message ?? "issue")" }
}

struct ClusterStagingSummaryDTO: Decodable, Equatable, Sendable {
    let ready: Bool?
    let error: String?
    let summary: String?
    let missingBytes: Int64?
}

struct ClusterAutoconfigureResponse: Decodable, Equatable, Sendable {
    let backend: String
    let backendReason: String?
    let fabricReady: Bool?
    let fabricBlocker: String?
    let tensorParallelSize: Int?
    let pipelineStages: Int?
    let summary: String?
    let link: String?
    let placement: String?
    let strategy: String?
    let staging: ClusterStagingSummaryDTO?
    let preflight: String?
    let preflightIssues: [ClusterPreflightIssueDTO]?
    let readyToActivate: Bool?
    let readyToStage: Bool?
    let warnings: [String]?
    let plan: ClusterPlanDTO?
    let activation: ClusterDeploymentRequest?
}

struct ClusterStageNodeDTO: Decodable, Equatable, Sendable, Identifiable {
    let nodeId: String
    let rank: Int
    let status: String
    let filesTotal: Int
    let filesCompleted: Int
    let bytesTotal: Int64
    let bytesCompleted: Int64
    let error: String?

    var id: String { nodeId }

    var fractionCompleted: Double {
        if bytesTotal > 0 {
            return min(1.0, max(0.0, Double(bytesCompleted) / Double(bytesTotal)))
        }
        if filesTotal > 0 {
            return min(1.0, max(0.0, Double(filesCompleted) / Double(filesTotal)))
        }
        return status == "completed" ? 1.0 : 0.0
    }
}

struct ClusterStageJobDTO: Decodable, Equatable, Sendable, Identifiable {
    let jobId: String
    let status: String
    let ready: Bool
    let modelPath: String?
    let error: String?
    let nodes: [String: ClusterStageNodeDTO]

    var id: String { jobId }

    var sortedNodes: [ClusterStageNodeDTO] {
        nodes.values.sorted { $0.rank < $1.rank }
    }

    var isTerminal: Bool {
        status == "completed" || status == "failed"
    }

    var overallFraction: Double {
        let list = sortedNodes
        guard !list.isEmpty else { return ready ? 1.0 : 0.0 }
        let totalBytes = list.reduce(Int64(0)) { $0 + $1.bytesTotal }
        if totalBytes > 0 {
            let doneBytes = list.reduce(Int64(0)) { $0 + $1.bytesCompleted }
            return min(1.0, max(0.0, Double(doneBytes) / Double(totalBytes)))
        }
        let sum = list.reduce(0.0) { $0 + $1.fractionCompleted }
        return sum / Double(list.count)
    }
}

struct ClusterRuntimeJobDTO: Decodable, Equatable, Sendable, Identifiable {
    let deploymentId: String?
    let model: String?
    let phase: String?
    let live: Bool?
    let ownership: String?
    let endpoint: String?
    let rank: Int?
    let worldSize: Int?

    var id: String { "\(deploymentId ?? "job")-\(rank ?? 0)" }
}

struct ClusterRuntimeLauncherDTO: Decodable, Equatable, Sendable, Identifiable {
    let deploymentId: String?
    let modelId: String?
    let phase: String?
    let endpoint: String?
    let worldSize: Int?
    let failureReason: String?

    var id: String { deploymentId ?? modelId ?? UUID().uuidString }
}

struct ClusterRuntimeResponse: Decodable, Equatable, Sendable {
    let jobs: [ClusterRuntimeJobDTO]
    let warnings: [String]?
    let launchers: [ClusterRuntimeLauncherDTO]?
}

struct ClusterDeploymentDTO: Decodable, Equatable, Sendable, Identifiable {
    let deploymentId: String
    let model: String
    let backend: String
    let tensorParallelSize: Int?
    let targetContextTokens: Int?
    let planHash: String?
    let assignments: [ClusterAssignmentDTO]?
    let hosts: [ClusterHostRequest]?

    var id: String { deploymentId }

    var displayName: String {
        model.split(separator: "/").last.map(String.init) ?? model
    }
}

struct ClusterDeploymentsResponse: Decodable, Equatable, Sendable {
    let schemaVersion: Int?
    let deployments: [ClusterDeploymentDTO]
    let loadError: String?
    let migratedFrom: String?
}

struct ClusterActivationResponse: Decodable, Equatable, Sendable {
    let ok: Bool?
    let deploymentId: String?
    let modelId: String?
    let backend: String?
    let loaded: Bool?
    let canaryCompletionTokens: Int?
}

struct ClusterReplanDiffRankDTO: Decodable, Equatable, Sendable, Identifiable {
    let nodeId: String?
    let startLayer: Int?
    let endLayer: Int?
    let layerDelta: Int?
    let plannedWeightDeltaBytes: Int64?
    let summary: String?

    var id: String { "\(nodeId ?? "rank")-\(startLayer ?? 0)-\(endLayer ?? 0)" }
}

struct ClusterReplanChangesDTO: Decodable, Equatable, Sendable {
    let changed: Bool?
    let reason: String?
    let approvedSignature: String?
    let launchedSignature: String?
    let ranks: [ClusterReplanDiffRankDTO]?
}

struct ClusterReplanResponse: Decodable, Equatable, Sendable {
    let ok: Bool?
    let mode: String?
    let deploymentId: String?
    let backend: String?
    let steps: [String]?
    let changes: ClusterReplanChangesDTO?
    let plan: ClusterPlanDTO?
}

struct ClusterForgetResponse: Decodable, Equatable, Sendable {
    let ok: Bool
    let localOnly: Bool?
    let stopped: Bool?
    let forgottenNodeIds: [String]?
    let removedDeploymentIds: [String]?
}

struct ClusterDeactivateResponse: Decodable, Equatable, Sendable {
    let ok: Bool
    let deploymentId: String
    let stopped: Bool?
    let localOnly: Bool?
}

struct ClusterUnloadResponse: Decodable, Equatable, Sendable {
    let ok: Bool
    let deploymentId: String
    let modelId: String?
    let stopped: Bool?
    let configured: Bool?
}

struct ClusterLoadResponse: Decodable, Equatable, Sendable {
    let ok: Bool
    let deploymentId: String
    let modelId: String?
    let loaded: Bool?
    let canaryCompletionTokens: Int?
}
