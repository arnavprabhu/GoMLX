// Covers snake_case decoding/encoding contracts for Distributed Inference
// global settings and /admin/api/cluster/* DTOs, including verbatim
// round-trip preservation of `approved_placement` from autoconfigure
// preview into deployment activation.

import XCTest
@testable import oMLX

final class ClusterDTODecodeTests: XCTestCase {

    private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    private let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.keyEncodingStrategy = .convertToSnakeCase
        return e
    }()

    func testDecodeGlobalSettingsDistributedInferenceFields() throws {
        let json = """
        {
            "server": {
                "host": "127.0.0.1",
                "port": 8000,
                "log_level": "info",
                "server_aliases": [],
                "distributed_inference_enabled": true,
                "distributed_inference_active": false
            }
        }
        """.data(using: .utf8)!

        let dto = try decoder.decode(GlobalSettingsDTO.self, from: json)
        XCTAssertEqual(dto.server.distributedInferenceEnabled, true)
        XCTAssertEqual(dto.server.distributedInferenceActive, false)
    }

    func testEncodeGlobalSettingsPatchDistributedInference() throws {
        var patch = GlobalSettingsPatch()
        patch.distributedInferenceEnabled = true

        let data = try encoder.encode(patch)
        let dict = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(dict["distributed_inference_enabled"] as? Bool, true)
    }

    func testDecodeAutoconfigureAndPreserveApprovedPlacementSignature() throws {
        let signature = "v1:sha256:abcdef0123456789:layers=0-40,40-80"
        let json = """
        {
            "backend": "mlx-jaccl",
            "backend_reason": "Thunderbolt RDMA ready",
            "fabric_ready": true,
            "tensor_parallel_size": 1,
            "pipeline_stages": 2,
            "summary": "2 Macs · 80 layers",
            "link": "rdma",
            "placement": "pipeline",
            "strategy": "pipeline",
            "ready_to_activate": true,
            "ready_to_stage": true,
            "staging": {
                "ready": false,
                "summary": "20 GB missing on mac-studio",
                "missing_bytes": 21474836480
            },
            "plan": {
                "placement_signature": "\(signature)",
                "plan_hash": "hash123",
                "total_layers": 80,
                "total_weight_bytes": 42949672960,
                "max_context_tokens": 32768,
                "assignments": [
                    {
                        "node_id": "local",
                        "rank": 0,
                        "start_layer": 0,
                        "end_layer": 40,
                        "layer_count": 40,
                        "planned_weight_bytes": 21474836480,
                        "capacity_bytes": 68719476736,
                        "utilization": 0.45,
                        "role": "coordinator"
                    }
                ]
            },
            "activation": {
                "deployment_id": "dep-1",
                "model_path": "/models/Qwen3-32B",
                "backend": "mlx-jaccl",
                "nodes": [
                    {
                        "node_id": "local",
                        "capacity_bytes": 68719476736,
                        "reserve_bytes": 8589934592,
                        "manual_memory_limit": false,
                        "max_weight_bytes": 0,
                        "target_weight_bytes": 0,
                        "role": "coordinator",
                        "memory_guard_tier": "balanced"
                    }
                ],
                "hosts": [
                    {
                        "node_id": "local",
                        "ssh": "127.0.0.1",
                        "ips": ["127.0.0.1"],
                        "rdma": ["rdma_en2", null]
                    }
                ],
                "approved_placement": "\(signature)",
                "preflight": true,
                "execution_profile": "balanced",
                "allocation": "balanced",
                "auto_tune": true,
                "tensor_parallel_size": 1,
                "sampling_rank_only": true,
                "async_overlap": true,
                "cache_affinity": true,
                "prompt_cache_ssd": true,
                "prompt_cache_ssd_max_bytes": 21474836480,
                "mtp": false,
                "target_context_tokens": 8192
            }
        }
        """.data(using: .utf8)!

        let preview = try decoder.decode(ClusterAutoconfigureResponse.self, from: json)
        XCTAssertEqual(preview.backend, "mlx-jaccl")
        XCTAssertEqual(preview.fabricReady, true)
        XCTAssertEqual(preview.plan?.placementSignature, signature)

        let activation = try XCTUnwrap(preview.activation)
        XCTAssertEqual(activation.approvedPlacement, signature)

        // Verify re-encoding for POST /admin/api/cluster/deployments keeps exact signature.
        let encoded = try encoder.encode(activation)
        let dict = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertEqual(dict["approved_placement"] as? String, signature)
        XCTAssertEqual(dict["model_path"] as? String, "/models/Qwen3-32B")
    }

    func testDecodeStageJobAndProgressFraction() throws {
        let json = """
        {
            "job_id": "stage-42",
            "status": "running",
            "ready": false,
            "model_path": "/models/Llama-70B",
            "nodes": {
                "mac-studio": {
                    "node_id": "mac-studio",
                    "rank": 1,
                    "status": "running",
                    "files_total": 10,
                    "files_completed": 5,
                    "bytes_total": 1000,
                    "bytes_completed": 500
                }
            }
        }
        """.data(using: .utf8)!

        let job = try decoder.decode(ClusterStageJobDTO.self, from: json)
        XCTAssertEqual(job.jobId, "stage-42")
        XCTAssertFalse(job.isTerminal)
        XCTAssertEqual(job.overallFraction, 0.5, accuracy: 0.0001)
    }

    func testDecodeRuntimeAndDeployments() throws {
        let runtimeJSON = """
        {
            "jobs": [
                {
                    "deployment_id": "dep-1",
                    "model": "Qwen3-32B",
                    "phase": "ready",
                    "live": true,
                    "ownership": "managed",
                    "endpoint": "http://127.0.0.1:8123",
                    "rank": 0,
                    "world_size": 2
                }
            ],
            "warnings": [],
            "launchers": [
                {
                    "deployment_id": "dep-1",
                    "model_id": "Qwen3-32B",
                    "phase": "ready",
                    "world_size": 2
                }
            ]
        }
        """.data(using: .utf8)!

        let runtime = try decoder.decode(ClusterRuntimeResponse.self, from: runtimeJSON)
        XCTAssertEqual(runtime.jobs.count, 1)
        XCTAssertEqual(runtime.jobs.first?.live, true)
        XCTAssertEqual(runtime.launchers?.first?.worldSize, 2)

        let deploymentsJSON = """
        {
            "schema_version": 2,
            "deployments": [
                {
                    "deployment_id": "dep-1",
                    "model": "/models/Qwen3-32B",
                    "backend": "mlx-jaccl",
                    "tensor_parallel_size": 1,
                    "target_context_tokens": 16384
                }
            ]
        }
        """.data(using: .utf8)!

        let deployments = try decoder.decode(ClusterDeploymentsResponse.self, from: deploymentsJSON)
        XCTAssertEqual(deployments.deployments.count, 1)
        XCTAssertEqual(deployments.deployments.first?.displayName, "Qwen3-32B")
    }

    func testDecodeNodeRolesAndBudgets() throws {
        let rolesJSON = """
        {
            "default": "headless",
            "roles": [
                {
                    "key": "headless",
                    "label": "Headless",
                    "summary": "Dedicated compute node",
                    "reserve_bytes": 4294967296
                }
            ]
        }
        """.data(using: .utf8)!

        let roles = try decoder.decode(ClusterNodeRolesResponse.self, from: rolesJSON)
        XCTAssertEqual(roles.default, "headless")
        XCTAssertEqual(roles.roles.first?.label, "Headless")

        let budgetsJSON = """
        {
            "nodes": [
                {
                    "node_id": "local",
                    "ssh": "127.0.0.1",
                    "capacity_bytes": 68719476736,
                    "reserve_bytes": 8589934592,
                    "usable_bytes": 60129542144,
                    "role": "coordinator"
                }
            ]
        }
        """.data(using: .utf8)!

        let budgets = try decoder.decode(ClusterNodeBudgetsResponse.self, from: budgetsJSON)
        XCTAssertEqual(budgets.nodes.first?.usableBytes, 60129542144)
    }
}
