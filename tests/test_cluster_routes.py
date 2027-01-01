# SPDX-License-Identifier: Apache-2.0
"""Tests for authenticated cluster admin route handlers."""

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.cluster import routes
from omlx.cluster.planner import ModelLayout
from omlx.cluster.registry import configure_cluster_registry
from omlx.exceptions import ModelBusyError


@pytest.fixture(autouse=True)
def _configure_test_model_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "_get_model_dirs", lambda: [tmp_path, Path("/models")])


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def _plan(body: dict) -> dict:
    """Plan and sign the way activation does."""

    plan = routes._create_cluster_plan(routes.ClusterPlanRequest(**body))
    return routes._plan_with_signature(plan.to_dict())


def _approval_for(payload: dict) -> str:
    """Placement identity for a direct activation request."""

    plan = routes._create_cluster_plan(
        routes.ClusterPlanRequest(
            model_path=payload["model_path"],
            nodes=payload["nodes"],
            execution_profile=payload.get("execution_profile", "balanced"),
            tensor_parallel_size=payload.get("tensor_parallel_size", 1),
            target_context_tokens=payload.get("target_context_tokens", 8192),
            mtp=payload.get("mtp", False),
        )
    )
    return routes._placement_signature(plan.to_dict())


class _ReadyClusterEngine:
    def __init__(self, deployment, *, fail_canary: bool = False):
        self.deployment = deployment
        self.fail_canary = fail_canary

    async def generate(self, *_args, **_kwargs):
        if self.fail_canary:
            raise RuntimeError("synthetic canary failure")
        return SimpleNamespace(completion_tokens=1)

    def cluster_status(self):
        return {
            "phase": "ready",
            "ranks": [
                {
                    "rank": item.rank,
                    "node_id": item.node_id,
                    "measured_weight_bytes": item.planned_weight_bytes,
                }
                for item in self.deployment.assignments
            ],
        }


class _ReadyClusterPool:
    def __init__(
        self,
        model_path: str,
        *,
        fail_canary: bool = False,
        remote_only: bool = False,
        reload_busy: bool = False,
    ):
        self.model_path = model_path
        self.model_id = "public-model"
        self.fail_canary = fail_canary
        self.remote_only = remote_only
        self.reload_busy = reload_busy
        self.cluster_registered = False
        self.entry = SimpleNamespace(engine=None)
        self.reloads = 0

    def resolve_cluster_model_id(self, model_path):
        assert model_path == self.model_path
        if self.remote_only and not self.cluster_registered:
            from omlx.exceptions import ModelNotFoundError

            raise ModelNotFoundError(model_path, [])
        return self.model_id

    def register_cluster_model(self, model_path, *, estimated_size):
        assert model_path == self.model_path
        assert estimated_size > 0
        self.cluster_registered = True
        return self.model_id, True

    def unregister_cluster_model(self, model_id):
        assert model_id == self.model_id
        if self.entry.engine is not None:
            raise RuntimeError(
                f"cluster model '{model_id}' is still loaded and cannot be removed"
            )
        self.cluster_registered = False
        return True

    def get_entry(self, model_id):
        assert model_id == self.model_id
        return self.entry

    async def prepare_cluster_reload(self, model_id):
        assert model_id == self.model_id
        if self.reload_busy and self.entry.engine is not None:
            raise ModelBusyError(model_id, "activate distributed cluster")
        self.reloads += 1
        self.entry.engine = None
        self.entry.pending_unload_reason = None

    async def get_engine(self, model_id):
        assert model_id == self.model_id
        deployment = routes.get_cluster_registry().get_for_model(self.model_path)
        self.entry.engine = _ReadyClusterEngine(
            deployment,
            fail_canary=self.fail_canary,
        )
        return self.entry.engine

    def get_loaded_model_ids(self):
        return [self.model_id] if self.entry.engine is not None else []


def _install_ready_pool(
    monkeypatch,
    model_path,
    *,
    fail_canary=False,
    remote_only=False,
    reload_busy=False,
):
    pool = _ReadyClusterPool(
        str(model_path),
        fail_canary=fail_canary,
        remote_only=remote_only,
        reload_busy=reload_busy,
    )
    monkeypatch.setattr(routes, "_get_engine_pool", lambda: pool)
    # These route tests exercise activation after peer reachability has been
    # established. Do not let their synthetic ``studio.local`` host escape to
    # the real SSH liveness probe; peer-loss behavior has dedicated coverage.
    monkeypatch.setattr(routes, "check_peers", lambda *args, **kwargs: ())
    pool.verified_teardowns = []
    monkeypatch.setattr(
        routes,
        "stop_deployment_processes",
        lambda deployment: (
            pool.verified_teardowns.append(deployment.deployment_id)
            or {
                "verified": True,
                "deployment_id": deployment.deployment_id,
                "ranks_checked": deployment.world_size,
                "manifest_retired": False,
            }
        ),
    )
    return pool


def test_cluster_runtime_route_is_lightweight(monkeypatch):
    monkeypatch.setattr(
        routes,
        "read_runtime_markers",
        lambda: {"jobs": [{"rank": 0, "phase": "ready"}], "warnings": []},
    )

    response = _client().get("/admin/api/cluster/runtime")

    assert response.status_code == 200
    assert response.json()["jobs"][0]["phase"] == "ready"


def test_cluster_peer_probe_route(monkeypatch):
    monkeypatch.setattr(
        routes,
        "probe_remote_host",
        lambda ssh, route_to=None: {
            "ok": True,
            "ssh": ssh,
            "route_to": route_to,
        },
    )

    response = _client().post(
        "/admin/api/cluster/peer-probe",
        json={"ssh": "studio.local", "route_to": "192.168.5.1"},
    )

    assert response.status_code == 200
    assert response.json()["ssh"] == "studio.local"


def test_cluster_node_budgets_use_each_hosts_live_admission_ceiling(monkeypatch):
    gib = 1024**3
    asked = {}
    monkeypatch.setattr(
        "omlx.cluster.node_role._enforcer_ceiling_bytes",
        lambda: 100 * gib,
    )
    monkeypatch.setattr(
        routes,
        "probe_remote_admission_ceiling",
        lambda ssh, *, python_executable: (
            asked.update(ssh=ssh, python=python_executable) or 213 * gib + 123
        ),
    )

    response = _client().post(
        "/admin/api/cluster/node-budgets",
        json={
            "hosts": [
                {
                    "node_id": "local",
                    "ssh": "127.0.0.1",
                },
                {
                    "node_id": "studio",
                    "ssh": "studio.local",
                    "python_executable": "/opt/omlx/bin/python",
                },
            ],
            "roles": {"local": "workstation", "studio": "headless"},
        },
    )
    assert asked == {
        "ssh": "studio.local",
        "python": "/opt/omlx/bin/python",
    }

    assert response.status_code == 200
    local, studio = response.json()["nodes"]
    assert local["capacity_bytes"] == 100 * gib
    assert studio["capacity_bytes"] == 213 * gib + 123
    assert studio["capacity_source"] == "admission_ceiling"
    assert studio["capacity_bytes"] < 223 * gib


def test_cluster_node_budgets_let_the_probe_discover_an_unknown_interpreter(
    monkeypatch,
):
    """#2680: sys.executable is the coordinator's bundled binary, not the peer's."""

    gib = 1024**3
    asked = {}
    monkeypatch.setattr(
        "omlx.cluster.node_role._enforcer_ceiling_bytes",
        lambda: 100 * gib,
    )
    monkeypatch.setattr(
        routes,
        "probe_remote_admission_ceiling",
        lambda ssh, *, python_executable: (
            asked.update(ssh=ssh, python=python_executable) or 64 * gib
        ),
    )

    response = _client().post(
        "/admin/api/cluster/node-budgets",
        json={
            "hosts": [{"node_id": "studio", "ssh": "studio.local"}],
            "roles": {"studio": "headless"},
        },
    )

    assert response.status_code == 200
    assert asked == {"ssh": "studio.local", "python": None}


def test_cluster_node_budgets_reject_ssh_options_before_probing(monkeypatch):
    called = []
    monkeypatch.setattr(
        routes,
        "probe_remote_admission_ceiling",
        lambda ssh: called.append(ssh),
    )

    response = _client().post(
        "/admin/api/cluster/node-budgets",
        json={
            "hosts": [
                {
                    "node_id": "peer",
                    "ssh": "-oProxyCommand=touch /tmp/pwned",
                }
            ]
        },
    )

    assert response.status_code == 400
    assert "invalid SSH target" in response.json()["detail"]
    assert called == []


def test_cluster_plan_builds_unequal_pipeline():
    gib = 1024**3

    payload = _plan(
        {
            "model_size_bytes": 300 * gib,
            "layer_count": 80,
            "nodes": [
                {
                    "node_id": "studio",
                    "capacity_bytes": 256 * gib,
                    "reserve_bytes": 8 * gib,
                    "memory_guard_tier": "aggressive",
                },
                {
                    "node_id": "mobile",
                    "capacity_bytes": 128 * gib,
                    "reserve_bytes": 8 * gib,
                    "memory_guard_tier": "safe",
                },
            ],
        }
    )

    assert payload["strategy"] == "unequal_contiguous_pipeline"
    assert payload["assignments"][0]["node_id"] == "studio"
    assert payload["assignments"][0]["layer_count"] == 54
    assert payload["assignments"][1]["node_id"] == "mobile"
    assert payload["assignments"][1]["layer_count"] == 26
    assert [item["memory_guard_tier"] for item in payload["assignments"]] == [
        "aggressive",
        "safe",
    ]


def test_cluster_plan_requires_exactly_one_model_source():
    from omlx.cluster.planner import PlanningError

    with pytest.raises(PlanningError, match="exactly one"):
        _plan({"nodes": [{"node_id": "local", "capacity_bytes": 128 * 1024**3}]})


def test_cluster_plan_uses_downloaded_model_headers(monkeypatch):
    from omlx.cluster.planner import ModelLayout

    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=1 * 1024**3,
            layer_weight_bytes=(2 * 1024**3,) * 4,
        ),
    )

    payload = _plan(
        {
            "model_path": "/models/example",
            "nodes": [
                {
                    "node_id": "local",
                    "capacity_bytes": 16 * 1024**3,
                    "reserve_bytes": 2 * 1024**3,
                }
            ],
        }
    )

    assert payload["model"]["source"] == "/models/example"


def test_new_cluster_plans_follow_the_saved_lightning_mtp_setting(monkeypatch):
    from omlx.cluster.planner import ModelLayout, PlanningError

    head = ModelLayout("/models/draft", 0, (1,), mtp_weight_bytes=1)
    plain = ModelLayout("/models/plain", 0, (1,))
    saved = {}
    pool = SimpleNamespace(
        get_status=lambda: {
            "models": [
                {"id": "draft", "model_path": "/models/draft", "model_type": "llm"}
            ]
        }
    )
    manager = SimpleNamespace(
        has_settings=lambda model_id: model_id in saved,
        get_settings=lambda model_id: SimpleNamespace(mtp_enabled=saved[model_id]),
    )
    monkeypatch.setattr(routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(routes, "_get_settings_manager", lambda: manager)

    # Like a single Mac, a checkpoint with a head starts with MTP on.
    assert routes._cluster_mtp(None, head, "/models/draft") is True
    saved["draft"] = False
    assert routes._cluster_mtp(None, head, "/models/draft") is False
    assert routes._cluster_mtp(True, head, "/models/draft") is True
    assert routes._cluster_mtp(None, plain, "/models/plain") is False
    with pytest.raises(PlanningError, match="no Lightning MTP head"):
        routes._cluster_mtp(True, plain, None)


def test_cluster_plan_follows_the_saved_engram_ssd_offload_setting(monkeypatch):
    from omlx.cluster.planner import ModelLayout

    gib = 1024**3
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=str(path),
            fixed_weight_bytes=gib,
            layer_weight_bytes=(4 * gib,) * 4,
            tensor_parallel_ssd_layer_bytes=(0, 3 * gib, 0, 0),
            supports_pipeline=True,
        ),
    )
    saved = {"v41": True}
    pool = SimpleNamespace(
        get_status=lambda: {
            "models": [{"id": "v41", "model_path": "/models/v41", "model_type": "llm"}]
        }
    )
    manager = SimpleNamespace(
        has_settings=lambda model_id: model_id in saved,
        get_settings=lambda model_id: SimpleNamespace(
            deepseek_v41_engram_ssd_offload=saved[model_id]
        ),
    )
    monkeypatch.setattr(routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(routes, "_get_settings_manager", lambda: manager)
    body = {
        "model_path": "/models/v41",
        "nodes": [
            {"node_id": "local", "capacity_bytes": 128 * gib, "reserve_bytes": 2 * gib}
        ],
    }

    offloaded = _plan(body)
    saved["v41"] = False
    resident = _plan(body)

    assert offloaded["assignments"][0]["ssd_weight_bytes"] == 3 * gib
    assert resident["assignments"][0]["ssd_weight_bytes"] == 0
    assert offloaded["placement_signature"] != resident["placement_signature"]


def test_cluster_plan_context_changes_kv_memory_and_signed_placement(monkeypatch):
    from omlx.cluster.planner import ModelLayout

    gib = 1024**3
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=str(path),
            fixed_weight_bytes=gib,
            layer_weight_bytes=(gib,) * 8,
            kv_bytes_per_token_per_layer=64 * 1024,
            supports_pipeline=True,
        ),
    )
    base = {
        "model_path": "/models/context",
        "nodes": [
            {
                "node_id": "local",
                "capacity_bytes": 128 * gib,
                "reserve_bytes": 2 * gib,
            }
        ],
    }

    short_plan = _plan(base | {"target_context_tokens": 8192})
    long_plan = _plan(base | {"target_context_tokens": 32768})

    assert short_plan["cluster"]["target_context_tokens"] == 8192
    assert long_plan["cluster"]["target_context_tokens"] == 32768
    assert long_plan["cluster"]["kv_cache_bytes"] == (
        4 * short_plan["cluster"]["kv_cache_bytes"]
    )
    assert long_plan["placement_signature"] != short_plan["placement_signature"]


def test_cluster_plan_validates_and_signs_a_tensor_split(monkeypatch):
    from omlx.cluster.planner import ModelLayout, PlanningError

    gib = 1024**3
    layout = ModelLayout(
        source="v41",
        fixed_weight_bytes=gib,
        layer_weight_bytes=(8 * gib,) * 8,
        tensor_parallel_divisors=(64, 8, 36),
        supports_tensor_parallel=True,
        tensor_parallel_split_units=(8, 36),
        tensor_parallel_split_bytes=(4 * gib, 56 * gib),
    )
    monkeypatch.setattr(routes, "_get_model_dirs", lambda: [Path("/")])
    monkeypatch.setattr(routes, "inspect_safetensors_layout", lambda path: layout)
    nodes = [
        {"node_id": n, "capacity_bytes": c * gib} for n, c in (("a", 256), ("b", 128))
    ]

    def plan(split):
        payload = {"model_path": "/m", "tensor_parallel_size": 2, "nodes": nodes}
        return _plan(payload | {"tensor_split": split})

    first = plan({"attention": [5, 3], "experts": [25, 11]})
    second = plan({"attention": [5, 3], "experts": [24, 12]})
    # Approving one split must not approve another.
    assert first["placement_signature"] != second["placement_signature"]
    with pytest.raises(PlanningError):
        plan({"attention": [5]})


def test_selected_context_is_the_runtime_kv_ceiling():
    request = SimpleNamespace(
        execution_profile="balanced",
        auto_tune=False,
        sampling_rank_only=True,
        async_overlap=True,
        cache_affinity=True,
        max_kv_size=None,
        target_context_tokens=262144,
        ring_connections_per_ip=None,
    )

    execution = routes._execution_for_request(request, (), backend="ring")

    assert execution.max_kv_size == 262144


def test_cluster_plan_refuses_hybrid_tp_the_worker_cannot_run(monkeypatch):
    gib = 1024**3

    from omlx.cluster.planner import ModelLayout, PlanningError

    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=1 * gib,
            layer_weight_bytes=(2 * gib,) * 80,
            tensor_parallel_heads=32,
        ),
    )

    with pytest.raises(PlanningError, match="must use every detected node"):
        _plan(
            {
                "model_path": "/models/example",
                "nodes": [
                    {
                        "node_id": "studio",
                        "capacity_bytes": 256 * gib,
                        "reserve_bytes": 8 * gib,
                    },
                    {
                        "node_id": "mobile",
                        "capacity_bytes": 256 * gib,
                        "reserve_bytes": 8 * gib,
                    },
                    {
                        "node_id": "ultra",
                        "capacity_bytes": 256 * gib,
                        "reserve_bytes": 8 * gib,
                    },
                    {
                        "node_id": "mini",
                        "capacity_bytes": 256 * gib,
                        "reserve_bytes": 8 * gib,
                    },
                ],
                "tensor_parallel_size": 2,
            }
        )


def test_cluster_deployment_recomputes_plan_and_preflights(tmp_path, monkeypatch):
    from omlx.cluster.planner import ModelLayout
    from omlx.cluster.registry import configure_cluster_registry

    configure_cluster_registry(tmp_path)
    model_path = tmp_path / "models" / "nemotron"
    model_path.mkdir(parents=True)
    pool = _install_ready_pool(monkeypatch, model_path, remote_only=True)
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=1,
            layer_weight_bytes=(10, 10, 10, 10),
            supports_pipeline=True,
        ),
    )
    monkeypatch.setattr(
        routes,
        "preflight_remote_hosts",
        lambda deployment: [
            {"rank": rank, "node_id": host.node_id, "runtime": {"mlx": "0.32.0"}}
            for rank, host in enumerate(deployment.hosts)
        ],
    )
    monkeypatch.setattr(
        routes,
        "run_cluster_performance_probe",
        lambda deployment: {
            "ok": True,
            "profiles": [
                {
                    "node_id": host.node_id,
                    "rank": rank,
                    "decode_weight_bytes_per_second": 100 + rank,
                    "prefill_weight_bytes_per_second": 200 + rank,
                    "collective_latency_seconds": 0.001,
                    "collective_bandwidth_bytes_per_second": 10_000,
                    "backend": "jaccl",
                    "measured_at": "2026-07-26T12:00:00+00:00",
                    "samples": 5,
                    "source": "synthetic_mlx_probe",
                }
                for rank, host in enumerate(deployment.hosts)
            ],
        },
    )

    body = {
        "deployment_id": "nemotron-pool",
        "model_path": str(model_path),
        "backend": "jaccl",
        "nodes": [
            {"node_id": "large", "capacity_bytes": 100, "reserve_bytes": 10},
            {"node_id": "small", "capacity_bytes": 60, "reserve_bytes": 10},
        ],
        "hosts": [
            {
                "node_id": "large",
                "ssh": "127.0.0.1",
                "ips": ["192.168.5.1"],
                "rdma": [None, "rdma_en5"],
            },
            {
                "node_id": "small",
                "ssh": "studio.local",
                "ips": ["192.168.5.2"],
                "rdma": ["rdma_en5", None],
            },
        ],
    }
    body["approved_placement"] = _approval_for(body)
    response = _client().post("/admin/api/cluster/deployments", json=body)

    assert response.status_code == 200
    payload = response.json()
    assert payload["deployment"]["plan_hash"] == payload["plan"]["plan_hash"]
    assert payload["load_behavior"] == "eager"
    assert payload["readiness"]["state"] == "ready"
    assert payload["readiness"]["canary_passed"] is True
    assert len(payload["readiness"]["ranks"]) == 2
    assert payload["api"] == {
        "base_url": "/v1",
        "model": "public-model",
        "chat_completions": "/v1/chat/completions",
        "responses": "/v1/responses",
    }
    assert pool.cluster_registered is True
    assert pool.reloads == 1
    assert len(payload["preflight"]) == 2
    assert payload["performance_probe"]["status"] in {"applied", "placement_locked"}
    assert payload["plan"]["placement_signature"] == body["approved_placement"]
    assert payload["deployment"]["execution"]["profile"] == "balanced"

    listed = _client().get("/admin/api/cluster/deployments")
    assert listed.status_code == 200
    assert listed.json()["deployments"][0]["deployment_id"] == "nemotron-pool"

    unloaded = _client().post("/admin/api/cluster/deployments/nemotron-pool/unload")
    assert unloaded.status_code == 200, unloaded.json()
    assert unloaded.json()["configured"] is True
    assert unloaded.json()["stopped"] is True
    assert unloaded.json()["teardown"]["verified"] is True
    assert pool.verified_teardowns == ["nemotron-pool"]
    assert pool.entry.engine is None
    assert routes.get_cluster_registry().get("nemotron-pool") is not None

    loaded = _client().post("/admin/api/cluster/deployments/nemotron-pool/load")
    assert loaded.status_code == 200, loaded.json()
    assert loaded.json()["loaded"] is True
    assert loaded.json()["canary_completion_tokens"] == 1
    assert len(loaded.json()["ranks"]) == 2
    assert pool.entry.engine is not None

    # Verify reload succeeds even if entry has a stuck pending_unload_reason
    pool.entry.pending_unload_reason = "drain timeout"
    pool.reloads = 0
    loaded_again = _client().post("/admin/api/cluster/deployments/nemotron-pool/load")
    assert loaded_again.status_code == 200, loaded_again.json()
    assert pool.reloads == 1
    assert pool.entry.pending_unload_reason is None

    removed = _client().delete("/admin/api/cluster/deployments/nemotron-pool")
    assert removed.status_code == 200


def test_cluster_deployment_keeps_memory_plan_when_benchmark_is_unavailable(
    tmp_path,
    monkeypatch,
):
    from omlx.cluster.launch import DistributedLaunchError
    from omlx.cluster.planner import ModelLayout
    from omlx.cluster.registry import configure_cluster_registry

    configure_cluster_registry(tmp_path)
    model_path = tmp_path / "models" / "fallback"
    model_path.mkdir(parents=True)
    _install_ready_pool(monkeypatch, model_path)
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=1,
            layer_weight_bytes=(10, 10, 10, 10),
            supports_pipeline=True,
        ),
    )
    monkeypatch.setattr(
        routes,
        "preflight_remote_hosts",
        lambda deployment: [{"rank": 0}, {"rank": 1}],
    )
    monkeypatch.setattr(
        routes,
        "run_cluster_performance_probe",
        lambda deployment: (_ for _ in ()).throw(
            DistributedLaunchError("benchmark link unavailable")
        ),
    )

    body = {
        "deployment_id": "fallback-pool",
        "model_path": str(model_path),
        "backend": "ring",
        "nodes": [
            {"node_id": "large", "capacity_bytes": 100, "reserve_bytes": 10},
            {"node_id": "small", "capacity_bytes": 60, "reserve_bytes": 10},
        ],
        "hosts": [
            {
                "node_id": "large",
                "ssh": "127.0.0.1",
                "ips": ["10.0.0.1"],
            },
            {
                "node_id": "small",
                "ssh": "studio.local",
                "ips": ["10.0.0.2"],
            },
        ],
    }
    body["approved_placement"] = _approval_for(body)
    response = _client().post("/admin/api/cluster/deployments", json=body)

    assert response.status_code == 200
    payload = response.json()
    assert payload["performance_probe"]["status"] == "memory_fallback"
    assert payload["plan"]["optimization"] == "memory"
    assert payload["deployment"]["performance_profiles"] == []


# reload_busy: rank telemetry still counts the failed canary, so the rollback
# cannot unload the engine. The canary error must still reach the caller.
@pytest.mark.parametrize("reload_busy", [False, True])
def test_cluster_activation_rolls_back_when_canary_fails(
    tmp_path, monkeypatch, reload_busy
):
    from omlx.cluster.planner import ModelLayout
    from omlx.cluster.registry import configure_cluster_registry

    registry = configure_cluster_registry(tmp_path)
    model_path = tmp_path / "models" / "canary-failure"
    model_path.mkdir(parents=True)
    pool = _install_ready_pool(
        monkeypatch,
        model_path,
        fail_canary=True,
        reload_busy=reload_busy,
    )
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=1,
            layer_weight_bytes=(10, 10, 10, 10),
            supports_pipeline=True,
        ),
    )
    monkeypatch.setattr(
        routes,
        "preflight_remote_hosts",
        lambda deployment: [{"rank": 0}, {"rank": 1}],
    )

    body = {
        "deployment_id": "canary-failure",
        "model_path": str(model_path),
        "backend": "ring",
        "auto_tune": False,
        "nodes": [
            {"node_id": "large", "capacity_bytes": 100, "reserve_bytes": 10},
            {"node_id": "small", "capacity_bytes": 60, "reserve_bytes": 10},
        ],
        "hosts": [
            {
                "node_id": "large",
                "ssh": "127.0.0.1",
                "ips": ["10.0.0.1"],
            },
            {
                "node_id": "small",
                "ssh": "studio.local",
                "ips": ["10.0.0.2"],
            },
        ],
    }
    body["approved_placement"] = _approval_for(body)
    response = _client().post("/admin/api/cluster/deployments", json=body)

    assert response.status_code == 503
    assert "canary failure" in response.json()["detail"]
    assert registry.list() == ()
    if not reload_busy:
        assert pool.entry.engine is None
        assert pool.reloads == 2


def test_cluster_activation_reports_a_model_that_does_not_fit_as_507(
    tmp_path, monkeypatch
):
    registry = configure_cluster_registry(tmp_path)
    model_path = tmp_path / "models" / "no-room"
    model_path.mkdir(parents=True)
    pool = _install_ready_pool(monkeypatch, model_path)

    async def refuse_load(model_id):
        from omlx.exceptions import InsufficientMemoryError

        raise InsufficientMemoryError(100, 90, "Not enough memory after eviction")

    accept_load = pool.get_engine
    pool.get_engine = refuse_load
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=1,
            layer_weight_bytes=(10, 10, 10, 10),
            supports_pipeline=True,
        ),
    )
    monkeypatch.setattr(
        routes,
        "preflight_remote_hosts",
        lambda deployment: [{"rank": 0}, {"rank": 1}],
    )

    body = {
        "deployment_id": "no-room",
        "model_path": str(model_path),
        "backend": "ring",
        "auto_tune": False,
        "nodes": [
            {"node_id": "large", "capacity_bytes": 100, "reserve_bytes": 10},
            {"node_id": "small", "capacity_bytes": 60, "reserve_bytes": 10},
        ],
        "hosts": [
            {"node_id": "large", "ssh": "127.0.0.1", "ips": ["10.0.0.1"]},
            {"node_id": "small", "ssh": "studio.local", "ips": ["10.0.0.2"]},
        ],
    }
    body["approved_placement"] = _approval_for(body)
    response = _client().post("/admin/api/cluster/deployments", json=body)

    assert response.status_code == 507
    assert "Not enough memory after eviction" in response.json()["detail"]
    assert registry.list() == ()

    pool.get_engine = accept_load
    client = _client()
    assert client.post("/admin/api/cluster/deployments", json=body).status_code == 200
    assert client.post("/admin/api/cluster/deployments/no-room/unload").is_success
    pool.get_engine = refuse_load
    loaded = client.post("/admin/api/cluster/deployments/no-room/load")
    assert loaded.status_code == 507


def test_cluster_deployment_rejects_unsafe_ssh_target(tmp_path, monkeypatch):
    from omlx.cluster.planner import ModelLayout
    from omlx.cluster.registry import configure_cluster_registry

    configure_cluster_registry(tmp_path)
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=0,
            layer_weight_bytes=(1, 1),
            supports_pipeline=True,
        ),
    )

    body = {
        "model_path": str(tmp_path / "model"),
        "backend": "ring",
        "nodes": [
            {"node_id": "local", "capacity_bytes": 10},
            {"node_id": "peer", "capacity_bytes": 10},
        ],
        "hosts": [
            {
                "node_id": "local",
                "ssh": "127.0.0.1",
                "ips": ["10.0.0.1"],
            },
            {
                "node_id": "peer",
                "ssh": "peer.local; bad",
                "ips": ["10.0.0.2"],
            },
        ],
    }
    body["approved_placement"] = _approval_for(body)
    response = _client().post("/admin/api/cluster/deployments", json=body)

    assert response.status_code == 400
    assert "invalid SSH target" in response.json()["detail"]


def test_cluster_deployment_cannot_disable_preflight():
    response = _client().post(
        "/admin/api/cluster/deployments",
        json={
            "model_path": "/models/nemotron",
            "backend": "ring",
            "preflight": False,
            "nodes": [
                {"node_id": "local", "capacity_bytes": 10},
                {"node_id": "peer", "capacity_bytes": 10},
            ],
            "hosts": [
                {
                    "node_id": "local",
                    "ssh": "127.0.0.1",
                    "ips": ["10.0.0.1"],
                },
                {
                    "node_id": "peer",
                    "ssh": "peer.local",
                    "ips": ["10.0.0.2"],
                },
            ],
        },
    )

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# The fabric: addresses and backend, read rather than typed.
#
# A rank was told to bind an address that had been right the week before, and
# the launch died with EADDRNOTAVAIL. Nothing on the page had asked either Mac
# where it actually answered.
# ---------------------------------------------------------------------------


def _interfaces(name, addresses, *, rdma=(), thunderbolt=None):
    from omlx.cluster.transport import HostInterfaces, InterfaceAddress

    return HostInterfaces(
        host=name,
        addresses=tuple(InterfaceAddress(*entry) for entry in addresses),
        rdma_interfaces=frozenset(rdma),
        thunderbolt_interfaces=frozenset(rdma if thunderbolt is None else thunderbolt),
    )


def _readings(monkeypatch, hosts):
    monkeypatch.setattr(routes, "probe_host_interfaces", lambda host: hosts[host])
    monkeypatch.setattr(
        routes,
        "verify_link_reachability",
        lambda link: (True, link.reason),
    )


def _no_links():
    from omlx.cluster.transport import TransportMatrix

    return TransportMatrix(transports=(), backend="ring")


def test_a_thunderbolt_cable_the_cluster_cannot_use_is_named_before_activation(
    monkeypatch,
):
    from dataclasses import replace

    def mac(name, address):
        return replace(
            _interfaces(name, [("en1", address, 24)], thunderbolt={"bridge0"}),
            wifi_interfaces=frozenset({"en1"}),
            self_assigned_interfaces=frozenset({"bridge0"}),
        )

    _readings(
        monkeypatch,
        {
            "127.0.0.1": mac("127.0.0.1", "192.168.4.21"),
            "studio.local": mac("studio.local", "192.168.4.22"),
        },
    )
    monkeypatch.setattr(routes, "detect_cluster_transports", lambda hosts: _no_links())
    monkeypatch.setattr(routes, "probe_remote_host", lambda ssh, **_: None)

    proposal = (
        _client()
        .post(
            "/admin/api/cluster/autoconfigure",
            json={
                "model_size_bytes": 40 * 1024**3,
                "layer_count": 32,
                "nodes": [
                    {"node_id": f"node-{index}", "capacity_bytes": 64 * 1024**3}
                    for index in range(2)
                ],
                "hosts": [
                    {"node_id": "node-0", "ssh": "127.0.0.1", "ips": ["10.0.0.1"]},
                    {"node_id": "node-1", "ssh": "studio.local", "ips": ["10.0.0.2"]},
                ],
            },
        )
        .json()
    )

    # The cluster still runs, over Wi-Fi, and says what to fix first.
    assert proposal["backend"] == "ring"
    (warning,) = [w for w in proposal["warnings"] if "169.254" in w]
    assert "self-assigned 169.254" in warning and "Wi-Fi" in warning


def test_autoconfigure_gives_the_third_mac_of_a_mesh_its_own_route_to_rank_zero(
    monkeypatch,
):
    hosts = {
        "127.0.0.1": ["10.0.1.1", "10.0.2.1"],
        "studio.local": ["10.0.1.2", "10.0.3.2"],
        "mini.local": ["10.0.2.3", "10.0.3.3"],
    }
    _readings(
        monkeypatch,
        {
            host: _interfaces(
                host, [("en4", ips[0], 24), ("en5", ips[1], 24)], rdma={"en4", "en5"}
            )
            for host, ips in hosts.items()
        },
    )
    monkeypatch.setattr(routes, "detect_cluster_transports", lambda hosts: _no_links())
    monkeypatch.setattr(routes, "probe_remote_host", lambda ssh, **_: None)

    proposal = (
        _client()
        .post(
            "/admin/api/cluster/autoconfigure",
            json={
                "model_size_bytes": 40 * 1024**3,
                "layer_count": 32,
                "nodes": [
                    {"node_id": f"node-{index}", "capacity_bytes": 64 * 1024**3}
                    for index in range(3)
                ],
                "hosts": [
                    {"node_id": f"node-{index}", "ssh": host, "ips": [ips[0]]}
                    for index, (host, ips) in enumerate(hosts.items())
                ],
            },
        )
        .json()
    )

    assert proposal["activation"]["backend"] == "jaccl"
    routes_by_rank = [
        host.get("coordinator_ip") for host in proposal["activation"]["hosts"]
    ]
    assert routes_by_rank == [None, None, "10.0.2.1"]


def test_autoconfigure_rejects_an_invalid_manual_ip_before_planning():
    response = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_size_bytes": 40 * 1024**3,
            "layer_count": 32,
            "nodes": [
                {"node_id": f"node-{index}", "capacity_bytes": 64 * 1024**3}
                for index in range(2)
            ],
            "hosts": [
                {
                    "node_id": "node-0",
                    "ssh": "127.0.0.1",
                    "ips": ["not-an-ip"],
                },
                {
                    "node_id": "node-1",
                    "ssh": "studio.local",
                    "ips": ["10.77.0.2"],
                },
            ],
            "detect_transports": False,
        },
    )

    assert response.status_code == 400
    assert "invalid communication IP" in response.text


def test_autoconfigure_activates_on_discovered_addresses_not_supplied_ones(
    monkeypatch,
):
    """The proposal must carry what was read, not what the page happened to send."""

    _readings(
        monkeypatch,
        {
            "127.0.0.1": _interfaces(
                "127.0.0.1", [("en4", "10.0.1.1", 30)], rdma={"en4"}
            ),
            "studio.local": _interfaces(
                "studio.local", [("en5", "10.0.1.2", 30)], rdma={"en5"}
            ),
        },
    )
    monkeypatch.setattr(routes, "detect_cluster_transports", lambda hosts: _no_links())
    monkeypatch.setattr(routes, "probe_remote_host", lambda ssh, **_: None)

    body = (
        _client()
        .post(
            "/admin/api/cluster/autoconfigure",
            json={
                "model_size_bytes": 40 * 1024**3,
                "layer_count": 32,
                "nodes": [
                    {"node_id": f"node-{index}", "capacity_bytes": 64 * 1024**3}
                    for index in range(2)
                ],
                "hosts": [
                    {"node_id": "node-0", "ssh": "127.0.0.1", "ips": ["192.168.4.21"]},
                    {
                        "node_id": "node-1",
                        "ssh": "studio.local",
                        "ips": ["192.168.4.22"],
                    },
                ],
            },
        )
        .json()
    )

    assert [host["ips"] for host in body["activation"]["hosts"]] == [
        ["10.0.1.1"],
        ["10.0.1.2"],
    ]
    assert body["activation"]["backend"] == body["backend"] == "jaccl"
    assert [host["rdma"] for host in body["activation"]["hosts"]] == [
        [None, "rdma_en4"],
        ["rdma_en5", None],
    ]


def test_autoconfigure_lightning_mtp_plan_is_the_one_activation_recomputes(
    monkeypatch,
):
    from omlx.cluster.planner import ModelLayout

    gib = 1024**3
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=gib,
            layer_weight_bytes=(2 * gib,) * 8,
            supports_pipeline=True,
            mtp_weight_bytes=gib,
        ),
    )
    _readings(
        monkeypatch,
        {
            "127.0.0.1": _interfaces("127.0.0.1", [("en4", "10.0.1.1", 30)]),
            "studio.local": _interfaces("studio.local", [("en5", "10.0.1.2", 30)]),
        },
    )
    monkeypatch.setattr(routes, "detect_cluster_transports", lambda hosts: _no_links())
    monkeypatch.setattr(routes, "probe_remote_host", lambda ssh, **_: None)
    monkeypatch.setattr(routes, "peer_import_issues", lambda *_, **__: ())
    monkeypatch.setattr(routes, "_staging_for", lambda *_: None)

    body = (
        _client()
        .post(
            "/admin/api/cluster/autoconfigure",
            json={
                "model_path": "/models/draft",
                "strategy": "pipeline",
                "mtp": True,
                "nodes": [
                    {"node_id": f"node-{index}", "capacity_bytes": 64 * gib}
                    for index in range(2)
                ],
                "hosts": [
                    {"node_id": "node-0", "ssh": "127.0.0.1", "ips": ["10.0.1.1"]},
                    {"node_id": "node-1", "ssh": "studio.local", "ips": ["10.0.1.2"]},
                ],
            },
        )
        .json()
    )

    activation = body["activation"]
    assert activation["mtp"] is True
    # Placing ranks rebuilds the plan; it must still carry the head.
    assert activation["approved_placement"] == _approval_for(activation)


def test_autoconfigure_uses_verified_ethernet_when_rdma_is_unreachable(
    monkeypatch,
):
    _readings(
        monkeypatch,
        {
            "127.0.0.1": _interfaces(
                "127.0.0.1",
                [("en4", "10.0.1.1", 30), ("en0", "192.168.4.21", 24)],
                rdma={"en4"},
            ),
            "studio.local": _interfaces(
                "studio.local",
                [("en5", "10.0.1.2", 30), ("en0", "192.168.4.22", 24)],
                rdma={"en5"},
            ),
        },
    )
    monkeypatch.setattr(
        routes,
        "verify_link_reachability",
        lambda link: (link.kind == "ethernet", f"{link.kind} did not answer"),
    )
    monkeypatch.setattr(routes, "detect_cluster_transports", lambda _hosts: _no_links())
    monkeypatch.setattr(routes, "probe_remote_host", lambda _ssh, **_: None)

    body = (
        _client()
        .post(
            "/admin/api/cluster/autoconfigure",
            json={
                "model_size_bytes": 40 * 1024**3,
                "layer_count": 32,
                "nodes": [
                    {"node_id": f"node-{index}", "capacity_bytes": 64 * 1024**3}
                    for index in range(2)
                ],
                "hosts": [
                    {
                        "node_id": "node-0",
                        "ssh": "127.0.0.1",
                        "ips": ["10.0.1.1"],
                    },
                    {
                        "node_id": "node-1",
                        "ssh": "studio.local",
                        "ips": ["10.0.1.2"],
                    },
                ],
                "preflight": False,
                "auto_tune": False,
            },
        )
        .json()
    )

    assert body["backend"] == "ring"
    assert body["activation"]["backend"] == "ring"
    assert [host["ips"] for host in body["activation"]["hosts"]] == [
        ["192.168.4.21"],
        ["192.168.4.22"],
    ]
    assert [host["rdma"] for host in body["activation"]["hosts"]] == [[], []]


def test_autoconfigure_preserves_manual_addresses_when_detection_is_disabled(
    monkeypatch,
):
    """An operator-selected route must survive all the way to activation."""

    def unexpected_discovery(*_args, **_kwargs):
        raise AssertionError("manual addressing must not trigger rediscovery")

    monkeypatch.setattr(routes, "detect_cluster_transports", unexpected_discovery)
    monkeypatch.setattr(routes, "_resolve_fabric", unexpected_discovery)

    body = (
        _client()
        .post(
            "/admin/api/cluster/autoconfigure",
            json={
                "model_size_bytes": 40 * 1024**3,
                "layer_count": 32,
                "nodes": [
                    {"node_id": f"node-{index}", "capacity_bytes": 64 * 1024**3}
                    for index in range(2)
                ],
                "hosts": [
                    {
                        "node_id": "node-0",
                        "ssh": "127.0.0.1",
                        "ips": ["10.77.0.1"],
                    },
                    {
                        "node_id": "node-1",
                        "ssh": "studio.local",
                        "ips": ["10.77.0.2"],
                    },
                ],
                "detect_transports": False,
                "preflight": False,
                "auto_tune": False,
            },
        )
        .json()
    )

    assert body["fabric"] is None
    assert body["backend"] == "ring"
    assert [host["ips"] for host in body["activation"]["hosts"]] == [
        ["10.77.0.1"],
        ["10.77.0.2"],
    ]
    assert [host["rdma"] for host in body["activation"]["hosts"]] == [[], []]


def test_a_peer_that_cannot_import_blocks_activation_with_its_fix(
    monkeypatch, tmp_path
):
    """Rank 1 died on "No module named 'mlx_vlm'" after every rank paid for weights."""

    from omlx.cluster.autoconfigure import PreflightIssue
    from omlx.cluster.planner import ModelLayout

    model = tmp_path / "model"
    model.mkdir()
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=str(path),
            fixed_weight_bytes=1024**3,
            layer_weight_bytes=(1024**3,) * 8,
            supports_pipeline=True,
        ),
    )
    monkeypatch.setattr(routes, "detect_cluster_transports", lambda hosts: _no_links())
    monkeypatch.setattr(routes, "probe_remote_host", lambda ssh, **_: None)
    monkeypatch.setattr(
        routes,
        "peer_import_issues",
        lambda hosts, **_: (
            PreflightIssue(
                node_id="node-1",
                kind="import_missing",
                detail="/opt/venv/bin/python cannot import mlx_vlm",
                remediation='ssh studio.local "uv pip install mlx-vlm"',
            ),
        ),
    )
    _readings(
        monkeypatch,
        {
            "127.0.0.1": _interfaces("127.0.0.1", [("en4", "10.0.1.1", 30)]),
            "studio.local": _interfaces("studio.local", [("en5", "10.0.1.2", 30)]),
        },
    )

    body = (
        _client()
        .post(
            "/admin/api/cluster/autoconfigure",
            json={
                "model_path": str(model),
                "model_size_bytes": None,
                "layer_count": 32,
                "nodes": [
                    {"node_id": f"node-{index}", "capacity_bytes": 64 * 1024**3}
                    for index in range(2)
                ],
                "hosts": [
                    {"node_id": "node-0", "ssh": "127.0.0.1", "ips": ["10.0.1.1"]},
                    {"node_id": "node-1", "ssh": "studio.local", "ips": ["10.0.1.2"]},
                ],
            },
        )
        .json()
    )

    assert body["ready_to_activate"] is False
    issue = next(
        item for item in body["preflight_issues"] if item["kind"] == "import_missing"
    )
    # The command has to survive to the page verbatim: a summary that names the
    # problem and hides the one-line fix sends the user back to the logs.
    assert issue["remediation"] == 'ssh studio.local "uv pip install mlx-vlm"'


@pytest.mark.parametrize("local_only", [False, True])
def test_forget_cluster_with_unreachable_peer(monkeypatch, local_only):
    from omlx.cluster.launch import DistributedTeardownError

    deployment = SimpleNamespace(model="org/model", deployment_id="offline")
    removed = []
    prepared = []

    class Pool:
        def resolve_cluster_model_id(self, model):
            return "model"

        async def prepare_cluster_reload(self, model_id, **kwargs):
            prepared.append(kwargs)

        def unregister_cluster_model(self, model_id):
            assert removed == ["offline"]

    def stop(deployment, *, local_only=False):
        if not local_only:
            raise DistributedTeardownError("peer is unreachable")

    monkeypatch.setattr(routes, "_engine_pool", lambda: Pool())
    monkeypatch.setattr(
        routes,
        "get_cluster_registry",
        lambda: SimpleNamespace(
            get=lambda identifier: deployment,
            remove=lambda identifier: removed.append(identifier) or True,
        ),
    )
    monkeypatch.setattr(routes, "stop_deployment_processes", stop)
    suffix = "?local_only=true" if local_only else ""
    response = _client().delete("/admin/api/cluster/deployments/offline" + suffix)
    assert response.status_code == (200 if local_only else 503)
    assert removed == (["offline"] if local_only else [])
    assert prepared == ([{"local_only": True}] if local_only else [{}])
    if local_only:
        assert response.json()["stopped"] is False
        assert response.json()["local_only"] is True


def test_forget_cluster_preserves_setup_when_local_stop_fails(monkeypatch):
    from omlx.cluster.launch import DistributedTeardownError

    deployment = SimpleNamespace(model="org/model", deployment_id="offline")
    removed = []

    class Pool:
        def resolve_cluster_model_id(self, model):
            return "model"

        async def prepare_cluster_reload(self, model_id, **kwargs):
            raise DistributedTeardownError("local worker survived")

    monkeypatch.setattr(routes, "_engine_pool", lambda: Pool())
    monkeypatch.setattr(
        routes,
        "get_cluster_registry",
        lambda: SimpleNamespace(
            get=lambda identifier: deployment,
            remove=lambda identifier: removed.append(identifier),
        ),
    )
    response = _client().delete(
        "/admin/api/cluster/deployments/offline?local_only=true"
    )
    assert response.status_code == 503
    assert removed == []


@pytest.mark.parametrize("node_id", ["peer-a", None, "self"])
def test_forget_member_preserves_other_pairings_or_leaves_cluster(monkeypatch, node_id):
    from omlx.cluster import pairing_routes

    peers = {"peer-a", "peer-b"}
    placements = [
        SimpleNamespace(
            deployment_id="uses-a", hosts=[SimpleNamespace(node_id="peer-a")]
        ),
        SimpleNamespace(
            deployment_id="uses-b", hosts=[SimpleNamespace(node_id="peer-b")]
        ),
    ]
    stopped = []

    async def stop(deployment_id, *, local_only):
        assert local_only
        stopped.append(deployment_id)

    manager = SimpleNamespace(
        node_id="self",
        paired_devices=lambda: [{"node_id": node} for node in sorted(peers)],
        unpair=lambda node: peers.remove(node),
    )
    monkeypatch.setattr(pairing_routes, "_manager", lambda: manager)
    monkeypatch.setattr(
        routes, "get_cluster_registry", lambda: SimpleNamespace(list=lambda: placements)
    )
    monkeypatch.setattr(routes, "deactivate_cluster_deployment", stop)
    app = FastAPI()
    app.include_router(routes.router)
    suffix = "" if node_id is None else f"?node_id={node_id}"
    response = TestClient(app).delete("/admin/api/cluster/forget" + suffix)
    assert response.status_code == 200
    assert response.json()["stopped"] is False
    if node_id == "peer-a":
        assert peers == {"peer-b"}
        assert stopped == ["uses-a"]
    else:
        assert peers == set()
        assert stopped == ["uses-a", "uses-b"]


@pytest.mark.parametrize("status", [409, 503])
def test_forget_member_does_not_unpair_when_local_teardown_fails(monkeypatch, status):
    from fastapi import HTTPException
    from omlx.cluster import pairing_routes

    removed = []
    manager = SimpleNamespace(
        node_id="self",
        paired_devices=lambda: [{"node_id": "offline"}],
        unpair=removed.append,
    )
    deployment = SimpleNamespace(
        deployment_id="model", hosts=[SimpleNamespace(node_id="offline")]
    )

    async def stop(*args, **kwargs):
        raise HTTPException(status_code=status, detail="local teardown blocked")

    monkeypatch.setattr(pairing_routes, "_manager", lambda: manager)
    monkeypatch.setattr(
        routes,
        "get_cluster_registry",
        lambda: SimpleNamespace(list=lambda: [deployment]),
    )
    monkeypatch.setattr(routes, "deactivate_cluster_deployment", stop)
    app = FastAPI()
    app.include_router(routes.router)
    assert (
        TestClient(app).delete("/admin/api/cluster/forget?node_id=offline").status_code
        == status
    )
    assert not removed


def test_forget_member_maps_pairing_errors(monkeypatch):
    from omlx.cluster import pairing_routes
    from omlx.cluster.pairing import PairingStateError

    def unpair(node):
        raise PairingStateError("approval is already in progress")

    manager = SimpleNamespace(
        node_id="self", paired_devices=lambda: [{"node_id": "busy"}], unpair=unpair
    )
    monkeypatch.setattr(pairing_routes, "_manager", lambda: manager)
    monkeypatch.setattr(
        routes, "get_cluster_registry", lambda: SimpleNamespace(list=lambda: [])
    )
    app = FastAPI()
    app.include_router(routes.router)
    response = TestClient(app).delete("/admin/api/cluster/forget?node_id=busy")
    assert response.status_code == 404
    assert response.json()["detail"] == "approval is already in progress"


@pytest.mark.parametrize("node_count", [2, 4, 6])
def test_autoconfigure_remote_ssh_calls_scale_linearly_across_full_rdma_mesh(
    monkeypatch, node_count
):
    import json
    import shlex
    import subprocess
    import threading

    from omlx.cluster import transport

    hosts = ["127.0.0.1"] + [f"peer{i}.local" for i in range(1, node_count)]

    # Build a full Thunderbolt RDMA mesh where each pair (i, j) shares a /30 subnet.
    ifconfig_by_host: dict[str, str] = {}
    ports_by_host: dict[str, str] = {}
    ibv_by_host: dict[str, str] = {}
    subnet_id = 1
    pair_ifaces: dict[str, list[tuple[str, str]]] = {h: [] for h in hosts}
    for i in range(node_count):
        for j in range(i + 1, node_count):
            iface_i = f"en{10 + j}"
            iface_j = f"en{10 + i}"
            pair_ifaces[hosts[i]].append((iface_i, f"10.50.{subnet_id}.1"))
            pair_ifaces[hosts[j]].append((iface_j, f"10.50.{subnet_id}.2"))
            subnet_id += 1

    for host in hosts:
        ifconfig_lines = []
        port_lines = []
        ibv_lines = ["device node_GUID"]
        for idx, (iface, ip) in enumerate(pair_ifaces[host], start=1):
            ifconfig_lines.append(
                f"{iface}: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n"
                f"    inet {ip} netmask 0xfffffffc broadcast 10.50.0.3\n"
            )
            port_lines.append(f"Hardware Port: Thunderbolt {idx}\nDevice: {iface}\n\n")
            ibv_lines.append(f"rdma_{iface} 0000{idx}")
        ifconfig_by_host[host] = "".join(ifconfig_lines)
        ports_by_host[host] = "".join(port_lines)
        ibv_by_host[host] = "\n".join(ibv_lines) + "\n"

    tb_json = json.dumps(
        {
            "SPThunderboltDataType": [
                {"receptacle_1_tag": {"current_speed_key": "Up to 120 Gb/s"}}
            ]
        }
    )

    class FakeConfig:
        class Host:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        @staticmethod
        def extract_connectivity(mlx_hosts, verbose=False):
            return mlx_hosts, {}

        @staticmethod
        def make_connectivity_matrix(mlx_hosts, _reverse):
            n = len(mlx_hosts)
            return [[i != j for j in range(n)] for i in range(n)]

    lock = threading.Lock()
    remote_ssh_calls: list[tuple[str, tuple[str, ...]]] = []

    def _probe_stdout(host: str, command_str: str) -> str:
        if "system_profiler" in command_str:
            return tb_json
        tokens = shlex.split(command_str)
        if len(tokens) >= 4:
            targets = json.loads(tokens[3])
            return json.dumps([{"ok": True} for _ in targets])
        return json.dumps(
            {
                "ifconfig": {"rc": 0, "out": ifconfig_by_host[host], "err": ""},
                "ports": {"rc": 0, "out": ports_by_host[host], "err": ""},
                "ibv": {"rc": 0, "out": ibv_by_host[host], "err": ""},
            }
        )

    def fake_run_ssh(ssh_target, *remote_args, **_kwargs):
        with lock:
            remote_ssh_calls.append((ssh_target, remote_args))
        return subprocess.CompletedProcess(
            ["ssh", ssh_target, *remote_args],
            0,
            _probe_stdout(ssh_target, " ".join(remote_args)),
            "",
        )

    def fake_local_run(argv, **_kwargs):
        command_str = shlex.join(argv)
        return subprocess.CompletedProcess(
            argv, 0, _probe_stdout("127.0.0.1", command_str), ""
        )

    monkeypatch.setattr(transport, "_import_mlx_config", lambda: FakeConfig)
    monkeypatch.setattr(transport, "run_ssh_command", fake_run_ssh)
    monkeypatch.setattr(transport.subprocess, "run", fake_local_run)

    payload = {
        "model_size_bytes": 40 * 1024**3,
        "layer_count": 32,
        "nodes": [
            {"node_id": f"node-{i}", "capacity_bytes": 64 * 1024**3}
            for i in range(node_count)
        ],
        "hosts": [
            {"node_id": f"node-{i}", "ssh": host, "ips": [f"10.0.0.{i + 1}"]}
            for i, host in enumerate(hosts)
        ],
        "detect_transports": True,
        "preflight": False,
        "auto_tune": False,
    }

    client = _client()
    first = client.post("/admin/api/cluster/autoconfigure", json=payload)
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["backend"] == "jaccl"
    assert body["activation"]["backend"] == "jaccl"
    assert body["fabric_ready"] is True

    # Each remote peer needs at most 3 SSH calls: TB speed, coalesced interfaces,
    # and batched reachability (3*(N-1): 3 for N=2, 9 for N=4, 15 for N=6).
    expected_max_calls = 3 * (node_count - 1)
    assert len(remote_ssh_calls) == expected_max_calls

    # Freshness invariant: a second independent HTTP request probes fresh.
    remote_ssh_calls.clear()
    second = client.post("/admin/api/cluster/autoconfigure", json=payload)
    assert second.status_code == 200, second.text
    assert len(remote_ssh_calls) == expected_max_calls


def test_autoconfigure_host_reordering_does_not_reprobe_hosts_or_links(monkeypatch):
    hosts = {
        "127.0.0.1": _interfaces(
            "127.0.0.1",
            [("en4", "10.0.1.1", 30), ("en5", "10.0.2.1", 30)],
            rdma={"en4", "en5"},
        ),
        "studio.local": _interfaces(
            "studio.local",
            [("en4", "10.0.1.2", 30), ("en5", "10.0.3.2", 30)],
            rdma={"en4", "en5"},
        ),
        "mini.local": _interfaces(
            "mini.local",
            [("en4", "10.0.2.3", 30), ("en5", "10.0.3.3", 30)],
            rdma={"en4", "en5"},
        ),
    }
    probe_calls: list[str] = []
    verify_calls: list[tuple[str, str]] = []

    def fake_probe(host: str):
        probe_calls.append(host)
        return hosts[host]

    def fake_verify(link):
        verify_calls.append((link.source.host, link.peer.host))
        return True, link.reason

    monkeypatch.setattr(routes, "probe_host_interfaces", fake_probe)
    monkeypatch.setattr(routes, "verify_link_reachability", fake_verify)
    monkeypatch.setattr(routes, "detect_cluster_transports", lambda _hosts: _no_links())
    monkeypatch.setattr(
        routes,
        "order_hosts_for_topology",
        lambda host_list, *_args, **_kwargs: SimpleNamespace(
            hosts=("127.0.0.1", "mini.local", "studio.local"),
            warnings=(),
            reason="reordered for topology",
        ),
    )

    response = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_size_bytes": 40 * 1024**3,
            "layer_count": 32,
            "nodes": [
                {"node_id": f"node-{i}", "capacity_bytes": 64 * 1024**3}
                for i in range(3)
            ],
            "hosts": [
                {"node_id": "node-0", "ssh": "127.0.0.1", "ips": ["10.0.1.1"]},
                {"node_id": "node-1", "ssh": "studio.local", "ips": ["10.0.1.2"]},
                {"node_id": "node-2", "ssh": "mini.local", "ips": ["10.0.2.3"]},
            ],
            "preflight": False,
            "auto_tune": False,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert [h["ssh"] for h in body["activation"]["hosts"]] == [
        "127.0.0.1",
        "mini.local",
        "studio.local",
    ]
    assert body["activation"]["backend"] == "jaccl"
    # Every host was probed once and every unique unordered pair verified once,
    # even though _resolve_fabric ran a second time for the reordered hosts.
    assert sorted(probe_calls) == sorted(hosts)
    assert len(probe_calls) == 3
    assert len(verify_calls) == 3


def test_autoconfigure_probes_remote_hosts_in_parallel_with_bounded_concurrency(
    monkeypatch,
):
    import threading

    active = 0
    max_active = 0
    lock = threading.Lock()
    barrier = threading.Barrier(3, timeout=5.0)
    node_count = 10

    def fake_probe_remote(ssh: str):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        if ssh in {"peer1.local", "peer2.local", "peer3.local"}:
            barrier.wait()
        try:
            if ssh == "peer2.local":
                raise OSError("connection refused")
            return {"status": {"runtime": {"mlx_version": "0.32.5"}}}
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(routes, "probe_remote_host", fake_probe_remote)

    response = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_size_bytes": 40 * 1024**3,
            "layer_count": 32,
            "nodes": [
                {"node_id": f"node-{i}", "capacity_bytes": 64 * 1024**3}
                for i in range(node_count)
            ],
            "hosts": [
                {
                    "node_id": f"node-{i}",
                    "ssh": "127.0.0.1" if i == 0 else f"peer{i}.local",
                    "ips": [f"10.0.0.{i + 1}"],
                }
                for i in range(node_count)
            ],
            "detect_transports": False,
            "preflight": True,
            "auto_tune": False,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert 3 <= max_active <= routes._MAX_CLUSTER_PROBE_WORKERS
    unreachable = [
        issue for issue in body["preflight_issues"] if issue["kind"] == "unreachable"
    ]
    assert [issue["node_id"] for issue in unreachable] == ["node-2"]


def test_autoconfigure_batched_reachability_isolates_unreachable_peer_link(monkeypatch):
    import json
    import subprocess

    from omlx.cluster import transport

    hosts = {
        "127.0.0.1": _interfaces(
            "127.0.0.1",
            [("en4", "10.0.1.1", 30), ("en5", "10.0.2.1", 30)],
            rdma={"en4", "en5"},
        ),
        "healthy.local": _interfaces(
            "healthy.local",
            [("en4", "10.0.1.2", 30), ("en5", "10.0.3.2", 30)],
            rdma={"en4", "en5"},
        ),
        "broken.local": _interfaces(
            "broken.local",
            [("en4", "10.0.2.2", 30), ("en5", "10.0.3.3", 30)],
            rdma={"en4", "en5"},
        ),
    }
    monkeypatch.setattr(routes, "probe_host_interfaces", lambda host: hosts[host])
    monkeypatch.setattr(routes, "detect_cluster_transports", lambda _hosts: _no_links())

    def fake_link_command(ssh_hostname, command, *, timeout=8):
        targets = json.loads(command[3])
        if ssh_hostname == "broken.local":
            return subprocess.CompletedProcess(
                list(command), 255, "", "ssh: connect to host broken.local: timed out"
            )
        results = []
        for _iface, _src, dst in targets:
            if dst in {"10.0.2.2", "10.0.3.3"}:
                results.append({"ok": False, "kind": "ping"})
            else:
                results.append({"ok": True})
        return subprocess.CompletedProcess(list(command), 0, json.dumps(results), "")

    monkeypatch.setattr(transport, "_run_link_command", fake_link_command)

    response = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_size_bytes": 40 * 1024**3,
            "layer_count": 32,
            "nodes": [
                {"node_id": f"node-{i}", "capacity_bytes": 64 * 1024**3}
                for i in range(3)
            ],
            "hosts": [
                {"node_id": "node-0", "ssh": "127.0.0.1", "ips": ["10.0.1.1"]},
                {"node_id": "node-1", "ssh": "healthy.local", "ips": ["10.0.1.2"]},
                {"node_id": "node-2", "ssh": "broken.local", "ips": ["10.0.2.2"]},
            ],
            "detect_transports": True,
            "preflight": False,
            "auto_tune": False,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["fabric_ready"] is False
    assert body["ready_to_activate"] is False
    assert "broken.local" in body["fabric_blocker"]
    assert "no usable route" in body["fabric_blocker"]
    # Healthy pair (127.0.0.1 <-> healthy.local) still resolved cleanly.
    fabric_hosts = {entry["host"]: entry for entry in body["fabric"]["hosts"]}
    assert fabric_hosts["127.0.0.1"]["ips"] == ["10.0.1.1"]
    assert fabric_hosts["healthy.local"]["ips"] == ["10.0.1.2"]
    assert fabric_hosts["broken.local"]["ips"] == []


def _setup_confinement_dirs(tmp_path, monkeypatch):
    """Create configured models_dir, a valid model, an outside canary, and a symlink escape."""
    models_dir = tmp_path / "models"
    valid_model = models_dir / "valid-model"
    valid_model.mkdir(parents=True)
    outside_canary = tmp_path / "outside-canary"
    outside_canary.mkdir(parents=True)
    symlink_escape = models_dir / "escape-link"
    symlink_escape.symlink_to(outside_canary)

    monkeypatch.setattr(routes, "_get_model_dirs", lambda: [models_dir])
    monkeypatch.setattr(routes, "_get_settings_manager", None)
    return models_dir, valid_model, outside_canary, symlink_escape


def _stub_cluster_layout(path: str):
    from omlx.cluster.planner import ModelLayout

    return ModelLayout(
        source=path,
        fixed_weight_bytes=1,
        layer_weight_bytes=(10, 10),
        supports_pipeline=True,
    )


@pytest.mark.parametrize(
    "case",
    ["outside", "traversal", "symlink", "root"],
)
def test_autoconfigure_rejects_unconfined_local_model_path(tmp_path, monkeypatch, case):
    models_dir, _valid, outside_canary, symlink_escape = _setup_confinement_dirs(
        tmp_path, monkeypatch
    )
    inspected: list[str] = []
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: inspected.append(path) or _stub_cluster_layout(path),
    )

    candidate = {
        "outside": str(outside_canary),
        "traversal": str(models_dir / "sub" / ".." / ".." / "outside-canary"),
        "symlink": str(symlink_escape),
        "root": str(models_dir),
    }[case]

    response = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_path": candidate,
            "nodes": [{"node_id": "node-0", "capacity_bytes": 64 * 1024**3}],
            "hosts": [],
            "detect_transports": False,
            "preflight": False,
            "auto_tune": False,
        },
    )

    assert response.status_code == 400
    assert inspected == []
    if case == "symlink":
        assert str(outside_canary) not in response.json()["detail"]


def test_autoconfigure_rejects_unconfined_local_path_map(tmp_path, monkeypatch):
    _models_dir, valid_model, outside_canary, _symlink = _setup_confinement_dirs(
        tmp_path, monkeypatch
    )
    inspected: list[str] = []
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: inspected.append(path) or _stub_cluster_layout(path),
    )

    response = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_path": str(valid_model),
            "nodes": [
                {"node_id": "local", "capacity_bytes": 64 * 1024**3},
                {"node_id": "peer", "capacity_bytes": 64 * 1024**3},
            ],
            "hosts": [
                {"node_id": "local", "ssh": "127.0.0.1", "ips": ["10.0.0.1"]},
                {"node_id": "peer", "ssh": "studio.local", "ips": ["10.0.0.2"]},
            ],
            "path_map": {
                "local": str(outside_canary),
                "peer": "/Volumes/RemoteSSD/models/qwen",
            },
            "detect_transports": False,
            "preflight": False,
            "auto_tune": False,
        },
    )

    assert response.status_code == 400
    assert inspected == []


def test_cluster_endpoints_fail_closed_when_model_dirs_unavailable(
    tmp_path, monkeypatch
):
    valid_model = tmp_path / "models" / "valid-model"
    valid_model.mkdir(parents=True)
    monkeypatch.setattr(routes, "_get_model_dirs", None)
    monkeypatch.setattr(routes, "_get_engine_pool", None)
    monkeypatch.setattr(routes, "_get_settings_manager", None)

    response = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_path": str(valid_model),
            "nodes": [{"node_id": "node-0", "capacity_bytes": 64 * 1024**3}],
            "hosts": [],
            "detect_transports": False,
            "preflight": False,
            "auto_tune": False,
        },
    )

    assert response.status_code == 400


def test_cluster_endpoints_accept_valid_local_and_remote_peer_paths(
    tmp_path, monkeypatch
):
    _models_dir, valid_model, _outside, _symlink = _setup_confinement_dirs(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(routes, "inspect_safetensors_layout", _stub_cluster_layout)
    monkeypatch.setattr(routes, "_staging_for", lambda *_args: {"ready": True})

    # Local model inside configured model_dirs with remote peer path_map entry.
    local_resp = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_path": str(valid_model),
            "nodes": [
                {"node_id": "local", "capacity_bytes": 64 * 1024**3},
                {"node_id": "peer", "capacity_bytes": 64 * 1024**3},
            ],
            "hosts": [
                {"node_id": "local", "ssh": "127.0.0.1", "ips": ["10.0.0.1"]},
                {"node_id": "peer", "ssh": "studio.local", "ips": ["10.0.0.2"]},
            ],
            "path_map": {
                "local": str(valid_model),
                "peer": "/Volumes/RemoteSSD/models/qwen",
            },
            "detect_transports": False,
            "preflight": False,
            "auto_tune": False,
        },
    )
    assert local_resp.status_code == 200, local_resp.text

    # Remote model_source outside coordinator model_dirs continues to work.
    remote_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        routes,
        "remote_model_layout",
        lambda ssh, path, **_kw: remote_calls.append((ssh, path))
        or _stub_cluster_layout(path),
    )
    remote_resp = _client().post(
        "/admin/api/cluster/autoconfigure",
        json={
            "model_path": "/Volumes/RemoteSSD/models/qwen",
            "model_source": "studio.local",
            "nodes": [
                {"node_id": "local", "capacity_bytes": 64 * 1024**3},
                {"node_id": "peer", "capacity_bytes": 64 * 1024**3},
            ],
            "hosts": [
                {"node_id": "local", "ssh": "127.0.0.1", "ips": ["10.0.0.1"]},
                {"node_id": "peer", "ssh": "studio.local", "ips": ["10.0.0.2"]},
            ],
            "path_map": {"peer": "/Volumes/RemoteSSD/models/qwen"},
            "detect_transports": False,
            "preflight": False,
            "auto_tune": False,
        },
    )
    assert remote_resp.status_code == 200, remote_resp.text
    assert remote_calls == [("studio.local", "/Volumes/RemoteSSD/models/qwen")]


@pytest.mark.parametrize(
    "endpoint,extra",
    [
        ("/admin/api/cluster/deployments", {"approved_placement": "0" * 16}),
        ("/admin/api/cluster/replan", {}),
        ("/admin/api/cluster/replan", {"approved_placement": "0" * 16}),
        ("/admin/api/cluster/stage", {"_wrap_stage": True}),
    ],
)
@pytest.mark.parametrize(
    "attack",
    ["outside", "traversal", "symlink", "local_path_map"],
)
def test_deployment_replan_and_stage_reject_unconfined_paths_before_planning(
    tmp_path, monkeypatch, endpoint, extra, attack
):
    from omlx.cluster.registry import configure_cluster_registry

    models_dir, valid_model, outside_canary, symlink_escape = _setup_confinement_dirs(
        tmp_path, monkeypatch
    )
    configure_cluster_registry(tmp_path / "registry.json")
    inspected: list[str] = []
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: inspected.append(path) or _stub_cluster_layout(path),
    )

    model_path = {
        "outside": str(outside_canary),
        "traversal": str(models_dir / "sub" / ".." / ".." / "outside-canary"),
        "symlink": str(symlink_escape),
        "local_path_map": str(valid_model),
    }[attack]
    path_map = {"local": str(outside_canary)} if attack == "local_path_map" else None

    body = {
        "model_path": model_path,
        "backend": "ring",
        "auto_tune": False,
        "nodes": [
            {"node_id": "local", "capacity_bytes": 100, "reserve_bytes": 10},
            {"node_id": "peer", "capacity_bytes": 100, "reserve_bytes": 10},
        ],
        "hosts": [
            {"node_id": "local", "ssh": "127.0.0.1", "ips": ["10.0.0.1"]},
            {"node_id": "peer", "ssh": "studio.local", "ips": ["10.0.0.2"]},
        ],
    }
    if path_map is not None:
        body["path_map"] = path_map

    if extra.get("_wrap_stage"):
        payload = {"activation": body | {"approved_placement": "0" * 16}}
    else:
        payload = body | extra

    response = _client().post(endpoint, json=payload)

    assert response.status_code == 400, response.text
    assert inspected == []


def test_staging_for_and_run_staging_job_reject_unconfined_paths(tmp_path, monkeypatch):
    from omlx.cluster.deployment import ClusterDeployment, ClusterHost
    from omlx.cluster.planner import PipelineAssignment

    _models_dir, valid_model, outside_canary, _symlink = _setup_confinement_dirs(
        tmp_path, monkeypatch
    )
    stage_calls: list[str] = []
    monkeypatch.setattr(
        routes,
        "stage_manifest",
        lambda *args, **kwargs: stage_calls.append("called") or {"ready": True},
    )

    choice = SimpleNamespace(plan=SimpleNamespace(assignments=()))
    bad_source_req = routes.ClusterAutoconfigureRequest(
        model_path=str(outside_canary),
        nodes=[{"node_id": "local", "capacity_bytes": 64 * 1024**3}],
    )
    res1 = routes._staging_for(bad_source_req, choice)
    assert res1 is not None and res1["ready"] is False
    assert stage_calls == []

    bad_map_req = routes.ClusterAutoconfigureRequest(
        model_path=str(valid_model),
        nodes=[{"node_id": "local", "capacity_bytes": 64 * 1024**3}],
        hosts=[{"node_id": "local", "ssh": "127.0.0.1", "ips": ["10.0.0.1"]}],
        path_map={"local": str(outside_canary)},
    )
    res2 = routes._staging_for(bad_map_req, choice)
    assert res2 is not None and res2["ready"] is False
    assert stage_calls == []

    # _run_staging_job must fail before reading an unconfined local destination.
    monkeypatch.setattr(
        routes,
        "model_staging_inventory",
        lambda _path: {"sidecars": {}},
    )
    monkeypatch.setattr(routes, "index_shards", lambda _path: ())
    job_id = "a" * 24
    routes._record_staging_job(
        {
            "job_id": job_id,
            "status": "queued",
            "ready": False,
            "model_path": str(valid_model),
            "created_at": 0.0,
            "updated_at": 0.0,
            "error": "",
            "nodes": {"local": {"node_id": "local", "status": "queued"}},
        }
    )
    deployment = ClusterDeployment(
        deployment_id="dep-test",
        model=str(valid_model),
        backend="ring",
        hosts=(
            ClusterHost(node_id="local", ssh="127.0.0.1", ips=("10.0.0.1",)),
            ClusterHost(node_id="peer", ssh="studio.local", ips=("10.0.0.2",)),
        ),
        assignments=(
            PipelineAssignment(
                rank=0,
                node_id="local",
                start_layer=0,
                end_layer=1,
                layer_weight_bytes=10,
                fixed_weight_bytes=1,
                reserve_bytes=10,
                capacity_bytes=100,
            ),
            PipelineAssignment(
                rank=1,
                node_id="peer",
                start_layer=1,
                end_layer=2,
                layer_weight_bytes=10,
                fixed_weight_bytes=0,
                reserve_bytes=10,
                capacity_bytes=100,
            ),
        ),
        plan_hash="0" * 64,
        path_map={"local": str(outside_canary)},
    )
    routes._run_staging_job(job_id, deployment, source_host="127.0.0.1", parallel=1)
    snapshot = routes._staging_job_snapshot(job_id)
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert snapshot["ready"] is False
    assert "not found within configured model directories" in snapshot["error"]


def test_run_staging_job_stages_peers_concurrently_with_bounded_streams(
    tmp_path, monkeypatch
):
    from omlx.cluster.deployment import ClusterDeployment, ClusterHost
    from omlx.cluster.planner import PipelineAssignment
    from omlx.cluster.staging import ShardInfo, StagingResult

    _models_dir, valid_model, _outside_canary, _symlink = _setup_confinement_dirs(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        routes,
        "model_staging_inventory",
        lambda _path: {"sidecars": {"config.json": 2}},
    )
    monkeypatch.setattr(
        routes,
        "index_shards",
        lambda _path: (
            ShardInfo("model-00000.safetensors", 100, frozenset(range(18)), True),
        ),
    )
    monkeypatch.setattr(routes, "remote_model_dir", lambda _ssh, path: path)
    monkeypatch.setattr(routes, "remote_file_sizes", lambda _ssh, _path: {})
    monkeypatch.setattr(routes, "fabric_transfer_address", lambda _ssh, ips: ips[0])

    remote_count = 8
    barrier = threading.Barrier(4, timeout=2.0)
    seen_parallels: list[int] = []
    lock = threading.Lock()

    def fake_stage(plan, *, parallel, expected_sizes, **_kwargs):
        with lock:
            seen_parallels.append(parallel)
        if plan.node_id in {"peer-1", "peer-2", "peer-3", "peer-4"}:
            barrier.wait()
        return StagingResult(
            node_id=plan.node_id,
            copied=tuple(expected_sizes),
            bytes_copied=sum(expected_sizes.values()),
            seconds=0.1,
        )

    monkeypatch.setattr(routes, "stage_files_from_source", fake_stage)

    hosts = (
        ClusterHost(node_id="local", ssh="127.0.0.1", ips=("10.0.0.1",)),
        *(
            ClusterHost(
                node_id=f"peer-{idx}",
                ssh=f"peer-{idx}.local",
                ips=(f"10.0.0.{idx + 1}",),
            )
            for idx in range(1, remote_count + 1)
        ),
    )
    assignments = (
        PipelineAssignment(
            rank=0,
            node_id="local",
            start_layer=0,
            end_layer=2,
            layer_weight_bytes=10,
            fixed_weight_bytes=1,
            reserve_bytes=10,
            capacity_bytes=100,
        ),
        *(
            PipelineAssignment(
                rank=idx,
                node_id=f"peer-{idx}",
                start_layer=idx * 2,
                end_layer=(idx + 1) * 2,
                layer_weight_bytes=10,
                fixed_weight_bytes=0,
                reserve_bytes=10,
                capacity_bytes=100,
            )
            for idx in range(1, remote_count + 1)
        ),
    )
    job_id = "b" * 24
    routes._record_staging_job(
        {
            "job_id": job_id,
            "status": "queued",
            "ready": False,
            "model_path": str(valid_model),
            "created_at": 0.0,
            "updated_at": 0.0,
            "error": "",
            "nodes": {
                a.node_id: {
                    "node_id": a.node_id,
                    "rank": a.rank,
                    "status": "queued",
                    "files_total": 0,
                    "files_completed": 0,
                    "bytes_total": 0,
                    "bytes_completed": 0,
                    "files": {},
                    "error": "",
                }
                for a in assignments
            },
        }
    )
    deployment = ClusterDeployment(
        deployment_id="dep-parallel",
        model=str(valid_model),
        backend="ring",
        hosts=hosts,
        assignments=assignments,
        plan_hash="0" * 64,
    )

    routes._run_staging_job(job_id, deployment, source_host="127.0.0.1", parallel=8)
    snapshot = routes._staging_job_snapshot(job_id)

    assert snapshot is not None
    assert snapshot["status"] == "completed"
    assert snapshot["ready"] is True
    assert all(node["status"] == "ready" for node in snapshot["nodes"].values())
    assert len(seen_parallels) == remote_count + 1
    max_allowed = routes._MAX_TOTAL_STAGING_STREAMS // routes._MAX_STAGING_PEER_WORKERS
    assert all(1 <= value <= max_allowed for value in seen_parallels)


def test_run_staging_job_isolates_peer_failures_and_reports_in_rank_order(
    tmp_path, monkeypatch
):
    from omlx.cluster.deployment import ClusterDeployment, ClusterHost
    from omlx.cluster.planner import PipelineAssignment
    from omlx.cluster.staging import InsufficientDiskError, ShardInfo, StagingResult

    _models_dir, valid_model, _outside_canary, _symlink = _setup_confinement_dirs(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        routes,
        "model_staging_inventory",
        lambda _path: {"sidecars": {"config.json": 2}},
    )
    monkeypatch.setattr(
        routes,
        "index_shards",
        lambda _path: (
            ShardInfo("model-00000.safetensors", 100, frozenset(range(10)), True),
        ),
    )
    monkeypatch.setattr(routes, "remote_model_dir", lambda _ssh, path: path)
    monkeypatch.setattr(routes, "remote_file_sizes", lambda _ssh, _path: {})
    monkeypatch.setattr(routes, "fabric_transfer_address", lambda _ssh, ips: ips[0])

    # Force rank 4 to fail before rank 2 raises, verifying rank-ordered reporting.
    rank4_failed = threading.Event()

    def fake_stage(plan, *, expected_sizes, **_kwargs):
        if plan.node_id == "peer-4":
            rank4_failed.set()
            return StagingResult(
                node_id=plan.node_id,
                failed=("model-00000.safetensors",),
            )
        if plan.node_id == "peer-2":
            assert rank4_failed.wait(timeout=2.0)
            raise InsufficientDiskError("disk full on peer-2")
        return StagingResult(
            node_id=plan.node_id,
            copied=tuple(expected_sizes),
            bytes_copied=sum(expected_sizes.values()),
            seconds=0.1,
        )

    monkeypatch.setattr(routes, "stage_files_from_source", fake_stage)

    hosts = (
        ClusterHost(node_id="local", ssh="127.0.0.1", ips=("10.0.0.1",)),
        ClusterHost(node_id="peer-1", ssh="peer-1.local", ips=("10.0.0.2",)),
        ClusterHost(node_id="peer-2", ssh="peer-2.local", ips=("10.0.0.3",)),
        ClusterHost(node_id="peer-3", ssh="peer-3.local", ips=("10.0.0.4",)),
        ClusterHost(node_id="peer-4", ssh="peer-4.local", ips=("10.0.0.5",)),
    )
    assignments = tuple(
        PipelineAssignment(
            rank=idx,
            node_id=host.node_id,
            start_layer=idx * 2,
            end_layer=(idx + 1) * 2,
            layer_weight_bytes=10,
            fixed_weight_bytes=1 if idx == 0 else 0,
            reserve_bytes=10,
            capacity_bytes=100,
        )
        for idx, host in enumerate(hosts)
    )
    job_id = "c" * 24
    routes._record_staging_job(
        {
            "job_id": job_id,
            "status": "queued",
            "ready": False,
            "model_path": str(valid_model),
            "created_at": 0.0,
            "updated_at": 0.0,
            "error": "",
            "nodes": {
                a.node_id: {
                    "node_id": a.node_id,
                    "rank": a.rank,
                    "status": "queued",
                    "files_total": 0,
                    "files_completed": 0,
                    "bytes_total": 0,
                    "bytes_completed": 0,
                    "files": {},
                    "error": "",
                }
                for a in assignments
            },
        }
    )
    deployment = ClusterDeployment(
        deployment_id="dep-fail-order",
        model=str(valid_model),
        backend="ring",
        hosts=hosts,
        assignments=assignments,
        plan_hash="0" * 64,
    )

    routes._run_staging_job(job_id, deployment, source_host="127.0.0.1", parallel=4)
    snapshot = routes._staging_job_snapshot(job_id)

    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert snapshot["ready"] is False
    assert snapshot["nodes"]["local"]["status"] == "ready"
    assert snapshot["nodes"]["peer-1"]["status"] == "ready"
    assert snapshot["nodes"]["peer-3"]["status"] == "ready"
    assert snapshot["nodes"]["peer-2"]["status"] == "failed"
    assert "disk full on peer-2" in snapshot["nodes"]["peer-2"]["error"]
    assert snapshot["nodes"]["peer-4"]["status"] == "failed"
    assert "model-00000.safetensors" in snapshot["nodes"]["peer-4"]["error"]
    assert snapshot["error"] == "Model staging failed on peer-2, peer-4"
