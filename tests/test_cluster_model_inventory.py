# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from types import SimpleNamespace

from omlx.cluster import model_inventory
from omlx.cluster.model_inventory import (
    engine_pool_model_inventory,
    merge_model_inventories,
    remote_model_inventory,
)
from omlx.cluster.planner import ModelLayout
from omlx.cluster.staging import DEFAULT_REMOTE_PYTHON


def _model(
    *,
    size: int,
    path: str,
    model_id: str = "MiniMax-M3-4bit",
    model_type: str = "vlm",
):
    return {
        "id": model_id,
        "display_name": f"mlx-community/{model_id}",
        "model_path": path,
        "model_type": model_type,
        "config_model_type": "minimax_m3_vl",
        "estimated_size": size,
        "model_context_length": 1_048_576,
        "source_repo_id": f"mlx-community/{model_id}",
    }


def test_a_shared_model_is_listed_once_with_every_location():
    local = _model(size=62, path="/Users/omlx/.omlx/models/MiniMax-M3-4bit")
    studio = _model(size=236, path="/Users/omlx/.omlx/models/MiniMax-M3-4bit")

    [merged] = merge_model_inventories(
        [
            ("MacBook Pro", "127.0.0.1", [local]),
            ("Mac Studio", "studio", [studio]),
        ]
    )

    assert merged["location_count"] == 2
    assert [item["node_id"] for item in merged["locations"]] == [
        "MacBook Pro",
        "Mac Studio",
    ]
    assert merged["model_source"] == "studio"
    assert merged["source_node_id"] == "Mac Studio"
    assert merged["estimated_size"] == 236


def test_an_equal_complete_local_copy_is_preferred_over_ssh():
    model = _model(size=236, path="/models/m")

    [merged] = merge_model_inventories(
        [
            ("Studio", "studio", [model]),
            ("MacBook", "127.0.0.1", [model]),
        ]
    )

    assert merged["model_source"] == "127.0.0.1"


def test_remote_inventory_runs_the_peers_own_discovery(monkeypatch):
    captured = {}

    def fake_run(host, snippet, argument, **kwargs):
        captured.update(host=host, snippet=snippet, argument=argument, kwargs=kwargs)
        return [
            {
                "model_id": "m",
                "model_path": "/models/m",
                "model_type": "llm",
                "engine_type": "batched",
                "estimated_size": 10,
                "config_model_type": "llama",
            },
            {
                "model_id": "embed",
                "model_path": "/models/embed",
                "model_type": "embedding",
                "engine_type": "embedding",
                "estimated_size": 2,
            },
        ]

    monkeypatch.setattr(model_inventory, "run_remote_python", fake_run)

    models = remote_model_inventory("studio")

    assert [item["id"] for item in models] == ["m"]
    assert captured["host"] == "studio"
    assert "discover_models_from_dirs" in captured["snippet"]
    assert "GlobalSettings.load" in captured["snippet"]


def test_local_pool_inventory_keeps_vlms_for_cluster_compatibility():
    class Pool:
        def get_status(self):
            return {
                "models": [
                    {
                        "id": "m3",
                        "model_path": "/models/m3",
                        "model_type": "vlm",
                        "config_model_type": "minimax_m3_vl",
                        "estimated_size": 236,
                    },
                    {
                        "id": "embed",
                        "model_path": "/models/embed",
                        "model_type": "embedding",
                        "estimated_size": 2,
                    },
                    {
                        "id": "Q-UD-Q4_K_M",
                        "model_path": "/base/gguf/Q-UD-Q4_K_M-0123",
                        "model_type": "vlm",
                        "model_format": "gguf",
                        "estimated_size": 17,
                    },
                ]
            }

    models = engine_pool_model_inventory(Pool())

    assert [item["id"] for item in models] == ["m3"]


def _client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from omlx.cluster.routes import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_cluster_inventory_endpoint_unions_local_and_peer_models(monkeypatch):
    from omlx.cluster import routes

    class Pool:
        def get_status(self):
            return {"models": [_model(size=62, path="/models/m3")]}

    monkeypatch.setattr(routes, "_get_engine_pool", lambda: Pool())
    monkeypatch.setattr(
        routes,
        "remote_model_inventory",
        lambda host, *, python_executable: [
            _model(size=236, path="/models/m3")
        ],
    )

    response = _client().post(
        "/admin/api/cluster/models",
        json={
            "hosts": [
                {"node_id": "MacBook", "ssh": "127.0.0.1"},
                {
                    "node_id": "Mac Studio",
                    "ssh": "studio",
                    "python_executable": "/opt/omlx/bin/python",
                },
            ]
        },
    )

    assert response.status_code == 200
    [model] = response.json()["models"]
    assert model["model_source"] == "studio"
    assert model["python_executable"] == "/opt/omlx/bin/python"
    assert model["location_count"] == 2


def test_cluster_inventory_reads_a_peer_without_a_probed_python(monkeypatch):
    from omlx.cluster import routes

    class Pool:
        def get_status(self):
            return {"models": []}

    commands = []

    def ssh(argv, **kwargs):
        commands.append(argv[-1])
        payload = [
            {
                "model_id": "m3",
                "model_path": "/models/m3",
                "model_type": "vlm",
                "estimated_size": 236,
            }
        ]
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(routes, "_get_engine_pool", lambda: Pool())
    monkeypatch.setattr(subprocess, "run", ssh)

    response = _client().post(
        "/admin/api/cluster/models",
        json={
            "hosts": [
                {"node_id": "MacBook", "ssh": "127.0.0.1"},
                {"node_id": "Mac Studio", "ssh": "studio"},
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["errors"] == []
    assert [model["id"] for model in response.json()["models"]] == ["m3"]
    assert commands[0].startswith(f"{DEFAULT_REMOTE_PYTHON} -c ")


def test_catalogue_measures_a_peer_owned_model_on_the_peer(monkeypatch):
    from omlx.cluster import planner

    asked = {}

    def fake_run(ssh_target, snippet, argument, **kwargs):
        assert snippet == planner._REMOTE_LAYOUT_BATCH_SNIPPET
        paths = json.loads(argument)
        asked.update(
            host=ssh_target,
            paths=paths,
            python=kwargs["python_executable"],
        )
        return {
            path: {
                "ok": True,
                "layout": ModelLayout(
                    source=path,
                    fixed_weight_bytes=0,
                    layer_weight_bytes=(1024,) * 8,
                    supports_pipeline=True,
                    kv_bytes_per_token_per_layer=128,
                ).to_dict(),
            }
            for path in paths
        }

    monkeypatch.setattr(planner, "run_remote_python", fake_run)
    response = _client().post(
        "/admin/api/cluster/catalogue",
        json={
            "nodes": [
                {
                    "node_id": "MacBook",
                    "capacity_bytes": 1 << 30,
                    "reserve_bytes": 1 << 20,
                },
                {
                    "node_id": "Studio",
                    "capacity_bytes": 1 << 30,
                    "reserve_bytes": 1 << 20,
                },
            ],
            "models": [
                {
                    "id": "m3",
                    "model_path": "/models/m3",
                    "model_source": "studio",
                    "model_source_python": "/opt/omlx/bin/python",
                    "source_node_id": "Studio",
                    "model_context_length": 262144,
                }
            ],
        },
    )

    assert response.status_code == 200
    assert asked == {
        "host": "studio",
        "paths": ["/models/m3"],
        "python": "/opt/omlx/bin/python",
    }
    assert response.json()["models"][0]["model_source"] == "studio"
    assert response.json()["models"][0]["fits"] is True


def test_plan_carries_the_selected_model_holder_to_remote_measurement(monkeypatch):
    from omlx.cluster import planner, routes

    asked = {}

    def fake_run(ssh_target, snippet, argument, **kwargs):
        assert snippet == planner._REMOTE_LAYOUT_SNIPPET
        asked.update(
            host=ssh_target,
            path=argument,
            python=kwargs["python_executable"],
        )
        return ModelLayout(
            source=argument,
            fixed_weight_bytes=0,
            layer_weight_bytes=(1024,) * 8,
            supports_pipeline=True,
        ).to_dict()

    monkeypatch.setattr(planner, "run_remote_python", fake_run)
    routes._create_cluster_plan(
        routes.ClusterPlanRequest(
            model_path="/models/m3",
            model_source="studio",
            model_source_python="/opt/omlx/bin/python",
            nodes=[
                {"node_id": "MacBook", "capacity_bytes": 1 << 30},
                {"node_id": "Studio", "capacity_bytes": 1 << 30},
            ],
        )
    )

    assert asked == {
        "host": "studio",
        "path": "/models/m3",
        "python": "/opt/omlx/bin/python",
    }


def _write_complete_local_model(root, *, layers: int = 4):
    import struct

    root.mkdir(parents=True, exist_ok=True)
    for layer in range(layers):
        header = {
            f"model.layers.{layer}.self_attn.q_proj.weight": {
                "dtype": "F16",
                "shape": [8, 8],
                "data_offsets": [0, 128],
            }
        }
        blob = json.dumps(header).encode()
        (root / f"model-{layer:05d}.safetensors").write_bytes(
            struct.pack("<Q", len(blob)) + blob + b"\0" * 128
        )
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": layers,
                "hidden_size": 64,
                "num_attention_heads": 8,
            }
        )
    )
    return root


def test_catalogue_batches_remote_layouts_per_host_group_and_preserves_schema(
    monkeypatch, tmp_path
):
    import threading

    from omlx.cluster import planner, routes

    local_dir = _write_complete_local_model(tmp_path / "local-model", layers=4)
    monkeypatch.setattr(routes, "_get_model_dirs", lambda: [tmp_path])
    calls = []
    calls_lock = threading.Lock()

    layouts_by_path = {
        "/models/a-large": ModelLayout(
            source="/models/a-large",
            fixed_weight_bytes=0,
            layer_weight_bytes=(4096,) * 8,
            supports_pipeline=True,
            kv_bytes_per_token_per_layer=128,
        ),
        "/models/a-small": ModelLayout(
            source="/models/a-small",
            fixed_weight_bytes=0,
            layer_weight_bytes=(2048,) * 8,
            supports_pipeline=True,
            kv_bytes_per_token_per_layer=128,
        ),
        "/models/a-alt": ModelLayout(
            source="/models/a-alt",
            fixed_weight_bytes=0,
            layer_weight_bytes=(3072,) * 8,
            supports_pipeline=True,
            kv_bytes_per_token_per_layer=128,
        ),
        "/models/b-ok": ModelLayout(
            source="/models/b-ok",
            fixed_weight_bytes=0,
            layer_weight_bytes=(1024,) * 8,
            supports_pipeline=True,
            kv_bytes_per_token_per_layer=128,
        ),
    }

    def fake_run(ssh_target, snippet, argument, **kwargs):
        assert snippet == planner._REMOTE_LAYOUT_BATCH_SNIPPET
        paths = json.loads(argument)
        with calls_lock:
            calls.append((ssh_target, kwargs["python_executable"], paths))
        payload = {}
        for path in paths:
            if path in layouts_by_path:
                payload[path] = {"ok": True, "layout": layouts_by_path[path].to_dict()}
            else:
                payload[path] = {"ok": False, "error": "missing shard"}
        return payload

    monkeypatch.setattr(planner, "run_remote_python", fake_run)

    request_body = {
        "nodes": [
            {
                "node_id": "MacBook",
                "capacity_bytes": 1 << 30,
                "reserve_bytes": 1 << 20,
            },
            {
                "node_id": "Studio",
                "capacity_bytes": 1 << 30,
                "reserve_bytes": 1 << 20,
            },
        ],
        "models": [
            {
                "id": "local-m",
                "model_path": str(local_dir),
                "model_source": "127.0.0.1",
                "source_node_id": "MacBook",
            },
            {
                "id": "a-large",
                "model_path": "/models/a-large",
                "model_source": "studio-a",
                "source_node_id": "StudioA",
            },
            {
                "id": "a-large-dup",
                "model_path": "/models/a-large",
                "model_source": "studio-a",
                "source_node_id": "StudioA",
            },
            {
                "id": "a-small",
                "model_path": "/models/a-small",
                "model_source": "studio-a",
                "source_node_id": "StudioA",
            },
            {
                "id": "a-alt",
                "model_path": "/models/a-alt",
                "model_source": "studio-a",
                "model_source_python": "/opt/alt/bin/python",
                "source_node_id": "StudioA",
            },
            {
                "id": "b-ok",
                "model_path": "/models/b-ok",
                "model_source": "studio-b",
                "source_node_id": "StudioB",
            },
            {
                "id": "b-broken",
                "model_path": "/models/b-broken",
                "model_source": "studio-b",
                "source_node_id": "StudioB",
            },
        ],
    }

    response = _client().post("/admin/api/cluster/catalogue", json=request_body)
    assert response.status_code == 200
    body = response.json()

    assert set(body) == {
        "cluster_capacity_bytes",
        "node_count",
        "models",
        "runnable_count",
        "largest_runnable",
    }
    assert body["node_count"] == 2
    assert body["runnable_count"] == 6
    assert len(body["models"]) == 7

    assert len(calls) == 3
    calls_by_group = {(host, py): paths for host, py, paths in calls}
    assert calls_by_group[("studio-a", DEFAULT_REMOTE_PYTHON)] == [
        "/models/a-large",
        "/models/a-small",
    ]
    assert calls_by_group[("studio-a", "/opt/alt/bin/python")] == ["/models/a-alt"]
    assert calls_by_group[("studio-b", DEFAULT_REMOTE_PYTHON)] == [
        "/models/b-ok",
        "/models/b-broken",
    ]

    runnable_ids = [row["model_id"] for row in body["models"] if row["fits"]]
    assert runnable_ids == [
        "a-large",
        "a-large-dup",
        "a-alt",
        "a-small",
        "b-ok",
        "local-m",
    ]
    assert body["largest_runnable"]["model_id"] == "a-large"

    [rejected] = [row for row in body["models"] if not row["fits"]]
    assert rejected["model_id"] == "b-broken"
    assert rejected["failure_kind"] == "model_unreadable"
    assert "missing shard" in rejected["reason"]
    assert rejected["model_source"] == "studio-b"
    assert rejected["source_node_id"] == "StudioB"

    monkeypatch.setattr(
        planner,
        "inspect_safetensors_layout",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("expected local _LAYOUT_CACHE hit")
        ),
    )
    second = _client().post("/admin/api/cluster/catalogue", json=request_body)
    assert second.status_code == 200
    assert second.json()["runnable_count"] == 6


def test_catalogue_isolates_unreachable_peer_and_invalid_ssh_target(monkeypatch):
    import threading

    from omlx.cluster import planner

    calls = []
    calls_lock = threading.Lock()

    def fake_run(ssh_target, snippet, argument, **kwargs):
        paths = json.loads(argument)
        with calls_lock:
            calls.append((ssh_target, paths))
        if ssh_target == "peer-down":
            raise subprocess.TimeoutExpired("ssh", 600)
        return {
            path: {
                "ok": True,
                "layout": ModelLayout(
                    source=path,
                    fixed_weight_bytes=0,
                    layer_weight_bytes=(1024,) * 8,
                    supports_pipeline=True,
                    kv_bytes_per_token_per_layer=128,
                ).to_dict(),
            }
            for path in paths
        }

    monkeypatch.setattr(planner, "run_remote_python", fake_run)

    response = _client().post(
        "/admin/api/cluster/catalogue",
        json={
            "nodes": [
                {
                    "node_id": "MacBook",
                    "capacity_bytes": 1 << 30,
                    "reserve_bytes": 1 << 20,
                },
                {
                    "node_id": "Studio",
                    "capacity_bytes": 1 << 30,
                    "reserve_bytes": 1 << 20,
                },
            ],
            "models": [
                {
                    "id": "ok-1",
                    "model_path": "/models/ok-1",
                    "model_source": "peer-ok",
                    "source_node_id": "PeerOK",
                },
                {
                    "id": "down-1",
                    "model_path": "/models/down-1",
                    "model_source": "peer-down",
                    "source_node_id": "PeerDown",
                },
                {
                    "id": "down-2",
                    "model_path": "/models/down-2",
                    "model_source": "peer-down",
                    "source_node_id": "PeerDown",
                },
                {
                    "id": "bad-target",
                    "model_path": "/models/bad",
                    "model_source": "-oProxyCommand=id",
                    "source_node_id": "Bad",
                },
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    by_id = {row["model_id"]: row for row in body["models"]}
    assert by_id["ok-1"]["fits"] is True
    for failed_id in ("down-1", "down-2", "bad-target"):
        assert by_id[failed_id]["fits"] is False
        assert by_id[failed_id]["failure_kind"] == "model_unreadable"
    assert sorted(host for host, _ in calls) == ["peer-down", "peer-ok"]
