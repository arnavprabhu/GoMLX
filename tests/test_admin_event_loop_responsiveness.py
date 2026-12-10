# SPDX-License-Identifier: Apache-2.0
"""Regression tests for event-loop responsiveness and metadata caching across admin paths."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import struct
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import omlx.server  # noqa: F401 - ensure admin getters are initialized
from omlx.admin import routes as admin_routes
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.utils import hardware as hw_mod


def _write_safetensors_shard(path: Path, dtype: str = "BF16") -> None:
    header = json.dumps(
        {"weight": {"dtype": dtype, "shape": [1], "data_offsets": [0, 2]}}
    ).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00")


async def _measure_event_loop_lag_during(coro) -> float:
    """Run ``coro`` alongside a 1 ms event-loop heartbeat and return max excess stall (ms)."""
    stop = asyncio.Event()
    max_excess_ms = 0.0
    interval = 0.001

    async def heartbeat():
        nonlocal max_excess_ms
        while not stop.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(interval)
            excess_ms = (time.perf_counter() - t0 - interval) * 1000.0
            if excess_ms > max_excess_ms:
                max_excess_ms = excess_ms

    hb = asyncio.create_task(heartbeat())
    # Let the heartbeat task start before kicking off the workload.
    await asyncio.sleep(0.002)
    try:
        await coro
    finally:
        stop.set()
        await hb
    return max_excess_ms


class TestAdminMetadataCaching:
    """Verify caching and invalidation for device-info, stats, and models endpoints."""

    async def test_device_info_does_not_reinvoke_subprocess_after_warmup(self):
        def fake_run(cmd, **kwargs):
            if "machdep.cpu.brand_string" in cmd:
                return MagicMock(stdout="Apple M4 Max\n", returncode=0)
            if "hw.memsize" in cmd:
                return MagicMock(stdout=f"{128 * 1024**3}\n", returncode=0)
            if "SPDisplaysDataType" in cmd:
                return MagicMock(stdout="Total Number of Cores: 40\n", returncode=0)
            if "IOPlatformExpertDevice" in cmd:
                return MagicMock(
                    stdout='"IOPlatformUUID" = "DEVICE-UUID-999"\n', returncode=0
                )
            raise AssertionError(f"Unexpected subprocess command: {cmd}")

        with patch("subprocess.run", side_effect=fake_run) as mock_run:
            first = await admin_routes.get_device_info(is_admin=True)
            assert mock_run.call_count == 4
            assert first["chip_name"] == "M4"
            assert first["chip_variant"] == "Max"
            assert first["memory_gb"] == 128
            assert first["gpu_cores"] == 40
            assert first["owner_hash"] is not None

            second = await admin_routes.get_device_info(is_admin=True)
            assert second == first
            assert mock_run.call_count == 4

    async def test_stats_does_not_reinvoke_importlib_metadata_after_warmup(self):
        fake_dist = MagicMock()
        fake_dist.version = "0.32.5"
        fake_dist.read_text.return_value = None

        metrics = MagicMock()
        metrics.get_snapshot.return_value = {"requests": 1}

        with (
            patch("omlx.server_metrics.get_server_metrics", return_value=metrics),
            patch.object(admin_routes, "_get_global_settings", return_value=None),
            patch.object(admin_routes, "_build_active_models_data", return_value=[]),
            patch.object(
                importlib.metadata, "distribution", return_value=fake_dist
            ) as mock_dist,
        ):
            first = await admin_routes.get_server_stats(is_admin=True)
            initial_calls = mock_dist.call_count
            assert initial_calls == 5
            assert first["engines"]["mlx"]["version"] == "0.32.5"

            second = await admin_routes.get_server_stats(is_admin=True)
            assert second["engines"] == first["engines"]
            assert mock_dist.call_count == initial_calls

    async def test_list_models_reads_config_once_and_invalidates_on_mtime_change(
        self, tmp_path
    ):
        model_dir = tmp_path / "demo-model"
        model_dir.mkdir()
        cfg_path = model_dir / "config.json"
        cfg_path.write_text(json.dumps({"model_type": "qwen3"}))
        shard_path = model_dir / "model.safetensors"
        _write_safetensors_shard(shard_path, dtype="F16")

        pool = MagicMock()
        pool.get_status.return_value = {
            "models": [
                {
                    "id": "demo-model",
                    "model_path": str(model_dir),
                    "config_model_type": "qwen3",
                    "engine_type": "batched",
                    "estimated_size": 1024,
                }
            ]
        }
        pool._fallback_admission_ceiling.return_value = 0
        pool.splash_target.return_value = (None, "unavailable")
        pool.splash_draft_to_download.return_value = None
        manager = MagicMock()
        manager.get_all_settings.return_value = {}
        manager.list_profiles.return_value = []
        state = MagicMock(default_model=None)

        config_reads = 0
        real_read_text = Path.read_text

        def spy_read_text(self, *args, **kwargs):
            nonlocal config_reads
            if self == cfg_path:
                config_reads += 1
            return real_read_text(self, *args, **kwargs)

        with (
            patch.object(admin_routes, "_get_engine_pool", return_value=pool),
            patch.object(admin_routes, "_get_settings_manager", return_value=manager),
            patch.object(admin_routes, "_get_server_state", return_value=state),
            patch.object(admin_routes, "_get_global_settings", return_value=None),
            patch.object(admin_routes, "get_apple_gpu_generation", return_value=13),
            patch.object(Path, "read_text", spy_read_text),
        ):
            res1 = await admin_routes.list_models(is_admin=True)
            assert config_reads == 1
            assert res1["models"][0]["is_paroquant"] is False
            assert res1["models"][0]["activation_fp16_supported"] is False

            # Second request is a full cache hit: zero config.json reads.
            res2 = await admin_routes.list_models(is_admin=True)
            assert config_reads == 1
            assert res2["models"][0]["is_paroquant"] is False

            # Update config.json (changing content and bumping mtime) -> cache invalidates.
            cfg_path.write_text(
                json.dumps(
                    {
                        "model_type": "qwen3",
                        "quantization_config": {"quant_method": "paroquant"},
                    }
                )
            )
            st = cfg_path.stat()
            os.utime(cfg_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

            res3 = await admin_routes.list_models(is_admin=True)
            assert config_reads == 2
            assert res3["models"][0]["is_paroquant"] is True

            # Update shard to BF16 (bumping shard mtime) -> cache invalidates.
            _write_safetensors_shard(shard_path, dtype="BF16")
            st_shard = shard_path.stat()
            os.utime(
                shard_path,
                ns=(st_shard.st_atime_ns, st_shard.st_mtime_ns + 1_000_000_000),
            )

            res4 = await admin_routes.list_models(is_admin=True)
            assert config_reads == 3
            assert res4["models"][0]["activation_fp16_supported"] is True

    async def test_mtp_sidecar_addition_invalidates_compat_cache(self, tmp_path):
        model_dir = tmp_path / "mimo-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "mimo_v2",
                    "num_hidden_layers": 1,
                    "mtp_num_hidden_layers": 1,
                }
            )
        )
        _write_safetensors_shard(model_dir / "model.safetensors", dtype="F16")

        pool = MagicMock()
        pool.get_status.return_value = {
            "models": [
                {
                    "id": "mimo-model",
                    "model_path": str(model_dir),
                    "config_model_type": "mimo_v2",
                    "engine_type": "batched",
                    "estimated_size": 1024,
                }
            ]
        }
        pool._fallback_admission_ceiling.return_value = 0
        pool.splash_target.return_value = (None, "unavailable")
        pool.splash_draft_to_download.return_value = None
        manager = MagicMock()
        manager.get_all_settings.return_value = {}
        manager.list_profiles.return_value = []
        state = MagicMock(default_model=None)

        sig_before = admin_routes._model_compat_signature(str(model_dir))

        with (
            patch.object(admin_routes, "_get_engine_pool", return_value=pool),
            patch.object(admin_routes, "_get_settings_manager", return_value=manager),
            patch.object(admin_routes, "_get_server_state", return_value=state),
            patch.object(admin_routes, "_get_global_settings", return_value=None),
            patch.object(admin_routes, "get_apple_gpu_generation", return_value=13),
        ):
            res1 = await admin_routes.list_models(is_admin=True)
            assert res1["models"][0]["mtp_compatible"] is False

            res2 = await admin_routes.list_models(is_admin=True)
            assert res2["models"][0]["mtp_compatible"] is False

            # Adding mtp/model_mtp.safetensors must invalidate the cached
            # compat result instead of leaving mtp_compatible stale.
            mtp_dir = model_dir / "mtp"
            mtp_dir.mkdir()
            mtp_path = mtp_dir / "model_mtp.safetensors"
            header = json.dumps(
                {"mtp.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
            ).encode("utf-8")
            mtp_path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00")
            st_mtp = mtp_path.stat()
            os.utime(
                mtp_path, ns=(st_mtp.st_atime_ns, st_mtp.st_mtime_ns + 1_000_000_000)
            )

            sig_after_add = admin_routes._model_compat_signature(str(model_dir))
            assert sig_after_add != sig_before
            mtp_stat = mtp_path.stat()
            assert (
                "mtp/model_mtp.safetensors",
                mtp_stat.st_mtime_ns,
                mtp_stat.st_size,
            ) in sig_after_add

            res3 = await admin_routes.list_models(is_admin=True)
            assert res3["models"][0]["mtp_compatible"] is True

            # Updating the sidecar file in place must also change the signature.
            _write_safetensors_shard(mtp_path, dtype="F16")
            st_mtp = mtp_path.stat()
            os.utime(
                mtp_path, ns=(st_mtp.st_atime_ns, st_mtp.st_mtime_ns + 1_000_000_000)
            )
            assert admin_routes._model_compat_signature(str(model_dir)) != sig_after_add

            # Files inside dspark/ must be part of the signature too.
            dspark_dir = model_dir / "dspark"
            dspark_dir.mkdir()
            _write_safetensors_shard(dspark_dir / "model-dspark.safetensors")
            sig_after_dspark = admin_routes._model_compat_signature(str(model_dir))
            assert any(
                name.startswith("dspark/")
                for name, _mtime_ns, _size in sig_after_dspark
            )


class TestEventLoopResponsiveness:
    """Measure event-loop heartbeat lag (< 10 ms) across all offloaded paths."""

    async def test_all_five_paths_keep_event_loop_lag_below_10ms(self, tmp_path):
        # 1. GET /admin/api/models with a simulated 50 ms disk inspection
        model_dir = tmp_path / "slow-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))

        pool = MagicMock()
        pool.get_status.return_value = {
            "models": [
                {
                    "id": "slow-model",
                    "model_path": str(model_dir),
                    "config_model_type": "qwen3",
                    "engine_type": "batched",
                    "estimated_size": 1024,
                }
            ]
        }
        pool._fallback_admission_ceiling.return_value = 0
        pool.splash_target.return_value = (None, "")
        pool.splash_draft_to_download.return_value = None
        settings_mgr = ModelSettingsManager(tmp_path / "settings")
        state = MagicMock(default_model=None)

        def slow_bf16_check(_path: str) -> bool:
            time.sleep(0.05)
            return False

        with (
            patch.object(admin_routes, "_get_engine_pool", return_value=pool),
            patch.object(
                admin_routes, "_get_settings_manager", return_value=settings_mgr
            ),
            patch.object(admin_routes, "_get_server_state", return_value=state),
            patch.object(admin_routes, "_get_global_settings", return_value=None),
            patch.object(admin_routes, "get_apple_gpu_generation", return_value=13),
            patch.object(
                admin_routes, "checkpoint_has_bf16_leaves", side_effect=slow_bf16_check
            ),
        ):
            models_lag_ms = await _measure_event_loop_lag_during(
                admin_routes.list_models(is_admin=True)
            )
        assert models_lag_ms < 10.0, f"list_models stalled loop by {models_lag_ms:.2f}ms"

        # 2. GET /admin/api/device-info with a simulated 50 ms cold subprocess call
        hw_mod.clear_hardware_cache()

        def slow_subprocess(cmd, **kwargs):
            time.sleep(0.015)
            if "machdep.cpu.brand_string" in cmd:
                return MagicMock(stdout="Apple M4 Pro\n", returncode=0)
            if "hw.memsize" in cmd:
                return MagicMock(stdout=f"{48 * 1024**3}\n", returncode=0)
            if "SPDisplaysDataType" in cmd:
                return MagicMock(stdout="Total Number of Cores: 20\n", returncode=0)
            return MagicMock(stdout='"IOPlatformUUID" = "UUID-SLOW"\n', returncode=0)

        with patch("subprocess.run", side_effect=slow_subprocess):
            device_lag_ms = await _measure_event_loop_lag_during(
                admin_routes.get_device_info(is_admin=True)
            )
        assert device_lag_ms < 10.0, f"get_device_info stalled loop by {device_lag_ms:.2f}ms"

        # 3. GET /admin/api/stats with a simulated 50 ms SSD cache scan
        metrics = MagicMock()
        metrics.get_snapshot.return_value = {"requests": 0}

        def slow_runtime_cache(*args, **kwargs):
            time.sleep(0.05)
            return {"models": [], "total_num_files": 0, "total_size_bytes": 0}

        with (
            patch("omlx.server_metrics.get_server_metrics", return_value=metrics),
            patch.object(admin_routes, "_get_global_settings", return_value=None),
            patch.object(admin_routes, "_build_active_models_data", return_value=[]),
            patch.object(
                admin_routes,
                "_build_runtime_cache_observability",
                side_effect=slow_runtime_cache,
            ),
        ):
            stats_lag_ms = await _measure_event_loop_lag_during(
                admin_routes.get_server_stats(is_admin=True)
            )
        assert stats_lag_ms < 10.0, f"get_server_stats stalled loop by {stats_lag_ms:.2f}ms"

        # 4. POST /admin/api/ssd-cache/clear with a simulated 50 ms disk unlink
        cache_dir = tmp_path / "ssd_cache"
        (cache_dir / "0").mkdir(parents=True)
        (cache_dir / "0" / "block.safetensors").write_bytes(b"1234")
        fake_global = MagicMock()
        fake_global.base_path = tmp_path
        fake_global.cache.get_ssd_cache_dir.return_value = cache_dir

        fake_ssd_mgr = MagicMock()

        def slow_clear():
            time.sleep(0.05)
            return 1

        fake_ssd_mgr.clear.side_effect = slow_clear
        fake_scheduler = MagicMock(paged_ssd_cache_manager=fake_ssd_mgr)

        async def fake_dist_clear(ssd=True):
            return 0, 1, [], [("slow-model", fake_scheduler, None)]

        with (
            patch.object(admin_routes, "_get_global_settings", return_value=fake_global),
            patch.object(admin_routes, "_get_engine_pool", return_value=None),
            patch.object(
                admin_routes,
                "_clear_distributed_prompt_caches",
                side_effect=fake_dist_clear,
            ),
        ):
            clear_lag_ms = await _measure_event_loop_lag_during(
                admin_routes.clear_ssd_cache(is_admin=True)
            )
        assert clear_lag_ms < 10.0, f"clear_ssd_cache stalled loop by {clear_lag_ms:.2f}ms"

        # 5. ModelSettingsManager.set_settings via asyncio.to_thread with a simulated 50 ms fsync
        real_fsync = os.fsync

        def slow_fsync(fd):
            time.sleep(0.05)
            return real_fsync(fd)

        with patch("os.fsync", side_effect=slow_fsync):
            settings_lag_ms = await _measure_event_loop_lag_during(
                asyncio.to_thread(
                    settings_mgr.set_settings,
                    "slow-model",
                    ModelSettings(temperature=0.4),
                )
            )
        assert (
            settings_lag_ms < 10.0
        ), f"set_settings stalled loop by {settings_lag_ms:.2f}ms"
