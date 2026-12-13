# SPDX-License-Identifier: Apache-2.0
"""Regression tests for dashboard stats/activity polling backend optimizations."""

from __future__ import annotations

import importlib
import threading
import types
from types import SimpleNamespace
from unittest.mock import patch


class _CountingLock:
    """Wrapper around threading.RLock that counts acquire() entries."""

    def __init__(self) -> None:
        self._inner = threading.RLock()
        self.acquire_count = 0

    def __enter__(self) -> bool:
        self.acquire_count += 1
        return self._inner.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._inner.__exit__(exc_type, exc_val, exc_tb)


class TestNativeKernelHealthCaching:
    def test_caches_per_install_method_and_clear_helper_resets(self, monkeypatch):
        from omlx import custom_kernels

        custom_kernels.clear_native_kernel_health_cache()
        import_calls: list[str] = []
        real_import = importlib.import_module

        def _spy_import(name: str, package: str | None = None):
            if name.startswith("omlx.custom_kernels."):
                import_calls.append(name)
                fake_mod = types.SimpleNamespace(
                    is_native_available=lambda: False,
                    import_error=lambda: "not built",
                )
                return fake_mod
            return real_import(name, package)

        monkeypatch.setattr(custom_kernels.importlib, "import_module", _spy_import)
        try:
            first = custom_kernels.native_kernel_health(install_method="pip")
            assert len(import_calls) == len(custom_kernels.NATIVE_KERNEL_PACKAGES)

            # Mutating caller's dict must not corrupt the cache.
            first["status"] = "mutated"

            second = custom_kernels.native_kernel_health(install_method="pip")
            assert len(import_calls) == len(custom_kernels.NATIVE_KERNEL_PACKAGES)
            assert second["status"] == "unavailable"
            assert second["install_method"] == "pip"

            # Different install_method caches independently.
            dmg = custom_kernels.native_kernel_health(install_method="dmg")
            assert len(import_calls) == 2 * len(custom_kernels.NATIVE_KERNEL_PACKAGES)
            assert dmg["install_method"] == "dmg"

            # Clearing cache forces re-probe.
            custom_kernels.clear_native_kernel_health_cache()
            custom_kernels.native_kernel_health(install_method="pip")
            assert len(import_calls) == 3 * len(custom_kernels.NATIVE_KERNEL_PACKAGES)
        finally:
            custom_kernels.clear_native_kernel_health_cache()


class TestPagedSSDCacheSingleLockObservability:
    def test_observability_acquires_ssd_lock_once_per_model(self, tmp_path):
        from omlx.admin import routes as admin_routes
        from omlx.cache.paged_ssd_cache import PagedSSDCacheManager

        cache_dir = tmp_path / "ssd-cache"
        cache_dir.mkdir()

        # Build a minimal real PagedSSDCacheManager instance without touching MLX.
        manager = PagedSSDCacheManager.__new__(PagedSSDCacheManager)
        counting_lock = _CountingLock()
        manager._lock = counting_lock  # type: ignore[assignment]
        manager._hot_cache_lock = threading.RLock()
        manager._hot_cache = {}
        manager._max_size = 1024**3
        manager._get_effective_max_size = lambda: 1024**3  # type: ignore[method-assign]
        manager._effective_hot_cache_max_bytes = lambda: 0  # type: ignore[method-assign]
        manager._hot_cache_entry_size = lambda entry: 0  # type: ignore[method-assign]
        manager._stats = {
            "hits": 5,
            "misses": 2,
            "evictions": 0,
            "saves": 3,
            "saves_persisted": 3,
            "loads": 5,
            "errors": 0,
            "evict_unlink_failures": 0,
            "hot_cache_hits": 0,
            "hot_cache_evictions": 0,
            "hot_cache_promotions": 0,
            "hot_cache_promotion_failures": 0,
            "ssd_write_drops": 0,
            "ssd_inline_write_fallbacks": 0,
        }

        block_a = SimpleNamespace(
            block_hash=b"\x01" * 32,
            file_path=cache_dir / "0" / "a.safetensors",
            file_size=4096,
            model_name="/models/model-a",
        )
        block_other = SimpleNamespace(
            block_hash=b"\x02" * 32,
            file_path=cache_dir / "1" / "other.safetensors",
            file_size=8192,
            model_name="/models/unloaded-model",
        )
        sidecar_a = SimpleNamespace(
            file_path=cache_dir / "_gdn_sidecars" / "s.safetensors",
            file_size=1024,
            model_name="/models/model-a",
        )
        manager._directory_index = SimpleNamespace(
            get_all_metadata=lambda: [block_a, block_other]
        )
        manager._gdn_sidecar_index = SimpleNamespace(
            get_all_metadata=lambda: [sidecar_a]
        )

        # Verify consolidated method matches legacy methods.
        expected_stats = manager.get_stats_for_model("/models/model-a")
        expected_tracked = manager.get_tracked_files()
        counting_lock.acquire_count = 0

        scheduler = SimpleNamespace(
            config=SimpleNamespace(model_name="/models/model-a"),
            paged_ssd_cache_manager=manager,
            get_ssd_cache_stats=lambda: {
                "block_size": 1024,
                "indexed_blocks": 2,
                "ssd_cache": {},
            },
        )
        entry = SimpleNamespace(
            engine=SimpleNamespace(
                _engine=SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler))
            )
        )
        engine_pool = SimpleNamespace(
            get_status=lambda: {"models": [{"id": "model-a", "loaded": True}]},
            _entries={"model-a": entry},
        )
        settings = SimpleNamespace(
            base_path=tmp_path,
            cache=SimpleNamespace(
                ssd_cache_max_size="1GB",
                get_ssd_cache_dir=lambda _: cache_dir,
                is_ssd_cache_dir_unavailable=lambda: False,
                get_ssd_cache_max_size_bytes=lambda _: 1024**3,
            ),
        )

        from omlx.cache.interface import ModelScopedSSDCacheObservability

        assert isinstance(manager, ModelScopedSSDCacheObservability)

        with patch.object(admin_routes, "_get_engine_pool", return_value=engine_pool):
            payload = admin_routes._build_runtime_cache_observability(settings)

        assert counting_lock.acquire_count == 1
        assert payload["total_num_files"] == len(expected_tracked) == 3
        assert payload["total_size_bytes"] == sum(expected_tracked.values()) == 13312
        row = payload["models"][0]
        assert row["num_files"] == expected_stats.num_files == 2
        assert row["total_size_bytes"] == expected_stats.total_size_bytes == 5120
