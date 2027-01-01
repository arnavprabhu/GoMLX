# SPDX-License-Identifier: Apache-2.0
"""Tests for VisionFeatureSSDCache (memory LRU + SSD persistence)."""

import asyncio
import json
import logging
import os
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest

import omlx.cache.vision_feature_cache as vfc_mod
from omlx.cache.vision_feature_cache import (
    VisionFeatureSSDCache,
    _composite_hash,
    _composite_key,
)


@pytest.fixture
def tmp_cache_dir(tmp_path):
    """Provide a temporary directory for SSD cache tests."""
    return tmp_path / "vision_cache"


@pytest.fixture
def memory_only_cache():
    """Create a memory-only cache (no SSD)."""
    cache = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=3)
    yield cache
    cache.close()


@pytest.fixture
def ssd_cache(tmp_cache_dir):
    """Create a cache with SSD persistence."""
    cache = VisionFeatureSSDCache(
        cache_dir=tmp_cache_dir,
        max_size_bytes=10 * 1024 * 1024,  # 10MB for testing
        max_memory_entries=3,
    )
    yield cache
    cache.close()


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _write_finished(cache, image_hash, model_name):
    key = _composite_key(model_name, image_hash)
    with cache._pending_lock:
        return key not in cache._pending_write_keys


class TestCompositeKey:
    def test_composite_key_format(self):
        key = _composite_key("model-a", "hash123")
        assert key == "model-a:hash123"

    def test_composite_hash_deterministic(self):
        h1 = _composite_hash("model", "abc")
        h2 = _composite_hash("model", "abc")
        assert h1 == h2

    def test_composite_hash_differs_for_different_models(self):
        h1 = _composite_hash("model-a", "same_hash")
        h2 = _composite_hash("model-b", "same_hash")
        assert h1 != h2


class TestMemoryCache:
    def test_put_get(self, memory_only_cache):
        features = mx.ones((4, 8))
        memory_only_cache.put("img_hash", "model_a", features)
        result = memory_only_cache.get("img_hash", "model_a")
        assert result is not None
        assert mx.array_equal(result, features)

    def test_miss_returns_none(self, memory_only_cache):
        result = memory_only_cache.get("nonexistent", "model")
        assert result is None

    def test_lru_eviction(self, memory_only_cache):
        # max_memory_entries=3, insert 4 → first should be evicted
        for i in range(4):
            memory_only_cache.put(f"img_{i}", "model", mx.ones((2, 2)) * i)

        # img_0 should be evicted
        assert memory_only_cache.get("img_0", "model") is None
        # img_1, img_2, img_3 should remain
        assert memory_only_cache.get("img_1", "model") is not None
        assert memory_only_cache.get("img_2", "model") is not None
        assert memory_only_cache.get("img_3", "model") is not None

    def test_lru_access_refreshes(self, memory_only_cache):
        # Insert 3 items
        for i in range(3):
            memory_only_cache.put(f"img_{i}", "model", mx.ones((2, 2)) * i)

        # Access img_0 to refresh it
        memory_only_cache.get("img_0", "model")

        # Insert 1 more → img_1 should be evicted (oldest non-accessed)
        memory_only_cache.put("img_3", "model", mx.ones((2, 2)) * 3)

        assert memory_only_cache.get("img_0", "model") is not None  # refreshed
        assert memory_only_cache.get("img_1", "model") is None  # evicted
        assert memory_only_cache.get("img_2", "model") is not None
        assert memory_only_cache.get("img_3", "model") is not None

    def test_composite_key_isolation(self, memory_only_cache):
        features_a = mx.ones((2, 2)) * 1
        features_b = mx.ones((2, 2)) * 2
        memory_only_cache.put("same_hash", "model_a", features_a)
        memory_only_cache.put("same_hash", "model_b", features_b)

        result_a = memory_only_cache.get("same_hash", "model_a")
        result_b = memory_only_cache.get("same_hash", "model_b")
        assert mx.array_equal(result_a, features_a)
        assert mx.array_equal(result_b, features_b)

    def test_overwrite_same_key(self, memory_only_cache):
        memory_only_cache.put("img", "model", mx.ones((2, 2)))
        memory_only_cache.put("img", "model", mx.zeros((2, 2)))
        result = memory_only_cache.get("img", "model")
        assert mx.array_equal(result, mx.zeros((2, 2)))

    def test_stats_tracking(self, memory_only_cache):
        memory_only_cache.put("img", "model", mx.ones((2, 2)))
        memory_only_cache.get("img", "model")  # hit
        memory_only_cache.get("missing", "model")  # miss

        stats = memory_only_cache.stats
        assert stats["saves"] == 1
        assert stats["hits"] == 1
        assert stats["misses"] == 1

    def test_close_clears_memory_lru(self):
        cache = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=3)
        cache.put("img", "model", mx.ones((2, 2)))

        with cache._memory_lock:
            assert cache._memory_cache

        cache.close()

        with cache._memory_lock:
            assert cache._memory_cache == {}


class TestSSDCache:
    def test_ssd_write_and_load(self, ssd_cache):
        features = mx.random.normal((10, 16))
        mx.eval(features)
        ssd_cache.put("img_hash", "model_a", features)

        assert _wait_until(lambda: _write_finished(ssd_cache, "img_hash", "model_a"))

        # Clear memory cache to force SSD read
        with ssd_cache._memory_lock:
            ssd_cache._memory_cache.clear()

        result = ssd_cache.get("img_hash", "model_a")
        assert result is not None
        assert mx.allclose(result, features, atol=1e-5)

    def test_ssd_file_exists(self, ssd_cache, tmp_cache_dir):
        features = mx.ones((4, 8))
        mx.eval(features)
        ssd_cache.put("img_hash", "model_a", features)

        file_path = ssd_cache._file_path_for_key(_composite_key("model_a", "img_hash"))
        assert _wait_until(file_path.exists)

        # Check safetensors file exists
        safetensors_files = list(tmp_cache_dir.rglob("*.safetensors"))
        assert len(safetensors_files) == 1

    def test_ssd_write_fsyncs_parent_dir_after_rename(self, ssd_cache, tmp_cache_dir):
        """The background writer must fsync the containing directory after
        renaming the temp file into place, same as the paged SSD cache
        writers. Data fsync already happens inside _write_safetensors_no_mx."""
        calls = []
        real = vfc_mod._fsync_parent_dir

        def spy(path):
            calls.append(str(path))
            return real(path)

        with patch.object(vfc_mod, "_fsync_parent_dir", spy):
            features = mx.ones((4, 8))
            mx.eval(features)
            ssd_cache.put("img_hash", "model_a", features)
            file_path = ssd_cache._file_path_for_key(
                _composite_key("model_a", "img_hash")
            )
            assert _wait_until(file_path.exists)

        safetensors_files = list(tmp_cache_dir.rglob("*.safetensors"))
        assert len(safetensors_files) == 1
        assert calls == [str(safetensors_files[0])]

    def test_ssd_startup_scan(self, tmp_cache_dir):
        # Phase 1: create cache and store features
        cache1 = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=3)
        features = mx.ones((4, 8))
        mx.eval(features)
        cache1.put("img_hash", "model_a", features)
        file_path = cache1._file_path_for_key(_composite_key("model_a", "img_hash"))
        assert _wait_until(file_path.exists)
        cache1.close()

        # Phase 2: create new cache instance — should scan existing files
        cache2 = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=3)

        # Memory cache is empty, but SSD index should have the entry
        result = cache2.get("img_hash", "model_a")
        assert result is not None
        assert mx.allclose(result, features, atol=1e-5)
        cache2.close()

    def test_numerics_revision_isolates_ssd_features(self, tmp_cache_dir):
        features = mx.ones((4, 8))
        mx.eval(features)

        def store(numerics):
            cache = VisionFeatureSSDCache(
                cache_dir=tmp_cache_dir, max_memory_entries=3, numerics=numerics
            )
            cache.put("img_hash", "model_a", features)
            assert _wait_until(lambda: not cache._pending_write_keys)
            cache.close()

        def lookup(numerics):
            cache = VisionFeatureSSDCache(
                cache_dir=tmp_cache_dir, max_memory_entries=3, numerics=numerics
            )
            result = cache.get("img_hash", "model_a")
            cache.close()
            return result

        store(None)
        # Features from before a vision-tower change are not reused...
        assert lookup("rev-1") is None
        store("rev-1")
        # ...and the new revision survives a restart scan.
        assert lookup("rev-1") is not None
        assert lookup(None) is not None

    def test_ssd_eviction(self, tmp_cache_dir):
        # Very small max_size to trigger eviction
        cache = VisionFeatureSSDCache(
            cache_dir=tmp_cache_dir,
            max_size_bytes=100,  # 100 bytes — any real tensor will exceed this
            max_memory_entries=10,
        )

        # Store multiple features that exceed max_size
        for i in range(3):
            f = mx.ones((4, 8)) * i
            mx.eval(f)
            cache.put(f"img_{i}", "model", f)

        assert _wait_until(
            lambda: all(_write_finished(cache, f"img_{i}", "model") for i in range(3))
        )

        # SSD index should have evicted older entries
        assert not cache._ssd_index
        cache.close()

    def test_models_share_the_ssd_limit(self, tmp_cache_dir):
        a = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_size_bytes=500)
        b = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_size_bytes=500)
        try:
            a.put("image", "model-a", mx.ones((64,)))
            assert _wait_until(lambda: _write_finished(a, "image", "model-a"))
            b.put("image", "model-b", mx.ones((64,)))
            assert _wait_until(lambda: _write_finished(b, "image", "model-b"))
            path = b._file_path_for_key(_composite_key("model-b", "image"))
            assert list(tmp_cache_dir.rglob("*.safetensors")) == [path]
        finally:
            a.close()
            b.close()

    def test_restart_evicts_the_least_recently_used(self, tmp_cache_dir):
        cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir)
        paths = {}
        for name in ("used", "unused"):
            cache.put(name, "model", mx.ones((64,)))
            paths[name] = cache._file_path_for_key(_composite_key("model", name))
        assert _wait_until(lambda c=cache: not c._pending_write_keys)
        os.utime(paths["used"], (100, 100))
        os.utime(paths["unused"], (200, 200))
        assert cache.get("used", "model") is not None
        cache.close()
        del cache

        VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_size_bytes=500).close()
        assert list(tmp_cache_dir.rglob("*.safetensors")) == [paths["used"]]

    def test_corrupted_file_recovery(self, ssd_cache, tmp_cache_dir):
        features = mx.ones((4, 8))
        mx.eval(features)
        ssd_cache.put("img_hash", "model_a", features)
        file_path = ssd_cache._file_path_for_key(_composite_key("model_a", "img_hash"))
        assert _wait_until(file_path.exists)

        # Clear memory cache
        with ssd_cache._memory_lock:
            ssd_cache._memory_cache.clear()

        # Corrupt the file
        safetensors_files = list(tmp_cache_dir.rglob("*.safetensors"))
        assert len(safetensors_files) == 1
        with open(safetensors_files[0], "wb") as f:
            f.write(b"corrupted data")

        # Should return None and remove from index
        result = ssd_cache.get("img_hash", "model_a")
        assert result is None

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_put_skips_non_finite_features(self, ssd_cache, value):
        ssd_cache.put("img_hash", "model_a", mx.array([[1.0, value]]))

        assert ssd_cache.get("img_hash", "model_a") is None

    def test_non_finite_file_is_dropped_on_load(self, ssd_cache):
        ssd_cache.put("img_hash", "model_a", mx.ones((4, 8)))
        file_path = ssd_cache._file_path_for_key(_composite_key("model_a", "img_hash"))
        assert _wait_until(lambda: _write_finished(ssd_cache, "img_hash", "model_a"))
        mx.save_safetensors(str(file_path), {"feature": mx.full((4, 8), float("nan"))})
        with ssd_cache._memory_lock:
            ssd_cache._memory_cache.clear()

        assert ssd_cache.get("img_hash", "model_a") is None
        assert not file_path.exists()

    @pytest.mark.parametrize("operation", ["evict", "load"])
    def test_cleanup_unlink_failure(self, ssd_cache, caplog, operation):
        key = _composite_key("model", "image")
        ssd_cache.put("image", "model", mx.ones((2, 2)))
        assert _wait_until(lambda: _write_finished(ssd_cache, "image", "model"))
        file_path = ssd_cache._ssd_index[key].file_path
        assert file_path.exists()

        with patch.object(Path, "unlink", side_effect=OSError("unlink denied")):
            if operation == "evict":
                with ssd_cache._ssd_lock:
                    ssd_cache._max_size_bytes = 0
                    evicted = ssd_cache._evict_ssd_if_needed()
                for evicted_key, oldest in evicted:
                    ssd_cache._unlink_ssd_file_guarded(evicted_key, oldest.file_path)
                message = "Failed to remove evicted vision cache file"
            else:
                file_path.write_bytes(b"corrupted")
                with ssd_cache._memory_lock:
                    ssd_cache._memory_cache.clear()
                assert ssd_cache.get("image", "model") is None
                message = "Failed to remove unusable vision cache file"

        assert key not in ssd_cache._ssd_index
        assert file_path.exists()
        assert any(
            r.levelno == logging.WARNING
            and message in r.getMessage()
            and str(file_path) in r.getMessage()
            and "unlink denied" in r.getMessage()
            for r in caplog.records
        )

    def test_writer_cleanup_unlink_failure(self, ssd_cache, caplog):
        key = _composite_key("model", "image")
        file_path = ssd_cache._file_path_for_key(key)

        def fail_write(path, *args):
            Path(path).write_bytes(b"partial")
            file_path.write_bytes(b"old")
            raise OSError("write failed")

        with (
            patch.object(vfc_mod, "_write_safetensors_no_mx", side_effect=fail_write),
            patch.object(Path, "unlink", side_effect=OSError("unlink denied")),
        ):
            ssd_cache.put("image", "model", mx.ones((2, 2)))
            assert _wait_until(lambda: _write_finished(ssd_cache, "image", "model"))

        assert key not in ssd_cache._ssd_index
        # Temp names carry a per-writer suffix.
        leftover_tmps = list(
            file_path.parent.glob(f"{file_path.stem}_tmp*.safetensors")
        )
        assert leftover_tmps, "failed write should leave its temp file behind"
        for path in (file_path, *leftover_tmps):
            assert path.exists()
            assert any(
                r.levelno == logging.WARNING
                and "Failed to clean up vision cache file" in r.getMessage()
                and str(path) in r.getMessage()
                and "unlink denied" in r.getMessage()
                for r in caplog.records
            )

    def test_close_flushes_writes(self, tmp_cache_dir):
        cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=3)
        features = mx.ones((4, 8))
        mx.eval(features)
        cache.put("img_hash", "model_a", features)

        # Close immediately — should flush pending writes
        cache.close()

        # Verify file was written
        safetensors_files = list(tmp_cache_dir.rglob("*.safetensors"))
        assert len(safetensors_files) == 1

    def test_memory_only_mode_no_ssd(self, memory_only_cache):
        features = mx.ones((4, 8))
        memory_only_cache.put("img", "model", features)
        result = memory_only_cache.get("img", "model")
        assert result is not None
        assert mx.array_equal(result, features)

        # No SSD directory should exist
        assert memory_only_cache._cache_dir is None


class TestMultiTensorFeatures:
    def test_multi_tensor_put_get_memory(self, memory_only_cache):
        features = [mx.ones((2, 4)), mx.ones((3, 4)) * 2]
        memory_only_cache.put("multi_img", "model", features)
        result = memory_only_cache.get("multi_img", "model")
        assert isinstance(result, list)
        assert len(result) == 2
        assert mx.array_equal(result[0], features[0])
        assert mx.array_equal(result[1], features[1])

    def test_multi_tensor_ssd_roundtrip(self, ssd_cache):
        features = [mx.ones((2, 4)), mx.ones((3, 4)) * 2]
        for f in features:
            mx.eval(f)
        ssd_cache.put("multi_img", "model", features)
        file_path = ssd_cache._file_path_for_key(_composite_key("model", "multi_img"))
        assert _wait_until(file_path.exists)

        # Clear memory to force SSD load
        with ssd_cache._memory_lock:
            ssd_cache._memory_cache.clear()

        result = ssd_cache.get("multi_img", "model")
        assert isinstance(result, list)
        assert len(result) == 2
        assert mx.allclose(result[0], features[0], atol=1e-5)
        assert mx.allclose(result[1], features[1], atol=1e-5)


class TestVLMEngineIntegration:
    """Integration tests for vision cache in VLMBatchedEngine using mocks."""

    def test_compute_vision_features_encode_image(self):
        """Model with encode_image should receive image_position_ids when available."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock()
        engine._vlm_model.config.model_type = "gemma4"

        expected = mx.ones((10, 16))
        engine._vlm_model.encode_image.return_value = expected

        pixel_values = mx.zeros((1, 3, 224, 224))
        image_position_ids = mx.zeros((1, 10, 2))
        result = engine._compute_vision_features(
            pixel_values, {"image_position_ids": image_position_ids}
        )
        assert result is expected
        engine._vlm_model.encode_image.assert_called_once_with(
            pixel_values, image_position_ids=image_position_ids
        )

    def test_compute_vision_features_encode_image_with_grid_thw(self):
        """MiniMax-style encode_image should receive image_grid_thw."""
        from omlx.engine.vlm import VLMBatchedEngine

        expected = mx.ones((10, 16))

        class GridModel:
            config = SimpleNamespace(model_type="minimax_m3_vl")

            def __init__(self):
                self.calls = []

            def encode_image(self, pixel_values, image_grid_thw=None):
                self.calls.append((pixel_values, image_grid_thw))
                if image_grid_thw is None:
                    raise ValueError("image_grid_thw required")
                return expected

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = GridModel()

        pixel_values = mx.zeros((1, 3, 224, 224))
        image_grid_thw = mx.array([[1, 4, 4]])
        result = engine._compute_vision_features(
            pixel_values, {"image_grid_thw": image_grid_thw}
        )

        assert result is expected
        assert engine._vlm_model.calls == [(pixel_values, image_grid_thw)]

    def test_compute_vision_features_encode_image_without_position_support(self):
        """Models with a pixel-only encode_image signature should still work."""
        from omlx.engine.vlm import VLMBatchedEngine

        expected = mx.ones((10, 16))

        class PixelOnlyModel:
            config = SimpleNamespace(model_type="pixel_only")

            def __init__(self):
                self.calls = []

            def encode_image(self, pixel_values):
                self.calls.append(pixel_values)
                return expected

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = PixelOnlyModel()

        pixel_values = mx.zeros((1, 3, 224, 224))
        result = engine._compute_vision_features(
            pixel_values, {"image_position_ids": mx.zeros((1, 10, 2))}
        )

        assert result is expected
        assert engine._vlm_model.calls == [pixel_values]

    def test_compute_vision_features_qwen_style(self):
        """Qwen-style model should call vision_tower(pv, grid_thw) directly."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock(
            spec=[
                "vision_tower",
                "config",
            ]
        )
        engine._vlm_model.config.model_type = "qwen3_5_moe"

        expected = mx.ones((10, 16))
        engine._vlm_model.vision_tower.return_value = (expected, None)
        engine._vlm_model.vision_tower.patch_embed.proj.weight.dtype = mx.float16

        pixel_values = mx.zeros((1, 3, 224, 224))
        grid_thw = mx.array([[1, 14, 14]])

        result = engine._compute_vision_features(
            pixel_values, {"image_grid_thw": grid_thw}
        )
        assert result is expected
        engine._vlm_model.vision_tower.assert_called_once()

    def test_compute_vision_features_unsupported(self):
        """Unsupported model should return None."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock(spec=["config"])
        engine._vlm_model.config.model_type = "deepseekocr_2"

        result = engine._compute_vision_features(mx.zeros((1, 3, 224, 224)), {})
        assert result is None

    def test_compute_vision_features_qwen_no_grid_thw(self):
        """Qwen model without grid_thw in extras should return None."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock(spec=["vision_tower", "config"])
        engine._vlm_model.config.model_type = "qwen2_vl"

        result = engine._compute_vision_features(mx.zeros((1, 3, 224, 224)), {})
        assert result is None

    def test_compute_vision_features_llava_style(self):
        """LLaVA model should use vision_tower → select → projector."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock(
            spec=[
                "vision_tower",
                "multi_modal_projector",
                "vision_feature_layer",
                "vision_feature_select_strategy",
                "config",
            ]
        )
        engine._vlm_model.config.model_type = "llava"
        engine._vlm_model.vision_feature_layer = -2
        engine._vlm_model.vision_feature_select_strategy = "default"

        # vision_tower returns (_, _, hidden_states)
        hidden_state = mx.ones((1, 257, 1024))  # 256 patches + 1 CLS
        engine._vlm_model.vision_tower.return_value = (
            None,
            None,
            [
                mx.zeros((1, 257, 1024)),  # layer -3
                hidden_state,  # layer -2 (selected)
                mx.zeros((1, 257, 1024)),  # layer -1
            ],
        )
        projected = mx.ones((1, 256, 4096))
        engine._vlm_model.multi_modal_projector.return_value = projected

        pixel_values = mx.zeros((1, 3, 336, 336))
        result = engine._compute_vision_features(pixel_values, {})

        assert result is projected
        engine._vlm_model.vision_tower.assert_called_once()
        engine._vlm_model.multi_modal_projector.assert_called_once()

    def test_split_vision_features_with_soft_token_counts(self):
        """Flat compacted features should split by num_soft_tokens_per_image."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock()
        engine._vlm_model.config.model_type = "gemma4_unified"

        features = mx.array(list(range(20))).reshape(5, 4)
        result = engine._split_vision_features(
            features,
            2,
            {"num_soft_tokens_per_image": [2, 3]},
        )

        assert result is not None
        assert len(result) == 2
        assert result[0].shape == (2, 4)
        assert result[1].shape == (3, 4)
        assert mx.array_equal(result[0], features[:2])
        assert mx.array_equal(result[1], features[2:])

    def test_split_vision_features_rejects_bad_soft_token_total(self):
        """Mismatched soft-token totals should fall back to whole-request cache."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock()
        engine._vlm_model.config.model_type = "gemma4_unified"

        result = engine._split_vision_features(
            mx.ones((5, 4)),
            2,
            {"num_soft_tokens_per_image": [2, 2]},
        )

        assert result is None

    def test_vision_features_match_image_tokens(self):
        """Cached features should be ignored when token counts do not match."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock()
        engine._vlm_model.config.image_token_id = 42

        input_ids = mx.array([[1, 42, 2, 42, 3]])
        image_token_count = engine._image_token_count(input_ids)

        assert image_token_count == 2
        assert engine._vision_features_match_image_tokens(
            mx.ones((2, 8)), image_token_count
        )
        assert engine._vision_features_match_image_tokens(
            mx.ones((1, 2, 8)), image_token_count
        )
        assert not engine._vision_features_match_image_tokens(
            mx.ones((3, 8)), image_token_count
        )

    def test_language_prompt_kwargs_preserves_token_type_ids(self):
        """Gemma4 unified needs multimodal token types during language prefill."""
        from omlx.engine.vlm import VLMBatchedEngine

        mm_token_type_ids = mx.array([[0, 1, 1, 0]])
        token_type_ids = mx.array([[0, 1, 1, 0]])

        result = VLMBatchedEngine._language_prompt_kwargs(
            {
                "mm_token_type_ids": mm_token_type_ids,
                "token_type_ids": token_type_ids,
                "image_position_ids": mx.zeros((1, 2, 2)),
                "num_soft_tokens_per_image": [2],
                "ignored_none": None,
            }
        )

        assert result == {
            "mm_token_type_ids": mm_token_type_ids,
            "token_type_ids": token_type_ids,
        }


class TestMemoryByteLRU:
    """Byte-budgeted memory LRU (sessions with 20+ screenshots must not
    evict their own hot set every turn)."""

    def test_evicts_by_bytes(self):
        # 32-byte entries (16 bf16), budget for exactly 3.
        cache = VisionFeatureSSDCache(
            cache_dir=None,
            max_memory_entries=1000,
            max_memory_bytes=3 * 32,
        )
        try:
            for i, h in enumerate(["h0", "h1", "h2", "h3"]):
                cache.put(h, "m", mx.zeros((16,), dtype=mx.bfloat16))
            assert cache.get("h0", "m") is None
            assert cache.get("h1", "m") is not None
            assert cache.get("h3", "m") is not None
            assert cache._memory_bytes == 3 * 32
        finally:
            cache.close()

    def test_overwrite_reaccounts_bytes(self):
        cache = VisionFeatureSSDCache(
            cache_dir=None,
            max_memory_entries=1000,
            max_memory_bytes=2 * 32,
        )
        try:
            cache.put("h0", "m", mx.zeros((16,), dtype=mx.bfloat16))
            # Growing the same entry past budget must not double-count.
            cache.put("h0", "m", mx.zeros((32,), dtype=mx.bfloat16))
            assert cache._memory_bytes == 64
            assert cache.get("h0", "m") is not None
            cache.put("h1", "m", mx.zeros((16,), dtype=mx.bfloat16))
            # Budget 64: h0(64)+h1(32) overflows -> oldest (h0) evicted.
            assert cache._memory_bytes == 32
            assert cache.get("h0", "m") is None
            assert cache.get("h1", "m") is not None
        finally:
            cache.close()


class TestVisionCacheLockRelease:
    """Regression tests verifying VisionFeatureSSDCache releases _ssd_lock before unlinks."""

    @staticmethod
    def _is_lock_free(lock) -> bool:
        result: list[bool] = []

        def _probe() -> None:
            acquired = lock.acquire(blocking=False)
            if acquired:
                lock.release()
            result.append(acquired)

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=5.0)
        return bool(result and result[0])

    def test_eviction_releases_ssd_lock_during_exists_and_unlink(self, tmp_path):
        """Eviction must release _ssd_lock before exists() and unlink() so get_grid() does not stall."""
        cache = VisionFeatureSSDCache(
            cache_dir=tmp_path / "vision_evict_lock",
            max_size_bytes=1024 * 1024,
            max_memory_entries=0,
            max_memory_bytes=0,
        )
        try:
            cache.put("img_old", "model_a", mx.ones((16, 16)), grid=[1, 4, 4])
            cache.put("img_keep", "model_a", mx.ones((16, 16)), grid=[1, 8, 8])
            assert _wait_until(lambda: _write_finished(cache, "img_old", "model_a"))
            assert _wait_until(lambda: _write_finished(cache, "img_keep", "model_a"))

            old_key = _composite_key("model_a", "img_old")
            old_path = cache._ssd_index[old_key].file_path
            assert old_path.exists()

            # Set limit to force eviction of img_old on the next put.
            cache._max_size_bytes = cache._ssd_total_size

            exists_lock_free: list[bool] = []
            unlink_lock_free: list[bool] = []
            grid_observed: list[list[int] | None] = []
            real_exists = Path.exists
            real_unlink = Path.unlink

            def spy_exists(self_path, *args, **kwargs):
                if self_path == old_path:
                    exists_lock_free.append(self._is_lock_free(cache._ssd_lock))
                return real_exists(self_path, *args, **kwargs)

            def spy_unlink(self_path, *args, **kwargs):
                if self_path == old_path:
                    unlink_lock_free.append(self._is_lock_free(cache._ssd_lock))
                    # Concurrent get_grid() from another thread must not block.
                    grid_holder: list[list[int] | None] = []
                    t = threading.Thread(
                        target=lambda: grid_holder.append(
                            cache.get_grid("img_keep", "model_a")
                        )
                    )
                    t.start()
                    t.join(timeout=5.0)
                    grid_observed.extend(grid_holder)
                return real_unlink(self_path, *args, **kwargs)

            with (
                patch.object(Path, "exists", autospec=True, side_effect=spy_exists),
                patch.object(Path, "unlink", autospec=True, side_effect=spy_unlink),
            ):
                cache.put("img_new", "model_a", mx.ones((16, 16)), grid=[1, 2, 2])
            assert _wait_until(lambda: _write_finished(cache, "img_new", "model_a"))

            assert exists_lock_free == [True]
            assert unlink_lock_free == [True]
            assert grid_observed == [[1, 8, 8]]
            assert not old_path.exists()
        finally:
            cache.close()

    def test_concurrent_evict_and_resave_never_unlinks_new_file(self, tmp_path):
        """A delayed eviction unlink must never delete a concurrently re-saved vision file."""
        cache = VisionFeatureSSDCache(
            cache_dir=tmp_path / "vision_race",
            max_size_bytes=1024 * 1024,
            max_memory_entries=0,
            max_memory_bytes=0,
        )
        try:
            cache.put("img_race", "model_a", mx.full((8, 8), 1.0))
            assert _wait_until(lambda: _write_finished(cache, "img_race", "model_a"))
            race_key = _composite_key("model_a", "img_race")
            race_path = cache._ssd_index[race_key].file_path
            assert race_path.exists()

            # Force eviction of img_race when img_other is put.
            cache._max_size_bytes = cache._ssd_total_size

            real_unlink_guarded = cache._unlink_ssd_file_guarded
            resaved = False

            def delayed_unlink(k: str, p: Path) -> None:
                nonlocal resaved
                if k == race_key and not resaved:
                    resaved = True
                    # Before the delayed eviction unlink runs, re-save img_race
                    # with new values and wait for _writer_loop to commit it.
                    cache._max_size_bytes = 10 * 1024 * 1024
                    cache.put("img_race", "model_a", mx.full((8, 8), 5.0))
                    assert _wait_until(
                        lambda: _write_finished(cache, "img_race", "model_a")
                    )
                real_unlink_guarded(k, p)

            with patch.object(
                cache, "_unlink_ssd_file_guarded", side_effect=delayed_unlink
            ):
                cache.put("img_other", "model_a", mx.full((8, 8), 2.0))

            assert resaved is True
            assert race_path.exists()
            loaded = cache.get("img_race", "model_a")
            assert loaded is not None
            assert loaded[0, 0].item() == 5.0
        finally:
            cache.close()

    def test_pending_eviction_during_write_leaves_zero_orphan_files(self, tmp_path):
        """Evicting a pending key before writer rename must unlink the file and keep total size exact."""
        cache_dir = tmp_path / "vision_pending_evict"
        cache = VisionFeatureSSDCache(
            cache_dir=cache_dir,
            max_size_bytes=1024 * 1024,
            max_memory_entries=0,
            max_memory_bytes=0,
        )
        try:
            write_started = threading.Event()
            release_write = threading.Event()
            real_write = vfc_mod._write_safetensors_no_mx

            def blocking_write(path, tensors_raw, metadata):
                if metadata.get("image_hash") == "img_evict_pending":
                    write_started.set()
                    release_write.wait(timeout=5.0)
                return real_write(path, tensors_raw, metadata)

            with patch.object(
                vfc_mod, "_write_safetensors_no_mx", side_effect=blocking_write
            ):
                f1 = mx.ones((8, 8))
                mx.eval(f1)
                cache.put("img_evict_pending", "model_a", f1)
                assert write_started.wait(timeout=5.0)

                # Shrink budget and insert a second entry so img_evict_pending is evicted while pending.
                evicted_key = _composite_key("model_a", "img_evict_pending")
                evicted_path = cache._ssd_index[evicted_key].file_path
                cache._max_size_bytes = 256
                f2 = mx.full((8, 8), 2.0)
                mx.eval(f2)
                cache.put("img_survivor", "model_a", f2)
                assert evicted_key not in cache._ssd_index

                release_write.set()
                assert _wait_until(
                    lambda: _write_finished(cache, "img_evict_pending", "model_a")
                    and _write_finished(cache, "img_survivor", "model_a")
                )

            assert not evicted_path.exists()
            tracked_paths = {e.file_path for e in cache._ssd_index.values()}
            disk_files = set(cache_dir.rglob("*.safetensors"))
            assert disk_files == tracked_paths
            assert cache._ssd_total_size == sum(
                e.file_size for e in cache._ssd_index.values()
            )
        finally:
            cache.close()

    def test_fsync_eio_after_rename_holds_lock_and_preserves_readded_entry(
        self, tmp_path
    ):
        """EIO in _fsync_parent_dir must hold _file_op_lock_for_key on cleanup and preserve re-added keys."""
        import errno as _errno

        cache_dir = tmp_path / "vision_fsync_eio"
        cache = VisionFeatureSSDCache(
            cache_dir=cache_dir,
            max_size_bytes=1024 * 1024,
            max_memory_entries=0,
            max_memory_bytes=0,
        )
        try:
            # Case 1: normal EIO without re-add -> lock held during unlink, index cleaned up.
            key1 = _composite_key("model_a", "img_eio_plain")
            path1 = cache._file_path_for_key(key1)
            unlink_lock_held: list[bool] = []
            real_unlink = Path.unlink

            def spy_unlink(self_path, *args, **kwargs):
                if self_path == path1:
                    unlink_lock_held.append(
                        not self._is_lock_free(cache._file_op_lock_for_key(key1))
                    )
                return real_unlink(self_path, *args, **kwargs)

            with (
                patch.object(
                    vfc_mod,
                    "_fsync_parent_dir",
                    side_effect=OSError(_errno.EIO, "disk I/O error"),
                ),
                patch.object(Path, "unlink", autospec=True, side_effect=spy_unlink),
            ):
                f1 = mx.ones((8, 8))
                mx.eval(f1)
                cache.put("img_eio_plain", "model_a", f1)
                assert _wait_until(
                    lambda: _write_finished(cache, "img_eio_plain", "model_a")
                    and cache._stats["errors"] >= 1
                )

            assert unlink_lock_held == [True]
            assert key1 not in cache._ssd_index
            assert not path1.exists()
            assert cache._ssd_total_size == 0

            # Case 2: EIO after rename while another request concurrently re-adds the same key.
            key2 = _composite_key("model_a", "img_eio_readd")
            path2 = cache._file_path_for_key(key2)
            injected_once = False
            real_fsync = vfc_mod._fsync_parent_dir

            def failing_fsync_with_readd(p):
                nonlocal injected_once
                if p == path2 and not injected_once:
                    injected_once = True
                    # Simulate eviction + concurrent re-add before the old write's fsync fails.
                    with cache._ssd_lock:
                        old = cache._ssd_index.pop(key2, None)
                        if old is not None:
                            cache._ssd_total_size -= old.file_size
                    f_new = mx.full((8, 8), 9.0)
                    mx.eval(f_new)
                    cache.put("img_eio_readd", "model_a", f_new)
                    raise OSError(_errno.EIO, "transient fsync error")
                return real_fsync(p)

            with patch.object(
                vfc_mod, "_fsync_parent_dir", side_effect=failing_fsync_with_readd
            ):
                f_old = mx.full((8, 8), 1.0)
                mx.eval(f_old)
                cache.put("img_eio_readd", "model_a", f_old)
                assert _wait_until(
                    lambda: injected_once
                    and _write_finished(cache, "img_eio_readd", "model_a")
                    and path2.exists()
                    and key2 in cache._ssd_index
                    and cache._ssd_index[key2].file_size == path2.stat().st_size
                )

            assert key2 in cache._ssd_index
            assert path2.exists()
            loaded = cache.get("img_eio_readd", "model_a")
            assert loaded is not None
            assert loaded[0, 0].item() == 9.0
            assert cache._ssd_total_size == sum(
                e.file_size for e in cache._ssd_index.values()
            )
        finally:
            cache.close()


class TestHeaderOnlyStartupScan:
    """Tests for header-only safetensors scanning and non-blocking startup."""

    @staticmethod
    def _write_raw_safetensors(
        path: Path, header_obj: dict[str, object], payload: bytes = b""
    ) -> None:
        header_bytes = json.dumps(header_obj).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)

    def test_startup_scan_skips_mx_load_and_preserves_metadata(self, tmp_cache_dir):
        cache1 = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=4)
        try:
            single = mx.ones((4, 8), dtype=mx.float32)
            multi = [
                mx.ones((2, 4), dtype=mx.float32),
                mx.full((3, 4), 2.0, dtype=mx.float32),
            ]
            mx.eval(single, *multi)
            cache1.put("img_single", "model_a", single, grid=[1, 6, 8])
            cache1.put("img_multi", "model_a", multi)
            assert _wait_until(
                lambda: _write_finished(cache1, "img_single", "model_a")
                and _write_finished(cache1, "img_multi", "model_a")
            )
            single_key = _composite_key("model_a", "img_single")
            multi_key = _composite_key("model_a", "img_multi")
            single_path = cache1._file_path_for_key(single_key)
            multi_path = cache1._file_path_for_key(multi_key)
            single_size = single_path.stat().st_size
            multi_size = multi_path.stat().st_size
        finally:
            cache1.close()

        with patch.object(
            vfc_mod.mx,
            "load",
            side_effect=AssertionError("mx.load must not run during startup scan"),
        ):
            cache2 = VisionFeatureSSDCache(
                cache_dir=tmp_cache_dir, max_memory_entries=4
            )
        try:
            assert set(cache2._ssd_index.keys()) == {single_key, multi_key}
            single_entry = cache2._ssd_index[single_key]
            multi_entry = cache2._ssd_index[multi_key]

            assert single_entry.num_tensors == 1
            assert single_entry.grid == [1, 6, 8]
            assert single_entry.file_size == single_size
            assert single_entry.file_path == single_path

            assert multi_entry.num_tensors == 2
            assert multi_entry.grid is None
            assert multi_entry.file_size == multi_size
            assert multi_entry.file_path == multi_path

            assert cache2._ssd_total_size == single_size + multi_size
            assert cache2.get_grid("img_single", "model_a") == [1, 6, 8]
            assert cache2.get_grid("img_multi", "model_a") is None
        finally:
            cache2.close()

    def test_startup_scan_edge_cases(self, tmp_cache_dir, caplog):
        cache1 = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=2)
        try:
            valid_feat = mx.ones((2, 4), dtype=mx.float32)
            mx.eval(valid_feat)
            cache1.put("img_valid", "model_a", valid_feat, grid=[1, 2, 2])
            assert _wait_until(lambda: _write_finished(cache1, "img_valid", "model_a"))
            valid_key = _composite_key("model_a", "img_valid")
            valid_path = cache1._file_path_for_key(valid_key)
            valid_size = valid_path.stat().st_size
        finally:
            cache1.close()

        subdir = tmp_cache_dir / "0"
        subdir.mkdir(parents=True, exist_ok=True)

        # 1. Truncated header (fewer than 8 bytes).
        truncated = subdir / "truncated.safetensors"
        truncated.write_bytes(b"\x10\x00\x00")

        # 2. Corrupt tensor data_offsets extending beyond file payload.
        corrupt_offsets = subdir / "corrupt_offsets.safetensors"
        self._write_raw_safetensors(
            corrupt_offsets,
            {
                "__metadata__": {
                    "image_hash": "bad_offsets",
                    "model_name": "model_a",
                    "num_tensors": "1",
                },
                "feature": {
                    "dtype": "F32",
                    "shape": [2, 2],
                    "data_offsets": [0, 9999],
                },
            },
            payload=b"\x00" * 16,
        )

        # 3. Missing required metadata keys (image_hash / model_name).
        missing_meta = subdir / "missing_meta.safetensors"
        self._write_raw_safetensors(
            missing_meta,
            {
                "__metadata__": {"model_name": "model_a", "num_tensors": "1"},
                "feature": {
                    "dtype": "F32",
                    "shape": [1],
                    "data_offsets": [0, 4],
                },
            },
            payload=b"\x00" * 4,
        )

        # 4. Non-integer num_tensors metadata value.
        bad_num_tensors = subdir / "bad_num_tensors.safetensors"
        self._write_raw_safetensors(
            bad_num_tensors,
            {
                "__metadata__": {
                    "image_hash": "bad_count",
                    "model_name": "model_a",
                    "num_tensors": "three",
                },
                "feature": {
                    "dtype": "F32",
                    "shape": [1],
                    "data_offsets": [0, 4],
                },
            },
            payload=b"\x00" * 4,
        )

        # 5. Temp file in hex subdirectory should be ignored entirely.
        tmp_file = subdir / "in_flight.tmp"
        tmp_file.write_bytes(b"partial")

        with caplog.at_level(logging.DEBUG, logger=vfc_mod.__name__):
            cache2 = VisionFeatureSSDCache(
                cache_dir=tmp_cache_dir, max_memory_entries=2
            )
        try:
            assert list(cache2._ssd_index.keys()) == [valid_key]
            assert cache2._ssd_total_size == valid_size

            # Startup scan must not delete invalid or .tmp files on disk.
            for path in (
                valid_path,
                truncated,
                corrupt_offsets,
                missing_meta,
                bad_num_tensors,
                tmp_file,
            ):
                assert path.exists()

            assert any(
                r.levelno == logging.INFO
                and "scanned=5, indexed=1, errors=4" in r.getMessage()
                for r in caplog.records
            )
        finally:
            cache2.close()

    async def test_async_to_thread_init_allows_event_loop_heartbeat(
        self, tmp_cache_dir
    ):
        num_entries = 12
        cache1 = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=16)
        try:
            for i in range(num_entries):
                feat = mx.full((4, 8), float(i), dtype=mx.float32)
                mx.eval(feat)
                cache1.put(f"img_{i}", "model_a", feat, grid=[1, 4, 4])
            assert _wait_until(
                lambda: all(
                    _write_finished(cache1, f"img_{i}", "model_a")
                    for i in range(num_entries)
                )
            )
        finally:
            cache1.close()

        loop_thread_id = threading.get_ident()
        scan_thread_ids: list[int] = []
        scan_started = threading.Event()
        heartbeat_progressed = threading.Event()
        heartbeat_ticks = 0
        real_reader = vfc_mod._read_safetensors_metadata_no_mx

        def gated_reader(file_path):
            scan_thread_ids.append(threading.get_ident())
            if not scan_started.is_set():
                scan_started.set()
                assert heartbeat_progressed.wait(timeout=5.0)
            return real_reader(file_path)

        async def heartbeat():
            nonlocal heartbeat_ticks
            while not heartbeat_progressed.is_set():
                await asyncio.sleep(0)
                if scan_started.is_set():
                    heartbeat_ticks += 1
                    if heartbeat_ticks >= 5:
                        heartbeat_progressed.set()

        with patch.object(
            vfc_mod, "_read_safetensors_metadata_no_mx", side_effect=gated_reader
        ):
            hb_task = asyncio.create_task(heartbeat())
            try:
                cache2 = await asyncio.to_thread(
                    VisionFeatureSSDCache,
                    cache_dir=tmp_cache_dir,
                    max_memory_entries=16,
                )
            finally:
                heartbeat_progressed.set()
                await hb_task

        try:
            assert heartbeat_ticks >= 5
            assert len(scan_thread_ids) == num_entries
            assert all(tid != loop_thread_id for tid in scan_thread_ids)
            assert len(cache2._ssd_index) == num_entries
        finally:
            cache2.close()
