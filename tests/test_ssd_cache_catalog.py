# SPDX-License-Identifier: Apache-2.0
"""Tests for the SQLite WAL SSD cache metadata catalog and startup scan offload."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import mlx.core as mx
import pytest

from omlx.cache.paged_ssd_cache import (
    _CATALOG_FILENAME,
    _STALE_TMP_CLEANUP_SECONDS,
    PagedSSDCacheManager,
)
from omlx.engine_core import get_mlx_executor, get_ssd_io_executor
from omlx.model_settings import ModelSettings
from omlx.scheduler import SchedulerConfig


def _make_kv_data(
    num_layers: int = 2, seq_len: int = 8
) -> list[tuple[mx.array, mx.array]]:
    return [
        (
            mx.ones((1, 2, seq_len, 4), dtype=mx.float16) * (i + 1),
            mx.ones((1, 2, seq_len, 4), dtype=mx.float16) * (i + 2),
        )
        for i in range(num_layers)
    ]


def _make_hash(label: str) -> bytes:
    return hashlib.sha256(label.encode()).digest()


def _query_counts(db_path: Path) -> tuple[int, int]:
    conn = sqlite3.connect(str(db_path))
    try:
        blocks = conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]
        sidecars = conn.execute("SELECT COUNT(*) FROM gdn_sidecars").fetchone()[0]
        return int(blocks), int(sidecars)
    finally:
        conn.close()


class TestSSDCacheSQLiteCatalog:
    """Unit tests for the per-directory SQLite WAL catalog and reconciliation."""

    def test_wal_mode_and_catalog_hit_reuse(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        h1 = _make_hash("block-1")
        h2 = _make_hash("block-2")
        tail_hash = _make_hash("block-tail")

        mgr = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 * 1024 * 1024,
            expected_model_name="test-model",
            expected_num_layers=2,
            expected_block_size=8,
        )
        assert mgr.save_block(
            h1,
            _make_kv_data(),
            token_count=8,
            model_name="test-model",
            layer_cache_types=["KVCache", "KVCache"],
            layer_meta_states=[(8,), (8,)],
        )
        assert mgr.save_block(
            h2,
            _make_kv_data(),
            token_count=8,
            model_name="test-model",
            layer_cache_types=["KVCache", "KVCache"],
            layer_meta_states=[(16,), (16,)],
            parent_hash=h1,
        )
        assert mgr.save_block(
            tail_hash,
            _make_kv_data(seq_len=4),
            token_count=4,
            model_name="test-model",
            layer_cache_types=["KVCache", "KVCache"],
            layer_meta_states=[(20,), (20,)],
            parent_hash=h2,
            tail_terminal=True,
        )
        assert mgr.wait_for_pending_writes(10.0)
        mgr.close()

        db_path = cache_dir / _CATALOG_FILENAME
        assert db_path.exists()
        conn = sqlite3.connect(str(db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode.lower() == "wal"
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(blocks)").fetchall()
            }
            assert cols == {
                "block_hash",
                "file_path",
                "file_size",
                "mtime_ns",
                "ctime_ns",
                "token_count",
                "num_layers",
                "model_name",
                "block_size",
                "cache_signature",
                "layer_cache_types",
                "layer_meta_states",
                "parent_hash",
                "tail_terminal",
                "last_access",
                "format_version",
            }
        finally:
            conn.close()

        assert _query_counts(db_path) == (3, 0)

        # Warm restart must reuse catalog rows with zero safetensors header parses.
        with patch.object(
            PagedSSDCacheManager,
            "_read_file_metadata",
            autospec=True,
            wraps=PagedSSDCacheManager._read_file_metadata,
        ) as spy_read:
            mgr2 = PagedSSDCacheManager(
                cache_dir=cache_dir,
                max_size_bytes=64 * 1024 * 1024,
                expected_model_name="test-model",
                expected_num_layers=2,
                expected_block_size=8,
            )
            try:
                assert spy_read.call_count == 0
                assert mgr2.has_block(h1)
                assert mgr2.has_block(h2)
                assert mgr2.has_block(tail_hash)
                assert mgr2.iter_tail_blocks() == [(h2, tail_hash, 4)]
                loaded = mgr2.load_block(h1)
                assert loaded is not None and len(loaded) == 2
            finally:
                mgr2.close()

    def test_external_addition_deletion_and_modification_reconciliation(
        self, tmp_path: Path
    ):
        cache_dir = tmp_path / "cache"
        h1 = _make_hash("ext-1")
        h2 = _make_hash("ext-2")
        h3 = _make_hash("ext-3")

        # Populate h1 and h2 into cache_dir.
        mgr = PagedSSDCacheManager(cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024)
        mgr.save_block(h1, _make_kv_data(), token_count=8, model_name="m")
        mgr.save_block(h2, _make_kv_data(), token_count=8, model_name="m")
        assert mgr.wait_for_pending_writes(10.0)
        m1 = mgr.get_block_metadata(h1)
        m2 = mgr.get_block_metadata(h2)
        assert m1 is not None
        assert m2 is not None
        p1 = m1.file_path
        p2 = m2.file_path
        mgr.close()

        # Produce a valid third block in a separate directory, then copy it in externally.
        other_dir = tmp_path / "other"
        other_mgr = PagedSSDCacheManager(
            cache_dir=other_dir, max_size_bytes=64 * 1024 * 1024
        )
        other_mgr.save_block(h3, _make_kv_data(), token_count=8, model_name="m")
        assert other_mgr.wait_for_pending_writes(10.0)
        m3 = other_mgr.get_block_metadata(h3)
        assert m3 is not None
        src_p3 = m3.file_path
        other_mgr.close()

        dst_p3 = cache_dir / h3.hex()[0] / f"{h3.hex()}.safetensors"
        dst_p3.write_bytes(src_p3.read_bytes())

        # Externally delete h2 and bump mtime_ns on h1.
        p2.unlink()
        old_stat = p1.stat()
        new_mtime = old_stat.st_mtime + 10.0
        os.utime(p1, (new_mtime, new_mtime))

        read_paths: list[Path] = []
        orig_read = PagedSSDCacheManager._read_file_metadata

        def _tracking_read(self, fp: Path):
            read_paths.append(fp)
            return orig_read(self, fp)

        with patch.object(PagedSSDCacheManager, "_read_file_metadata", _tracking_read):
            mgr2 = PagedSSDCacheManager(
                cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024
            )
            try:
                # Both modified h1 and newly added h3 were re-parsed; deleted h2 was pruned.
                assert set(read_paths) == {p1, dst_p3}
                assert mgr2.has_block(h1)
                assert not mgr2.has_block(h2)
                assert mgr2.has_block(h3)
                assert _query_counts(cache_dir / _CATALOG_FILENAME) == (2, 0)
            finally:
                mgr2.close()

        # Third startup should hit catalog for both h1 and h3 (0 header reads).
        read_paths.clear()
        with patch.object(PagedSSDCacheManager, "_read_file_metadata", _tracking_read):
            mgr3 = PagedSSDCacheManager(
                cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024
            )
            try:
                assert read_paths == []
                assert mgr3.has_block(h1)
                assert mgr3.has_block(h3)
            finally:
                mgr3.close()

    def test_file_size_change_triggers_reparse(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        h1 = _make_hash("size-change")

        mgr = PagedSSDCacheManager(cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024)
        mgr.save_block(h1, _make_kv_data(seq_len=8), token_count=8, model_name="m")
        assert mgr.wait_for_pending_writes(10.0)
        m1 = mgr.get_block_metadata(h1)
        assert m1 is not None
        p1 = m1.file_path
        orig_stat = p1.stat()
        mgr.close()

        # Write a different-sized valid safetensors for the same hash in another dir,
        # copy over p1, and restore the exact original mtime so ONLY file_size differs.
        other_dir = tmp_path / "other"
        other_mgr = PagedSSDCacheManager(
            cache_dir=other_dir, max_size_bytes=64 * 1024 * 1024
        )
        other_mgr.save_block(
            h1, _make_kv_data(seq_len=16), token_count=16, model_name="m"
        )
        assert other_mgr.wait_for_pending_writes(10.0)
        other_m1 = other_mgr.get_block_metadata(h1)
        assert other_m1 is not None
        p1.write_bytes(other_m1.file_path.read_bytes())
        other_mgr.close()
        os.utime(p1, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
        assert p1.stat().st_size != orig_stat.st_size

        with patch.object(
            PagedSSDCacheManager,
            "_read_file_metadata",
            autospec=True,
            wraps=PagedSSDCacheManager._read_file_metadata,
        ) as spy_read:
            mgr2 = PagedSSDCacheManager(
                cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024
            )
            try:
                assert spy_read.call_count == 1
                meta = mgr2.get_block_metadata(h1)
                assert meta is not None
                assert meta.token_count == 16
                assert meta.file_size == p1.stat().st_size
            finally:
                mgr2.close()

    def test_corrupt_sqlite_fallback_quarantines_and_rebuilds(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        hashes = [_make_hash(f"corrupt-{i}") for i in range(4)]

        mgr = PagedSSDCacheManager(cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024)
        for h in hashes:
            mgr.save_block(h, _make_kv_data(), token_count=8, model_name="m")
        assert mgr.wait_for_pending_writes(10.0)
        mgr.close()

        db_path = cache_dir / _CATALOG_FILENAME
        db_path.write_bytes(b"THIS IS NOT A VALID SQLITE DATABASE" * 16)

        mgr2 = PagedSSDCacheManager(
            cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024
        )
        try:
            for h in hashes:
                assert mgr2.has_block(h)
            quarantined = list(cache_dir.glob(f"{_CATALOG_FILENAME}.corrupt.*"))
            assert len(quarantined) >= 1
            assert _query_counts(db_path) == (4, 0)
        finally:
            mgr2.close()

        # Subsequent restart must hit the freshly rebuilt catalog.
        with patch.object(
            PagedSSDCacheManager,
            "_read_file_metadata",
            autospec=True,
            wraps=PagedSSDCacheManager._read_file_metadata,
        ) as spy_read:
            mgr3 = PagedSSDCacheManager(
                cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024
            )
            try:
                assert spy_read.call_count == 0
                assert all(mgr3.has_block(h) for h in hashes)
            finally:
                mgr3.close()

    def test_torn_tmp_cleanup_and_unreadable_orphans(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        subdir = cache_dir / "0"
        subdir.mkdir(parents=True, exist_ok=True)

        stale_tmp = subdir / "0000_tmp_1234.safetensors"
        stale_tmp.write_bytes(b"torn write")
        old_time = time.time() - _STALE_TMP_CLEANUP_SECONDS - 60.0
        os.utime(stale_tmp, (old_time, old_time))

        fresh_tmp = subdir / "0000_tmp_5678.safetensors"
        fresh_tmp.write_bytes(b"in-flight write")

        orphan = subdir / "0000deadbeef.safetensors"
        orphan.write_bytes(b"corrupt non-tmp")

        mgr = PagedSSDCacheManager(cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024)
        try:
            assert not stale_tmp.exists()
            assert fresh_tmp.exists()
            assert orphan.exists()
            assert mgr.get_stats().num_files == 0
        finally:
            mgr.close()

    def test_cross_model_shared_directory_lock_and_budget(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        ha = _make_hash("model-a-block")
        hb = _make_hash("model-b-block")

        mgr_a = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 * 1024 * 1024,
            expected_model_name="model-a",
        )
        mgr_a.save_block(ha, _make_kv_data(), token_count=8, model_name="model-a")
        assert mgr_a.wait_for_pending_writes(10.0)
        meta_a = mgr_a.get_block_metadata(ha)
        assert meta_a is not None
        pa = meta_a.file_path

        mgr_b = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 * 1024 * 1024,
            expected_model_name="model-b",
        )
        try:
            assert mgr_a._directory_index is mgr_b._directory_index
            assert mgr_a._directory_index._lock is mgr_b._directory_index._lock
            assert mgr_a._catalog is mgr_b._catalog
            # Model B skips Model A's block in its view but keeps it on disk and budgeted.
            assert pa.exists()
            assert not mgr_b.has_block(ha)
            assert mgr_b._directory_index.contains(ha)

            mgr_b.save_block(hb, _make_kv_data(), token_count=8, model_name="model-b")
            assert mgr_b.wait_for_pending_writes(10.0)
            assert mgr_b.has_block(hb)
            assert not mgr_a.has_block(hb)
            assert mgr_a._directory_index.count == 2
        finally:
            mgr_b.close()
            mgr_a.close()

    def test_lru_eviction_order_preserved_after_restart(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        ha = _make_hash("lru-a")
        hb = _make_hash("lru-b")
        hc = _make_hash("lru-c")

        mgr = PagedSSDCacheManager(cache_dir=cache_dir, max_size_bytes=64 * 1024 * 1024)
        mgr.save_block(ha, _make_kv_data(), token_count=8, model_name="m")
        assert mgr.wait_for_pending_writes(10.0)
        time.sleep(0.02)
        mgr.save_block(hb, _make_kv_data(), token_count=8, model_name="m")
        assert mgr.wait_for_pending_writes(10.0)
        time.sleep(0.02)
        mgr.save_block(hc, _make_kv_data(), token_count=8, model_name="m")
        assert mgr.wait_for_pending_writes(10.0)
        time.sleep(0.02)

        # Touch A so LRU order becomes: B (oldest), C, A (newest).
        assert mgr.load_block(ha) is not None
        meta_a = mgr.get_block_metadata(ha)
        assert meta_a is not None
        block_size = meta_a.file_size
        mgr.close()

        # Reopen with budget fitting 2 blocks: B must be evicted first, A and C kept.
        mgr2 = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=int(block_size * 2.5),
        )
        try:
            assert mgr2.has_block(ha)
            assert mgr2.has_block(hc)
            assert not mgr2.has_block(hb)
        finally:
            mgr2.close()

    def test_gdn_sidecar_catalog_validation_and_clear(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        sig = '{"model_name":"gdn-model","payload_layout":"split_recurrent_v1"}'
        src_hash = _make_hash("gdn-src-1")

        mgr = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 * 1024 * 1024,
            gdn_ssd_split_enabled=True,
        )
        staged = cache_dir / "staged_sidecar.safetensors"
        staged.write_bytes(b"opaque-sidecar-payload-123456")
        committed = mgr.commit_gdn_checkpoint_file(
            src_hash,
            staged,
            token_count=256,
            model_name="gdn-model",
            cache_signature=sig,
            block_size=256,
        )
        assert committed is not None and committed.exists()
        assert mgr.get_gdn_checkpoint_file(src_hash, sig) == committed
        mgr.close()

        db_path = cache_dir / _CATALOG_FILENAME
        assert _query_counts(db_path) == (0, 1)

        # Create invalid digest dir and symlink sidecar; startup must reject both.
        sidecar_root = cache_dir / "_gdn_sidecars"
        bad_digest_dir = sidecar_root / "not_64_hex"
        bad_digest_dir.mkdir(parents=True, exist_ok=True)
        (bad_digest_dir / f"{src_hash.hex()}.safetensors").write_bytes(b"bad")

        valid_digest_dir = committed.parent
        sym_target = tmp_path / "outside.safetensors"
        sym_target.write_bytes(b"outside")
        sym_hash = _make_hash("gdn-symlink")
        os.symlink(sym_target, valid_digest_dir / f"{sym_hash.hex()}.safetensors")

        mgr2 = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 * 1024 * 1024,
            gdn_ssd_split_enabled=True,
        )
        try:
            assert mgr2.gdn_sidecar_count == 1
            assert mgr2.has_gdn_checkpoint(src_hash, sig)
            assert not mgr2.has_gdn_checkpoint(sym_hash, sig)
            # Catalog preserved model_name and token_count across restart.
            digest = mgr2._gdn_signature_digest(sig)
            sc_meta = mgr2._gdn_sidecar_index.get(src_hash, digest)
            assert sc_meta is not None
            assert sc_meta.model_name == "gdn-model"
            assert sc_meta.token_count == 256

            cleared = mgr2.clear()
            assert cleared == 1
            assert mgr2.gdn_sidecar_count == 0
            assert _query_counts(db_path) == (0, 0)
        finally:
            mgr2.close()

    def test_set_expected_layer_signature_sweeps_stale_blocks(self, tmp_path: Path):
        cache_dir = tmp_path / "cache"
        h_kv = _make_hash("sig-kv")

        mgr = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 * 1024 * 1024,
            expected_model_name="sig-model",
        )
        mgr.save_block(
            h_kv,
            _make_kv_data(),
            token_count=8,
            model_name="sig-model",
            layer_cache_types=["KVCache", "KVCache"],
        )
        assert mgr.wait_for_pending_writes(10.0)
        mgr.close()

        mgr2 = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 * 1024 * 1024,
            expected_model_name="sig-model",
        )
        try:
            assert mgr2.has_block(h_kv)
            changed = mgr2.set_expected_layer_signature(["KVCache", "RotatingKVCache"])
            assert changed is True
            swept = mgr2.invalidate_stale_layer_signature()
            assert swept == 1
            assert not mgr2.has_block(h_kv)
            # File remains on disk and counted in _directory_index.
            assert mgr2._directory_index.contains(h_kv)
        finally:
            mgr2.close()


class TestStartupScanOffloadedOffMLXExecutor:
    """Concurrency regression tests ensuring get_mlx_executor() is never blocked by SSD scans."""

    @pytest.mark.asyncio
    async def test_batched_engine_start_does_not_block_mlx_executor(
        self, tmp_path: Path
    ):
        from omlx.engine.batched import BatchedEngine

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        scan_started = threading.Event()
        release_scan = threading.Event()
        scan_thread_ids: list[int] = []

        orig_scan = PagedSSDCacheManager._scan_existing_files

        def _slow_scan(self):
            scan_thread_ids.append(threading.get_ident())
            scan_started.set()
            assert release_scan.wait(timeout=5.0)
            orig_scan(self)

        # Record the MLX executor thread ID.
        loop = asyncio.get_running_loop()
        mlx_tid = await loop.run_in_executor(get_mlx_executor(), threading.get_ident)

        tokenizer = SimpleNamespace(
            chat_template=None,
            encode=lambda text, **kwargs: list(text.encode()),
        )
        model = MagicMock()
        model.layers = []

        engine = BatchedEngine(
            model_name="test-model",
            model_settings=ModelSettings(),
            scheduler_config=SchedulerConfig(
                paged_ssd_cache_dir=str(cache_dir),
                model_name="test-model",
            ),
        )

        class _FakeAsyncEngineCore:
            def __init__(self, model, tokenizer, config):
                assert config.defer_ssd_cache_init is True
                self._cache_dir = config.scheduler_config.paged_ssd_cache_dir
                self._manager = None
                self.engine = SimpleNamespace(
                    start=self._start_core,
                    stop=self._stop_core,
                    scheduler=SimpleNamespace(
                        init_ssd_cache=self._init_ssd_cache,
                        refresh_ssd_layer_signature=lambda: None,
                    ),
                )

            def _init_ssd_cache(self):
                self._manager = PagedSSDCacheManager(
                    cache_dir=Path(self._cache_dir),
                    max_size_bytes=64 * 1024 * 1024,
                )
                return True

            async def _start_core(self):
                return None

            async def _stop_core(self):
                if self._manager is not None:
                    self._manager.close()

        with (
            patch.object(PagedSSDCacheManager, "_scan_existing_files", _slow_scan),
            patch("omlx.engine.batched.get_tokenizer_config", return_value={}),
            patch("omlx.utils.model_loading.maybe_apply_pre_load_patches"),
            patch(
                "omlx.utils.model_loading.maybe_load_custom_quantization",
                return_value=(model, SimpleNamespace(tokenizer=tokenizer)),
            ),
            patch(
                "omlx.utils.model_loading.apply_post_load_transforms",
                side_effect=lambda m, s: m,
            ),
            patch(
                "omlx.engine.batched.BatchedEngine._apply_moe_expert_offload",
                new=AsyncMock(return_value=(False, None, None)),
            ),
            patch(
                "omlx.engine.batched.BatchedEngine._apply_post_offload_weight_transforms",
                new=AsyncMock(),
            ),
            patch(
                "omlx.engine.batched.BatchedEngine._apply_common_attention_and_moe_patches"
            ),
            patch("omlx.engine.batched.BatchedEngine._wire_scheduler_offload_and_tq"),
            patch("omlx.engine_core.AsyncEngineCore", _FakeAsyncEngineCore),
        ):
            start_task = asyncio.create_task(engine.start())
            try:
                assert await asyncio.to_thread(scan_started.wait, 5.0)
                # While SSD scan is blocked, an MLX task on get_mlx_executor()
                # must complete immediately without waiting.
                t0 = time.perf_counter()
                result = await asyncio.wait_for(
                    loop.run_in_executor(get_mlx_executor(), lambda: "mlx-ok"),
                    timeout=1.0,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                assert result == "mlx-ok"
                assert elapsed_ms < 200.0
            finally:
                release_scan.set()
            await start_task
            manager = getattr(engine._engine, "_manager", None)
            if manager is not None:
                manager.close()

        assert len(scan_thread_ids) == 1
        assert scan_thread_ids[0] != mlx_tid

    @pytest.mark.asyncio
    async def test_vlm_engine_start_does_not_block_mlx_executor(
        self, tmp_path: Path, monkeypatch
    ):
        from omlx.engine import vlm as vlm_module

        cache_dir = tmp_path / "vlm_cache"
        cache_dir.mkdir()
        model_dir = tmp_path / "fake_vlm"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "qwen2_vl"}')

        scan_started = threading.Event()
        release_scan = threading.Event()
        scan_thread_ids: list[int] = []

        orig_scan = PagedSSDCacheManager._scan_existing_files

        def _slow_scan(self):
            scan_thread_ids.append(threading.get_ident())
            scan_started.set()
            assert release_scan.wait(timeout=5.0)
            orig_scan(self)

        loop = asyncio.get_running_loop()
        mlx_tid = await loop.run_in_executor(get_mlx_executor(), threading.get_ident)

        tokenizer = SimpleNamespace(
            chat_template=None,
            encode=lambda text, **kwargs: list(text.encode()),
        )
        fake_processor = SimpleNamespace(tokenizer=tokenizer)
        fake_vlm = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen2_vl"),
            language_model=SimpleNamespace(layers=[]),
            named_modules=lambda: [],
        )

        class _FakeVLMCore:
            def __init__(self, model, tokenizer, config):
                assert config.defer_ssd_cache_init is True
                self._cache_dir = config.scheduler_config.paged_ssd_cache_dir
                self._manager = None
                self.engine = SimpleNamespace(
                    start=self._start_core,
                    stop=self._stop_core,
                    scheduler=SimpleNamespace(
                        init_ssd_cache=self._init_ssd_cache,
                        refresh_ssd_layer_signature=lambda: None,
                    ),
                )

            def _init_ssd_cache(self):
                self._manager = PagedSSDCacheManager(
                    cache_dir=Path(self._cache_dir),
                    max_size_bytes=64 * 1024 * 1024,
                )
                return True

            async def _start_core(self):
                return None

            async def _stop_core(self):
                if self._manager is not None:
                    self._manager.close()

        import mlx_vlm.utils as vlm_utils

        monkeypatch.setattr(vlm_module, "stage_adapter_for", lambda *a, **kw: None)
        monkeypatch.setattr(
            vlm_module, "wire_moe_offload_slot_hooks", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            vlm_module,
            "VLMModelAdapter",
            lambda m: SimpleNamespace(layers=[], model=m),
        )
        monkeypatch.setattr(
            vlm_utils,
            "load",
            lambda *a, **kw: (fake_vlm, fake_processor),
        )

        engine = vlm_module.VLMBatchedEngine(
            model_name=str(model_dir),
            model_settings=ModelSettings(),
            scheduler_config=SchedulerConfig(
                paged_ssd_cache_dir=str(cache_dir),
                model_name="fake-vlm",
            ),
        )

        with (
            patch.object(PagedSSDCacheManager, "_scan_existing_files", _slow_scan),
            patch.object(
                vlm_module.VLMBatchedEngine,
                "_apply_moe_expert_offload",
                new=AsyncMock(return_value=(False, None, None)),
            ),
            patch.object(
                vlm_module.VLMBatchedEngine,
                "_apply_post_offload_weight_transforms",
                new=AsyncMock(),
            ),
            patch.object(
                vlm_module.VLMBatchedEngine,
                "_apply_common_attention_and_moe_patches",
            ),
            patch.object(
                vlm_module.VLMBatchedEngine,
                "_wire_scheduler_offload_and_tq",
            ),
            patch("omlx.engine_core.AsyncEngineCore", _FakeVLMCore),
        ):
            start_task = asyncio.create_task(engine.start())
            try:
                assert await asyncio.to_thread(scan_started.wait, 5.0)
                t0 = time.perf_counter()
                result = await asyncio.wait_for(
                    loop.run_in_executor(get_mlx_executor(), lambda: "mlx-vlm-ok"),
                    timeout=1.0,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                assert result == "mlx-vlm-ok"
                assert elapsed_ms < 200.0
            finally:
                release_scan.set()
            await start_task
            manager = getattr(engine._engine, "_manager", None)
            if manager is not None:
                manager.close()

        assert len(scan_thread_ids) == 1
        assert scan_thread_ids[0] != mlx_tid
        assert get_ssd_io_executor() is not get_mlx_executor()
