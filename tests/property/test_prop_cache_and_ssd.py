# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 2: Prefix & Paged SSD Cache (Families 2.1-2.4)."""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)
from .conftest import profile_settings

from omlx.affine4 import Affine4Codec, Affine8Codec, BatchAffine4KVCache
from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from omlx.cache.paged_cache import PagedCacheManager, compute_block_hash
from omlx.cache.paged_ssd_cache import (
    GDNCheckpointIndex,
    GDNCheckpointMetadata,
    PagedSSDBlockMetadata,
    PagedSSDCacheIndex,
    PagedSSDCacheManager,
    SharedHotCacheBudget,
)
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.cache.vision_feature_cache import VisionFeatureSSDCache
from omlx.patches.kv_roll import reserve_append_room
from omlx.turboquant_kv import BatchTurboQuantKVCache

# ---------------------------------------------------------------------------
# Family 2.1: SSD Cache Async Write Ordering, Eviction & Corruption Recovery
# ---------------------------------------------------------------------------


class PagedSSDCacheIndexStateMachine(RuleBasedStateMachine):
    hashes = Bundle("hashes")

    def __init__(self) -> None:
        super().__init__()
        self.max_size = 10_000
        self.index = PagedSSDCacheIndex(max_size_bytes=self.max_size)
        self.expected_sizes: dict[bytes, int] = {}
        self.clock = 1000.0
        self.seq = 0

    @rule(
        target=hashes,
        size=st.integers(min_value=100, max_value=4000),
        tokens=st.integers(min_value=1, max_value=256),
    )
    def add_entry(self, size: int, tokens: int) -> bytes:
        self.seq += 1
        self.clock += 1.0
        h = f"blk-{self.seq:06d}".encode()
        meta = PagedSSDBlockMetadata(
            block_hash=h,
            file_path=Path(f"/tmp/fake_{self.seq}.safetensors"),
            file_size=size,
            token_count=tokens,
            created_at=self.clock,
            last_access=self.clock,
            num_layers=2,
            model_name="m1",
            block_size=16,
        )
        self.index.add(meta)
        self.expected_sizes[h] = size
        return h

    @rule(h=hashes)
    def touch_entry(self, h: bytes) -> None:
        if self.index.contains(h):
            self.index.touch(h)

    @rule(h=hashes)
    def remove_entry(self, h: bytes) -> None:
        removed = self.index.remove(h)
        if removed is not None:
            self.expected_sizes.pop(h, None)

    @rule(target_size=st.integers(min_value=0, max_value=12_000))
    def evict(self, target_size: int) -> None:
        while self.index.total_size > target_size:
            entries = self.index.get_lru_entries(1)
            if not entries:
                break
            removed = self.index.remove(entries[0].block_hash)
            if removed is not None:
                self.expected_sizes.pop(removed.block_hash, None)
        assert self.index.total_size <= target_size

    @invariant()
    def check_index_conservation(self) -> None:
        assert self.index.count == len(self.expected_sizes)
        assert self.index.total_size == sum(self.expected_sizes.values())
        self.index.sort_lru_by_last_access()
        lru = self.index.get_lru_entries(self.index.count)
        for i in range(len(lru) - 1):
            assert lru[i].last_access <= lru[i + 1].last_access


TestPagedSSDCacheIndexStateMachine = PagedSSDCacheIndexStateMachine.TestCase


@given(
    values=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=16,
        max_size=16,
    ),
    corrupt_byte=st.integers(min_value=0, max_value=255),
    corrupt_offset=st.integers(min_value=0, max_value=32),
)
def test_paged_ssd_cache_roundtrip_and_corruption_recovery(
    values: list[float],
    corrupt_byte: int,
    corrupt_offset: int,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_ssd_"))
    try:
        mgr = PagedSSDCacheManager(
            cache_dir=tmp_dir,
            max_size_bytes=50 * 1024 * 1024,
            expected_model_name="prop-model",
            expected_num_layers=1,
            expected_block_size=16,
            expected_block_size_tokens=16,
            expected_layer_cache_types=["KVCache"],
        )
        try:
            k = mx.array(values, dtype=mx.float32).reshape(1, 1, 4, 4)
            v = mx.array([x * 0.5 for x in values], dtype=mx.float32).reshape(1, 1, 4, 4)
            mx.eval(k, v)
            bhash = b"prop_block_hash_" + b"0" * 16
            ok = mgr.save_block(
                bhash,
                [(k, v)],
                token_count=16,
                model_name="prop-model",
                layer_cache_types=["KVCache"],
            )
            assert ok
            mgr.wait_for_pending_writes(timeout=5.0)
            loaded = mgr.load_block(bhash)
            assert loaded is not None and len(loaded) == 1
            lk, lv = loaded[0]
            mx.eval(lk, lv)
            assert mx.array_equal(lk, k).item()
            assert mx.array_equal(lv, v).item()

            # Corrupting the safetensors header must return None, evict from index, and unlink.
            meta = mgr.get_block_metadata(bhash)
            assert meta is not None and meta.file_path.exists()
            file_path = meta.file_path
            raw = bytearray(file_path.read_bytes())
            pos = 4 + (corrupt_offset % 4)
            raw[pos] ^= corrupt_byte if corrupt_byte != 0 else 0x01
            file_path.write_bytes(bytes(raw))
            mgr.clear_hot_cache()
            assert mgr.load_block(bhash) is None
            assert mgr.get_block_metadata(bhash) is None
            assert not file_path.exists()
        finally:
            mgr.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 2.2: Block Prefix Matching, Hot LRU Reachability & Hybrid Cache Typing
# ---------------------------------------------------------------------------


class SharedHotCacheBudgetStateMachine(RuleBasedStateMachine):
    entries = Bundle("entries")

    def __init__(self) -> None:
        super().__init__()
        self.max_bytes = 1000
        self.budget = SharedHotCacheBudget(max_bytes=self.max_bytes)
        self.owner = object()
        self.sizes: dict[bytes, int] = {}
        self.parents: dict[bytes, bytes | None] = {}
        self.seq = 0

    @rule(
        target=entries,
        size=st.integers(min_value=50, max_value=1200),
        parent=st.one_of(st.none(), entries),
    )
    def put_entry(self, size: int, parent: bytes | None) -> bytes:
        self.seq += 1
        h = f"h-{self.seq}".encode()
        parent_in_cache = parent if (parent is not None and parent in self.sizes) else None
        victims = self.budget.put(self.owner, h, size, parent_hash=parent_in_cache)
        self.sizes[h] = size
        self.parents[h] = parent_in_cache
        for _own, vh in victims:
            self.sizes.pop(vh, None)
            self.parents.pop(vh, None)
        return h

    @rule(h=entries)
    def touch_entry(self, h: bytes) -> None:
        if h in self.sizes:
            self.budget.touch(self.owner, h)

    @rule(h=entries)
    def forget_entry(self, h: bytes) -> None:
        self.budget.forget(self.owner, h)
        self.sizes.pop(h, None)
        self.parents.pop(h, None)

    @invariant()
    def check_budget_and_tail_eviction(self) -> None:
        assert self.budget.total_bytes == sum(self.sizes.values())
        assert self.budget.remaining_bytes == max(0, self.max_bytes - self.budget.total_bytes)
        assert self.budget.total_bytes <= self.max_bytes


TestSharedHotCacheBudgetStateMachine = SharedHotCacheBudgetStateMachine.TestCase


@given(
    tokens_a=st.lists(st.integers(0, 10000), min_size=1, max_size=32),
    tokens_b=st.lists(st.integers(0, 10000), min_size=1, max_size=32),
    model_a=st.text(min_size=1, max_size=12),
    model_b=st.text(min_size=1, max_size=12),
)
def test_compute_block_hash_determinism_and_uniqueness(
    tokens_a: list[int],
    tokens_b: list[int],
    model_a: str,
    model_b: str,
) -> None:
    h1 = compute_block_hash(None, tokens_a, model_name=model_a)
    h2 = compute_block_hash(None, list(tokens_a), model_name=model_a)
    assert h1 == h2

    if tokens_a != tokens_b or model_a != model_b:
        h3 = compute_block_hash(None, tokens_b, model_name=model_b)
        assert h1 != h3


# ---------------------------------------------------------------------------
# Family 2.3: Boundary Snapshots, GDN Sidecars, Rotating & Vision Caches
# ---------------------------------------------------------------------------


@given(
    vals=st.lists(
        st.one_of(
            st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        ),
        min_size=8,
        max_size=8,
    ),
    grid=st.lists(st.integers(min_value=1, max_value=64), min_size=3, max_size=3),
)
def test_vision_feature_cache_rejects_non_finite_and_roundtrips_finite(
    vals: list[float],
    grid: list[int],
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_vis_"))
    try:
        cache = VisionFeatureSSDCache(cache_dir=tmp_dir, max_size_bytes=10 * 1024 * 1024)
        try:
            arr = mx.array(vals, dtype=mx.float32).reshape(1, 2, 4)
            mx.eval(arr)
            all_finite = all(math.isfinite(x) for x in vals)
            cache.put("img-hash-1", "vlm-model", arr, grid=grid)
            got = cache.get("img-hash-1", "vlm-model")
            if not all_finite:
                assert got is None
            else:
                assert got is not None
                mx.eval(got)
                assert mx.array_equal(got, arr).item()
                assert cache.get_grid("img-hash-1", "vlm-model") == grid
        finally:
            cache.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class GDNCheckpointIndexStateMachine(RuleBasedStateMachine):
    keys = Bundle("keys")

    def __init__(self) -> None:
        super().__init__()
        self.max_size = 8000
        self.index = GDNCheckpointIndex(max_size_bytes=self.max_size)
        self.sizes: dict[tuple[str, bytes], int] = {}
        self.seq = 0

    @rule(target=keys, size=st.integers(min_value=100, max_value=3000))
    def add_ckpt(self, size: int) -> tuple[bytes, str]:
        self.seq += 1
        h = f"gdn-{self.seq}".encode()
        sig = "sig0"
        meta = GDNCheckpointMetadata(
            source_block_hash=h,
            cache_signature_digest=sig,
            file_path=Path(f"/tmp/gdn_{self.seq}.safetensors"),
            file_size=size,
            token_count=32,
            model_name="m",
            block_size=16,
            created_at=float(self.seq),
            last_access=float(self.seq),
        )
        self.index.add(meta)
        self.sizes[meta.key] = size
        return (h, sig)

    @rule(key=keys)
    def touch_ckpt(self, key: tuple[bytes, str]) -> None:
        h, sig = key
        if self.index.contains(h, sig):
            self.index.touch(h, sig)

    @rule(key=keys)
    def remove_ckpt(self, key: tuple[bytes, str]) -> None:
        h, sig = key
        removed = self.index.remove_key((sig, h))
        if removed is not None:
            self.sizes.pop(removed.key, None)

    @invariant()
    def check_gdn_index(self) -> None:
        assert self.index.count == len(self.sizes)
        assert self.index.total_size == sum(self.sizes.values())


TestGDNCheckpointIndexStateMachine = GDNCheckpointIndexStateMachine.TestCase


@given(
    token_count=st.integers(min_value=16, max_value=256),
    vals=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=8,
    ),
)
def test_boundary_snapshot_store_roundtrip_and_pending_drain(
    token_count: int,
    vals: list[float],
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_bss_"))
    try:
        store = BoundarySnapshotSSDStore(tmp_dir)
        try:
            k = mx.array(vals, dtype=mx.float32).reshape(1, 1, 2, 4)
            v = mx.array([x * 2.0 for x in vals], dtype=mx.float32).reshape(1, 1, 2, 4)
            mx.eval(k, v)
            ok = store.save(
                "req-snap",
                token_count,
                [(k, v)],
                lambda snap: (
                    [
                        {
                            "class_name": "KVCache",
                            "cache_type": "KVCache",
                            "meta_state": (),
                            "state": (snap[0][0], snap[0][1]),
                        }
                    ],
                    ["KVCache"],
                ),
                block_size=16,
            )
            assert ok
            deadline = time.monotonic() + 5.0
            while store.pending_bytes > 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert store.pending_bytes == 0
            loaded = store.load("req-snap", token_count)
            assert loaded is not None and len(loaded) == 1
            lk, lv = loaded[0]["state"]
            mx.eval(lk, lv)
            assert mx.array_equal(lk, k).item()
            assert mx.array_equal(lv, v).item()
        finally:
            store.shutdown()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class BoundarySnapshotSSDStoreStateMachine(RuleBasedStateMachine):
    """Stateful model check for BoundarySnapshotSSDStore lifecycle and inline backpressure."""

    def __init__(self) -> None:
        super().__init__()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_bss_sm_"))
        self.store = BoundarySnapshotSSDStore(self.tmp_dir, pending_max_bytes=128)
        self.expected: dict[tuple[str, int], list[float]] = {}

    def teardown(self) -> None:
        try:
            self.store.shutdown()
        finally:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    @staticmethod
    def _extract_kv(
        snap: list[tuple[mx.array, mx.array]],
    ) -> tuple[list[dict], list[str]]:
        return (
            [
                {
                    "class_name": "KVCache",
                    "cache_type": "KVCache",
                    "meta_state": (),
                    "state": (snap[0][0], snap[0][1]),
                }
            ],
            ["KVCache"],
        )

    @rule(
        req_id=st.sampled_from(["req-a", "req-b", "req-c"]),
        token_count=st.sampled_from([16, 32, 48]),
        vals=st.lists(
            st.floats(
                min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False
            ),
            min_size=8,
            max_size=8,
        ),
    )
    def save_snapshot(self, req_id: str, token_count: int, vals: list[float]) -> None:
        k = mx.array(vals, dtype=mx.float32).reshape(1, 1, 2, 4)
        v = mx.array([x * 0.5 for x in vals], dtype=mx.float32).reshape(1, 1, 2, 4)
        mx.eval(k, v)
        key = (req_id, token_count)
        existed = self.store.has(req_id, token_count)
        ok = self.store.save(
            req_id, token_count, [(k, v)], self._extract_kv, block_size=16
        )
        assert ok is True
        if not existed or key not in self.expected:
            self.expected[key] = list(vals)

    @rule(
        req_id=st.sampled_from(["req-a", "req-b", "req-c"]),
        token_count=st.sampled_from([64, 80]),
        vals=st.lists(
            st.floats(
                min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False
            ),
            min_size=8,
            max_size=8,
        ),
    )
    def save_inline_under_backpressure(
        self, req_id: str, token_count: int, vals: list[float]
    ) -> None:
        """Force the byte-reservation timeout path into _write_inline without blocking."""
        k = mx.array(vals, dtype=mx.float32).reshape(1, 1, 2, 4)
        v = mx.array([x * 0.5 for x in vals], dtype=mx.float32).reshape(1, 1, 2, 4)
        mx.eval(k, v)
        key = (req_id, token_count)
        if self.store.has(req_id, token_count):
            return
        sentinel_key = ("__bp_hold__", 0)
        sentinel_pending = {"raw_size": 256, "reservation_released": False}
        with self.store._pending_cond:
            self.store._pending_writes[sentinel_key] = sentinel_pending
            self.store._pending_bytes += 256
        try:
            with patch(
                "omlx.cache.boundary_snapshot_store._PENDING_RESERVATION_TIMEOUT_S",
                0.001,
            ):
                ok = self.store.save(
                    req_id, token_count, [(k, v)], self._extract_kv, block_size=16
                )
            assert ok is True
            self.expected[key] = list(vals)
        finally:
            with self.store._pending_cond:
                self.store._remove_pending_if_current_locked(
                    sentinel_key, sentinel_pending, release_reservation=True
                )

    @rule(
        req_id=st.sampled_from(["req-a", "req-b", "req-c"]),
        token_count=st.sampled_from([16, 32, 48, 64, 80]),
    )
    def load_and_verify(self, req_id: str, token_count: int) -> None:
        key = (req_id, token_count)
        present = self.store.has(req_id, token_count)
        assert present == (key in self.expected)
        loaded = self.store.load(req_id, token_count)
        if key not in self.expected:
            assert loaded is None
        else:
            assert loaded is not None and len(loaded) == 1
            lk, lv = loaded[0]["state"]
            mx.eval(lk, lv)
            expected_k = mx.array(self.expected[key], dtype=mx.float32).reshape(
                1, 1, 2, 4
            )
            expected_v = mx.array(
                [x * 0.5 for x in self.expected[key]], dtype=mx.float32
            ).reshape(1, 1, 2, 4)
            assert mx.array_equal(lk, expected_k).item()
            assert mx.array_equal(lv, expected_v).item()

    @rule(
        req_id=st.sampled_from(["req-a", "req-b", "req-c"]),
        token_count=st.sampled_from([16, 32, 48, 64, 80]),
    )
    def take_staged(self, req_id: str, token_count: int) -> None:
        key = (req_id, token_count)
        staged = self.store.take_staged_file(req_id, token_count, timeout_s=5.0)
        if key not in self.expected:
            assert staged is None
        else:
            assert staged is not None and staged.is_file()
            try:
                loaded = self.store.load_file(staged)
                assert loaded is not None and len(loaded) == 1
            finally:
                staged.unlink(missing_ok=True)
            self.expected.pop(key, None)
            assert self.store.has(req_id, token_count) is False

    @rule(req_id=st.sampled_from(["req-a", "req-b", "req-c"]))
    def cleanup_req(self, req_id: str) -> None:
        self.store.cleanup_request(req_id)
        for k in [k for k in self.expected if k[0] == req_id]:
            self.expected.pop(k, None)
            assert self.store.has(k[0], k[1]) is False
            assert self.store.load(k[0], k[1]) is None

    @rule()
    def cleanup_all(self) -> None:
        self.store.cleanup_all()
        self.expected.clear()
        with self.store._cancelled_lock:
            assert self.store._cancelled_requests == {}

    @invariant()
    def check_store_invariants(self) -> None:
        assert self.store.pending_bytes >= 0
        for req_id, token_count in self.expected:
            assert self.store.has(req_id, token_count) is True
        with self.store._cancelled_lock:
            assert all(v > 0 for v in self.store._cancelled_requests.values())


TestBoundarySnapshotSSDStoreStateMachine = BoundarySnapshotSSDStoreStateMachine.TestCase


@given(
    state_dtype=st.sampled_from(["fp32", "bf16", "int8", "rht_int8", "rht_int16"]),
    dim=st.sampled_from([8, 16]),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_gdn_sidecar_all_dtypes_roundtrip_and_error_bounds(
    state_dtype: str,
    dim: int,
    seed: int,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_gdn_codec_"))
    try:
        store = BoundarySnapshotSSDStore(tmp_dir, gdn_sidecar_state_dtype=state_dtype)
        try:
            mx.random.seed(seed)
            conv_state = mx.random.normal((1, 2, 4), dtype=mx.float32)
            rec_state = mx.random.normal((1, 2, dim), dtype=mx.float32)
            mx.eval(conv_state, rec_state)

            ok = store.save(
                "req-gdn-rt",
                16,
                [(conv_state, rec_state)],
                lambda snap: (
                    [
                        {
                            "class_name": "ArraysCache",
                            "cache_type": "ArraysCache",
                            "meta_state": (),
                            "state": (snap[0][0], snap[0][1]),
                        }
                    ],
                    ["ArraysCache"],
                ),
                block_size=16,
            )
            assert ok is True
            deadline = time.monotonic() + 5.0
            while store.pending_bytes > 0 and time.monotonic() < deadline:
                time.sleep(0.01)

            loaded = store.load("req-gdn-rt", 16)
            assert loaded is not None and len(loaded) == 1
            l_conv, l_rec = loaded[0]["state"]
            mx.eval(l_conv, l_rec)
            assert l_conv.shape == conv_state.shape
            assert l_rec.shape == rec_state.shape
            assert l_rec.dtype == mx.float32
            assert bool(mx.all(mx.isfinite(l_rec)).item())
            assert mx.array_equal(l_conv, conv_state).item()

            max_err = float(mx.max(mx.abs(l_rec - rec_state)).item())
            max_mag = max(float(mx.max(mx.abs(rec_state)).item()), 1e-6)
            rel_err = max_err / max_mag
            if state_dtype == "fp32":
                assert max_err == 0.0
            elif state_dtype == "bf16":
                assert rel_err <= 0.02
            elif state_dtype == "rht_int16":
                assert rel_err <= 0.005
            else:
                assert rel_err <= 0.08
        finally:
            store.shutdown()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@given(
    state_dtype=st.sampled_from(["rht_int8", "rht_int16"]),
    dim=st.sampled_from([3, 5, 6, 7, 9, 10, 12]),
)
def test_gdn_rht_non_power_of_two_falls_back_to_fp32(
    state_dtype: str,
    dim: int,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_gdn_fb_"))
    try:
        store = BoundarySnapshotSSDStore(tmp_dir, gdn_sidecar_state_dtype=state_dtype)
        try:
            conv_state = mx.ones((1, 2, 4), dtype=mx.float32)
            rec_state = mx.arange(2 * dim, dtype=mx.float32).reshape(1, 2, dim)
            mx.eval(conv_state, rec_state)
            assert store._rht_supports(rec_state) is False
            assert store.gdn_capability_fallbacks >= 1

            ok = store.save(
                "req-gdn-fb",
                16,
                [(conv_state, rec_state)],
                lambda snap: (
                    [
                        {
                            "class_name": "ArraysCache",
                            "cache_type": "ArraysCache",
                            "meta_state": (),
                            "state": (snap[0][0], snap[0][1]),
                        }
                    ],
                    ["ArraysCache"],
                ),
                block_size=16,
            )
            assert ok is True
            loaded = store.load("req-gdn-fb", 16)
            assert loaded is not None
            _, l_rec = loaded[0]["state"]
            mx.eval(l_rec)
            assert mx.array_equal(l_rec, rec_state).item()
        finally:
            store.shutdown()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@given(
    state_dtype=st.sampled_from(["bf16", "int8", "rht_int8", "rht_int16"]),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    bad_idx=st.integers(min_value=0, max_value=7),
)
def test_gdn_verify_encode_checks_rejects_non_finite(
    state_dtype: str,
    bad_val: float,
    bad_idx: int,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_gdn_nan_"))
    try:
        store = BoundarySnapshotSSDStore(tmp_dir, gdn_sidecar_state_dtype=state_dtype)
        try:
            row = [0.25] * 8
            row[bad_idx] = bad_val
            tensor = mx.array([[row]], dtype=mx.float32)
            mx.eval(tensor)
            checks: list[tuple[str, tuple[int, ...], object]] = []
            store._encode_gdn_state(tensor, checks)
            with pytest.raises(ValueError, match="non-finite"):
                store._verify_gdn_encode_checks(checks)
            assert store.gdn_encode_failures == 1
        finally:
            store.shutdown()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@given(
    tamper_kind=st.sampled_from(
        [
            "bad_orig_dtype",
            "stray_rht_meta",
            "bad_rht_seed",
            "bad_rht_dim",
            "missing_scale",
            "zero_scale",
            "nan_scale",
            "wrong_scale_dtype",
            "wrong_scale_shape",
        ]
    ),
)
def test_gdn_decode_state_rejects_metadata_and_scale_tampering(
    tamper_kind: str,
) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_gdn_tamper_"))
    try:
        store = BoundarySnapshotSSDStore(tmp_dir, gdn_sidecar_state_dtype="rht_int8")
        try:
            tensor_q = mx.zeros((1, 2, 8), dtype=mx.int8)
            scale_ok = mx.ones((1, 2, 1), dtype=mx.float32)
            mx.eval(tensor_q, scale_ok)
            scale_key = "layer_0_state_1__scale"

            if tamper_kind == "bad_orig_dtype":
                source = {scale_key: scale_ok}
                info = {
                    "state_1_storage_codec": "int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float16",
                }
            elif tamper_kind == "stray_rht_meta":
                source = {scale_key: scale_ok}
                info = {
                    "state_1_storage_codec": "int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float32",
                    "state_1_rht_seed": "0",
                }
            elif tamper_kind == "bad_rht_seed":
                source = {scale_key: scale_ok}
                info = {
                    "state_1_storage_codec": "rht_int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float32",
                    "state_1_rht_seed": "7",
                    "state_1_rht_dim": "8",
                }
            elif tamper_kind == "bad_rht_dim":
                source = {scale_key: scale_ok}
                info = {
                    "state_1_storage_codec": "rht_int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float32",
                    "state_1_rht_seed": "0",
                    "state_1_rht_dim": "4",
                }
            elif tamper_kind == "missing_scale":
                source = {}
                info = {
                    "state_1_storage_codec": "int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float32",
                }
            elif tamper_kind == "zero_scale":
                source = {scale_key: mx.zeros((1, 2, 1), dtype=mx.float32)}
                info = {
                    "state_1_storage_codec": "int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float32",
                }
            elif tamper_kind == "nan_scale":
                source = {scale_key: mx.full((1, 2, 1), float("nan"), dtype=mx.float32)}
                info = {
                    "state_1_storage_codec": "int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float32",
                }
            elif tamper_kind == "wrong_scale_dtype":
                source = {scale_key: mx.ones((1, 2, 1), dtype=mx.float16)}
                info = {
                    "state_1_storage_codec": "int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float32",
                }
            else:  # wrong_scale_shape
                source = {scale_key: mx.ones((1, 2, 2), dtype=mx.float32)}
                info = {
                    "state_1_storage_codec": "int8_rowwise_last_axis_v1",
                    "state_1_original_dtype": "float32",
                }

            with pytest.raises(ValueError):
                store._decode_gdn_state(source, info, 0, 1, tensor_q, from_raw=False)
            assert store.gdn_decode_failures == 1
        finally:
            store.shutdown()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Family 2.4: TurboQuant/Affine Quantized KV Cache Trim, Rollback & Padding
# ---------------------------------------------------------------------------


@given(
    batch=st.integers(min_value=1, max_value=3),
    heads=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=1, max_value=16),
    dim=st.sampled_from([32, 64, 128]),
    use_8bit=st.booleans(),
    codec_seed=st.integers(min_value=0, max_value=2**31 - 1),
    data_seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_affine4_and_affine8_codec_roundtrip_bounds(
    batch: int,
    heads: int,
    seq_len: int,
    dim: int,
    use_8bit: bool,
    codec_seed: int,
    data_seed: int,
) -> None:
    codec = Affine8Codec(dim=dim, seed=codec_seed) if use_8bit else Affine4Codec(dim=dim, seed=codec_seed)
    mx.random.seed(data_seed)
    x = mx.random.normal((batch, heads, seq_len, dim), dtype=mx.float32)
    mx.eval(x)

    state = codec.quantize(x)
    rot = codec._rotate_forward(x)
    recon = codec.dequantize_rotated(state, dtype=mx.float32)
    deq = codec.dequantize(state)
    mx.eval(rot, recon, deq)

    assert recon.shape == x.shape
    assert deq.shape == x.shape
    assert bool(mx.all(mx.isfinite(recon)).item())
    assert bool(mx.all(mx.isfinite(deq)).item())

    rot_rmse = float(
        (
            mx.sqrt(mx.mean((recon - rot) ** 2))
            / mx.maximum(mx.sqrt(mx.mean(rot ** 2)), mx.array(1e-6))
        ).item()
    )
    deq_rmse = float(
        (
            mx.sqrt(mx.mean((deq - x) ** 2))
            / mx.maximum(mx.sqrt(mx.mean(x ** 2)), mx.array(1e-6))
        ).item()
    )
    tol = 0.02 if use_8bit else 0.30
    assert rot_rmse < tol
    assert deq_rmse < tol


class BatchQuantizedKVCacheStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.left_padding = [0, 2, 1]
        self.cache: BatchTurboQuantKVCache
        self.row_added = [0, 0, 0]
        self.row_trimmed = [0, 0, 0]
        self.dim = 32
        self.heads = 1

    @initialize(seed=st.integers(min_value=0, max_value=2**31 - 1))
    def init_cache(self, seed: int) -> None:
        self.cache = BatchTurboQuantKVCache(left_padding=list(self.left_padding), bits=4.0, seed=seed)

    @rule(n_new=st.integers(min_value=1, max_value=6))
    def step(self, n_new: int) -> None:
        b = len(self.row_added)
        if b == 0:
            return
        k = mx.ones((b, self.heads, n_new, self.dim), dtype=mx.float32)
        v = mx.ones((b, self.heads, n_new, self.dim), dtype=mx.float32)
        out_k, out_v = self.cache.update_and_fetch(k, v)
        mx.eval(out_k, out_v)
        for i in range(b):
            self.row_added[i] += n_new

    @rule(trim_fracs=st.lists(st.integers(min_value=0, max_value=4), min_size=3, max_size=3))
    def trim_rows(self, trim_fracs: list[int]) -> None:
        b = len(self.row_added)
        if b == 0:
            return
        counts = [
            min(
                trim_fracs[i],
                max(0, self.row_added[i] - self.row_trimmed[i] - self.left_padding[i]),
            )
            for i in range(b)
        ]
        if any(c > 0 for c in counts):
            self.cache.trim_rows(counts)
            for i in range(b):
                self.row_trimmed[i] += counts[i]

    @precondition(lambda self: max(self.row_added) > max(self.left_padding, default=0))
    @rule(keep_mask=st.lists(st.booleans(), min_size=3, max_size=3))
    def filter_rows(self, keep_mask: list[bool]) -> None:
        b = len(self.row_added)
        if b <= 1:
            return
        keep_indices = [i for i in range(b) if keep_mask[i]]
        assume(len(keep_indices) >= 1)
        old_min = min(self.left_padding[i] for i in keep_indices)
        self.cache.filter(keep_indices)
        self.row_added = [self.row_added[i] - old_min for i in keep_indices]
        self.row_trimmed = [self.row_trimmed[i] for i in keep_indices]
        self.left_padding = [self.left_padding[i] - old_min for i in keep_indices]

    @invariant()
    def check_ends_and_mask(self) -> None:
        b = len(self.row_added)
        ends = self.cache._ends()
        assert len(ends) == b
        for i in range(b):
            logical = self.row_added[i] - self.row_trimmed[i]
            assert int(self.cache.offset[i].item()) == logical - self.left_padding[i]
            if max(self.row_added) > 0:
                assert ends[i] == logical
        if b > 0 and max(self.row_added) > 0:
            mask = self.cache.make_mask(N=1, return_array=True)
            if any(p > 0 for p in self.left_padding) or len(set(ends)) > 1:
                assert mask is not None


TestBatchQuantizedKVCacheStateMachine = BatchQuantizedKVCacheStateMachine.TestCase


@given(
    pads=st.lists(st.integers(min_value=1, max_value=8), min_size=2, max_size=4),
    keep_idx=st.integers(min_value=0, max_value=3),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_batch_turboquant_filter_before_first_step_preserves_non_negative_ends(
    pads: list[int],
    keep_idx: int,
    seed: int,
) -> None:
    idx = keep_idx % len(pads)
    cache = BatchTurboQuantKVCache(left_padding=pads, bits=4.0, seed=seed)
    cache.filter([idx])
    assert all(e >= 0 for e in cache._ends())
    out_k, _ = cache.update_and_fetch(
        mx.ones((1, 1, 2, 32), dtype=mx.float32),
        mx.ones((1, 1, 2, 32), dtype=mx.float32),
    )
    mx.eval(out_k)


# ---------------------------------------------------------------------------
# Family 2.5: Batched SSD Saves & Split-GDN Mid-Batch Rollback
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=15)
@given(
    num_blocks=st.integers(min_value=2, max_value=20),
    fail_slot=st.integers(min_value=0, max_value=19),
    fail_mode=st.sampled_from(
        ["ssd_enqueue", "split_gdn_commit", "trailing_saved_flag"]
    ),
)
def test_batched_ssd_save_and_split_gdn_failure_rollback(
    num_blocks: int,
    fail_slot: int,
    fail_mode: str,
) -> None:
    """Mid-batch SSD or split-GDN failures discard trailing SSD blocks and roll back block_table in reverse."""
    block_size = 4
    fail_idx = fail_slot % num_blocks
    total_tokens = num_blocks * block_size
    tokens = list(range(total_tokens))
    is_gdn = fail_mode == "split_gdn_commit"

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_batch_ssd_"))
    try:
        ssd = PagedSSDCacheManager(
            cache_dir=tmp_dir / "ssd",
            max_size_bytes=64 << 20,
            hot_cache_max_bytes=64 << 20,
            hot_cache_only=not is_gdn,
            expected_model_name="prop-batch-model",
            gdn_ssd_split_enabled=is_gdn,
        )
        paged = PagedCacheManager(
            block_size=block_size,
            max_blocks=64,
            model_name="prop-batch-model",
            initial_blocks=64,
        )
        fake_model = SimpleNamespace(
            layers=[SimpleNamespace() for _ in range(2 if is_gdn else 1)]
        )
        cache = BlockAwarePrefixCache(
            model=fake_model,
            paged_cache_manager=paged,
            paged_ssd_cache_manager=ssd,
            gdn_ssd_split_enabled=is_gdn,
        )

        rollback_calls: list[int] = []
        real_rollback = cache._rollback_allocated_block

        def _spy_rollback(block, block_table, num_toks):
            assert block_table.block_ids[-1] == block.block_id
            rollback_calls.append(block.block_id)
            return real_rollback(block, block_table, num_toks)

        k = mx.zeros((1, 2, total_tokens, 4), dtype=mx.float16)
        v = mx.zeros((1, 2, total_tokens, 4), dtype=mx.float16)
        mx.eval(k, v)
        cache_data: list[dict] = [
            {
                "state": (k, v),
                "cache_type": "KVCache",
                "class_name": "KVCache",
                "meta_state": (total_tokens,),
            }
        ]
        boundary_snapshots = None
        if is_gdn:
            arr_state = mx.zeros((1, 2, 4), dtype=mx.float16)
            mx.eval(arr_state)
            cache_data.append(
                {
                    "state": (arr_state, arr_state),
                    "cache_type": "ArraysCache",
                    "class_name": "ArraysCache",
                    "meta_state": (),
                }
            )

            class _BoundaryProvider(dict):
                def commit_gdn_checkpoint(self, *args, **kwargs):
                    return True

            boundary_snapshots = _BoundaryProvider()

        try:
            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(cache, "_rollback_allocated_block", _spy_rollback)
                )
                if fail_mode == "ssd_enqueue":
                    enqueue_seen = 0
                    real_enqueue = ssd._enqueue_prepared_block

                    def _fail_enqueue(prepared, tensors_raw):
                        nonlocal enqueue_seen
                        idx_now = enqueue_seen
                        enqueue_seen += 1
                        if idx_now == fail_idx:
                            return False
                        return real_enqueue(prepared, tensors_raw)

                    stack.enter_context(
                        patch.object(ssd, "_enqueue_prepared_block", _fail_enqueue)
                    )
                elif fail_mode == "trailing_saved_flag":
                    seen_blocks = 0
                    real_save_blocks = ssd.save_blocks

                    def _save_with_trailing_true(
                        blocks, chunk_size=16, stop_on_error=False
                    ):
                        nonlocal seen_blocks
                        flags: list[bool] = []
                        for local_i, spec in enumerate(blocks):
                            if seen_blocks + local_i == fail_idx:
                                flags.append(False)
                            else:
                                flags.extend(
                                    real_save_blocks(
                                        [spec], chunk_size=1, stop_on_error=False
                                    )
                                )
                        seen_blocks += len(blocks)
                        return flags

                    stack.enter_context(
                        patch.object(ssd, "save_blocks", _save_with_trailing_true)
                    )
                else:
                    commit_seen = 0

                    def _fail_commit(*args, **kwargs):
                        nonlocal commit_seen
                        idx_now = commit_seen
                        commit_seen += 1
                        return idx_now < fail_idx

                    stack.enter_context(
                        patch.object(
                            cache, "_commit_split_gdn_checkpoint", _fail_commit
                        )
                    )

                table = cache.store_cache(
                    f"req-prop-{fail_mode}",
                    tokens,
                    cache_data,
                    boundary_snapshots=boundary_snapshots,
                )
            kept_ids = list(table.block_ids) if table is not None else []
            kept_tokens = table.num_tokens if table is not None else 0
            assert len(kept_ids) == fail_idx
            assert kept_tokens == fail_idx * block_size
            assert set(paged.allocated_blocks) == {0, *kept_ids}
            assert len(paged.cached_block_hash_to_block._cache) == fail_idx
            assert len(ssd._hot_cache) == fail_idx
            assert len(rollback_calls) >= 1

            # Verify every committed prefix block is present on SSD and no trailing block leaked.
            parent_hash = None
            for idx in range(num_blocks):
                blk_tokens = tokens[idx * block_size : (idx + 1) * block_size]
                bhash = compute_block_hash(
                    parent_hash, blk_tokens, model_name="prop-batch-model"
                )
                parent_hash = bhash
                assert ssd.has_block(bhash) is (idx < fail_idx)
        finally:
            ssd.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=12, ci_stateful_step_count=8)
class BatchedSSDSaveRollbackStateMachine(RuleBasedStateMachine):
    """Stateful fuzzing of repeated multi-block store_cache flushes with injected SSD/GDN failures."""

    def __init__(self) -> None:
        super().__init__()
        self.block_size = 4
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_batch_sm_"))
        self.ssd = PagedSSDCacheManager(
            cache_dir=self.tmp_dir / "ssd",
            max_size_bytes=64 << 20,
            hot_cache_max_bytes=64 << 20,
            hot_cache_only=False,
            expected_model_name="prop-sm-model",
            gdn_ssd_split_enabled=True,
        )
        self.paged = PagedCacheManager(
            block_size=self.block_size,
            max_blocks=96,
            model_name="prop-sm-model",
            initial_blocks=96,
        )
        self.cache = BlockAwarePrefixCache(
            model=SimpleNamespace(layers=[SimpleNamespace(), SimpleNamespace()]),
            paged_cache_manager=self.paged,
            paged_ssd_cache_manager=self.ssd,
            gdn_ssd_split_enabled=True,
        )
        self._real_enqueue = self.ssd._enqueue_prepared_block
        self._real_rollback = self.cache._rollback_allocated_block
        self.committed_hashes: set[bytes] = set()
        self.rejected_hashes: set[bytes] = set()
        self.req_seq = 0
        self.token_base = 0

    def teardown(self) -> None:
        self.ssd.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    @rule(
        num_blocks=st.integers(min_value=1, max_value=6),
        fail_mode=st.sampled_from(["none", "ssd_enqueue", "split_gdn"]),
        fail_slot=st.integers(min_value=0, max_value=5),
    )
    def store_batch(self, num_blocks: int, fail_mode: str, fail_slot: int) -> None:
        self.req_seq += 1
        total_tokens = num_blocks * self.block_size
        tokens = [self.token_base + i for i in range(total_tokens)]
        self.token_base += 100

        expected_hashes: list[bytes] = []
        parent_hash = None
        for idx in range(num_blocks):
            blk_tokens = tokens[idx * self.block_size : (idx + 1) * self.block_size]
            h = compute_block_hash(parent_hash, blk_tokens, model_name="prop-sm-model")
            expected_hashes.append(h)
            parent_hash = h

        fail_idx = num_blocks if fail_mode == "none" else (fail_slot % num_blocks)

        def _spy_rollback(block, block_table, num_toks):
            assert block_table.block_ids[-1] == block.block_id
            return self._real_rollback(block, block_table, num_toks)

        enqueue_seen = 0

        def _maybe_fail_enqueue(prepared, tensors_raw):
            nonlocal enqueue_seen
            idx_now = enqueue_seen
            enqueue_seen += 1
            if fail_mode == "ssd_enqueue" and idx_now == fail_idx:
                return False
            return self._real_enqueue(prepared, tensors_raw)

        commit_seen = 0

        def _maybe_fail_commit(*args, **kwargs):
            nonlocal commit_seen
            idx_now = commit_seen
            commit_seen += 1
            return not (fail_mode == "split_gdn" and idx_now >= fail_idx)

        class _BoundaryProvider(dict):
            def commit_gdn_checkpoint(self, *args, **kwargs):
                return True

        k = mx.zeros((1, 2, total_tokens, 4), dtype=mx.float16)
        v = mx.zeros((1, 2, total_tokens, 4), dtype=mx.float16)
        arr_state = mx.zeros((1, 2, 4), dtype=mx.float16)
        mx.eval(k, v, arr_state)
        with (
            patch.object(self.cache, "_rollback_allocated_block", _spy_rollback),
            patch.object(self.ssd, "_enqueue_prepared_block", _maybe_fail_enqueue),
            patch.object(
                self.cache, "_commit_split_gdn_checkpoint", _maybe_fail_commit
            ),
        ):
            table = self.cache.store_cache(
                f"sm-req-{self.req_seq}",
                tokens,
                [
                    {
                        "state": (k, v),
                        "cache_type": "KVCache",
                        "class_name": "KVCache",
                        "meta_state": (total_tokens,),
                    },
                    {
                        "state": (arr_state, arr_state),
                        "cache_type": "ArraysCache",
                        "class_name": "ArraysCache",
                        "meta_state": (),
                    },
                ],
                boundary_snapshots=_BoundaryProvider(),
            )
        kept_ids = list(table.block_ids) if table is not None else []
        assert len(kept_ids) == fail_idx
        self.committed_hashes.update(expected_hashes[:fail_idx])
        self.rejected_hashes.update(expected_hashes[fail_idx:])

    @invariant()
    def check_pool_and_ssd_consistency(self) -> None:
        st_pool = self.paged.get_stats()
        assert st_pool.allocated_blocks + st_pool.free_blocks == st_pool.total_blocks
        assert len(self.paged.cached_block_hash_to_block._cache) == len(
            self.committed_hashes
        )
        assert len(self.ssd._hot_cache) == len(self.committed_hashes)
        for h in self.committed_hashes:
            assert h in self.paged.cached_block_hash_to_block._cache
            assert self.ssd.has_block(h)
        for h in self.rejected_hashes:
            assert h not in self.paged.cached_block_hash_to_block._cache
            assert not self.ssd.has_block(h)


TestBatchedSSDSaveRollbackStateMachine = BatchedSSDSaveRollbackStateMachine.TestCase
