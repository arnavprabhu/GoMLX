# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for Subsystem 2: Prefix & Paged SSD Cache (Families 2.1-2.4)."""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from collections import Counter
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

from omlx.affine4 import Affine4Codec, Affine8Codec, BatchAffine4KVCache
from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from omlx.cache.paged_cache import (
    _TAIL_INDEX_PER_PARENT,
    BlockHash,
    PagedCacheManager,
    compute_block_hash,
)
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
from omlx.turboquant_kv import BatchTurboQuantKVCache, _state_length

from .conftest import profile_settings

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
        st.floats(
            min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
        ),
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
            v = mx.array([x * 0.5 for x in values], dtype=mx.float32).reshape(
                1, 1, 4, 4
            )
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


class _MockBudgetOwner:
    """Lightweight hot-cache owner recording shrink_to eviction callbacks."""

    def __init__(
        self, owner_idx: int, eviction_log: list[tuple[int, bytes, int]]
    ) -> None:
        self.owner_idx = owner_idx
        self.cached: dict[bytes, int] = {}
        self._eviction_log = eviction_log

    def _hot_cache_remove(
        self, block_hash: bytes, update_budget: bool = True
    ) -> int | None:
        assert update_budget is False
        return self.cached.pop(block_hash, None)

    def _handle_hot_cache_eviction(self, block_hash: bytes, evicted: int) -> None:
        self._eviction_log.append((self.owner_idx, block_hash, evicted))


@profile_settings(ci_max_examples=25, ci_stateful_step_count=15)
class SharedHotCacheBudgetStateMachine(RuleBasedStateMachine):
    hashes = Bundle("hashes")

    def __init__(self) -> None:
        super().__init__()
        self.max_bytes = 1000
        self.budget = SharedHotCacheBudget(max_bytes=self.max_bytes)
        self.eviction_log: list[tuple[int, bytes, int]] = []
        self.owners = [
            _MockBudgetOwner(0, self.eviction_log),
            _MockBudgetOwner(1, self.eviction_log),
            _MockBudgetOwner(2, self.eviction_log),
        ]
        self.owner_idx_by_id = {id(o): o.owner_idx for o in self.owners}
        self.sizes: dict[tuple[int, bytes], int] = {}
        self.parents: dict[tuple[int, bytes], bytes | None] = {}
        self.seq = 0

    def _would_create_cycle(
        self, owner_idx: int, block_hash: bytes, parent_hash: bytes | None
    ) -> bool:
        cur = parent_hash
        seen: set[bytes] = {block_hash}
        while cur is not None:
            if cur in seen:
                return True
            seen.add(cur)
            cur = self.parents.get((owner_idx, cur))
        return False

    def _assert_leaf_first_evictions(
        self,
        victims: list[tuple[int, bytes]],
        protected_hashes: set[bytes],
    ) -> None:
        """Replay victims against pre-eviction model and assert leaf-first eviction."""
        for owner_idx, vh in victims:
            assert vh not in protected_hashes
            key = (owner_idx, vh)
            assert key in self.sizes
            active_parents = {
                (oid, p) for (oid, _bh), p in self.parents.items() if p is not None
            }
            unprotected_leaves = {
                k
                for k in self.sizes
                if k[1] not in protected_hashes and k not in active_parents
            }
            if unprotected_leaves:
                assert (
                    key in unprotected_leaves
                ), f"Evicted non-leaf {key} while unprotected leaves {unprotected_leaves} existed"
            self.sizes.pop(key)
            self.parents.pop(key)

    @rule(
        target=hashes,
        owner_idx=st.integers(min_value=0, max_value=2),
        size=st.integers(min_value=50, max_value=1200),
        parent_mode=st.sampled_from(["none", "existing", "unrooted"]),
        existing_hash=st.one_of(st.none(), hashes),
        overwrite_existing=st.booleans(),
    )
    def put_entry(
        self,
        owner_idx: int,
        size: int,
        parent_mode: str,
        existing_hash: bytes | None,
        overwrite_existing: bool,
    ) -> bytes:
        owner = self.owners[owner_idx]
        if overwrite_existing and existing_hash is not None:
            h = existing_hash
        else:
            self.seq += 1
            h = f"h-{self.seq}".encode()

        if parent_mode == "existing" and existing_hash is not None:
            parent_hash: bytes | None = (
                existing_hash
                if (owner_idx, existing_hash) in self.sizes
                and not self._would_create_cycle(owner_idx, h, existing_hash)
                else None
            )
        elif parent_mode == "unrooted":
            parent_hash = f"missing-{self.seq}".encode()
        else:
            parent_hash = None

        victims = self.budget.put(owner, h, size, parent_hash=parent_hash)

        # Mirror _pop(key) on overwrite before oversized check
        self.sizes.pop((owner_idx, h), None)
        self.parents.pop((owner_idx, h), None)
        owner.cached.pop(h, None)

        if size > self.max_bytes:
            assert victims == [(owner, h)]
            return h

        self.sizes[(owner_idx, h)] = size
        self.parents[(owner_idx, h)] = parent_hash
        owner.cached[h] = size

        victim_keys = [(self.owner_idx_by_id[id(own)], vh) for own, vh in victims]
        self._assert_leaf_first_evictions(victim_keys, protected_hashes=set())
        for v_owner_idx, vh in victim_keys:
            self.owners[v_owner_idx].cached.pop(vh, None)
        return h

    @rule(
        owner_idx=st.integers(min_value=0, max_value=2),
        h=hashes,
        repeat=st.sampled_from([1, 1, 1, 70]),
    )
    def touch_entry(self, owner_idx: int, h: bytes, repeat: int) -> None:
        owner = self.owners[owner_idx]
        for _ in range(repeat):
            self.budget.touch(owner, h)

    @rule(owner_idx=st.integers(min_value=0, max_value=2), h=hashes)
    def forget_entry(self, owner_idx: int, h: bytes) -> None:
        owner = self.owners[owner_idx]
        self.budget.forget(owner, h)
        self.sizes.pop((owner_idx, h), None)
        self.parents.pop((owner_idx, h), None)
        owner.cached.pop(h, None)

    @rule(owner_idx=st.integers(min_value=0, max_value=2))
    def forget_owner(self, owner_idx: int) -> None:
        owner = self.owners[owner_idx]
        self.budget.forget_owner(owner)
        for key in [k for k in self.sizes if k[0] == owner_idx]:
            self.sizes.pop(key, None)
            self.parents.pop(key, None)
        owner.cached.clear()

    @rule(
        target_bytes=st.integers(min_value=0, max_value=1100),
        protected_list=st.lists(hashes, max_size=3),
    )
    def shrink_to(self, target_bytes: int, protected_list: list[bytes]) -> None:
        protected = set(protected_list)
        before_total = sum(self.sizes.values())
        releasable = self.budget.releasable_bytes(protected)
        expected_releasable = sum(
            sz for (_oid, bh), sz in self.sizes.items() if bh not in protected
        )
        assert releasable == expected_releasable

        self.eviction_log.clear()

        freed = self.budget.shrink_to(target_bytes, protected_hashes=protected)

        evicted_keys = [(oid, bh) for oid, bh, _sz in self.eviction_log]
        evicted_sum = sum(sz for _oid, _bh, sz in self.eviction_log)

        assert freed == evicted_sum
        assert freed <= releasable
        assert self.budget.total_bytes == before_total - freed

        self._assert_leaf_first_evictions(evicted_keys, protected_hashes=protected)

        remaining_unprotected = [k for k in self.sizes if k[1] not in protected]
        if self.budget.total_bytes > target_bytes:
            assert not remaining_unprotected

    @invariant()
    def check_budget_and_tail_eviction(self) -> None:
        expected_total = sum(self.sizes.values())
        assert self.budget.total_bytes == expected_total
        assert self.budget.remaining_bytes == max(0, self.max_bytes - expected_total)
        assert self.budget.total_bytes <= self.max_bytes

        # _entries exact correspondence with model
        expected_entry_keys = {(id(self.owners[oid]), bh) for oid, bh in self.sizes}
        assert set(self.budget._entries.keys()) == expected_entry_keys
        for (oid, bh), sz in self.sizes.items():
            entry = self.budget._entries[(id(self.owners[oid]), bh)]
            assert entry.size_bytes == sz
            assert entry.parent_hash == self.parents[(oid, bh)]

        # _children exactness (no stale or zero-count entries)
        expected_children = Counter(
            (key[0], entry.parent_hash) for key, entry in self.budget._entries.items()
        )
        assert self.budget._children == expected_children
        assert all(count > 0 for count in self.budget._children.values())

        # _leaf_heap size bound, min-heap property, and live-leaf coherence
        heap = self.budget._leaf_heap
        assert len(heap) <= max(64, 4 * len(self.budget._entries))
        for i in range(len(heap)):
            left = 2 * i + 1
            right = 2 * i + 2
            if left < len(heap):
                assert heap[i] <= heap[left]
            if right < len(heap):
                assert heap[i] <= heap[right]

        expected_leaves = {
            (entry.order, key)
            for key, entry in self.budget._entries.items()
            if key not in self.budget._children
        }
        valid_heap_leaves = {
            (order, key)
            for order, key in heap
            if key in self.budget._entries
            and self.budget._entries[key].order == order
            and key not in self.budget._children
        }
        assert valid_heap_leaves == expected_leaves

        # releasable_bytes accuracy
        assert self.budget.releasable_bytes(set()) == expected_total
        all_hashes = {bh for _oid, bh in self.sizes}
        assert self.budget.releasable_bytes(all_hashes) == 0
        if all_hashes:
            sample_protected = {next(iter(all_hashes))}
            expected_partial = sum(
                sz
                for (_oid, bh), sz in self.sizes.items()
                if bh not in sample_protected
            )
            assert self.budget.releasable_bytes(sample_protected) == expected_partial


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
            st.floats(
                min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False
            ),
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
        cache = VisionFeatureSSDCache(
            cache_dir=tmp_dir, max_size_bytes=10 * 1024 * 1024
        )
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

            err_val = mx.max(mx.abs(l_rec - rec_state)).item()
            if isinstance(err_val, complex):
                err_val = err_val.real
            max_err = float(err_val)
            mag_val = mx.max(mx.abs(rec_state)).item()
            if isinstance(mag_val, complex):
                mag_val = mag_val.real
            max_mag = max(float(mag_val), 1e-6)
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

            checks: list[tuple[str, str, str, object]] = []
            with pytest.raises(ValueError):
                store._decode_gdn_state(
                    source, info, 0, 1, tensor_q, from_raw=False, checks=checks
                )
                if tamper_kind in {"zero_scale", "nan_scale"}:
                    store._verify_gdn_decode_checks(checks)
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
    codec = (
        Affine8Codec(dim=dim, seed=codec_seed)
        if use_8bit
        else Affine4Codec(dim=dim, seed=codec_seed)
    )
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
            / mx.maximum(mx.sqrt(mx.mean(rot**2)), mx.array(1e-6))
        ).item()
    )
    deq_rmse = float(
        (
            mx.sqrt(mx.mean((deq - x) ** 2))
            / mx.maximum(mx.sqrt(mx.mean(x**2)), mx.array(1e-6))
        ).item()
    )
    tol = 0.02 if use_8bit else 0.30
    assert rot_rmse < tol
    assert deq_rmse < tol


@profile_settings(ci_max_examples=20, ci_stateful_step_count=12)
class BatchQuantizedKVCacheStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.left_padding = [0, 2, 1]
        self.cache: BatchTurboQuantKVCache
        self.row_ends = [0, 0, 0]
        self.offsets = [0, -2, -1]
        self.has_stepped = False
        self.bits = 4.0
        self.dim = 32
        self.seed = 0
        self.heads = 1

    @initialize(
        init_lp=st.sampled_from([[0], [2], [0, 2, 1], [2, 4, 1]]),
        bits=st.sampled_from([2.0, 3.0, 4.0]),
        dim=st.sampled_from([32, 72, 80]),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    def init_cache(self, init_lp: list[int], bits: float, dim: int, seed: int) -> None:
        self.bits = bits
        self.dim = dim
        self.seed = seed
        self.left_padding = list(init_lp)
        self.row_ends = [0] * len(init_lp)
        self.offsets = [-p for p in self.left_padding]
        self.has_stepped = False
        self.cache = BatchTurboQuantKVCache(
            left_padding=list(self.left_padding), bits=bits, seed=seed
        )

    @precondition(lambda self: not self.has_stepped and len(self.row_ends) > 0)
    @rule(
        extra_pad=st.lists(
            st.integers(min_value=0, max_value=2), min_size=3, max_size=3
        )
    )
    def prepare_left_padding(self, extra_pad: list[int]) -> None:
        b = len(self.row_ends)
        lp_add = extra_pad[:b]
        self.cache.prepare(left_padding=lp_add)
        for i in range(b):
            self.left_padding[i] += lp_add[i]
            self.offsets[i] -= lp_add[i]

    @rule(n_new=st.integers(min_value=1, max_value=6))
    def step(self, n_new: int) -> None:
        b = len(self.row_ends)
        if b == 0:
            return
        k = mx.ones((b, self.heads, n_new, self.dim), dtype=mx.float32)
        v = mx.ones((b, self.heads, n_new, self.dim), dtype=mx.float32)
        out_k, out_v = self.cache.update_and_fetch(k, v)
        mx.eval(out_k, out_v)
        self.has_stepped = True
        for i in range(b):
            self.row_ends[i] += n_new
            self.offsets[i] += n_new
        phys = max(self.row_ends)
        assert _state_length(self.cache._unwrap(out_k)) == phys
        assert _state_length(self.cache._unwrap(out_v)) == phys

    @precondition(lambda self: len(self.row_ends) > 0)
    @rule(
        n_new=st.integers(min_value=2, max_value=5),
        rp_raw=st.lists(st.integers(min_value=0, max_value=3), min_size=6, max_size=6),
    )
    def prepare_and_finalize_right_padding(self, n_new: int, rp_raw: list[int]) -> None:
        b = len(self.row_ends)
        rp = [min(rp_raw[i], n_new - 1) for i in range(b)]
        self.cache.prepare(right_padding=rp)
        k = mx.ones((b, self.heads, n_new, self.dim), dtype=mx.float32)
        v = mx.ones((b, self.heads, n_new, self.dim), dtype=mx.float32)
        out_k, out_v = self.cache.update_and_fetch(k, v)
        mx.eval(out_k, out_v)
        self.has_stepped = True
        for i in range(b):
            self.row_ends[i] += n_new
            self.offsets[i] += n_new
        phys = max(self.row_ends)
        assert _state_length(self.cache._unwrap(out_k)) == phys
        assert _state_length(self.cache._unwrap(out_v)) == phys
        self.cache.finalize()
        if max(rp) > 0:
            phys = max(self.row_ends)
            for i in range(b):
                shift = phys - self.row_ends[i]
                self.left_padding[i] += shift + rp[i]
                self.offsets[i] -= rp[i]
                self.row_ends[i] = phys

    @precondition(lambda self: len(self.row_ends) > 0)
    @rule(n=st.integers(min_value=0, max_value=8))
    def trim_uniform(self, n: int) -> None:
        b = len(self.row_ends)
        trimmed = self.cache.trim(n)
        if len(set(self.row_ends)) > 1:
            counts = [min(n, max(0, self.offsets[i])) for i in range(b)]
            assert trimmed == max(counts)
            for i in range(b):
                self.row_ends[i] -= counts[i]
                self.offsets[i] -= counts[i]
        else:
            expected = max(0, min(n, max(self.row_ends), min(self.offsets)))
            assert trimmed == expected
            for i in range(b):
                self.row_ends[i] -= expected
                self.offsets[i] -= expected

    @precondition(lambda self: len(self.row_ends) > 0)
    @rule(
        trim_fracs=st.lists(
            st.integers(min_value=0, max_value=6), min_size=6, max_size=6
        ),
        uniform_raw=st.booleans(),
    )
    def trim_rows(self, trim_fracs: list[int], uniform_raw: bool) -> None:
        b = len(self.row_ends)
        raw_counts = [trim_fracs[0]] * b if uniform_raw else trim_fracs[:b]
        clamped = [min(raw_counts[i], max(0, self.offsets[i])) for i in range(b)]
        trimmed = self.cache.trim_rows(raw_counts)
        assert trimmed == max(clamped)
        for i in range(b):
            self.row_ends[i] -= clamped[i]
            self.offsets[i] -= clamped[i]

    @precondition(lambda self: self.has_stepped and len(self.row_ends) > 0)
    @rule()
    def align_row_ends(self) -> None:
        self.cache._align_row_ends()
        phys = max(self.row_ends)
        for i in range(len(self.row_ends)):
            shift = phys - self.row_ends[i]
            self.left_padding[i] += shift
            self.row_ends[i] = phys

    @precondition(
        lambda self: len(self.row_ends) > 1
        and (not self.has_stepped or all(o >= 0 for o in self.offsets))
    )
    @rule(keep_mask=st.lists(st.booleans(), min_size=6, max_size=6))
    def filter_rows(self, keep_mask: list[bool]) -> None:
        b = len(self.row_ends)
        keep_indices = [i for i in range(b) if keep_mask[i]]
        assume(len(keep_indices) >= 1)
        old_min = min(self.left_padding[i] for i in keep_indices)
        self.cache.filter(keep_indices)
        if self.has_stepped:
            self.row_ends = [self.row_ends[i] - old_min for i in keep_indices]
            self.offsets = [self.offsets[i] for i in keep_indices]
        else:
            self.row_ends = [0 for _ in keep_indices]
            self.offsets = [self.offsets[i] + old_min for i in keep_indices]
        self.left_padding = [self.left_padding[i] - old_min for i in keep_indices]

    @precondition(lambda self: len(self.row_ends) <= 4)
    @rule(
        other_pad=st.integers(min_value=0, max_value=2),
        other_len=st.integers(min_value=1, max_value=4),
    )
    def extend_batch(self, other_pad: int, other_len: int) -> None:
        other_lp = [0, other_pad]
        other = BatchTurboQuantKVCache(
            left_padding=list(other_lp), bits=self.bits, seed=self.seed
        )
        n_tok = other_pad + other_len
        ok, ov = other.update_and_fetch(
            mx.ones((2, self.heads, n_tok, self.dim), dtype=mx.float32),
            mx.ones((2, self.heads, n_tok, self.dim), dtype=mx.float32),
        )
        mx.eval(ok, ov)
        other_ends = [n_tok, n_tok]
        other_offsets = [n_tok - p for p in other_lp]

        s_idx = max(self.row_ends) if self.has_stepped else 0
        o_idx = max(other_ends)
        if self.has_stepped:
            self_lp_a = [
                lp + (s_idx - re) for lp, re in zip(self.left_padding, self.row_ends)
            ]
        else:
            self_lp_a = list(self.left_padding)
        max_idx = max(s_idx, o_idx)

        self.cache.extend(other)
        self.left_padding = [p + (max_idx - s_idx) for p in self_lp_a] + [
            p + (max_idx - o_idx) for p in other_lp
        ]
        self.offsets = self.offsets + other_offsets
        self.row_ends = [max_idx] * len(self.offsets)
        self.has_stepped = True

    @precondition(
        lambda self: self.has_stepped
        and len(self.row_ends) > 0
        and all(o >= 0 for o in self.offsets)
    )
    @rule(idx_raw=st.integers(min_value=0, max_value=5))
    def extract_row(self, idx_raw: int) -> None:
        i = idx_raw % len(self.row_ends)
        single = self.cache.extract(i)
        assert single.offset == self.offsets[i]
        assert single._head_dim == self.dim
        assert len(single.meta_state) >= 6 and int(single.meta_state[5]) == self.dim

    @precondition(
        lambda self: self.has_stepped
        and len(self.row_ends) > 0
        and all(o > 0 for o in self.offsets)
    )
    @rule()
    def merge_roundtrip(self) -> None:
        singles = [self.cache.extract(i) for i in range(len(self.row_ends))]
        self.cache = BatchTurboQuantKVCache.merge(singles)
        max_len = max(self.offsets)
        self.left_padding = [max_len - o for o in self.offsets]
        self.row_ends = [max_len] * len(self.offsets)

    @invariant()
    def check_ends_and_mask(self) -> None:
        b = len(self.row_ends)
        ends = self.cache._ends()
        assert len(ends) == b
        phys = max(self.row_ends) if b > 0 else 0
        assert self.cache._idx == phys
        assert int(self.cache.meta_state[0]) == phys
        if self.has_stepped:
            assert self.cache._head_dim == self.dim
            ks, vs = self.cache.state
            assert ks is not None and vs is not None
            assert _state_length(ks) == phys
            assert _state_length(vs) == phys
        else:
            assert self.cache.state == (None, None)
        for i in range(b):
            lp_val = int(self.cache.left_padding[i].item())
            assert lp_val == self.left_padding[i]
            off_val = (
                int(self.cache.offset)
                if isinstance(self.cache.offset, int)
                else int(self.cache.offset[i].item())
            )
            assert off_val == self.offsets[i]
            assert ends[i] == self.row_ends[i]
            assert lp_val + off_val == ends[i]
        if b > 0 and self.has_stepped and max(self.row_ends) > 0:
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
    assert cache._ends() == [0]
    assert cache._idx == 0
    assert int(cache.left_padding[0].item()) + int(cache.offset[0].item()) == (
        cache._phys_end
    )
    assert cache.state == (None, None)
    out_k, _ = cache.update_and_fetch(
        mx.ones((1, 1, 2, 32), dtype=mx.float32),
        mx.ones((1, 1, 2, 32), dtype=mx.float32),
    )
    mx.eval(out_k)
    assert cache._ends() == [2]
    assert cache._idx == 2
    assert int(cache.left_padding[0].item()) + int(cache.offset[0].item()) == (
        cache._phys_end
    )
    ks, vs = cache.state
    assert ks is not None and vs is not None
    assert _state_length(ks) == 2 and _state_length(vs) == 2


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


@given(
    token_count=st.integers(min_value=4, max_value=256),
    use_copy_fallback=st.booleans(),
    keep=st.booleans(),
)
def test_prop_boundary_snapshot_take_staged_file_keep_semantics(
    token_count: int,
    use_copy_fallback: bool,
    keep: bool,
) -> None:
    """take_staged_file(keep=True) preserves staged file and registry under link or copy fallback."""
    import tempfile
    from pathlib import Path

    from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore

    with tempfile.TemporaryDirectory() as tmp:
        store = BoundarySnapshotSSDStore(Path(tmp) / "cache")
        try:
            tensor = mx.ones((1, 2, 4), dtype=mx.float16)
            mx.eval(tensor)
            extracted = [
                {
                    "state": (tensor,),
                    "cache_type": "ArraysCache",
                    "class_name": "ArraysCache",
                    "meta_state": (),
                }
            ]
            store.save(
                "req-prop", token_count, [object()], lambda _c: (extracted, None)
            )

            if use_copy_fallback:
                with patch("os.link", side_effect=OSError("no hard links")):
                    detached = store.take_staged_file(
                        "req-prop", token_count, keep=keep
                    )
            else:
                detached = store.take_staged_file("req-prop", token_count, keep=keep)

            assert detached is not None and detached.is_file()
            assert store.has("req-prop", token_count) is keep
            if keep:
                assert store._file_path("req-prop", token_count).is_file()
            detached.unlink(missing_ok=True)
        finally:
            store.shutdown()


@given(
    num_blocks=st.integers(min_value=1, max_value=6),
    stop_at=st.integers(min_value=0, max_value=6),
)
def test_prop_store_cache_should_stop_bounds_blocks_and_conserves_pool(
    num_blocks: int,
    stop_at: int,
) -> None:
    """store_cache(should_stop=...) stops before the stop_at block and conserves pool blocks."""
    import tempfile
    from pathlib import Path

    block_size = 4
    total_tokens = num_blocks * block_size
    tokens = list(range(10, 10 + total_tokens))
    with tempfile.TemporaryDirectory() as tmp:
        paged = PagedCacheManager(
            block_size=block_size,
            max_blocks=16,
            initial_blocks=16,
            model_name="prop-stop",
        )
        ssd = PagedSSDCacheManager(
            cache_dir=Path(tmp) / "ssd",
            max_size_bytes=16 * 1024**2,
            hot_cache_max_bytes=4 * 1024**2,
            hot_cache_only=True,
        )
        cache = BlockAwarePrefixCache(
            model=SimpleNamespace(layers=[object()]),
            paged_cache_manager=paged,
            paged_ssd_cache_manager=ssd,
        )
        try:
            k = mx.zeros((1, 2, total_tokens, 4), dtype=mx.float16)
            v = mx.zeros((1, 2, total_tokens, 4), dtype=mx.float16)
            mx.eval(k, v)
            checks = 0

            def should_stop() -> bool:
                nonlocal checks
                should = checks >= stop_at
                checks += 1
                return should

            table = cache.store_cache(
                "req-stop",
                tokens,
                [
                    {
                        "state": (k, v),
                        "cache_type": "KVCache",
                        "class_name": "KVCache",
                        "meta_state": (total_tokens,),
                    }
                ],
                should_stop=should_stop,
            )
            expected_blocks = min(num_blocks, stop_at)
            if expected_blocks == 0:
                assert table is None or len(table.block_ids) == 0
            else:
                assert table is not None
                assert len(table.block_ids) == expected_blocks
                assert table.num_tokens == expected_blocks * block_size
                paged.release_for_eviction(table.block_ids)
            cache.clear_request_entry("req-stop")
            st_pool = paged.get_stats()
            assert (
                st_pool.allocated_blocks + st_pool.free_blocks == st_pool.total_blocks
            )
        finally:
            ssd.close()


class PagedCacheManagerStateMachine(RuleBasedStateMachine):
    """Stateful fuzzing of PagedCacheManager pool, refcount, tail cap, and eviction invariants."""

    def __init__(self) -> None:
        super().__init__()
        self.mgr = PagedCacheManager(
            block_size=4,
            max_blocks=8,
            initial_blocks=4,
            model_name="prop-paged-sm",
        )
        self.hash_seq = 0
        self.tail_seq = 0

    @rule(
        token_count=st.integers(min_value=0, max_value=4), register_hash=st.booleans()
    )
    def allocate(self, token_count: int, register_hash: bool) -> None:
        block = self.mgr.allocate_block()
        if block is None:
            assert len(self.mgr.blocks) == self.mgr.max_blocks
            assert all(b.ref_count > 0 for b in self.mgr.blocks if not b.is_null)
            return
        self.mgr.set_block_token_count(block, token_count)
        if register_hash:
            self.hash_seq += 1
            tokens = [
                self.hash_seq,
                self.hash_seq + 1,
                self.hash_seq + 2,
                self.hash_seq + 3,
            ]
            self.mgr.register_block_hash(block, tokens)

    @rule(
        idx=st.integers(min_value=0, max_value=7),
        token_count=st.integers(min_value=0, max_value=4),
    )
    def set_token_count(self, idx: int, token_count: int) -> None:
        if idx < len(self.mgr.blocks):
            self.mgr.set_block_token_count(self.mgr.blocks[idx], token_count)

    @rule(idx=st.integers(min_value=0, max_value=9))
    def increment_ref(self, idx: int) -> None:
        self.mgr.increment_ref(idx)

    @rule(idx=st.integers(min_value=0, max_value=9))
    def free_block(self, idx: int) -> None:
        self.mgr.free_block(idx)

    @rule(idx=st.integers(min_value=0, max_value=9))
    def release_for_eviction(self, idx: int) -> None:
        self.mgr.release_for_eviction([idx])

    @rule(idx=st.integers(min_value=0, max_value=7))
    def touch_block(self, idx: int) -> None:
        if idx < len(self.mgr.blocks):
            self.mgr.touch([self.mgr.blocks[idx]])

    @rule(idx=st.integers(min_value=-5, max_value=9))
    def evict_permanently(self, idx: int) -> None:
        evicted = self.mgr.evict_block_permanently(idx)
        if idx < 0 or idx >= len(self.mgr.blocks):
            assert evicted is False

    @rule(
        parent_idx=st.integers(min_value=0, max_value=2),
        count=st.integers(min_value=1, max_value=8),
        shared=st.booleans(),
    )
    def register_tail_blocks(self, parent_idx: int, count: int, shared: bool) -> None:
        parent_hash = (
            None if parent_idx == 0 else BlockHash(f"parent-{parent_idx}".encode())
        )
        for _ in range(count):
            self.tail_seq += 1
            tail_hash = BlockHash(f"tail-{self.tail_seq:06d}".encode())
            self.mgr.register_tail_block(
                parent_hash, tail_hash, token_count=2, shared=shared
            )

    @invariant()
    def check_paged_cache_invariants(self) -> None:
        stats = self.mgr.get_stats()
        total = len(self.mgr.blocks)
        assert stats.total_blocks == total
        assert stats.allocated_blocks == len(self.mgr.allocated_blocks)
        assert stats.free_blocks == self.mgr.free_block_queue.num_free_blocks
        assert stats.allocated_blocks + stats.free_blocks == total

        free_ids: set[int] = set()
        node = self.mgr.free_block_queue.fake_head.next_free_block
        while node is not None and node is not self.mgr.free_block_queue.fake_tail:
            assert node.block_id not in free_ids
            free_ids.add(node.block_id)
            assert node.prev_free_block is not None
            assert node.next_free_block is not None
            node = node.next_free_block
        assert len(free_ids) == self.mgr.free_block_queue.num_free_blocks

        expected_tokens = 0
        for block in self.mgr.blocks:
            in_alloc = block.block_id in self.mgr.allocated_blocks
            in_free = block.block_id in free_ids
            assert in_alloc != in_free
            assert (block.next_free_block is not None) == in_free
            assert (block.prev_free_block is not None) == in_free
            assert block.ref_count >= 0
            if block.ref_count > 0:
                assert in_alloc
            if in_free:
                assert block.ref_count == 0
                assert block.token_count == 0
                assert block.block_hash is None
            else:
                expected_tokens += block.token_count

        assert stats.total_tokens_cached >= 0
        assert stats.total_tokens_cached == expected_tokens

        for tails in self.mgr._tail_index.values():
            assert len(tails) <= _TAIL_INDEX_PER_PARENT


TestPagedCacheManagerStateMachine = PagedCacheManagerStateMachine.TestCase


@profile_settings(ci_max_examples=10)
@given(
    use_metadata=st.booleans(),
    warm_idx=st.integers(min_value=0, max_value=2),
    ram_only_blocks=st.integers(min_value=1, max_value=4),
)
def test_ssd_read_mtime_lru_reopen_and_hot_cache_only_close(
    use_metadata: bool,
    warm_idx: int,
    ram_only_blocks: int,
) -> None:
    import logging
    import os
    import shutil

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_ssd_utime_"))
    try:
        cache_dir = tmp_dir / "ssd"
        hashes = [bytes([i + 1]) * 32 for i in range(3)]
        k = mx.ones((1, 2, 8, 8), dtype=mx.float16)
        v = mx.ones((1, 2, 8, 8), dtype=mx.float16)
        mx.eval(k, v)

        writer = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 << 20,
            hot_cache_max_bytes=0,
            expected_model_name="prop-utime",
        )
        try:
            for h in hashes:
                assert writer.save_block(h, [(k, v)], 8, model_name="prop-utime")
        finally:
            writer.close()

        reader = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=64 << 20,
            hot_cache_max_bytes=0,
            expected_model_name="prop-utime",
        )
        try:
            for idx, h in enumerate(hashes):
                ts = 1_000_000_000 + idx * 100
                meta = reader._index.get(h)
                assert meta is not None
                os.utime(meta.file_path, (ts, ts))
            warm_hash = hashes[warm_idx]
            if use_metadata:
                loaded, _ = reader.load_block_with_metadata(warm_hash)
                assert loaded is not None
            else:
                assert reader.load_block(warm_hash) is not None
            warm_meta = reader._index.get(warm_hash)
            assert warm_meta is not None
            warm_path = Path(warm_meta.file_path)
            one_block_limit = warm_path.stat().st_size + 64
        finally:
            reader.close()

        reopened = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=one_block_limit,
            hot_cache_max_bytes=0,
            expected_model_name="prop-utime",
        )
        try:
            assert reopened.has_block(warm_hash)
            for idx, h in enumerate(hashes):
                if idx != warm_idx:
                    assert not reopened.has_block(h)
        finally:
            reopened.close()

        ram_only = PagedSSDCacheManager(
            cache_dir=tmp_dir / "ram_only",
            max_size_bytes=1024 * 1024,
            hot_cache_max_bytes=8 * 1024 * 1024,
            hot_cache_only=True,
            expected_model_name="prop-utime",
        )
        for i in range(ram_only_blocks):
            assert ram_only.save_block(
                bytes([100 + i]) * 32, [(k, v)], 8, model_name="prop-utime"
            )
        warnings_seen: list[str] = []

        class _WarnCapture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.levelno >= logging.WARNING:
                    warnings_seen.append(record.getMessage())

        ssd_logger = logging.getLogger("omlx.cache.paged_ssd_cache")
        handler = _WarnCapture()
        ssd_logger.addHandler(handler)
        try:
            ram_only.close()
        finally:
            ssd_logger.removeHandler(handler)

        assert len(ram_only._hot_cache) == 0
        assert ram_only._hot_cache_total_bytes == 0
        assert not any("Failed to flush" in msg for msg in warnings_seen)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=30)
@given(
    half_layers=st.integers(min_value=1, max_value=6),
    window_size=st.integers(min_value=2, max_value=8),
    mult=st.integers(min_value=1, max_value=3),
    extra_step=st.integers(min_value=0, max_value=4),
    held_width=st.integers(min_value=1, max_value=4),
    extra_width=st.integers(min_value=0, max_value=4),
)
def test_deepseek_v41_ced_tail_and_v5_replay_compact_restore_invariants(
    half_layers: int,
    window_size: int,
    mult: int,
    extra_step: int,
    held_width: int,
    extra_width: int,
) -> None:
    """Property: ced_tail covers decoder reach, _join_ids pads with -1, and v5 compact/restore validates boundaries."""
    from omlx.cache.deepseek_v41_delta import (
        compact_snapshot,
        prepare_replay,
        restore_chain,
    )
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.language import _join_ids

    n_layers = half_layers * 2
    cfg = ModelConfig(
        n_layers=n_layers,
        window_size=window_size,
        compress_ratios=(0,) * half_layers + (1,) * half_layers,
        kv_source_layers=(half_layers,),
        index_source_layers=(half_layers,),
        engram_layer_ids=(),
        engram_num_embeddings=(),
        ced_prefill=True,
    )
    tail = cfg.ced_tail()
    expected_depth = (n_layers - 1 - half_layers) | 1
    assert tail == expected_depth * (window_size - 1) + 1
    assert tail >= window_size

    held = mx.ones((1, 2, held_width), mx.int32)
    rows = mx.full((1, 3, held_width + extra_width), 7, mx.int32)
    joined = _join_ids(held, rows)
    assert joined.shape == (1, 5, held_width + extra_width)
    if extra_width:
        assert (joined[:, :2, held_width:] == -1).all().item()

    step = tail + extra_step
    block_size = step * mult
    mid = half_layers
    base = (
        mx.array([block_size], mx.int32),
        mx.zeros((1, window_size, 8), mx.uint8),
        mx.zeros((1, block_size, 8), mx.uint8),
        mx.zeros((1, block_size, 4), mx.uint8),
        mx.zeros((1, 0, 8), mx.bfloat16),
        mx.zeros((1, 0, 8), mx.float32),
        mx.zeros((1, 0), mx.int64),
    )
    pending = (
        mx.zeros((1, tail, 4, 8)),
        mx.zeros((1, tail, 4)),
        mx.zeros((1, tail, 2), mx.int32),
        mx.zeros((1, 0, 0), mx.int32),
    )
    extracted = []
    for i in range(n_layers):
        ratio = 1 if i == mid else 0
        state = (
            base + pending
            if i == mid
            else (
                mx.array([block_size], mx.int32),
                mx.zeros((1, window_size, 8), mx.uint8),
                mx.zeros((1, 0, 8), mx.uint8),
                mx.zeros((1, 0, 4), mx.uint8),
                mx.zeros((1, 0, 8), mx.bfloat16),
                mx.zeros((1, 0, 8), mx.float32),
                mx.zeros((1, 0), mx.int64),
            )
        )
        extracted.append(
            {
                "class_name": "DeepseekV41Cache",
                "state": state,
                "meta_state": ("deepseek_v41", "4" if i == mid else "3", str(ratio)),
                "replay_span": (0, block_size, step) if i == mid else (0, 0, 0),
            }
        )
    compacted = compact_snapshot(extracted, block_size, block_size)
    assert len(compacted[mid]["state"]) == 8
    assert compacted[mid]["meta_state"] == ("deepseek_v41", "5", "1", str(step))

    block = [("__nstate__", "DeepseekV41Delta", layer["state"]) for layer in compacted]
    metas = [layer["meta_state"] for layer in compacted]
    tokens = list(range(block_size + 2))
    replay = prepare_replay([block], metas, block_size, block_size, tokens, cfg, None)
    assert replay is not None
    assert replay.step == step
    assert replay.tokens == tokens[:block_size]
    restored = restore_chain([block[mid]], [metas[mid]], block_size, replay=replay)
    assert restored.deferred is replay
    assert restored.has_pending()
    assert restored.meta_state == ("deepseek_v41", "5", "1", str(step))

    # Missing replay context must be rejected on v5 restore.
    with pytest.raises(ValueError, match="Missing V4.1 replay context"):
        restore_chain([block[mid]], [metas[mid]], block_size, replay=None)


# ---------------------------------------------------------------------------
# Family 2.13: Singleton Packed Merge, Rows Lane Ownership & Rotating SSD Skip
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20)
@given(
    initial_tokens=st.integers(min_value=4, max_value=32),
    trim_tokens=st.integers(min_value=1, max_value=4),
    append_tokens=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=1024),
)
def test_singleton_affine_merge_reuses_storage_without_aliasing_donor(
    initial_tokens: int,
    trim_tokens: int,
    append_tokens: int,
    seed: int,
) -> None:
    """Singleton merge shares donor buffers initially and keeps donor isolated across trim + update."""
    import numpy as np

    from omlx.affine4 import Affine8KVCache

    drop = min(trim_tokens, initial_tokens)
    source = Affine8KVCache(seed=seed)
    k0 = mx.random.normal((1, 2, initial_tokens, 64), key=mx.random.key(seed)).astype(
        mx.float16
    )
    v0 = mx.random.normal(
        (1, 2, initial_tokens, 64), key=mx.random.key(seed + 1)
    ).astype(mx.float16)
    source.update_and_fetch(k0, v0)
    mx.eval(source.keys, source.values)
    donor_before = np.asarray(source.keys.indices).copy()

    batch = source.merge([source])
    mx.eval(batch.keys, batch.values)
    assert np.shares_memory(
        np.asarray(source.keys.indices), np.asarray(batch.keys.indices)
    )
    assert batch._phys_end == initial_tokens

    batch.trim(drop)
    k1 = mx.zeros((1, 2, append_tokens, 64), dtype=mx.float16)
    batch.update_and_fetch(k1, k1)
    mx.eval(batch.keys, batch.values)

    expected_len = initial_tokens - drop + append_tokens
    assert batch.offset.tolist() == [expected_len]
    assert batch._phys_end == expected_len
    np.testing.assert_array_equal(np.asarray(source.keys.indices), donor_before)


@profile_settings(ci_max_examples=20)
@given(
    n_files=st.integers(min_value=1, max_value=4),
    rot_size=st.integers(min_value=64, max_value=4096),
    kv_size=st.integers(min_value=64, max_value=2048),
    chunk_bytes=st.sampled_from([128, 512, 4096]),
)
def test_warm_files_skip_superseded_rotating_conservation(
    n_files: int,
    rot_size: int,
    kv_size: int,
    chunk_bytes: int,
) -> None:
    """warm_files skips rotating tensor bytes on non-terminal files and reads terminal file in full."""
    import json
    import threading

    from omlx.cache.paged_ssd_cache import _write_safetensors_no_mx

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_rot_warm_"))
    try:
        files: list[tuple[Path, int]] = []
        total_size = 0
        for i in range(n_files):
            path = tmp_dir / f"{i}.safetensors"
            size = _write_safetensors_no_mx(
                str(path),
                {
                    "layer_0_state_0": (bytes(rot_size), "U8", [rot_size]),
                    "layer_1_state_0": (bytes(kv_size), "U8", [kv_size]),
                },
                {
                    "layer_cache_types": json.dumps(["RotatingKVCache", "KVCache"]),
                },
            )
            files.append((path, size))
            total_size += size
        got_files, got_bytes = PagedSSDCacheManager.warm_files(
            files,
            threading.Event(),
            chunk_bytes=chunk_bytes,
        )
        assert got_files == n_files
        assert got_bytes == total_size - (n_files - 1) * rot_size
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=25)
@given(
    dim=st.sampled_from([32, 64, 96, 128, 160, 256]),
    total_rows=st.integers(min_value=1, max_value=64),
    query_length=st.integers(min_value=1, max_value=64),
    tokens=st.integers(min_value=1, max_value=1024),
)
def test_rows_kernel_gate_and_lane_ownership_bijection(
    dim: int,
    total_rows: int,
    query_length: int,
    tokens: int,
) -> None:
    """_use_rows_kernel matches deterministic bounds and _rows_lane_ownership partitions tiles."""
    from omlx import affine4

    if dim <= 128:
        seen_s: set[int] = set()
        seen_o: set[int] = set()
        columns = 64 if dim % 64 == 0 else 32
        for lane in range(32):
            fm, fn, owned = affine4._rows_lane_ownership(lane, dim)
            assert 0 <= fm < 8
            assert fn in (0, 4, 8, 12)
            assert len(owned) == 32 + columns // 2
            seen_s.update(owned[:32])
            seen_o.update(owned[32:])
        assert len(seen_s) == 16 * 64
        assert len(seen_o) == 16 * columns

    expected = (
        affine4.nax_available()
        and dim <= affine4._ROWS_MAX_DIM
        and dim % 32 == 0
        and tokens >= affine4._MIN_NATIVE_TOKENS
        and 1 <= query_length <= affine4._MAX_NATIVE_QUERY_LENGTH_SMALL_DIM
        and total_rows >= affine4._ROWS_MIN_TOTAL_ROWS
    )
    assert affine4._use_rows_kernel(dim, total_rows, query_length, tokens) is expected


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    bits=st.sampled_from([4, 8]),
    l0=st.integers(min_value=1, max_value=24),
    l1=st.integers(min_value=1, max_value=24),
    trim_k=st.integers(min_value=0, max_value=24),
    use_mrope=st.booleans(),
)
def test_qsa_quantized_cache_merge_extract_trim_and_handler_roundtrip(
    bits: int,
    l0: int,
    l1: int,
    trim_k: int,
    use_mrope: bool,
) -> None:
    """QSAQuantizedKVCache / BatchQSAQuantizedKVCache preserve packed state, left_padding, trim bounds, and handler roundtrip."""
    import importlib

    from omlx.cache.type_registry import CacheTypeRegistry
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    qsa = importlib.import_module("mlx_vlm.models.qwen4_exp.language")

    def _populate(length: int, seed: int):
        mx.random.seed(seed)
        cache = qsa.QSAQuantizedKVCache(group_size=64, bits=bits)
        cache.update_and_fetch(
            mx.random.normal((1, 2, length, 64)).astype(mx.bfloat16),
            mx.random.normal((1, 2, length, 64)).astype(mx.bfloat16),
        )
        if use_mrope:
            base = mx.arange(length, dtype=mx.int32)[None]
            pos = mx.stack([base, base + 1, base + 2])
        else:
            pos = mx.arange(length, dtype=mx.int32)[None]
        cache.update_indexer(
            mx.random.normal((1, length, 16)).astype(mx.bfloat16),
            pos,
        )
        return cache

    c0 = _populate(l0, 100 + bits)
    c1 = _populate(l1, 200 + bits)

    # Single-cache handler roundtrip preserves packed state and metadata.
    h0 = CacheTypeRegistry.get_handler_for_object(c0)
    r0 = h0.deserialize_state(
        h0.serialize_state(c0), meta_state=h0.extract_state(c0)["meta_state"]
    )
    assert type(r0) is qsa.QSAQuantizedKVCache
    assert (r0.bits, r0.group_size, r0.offset) == (bits, 64, l0)
    for orig_p, rest_p in zip(c0.keys + c0.values, r0.keys + r0.values):
        assert mx.array_equal(orig_p[..., :l0, :], rest_p).item()

    # Merge -> BatchQSAQuantizedKVCache preserves left_padding, offset, extract, and batch handler roundtrip.
    merged = qsa.QSAQuantizedKVCache.merge([c0, c1])
    max_len = max(l0, l1)
    assert type(merged) is qsa.BatchQSAQuantizedKVCache
    assert merged.offset.tolist() == [l0, l1]
    assert merged.left_padding.tolist() == [max_len - l0, max_len - l1]

    hb = CacheTypeRegistry.get_handler_for_object(merged)
    rb = hb.deserialize_state(
        hb.serialize_state(merged), meta_state=hb.extract_state(merged)["meta_state"]
    )
    assert type(rb) is qsa.BatchQSAQuantizedKVCache
    assert rb.offset.tolist() == [l0, l1]
    assert rb.left_padding.tolist() == [max_len - l0, max_len - l1]
    for orig_p, rest_p in zip(merged.keys + merged.values, rb.keys + rb.values):
        assert mx.array_equal(orig_p, rest_p).item()

    for idx, expected_len in enumerate((l0, l1)):
        extracted = merged.extract(idx)
        assert type(extracted) is qsa.QSAQuantizedKVCache
        assert (extracted.bits, extracted.group_size, extracted.offset) == (
            bits,
            64,
            expected_len,
        )
        assert extracted.index_keys.shape == (1, expected_len, 16)

    # Trimming beyond a shorter row's offset must yield an empty extracted cache, never a negative slice.
    clamped_trim = min(trim_k, max_len)
    merged.trim(clamped_trim)
    for idx, orig_len in enumerate((l0, l1)):
        ext_after = merged.extract(idx)
        expected_after = max(0, orig_len - clamped_trim)
        assert ext_after.offset == expected_after


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    bits=st.sampled_from([4, 8]),
    init_len=st.integers(min_value=1, max_value=24),
    append_len=st.integers(min_value=1, max_value=16),
    geometric_growth=st.booleans(),
)
def test_quantized_kv_cache_state_setter_restores_offset_and_preserves_prefix(
    bits: int,
    init_len: int,
    append_len: int,
    geometric_growth: bool,
) -> None:
    """QuantizedKVCache.state.setter restores offset from keys[0].shape[2], handles (None, None), and prevents update_and_fetch overwrite."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat.cache import QuantizedKVCache

    mx.random.seed(1000 + bits * 100 + init_len)
    src = QuantizedKVCache(group_size=64, bits=bits)
    src.geometric_growth = geometric_growth
    src.update_and_fetch(
        mx.random.normal((1, 2, init_len, 64)).astype(mx.bfloat16),
        mx.random.normal((1, 2, init_len, 64)).astype(mx.bfloat16),
    )
    saved = src.state

    dst = QuantizedKVCache(group_size=64, bits=bits)
    dst.geometric_growth = geometric_growth
    dst.state = saved
    assert dst.offset == init_len
    assert dst._geometric_capacity_managed is False

    k_out, v_out = dst.update_and_fetch(
        mx.random.normal((1, 2, append_len, 64)).astype(mx.bfloat16),
        mx.random.normal((1, 2, append_len, 64)).astype(mx.bfloat16),
    )
    assert dst.offset == init_len + append_len
    assert k_out[0].shape[2] == init_len + append_len
    for saved_k, out_k in zip(saved[0], k_out):
        assert mx.array_equal(saved_k, out_k[..., :init_len, :]).item()
    for saved_v, out_v in zip(saved[1], v_out):
        assert mx.array_equal(saved_v, out_v[..., :init_len, :]).item()

    dst.state = (None, None)
    assert dst.offset == 0
    assert dst._geometric_capacity_managed is False


@profile_settings(ci_max_examples=25)
@given(
    self_pid=st.integers(min_value=100, max_value=50000),
    peer_pid=st.integers(min_value=100, max_value=50000),
    peer_alive=st.booleans(),
    block_size=st.integers(min_value=2, max_value=8),
    block_index=st.integers(min_value=1, max_value=4),
)
def test_boundary_snapshot_live_peer_ownership_and_v41_backfill_compaction(
    self_pid: int,
    peer_pid: int,
    peer_alive: bool,
    block_size: int,
    block_index: int,
) -> None:
    """Live peer snapshots survive reset_boundary_snapshot_root, and V4.1 backfill compaction bounds match [boundary_tc - token_count, boundary_tc]."""
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    import mlx.core as mx

    from omlx.cache.boundary_snapshot_store import (
        _owned_by_live_peer,
        reset_boundary_snapshot_root,
    )
    from omlx.cache.deepseek_v41_delta import compact_state, is_delta

    with (
        patch("omlx.cache.boundary_snapshot_store.os.getpid", return_value=self_pid),
        patch(
            "omlx.cache.boundary_snapshot_store._pid_alive",
            side_effect=lambda pid: pid == peer_pid and peer_alive,
        ),
    ):
        expected_keep = peer_pid != self_pid and peer_alive
        assert _owned_by_live_peer(f"{peer_pid}-session") is expected_keep
        assert _owned_by_live_peer(f"{self_pid}-session") is False
        assert _owned_by_live_peer("no-pid-prefix") is False

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            root = base / "_boundary_snapshots"
            promote = root / "_promote"
            promote.mkdir(parents=True)
            peer_session = root / f"{peer_pid}-session"
            peer_session.mkdir()
            (peer_session / "1024.safetensors").write_text("state", encoding="utf-8")
            peer_promote = promote / f"{peer_pid}-session-a.safetensors"
            peer_promote.write_text("state", encoding="utf-8")
            orphan = root / "orphan-session"
            orphan.mkdir()

            reset_boundary_snapshot_root(base)

            assert not orphan.exists()
            assert peer_session.exists() is expected_keep
            assert peer_promote.exists() is expected_keep

    boundary_tc = block_index * block_size
    start = boundary_tc - block_size
    state = (
        mx.array([boundary_tc], mx.int32),
        mx.zeros((1, block_size, 8), mx.uint8),
        mx.zeros((1, boundary_tc, 8), mx.uint8),
        mx.zeros((1, boundary_tc, 4), mx.uint8),
        mx.zeros((1, 0, 8), mx.bfloat16),
        mx.zeros((1, 0, 8), mx.float32),
        mx.zeros((1, 0), mx.int64),
    )
    compacted = compact_state(state, ("deepseek_v41", "3", "1"), start, boundary_tc)
    assert is_delta(compacted)
    assert int(compacted[7][1].item()) == start
    assert int(compacted[7][2].item()) == boundary_tc


# ---------------------------------------------------------------------------
# Family 2.5: VisionFeatureSSDCache Unlocked Lifecycle, Paged Index Sync &
#             Guarded Unlink Races, and Safetensors Header Scan Fuzzing
# ---------------------------------------------------------------------------


@profile_settings(ci_max_examples=20, ci_stateful_step_count=15)
class VisionFeatureSSDCacheLifecycleStateMachine(RuleBasedStateMachine):
    """Stateful model exercising VisionFeatureSSDCache unlocked put, eviction, write, and EIO races."""

    keys = Bundle("vision_keys")

    def __init__(self) -> None:
        super().__init__()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_vfc_"))
        self.cache = VisionFeatureSSDCache(
            cache_dir=self.tmp_dir,
            max_size_bytes=512,
            max_memory_entries=0,
            max_memory_bytes=0,
        )
        # Stop the daemon thread so rules drive real _writer_loop deterministically.
        self.cache._writer_shutdown.set()
        self.cache._write_queue.put(None)
        self.cache._writer_thread.join(timeout=5.0)
        self.seq = 0

    def _drain_one_queued_item(self, fail_fsync: bool = False) -> None:
        import errno as _errno
        import queue as _queue

        import omlx.cache.vision_feature_cache as vfc_mod

        try:
            item = self.cache._write_queue.get_nowait()
        except _queue.Empty:
            return
        if item is None:
            return

        # Re-insert this single item followed by a sentinel, keeping remaining items aside.
        rest: list[object] = []
        while True:
            try:
                rest.append(self.cache._write_queue.get_nowait())
            except _queue.Empty:
                break
        self.cache._write_queue.put(item)
        self.cache._write_queue.put(None)

        if fail_fsync:
            with patch.object(
                vfc_mod,
                "_fsync_parent_dir",
                side_effect=OSError(_errno.EIO, "injected fsync error"),
            ):
                self.cache._writer_loop()
        else:
            self.cache._writer_loop()

        for remaining in rest:
            if remaining is not None:
                self.cache._write_queue.put(remaining)

    @rule(target=keys, val=st.integers(min_value=1, max_value=100))
    def put_new_key(self, val: int) -> str:
        self.seq += 1
        img_hash = f"img_{self.seq:04d}"
        arr = mx.full((4, 8), float(val), dtype=mx.float32)
        mx.eval(arr)
        self.cache.put(img_hash, "m_prop", arr)
        return img_hash

    @rule(img_hash=keys, val=st.integers(min_value=1, max_value=100))
    def re_put_key(self, img_hash: str, val: int) -> None:
        arr = mx.full((4, 8), float(val), dtype=mx.float32)
        mx.eval(arr)
        self.cache.put(img_hash, "m_prop", arr)

    @rule(max_bytes=st.integers(min_value=64, max_value=2048))
    def adjust_budget_and_evict(self, max_bytes: int) -> None:
        with self.cache._ssd_lock:
            self.cache._max_size_bytes = max_bytes
            evicted = self.cache._evict_ssd_if_needed()
        for evicted_key, oldest in evicted:
            self.cache._unlink_ssd_file_guarded(evicted_key, oldest.file_path)

    @rule(fail_fsync=st.booleans())
    def step_writer(self, fail_fsync: bool) -> None:
        self._drain_one_queued_item(fail_fsync=fail_fsync)

    @invariant()
    def check_accounting_and_no_dangling_committed_entries(self) -> None:
        with self.cache._ssd_lock:
            entries = dict(self.cache._ssd_index)
            total = self.cache._ssd_total_size
            with self.cache._pending_lock:
                pending = set(self.cache._pending_write_keys)
        assert total == sum(e.file_size for e in entries.values())
        for k, entry in entries.items():
            if k not in pending:
                assert entry.file_path.exists()

    def teardown(self) -> None:
        try:
            # Drain all queued writes and verify zero orphan files remain on disk.
            while not self.cache._write_queue.empty():
                self._drain_one_queued_item(fail_fsync=False)
            with self.cache._ssd_lock:
                tracked = {e.file_path for e in self.cache._ssd_index.values()}
                total = self.cache._ssd_total_size
                expected_total = sum(
                    e.file_size for e in self.cache._ssd_index.values()
                )
            disk_files = set(self.tmp_dir.rglob("*.safetensors"))
            assert disk_files == tracked
            assert total == expected_total
        finally:
            self.cache.close()
            shutil.rmtree(self.tmp_dir, ignore_errors=True)


TestVisionFeatureSSDCacheLifecycleStateMachine = (
    VisionFeatureSSDCacheLifecycleStateMachine.TestCase
)


@profile_settings(ci_max_examples=25, ci_stateful_step_count=15)
class PagedSSDCacheIndexSyncAndGuardedUnlinkStateMachine(RuleBasedStateMachine):
    """Stateful model testing PagedSSDCacheIndex.add(sync_directory=False) and _unlink_block_file_guarded."""

    hashes = Bundle("paged_hashes")

    def __init__(self) -> None:
        super().__init__()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_sync_"))
        self.mgr = PagedSSDCacheManager(
            cache_dir=self.tmp_dir,
            max_size_bytes=64 << 20,
            expected_model_name="prop-sync",
        )
        self.seq = 0

    @rule(target=hashes, size=st.integers(min_value=16, max_value=1024))
    def create_hash(self, size: int) -> bytes:
        self.seq += 1
        h = f"sync-{self.seq:06d}".encode().ljust(32, b"0")
        p = self.mgr._get_file_path(h)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x00" * size)
        meta = PagedSSDBlockMetadata(
            block_hash=h,
            file_path=p,
            file_size=size,
            token_count=16,
            created_at=float(self.seq),
            last_access=float(self.seq),
            num_layers=1,
            model_name="prop-sync",
            block_size=16,
        )
        self.mgr._directory_index.add(meta)
        return h

    @rule(
        h=hashes,
        sync_directory=st.booleans(),
        size=st.integers(min_value=16, max_value=1024),
    )
    def add_to_view(self, h: bytes, sync_directory: bool, size: int) -> None:
        p = self.mgr._get_file_path(h)
        meta = PagedSSDBlockMetadata(
            block_hash=h,
            file_path=p,
            file_size=size,
            token_count=16,
            created_at=1.0,
            last_access=1.0,
            num_layers=1,
            model_name="prop-sync",
            block_size=16,
        )
        in_dir_before = self.mgr._directory_index.contains(h)
        self.mgr._index.add(meta, sync_directory=sync_directory)
        if not sync_directory and not in_dir_before:
            assert not self.mgr._index.contains(h)

    @rule(h=hashes)
    def remove_from_directory(self, h: bytes) -> None:
        self.mgr._directory_index.remove(h)

    @rule(h=hashes, pending=st.booleans())
    def toggle_pending(self, h: bytes, pending: bool) -> None:
        with self.mgr._pending_write_hashes_lock:
            if pending:
                self.mgr._pending_write_hashes.add(h)
            else:
                self.mgr._pending_write_hashes.discard(h)

    @rule(h=hashes)
    def guarded_unlink(self, h: bytes) -> None:
        p = self.mgr._get_file_path(h)
        with self.mgr._pending_write_hashes_lock:
            is_pending = h in self.mgr._pending_write_hashes
        in_dir = self.mgr._directory_index.contains(h)
        existed_before = p.exists()
        assert self.mgr._unlink_block_file_guarded(h, p) is True
        if existed_before and (is_pending or in_dir):
            assert p.exists()
        if not is_pending and not in_dir:
            assert not p.exists()

    @invariant()
    def check_view_subset_and_totals(self) -> None:
        dir_keys = set(self.mgr._directory_index._index.keys())
        view_keys = set(self.mgr._index._index.keys())
        assert view_keys <= dir_keys
        assert self.mgr._index.total_size == sum(
            m.file_size for m in self.mgr._index._index.values()
        )
        assert self.mgr._directory_index.total_size == sum(
            m.file_size for m in self.mgr._directory_index._index.values()
        )

    def teardown(self) -> None:
        try:
            self.mgr.close()
        finally:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)


TestPagedSSDCacheIndexSyncAndGuardedUnlinkStateMachine = (
    PagedSSDCacheIndexSyncAndGuardedUnlinkStateMachine.TestCase
)


@profile_settings(ci_max_examples=50)
@given(
    raw_bytes=st.binary(min_size=0, max_size=256),
    valid_dtype=st.sampled_from(["F16", "F32", "BF16", "I8", "I32", "U8", "BOOL"]),
    shape=st.lists(st.integers(min_value=0, max_value=8), min_size=0, max_size=3),
    meta_val=st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126),
        min_size=0,
        max_size=24,
    ),
    malformed_kind=st.sampled_from(
        [
            "zero_tensors",
            "non_dict_tensor",
            "missing_dtype",
            "bad_dtype",
            "negative_shape",
            "bool_shape",
            "oob_offsets",
            "inverted_offsets",
        ]
    ),
)
def test_prop_read_safetensors_metadata_no_mx_fuzz(
    raw_bytes: bytes,
    valid_dtype: str,
    shape: list[int],
    meta_val: str,
    malformed_kind: str,
) -> None:
    import json
    import struct

    from omlx.cache.paged_ssd_cache import (
        _read_safetensors_metadata_no_mx,
        _write_safetensors_no_mx,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="omlx_prop_hdr_"))
    try:
        # 1. Arbitrary raw bytes never raise and either return None or valid (dict[str, str], stat).
        fuzz_path = tmp_dir / "fuzz.safetensors"
        fuzz_path.write_bytes(raw_bytes)
        res = _read_safetensors_metadata_no_mx(fuzz_path)
        if res is not None:
            meta, st_res = res
            assert isinstance(meta, dict)
            assert all(isinstance(v, str) for v in meta.values())
            assert st_res.st_size == len(raw_bytes)

        # 2. Structured malformed headers are always rejected.
        bad_header: dict[str, object] = {"__metadata__": {"k": meta_val}}
        body = b"\x00" * 8
        if malformed_kind == "non_dict_tensor":
            bad_header["t"] = [0, 4]
        elif malformed_kind == "missing_dtype":
            bad_header["t"] = {"shape": [1], "data_offsets": [0, 4]}
        elif malformed_kind == "bad_dtype":
            bad_header["t"] = {
                "dtype": "INVALID_DTYPE",
                "shape": [1],
                "data_offsets": [0, 4],
            }
        elif malformed_kind == "negative_shape":
            bad_header["t"] = {
                "dtype": valid_dtype,
                "shape": [-1],
                "data_offsets": [0, 4],
            }
        elif malformed_kind == "bool_shape":
            bad_header["t"] = {
                "dtype": valid_dtype,
                "shape": [True],
                "data_offsets": [0, 4],
            }
        elif malformed_kind == "oob_offsets":
            bad_header["t"] = {
                "dtype": valid_dtype,
                "shape": [1],
                "data_offsets": [0, 16],
            }
        elif malformed_kind == "inverted_offsets":
            bad_header["t"] = {
                "dtype": valid_dtype,
                "shape": [1],
                "data_offsets": [4, 2],
            }
        bad_bytes = json.dumps(bad_header).encode("utf-8")
        bad_path = tmp_dir / "bad.safetensors"
        bad_path.write_bytes(struct.pack("<Q", len(bad_bytes)) + bad_bytes + body)
        assert _read_safetensors_metadata_no_mx(bad_path) is None

        # 3. Valid files written by _write_safetensors_no_mx always round-trip metadata.
        valid_path = tmp_dir / "valid.safetensors"
        expected_meta = {"k": meta_val}
        _write_safetensors_no_mx(
            str(valid_path),
            {"t0": (b"\x00" * 8, valid_dtype, shape)},
            metadata=expected_meta,
        )
        parsed = _read_safetensors_metadata_no_mx(valid_path)
        assert parsed is not None
        parsed_meta, parsed_stat = parsed
        assert parsed_meta == expected_meta
        assert parsed_stat.st_size == valid_path.stat().st_size
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@profile_settings(ci_max_examples=30, deadline=None)
@given(
    n_leaves=st.integers(min_value=2, max_value=8),
    keep_idx=st.integers(min_value=0, max_value=7),
)
def test_prop_ssd_index_lru_leaf_never_evicts_parent_or_kept(
    n_leaves: int, keep_idx: int
) -> None:
    """PagedSSDCacheIndex.lru_leaf never evicts a parent with live children or a kept leaf."""
    from omlx.cache.paged_ssd_cache import PagedSSDBlockMetadata, PagedSSDCacheIndex

    keep_idx = keep_idx % n_leaves
    index = PagedSSDCacheIndex(max_size_bytes=1024 * 1024)
    parent = b"P" * 20
    index.add(
        PagedSSDBlockMetadata(
            block_hash=parent,
            file_path=Path("p.safetensors"),
            file_size=64,
            num_layers=1,
            token_count=16,
            created_at=1.0,
            last_access=1.0,
            parent_hash=None,
        )
    )
    leaves = [f"L{i:019d}".encode() for i in range(n_leaves)]
    for i, leaf in enumerate(leaves):
        index.add(
            PagedSSDBlockMetadata(
                block_hash=leaf,
                file_path=Path(f"l{i}.safetensors"),
                file_size=64,
                num_layers=1,
                token_count=16,
                created_at=float(i + 2),
                last_access=float(i + 2),
                parent_hash=parent,
            )
        )

    kept = (leaves[keep_idx],)
    victim = index.lru_leaf(keep=kept)
    assert victim is not None
    assert victim.block_hash != parent
    assert victim.block_hash not in kept
    expected_idx = 1 if keep_idx == 0 else 0
    assert victim.block_hash == leaves[expected_idx]


@profile_settings(ci_max_examples=20, deadline=None)
@given(
    extra=st.integers(min_value=1, max_value=10),
)
def test_prop_tail_index_parent_lru_eviction_keeps_newest_parents(
    extra: int,
) -> None:
    """register_tail_block evicts only the oldest parent on overflow, preserving newer parents."""
    from omlx.cache.paged_cache import (
        _TAIL_INDEX_MAX_PARENTS,
        BlockHash,
        PagedCacheManager,
    )

    mgr = PagedCacheManager(
        block_size=16, max_blocks=64, model_name="prop-model", initial_blocks=16
    )
    cap = _TAIL_INDEX_MAX_PARENTS
    total = cap + extra
    for i in range(total):
        mgr.register_tail_block(
            BlockHash(f"p{i:06d}".encode()), BlockHash(f"t{i:06d}".encode()), 4
        )

    assert len(mgr._tail_index) == cap
    for i in range(extra):
        assert BlockHash(f"p{i:06d}".encode()) not in mgr._tail_index
    for i in range(extra, total):
        assert BlockHash(f"p{i:06d}".encode()) in mgr._tail_index


@profile_settings(ci_max_examples=40, deadline=None)
@given(
    tokens=st.lists(st.integers(min_value=0, max_value=5000), min_size=1, max_size=16),
    rev_a=st.text(min_size=1, max_size=12),
    rev_b=st.text(min_size=1, max_size=12),
)
def test_prop_block_hash_cache_revision_isolation(
    tokens: list[int], rev_a: str, rev_b: str
) -> None:
    """Distinct cache_revision strings produce distinct block hashes for identical tokens."""
    from omlx.cache.paged_cache import compute_block_hash

    ha = compute_block_hash(None, tokens, model_name="m", cache_revision=rev_a)
    hb = compute_block_hash(None, tokens, model_name="m", cache_revision=rev_b)
    if rev_a == rev_b:
        assert ha == hb
    else:
        assert ha != hb


@profile_settings(ci_max_examples=15, deadline=None)
@given(
    prefix_blocks=st.integers(min_value=1, max_value=3),
    suffix_blocks=st.integers(min_value=1, max_value=3),
)
def test_prop_cache_token_start_slice_offset_conservation(
    prefix_blocks: int, suffix_blocks: int
) -> None:
    """store_cache with cache_token_start reuses prefix blocks and slices suffix cleanly."""
    import mlx.core as mx

    from omlx.cache.paged_cache import PagedCacheManager
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    bs = 4
    mgr = PagedCacheManager(
        block_size=bs, max_blocks=32, model_name="prop-model", initial_blocks=32
    )
    pc = BlockAwarePrefixCache(model=None, paged_cache_manager=mgr)
    n_pre = prefix_blocks * bs
    n_suf = suffix_blocks * bs
    pre_k = mx.arange(n_pre, dtype=mx.float32).reshape(1, 1, n_pre, 1)
    t1 = pc.store_cache("req", list(range(n_pre)), [(pre_k, pre_k)])
    assert t1 is not None and len(t1.block_ids) == prefix_blocks
    first_ids = list(t1.block_ids)

    suf_k = mx.arange(n_pre, n_pre + n_suf, dtype=mx.float32).reshape(1, 1, n_suf, 1)
    t2 = pc.store_cache(
        "req",
        list(range(n_pre + n_suf)),
        [(suf_k, suf_k)],
        cache_token_start=n_pre,
    )
    assert t2 is not None and len(t2.block_ids) == prefix_blocks + suffix_blocks
    assert t2.block_ids[:prefix_blocks] == first_ids
