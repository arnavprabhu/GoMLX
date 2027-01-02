# SPDX-License-Identifier: Apache-2.0
"""
Tests for PagedCacheManager and related components.

This module tests the block-based paged KV cache management following vLLM's
architecture, adapted for MLX on Apple Silicon.
"""

import time
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from omlx.cache.paged_cache import (
    BlockHash,
    BlockHashToBlockMap,
    BlockTable,
    CacheBlock,
    FreeKVCacheBlockQueue,
    PagedCacheManager,
    compute_block_hash,
    resolve_block_extra_keys,
)


class TestComputeBlockHash:
    """Tests for compute_block_hash function."""

    def test_same_tokens_same_hash(self):
        """Same tokens with same parent should produce same hash."""
        tokens = [1, 2, 3, 4]
        hash1 = compute_block_hash(None, tokens)
        hash2 = compute_block_hash(None, tokens)
        assert hash1 == hash2

    def test_different_tokens_different_hash(self):
        """Different tokens should produce different hashes."""
        hash1 = compute_block_hash(None, [1, 2, 3, 4])
        hash2 = compute_block_hash(None, [5, 6, 7, 8])
        assert hash1 != hash2

    def test_parent_hash_affects_result(self):
        """Different parent hashes should produce different results."""
        tokens = [1, 2, 3, 4]
        parent1 = b"parent1_hash_bytes"
        parent2 = b"parent2_hash_bytes"
        hash1 = compute_block_hash(BlockHash(parent1), tokens)
        hash2 = compute_block_hash(BlockHash(parent2), tokens)
        assert hash1 != hash2

    def test_model_name_isolation(self):
        """Different model names should produce different hashes."""
        tokens = [1, 2, 3, 4]
        hash1 = compute_block_hash(None, tokens, model_name="model_a")
        hash2 = compute_block_hash(None, tokens, model_name="model_b")
        assert hash1 != hash2

    def test_extra_keys_affect_hash(self):
        """Extra keys should affect the resulting hash."""
        tokens = [1, 2, 3, 4]
        hash1 = compute_block_hash(None, tokens)
        hash2 = compute_block_hash(None, tokens, extra_keys=("lora_1",))
        assert hash1 != hash2

    def test_hash_is_bytes(self):
        """Hash should be bytes type."""
        hash_val = compute_block_hash(None, [1, 2, 3])
        assert isinstance(hash_val, bytes)

    def test_hash_length(self):
        """Hash should be 32 bytes (SHA256)."""
        hash_val = compute_block_hash(None, [1, 2, 3])
        assert len(hash_val) == 32

    def test_chain_hash(self):
        """Test chain hashing (each block depends on previous)."""
        # Block 1
        hash1 = compute_block_hash(None, [1, 2, 3, 4])
        # Block 2 depends on Block 1
        hash2 = compute_block_hash(hash1, [5, 6, 7, 8])
        # Block 3 depends on Block 2
        hash3 = compute_block_hash(hash2, [9, 10, 11, 12])

        # Each hash should be unique
        assert len({hash1, hash2, hash3}) == 3


class TestResolveBlockExtraKeys:
    """Tests for segmented cache-key resolution."""

    def test_returns_none_before_first_range(self):
        """Blocks before the first multimodal boundary should be unsalted."""
        ranges = [
            (5, ("image-1",)),
            (9, ("image-1", "image-2")),
        ]

        assert resolve_block_extra_keys(4, extra_key_ranges=ranges) is None

    def test_selects_latest_matching_range(self):
        """Blocks should use the latest applicable segmented cache key."""
        ranges = [
            (5, ("image-1",)),
            (9, ("image-1", "image-2")),
        ]

        assert resolve_block_extra_keys(8, extra_key_ranges=ranges) == ("image-1",)
        assert resolve_block_extra_keys(12, extra_key_ranges=ranges) == (
            "image-1",
            "image-2",
        )

    def test_ranges_take_precedence_over_legacy_extra_keys(self):
        """Segmented cache keys should override the legacy whole-request salt."""
        ranges = [(5, ("image-1",))]

        assert resolve_block_extra_keys(
            8,
            extra_keys=("legacy-image",),
            extra_key_ranges=ranges,
        ) == ("image-1",)

    def test_range_start_at_zero_applies_from_first_block(self):
        """A first-image boundary at token 0 should salt the entire sequence."""
        ranges = [(0, ("image-1",))]

        assert resolve_block_extra_keys(4, extra_key_ranges=ranges) == ("image-1",)


class TestCacheBlock:
    """Tests for CacheBlock dataclass."""

    def test_default_values(self):
        """Test default values on initialization."""
        block = CacheBlock(block_id=0)
        assert block.block_id == 0
        assert block.ref_count == 0
        assert block.block_hash is None
        assert block.prev_free_block is None
        assert block.next_free_block is None
        assert block.is_null is False
        assert block.token_count == 0

    def test_reset_hash(self):
        """Test reset_hash method."""
        block = CacheBlock(block_id=0)
        block.block_hash = BlockHash(b"test_hash")
        assert block.block_hash is not None

        block.reset_hash()
        assert block.block_hash is None

    def test_touch(self, monkeypatch):
        """Test touch method updates last_access."""
        block = CacheBlock(block_id=0)
        old_access = block.last_access

        monkeypatch.setattr("omlx.cache.paged_cache.time.time", lambda: old_access + 1)
        block.touch()

        assert block.last_access > old_access

    def test_repr(self):
        """Test string representation."""
        block = CacheBlock(block_id=5, ref_count=2, token_count=32)
        repr_str = repr(block)
        assert "id=5" in repr_str
        assert "ref=2" in repr_str
        assert "tokens=32" in repr_str


class TestFreeKVCacheBlockQueue:
    """Tests for FreeKVCacheBlockQueue (doubly linked list)."""

    def test_empty_queue(self):
        """Test creating queue with no blocks."""
        queue = FreeKVCacheBlockQueue([])
        assert queue.num_free_blocks == 0

    def test_initial_state(self):
        """Test queue initialization with blocks."""
        blocks = [CacheBlock(block_id=i) for i in range(5)]
        queue = FreeKVCacheBlockQueue(blocks)
        assert queue.num_free_blocks == 5

    def test_popleft(self):
        """Test popping from front (LRU order)."""
        blocks = [CacheBlock(block_id=i) for i in range(5)]
        queue = FreeKVCacheBlockQueue(blocks)

        popped = queue.popleft()
        assert popped.block_id == 0
        assert queue.num_free_blocks == 4

        popped = queue.popleft()
        assert popped.block_id == 1
        assert queue.num_free_blocks == 3

    def test_popleft_empty_raises(self):
        """Test popleft on empty queue raises ValueError."""
        queue = FreeKVCacheBlockQueue([])
        with pytest.raises(ValueError, match="No free blocks"):
            queue.popleft()

    def test_append(self):
        """Test appending a block to end (MRU position)."""
        blocks = [CacheBlock(block_id=i) for i in range(3)]
        queue = FreeKVCacheBlockQueue(blocks)

        # Pop all
        for _ in range(3):
            queue.popleft()
        assert queue.num_free_blocks == 0

        # Append a block
        new_block = CacheBlock(block_id=10)
        queue.append(new_block)
        assert queue.num_free_blocks == 1

        # Pop should return the appended block
        popped = queue.popleft()
        assert popped.block_id == 10

    def test_append_n(self):
        """Test appending multiple blocks."""
        blocks = [CacheBlock(block_id=i) for i in range(2)]
        queue = FreeKVCacheBlockQueue(blocks)

        # Append multiple
        new_blocks = [CacheBlock(block_id=i) for i in range(10, 13)]
        queue.append_n(new_blocks)

        assert queue.num_free_blocks == 5

    def test_remove(self):
        """Test removing a block from the middle."""
        blocks = [CacheBlock(block_id=i) for i in range(5)]
        queue = FreeKVCacheBlockQueue(blocks)

        # Remove block 2 from middle
        queue.remove(blocks[2])
        assert queue.num_free_blocks == 4

        # Verify block 2 is no longer in queue
        remaining = [queue.popleft() for _ in range(queue.num_free_blocks)]
        assert blocks[2] not in remaining
        assert len(remaining) == 4

    def test_remove_not_in_queue_raises(self):
        """Test removing a block not in queue raises."""
        blocks = [CacheBlock(block_id=i) for i in range(5)]
        queue = FreeKVCacheBlockQueue(blocks)

        # Pop a block (removes it from queue)
        popped = queue.popleft()

        # Try to remove again
        with pytest.raises(RuntimeError, match="not in free queue"):
            queue.remove(popped)

    def test_lru_order_maintained(self):
        """Test LRU order: front is LRU, back is MRU."""
        blocks = [CacheBlock(block_id=i) for i in range(5)]
        queue = FreeKVCacheBlockQueue(blocks)

        # Pop 2, append them back in reverse order
        b0 = queue.popleft()
        b1 = queue.popleft()

        queue.append(b1)
        queue.append(b0)

        # Now order should be: 2, 3, 4, 1, 0
        ids = [queue.popleft().block_id for _ in range(queue.num_free_blocks)]
        assert ids == [2, 3, 4, 1, 0]


class TestBlockHashToBlockMap:
    """Tests for BlockHashToBlockMap (hash-based prefix cache)."""

    def test_empty_map(self):
        """Test empty map."""
        cache = BlockHashToBlockMap()
        assert len(cache) == 0
        assert cache.get_block(BlockHash(b"nonexistent")) is None

    def test_insert_and_get(self):
        """Test inserting and retrieving a block."""
        cache = BlockHashToBlockMap()
        block = CacheBlock(block_id=1)
        block_hash = BlockHash(b"test_hash_bytes_1234")

        cache.insert(block_hash, block)
        assert len(cache) == 1

        retrieved = cache.get_block(block_hash)
        assert retrieved is block

    def test_insert_same_hash_multiple_blocks(self):
        """Test inserting multiple blocks with same hash (hybrid models)."""
        cache = BlockHashToBlockMap()
        block1 = CacheBlock(block_id=1)
        block2 = CacheBlock(block_id=2)
        block_hash = BlockHash(b"shared_hash_bytes_12")

        cache.insert(block_hash, block1)
        cache.insert(block_hash, block2)

        # get_block returns any block with that hash
        retrieved = cache.get_block(block_hash)
        assert retrieved in (block1, block2)

    def test_pop(self):
        """Test popping a specific block."""
        cache = BlockHashToBlockMap()
        block = CacheBlock(block_id=5)
        block_hash = BlockHash(b"test_hash_for_pop_12")

        cache.insert(block_hash, block)
        assert len(cache) == 1

        popped = cache.pop(block_hash, block.block_id)
        assert popped is block
        assert len(cache) == 0

    def test_pop_wrong_block_id(self):
        """Test popping with wrong block_id returns None."""
        cache = BlockHashToBlockMap()
        block = CacheBlock(block_id=5)
        block_hash = BlockHash(b"test_hash_wrong_id_1")

        cache.insert(block_hash, block)

        # Try to pop with wrong block_id
        popped = cache.pop(block_hash, 999)
        assert popped is None
        # Original block should still be in cache
        assert len(cache) == 1

    def test_pop_from_multiple(self):
        """Test popping one block when multiple exist for same hash."""
        cache = BlockHashToBlockMap()
        block1 = CacheBlock(block_id=1)
        block2 = CacheBlock(block_id=2)
        block_hash = BlockHash(b"multi_block_hash_123")

        cache.insert(block_hash, block1)
        cache.insert(block_hash, block2)

        # Pop block1
        popped = cache.pop(block_hash, 1)
        assert popped is block1

        # block2 should still be retrievable
        retrieved = cache.get_block(block_hash)
        assert retrieved is block2

    def test_clear(self):
        """Test clearing the map."""
        cache = BlockHashToBlockMap()
        for i in range(5):
            block = CacheBlock(block_id=i)
            cache.insert(BlockHash(f"hash_{i}_bytes_padding".encode()), block)

        assert len(cache) == 5

        cache.clear()
        assert len(cache) == 0


class TestBlockTable:
    """Tests for BlockTable (per-request block mapping)."""

    def test_default_values(self):
        """Test default values."""
        table = BlockTable(request_id="req-001")
        assert table.request_id == "req-001"
        assert table.block_ids == []
        assert table.num_tokens == 0

    def test_add_block(self):
        """Test adding a block."""
        table = BlockTable(request_id="req-001")
        table.add_block(block_id=5, num_tokens=64)

        assert table.block_ids == [5]
        assert table.num_tokens == 64

        table.add_block(block_id=10, num_tokens=32)
        assert table.block_ids == [5, 10]
        assert table.num_tokens == 96

    def test_len(self):
        """Test length (number of blocks)."""
        table = BlockTable(request_id="req-001", block_ids=[1, 2, 3])
        assert len(table) == 3

    def test_copy(self):
        """Test copying with new request ID."""
        table = BlockTable(
            request_id="req-001",
            block_ids=[1, 2, 3],
            num_tokens=192,
        )

        copied = table.copy("req-002")
        assert copied.request_id == "req-002"
        assert copied.block_ids == [1, 2, 3]
        assert copied.num_tokens == 192

        # Ensure it's a deep copy of block_ids
        copied.block_ids.append(4)
        assert table.block_ids == [1, 2, 3]


class TestPagedCacheManager:
    """Tests for PagedCacheManager."""

    def test_initialization(self):
        """Test manager initialization."""
        manager = PagedCacheManager(
            block_size=64,
            max_blocks=100,
            model_name="test-model",
            initial_blocks=50,
        )

        assert manager.block_size == 64
        assert manager.max_blocks == 100
        assert manager.model_name == "test-model"
        # Null block is reserved
        assert manager.free_blocks == 49  # 50 initial - 1 null

    def test_null_block_reserved(self):
        """Test that null block is properly reserved."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        assert manager.null_block is not None
        assert manager.null_block.is_null is True
        assert manager.null_block.ref_count == 1
        assert manager.null_block.block_id in manager.allocated_blocks

    def test_allocate_block(self):
        """Test allocating a single block."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)
        initial_free = manager.free_blocks

        block = manager.allocate_block()
        assert block is not None
        assert block.ref_count == 1
        assert block.block_id in manager.allocated_blocks
        assert manager.free_blocks == initial_free - 1

    def test_free_block(self):
        """Test freeing a block."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block_id = block.block_id
        initial_free = manager.free_blocks

        result = manager.free_block(block_id)
        assert result is True
        assert manager.free_blocks == initial_free + 1
        assert block_id not in manager.allocated_blocks

    def test_free_block_clears_hash_and_token_count(self):
        """Free-queue blocks must carry no stale hash or token_count."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block.block_hash = compute_block_hash(None, [1, 2, 3])
        block.token_count = 3

        assert manager.free_block(block.block_id) is True
        assert block.block_hash is None
        assert block.token_count == 0
        assert manager.cold_block_count == 0

    def test_free_block_shared(self):
        """Test freeing a shared block only decrements ref_count."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block.ref_count = 2  # Simulating shared block
        block_id = block.block_id
        initial_free = manager.free_blocks

        result = manager.free_block(block_id)
        assert result is False  # Not actually freed
        assert block.ref_count == 1
        assert manager.free_blocks == initial_free  # No change

    def test_evict_block_permanently_no_double_enqueue(self):
        """Evicting a block already in the free queue must not re-link it.

        Freed blocks with ref_count == 0 are already linked; a second append
        corrupts the chain -- num_free_blocks over-counts and two popleft()s
        can hand out the same block.
        """
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        manager.register_block_hash(block, [1, 2, 3])
        block_id = block.block_id
        queue_before = manager.free_block_queue.num_free_blocks

        # Free puts it in the queue; evict walks the same queue.
        assert manager.free_block(block_id) is True
        assert manager.evict_block_permanently(block_id) is True

        assert manager.free_block_queue.num_free_blocks == queue_before + 1
        assert block.block_hash is None

        # The queue must still hand out distinct blocks: drain everything
        # and check for duplicates.
        seen = set()
        while manager.free_block_queue.num_free_blocks > 0:
            drained = manager.free_block_queue.popleft()
            assert drained.block_id not in seen
            seen.add(drained.block_id)

    def test_evict_block_permanently_enqueues_unqueued_block(self):
        """An allocated block with ref 0 (not in the queue) gets enqueued."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block_id = block.block_id
        # Simulate a ref-0 allocated block outside the free queue.
        manager.allocated_blocks[block_id] = block
        block.ref_count = 0
        queue_before = manager.free_block_queue.num_free_blocks

        assert manager.evict_block_permanently(block_id) is True
        assert manager.free_block_queue.num_free_blocks == queue_before + 1
        assert block.next_free_block is not None

    def test_evict_block_permanently_rejects_negative_id_and_updates_token_stats(self):
        """Negative block IDs must fail and valid evictions must decrement cached tokens."""
        manager = PagedCacheManager(block_size=64, max_blocks=8, initial_blocks=8)
        block = manager.allocate_block()
        assert block is not None
        manager.set_block_token_count(block, 12)

        assert manager.evict_block_permanently(-1) is False
        assert manager.evict_block_permanently(-8) is False
        assert manager.blocks[-1].next_free_block is not None
        assert manager.stats.total_tokens_cached == 12

        assert manager.release_for_eviction([block.block_id]) == 1
        assert manager.evict_block_permanently(block.block_id) is True
        assert block.token_count == 0
        assert manager.stats.total_tokens_cached == 0

    def test_free_block_clamps_refcount_after_release_for_eviction(self):
        """Freeing a block already released to ref_count 0 must not underflow to -1."""
        manager = PagedCacheManager(block_size=64, max_blocks=8, initial_blocks=8)
        block = manager.allocate_block()
        assert block is not None
        assert manager.release_for_eviction([block.block_id]) == 1
        assert block.ref_count == 0

        assert manager.free_block(block.block_id) is True
        assert block.ref_count == 0
        assert block.next_free_block is not None

    def test_touch_unlinks_free_block_and_handles_released_allocated_block(self):
        """touch unlinks queued blocks and increments ref_count on released allocated blocks."""
        manager = PagedCacheManager(block_size=64, max_blocks=8, initial_blocks=8)
        block = manager.allocate_block()
        assert block is not None
        init_stats = manager.get_stats()

        # Release without moving to free queue; touch must not alter free_block_queue.
        assert manager.release_for_eviction([block.block_id]) == 1
        assert block.ref_count == 0
        assert block.next_free_block is None
        manager.touch([block])
        assert block.ref_count == 1
        assert block.next_free_block is None
        assert manager.get_stats().allocated_blocks == init_stats.allocated_blocks
        assert manager.get_stats().free_blocks == init_stats.free_blocks

        # Move to free queue; touch must unlink and restore to allocated_blocks.
        assert manager.free_block(block.block_id) is True
        assert block.next_free_block is not None
        manager.touch([block])
        assert block.ref_count == 1
        assert block.next_free_block is None
        assert block.block_id in manager.allocated_blocks
        assert manager.get_stats().allocated_blocks == init_stats.allocated_blocks
        assert manager.get_stats().free_blocks == init_stats.free_blocks

    def test_increment_ref(self):
        """Test incrementing reference count."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        assert block.ref_count == 1

        result = manager.increment_ref(block.block_id)
        assert result is True
        assert block.ref_count == 2

    def test_acquire_cached_block_success(self):
        """Acquire takes a reference when the block still holds the hash."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block.block_hash = b"chain-hash"

        acquired = manager.acquire_cached_block(block.block_id, b"chain-hash")
        assert acquired is block
        assert block.ref_count == 2

    def test_acquire_cached_block_rejects_hash_mismatch(self):
        """A reassigned block (different hash) must not be handed out."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block.block_hash = b"chain-hash"

        assert manager.acquire_cached_block(block.block_id, b"other-hash") is None
        assert block.ref_count == 1

    def test_acquire_cached_block_rejects_unallocated(self):
        """A freed / never-allocated block id must not be handed out."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block.block_hash = b"chain-hash"
        manager.free_block(block.block_id)

        assert manager.acquire_cached_block(block.block_id, b"chain-hash") is None
        assert manager.acquire_cached_block(9999, b"chain-hash") is None

    def test_create_block_table(self):
        """Test creating a block table for a request."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        table = manager.create_block_table("req-001")
        assert table.request_id == "req-001"
        assert "req-001" in manager.request_tables

    def test_get_block_table(self):
        """Test getting an existing block table."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        manager.create_block_table("req-001")
        table = manager.get_block_table("req-001")
        assert table is not None
        assert table.request_id == "req-001"

        # Non-existent table
        assert manager.get_block_table("req-nonexistent") is None

    def test_delete_block_table(self):
        """Test deleting a block table frees associated blocks."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        # Create table and add blocks
        table = manager.create_block_table("req-001")
        for _ in range(3):
            block = manager.allocate_block()
            assert block is not None
            table.block_ids.append(block.block_id)

        initial_free = manager.free_blocks

        # Delete table
        manager.delete_block_table("req-001")
        assert "req-001" not in manager.request_tables
        assert manager.free_blocks == initial_free + 3

    def test_find_shared_prefix(self):
        """Test finding shared prefix blocks."""
        manager = PagedCacheManager(block_size=4, max_blocks=100, initial_blocks=100)

        # Create and cache some blocks
        tokens1 = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 full blocks
        blocks = [manager.allocate_block() for _ in range(2)]

        # Cache the blocks with their hashes
        parent_hash = None
        for i, block in enumerate(blocks):
            assert block is not None
            start = i * 4
            end = start + 4
            block_tokens = tokens1[start:end]
            manager.register_block_hash(block, block_tokens, parent_hash)
            parent_hash = block.block_hash

        # Find shared prefix for same tokens
        shared_ids, shared_hashes, remaining = manager.find_shared_prefix(tokens1)
        assert len(shared_ids) == 2
        assert len(shared_hashes) == 2
        assert all(h is not None for h in shared_hashes)
        assert remaining == []
        # Each returned hash matches its block's actual stored hash, and
        # is usable directly with acquire_cached_block (A2): the caller no
        # longer has to trust membership alone via increment_ref.
        for block_id, expected_hash in zip(shared_ids, shared_hashes):
            block = manager.allocated_blocks[block_id]
            assert expected_hash == block.block_hash
            acquired = manager.acquire_cached_block(block_id, expected_hash)
            assert acquired is not None
            assert acquired.block_id == block_id

    def test_find_shared_prefix_hash_mismatch_is_rejected_by_acquire(self):
        """A2 regression: acquire_cached_block must refuse a block whose
        hash no longer matches what find_shared_prefix observed -- the
        TOCTOU case where the block was reassigned to different content
        between the lookup and the caller taking a reference."""
        manager = PagedCacheManager(block_size=4, max_blocks=100, initial_blocks=100)

        tokens1 = [1, 2, 3, 4]
        block = manager.allocate_block()
        assert block is not None
        manager.register_block_hash(block, tokens1, None)

        shared_ids, shared_hashes, _ = manager.find_shared_prefix(tokens1)
        assert len(shared_ids) == 1
        stale_hash = shared_hashes[0]

        # Simulate a concurrent eviction + reallocation for different
        # content between the lookup and the caller's acquire.
        block.block_hash = b"different-content-hash-______"

        assert manager.acquire_cached_block(shared_ids[0], stale_hash) is None

    def test_evict_block_permanently(self):
        """Test permanent block eviction."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block_id = block.block_id
        block.ref_count = 0  # Make evictable
        block.block_hash = BlockHash(b"test_hash_for_evict")
        manager.cached_block_hash_to_block.insert(block.block_hash, block)

        initial_free = manager.free_blocks

        result = manager.evict_block_permanently(block_id)
        assert result is True
        assert block_id not in manager.allocated_blocks
        assert manager.free_blocks == initial_free + 1

    def test_evict_block_in_use_fails(self):
        """Test evicting block in use fails."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        block = manager.allocate_block()
        block_id = block.block_id
        # block.ref_count is already 1 (in use)

        result = manager.evict_block_permanently(block_id)
        assert result is False
        assert block_id in manager.allocated_blocks

    def test_dynamic_block_growth(self):
        """Test dynamic block pool growth."""
        manager = PagedCacheManager(
            block_size=64,
            max_blocks=100,
            initial_blocks=10,
        )

        # Initially should have 10 blocks (9 free after null block)
        assert manager._current_allocated_count == 10
        assert manager.free_blocks == 9

        # Allocate more than initial - should grow
        blocks = [manager.allocate_block() for _ in range(15)]
        assert all(block is not None for block in blocks)
        assert len(blocks) == 15

        # Pool should have grown
        assert manager._current_allocated_count > 10

    def test_stats(self):
        """Test cache statistics."""
        manager = PagedCacheManager(block_size=64, max_blocks=100, initial_blocks=100)

        # Initial stats
        stats = manager.get_stats()
        assert stats.allocated_blocks == 1  # null block
        assert stats.free_blocks == 99

        # Allocate some blocks
        for _ in range(5):
            assert manager.allocate_block() is not None
        stats = manager.get_stats()
        assert stats.allocated_blocks == 6

    def test_clear(self):
        """Test clearing all cache data."""
        manager = PagedCacheManager(
            block_size=64,
            max_blocks=100,
            initial_blocks=50,
        )

        # Allocate blocks and create tables
        for _ in range(10):
            assert manager.allocate_block() is not None
        manager.create_block_table("req-001")

        cleared = manager.clear()
        assert cleared > 0

        # After clear, should be reset to initial state
        assert len(manager.request_tables) == 0
        # Only null block should be allocated
        assert len(manager.allocated_blocks) == 1

    def test_usage_property(self):
        """Test usage ratio property."""
        manager = PagedCacheManager(block_size=64, max_blocks=10, initial_blocks=10)

        # Initially low usage (only null block)
        assert manager.usage < 0.2

        # Allocate more blocks
        for _ in range(5):
            assert manager.allocate_block() is not None
        # Usage should increase
        assert manager.usage > 0.5

    def test_get_computed_blocks_ssd_fallback(self):
        """Test that get_computed_blocks falls back to SSD cache on in-memory miss."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )

        tokens = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 full blocks

        # Compute block hashes for these tokens
        hash1 = compute_block_hash(None, [1, 2, 3, 4], model_name="test-model")
        hash2 = compute_block_hash(hash1, [5, 6, 7, 8], model_name="test-model")

        # Mock SSD cache manager that reports both blocks exist
        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h in (hash1, hash2))
        manager._paged_ssd_cache_manager = mock_ssd

        # In-memory cache is empty, but SSD has the blocks
        cached_blocks, num_tokens = manager.get_computed_blocks(tokens)

        assert num_tokens == 8
        assert len(cached_blocks) == 2
        assert mock_ssd.has_block.call_count == 2

        # Blocks should now be registered in memory
        assert manager.cached_block_hash_to_block.get_block(hash1) is not None
        assert manager.cached_block_hash_to_block.get_block(hash2) is not None

    def test_get_computed_blocks_ssd_fallback_partial(self):
        """Test SSD fallback with partial hit (first block on SSD, second not)."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )

        tokens = [1, 2, 3, 4, 5, 6, 7, 8]

        hash1 = compute_block_hash(None, [1, 2, 3, 4], model_name="test-model")

        # Only first block exists on SSD
        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h == hash1)
        manager._paged_ssd_cache_manager = mock_ssd

        cached_blocks, num_tokens = manager.get_computed_blocks(tokens)

        assert num_tokens == 4
        assert len(cached_blocks) == 1

    def test_get_computed_blocks_ssd_fallback_no_free_blocks(self):
        """SSD fallback should not raise when no free blocks are available."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=2, model_name="test-model", initial_blocks=2
        )

        # block 0 is reserved null block; allocate the only remaining free block
        # so fallback has no free blocks left to register SSD hits.
        allocated = manager.allocate_block()
        assert allocated is not None
        assert manager.free_block_queue.num_free_blocks == 0

        tokens = [1, 2, 3, 4]
        hash1 = compute_block_hash(None, tokens, model_name="test-model")

        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h == hash1)
        manager._paged_ssd_cache_manager = mock_ssd

        # Robust behavior: graceful miss, not ValueError from popleft().
        cached_blocks, num_tokens = manager.get_computed_blocks(tokens)

        assert num_tokens == 0
        assert cached_blocks == []
        assert manager.stats.misses >= 1

    def test_get_computed_blocks_ssd_fallback_updates_stats(self):
        """SSD fallback registration should keep cache stats in sync."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )

        tokens = [1, 2, 3, 4, 5, 6, 7, 8]
        hash1 = compute_block_hash(None, [1, 2, 3, 4], model_name="test-model")
        hash2 = compute_block_hash(hash1, [5, 6, 7, 8], model_name="test-model")

        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h in (hash1, hash2))
        manager._paged_ssd_cache_manager = mock_ssd

        initial_allocated = manager.stats.allocated_blocks
        initial_free = manager.stats.free_blocks

        cached_blocks, num_tokens = manager.get_computed_blocks(tokens)

        assert len(cached_blocks) == 2
        assert num_tokens == 8
        assert manager.stats.allocated_blocks == initial_allocated + 2
        assert manager.stats.free_blocks == initial_free - 2

    @staticmethod
    def _register_full(manager, parent_hash, tokens):
        block = manager.allocate_block()
        manager.register_block_hash(block, tokens, parent_hash)
        block.token_count = len(tokens)
        block.ref_count = 0
        return block.block_hash

    @staticmethod
    def _register_tail(manager, parent_hash, tokens, hot=True):
        tail_hash = compute_block_hash(parent_hash, tokens, model_name="test-model")
        if hot:
            block = manager.allocate_block()
            block.block_hash = tail_hash
            block.token_count = len(tokens)
            block.ref_count = 0
            manager.cached_block_hash_to_block.insert(tail_hash, block)
        manager.register_tail_block(parent_hash, tail_hash, len(tokens))
        return tail_hash

    def test_get_computed_blocks_matches_tail_after_full_chain(self):
        """A tail under the last matched block extends the hit past the grid."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )
        full_hash = self._register_full(manager, None, [1, 2, 3, 4])
        tail_hash = self._register_tail(manager, full_hash, [5, 6])

        # The next full block misses, but the tail still covers its prefix.
        blocks, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 5, 6, 7, 8])
        assert num_tokens == 6
        assert [b.block_hash for b in blocks] == [full_hash, tail_hash]
        assert blocks[-1].token_count == 2

        # Exact end on the tail.
        _, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 5, 6])
        assert num_tokens == 6
        # Token mismatch inside the tail.
        _, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 5, 9, 7, 8])
        assert num_tokens == 4
        # Tail longer than the remaining prompt.
        _, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 5])
        assert num_tokens == 4

    def test_get_computed_blocks_root_tail_prefers_longest(self):
        """Prompts shorter than a block match a chain-root tail, longest first."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )
        short_hash = self._register_tail(manager, None, [1, 2])
        long_hash = self._register_tail(manager, None, [1, 2, 3])

        blocks, num_tokens = manager.get_computed_blocks([1, 2, 3])
        assert num_tokens == 3
        assert blocks[0].block_hash == long_hash
        blocks, num_tokens = manager.get_computed_blocks([1, 2, 9])
        assert num_tokens == 2
        assert blocks[0].block_hash == short_hash
        # A full-block prompt with no matching full block still finds the tail.
        _, num_tokens = manager.get_computed_blocks([1, 2, 3, 9, 9])
        assert num_tokens == 3
        # The per-parent index stays bounded as tails accumulate. Shared tails
        # have their own cap of half the slots and are never evicted by
        # one-off tails.
        from omlx.cache.paged_cache import _TAIL_INDEX_PER_PARENT

        shared = [bytes([100 + i]) * 4 for i in range(_TAIL_INDEX_PER_PARENT)]
        for tail_hash in shared:
            manager.register_tail_block(None, tail_hash, 4, shared=True)
        for i in range(_TAIL_INDEX_PER_PARENT + 2):
            manager.register_tail_block(None, bytes([i]) * 4, i + 4)
        tails = manager._tail_index[None]
        half = _TAIL_INDEX_PER_PARENT // 2
        assert len(tails) == _TAIL_INDEX_PER_PARENT
        assert [h for h in tails if manager.is_shared_tail(h)] == shared[-half:]

    def test_tail_index_evicts_least_recently_used_parent(self, monkeypatch):
        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )
        monkeypatch.setattr("omlx.cache.paged_cache._TAIL_INDEX_MAX_PARENTS", 2)
        first_parent = self._register_full(manager, None, [1, 2, 3, 4])
        first_tail = self._register_tail(manager, first_parent, [5, 6])
        second_parent = self._register_full(manager, None, [7, 8, 9, 10])
        second_tail = self._register_tail(manager, second_parent, [11, 12])
        manager.register_tail_block(first_parent, first_tail, 2, shared=True)
        manager.register_tail_block(second_parent, second_tail, 2, shared=True)

        _, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 5, 6])
        assert num_tokens == 6

        third_parent = self._register_full(manager, None, [13, 14, 15, 16])
        self._register_tail(manager, third_parent, [17, 18])

        _, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 5, 6])
        assert num_tokens == 6
        _, num_tokens = manager.get_computed_blocks([7, 8, 9, 10, 11, 12])
        assert num_tokens == 4
        assert manager.is_shared_tail(first_tail)
        assert not manager.is_shared_tail(second_tail)

    def test_get_computed_blocks_tail_cold_registration_and_stale_pruning(self):
        """Indexed tails are verified against the tiers on every lookup."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )
        full_hash = self._register_full(manager, None, [1, 2, 3, 4])
        cold_hash = self._register_tail(manager, full_hash, [5, 6, 7], hot=False)
        stale_hash = self._register_tail(manager, full_hash, [5, 6], hot=False)

        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h == cold_hash)
        manager._paged_ssd_cache_manager = mock_ssd

        blocks, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 5, 6, 7, 8])
        assert num_tokens == 7
        assert blocks[-1].block_hash == cold_hash
        assert blocks[-1].token_count == 3
        assert manager.cached_block_hash_to_block.get_block(cold_hash) is blocks[-1]

        # The shorter tail was tried after the cold one missed the prompt
        # length check below, so it is still indexed; a lookup that reaches
        # it prunes the entry once no tier holds it.
        assert stale_hash in manager._tail_index[full_hash]
        _, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 5, 6])
        assert num_tokens == 4
        assert stale_hash not in manager._tail_index[full_hash]

    def test_match_tail_block_hashes_once_per_distinct_length(self, monkeypatch):
        """Multiple same-length tails under one parent hash at most once per length."""
        import omlx.cache.paged_cache as paged_cache_mod

        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )
        full_hash = self._register_full(manager, None, [1, 2, 3, 4])

        long_hashes = [
            self._register_tail(manager, full_hash, [100 + i, 200 + i, 300 + i])
            for i in range(10)
        ]
        short_hashes = [
            self._register_tail(manager, full_hash, [400 + i, 500 + i])
            for i in range(8)
        ]

        hash_calls = 0
        real_compute = paged_cache_mod.compute_block_hash

        def counting_compute(*args, **kwargs):
            nonlocal hash_calls
            hash_calls += 1
            return real_compute(*args, **kwargs)

        monkeypatch.setattr(paged_cache_mod, "compute_block_hash", counting_compute)

        # Miss: 1 full block hash + 2 distinct tail lengths (3 and 2).
        blocks, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 901, 902, 903])
        assert num_tokens == 4
        assert [b.block_hash for b in blocks] == [full_hash]
        assert hash_calls == 3

        # Hit on oldest length-3 tail: 1 full block + 1 tail hash, and LRU promoted.
        hash_calls = 0
        blocks, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 100, 200, 300])
        assert num_tokens == 7
        assert [b.block_hash for b in blocks] == [full_hash, long_hashes[0]]
        assert hash_calls == 2
        assert list(manager._tail_index[full_hash])[-1] == long_hashes[0]

        # Hit on length-2 tail after length-3 misses: 1 full block + 2 tail hashes.
        hash_calls = 0
        blocks, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 403, 503, 999])
        assert num_tokens == 6
        assert [b.block_hash for b in blocks] == [full_hash, short_hashes[3]]
        assert hash_calls == 3

        # All indexed lengths exceed remaining (1): 0 tail hashes.
        hash_calls = 0
        blocks, num_tokens = manager.get_computed_blocks([1, 2, 3, 4, 100])
        assert num_tokens == 4
        assert [b.block_hash for b in blocks] == [full_hash]
        assert hash_calls == 1

    def test_match_tail_block_edge_cases_and_extra_key_ranges(self, monkeypatch):
        """Verify extra_key_ranges, length-mismatch guard, and cold-restore alloc failure."""
        import omlx.cache.paged_cache as paged_cache_mod

        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )
        ranges = [(0, ("img-a",))]
        full_hash = compute_block_hash(
            None, [1, 2, 3, 4], extra_keys=("img-a",), model_name="test-model"
        )
        full_block = manager.allocate_block()
        assert full_block is not None
        full_block.block_hash = full_hash
        full_block.token_count = 4
        full_block.ref_count = 0
        manager.cached_block_hash_to_block.insert(full_hash, full_block)

        tail_hashes = []
        for i in range(6):
            tokens = [10 + i, 20 + i]
            h = compute_block_hash(
                full_hash, tokens, extra_keys=("img-a",), model_name="test-model"
            )
            block = manager.allocate_block()
            assert block is not None
            block.block_hash = h
            block.token_count = 2
            block.ref_count = 0
            manager.cached_block_hash_to_block.insert(h, block)
            manager.register_tail_block(full_hash, h, 2)
            tail_hashes.append(h)

        hash_calls = 0
        real_compute = paged_cache_mod.compute_block_hash

        def counting_compute(*args, **kwargs):
            nonlocal hash_calls
            hash_calls += 1
            return real_compute(*args, **kwargs)

        monkeypatch.setattr(paged_cache_mod, "compute_block_hash", counting_compute)

        blocks, num_tokens = manager.get_computed_blocks(
            [1, 2, 3, 4, 12, 22], extra_key_ranges=ranges
        )
        assert num_tokens == 6
        assert [b.block_hash for b in blocks] == [full_hash, tail_hashes[2]]
        assert hash_calls == 2

        # Corrupting the indexed length for tail_hashes[0] must prevent a false match.
        manager._tail_index[full_hash][tail_hashes[0]] = 3
        blocks, num_tokens = manager.get_computed_blocks(
            [1, 2, 3, 4, 10, 20], extra_key_ranges=ranges
        )
        assert num_tokens == 4
        assert [b.block_hash for b in blocks] == [full_hash]

        # Cold-restore allocation failure must return None immediately without
        # falling through to shorter tails.
        cold_hash = compute_block_hash(
            full_hash, [12, 22, 32], extra_keys=("img-a",), model_name="test-model"
        )
        manager.register_tail_block(full_hash, cold_hash, 3)
        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h == cold_hash)
        manager._paged_ssd_cache_manager = mock_ssd
        monkeypatch.setattr(manager, "allocate_block", lambda: None)

        blocks, num_tokens = manager.get_computed_blocks(
            [1, 2, 3, 4, 12, 22, 32], extra_key_ranges=ranges
        )
        assert num_tokens == 4
        assert [b.block_hash for b in blocks] == [full_hash]

    def test_get_computed_blocks_no_ssd_no_regression(self):
        """Test that without SSD cache manager, behavior is unchanged."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
        )

        tokens = [1, 2, 3, 4, 5, 6, 7, 8]

        # No SSD manager set
        assert manager._paged_ssd_cache_manager is None

        cached_blocks, num_tokens = manager.get_computed_blocks(tokens)

        assert num_tokens == 0
        assert len(cached_blocks) == 0


class TestPrecomputedBlockHashAndLocking:
    """Verify find_cached_block and register_block_hash avoid hashing under _lock."""

    def test_find_and_register_accept_precomputed_block_hash(self, monkeypatch):
        import omlx.cache.paged_cache as paged_cache_mod

        manager = PagedCacheManager(
            block_size=4, max_blocks=16, model_name="test-model", initial_blocks=16
        )
        tokens = [10, 20, 30, 40]
        precomputed = compute_block_hash(None, tokens, model_name="test-model")
        block = manager.allocate_block()
        assert block is not None

        def fail_if_called(*args, **kwargs):
            raise AssertionError("compute_block_hash should not be called")

        monkeypatch.setattr(paged_cache_mod, "compute_block_hash", fail_if_called)

        manager.register_block_hash(block, tokens, None, block_hash=precomputed)
        found = manager.find_cached_block(tokens, None, block_hash=precomputed)

        assert block.block_hash == precomputed
        assert found is block

    def test_find_and_register_compute_hash_outside_lock(self, monkeypatch):
        import omlx.cache.paged_cache as paged_cache_mod

        manager = PagedCacheManager(
            block_size=4, max_blocks=16, model_name="test-model", initial_blocks=16
        )

        class TrackingLock:
            def __init__(self, inner):
                self._inner = inner
                self.held = False

            def __enter__(self):
                self._inner.__enter__()
                self.held = True
                return self

            def __exit__(self, *exc):
                self.held = False
                return self._inner.__exit__(*exc)

        tracker = TrackingLock(manager._lock)
        manager._lock = tracker

        observed_lock_states = []
        real_compute = paged_cache_mod.compute_block_hash

        def spy_compute(*args, **kwargs):
            observed_lock_states.append(tracker.held)
            return real_compute(*args, **kwargs)

        monkeypatch.setattr(paged_cache_mod, "compute_block_hash", spy_compute)

        block = manager.allocate_block()
        assert block is not None
        tokens = [1, 2, 3, 4]
        manager.register_block_hash(block, tokens, None)
        found = manager.find_cached_block(tokens, None)

        assert found is block
        assert observed_lock_states == [False, False]


class TestIdleBlockReclamation:
    """Verify allocate_block reclaims idle ref_count==0 blocks at capacity."""

    def test_allocate_block_reclaims_released_blocks_in_lru_order(self):
        manager = PagedCacheManager(
            block_size=4, max_blocks=4, model_name="test-model", initial_blocks=4
        )
        dropped = []
        manager.on_block_hash_dropped = dropped.append

        b1 = manager.allocate_block()
        b2 = manager.allocate_block()
        b3 = manager.allocate_block()
        assert b1 is not None and b2 is not None and b3 is not None
        assert manager.allocate_block() is None

        for idx, blk in enumerate((b1, b2, b3), start=1):
            manager.register_block_hash(blk, [idx, idx + 1, idx + 2, idx + 3])
            manager.set_block_token_count(blk, 4)
        h1, h2, h3 = b1.block_hash, b2.block_hash, b3.block_hash

        # Tie on last_access between b2 and b3 breaks deterministically by block_id.
        b1.last_access = 30.0
        b2.last_access = 10.0
        b3.last_access = 10.0
        assert (
            manager.release_for_eviction([b1.block_id, b2.block_id, b3.block_id]) == 3
        )

        r1 = manager.allocate_block()
        r2 = manager.allocate_block()
        r3 = manager.allocate_block()
        assert r1 is not None and r1.block_id == b2.block_id
        assert r2 is not None and r2.block_id == b3.block_id
        assert r3 is not None and r3.block_id == b1.block_id
        assert dropped == [h2, h3, h1]
        assert manager.stats.total_tokens_cached == 0
        assert manager.allocate_block() is None

    def test_lazy_ssd_restore_reclaims_idle_without_self_eviction(self):
        manager = PagedCacheManager(
            block_size=4, max_blocks=3, model_name="test-model", initial_blocks=3
        )
        h1 = compute_block_hash(None, [1, 2, 3, 4], model_name="test-model")
        h2 = compute_block_hash(h1, [5, 6, 7, 8], model_name="test-model")
        h3 = compute_block_hash(h2, [9, 10, 11, 12], model_name="test-model")
        h_tail = compute_block_hash(h2, [9, 10], model_name="test-model")

        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h in {h1, h2, h3, h_tail})
        manager.set_paged_ssd_cache_manager(mock_ssd)
        manager.register_tail_block(h2, h_tail, 2)

        # Exhaust free queue with idle blocks left by release_for_eviction.
        a = manager.allocate_block()
        b = manager.allocate_block()
        assert a is not None and b is not None
        assert manager.release_for_eviction([a.block_id, b.block_id]) == 2
        assert manager.free_block_queue.num_free_blocks == 0

        blocks, num_tokens = manager.get_computed_blocks(list(range(1, 13)))
        assert num_tokens == 8
        assert [blk.block_hash for blk in blocks] == [h1, h2]
        assert all(blk.ref_count == 0 for blk in blocks)
        assert manager.stats.total_tokens_cached == 8

        # Tail restore at capacity cannot evict h1 or h2.
        tail_blocks, tail_tokens = manager.get_computed_blocks(list(range(1, 11)))
        assert tail_tokens == 8
        assert [blk.block_hash for blk in tail_blocks] == [h1, h2]
        assert manager.cached_block_hash_to_block.get_block(h1) is not None
        assert manager.cached_block_hash_to_block.get_block(h2) is not None

    def test_idle_block_touch_reorders_eviction(self):
        manager = PagedCacheManager(
            block_size=4, max_blocks=4, model_name="test-model", initial_blocks=4
        )
        b1 = manager.allocate_block()
        b2 = manager.allocate_block()
        b3 = manager.allocate_block()
        assert b1 is not None and b2 is not None and b3 is not None

        t1, t2, t3 = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]
        manager.register_block_hash(b1, t1)
        manager.register_block_hash(b2, t2)
        manager.register_block_hash(b3, t3)

        b1.last_access = 10.0
        b2.last_access = 20.0
        b3.last_access = 30.0
        assert (
            manager.release_for_eviction([b1.block_id, b2.block_id, b3.block_id]) == 3
        )

        # Touching b1 while idle advances last_access past b2 and b3 without
        # changing ref_count; eviction must re-push b1 and evict b2, b3, b1.
        found = manager.find_cached_block(t1)
        assert found is b1
        assert b1.ref_count == 0
        assert b1.last_access > b3.last_access

        r1 = manager.allocate_block()
        r2 = manager.allocate_block()
        r3 = manager.allocate_block()
        assert r1 is not None and r1.block_id == b2.block_id
        assert r2 is not None and r2.block_id == b3.block_id
        assert r3 is not None and r3.block_id == b1.block_id

    def test_repeated_acquire_release_compacts_evictable_heap(self):
        manager = PagedCacheManager(
            block_size=4, max_blocks=8, model_name="test-model", initial_blocks=8
        )
        blocks = [manager.allocate_block() for _ in range(4)]
        assert all(b is not None for b in blocks)
        block_ids = [b.block_id for b in blocks if b is not None]
        assert manager.release_for_eviction(block_ids) == 4

        cap = max(2 * manager.max_blocks, 1024)
        for _ in range(300):
            for bid in block_ids:
                assert manager.increment_ref(bid)
            assert manager.release_for_eviction(block_ids) == 4
            assert len(manager._evictable_heap) <= cap

        # Fill remaining free slots and verify compaction preserved evictability.
        extra = [manager.allocate_block() for _ in range(3)]
        assert all(b is not None for b in extra)
        assert manager.free_block_queue.num_free_blocks == 0
        reclaimed = manager.allocate_block()
        assert reclaimed is not None
        assert reclaimed.block_id in block_ids

    def test_clear_resets_evictable_heap(self):
        manager = PagedCacheManager(
            block_size=4, max_blocks=4, model_name="test-model", initial_blocks=4
        )
        blocks = [manager.allocate_block() for _ in range(3)]
        assert all(b is not None for b in blocks)
        assert (
            manager.release_for_eviction([b.block_id for b in blocks if b is not None])
            == 3
        )
        assert len(manager._evictable_heap) == 3

        manager.clear()
        assert manager._evictable_heap == []

        fresh = [manager.allocate_block() for _ in range(3)]
        assert all(b is not None for b in fresh)
        assert manager.allocate_block() is None

    def test_all_pinned_blocks_drain_stale_heap_and_return_none(self):
        manager = PagedCacheManager(
            block_size=4, max_blocks=4, model_name="test-model", initial_blocks=4
        )
        blocks = [manager.allocate_block() for _ in range(3)]
        assert all(b is not None for b in blocks)
        block_ids = [b.block_id for b in blocks if b is not None]

        assert manager.release_for_eviction(block_ids) == 3
        assert len(manager._evictable_heap) == 3
        for bid in block_ids:
            assert manager.increment_ref(bid)

        assert manager.allocate_block() is None
        assert manager._evictable_heap == []

    def test_lazy_tail_restore_block_is_evictable(self):
        manager = PagedCacheManager(
            block_size=4, max_blocks=3, model_name="test-model", initial_blocks=3
        )
        h_tail = compute_block_hash(None, [1, 2], model_name="test-model")
        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h == h_tail)
        manager.set_paged_ssd_cache_manager(mock_ssd)
        manager.register_tail_block(None, h_tail, 2)

        blocks, num_tokens = manager.get_computed_blocks([1, 2])
        assert num_tokens == 2
        assert len(blocks) == 1
        tail_block = blocks[0]
        assert tail_block.ref_count == 0

        other = manager.allocate_block()
        assert other is not None
        assert manager.free_block_queue.num_free_blocks == 0

        # Tail block has ref_count == 0 and must be reclaimed at capacity.
        reclaimed = manager.allocate_block()
        assert reclaimed is not None
        assert reclaimed.block_id == tail_block.block_id

    def test_allocate_block_at_capacity_is_sub_millisecond(self):
        n = 10_000
        manager = PagedCacheManager(
            block_size=64, max_blocks=n, initial_blocks=n, model_name="test-model"
        )
        ids = []
        for _ in range(n - 1):
            blk = manager.allocate_block()
            assert blk is not None
            ids.append(blk.block_id)
        assert manager.release_for_eviction(ids) == n - 1
        assert manager.free_block_queue.num_free_blocks == 0

        iters = 200
        t0 = time.perf_counter()
        for _ in range(iters):
            blk = manager.allocate_block()
            assert blk is not None
            assert manager.release_for_eviction([blk.block_id]) == 1
        elapsed_ms_per_block = (time.perf_counter() - t0) * 1000.0 / iters
        assert elapsed_ms_per_block < 1.0, (
            f"Expected sub-millisecond allocate_block at N={n}, "
            f"got {elapsed_ms_per_block:.3f} ms/block"
        )


class TestTokenCountAccounting:
    """Verify centralized block token count accounting in PagedCacheManager."""

    def test_set_block_token_count_edge_cases_and_delta_updates(self):
        manager = PagedCacheManager(
            block_size=4, max_blocks=4, model_name="test-model", initial_blocks=4
        )
        block = manager.allocate_block()
        assert block is not None

        with pytest.raises(ValueError, match="non-negative"):
            manager.set_block_token_count(block, -1)

        # Null block and unallocated blocks are ignored.
        free_block = manager.blocks[-1]
        assert free_block.block_id not in manager.allocated_blocks
        manager.set_block_token_count(manager.null_block, 4)
        manager.set_block_token_count(free_block, 4)
        assert manager.null_block.token_count == 0
        assert free_block.token_count == 0
        assert manager.stats.total_tokens_cached == 0

        # Repeated updates on an allocated block apply signed deltas.
        manager.set_block_token_count(block, 2)
        assert block.token_count == 2
        assert manager.stats.total_tokens_cached == 2

        manager.set_block_token_count(block, 4)
        assert block.token_count == 4
        assert manager.stats.total_tokens_cached == 4

        manager.set_block_token_count(block, 1)
        assert block.token_count == 1
        assert manager.stats.total_tokens_cached == 1

    def test_store_lazy_restore_and_free_preserves_live_total_tokens_cached(self):
        """Regression test: freeing a stored block must not zero out lazy-restored tokens."""
        manager = PagedCacheManager(
            block_size=4, max_blocks=8, model_name="test-model", initial_blocks=8
        )
        h_restored = compute_block_hash(None, [10, 11, 12, 13], model_name="test-model")
        mock_ssd = MagicMock(spec=[])
        mock_ssd.has_block = MagicMock(side_effect=lambda h: h == h_restored)
        manager.set_paged_ssd_cache_manager(mock_ssd)

        # 1. Store a block via allocate + set_block_token_count.
        stored_block = manager.allocate_block()
        assert stored_block is not None
        manager.set_block_token_count(stored_block, 4)
        manager.register_block_hash(stored_block, [1, 2, 3, 4])
        assert manager.stats.total_tokens_cached == 4

        # 2. Lazy-restore another block from SSD.
        restored_blocks, num_tokens = manager.get_computed_blocks([10, 11, 12, 13])
        assert num_tokens == 4
        assert len(restored_blocks) == 1
        assert manager.stats.total_tokens_cached == 8

        # 3. Free the first block; live restored block tokens must remain accounted for.
        assert manager.free_block(stored_block.block_id) is True
        assert stored_block.token_count == 0
        assert manager.stats.total_tokens_cached == 4
        assert manager.get_memory_usage()["total_tokens_cached"] == 4
