# SPDX-License-Identifier: Apache-2.0
"""Serving cache metrics count restored KV, not stale prefix-index matches."""

from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache

from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig


@pytest.fixture
def cached_scheduler(tmp_path, mock_model, mock_tokenizer, request):
    mock_model.config.num_hidden_layers = 1
    stateful = getattr(request, "param", False)
    if stateful:
        mock_model.make_cache = lambda: [ArraysCache(2)]
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    paged = PagedCacheManager(
        block_size=4, max_blocks=100, initial_blocks=100, model_name="test-model"
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "cache",
        max_size_bytes=1024**2,
        hot_cache_max_bytes=1024**2,
        hot_cache_only=True,
        expected_model_name="test-model",
        expected_num_layers=1,
        expected_block_size=4,
    )
    paged.set_paged_ssd_cache_manager(ssd)
    prefix = BlockAwarePrefixCache(mock_model, paged, ssd)
    scheduler.block_aware_cache = prefix
    scheduler.paged_cache_manager = paged
    scheduler.paged_ssd_cache_manager = ssd
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator.insert.return_value = [42]
    scheduler._ensure_batch_generator = MagicMock()
    scheduler._build_sampler_and_processors = MagicMock(return_value=(None, []))
    scheduler._build_state_machine = MagicMock(return_value=None)
    scheduler._preflight_memory_check = MagicMock(return_value=None)
    scheduler._do_external_prefill = MagicMock(
        return_value=(mock_model.make_cache(), [8])
    )

    tokens = list(range(8))
    keys = mx.arange(8, dtype=mx.float32).reshape(1, 1, 8, 1)
    cache_data = [
        {"state": (keys, keys), "cache_type": "KVCache", "class_name": "KVCache"}
    ]
    if stateful:
        state = (mx.zeros((1, 2)), mx.zeros((1, 2)))
        cache_data = [
            {"state": state, "cache_type": "ArraysCache", "class_name": "ArraysCache"}
        ]
    table = prefix.store_cache(
        "stored",
        tokens,
        cache_data,
        boundary_snapshots={4: cache_data, 8: cache_data} if stateful else None,
    )
    assert table is not None
    prefix.clear_request_entry("stored")
    yield scheduler, table
    ssd.clear_hot_cache()
    scheduler.shutdown()


@pytest.mark.parametrize(
    ("missing_block", "prompt_length", "minimum_prefix", "expected_reused"),
    [
        (None, 9, 0, 8),
        (0, 9, 0, 0),
        (1, 9, 0, 4),
        (None, 8, 0, 7),
        (None, 9, 9, 0),
        (1, 9, 8, 0),
    ],
    ids=[
        "restored",
        "first-block-evicted",
        "partial-restore",
        "exact-hit-kickoff-trim",
        "image-prefix-rejected",
        "partial-below-image-prefix",
    ],
)
def test_serving_stats_count_only_restored_tokens(
    cached_scheduler, missing_block, prompt_length, minimum_prefix, expected_reused
):
    scheduler, table = cached_scheduler
    if missing_block is not None:
        block = scheduler.paged_cache_manager.allocated_blocks[
            table.block_ids[missing_block]
        ]
        scheduler.paged_ssd_cache_manager._hot_cache_remove(block.block_hash)
    scheduler.model.minimum_prefill_prefix = lambda tokens: minimum_prefix
    request = Request(
        request_id="lookup",
        prompt=list(range(prompt_length)),
        sampling_params=SamplingParams(max_tokens=1),
    )
    scheduler.add_request(request)
    scheduled, rejected = scheduler._schedule_waiting()

    assert scheduled == [request]
    assert rejected == []
    assert request.cached_tokens == expected_reused
    counters = scheduler._collect_cache_counters()
    assert counters["prefix_hits"] == int(expected_reused > 0)
    assert counters["prefix_misses"] == int(expected_reused == 0)
    assert counters["prefix_tokens_saved"] == expected_reused
    assert counters["prefix_tokens_matched"] == expected_reused
    assert counters["prefix_tokens_requested"] == prompt_length

    # Re-entering preparation for an already prepared request cannot count twice.
    scheduler._prepare_prefix_cache_for_request(request)
    assert scheduler._collect_cache_counters() == counters


@pytest.mark.parametrize("cached_scheduler", [True], indirect=True)
def test_stateful_exact_hit_fallback_is_counted_as_a_miss(cached_scheduler):
    scheduler, _ = cached_scheduler
    request = Request(
        request_id="stateful", prompt=list(range(8)), sampling_params=SamplingParams()
    )
    scheduler.add_request(request)
    scheduler._schedule_waiting()

    assert request.cached_tokens == 0
    assert request.prompt_cache is None
    counters = scheduler._collect_cache_counters()
    assert counters["prefix_hits"] == 0
    assert counters["prefix_misses"] == 1
    assert counters["prefix_tokens_saved"] == 0
    assert counters["prefix_tokens_matched"] == 0
    assert counters["prefix_tokens_requested"] == 8


def test_cold_lookup_is_counted_as_a_miss(cached_scheduler):
    scheduler, _ = cached_scheduler
    request = Request(
        request_id="cold", prompt=list(range(10, 19)), sampling_params=SamplingParams()
    )
    scheduler.add_request(request)
    scheduler._schedule_waiting()

    counters = scheduler._collect_cache_counters()
    assert counters["prefix_hits"] == 0
    assert counters["prefix_misses"] == 1
    assert counters["prefix_tokens_saved"] == 0
    assert counters["prefix_tokens_requested"] == 9


def test_deferred_admission_records_the_lookup_once(cached_scheduler):
    scheduler, _ = cached_scheduler
    request = Request(
        request_id="deferred", prompt=list(range(9)), sampling_params=SamplingParams()
    )
    scheduler.add_request(request)
    scheduler._specprefill_active_request_id = "other-request"
    scheduled, rejected = scheduler._schedule_waiting()
    assert scheduled == rejected == []
    counters = scheduler._collect_cache_counters()
    assert counters["prefix_hits"] == counters["prefix_misses"] == 0
    assert counters["prefix_tokens_requested"] == 0

    scheduler._specprefill_active_request_id = None
    scheduled, rejected = scheduler._schedule_waiting()
    assert scheduled == [request]
    assert rejected == []
    counters = scheduler._collect_cache_counters()
    assert counters["prefix_hits"] == 1
    assert counters["prefix_tokens_saved"] == 8
    assert counters["prefix_tokens_requested"] == 9


def test_prefill_memory_requeue_does_not_count_another_cache_hit(cached_scheduler):
    scheduler, _ = cached_scheduler
    request = Request(
        request_id="lookup", prompt=list(range(9)), sampling_params=SamplingParams()
    )
    scheduler.add_request(request)
    scheduler._schedule_waiting()
    counters = scheduler._collect_cache_counters()
    assert counters["prefix_hits"] == 1

    request.memory_requeues = 1
    request.requeue_reported_cached_tokens = request.cached_tokens
    scheduler.running.pop(request.request_id)
    scheduler.waiting.append(request)
    scheduler._prefix_cache_prepared.discard(request.request_id)
    scheduler.paged_cache_manager.delete_block_table(request.request_id)
    scheduler._schedule_waiting()

    after_requeue = scheduler._collect_cache_counters()
    assert {k: v for k, v in after_requeue.items() if k.startswith("prefix_")} == {
        k: v for k, v in counters.items() if k.startswith("prefix_")
    }


@pytest.mark.parametrize("fallback", ["validation", "sparse-prefill"])
def test_scheduling_fallback_counts_a_miss(cached_scheduler, fallback):
    scheduler, _ = cached_scheduler
    request = Request(
        request_id="fallback", prompt=list(range(9)), sampling_params=SamplingParams()
    )
    scheduler.add_request(request)
    scheduler._prepare_prefix_cache_for_request(request)
    assert request.cached_tokens == 8
    assert scheduler._collect_cache_counters()["prefix_hits"] == 0
    if fallback == "validation":
        scheduler._validate_cache = MagicMock(return_value=False)
    else:
        scheduler.model.layers = []
        request.specprefill_indices = mx.array([0])
        request.specprefill_system_end = 8
        request._specprefill_system_tokens = 0
    with patch(
        "omlx.specprefill.target.run_specprefill_target_prefill",
        side_effect=RuntimeError("sparse prefill failed mid-append"),
    ):
        scheduled, rejected = scheduler._schedule_waiting()

    assert scheduled == [request]
    assert rejected == []
    assert request.cached_tokens == 0
    assert scheduler._do_external_prefill.call_args.args[1:] == (
        request.prompt_token_ids,
        None,
    )
    counters = scheduler._collect_cache_counters()
    assert counters["prefix_hits"] == 0
    assert counters["prefix_misses"] == 1
    assert counters["prefix_tokens_saved"] == 0
    assert counters["prefix_tokens_matched"] == 0
    assert counters["prefix_tokens_requested"] == 9


class _RecordingDrafter:
    window = 4

    def __init__(self):
        self.prepared = []

    def prepare_request(self, request_id, prompt_tokens, cached):
        self.prepared.append((request_id, list(prompt_tokens), cached))
        return 0

    def bind_uid(self, request_id, uid):
        pass

    def release_request(self, request_id, tokens=None):
        pass


@pytest.mark.parametrize("prompt_length", [8, 9], ids=["exact-hit", "last-token"])
def test_hit_leaving_one_token_restores_drafter_context(
    cached_scheduler, prompt_length
):
    """A hit that leaves one prompt token skips external prefill but still
    asks the drafter for the context of the cached tokens."""
    scheduler, _ = cached_scheduler
    drafter = _RecordingDrafter()
    scheduler.model._omlx_drafter = drafter
    request = Request(
        request_id="hit",
        prompt=list(range(prompt_length)),
        sampling_params=SamplingParams(max_tokens=1),
    )
    scheduler.add_request(request)
    scheduler._schedule_waiting()

    assert request.cached_tokens == prompt_length - 1
    assert drafter.prepared == [("hit", list(range(prompt_length)), prompt_length - 1)]
    scheduler._do_external_prefill.assert_not_called()


def _make_ssd_scheduler(
    tmp_path, mock_model, mock_tokenizer, monkeypatch, *, hot_cache_only: bool
):
    mock_model.config.num_hidden_layers = 1
    scheduler = Scheduler(
        model=mock_model,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    paged = PagedCacheManager(
        block_size=4, max_blocks=100, initial_blocks=100, model_name="test-model"
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / ("hot" if hot_cache_only else "ssd"),
        max_size_bytes=1024**2,
        hot_cache_max_bytes=1024**2,
        hot_cache_only=hot_cache_only,
        expected_model_name="test-model",
        expected_num_layers=1,
        expected_block_size=4,
    )
    paged.set_paged_ssd_cache_manager(ssd)
    prefix = BlockAwarePrefixCache(mock_model, paged, ssd)
    scheduler.block_aware_cache = prefix
    scheduler.paged_cache_manager = paged
    scheduler.paged_ssd_cache_manager = ssd
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator.insert.return_value = [42]
    monkeypatch.setattr(scheduler, "_ensure_batch_generator", MagicMock())
    monkeypatch.setattr(
        scheduler, "_build_sampler_and_processors", MagicMock(return_value=(None, []))
    )
    monkeypatch.setattr(scheduler, "_build_state_machine", MagicMock(return_value=None))
    monkeypatch.setattr(
        scheduler, "_preflight_memory_check", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        scheduler,
        "_do_external_prefill",
        MagicMock(return_value=(mock_model.make_cache(), [8])),
    )
    return scheduler, paged, ssd, prefix


def _store_kv_blocks(
    prefix,
    tokens,
    *,
    extra_keys=None,
    extra_key_token_start=None,
    extra_key_ranges=None,
):
    n = len(tokens)
    keys = mx.arange(n, dtype=mx.float32).reshape(1, 1, n, 1)
    cache_data = [
        {"state": (keys, keys), "cache_type": "KVCache", "class_name": "KVCache"}
    ]
    table = prefix.store_cache(
        "stored",
        tokens,
        cache_data,
        extra_keys=extra_keys,
        extra_key_token_start=extra_key_token_start,
        extra_key_ranges=extra_key_ranges,
    )
    assert table is not None
    prefix.clear_request_entry("stored")
    return table


def test_admission_reuses_prefix_lookup_once_and_records_paged_stats_once(
    tmp_path, mock_model, mock_tokenizer, monkeypatch
):
    scheduler, paged, ssd, prefix = _make_ssd_scheduler(
        tmp_path, mock_model, mock_tokenizer, monkeypatch, hot_cache_only=False
    )
    try:
        tokens = list(range(8))
        _store_kv_blocks(prefix, tokens)
        paged.stats.hits = 0
        paged.stats.misses = 0

        with patch.object(
            paged, "find_shared_prefix", wraps=paged.find_shared_prefix
        ) as spy_find:
            request = Request(
                request_id="single-pass",
                prompt=list(range(9)),
                sampling_params=SamplingParams(max_tokens=1),
            )
            scheduler.add_request(request)
            scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == [request]
        assert rejected == []
        assert request.cached_tokens == 8
        assert spy_find.call_count == 1
        assert paged.stats.hits == 2
        assert paged.stats.misses == 0
        assert "single-pass" not in scheduler._pending_prefix_lookups

        # Cold miss also walks once and records one miss.
        paged.stats.hits = 0
        paged.stats.misses = 0
        with patch.object(
            paged, "find_shared_prefix", wraps=paged.find_shared_prefix
        ) as spy_miss:
            miss_req = Request(
                request_id="single-miss",
                prompt=list(range(100, 109)),
                sampling_params=SamplingParams(max_tokens=1),
            )
            scheduler.add_request(miss_req)
            scheduler._schedule_waiting()

        assert miss_req.cached_tokens == 0
        assert spy_miss.call_count == 1
        assert paged.stats.hits == 0
        assert paged.stats.misses == 1
    finally:
        ssd.clear_hot_cache()
        scheduler.shutdown()


def test_hot_cache_only_bypasses_ssd_prefetch_hashing(
    tmp_path, mock_model, mock_tokenizer, monkeypatch
):
    scheduler, paged, ssd, prefix = _make_ssd_scheduler(
        tmp_path, mock_model, mock_tokenizer, monkeypatch, hot_cache_only=True
    )
    try:
        assert ssd.is_hot_cache_only is True
        _store_kv_blocks(prefix, list(range(8)))
        paged.stats.hits = 0
        paged.stats.misses = 0

        with patch.object(
            paged, "find_shared_prefix", wraps=paged.find_shared_prefix
        ) as spy_find:
            files, lookup = prefix.ssd_prefetch_candidates_with_lookup(list(range(9)))
            assert files == []
            assert lookup is None
            assert spy_find.call_count == 0
            assert paged.stats.hits == 0
            assert paged.stats.misses == 0

            request = Request(
                request_id="hot-only",
                prompt=list(range(9)),
                sampling_params=SamplingParams(max_tokens=1),
            )
            scheduler.add_request(request)
            scheduled, rejected = scheduler._schedule_waiting()

        assert scheduled == [request]
        assert rejected == []
        assert request.cached_tokens == 8
        assert spy_find.call_count == 1
        assert paged.stats.hits == 2
        assert paged.stats.misses == 0
    finally:
        ssd.clear_hot_cache()
        scheduler.shutdown()


def test_vlm_extra_keys_reused_in_single_pass_lookup(
    tmp_path, mock_model, mock_tokenizer, monkeypatch
):
    scheduler, paged, ssd, prefix = _make_ssd_scheduler(
        tmp_path, mock_model, mock_tokenizer, monkeypatch, hot_cache_only=False
    )
    try:
        tokens = list(range(8))
        _store_kv_blocks(
            prefix,
            tokens,
            extra_keys=("img-a",),
            extra_key_token_start=4,
            extra_key_ranges=[(4, ("img-a",))],
        )
        paged.stats.hits = 0
        paged.stats.misses = 0

        with patch.object(
            paged, "find_shared_prefix", wraps=paged.find_shared_prefix
        ) as spy_find:
            matching = Request(
                request_id="vlm-hit",
                prompt=list(range(9)),
                sampling_params=SamplingParams(max_tokens=1),
                vlm_image_hash="img-a",
                vlm_cache_key_start=4,
                vlm_cache_key_ranges=[(4, "img-a")],
            )
            scheduler.add_request(matching)
            scheduler._schedule_waiting()

        assert matching.cached_tokens == 8
        assert spy_find.call_count == 1
        assert paged.stats.hits == 2
        assert paged.stats.misses == 0

        # Mismatched image key only matches block 0 (before extra_key_token_start=4).
        paged.stats.hits = 0
        paged.stats.misses = 0
        with patch.object(
            paged, "find_shared_prefix", wraps=paged.find_shared_prefix
        ) as spy_mismatch:
            different_img = Request(
                request_id="vlm-partial",
                prompt=list(range(9)),
                sampling_params=SamplingParams(max_tokens=1),
                vlm_image_hash="img-b",
                vlm_cache_key_start=4,
                vlm_cache_key_ranges=[(4, "img-b")],
            )
            scheduler.add_request(different_img)
            scheduler._schedule_waiting()

        assert different_img.cached_tokens == 4
        assert spy_mismatch.call_count == 1
        assert paged.stats.hits == 1
        assert paged.stats.misses == 1
    finally:
        ssd.clear_hot_cache()
        scheduler.shutdown()


def test_precomputed_lookup_handles_concurrent_eviction(
    tmp_path, mock_model, mock_tokenizer, monkeypatch
):
    scheduler, paged, ssd, prefix = _make_ssd_scheduler(
        tmp_path, mock_model, mock_tokenizer, monkeypatch, hot_cache_only=False
    )
    try:
        tokens = list(range(8))
        table = _store_kv_blocks(prefix, tokens)
        block0_id, block1_id = table.block_ids

        # Partial eviction: block 1 is reassigned between lookup and fetch_cache.
        _files, lookup = prefix.ssd_prefetch_candidates_with_lookup(list(range(9)))
        assert lookup is not None
        assert lookup.shared_block_ids == [block0_id, block1_id]
        paged.allocated_blocks[block1_id].block_hash = b"reassigned"

        bt, remaining = prefix.fetch_cache(
            "partial-evict",
            list(range(9)),
            record_stats=False,
            precomputed_lookup=lookup,
        )
        assert bt is not None
        assert bt.block_ids == [block0_id]
        assert bt.num_tokens == 4
        assert remaining == list(range(4, 9))
        paged.delete_block_table("partial-evict")

        # Total eviction: all blocks evicted before fetch_cache leaves no hollow table.
        _files2, lookup2 = prefix.ssd_prefetch_candidates_with_lookup(list(range(9)))
        assert lookup2 is not None
        paged.allocated_blocks[block0_id].block_hash = b"reassigned-0"
        bt2, remaining2 = prefix.fetch_cache(
            "total-evict",
            list(range(9)),
            record_stats=False,
            precomputed_lookup=lookup2,
        )
        assert bt2 is None
        assert remaining2 == list(range(9))
        assert "total-evict" not in paged.request_tables
    finally:
        ssd.clear_hot_cache()
        scheduler.shutdown()


def test_pending_prefix_lookups_cleaned_on_requeue_abort_reset_and_shutdown(
    tmp_path, mock_model, mock_tokenizer, monkeypatch
):
    scheduler, paged, ssd, prefix = _make_ssd_scheduler(
        tmp_path, mock_model, mock_tokenizer, monkeypatch, hot_cache_only=False
    )
    try:
        _store_kv_blocks(prefix, list(range(8)))

        # Requeue when batch_generator is None clears pending lookup.
        req_requeue = Request(
            request_id="requeue",
            prompt=list(range(9)),
            sampling_params=SamplingParams(max_tokens=1),
        )
        scheduler.batch_generator = None
        scheduler.add_request(req_requeue)
        scheduled, _ = scheduler._schedule_waiting()
        assert scheduled == []
        assert "requeue" not in scheduler._pending_prefix_lookups

        # Abort bookkeeping clears pending lookup.
        req_abort = Request(
            request_id="abort-me",
            prompt=list(range(9)),
            prompt_token_ids=list(range(9)),
            sampling_params=SamplingParams(max_tokens=1),
        )
        assert scheduler._should_defer_for_ssd_prefetch(req_abort) is False
        assert "abort-me" in scheduler._pending_prefix_lookups
        scheduler._clear_request_admission_bookkeeping("abort-me")
        assert "abort-me" not in scheduler._pending_prefix_lookups

        # reset() clears pending lookups.
        assert scheduler._should_defer_for_ssd_prefetch(req_abort) is False
        assert "abort-me" in scheduler._pending_prefix_lookups
        scheduler.reset()
        assert scheduler._pending_prefix_lookups == {}

        # shutdown() clears pending lookups.
        req_shutdown = Request(
            request_id="shutdown-me",
            prompt=list(range(9)),
            prompt_token_ids=list(range(9)),
            sampling_params=SamplingParams(max_tokens=1),
        )
        assert scheduler._should_defer_for_ssd_prefetch(req_shutdown) is False
        assert "shutdown-me" in scheduler._pending_prefix_lookups
        scheduler.shutdown()
        assert scheduler._pending_prefix_lookups == {}
    finally:
        ssd.clear_hot_cache()
