# SPDX-License-Identifier: Apache-2.0
"""Tests for server_metrics module."""

import json
import threading
from pathlib import Path

import pytest

from omlx.server_metrics import (
    ServerMetrics,
    classify_route_group,
    get_server_metrics,
    reset_server_metrics,
)


class TestServerMetrics:
    """Tests for ServerMetrics class."""

    def test_initial_snapshot(self):
        """Test that initial snapshot has all zero values."""
        metrics = ServerMetrics()
        snapshot = metrics.get_snapshot()

        assert snapshot["total_tokens_served"] == 0
        assert snapshot["total_cached_tokens"] == 0
        assert snapshot["cache_efficiency"] == 0.0
        assert snapshot["total_prompt_tokens"] == 0
        assert snapshot["total_completion_tokens"] == 0
        assert snapshot["total_requests"] == 0
        assert snapshot["avg_prefill_tps"] == 0.0
        assert snapshot["avg_generation_tps"] == 0.0
        assert snapshot["uptime_seconds"] >= 0

    def test_record_request_complete(self):
        """Test recording a single completed request."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=100,
            completion_tokens=50,
            cached_tokens=30,
            prefill_duration=0.5,
            generation_duration=1.0,
        )

        snapshot = metrics.get_snapshot()
        assert snapshot["total_tokens_served"] == 150
        assert snapshot["total_cached_tokens"] == 30
        assert snapshot["total_prompt_tokens"] == 100
        assert snapshot["total_completion_tokens"] == 50
        assert snapshot["total_requests"] == 1

    def test_multiple_requests(self):
        """Test accumulation across multiple requests."""
        metrics = ServerMetrics()

        for _ in range(5):
            metrics.record_request_complete(
                prompt_tokens=100,
                completion_tokens=50,
                cached_tokens=20,
                prefill_duration=0.2,
                generation_duration=0.5,
            )

        snapshot = metrics.get_snapshot()
        assert snapshot["total_tokens_served"] == 750  # (100+50)*5
        assert snapshot["total_cached_tokens"] == 100  # 20*5
        assert snapshot["total_requests"] == 5

    def test_cache_efficiency(self):
        """Test cache efficiency calculation (cached / prompt tokens)."""
        metrics = ServerMetrics()

        # 300 prompt tokens, 100 cached
        metrics.record_request_complete(
            prompt_tokens=200,
            completion_tokens=50,
            cached_tokens=60,
            prefill_duration=0.5,
            generation_duration=1.0,
        )
        metrics.record_request_complete(
            prompt_tokens=100,
            completion_tokens=50,
            cached_tokens=40,
            prefill_duration=0.3,
            generation_duration=0.5,
        )

        snapshot = metrics.get_snapshot()
        # cached_tokens=100, prompt_tokens=300 -> 33.3%
        assert snapshot["cache_efficiency"] == pytest.approx(33.3, abs=0.1)

    def test_cache_efficiency_zero_prompts(self):
        """Test cache efficiency when no prompts have been processed."""
        metrics = ServerMetrics()
        snapshot = metrics.get_snapshot()
        assert snapshot["cache_efficiency"] == 0.0

    def test_average_speed(self):
        """Test average speed calculation."""
        metrics = ServerMetrics()

        metrics.record_request_complete(
            prompt_tokens=1000,
            completion_tokens=100,
            prefill_duration=2.0,  # 500 tok/s
            generation_duration=2.0,  # 50 tok/s
        )
        metrics.record_request_complete(
            prompt_tokens=1000,
            completion_tokens=100,
            prefill_duration=2.0,
            generation_duration=2.0,
        )

        snapshot = metrics.get_snapshot()
        # total_prompt=2000, total_prefill_duration=4.0 -> 500 tok/s
        assert snapshot["avg_prefill_tps"] == pytest.approx(500.0, abs=0.1)
        # total_completion=200, total_gen_duration=4.0 -> 50 tok/s
        assert snapshot["avg_generation_tps"] == pytest.approx(50.0, abs=0.1)

    def test_average_prefill_speed_excludes_cached(self):
        """Test that average prefill speed excludes cached tokens."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=1000,
            completion_tokens=100,
            cached_tokens=400,
            prefill_duration=2.0,
            generation_duration=2.0,
        )

        snapshot = metrics.get_snapshot()
        # actual processed = 1000 - 400 = 600, duration = 2.0 -> 300 tok/s
        assert snapshot["avg_prefill_tps"] == pytest.approx(300.0, abs=0.1)
        # generation speed unchanged: 100 / 2.0 = 50 tok/s
        assert snapshot["avg_generation_tps"] == pytest.approx(50.0, abs=0.1)

    def test_average_speed_zero_duration(self):
        """Test average speed when duration is zero."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=100,
            completion_tokens=50,
            prefill_duration=0.0,
            generation_duration=0.0,
        )
        snapshot = metrics.get_snapshot()
        assert snapshot["avg_prefill_tps"] == 0.0
        assert snapshot["avg_generation_tps"] == 0.0

    def test_thread_safety(self):
        """Test concurrent recording from multiple threads."""
        metrics = ServerMetrics()
        num_threads = 10
        records_per_thread = 100

        def record_batch():
            for _ in range(records_per_thread):
                metrics.record_request_complete(
                    prompt_tokens=10,
                    completion_tokens=5,
                    cached_tokens=3,
                    prefill_duration=0.01,
                    generation_duration=0.01,
                )

        threads = [threading.Thread(target=record_batch) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        snapshot = metrics.get_snapshot()
        total_expected = num_threads * records_per_thread
        assert snapshot["total_requests"] == total_expected
        assert snapshot["total_tokens_served"] == total_expected * 15  # 10+5
        assert snapshot["total_cached_tokens"] == total_expected * 3

    def test_snapshot_fields(self):
        """Test that snapshot returns all expected fields."""
        metrics = ServerMetrics()
        snapshot = metrics.get_snapshot()

        expected_fields = {
            "total_tokens_served",
            "total_cached_tokens",
            "cache_efficiency",
            "total_prompt_tokens",
            "total_completion_tokens",
            "total_requests",
            "avg_prefill_tps",
            "avg_generation_tps",
            "uptime_seconds",
            "reliability",
        }
        assert set(snapshot.keys()) == expected_fields

    def test_default_cached_tokens(self):
        """Test that cached_tokens defaults to 0."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=100,
            completion_tokens=50,
        )
        snapshot = metrics.get_snapshot()
        assert snapshot["total_cached_tokens"] == 0

    def test_per_model_tracking(self):
        """Test that per-model counters track independently."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=100, completion_tokens=50, model_id="model-a"
        )
        metrics.record_request_complete(
            prompt_tokens=200, completion_tokens=80, model_id="model-b"
        )

        # Global should have both
        snapshot_all = metrics.get_snapshot()
        assert snapshot_all["total_prompt_tokens"] == 300
        assert snapshot_all["total_completion_tokens"] == 130

        # Per-model should be isolated
        snapshot_a = metrics.get_snapshot(model_id="model-a")
        assert snapshot_a["total_prompt_tokens"] == 100
        assert snapshot_a["total_completion_tokens"] == 50

        snapshot_b = metrics.get_snapshot(model_id="model-b")
        assert snapshot_b["total_prompt_tokens"] == 200
        assert snapshot_b["total_completion_tokens"] == 80

    def test_per_model_snapshot_calculations(self):
        """Test that per-model snapshot computes derived values correctly."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=1000,
            completion_tokens=100,
            cached_tokens=400,
            prefill_duration=2.0,
            generation_duration=2.0,
            model_id="fast-model",
        )
        metrics.record_request_complete(
            prompt_tokens=500,
            completion_tokens=50,
            cached_tokens=0,
            prefill_duration=1.0,
            generation_duration=1.0,
            model_id="slow-model",
        )

        snapshot = metrics.get_snapshot(model_id="fast-model")
        # (1000 - 400) / 2.0 = 300 tok/s
        assert snapshot["avg_prefill_tps"] == pytest.approx(300.0, abs=0.1)
        assert snapshot["cache_efficiency"] == pytest.approx(40.0, abs=0.1)
        assert snapshot["total_requests"] == 1

    def test_per_model_unknown_returns_zeros(self):
        """Test that unknown model_id returns zero metrics."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=100, completion_tokens=50, model_id="model-a"
        )

        snapshot = metrics.get_snapshot(model_id="nonexistent")
        assert snapshot["total_prompt_tokens"] == 0
        assert snapshot["total_completion_tokens"] == 0
        assert snapshot["total_requests"] == 0

    def test_clear_metrics(self):
        """Test that clear_metrics resets all counters."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=100,
            completion_tokens=50,
            cached_tokens=30,
            prefill_duration=0.5,
            generation_duration=1.0,
            model_id="model-a",
        )

        metrics.clear_metrics()
        snapshot = metrics.get_snapshot()
        assert snapshot["total_prompt_tokens"] == 0
        assert snapshot["total_completion_tokens"] == 0
        assert snapshot["total_cached_tokens"] == 0
        assert snapshot["total_requests"] == 0

        # Per-model should also be cleared
        snapshot_a = metrics.get_snapshot(model_id="model-a")
        # Falls back to global (empty) since per-model was cleared
        assert snapshot_a["total_prompt_tokens"] == 0

    def test_clear_metrics_does_not_affect_alltime(self):
        """Test that clear_metrics only resets session, not all-time."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=100, completion_tokens=50, model_id="model-a"
        )

        metrics.clear_metrics()

        # Session should be zero
        session = metrics.get_snapshot(scope="session")
        assert session["total_prompt_tokens"] == 0

        # All-time should still have the data
        alltime = metrics.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 100
        assert alltime["total_completion_tokens"] == 50


class TestAlltimePersistence:
    """Tests for all-time stats persistence."""

    def test_alltime_snapshot(self):
        """Test that alltime scope returns cumulative data."""
        metrics = ServerMetrics()
        metrics.record_request_complete(prompt_tokens=100, completion_tokens=50)

        alltime = metrics.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 100
        assert alltime["total_completion_tokens"] == 50
        assert alltime["total_requests"] == 1

    def test_alltime_per_model(self):
        """Test alltime per-model tracking."""
        metrics = ServerMetrics()
        metrics.record_request_complete(
            prompt_tokens=100, completion_tokens=50, model_id="model-a"
        )
        metrics.record_request_complete(
            prompt_tokens=200, completion_tokens=80, model_id="model-b"
        )

        alltime_a = metrics.get_snapshot(model_id="model-a", scope="alltime")
        assert alltime_a["total_prompt_tokens"] == 100

        alltime_b = metrics.get_snapshot(model_id="model-b", scope="alltime")
        assert alltime_b["total_prompt_tokens"] == 200

    def test_alltime_persistence_save_load(self, tmp_path):
        """Test save/load round-trip for all-time stats."""
        stats_path = tmp_path / "stats.json"

        # Create and populate metrics
        m1 = ServerMetrics(stats_path=stats_path)
        m1.record_request_complete(
            prompt_tokens=500,
            completion_tokens=100,
            cached_tokens=50,
            prefill_duration=1.0,
            generation_duration=2.0,
            model_id="test-model",
        )
        m1.save_alltime()

        # Verify file exists
        assert stats_path.exists()
        data = json.loads(stats_path.read_text())
        assert data["total_prompt_tokens"] == 500
        assert data["total_completion_tokens"] == 100
        assert data["total_cached_tokens"] == 50
        assert "test-model" in data["per_model"]

        # Load into new instance
        m2 = ServerMetrics(stats_path=stats_path)
        alltime = m2.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 500
        assert alltime["total_completion_tokens"] == 100
        assert alltime["total_cached_tokens"] == 50
        assert alltime["total_requests"] == 1

        # Per-model should also be restored
        alltime_model = m2.get_snapshot(model_id="test-model", scope="alltime")
        assert alltime_model["total_prompt_tokens"] == 500

    def test_alltime_accumulates_across_resets(self, tmp_path):
        """Test that all-time stats accumulate across reset cycles."""
        stats_path = tmp_path / "stats.json"

        # Session 1
        m1 = ServerMetrics(stats_path=stats_path)
        m1.record_request_complete(prompt_tokens=100, completion_tokens=50)
        m1.save_alltime()

        # Session 2
        m2 = ServerMetrics(stats_path=stats_path)
        m2.record_request_complete(prompt_tokens=200, completion_tokens=80)
        m2.save_alltime()

        # Session 3: verify accumulation
        m3 = ServerMetrics(stats_path=stats_path)
        alltime = m3.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 300  # 100 + 200
        assert alltime["total_completion_tokens"] == 130  # 50 + 80
        assert alltime["total_requests"] == 2

        # Session metrics should start fresh
        session = m3.get_snapshot(scope="session")
        assert session["total_prompt_tokens"] == 0
        assert session["total_requests"] == 0

    def test_clear_alltime_metrics(self, tmp_path):
        """Test that clear_alltime_metrics resets and deletes file."""
        stats_path = tmp_path / "stats.json"

        metrics = ServerMetrics(stats_path=stats_path)
        metrics.record_request_complete(prompt_tokens=100, completion_tokens=50)
        metrics.save_alltime()
        assert stats_path.exists()

        metrics.clear_alltime_metrics()

        alltime = metrics.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 0
        assert alltime["total_requests"] == 0
        assert not stats_path.exists()

    def test_corrupted_stats_file(self, tmp_path):
        """Test graceful handling of corrupted stats file."""
        stats_path = tmp_path / "stats.json"
        stats_path.write_text("not valid json {{{")

        # Should not raise, should start with zeros
        metrics = ServerMetrics(stats_path=stats_path)
        alltime = metrics.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 0
        assert alltime["total_requests"] == 0

    def test_missing_stats_file(self, tmp_path):
        """Test that missing stats file starts with zeros."""
        stats_path = tmp_path / "nonexistent" / "stats.json"

        metrics = ServerMetrics(stats_path=stats_path)
        alltime = metrics.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 0

    def test_periodic_save_timing(self, tmp_path):
        """Test that periodic save respects the interval."""
        stats_path = tmp_path / "stats.json"
        metrics = ServerMetrics(stats_path=stats_path)

        # Record request - should not trigger save (interval not elapsed)
        metrics.record_request_complete(prompt_tokens=100, completion_tokens=50)
        assert not stats_path.exists()

        # Force save time to be in the past
        metrics._last_save_time = 0

        # Record again - should now trigger periodic save
        metrics.record_request_complete(prompt_tokens=100, completion_tokens=50)
        assert stats_path.exists()

    def test_reset_server_metrics_saves_alltime(self, tmp_path):
        """Test that reset_server_metrics saves before resetting."""
        stats_path = tmp_path / "stats.json"
        reset_server_metrics(stats_path=stats_path)
        m1 = get_server_metrics()
        m1.record_request_complete(prompt_tokens=100, completion_tokens=50)

        # Reset should save the all-time data
        reset_server_metrics(stats_path=stats_path)
        assert stats_path.exists()

        m2 = get_server_metrics()
        alltime = m2.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 100

    def test_save_uses_atomic_write(self, tmp_path):
        """Test that save writes atomically via tmp file."""
        stats_path = tmp_path / "stats.json"
        metrics = ServerMetrics(stats_path=stats_path)
        metrics.record_request_complete(prompt_tokens=100, completion_tokens=50)
        metrics.save_alltime()

        # Verify no leftover tmp file
        tmp_file = stats_path.with_suffix(".json.tmp")
        assert not tmp_file.exists()
        assert stats_path.exists()


class TestServerMetricsSingleton:
    """Tests for global singleton functions."""

    def test_get_server_metrics_returns_instance(self):
        """Test that get_server_metrics returns a ServerMetrics instance."""
        reset_server_metrics()
        metrics = get_server_metrics()
        assert isinstance(metrics, ServerMetrics)

    def test_get_server_metrics_returns_same_instance(self):
        """Test that get_server_metrics returns the same instance."""
        reset_server_metrics()
        m1 = get_server_metrics()
        m2 = get_server_metrics()
        assert m1 is m2

    def test_reset_server_metrics(self):
        """Test that reset creates a fresh instance."""
        reset_server_metrics()
        m1 = get_server_metrics()
        m1.record_request_complete(prompt_tokens=100, completion_tokens=50)

        reset_server_metrics()
        m2 = get_server_metrics()

        assert m1 is not m2
        snapshot = m2.get_snapshot()
        assert snapshot["total_tokens_served"] == 0


class TestReliabilityMetrics:
    """Tests for bounded session reliability counters in ServerMetrics."""

    def test_classify_route_group(self):
        assert classify_route_group("/v1/chat/completions") == "chat"
        assert classify_route_group("/v1/completions") == "completions"
        assert classify_route_group("/v1/messages") == "messages"
        assert classify_route_group("/v1/messages/count_tokens") == "messages"
        assert classify_route_group("/v1/responses") == "responses"
        assert classify_route_group("/v1/responses/resp_123") == "responses"
        assert classify_route_group("/v1/models") == "other"
        assert classify_route_group("/admin/api/login") == "other"
        assert classify_route_group("/v1/chat_unknown") == "other"

    def test_initial_reliability_snapshot(self):
        metrics = ServerMetrics()
        rel = metrics.get_snapshot()["reliability"]

        assert rel == {
            "http_errors": {
                "total": 0,
                "4xx": 0,
                "5xx": 0,
                "by_route": {
                    "chat": {"4xx": 0, "5xx": 0},
                    "completions": {"4xx": 0, "5xx": 0},
                    "messages": {"4xx": 0, "5xx": 0},
                    "responses": {"4xx": 0, "5xx": 0},
                    "other": {"4xx": 0, "5xx": 0},
                },
            },
            "stream_aborts": {
                "total": 0,
                "client_disconnect": 0,
                "stream_error": 0,
                "prefill_rejected": 0,
                "by_route": {
                    "chat": {
                        "client_disconnect": 0,
                        "stream_error": 0,
                        "prefill_rejected": 0,
                    },
                    "completions": {
                        "client_disconnect": 0,
                        "stream_error": 0,
                        "prefill_rejected": 0,
                    },
                    "messages": {
                        "client_disconnect": 0,
                        "stream_error": 0,
                        "prefill_rejected": 0,
                    },
                    "responses": {
                        "client_disconnect": 0,
                        "stream_error": 0,
                        "prefill_rejected": 0,
                    },
                    "other": {
                        "client_disconnect": 0,
                        "stream_error": 0,
                        "prefill_rejected": 0,
                    },
                },
            },
            "preflight_rejections": {
                "total": 0,
                "hard_limit": 0,
                "admission_paused": 0,
                "other": 0,
            },
            "tool_failures": {
                "total": 0,
                "by_route": {
                    "chat": 0,
                    "completions": 0,
                    "messages": 0,
                    "responses": 0,
                    "other": 0,
                },
            },
        }

    def test_record_http_error_bounds_keys_and_ignores_non_errors(self):
        metrics = ServerMetrics()
        metrics.record_http_error(200, "chat")
        metrics.record_http_error(302, "other")
        metrics.record_http_error(400, "chat")
        metrics.record_http_error(422, "messages")
        metrics.record_http_error(503, "responses")
        metrics.record_http_error(500, "/raw/unbounded/path")

        http_errors = metrics.get_snapshot()["reliability"]["http_errors"]
        assert http_errors["total"] == 4
        assert http_errors["4xx"] == 2
        assert http_errors["5xx"] == 2
        assert http_errors["by_route"]["chat"] == {"4xx": 1, "5xx": 0}
        assert http_errors["by_route"]["messages"] == {"4xx": 1, "5xx": 0}
        assert http_errors["by_route"]["responses"] == {"4xx": 0, "5xx": 1}
        assert http_errors["by_route"]["other"] == {"4xx": 0, "5xx": 1}
        assert "/raw/unbounded/path" not in http_errors["by_route"]

    def test_record_stream_aborts_preflight_and_tool_failures(self):
        metrics = ServerMetrics()
        metrics.record_stream_abort("client_disconnect")
        metrics.record_stream_abort("stream_error", "chat")
        metrics.record_stream_abort("prefill_rejected", "messages")
        metrics.record_stream_abort("unexpected_reason", "/raw/unbounded")

        metrics.record_preflight_rejection("hard_limit")
        metrics.record_preflight_rejection("admission_paused")
        metrics.record_preflight_rejection("mystery_guard")

        metrics.record_tool_failure("chat")
        metrics.record_tool_failure("messages")
        metrics.record_tool_failure("responses")
        metrics.record_tool_failure("/v1/unbounded")

        rel = metrics.get_snapshot()["reliability"]
        assert rel["stream_aborts"] == {
            "total": 4,
            "client_disconnect": 1,
            "stream_error": 2,
            "prefill_rejected": 1,
            "by_route": {
                "chat": {
                    "client_disconnect": 0,
                    "stream_error": 1,
                    "prefill_rejected": 0,
                },
                "completions": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 0,
                },
                "messages": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 1,
                },
                "responses": {
                    "client_disconnect": 0,
                    "stream_error": 0,
                    "prefill_rejected": 0,
                },
                "other": {
                    "client_disconnect": 1,
                    "stream_error": 1,
                    "prefill_rejected": 0,
                },
            },
        }
        assert "/raw/unbounded" not in rel["stream_aborts"]["by_route"]
        assert rel["preflight_rejections"] == {
            "total": 3,
            "hard_limit": 1,
            "admission_paused": 1,
            "other": 1,
        }
        assert rel["tool_failures"] == {
            "total": 4,
            "by_route": {
                "chat": 1,
                "completions": 0,
                "messages": 1,
                "responses": 1,
                "other": 1,
            },
        }

    def test_clear_metrics_resets_reliability_without_affecting_alltime(self):
        metrics = ServerMetrics()
        metrics.record_request_complete(prompt_tokens=100, completion_tokens=50)
        metrics.record_http_error(500, "chat")
        metrics.record_stream_abort("client_disconnect", "messages")
        metrics.record_stream_abort("prefill_rejected", "responses")
        metrics.record_preflight_rejection("hard_limit")
        metrics.record_tool_failure("messages")

        metrics.clear_metrics()

        session = metrics.get_snapshot(scope="session")
        assert session["reliability"]["http_errors"]["total"] == 0
        assert session["reliability"]["stream_aborts"]["total"] == 0
        assert session["reliability"]["stream_aborts"]["client_disconnect"] == 0
        assert session["reliability"]["stream_aborts"]["prefill_rejected"] == 0
        for route_counts in session["reliability"]["stream_aborts"][
            "by_route"
        ].values():
            assert route_counts == {
                "client_disconnect": 0,
                "stream_error": 0,
                "prefill_rejected": 0,
            }
        assert session["reliability"]["preflight_rejections"]["total"] == 0
        assert session["reliability"]["tool_failures"]["total"] == 0

        alltime = metrics.get_snapshot(scope="alltime")
        assert alltime["total_prompt_tokens"] == 100
        assert alltime["total_completion_tokens"] == 50

    def test_reliability_snapshot_is_defensive_copy(self):
        metrics = ServerMetrics()
        metrics.record_http_error(400, "chat")
        metrics.record_stream_abort("client_disconnect", "chat")
        rel = metrics.get_snapshot()["reliability"]
        rel["http_errors"]["by_route"]["chat"]["4xx"] = 999
        rel["stream_aborts"]["client_disconnect"] = 999
        rel["stream_aborts"]["by_route"]["chat"]["client_disconnect"] = 999
        rel["preflight_rejections"]["hard_limit"] = 999
        rel["tool_failures"]["by_route"]["chat"] = 999

        fresh = metrics.get_snapshot()["reliability"]
        assert fresh["http_errors"]["by_route"]["chat"]["4xx"] == 1
        assert fresh["stream_aborts"]["client_disconnect"] == 1
        assert fresh["stream_aborts"]["by_route"]["chat"]["client_disconnect"] == 1
        assert fresh["preflight_rejections"]["hard_limit"] == 0
        assert fresh["tool_failures"]["by_route"]["chat"] == 0

    def test_reliability_thread_safety(self):
        metrics = ServerMetrics()
        num_threads = 8
        per_thread = 50

        def worker():
            for _ in range(per_thread):
                metrics.record_http_error(400, "chat")
                metrics.record_http_error(503, "messages")
                metrics.record_stream_abort("stream_error", "responses")
                metrics.record_stream_abort("client_disconnect")
                metrics.record_preflight_rejection("hard_limit")
                metrics.record_tool_failure("responses")

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        expected = num_threads * per_thread
        rel = metrics.get_snapshot()["reliability"]
        assert rel["http_errors"]["4xx"] == expected
        assert rel["http_errors"]["5xx"] == expected
        assert rel["stream_aborts"]["stream_error"] == expected
        assert rel["stream_aborts"]["client_disconnect"] == expected
        assert rel["stream_aborts"]["by_route"]["responses"]["stream_error"] == expected
        assert (
            rel["stream_aborts"]["by_route"]["other"]["client_disconnect"] == expected
        )
        assert rel["preflight_rejections"]["hard_limit"] == expected
        assert rel["tool_failures"]["by_route"]["responses"] == expected


class TestGenerationMetricsAndResponsesTTFT:
    """Tests for _record_generation_metrics speed denominator and Responses stream TTFT."""

    def test_non_diffusion_tokens_per_sec_uses_gen_duration(self, monkeypatch):
        from types import SimpleNamespace
        from omlx.server import _record_generation_metrics

        reset_server_metrics()
        monkeypatch.setattr("omlx.server.time.perf_counter", lambda: 110.0)
        engine = SimpleNamespace(is_diffusion_model=False)

        total_dur, metric_prefill, metric_gen, ttft, tps = _record_generation_metrics(
            engine,
            prompt_tokens=200,
            completion_tokens=40,
            cached_tokens=0,
            start_time=100.0,
            first_token_time=108.0,
            resolved_model="test-llm",
        )
        assert total_dur == pytest.approx(10.0)
        assert ttft == pytest.approx(8.0)
        assert metric_prefill == pytest.approx(8.0)
        assert metric_gen == pytest.approx(2.0)
        # Must divide by gen_duration (2.0s -> 20 tok/s), NOT total_duration (10.0s -> 4 tok/s).
        assert tps == pytest.approx(20.0)

    def test_diffusion_tokens_per_sec_uses_total_duration(self, monkeypatch):
        from types import SimpleNamespace
        from omlx.server import _record_generation_metrics

        reset_server_metrics()
        monkeypatch.setattr("omlx.server.time.perf_counter", lambda: 110.0)
        engine = SimpleNamespace(is_diffusion_model=True)

        total_dur, _, _, _, tps = _record_generation_metrics(
            engine,
            prompt_tokens=200,
            completion_tokens=40,
            cached_tokens=0,
            start_time=100.0,
            first_token_time=108.0,
            resolved_model="test-diff",
        )
        assert total_dur == pytest.approx(10.0)
        assert tps == pytest.approx(4.0)

    @pytest.mark.asyncio
    async def test_stream_responses_api_records_ttft_on_tool_only_stream(self, monkeypatch):
        from types import SimpleNamespace
        from omlx.api.responses_models import ResponsesRequest
        from omlx.server import stream_responses_api

        reset_server_metrics()
        recorded: list[dict] = []

        def fake_record(*args, **kwargs):
            recorded.append(kwargs)
            return (10.0, 1.5, 8.5, 1.5, 4.0)

        monkeypatch.setattr("omlx.server._record_generation_metrics", fake_record)
        monkeypatch.setattr("omlx.server.time.perf_counter", lambda: 110.0)

        tool_chunk = SimpleNamespace(
            new_text="",
            text="",
            tool_calls=[
                SimpleNamespace(
                    id="call_1",
                    name="get_weather",
                    arguments='{"city":"SF"}',
                )
            ],
            prompt_tokens=50,
            completion_tokens=12,
            cached_tokens=0,
            finish_reason="tool_calls",
            finished=True,
            first_token_at=101.5,
            generated_at=102.0,
        )

        class FakeStreamEngine:
            model_name = "test-model"
            model_type = "llama"
            is_diffusion_model = False
            supports_native_response_format = False
            tokenizer = SimpleNamespace(
                think_start=None,
                think_end=None,
                tool_call_start=None,
                tool_call_end=None,
            )

            async def stream_chat(self, **kwargs):
                yield tool_chunk

        req = ResponsesRequest(model="test-model", input="weather in SF", stream=True)
        events = [
            ev
            async for ev in stream_responses_api(
                FakeStreamEngine(),
                [{"role": "user", "content": "weather in SF"}],
                req,
                "test-model",
                100.0,
            )
        ]
        assert events
        assert len(recorded) == 1
        assert recorded[0]["first_token_time"] == pytest.approx(101.5)


class TestBodyLimitReliabilityMetrics:
    """Regression tests for HTTP 413 telemetry in RequestBodySizeLimitMiddleware."""

    @staticmethod
    def _build_client(max_bytes: int = 32):
        from fastapi import FastAPI, Request
        from fastapi.testclient import TestClient

        from omlx.api.body_limit import RequestBodySizeLimitMiddleware

        test_app = FastAPI()
        test_app.add_middleware(RequestBodySizeLimitMiddleware, max_bytes=max_bytes)

        @test_app.post("/v1/messages")
        @test_app.post("/v1/chat/completions")
        @test_app.post("/v1/responses")
        async def _echo(request: Request):
            await request.body()
            return {"ok": True}

        return TestClient(test_app)

    @pytest.mark.parametrize(
        ("path", "route"),
        [
            ("/v1/messages", "messages"),
            ("/v1/chat/completions", "chat"),
            ("/v1/responses", "responses"),
        ],
    )
    def test_content_length_413_records_http_error(self, path: str, route: str):
        reset_server_metrics()
        client = self._build_client(max_bytes=32)

        resp = client.post(path, content=b"x" * 64)

        assert resp.status_code == 413
        http_errors = get_server_metrics().get_snapshot()["reliability"]["http_errors"]
        assert http_errors["total"] == 1
        assert http_errors["4xx"] == 1
        assert http_errors["5xx"] == 0
        assert http_errors["by_route"][route] == {"4xx": 1, "5xx": 0}

    @pytest.mark.parametrize(
        ("path", "route"),
        [
            ("/v1/messages", "messages"),
            ("/v1/chat/completions", "chat"),
            ("/v1/responses", "responses"),
        ],
    )
    def test_chunked_413_records_http_error(self, path: str, route: str):
        reset_server_metrics()
        client = self._build_client(max_bytes=32)

        def _chunks():
            yield b"a" * 20
            yield b"b" * 20

        resp = client.post(path, content=_chunks())

        assert resp.status_code == 413
        http_errors = get_server_metrics().get_snapshot()["reliability"]["http_errors"]
        assert http_errors["total"] == 1
        assert http_errors["4xx"] == 1
        assert http_errors["5xx"] == 0
        assert http_errors["by_route"][route] == {"4xx": 1, "5xx": 0}


class TestNonstreamToolFailureMetrics:
    """Regression tests for non-streaming tool-call failure telemetry."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["chat", "messages", "responses"])
    async def test_nonstream_tool_call_error_records_tool_failure(
        self, route: str, monkeypatch
    ):
        from types import SimpleNamespace

        import omlx.server as srv

        reset_server_metrics()

        fake_output = SimpleNamespace(
            text='{"name": "broken_tool", "arguments": "{invalid"}',
            tool_calls=None,
            prompt_tokens=10,
            completion_tokens=5,
            cached_tokens=0,
            finish_reason="stop",
            first_token_at=None,
        )

        class _FakeEngine:
            model_name = "test-model"
            is_diffusion_model = False
            tokenizer = SimpleNamespace(
                think_start=None,
                think_end=None,
                tool_call_start=None,
                tool_call_end=None,
            )

            async def chat(self, **kwargs):
                return fake_output

        monkeypatch.setattr(
            srv,
            "_tool_call_failure",
            lambda *args, **kwargs: {
                "error": {
                    "message": "malformed tool call",
                    "type": "server_error",
                    "code": "tool_call_parse_error",
                }
            },
        )

        with pytest.raises(srv._ToolCallGenerationError):
            await srv._run_nonstream_chat_and_extract(
                _FakeEngine(),
                srv._LLMEngineLease(),
                [{"role": "user", "content": "run tool"}],
                {},
                resolved_model="test-model",
                tools=[{"type": "function", "function": {"name": "broken_tool"}}],
                route_group=route,
            )

        tool_failures = get_server_metrics().get_snapshot()["reliability"][
            "tool_failures"
        ]
        assert tool_failures["total"] == 1
        assert tool_failures["by_route"][route] == 1


class TestSpaceKeepaliveReliabilityMetrics:
    """Regression tests for reliability counters under json_keepalive_mode='space'."""

    @staticmethod
    def _make_request(path: str, method: str = "POST", *, disconnected: bool = False):
        from starlette.requests import Request

        scope = {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [],
            "query_string": b"",
            "scheme": "http",
            "server": ("testserver", 80),
        }

        async def _receive():
            return {"type": "http.disconnect" if disconnected else "http.request"}

        class _DisconnectRequest(Request):
            async def is_disconnected(self) -> bool:
                return disconnected

        return _DisconnectRequest(scope, receive=_receive)

    @staticmethod
    def _enable_space_mode(monkeypatch):
        import omlx.server as srv
        from omlx.settings import GlobalSettings

        settings = GlobalSettings()
        settings.server.json_keepalive_mode = "space"
        monkeypatch.setattr(srv._server_state, "global_settings", settings)

    @pytest.mark.asyncio
    async def test_fast_path_prefill_memory_error_records_http_error(self, monkeypatch):
        import omlx.server as srv
        from omlx.scheduler import PrefillMemoryExceededError

        reset_server_metrics()
        self._enable_space_mode(monkeypatch)

        async def _raise_fast():
            raise PrefillMemoryExceededError(
                message="Prefill context too large",
                request_id="req-fast",
                estimated_bytes=200,
                limit_bytes=100,
            )

        resp = await srv._json_response_or_keepalive(
            self._make_request("/v1/chat/completions"), _raise_fast()
        )

        assert resp.status_code == 400
        rel = get_server_metrics().get_snapshot()["reliability"]
        assert rel["http_errors"]["total"] == 1
        assert rel["http_errors"]["4xx"] == 1
        assert rel["http_errors"]["by_route"]["chat"] == {"4xx": 1, "5xx": 0}
        assert rel["stream_aborts"]["total"] == 0

    @pytest.mark.asyncio
    async def test_post_grace_client_disconnect_records_stream_abort(self):
        import asyncio

        import omlx.server as srv

        reset_server_metrics()

        async def _slow():
            await asyncio.sleep(5)
            return '{"ok": true}'

        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                self._make_request("/v1/chat/completions", disconnected=True),
                _slow(),
                disconnect_poll=0.001,
            )
        ]

        assert chunks == [" "]
        rel = get_server_metrics().get_snapshot()["reliability"]
        assert rel["stream_aborts"]["total"] == 1
        assert rel["stream_aborts"]["client_disconnect"] == 1
        assert rel["stream_aborts"]["by_route"]["chat"]["client_disconnect"] == 1
        assert rel["http_errors"]["total"] == 0

    @pytest.mark.asyncio
    async def test_post_grace_prefill_memory_error_records_once(self):
        import omlx.server as srv
        from omlx.scheduler import PrefillMemoryExceededError

        reset_server_metrics()

        async def _fail():
            raise PrefillMemoryExceededError(
                message="Prefill context too large",
                request_id="req-slow",
                estimated_bytes=200,
                limit_bytes=100,
            )

        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                self._make_request("/v1/messages"),
                _fail(),
                disconnect_poll=0.001,
            )
        ]

        assert json.loads("".join(chunks))["error"]["code"] == "prefill_memory_exceeded"
        rel = get_server_metrics().get_snapshot()["reliability"]
        assert rel["http_errors"]["total"] == 1
        assert rel["http_errors"]["4xx"] == 1
        assert rel["http_errors"]["by_route"]["messages"] == {"4xx": 1, "5xx": 0}
        assert rel["stream_aborts"]["total"] == 1
        assert rel["stream_aborts"]["prefill_rejected"] == 1
        assert rel["stream_aborts"]["by_route"]["messages"]["prefill_rejected"] == 1

    @pytest.mark.asyncio
    async def test_post_grace_request_aborted_records_once(self):
        import omlx.server as srv

        reset_server_metrics()

        async def _fail():
            raise srv.RequestAbortedError("model unloaded")

        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                self._make_request("/v1/chat/completions"),
                _fail(),
                disconnect_poll=0.001,
            )
        ]

        assert json.loads("".join(chunks))["error"]["message"]
        rel = get_server_metrics().get_snapshot()["reliability"]
        assert rel["http_errors"]["total"] == 1
        assert rel["http_errors"]["4xx"] == 1
        assert rel["http_errors"]["by_route"]["chat"] == {"4xx": 1, "5xx": 0}
        assert rel["stream_aborts"]["total"] == 1
        assert rel["stream_aborts"]["stream_error"] == 1

    @pytest.mark.asyncio
    async def test_post_grace_http_exception_records_once(self):
        from fastapi import HTTPException

        import omlx.server as srv

        reset_server_metrics()

        async def _fail():
            raise HTTPException(status_code=503, detail="engine busy")

        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                self._make_request("/v1/responses"),
                _fail(),
                disconnect_poll=0.001,
            )
        ]

        assert json.loads("".join(chunks))["error"]["message"] == "engine busy"
        rel = get_server_metrics().get_snapshot()["reliability"]
        assert rel["http_errors"]["total"] == 1
        assert rel["http_errors"]["5xx"] == 1
        assert rel["http_errors"]["by_route"]["responses"] == {"4xx": 0, "5xx": 1}
        assert rel["stream_aborts"]["total"] == 1
        assert rel["stream_aborts"]["stream_error"] == 1

    @pytest.mark.asyncio
    async def test_post_grace_admin_401_preserves_suppression(self):
        from fastapi import HTTPException

        import omlx.server as srv

        reset_server_metrics()

        async def _fail():
            raise HTTPException(status_code=401, detail="session expired")

        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                self._make_request("/admin/api/status"),
                _fail(),
                disconnect_poll=0.001,
            )
        ]

        assert chunks
        rel = get_server_metrics().get_snapshot()["reliability"]
        assert rel["http_errors"]["total"] == 0
        assert rel["stream_aborts"]["total"] == 1
        assert rel["stream_aborts"]["stream_error"] == 1

    @pytest.mark.asyncio
    async def test_post_grace_handled_exception_does_not_double_count(self):
        import omlx.server as srv

        reset_server_metrics()

        async def _fail():
            raise RuntimeError("boom")

        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                self._make_request("/v1/chat/completions"),
                _fail(),
                disconnect_poll=0.001,
            )
        ]

        assert json.loads("".join(chunks))["error"]["type"] == "server_error"
        rel = get_server_metrics().get_snapshot()["reliability"]
        assert rel["http_errors"]["total"] == 1
        assert rel["http_errors"]["5xx"] == 1
        assert rel["http_errors"]["by_route"]["chat"] == {"4xx": 0, "5xx": 1}
        assert rel["stream_aborts"]["total"] == 1
        assert rel["stream_aborts"]["stream_error"] == 1

    @pytest.mark.asyncio
    async def test_post_grace_unmatched_exception_fallback_records_once(
        self, monkeypatch
    ):
        import omlx.server as srv

        reset_server_metrics()
        monkeypatch.setattr(srv.app, "exception_handlers", {})

        async def _fail():
            raise RuntimeError("unhandled fallback boom")

        chunks = [
            chunk
            async for chunk in srv._with_json_keepalive(
                self._make_request("/v1/messages"),
                _fail(),
                disconnect_poll=0.001,
            )
        ]

        assert (
            json.loads("".join(chunks))["error"]["message"] == "unhandled fallback boom"
        )
        rel = get_server_metrics().get_snapshot()["reliability"]
        assert rel["http_errors"]["total"] == 1
        assert rel["http_errors"]["5xx"] == 1
        assert rel["http_errors"]["by_route"]["messages"] == {"4xx": 0, "5xx": 1}
        assert rel["stream_aborts"]["total"] == 1
        assert rel["stream_aborts"]["stream_error"] == 1
