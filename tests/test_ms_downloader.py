# SPDX-License-Identifier: Apache-2.0
"""Tests for the ModelScope model downloader."""

import asyncio
import json
import logging
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omlx.admin.hf_downloader import (
    DownloadStatus,
    DownloadTask,
    _DownloadActivity,
)
from omlx.admin.ms_downloader import (
    MSDownloader,
    _DownloadAborted,
    _ENRICH_CACHE,
    _enrich_cache_get,
    _enrich_cache_put,
    _enrich_ms_entry,
    _estimate_params_from_config,
    _extract_model_size_from_files,
    _fetch_model_config,
    _fetch_model_detail_size,
    _get_ms_endpoint,
    _parse_ms_model_entry,
)


async def _wait_for(predicate, timeout: float = 5.0) -> None:
    """Wait for a background download action to become observable."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for download state")
        await asyncio.sleep(0.01)


# =============================================================================
# Helper function tests
# =============================================================================


class TestGetMsEndpoint:
    """Test _get_ms_endpoint helper."""

    def test_default_endpoint(self):
        with patch.dict("os.environ", {}, clear=True):
            # When no env var and settings import fails, return default
            endpoint = _get_ms_endpoint()
            assert endpoint == "https://modelscope.cn"

    def test_env_var_override(self):
        with patch.dict(
            "os.environ", {"MODELSCOPE_DOMAIN": "https://custom.modelscope.cn/"}
        ):
            endpoint = _get_ms_endpoint()
            assert endpoint == "https://custom.modelscope.cn"

    def test_env_var_strips_trailing_slash(self):
        with patch.dict(
            "os.environ", {"MODELSCOPE_DOMAIN": "https://example.com///"}
        ):
            endpoint = _get_ms_endpoint()
            # rstrip("/") removes all trailing slashes
            assert endpoint == "https://example.com"


class TestExtractModelSizeFromFiles:
    """Test _extract_model_size_from_files helper."""

    def test_empty_list(self):
        assert _extract_model_size_from_files([]) == 0

    def test_with_size_key(self):
        files = [{"Size": 100}, {"Size": 200}, {"Size": 300}]
        assert _extract_model_size_from_files(files) == 600

    def test_with_lowercase_size_key(self):
        files = [{"size": 500}, {"size": 1000}]
        assert _extract_model_size_from_files(files) == 1500

    def test_with_missing_size(self):
        files = [{"name": "file.bin"}, {"Size": 100}]
        assert _extract_model_size_from_files(files) == 100

    def test_with_non_numeric_size(self):
        files = [{"Size": "not_a_number"}, {"Size": 100}]
        assert _extract_model_size_from_files(files) == 100


class TestParseMsModelEntry:
    """Test _parse_ms_model_entry helper."""

    def test_basic_entry(self):
        entry = {
            "Path": "qwen",
            "Name": "Qwen2.5-7B",
            "Downloads": 5000,
            "Likes": 100,
        }
        result = _parse_ms_model_entry(entry)
        assert result["repo_id"] == "qwen/Qwen2.5-7B"
        assert result["name"] == "Qwen2.5-7B"
        assert result["downloads"] == 5000
        assert result["likes"] == 100
        assert result["size"] == 0
        assert result["trending_score"] == 0

    def test_entry_with_stars(self):
        entry = {"Path": "o", "Name": "m", "Stars": 42}
        result = _parse_ms_model_entry(entry)
        assert result["likes"] == 42

    def test_entry_with_missing_fields(self):
        result = _parse_ms_model_entry({})
        assert result["repo_id"] == ""
        assert result["name"] == ""
        assert result["downloads"] == 0
        assert result["likes"] == 0

    def test_name_fallback_from_path(self):
        entry = {"Path": "owner/my-model"}
        result = _parse_ms_model_entry(entry)
        assert result["name"] == "my-model"

    @pytest.mark.parametrize(
        "entry,expected_repo_id",
        [
            (
                {"Owner": "mlx-community", "Name": "Qwen3.8-27B-4bit"},
                "mlx-community/Qwen3.8-27B-4bit",
            ),
            (
                {"Path": "qwen", "Owner": "other", "Name": "Qwen2.5-7B"},
                "qwen/Qwen2.5-7B",
            ),
        ],
    )
    def test_repo_id_from_path_or_owner_key(self, entry, expected_repo_id):
        result = _parse_ms_model_entry(entry)
        assert result["repo_id"] == expected_repo_id


# =============================================================================
# MSDownloader Tests
# =============================================================================


class TestMSDownloader:
    """Test MSDownloader class."""

    @pytest.fixture
    def model_dir(self, tmp_path):
        return tmp_path / "models"

    @pytest.fixture
    def downloader(self, model_dir):
        model_dir.mkdir(parents=True, exist_ok=True)
        return MSDownloader(model_dir=str(model_dir))

    # --- Start Download ---

    @pytest.mark.asyncio
    async def test_start_download_creates_task(self, downloader):
        with patch(
            "omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True
        ), patch(
            "omlx.admin.ms_downloader._get_ms_api"
        ) as mock_get_api, patch(
            "omlx.admin.ms_downloader.ms_snapshot_download"
        ):
            mock_api = MagicMock()
            mock_api.get_model_files.return_value = []
            mock_get_api.return_value = mock_api

            task = await downloader.start_download("owner/model")

            assert task.repo_id == "owner/model"
            assert task.status in (
                DownloadStatus.PENDING,
                DownloadStatus.DOWNLOADING,
            )
            assert task.task_id in [t["task_id"] for t in downloader.get_tasks()]

            await downloader.shutdown()

    @pytest.mark.asyncio
    async def test_start_download_invalid_model_id_no_slash(self, downloader):
        with patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True):
            with pytest.raises(ValueError, match="Invalid model ID"):
                await downloader.start_download("no-slash")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_id", ["a/b/c", "../..", "a/..", "/etc"])
    async def test_start_download_invalid_model_id_parts(self, downloader, model_id):
        with patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True):
            with pytest.raises(ValueError, match="Invalid model ID"):
                await downloader.start_download(model_id)

    @pytest.mark.asyncio
    async def test_start_download_strips_whitespace(self, downloader):
        with patch(
            "omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True
        ), patch(
            "omlx.admin.ms_downloader._get_ms_api"
        ) as mock_get_api, patch(
            "omlx.admin.ms_downloader.ms_snapshot_download"
        ):
            mock_api = MagicMock()
            mock_api.get_model_files.return_value = []
            mock_get_api.return_value = mock_api

            task = await downloader.start_download("  owner/model  ")
            assert task.repo_id == "owner/model"

            await downloader.shutdown()

    @pytest.mark.asyncio
    async def test_start_download_sdk_not_available(self, downloader):
        with patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", False):
            with pytest.raises(RuntimeError, match="ModelScope SDK not installed"):
                await downloader.start_download("owner/model")

    @pytest.mark.asyncio
    async def test_start_download_duplicate(self, downloader):
        with patch(
            "omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True
        ), patch(
            "omlx.admin.ms_downloader._get_ms_api"
        ) as mock_get_api, patch(
            "omlx.admin.ms_downloader.ms_snapshot_download",
            side_effect=lambda **kwargs: asyncio.sleep(10),
        ):
            mock_api = MagicMock()
            mock_api.get_model_files.return_value = []
            mock_get_api.return_value = mock_api

            await downloader.start_download("owner/model")

            with pytest.raises(ValueError, match="already in progress"):
                await downloader.start_download("owner/model")

            await downloader.shutdown()

    @pytest.mark.asyncio
    async def test_download_uses_owner_model_layout(self, model_dir):
        """ms_snapshot_download must receive local_dir under the org subfolder."""
        model_dir.mkdir(parents=True, exist_ok=True)
        downloader = MSDownloader(model_dir=str(model_dir))

        with patch(
            "omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True
        ), patch(
            "omlx.admin.ms_downloader._get_ms_api"
        ) as mock_get_api, patch(
            "omlx.admin.ms_downloader.ms_snapshot_download"
        ) as mock_download:
            mock_api = MagicMock()
            mock_api.get_model_files.return_value = []
            mock_get_api.return_value = mock_api

            await downloader.start_download("qwen/Qwen2.5-7B-Instruct-MLX")
            await _wait_for(lambda: mock_download.called)

            assert mock_download.called
            call_kwargs = mock_download.call_args[1]
            assert call_kwargs["local_dir"] == str(
                model_dir / "qwen" / "Qwen2.5-7B-Instruct-MLX"
            )

            await downloader.shutdown()

    # --- Cancel Download ---

    @pytest.mark.asyncio
    async def test_cancel_download(self, downloader):
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def download(**kwargs):
            started.set()
            try:
                if not release.wait(timeout=5.0):
                    raise TimeoutError("Download was not released")
            finally:
                finished.set()

        with (
            patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True),
            patch("omlx.admin.ms_downloader._get_ms_api") as mock_get_api,
            patch(
                "omlx.admin.ms_downloader.ms_snapshot_download",
                side_effect=download,
            ),
        ):
            mock_api = MagicMock()
            mock_api.get_model_files.return_value = []
            mock_get_api.return_value = mock_api

            try:
                task = await downloader.start_download("owner/model")
                await _wait_for(started.is_set)
                result = await downloader.cancel_download(task.task_id)
                assert result is True
                assert task.status == DownloadStatus.CANCELLED
            finally:
                release.set()
                await downloader.shutdown()
                if started.is_set():
                    await _wait_for(finished.is_set)

    @pytest.mark.asyncio
    async def test_cancel_stops_writer_before_retry_starts(self, downloader):
        started = threading.Event()
        release = threading.Event()
        events = []

        def download(**kwargs):
            (callback,) = kwargs["progress_callbacks"]
            if events:
                events.append("retry")
                return kwargs["local_dir"]
            progress = callback("model.safetensors", 3)
            started.set()
            try:
                for _ in range(3):
                    release.wait(5)
                    try:
                        progress.update(1)
                    except Exception:  # The SDK retries on any Exception.
                        continue
            except _DownloadAborted:
                events.append("aborted")
                raise
            events.append("finished")

        with (
            patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True),
            patch("omlx.admin.ms_downloader._get_ms_api", return_value=None),
            patch(
                "omlx.admin.ms_downloader.ms_snapshot_download",
                side_effect=download,
            ),
        ):
            try:
                first = await downloader.start_download("owner/model")
                worker = downloader._active_tasks[first.task_id]
                await _wait_for(started.is_set)
                assert await downloader.cancel_download(first.task_id)
                retry = await downloader.retry_download(first.task_id)
                worker.cancel()  # Shutdown cancels again.
                await asyncio.sleep(0.05)
                assert downloader._active_tasks[first.task_id] is worker
                assert retry.status == DownloadStatus.PENDING

                release.set()
                await _wait_for(lambda: retry.status == DownloadStatus.COMPLETED)
                assert events == ["aborted", "retry"]
                assert worker.done()
            finally:
                release.set()
                await downloader.shutdown()

    @pytest.mark.asyncio
    async def test_cancel_nonexistent_task(self, downloader):
        result = await downloader.cancel_download("nonexistent")
        assert result is False

    @pytest.mark.asyncio
    async def test_cancel_completed_task(self, downloader):
        task = DownloadTask(
            task_id="t1",
            repo_id="o/m",
            status=DownloadStatus.COMPLETED,
        )
        downloader._tasks["t1"] = task
        result = await downloader.cancel_download("t1")
        assert result is False

    # --- Remove Task ---

    def test_remove_completed_task(self, downloader):
        task = DownloadTask(
            task_id="t1",
            repo_id="o/m",
            status=DownloadStatus.COMPLETED,
        )
        downloader._tasks["t1"] = task
        assert downloader.remove_task("t1") is True
        assert "t1" not in downloader._tasks

    def test_remove_failed_task(self, downloader):
        task = DownloadTask(
            task_id="t1",
            repo_id="o/m",
            status=DownloadStatus.FAILED,
        )
        downloader._tasks["t1"] = task
        assert downloader.remove_task("t1") is True

    def test_remove_active_task_fails(self, downloader):
        task = DownloadTask(
            task_id="t1",
            repo_id="o/m",
            status=DownloadStatus.DOWNLOADING,
        )
        downloader._tasks["t1"] = task
        assert downloader.remove_task("t1") is False
        assert "t1" in downloader._tasks

    def test_remove_nonexistent_task(self, downloader):
        assert downloader.remove_task("nonexistent") is False

    # --- Retry Download ---

    @pytest.mark.asyncio
    async def test_retry_failed_download(self, downloader):
        with patch(
            "omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True
        ), patch(
            "omlx.admin.ms_downloader._get_ms_api"
        ) as mock_get_api, patch(
            "omlx.admin.ms_downloader.ms_snapshot_download"
        ):
            mock_api = MagicMock()
            mock_api.get_model_files.return_value = []
            mock_get_api.return_value = mock_api

            # Setup failed task
            old_task = DownloadTask(
                task_id="t-old",
                repo_id="owner/model",
                status=DownloadStatus.FAILED,
                retry_count=1,
            )
            downloader._tasks["t-old"] = old_task

            new_task = await downloader.retry_download("t-old")
            assert new_task.repo_id == "owner/model"
            assert new_task.retry_count == 2
            assert "t-old" not in downloader._tasks

            await downloader.shutdown()

    @pytest.mark.asyncio
    async def test_retry_nonexistent_task(self, downloader):
        with pytest.raises(ValueError, match="Task not found"):
            await downloader.retry_download("nonexistent")

    @pytest.mark.asyncio
    async def test_retry_active_task_fails(self, downloader):
        task = DownloadTask(
            task_id="t1",
            repo_id="o/m",
            status=DownloadStatus.DOWNLOADING,
        )
        downloader._tasks["t1"] = task
        with pytest.raises(ValueError, match="not retryable"):
            await downloader.retry_download("t1")

    # --- Get Tasks ---

    def test_get_tasks_empty(self, downloader):
        assert downloader.get_tasks() == []

    def test_get_tasks_ordered_by_creation(self, downloader):
        task1 = DownloadTask(task_id="t1", repo_id="o/m1", created_at=100.0)
        task2 = DownloadTask(task_id="t2", repo_id="o/m2", created_at=50.0)
        task3 = DownloadTask(task_id="t3", repo_id="o/m3", created_at=150.0)
        downloader._tasks = {"t1": task1, "t2": task2, "t3": task3}

        tasks = downloader.get_tasks()
        assert [t["task_id"] for t in tasks] == ["t2", "t1", "t3"]

    # --- Model Dir ---

    def test_model_dir_property(self, downloader, model_dir):
        assert downloader.model_dir == model_dir

    def test_update_model_dir(self, downloader, tmp_path):
        new_dir = tmp_path / "new_models"
        downloader.update_model_dir(str(new_dir))
        assert downloader.model_dir == new_dir

    # --- Shutdown ---

    @pytest.mark.asyncio
    async def test_shutdown(self, downloader):
        await downloader.shutdown()
        assert len(downloader._active_tasks) == 0
        assert len(downloader._progress_tasks) == 0

    # --- Static Helper Methods ---

    def test_get_dir_size_empty(self, tmp_path):
        assert MSDownloader._get_dir_size(tmp_path) == 0

    def test_get_dir_size_with_files(self, tmp_path):
        (tmp_path / "a.bin").write_bytes(b"x" * 100)
        (tmp_path / "b.bin").write_bytes(b"y" * 200)
        assert MSDownloader._get_dir_size(tmp_path) == 300

    def test_get_dir_size_nonexistent(self, tmp_path):
        assert MSDownloader._get_dir_size(tmp_path / "nonexistent") == 0

    def test_get_download_activity_reports_all_signals_in_one_walk(
        self, tmp_path
    ):
        (tmp_path / "a.bin").write_bytes(b"x" * 300)
        activity = MSDownloader._get_download_activity(tmp_path)
        assert activity.logical_size == 300
        assert activity.latest_mtime_ns > 0
        # The per-file map feeds the speed meter's continuity tracking.
        assert activity.files[str(tmp_path / "a.bin")] >= 300

    def test_get_download_activity_nonexistent(self, tmp_path):
        empty = MSDownloader._get_download_activity(tmp_path / "nope")
        assert (empty.logical_size, empty.latest_mtime_ns, empty.files) == (
            0,
            0,
            {},
        )

    @pytest.mark.asyncio
    async def test_poll_reports_speed_then_zeroes_it(self, downloader, monkeypatch):
        """ModelScope tasks publish a live rate while transferring only."""
        import omlx.admin.ms_downloader as ms_module

        monkeypatch.setattr(ms_module, "_PROGRESS_POLL_INTERVAL", 0.01)
        monkeypatch.setattr(ms_module, "_ETA_WARMUP", 0)
        target = downloader.model_dir / "owner" / "model"
        target.mkdir(parents=True, exist_ok=True)
        task = DownloadTask(
            task_id="t-speed",
            repo_id="owner/model",
            status=DownloadStatus.DOWNLOADING,
        )
        downloader._tasks[task.task_id] = task

        state = {"allocated": 0}

        def growing_scan(_path):
            state["allocated"] += 150_000
            return _DownloadActivity(
                file_count=1,
                logical_size=state["allocated"],
                allocated_size=state["allocated"],
                latest_mtime_ns=int(time.time() * 1e9),
                files={"payload": state["allocated"]},
            )

        with patch.object(
            downloader,
            "_get_download_activity",
            side_effect=growing_scan,
        ):
            poll = asyncio.create_task(
                downloader._poll_progress(task.task_id, target)
            )
            # The ETA rate needs several polls; a fixed sleep can miss them.
            for _ in range(500):
                if task.eta_speed_bps > 0:
                    break
                await asyncio.sleep(0.01)
            observed_speed = task.speed_bps
            observed_eta_speed = task.eta_speed_bps
            task.status = DownloadStatus.COMPLETED
            await poll

        assert observed_speed > 0, "a live download must report a rate"
        assert observed_eta_speed > 0, "the ETA rate must follow the transfer"
        assert task.speed_bps == 0.0
        assert task.eta_speed_bps == 0.0


# =============================================================================
# MSDownloader Static API Methods Tests
# =============================================================================


class TestMSDownloaderStaticMethods:
    """Test MSDownloader static methods for API interaction."""

    @pytest.mark.asyncio
    async def test_search_models(self):
        """Test search_models using SDK list_models."""
        mock_api = MagicMock()
        mock_api.list_models.return_value = {
            "Models": [
                {
                    "Path": "mlx-community",
                    "Name": "Qwen2.5-7B-MLX",
                    "Downloads": 1000,
                    "Likes": 50,
                },
                {
                    "Path": "mlx-community",
                    "Name": "Qwen2.5-14B-MLX",
                    "Downloads": 500,
                    "Likes": 30,
                },
            ],
        }

        with patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=mock_api,
        ):
            result = await MSDownloader.search_models("qwen")
            assert len(result["models"]) == 2
            assert result["total"] == 2
            assert result["models"][0]["repo_id"] == "mlx-community/Qwen2.5-7B-MLX"

    @pytest.mark.asyncio
    async def test_search_models_empty(self):
        """Test search with no matching results."""
        mock_api = MagicMock()
        mock_api.list_models.return_value = {
            "Models": [
                {"Path": "mlx-community", "Name": "other-model", "Downloads": 100},
            ],
        }

        with patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=mock_api,
        ):
            result = await MSDownloader.search_models("nonexistent")
            assert result["models"] == []
            assert result["total"] == 0

    @pytest.mark.asyncio
    async def test_search_models_api_error(self):
        """Test search handles SDK errors gracefully."""
        with patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=None,
        ):
            result = await MSDownloader.search_models("test")
            assert result["models"] == []
            assert result["total"] == 0

    @pytest.mark.asyncio
    async def test_get_recommended_models(self):
        mock_api = MagicMock()
        mock_api.list_models.return_value = {
            "Models": [
                {
                    "Path": "qwen",
                    "Name": "model",
                    "Downloads": 1000,
                    "Likes": 50,
                },
            ],
        }

        # Enrichment helpers are patched to no-ops so this test stays
        # offline. Dedicated enrichment behavior is covered in
        # TestRecommendedEnrichment below.
        with patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=mock_api,
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_config",
            new=AsyncMock(return_value=None),
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_detail_size",
            new=AsyncMock(return_value=0),
        ):
            _ENRICH_CACHE.clear()
            result = await MSDownloader.get_recommended_models(
                max_memory_bytes=32 * 1024**3,
            )
            assert "trending" in result
            assert "popular" in result
            # Verify the model is returned
            assert len(result["trending"]) == 1
            assert result["trending"][0]["repo_id"] == "qwen/model"

    @pytest.mark.asyncio
    async def test_get_recommended_models_filters_low_downloads(self):
        mock_api = MagicMock()
        mock_api.list_models.return_value = {
            "Models": [
                {"Path": "o", "Name": "low", "Downloads": 10, "Likes": 1},
                {"Path": "o", "Name": "high", "Downloads": 1000, "Likes": 50},
            ],
        }

        with patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=mock_api,
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_config",
            new=AsyncMock(return_value=None),
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_detail_size",
            new=AsyncMock(return_value=0),
        ):
            _ENRICH_CACHE.clear()
            result = await MSDownloader.get_recommended_models(
                max_memory_bytes=32 * 1024**3,
            )
            # Only the model with downloads >= _MIN_DOWNLOADS (50) should be included
            for category in ["trending", "popular"]:
                for m in result[category]:
                    assert m["downloads"] >= 50
            # Verify only the high-download model is returned
            assert len(result["trending"]) == 1
            assert result["trending"][0]["repo_id"] == "o/high"

    @pytest.mark.asyncio
    async def test_get_model_info(self):
        mock_api = MagicMock()
        mock_api.get_model.return_value = {
            "Name": "test-model",
            "Downloads": 5000,
            "Likes": 200,
            "Tags": ["mlx", "text-generation"],
            "Task": "text-generation",
            "Description": "A test model",
        }
        mock_api.get_model_files.return_value = [
            {"Name": "model.safetensors", "Size": 1000000},
            {"Name": "config.json", "Size": 500},
        ]

        mock_readme_response = MagicMock()
        mock_readme_response.status_code = 200
        mock_readme_response.text = "# Test Model\nThis is a test."

        with patch(
            "omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True
        ), patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=mock_api,
        ), patch(
            "omlx.admin.ms_downloader.requests.get",
            return_value=mock_readme_response,
        ):
            result = await MSDownloader.get_model_info("owner/test-model")
            assert result["repo_id"] == "owner/test-model"
            assert result["name"] == "test-model"
            assert result["downloads"] == 5000
            assert result["likes"] == 200
            assert result["size"] == 1000500
            assert len(result["files"]) == 2
            assert result["model_card"] == "# Test Model\nThis is a test."
            assert "mlx" in result["tags"]

    @pytest.mark.asyncio
    async def test_get_model_info_sdk_not_available(self):
        with patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True), patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=None,
        ):
            with pytest.raises(RuntimeError, match="SDK not available"):
                await MSDownloader.get_model_info("owner/model")

    @pytest.mark.asyncio
    async def test_get_model_info_strips_yaml_front_matter(self):
        mock_api = MagicMock()
        mock_api.get_model.return_value = {"Name": "m"}
        mock_api.get_model_files.return_value = []

        mock_readme_response = MagicMock()
        mock_readme_response.status_code = 200
        mock_readme_response.text = "---\ntitle: Test\n---\n# Model Card"

        with patch(
            "omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True
        ), patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=mock_api,
        ), patch(
            "omlx.admin.ms_downloader.requests.get",
            return_value=mock_readme_response,
        ):
            result = await MSDownloader.get_model_info("owner/model")
            assert result["model_card"] == "# Model Card"

    @pytest.mark.asyncio
    async def test_get_model_info_tags_as_string(self):
        mock_api = MagicMock()
        mock_api.get_model.return_value = {"Name": "m", "Tags": "mlx,nlp,text"}
        mock_api.get_model_files.return_value = []

        mock_readme_response = MagicMock()
        mock_readme_response.status_code = 404
        mock_readme_response.text = ""

        with patch(
            "omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True
        ), patch(
            "omlx.admin.ms_downloader._get_ms_api",
            return_value=mock_api,
        ), patch(
            "omlx.admin.ms_downloader.requests.get",
            return_value=mock_readme_response,
        ):
            result = await MSDownloader.get_model_info("owner/model")
            assert result["tags"] == ["mlx", "nlp", "text"]


# =============================================================================
# Recommended-models enrichment (size + params)
# =============================================================================


class TestEstimateParamsFromConfig:
    """Pure-function tests for the config.json → param count estimator."""

    def test_returns_zero_on_none_or_empty(self):
        assert _estimate_params_from_config(None) == 0
        assert _estimate_params_from_config({}) == 0

    def test_returns_zero_when_required_field_missing(self):
        # missing num_hidden_layers
        assert _estimate_params_from_config({
            "vocab_size": 128, "hidden_size": 64,
        }) == 0

    def test_llama3_2_1b_ballpark(self):
        # Public Llama-3.2-1B config snapshot.
        config = {
            "vocab_size": 128256,
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "intermediate_size": 8192,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "tie_word_embeddings": True,
        }
        params = _estimate_params_from_config(config)
        # Real model is ~1.236B; estimate should be within ±10%.
        assert 1.1e9 < params < 1.4e9

    def test_qwen2_5_7b_ballpark(self):
        config = {
            "vocab_size": 152064,
            "hidden_size": 3584,
            "num_hidden_layers": 28,
            "intermediate_size": 18944,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "tie_word_embeddings": False,
        }
        params = _estimate_params_from_config(config)
        # Real model is ~7.6B.
        assert 6.5e9 < params < 8.5e9

    def test_moe_multiplier_applied(self):
        # MoE doubles → roughly doubles FFN params, which dominate.
        base = {
            "vocab_size": 100000,
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
        }
        dense = _estimate_params_from_config(base)
        moe = _estimate_params_from_config({**base, "num_local_experts": 8})
        assert moe > dense * 4  # 8 experts ≈ 8x FFN params

    def test_untied_lm_head_adds_embedding_params(self):
        base = {
            "vocab_size": 100000,
            "hidden_size": 1024,
            "num_hidden_layers": 1,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "tie_word_embeddings": True,
        }
        tied = _estimate_params_from_config(base)
        untied = _estimate_params_from_config({**base, "tie_word_embeddings": False})
        # The delta is exactly vocab_size * hidden_size.
        assert untied - tied == 100000 * 1024

    def test_bad_field_types_dont_crash(self):
        # Defensive: ModelScope occasionally returns strings.
        config = {
            "vocab_size": "128256",
            "hidden_size": "2048",
            "num_hidden_layers": "16",
        }
        # Should not raise; either parses or returns 0.
        result = _estimate_params_from_config(config)
        assert isinstance(result, int)

    def test_truly_invalid_field_returns_zero(self):
        config = {
            "vocab_size": "not-a-number",
            "hidden_size": 2048,
            "num_hidden_layers": 16,
        }
        assert _estimate_params_from_config(config) == 0


class TestEnrichCache:
    """In-process LRU + TTL behavior."""

    def setup_method(self):
        _ENRICH_CACHE.clear()

    def test_miss_returns_none(self):
        assert _enrich_cache_get("unknown/model") is None

    def test_put_then_get(self):
        _enrich_cache_put("a/b", {"size": 100, "params": 1000})
        assert _enrich_cache_get("a/b") == {"size": 100, "params": 1000}

    def test_ttl_expiry(self):
        _enrich_cache_put("a/b", {"size": 100, "params": 1000})
        # Backdate the timestamp past TTL.
        from omlx.admin.ms_downloader import _ENRICH_CACHE_TTL
        ts, data = _ENRICH_CACHE["a/b"]
        _ENRICH_CACHE["a/b"] = (ts - _ENRICH_CACHE_TTL - 1, data)
        assert _enrich_cache_get("a/b") is None
        # Stale entry should be evicted on read.
        assert "a/b" not in _ENRICH_CACHE


class TestFetchModelConfig:
    """Network helpers for config.json + model detail."""

    @pytest.mark.asyncio
    async def test_returns_parsed_config_on_200(self):
        resp = MagicMock()
        resp.status_code = 200
        resp.text = '{"vocab_size": 128256, "hidden_size": 2048}'
        with patch("omlx.admin.ms_downloader.requests.get", return_value=resp):
            result = await _fetch_model_config("owner/m")
        assert result == {"vocab_size": 128256, "hidden_size": 2048}

    @pytest.mark.asyncio
    async def test_returns_none_on_non_200(self):
        resp = MagicMock()
        resp.status_code = 404
        resp.text = "not found"
        with patch("omlx.admin.ms_downloader.requests.get", return_value=resp):
            assert await _fetch_model_config("owner/m") is None

    @pytest.mark.asyncio
    async def test_returns_none_on_invalid_json(self):
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "not json"
        with patch("omlx.admin.ms_downloader.requests.get", return_value=resp):
            assert await _fetch_model_config("owner/m") is None

    @pytest.mark.asyncio
    async def test_returns_none_on_network_error(self):
        with patch(
            "omlx.admin.ms_downloader.requests.get",
            side_effect=Exception("connection refused"),
        ):
            assert await _fetch_model_config("owner/m") is None

    @pytest.mark.asyncio
    async def test_returns_none_for_empty_model_id(self):
        assert await _fetch_model_config("") is None

    @pytest.mark.asyncio
    async def test_url_includes_filepath_query(self):
        captured = {}
        def fake_get(url, **kwargs):
            captured["url"] = url
            r = MagicMock()
            r.status_code = 200
            r.text = "{}"
            return r
        with patch("omlx.admin.ms_downloader.requests.get", side_effect=fake_get):
            await _fetch_model_config("owner/m")
        assert "/api/v1/models/owner/m/repo" in captured["url"]
        assert "FilePath=config.json" in captured["url"]


class TestFetchModelDetailSize:
    @pytest.mark.asyncio
    async def test_ignores_safetensor_element_count(self):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "Data": {
                "ModelInfos": {"safetensor": {"model_size": 4665462000}},
                "StorageSize": 16081491610,
            }
        }
        with patch("omlx.admin.ms_downloader.requests.get", return_value=resp):
            assert await _fetch_model_detail_size("owner/m") == 16081491610

    @pytest.mark.asyncio
    async def test_falls_back_to_storage_size(self):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "Data": {"StorageSize": 712593982}
        }
        with patch("omlx.admin.ms_downloader.requests.get", return_value=resp):
            assert await _fetch_model_detail_size("owner/m") == 712593982

    @pytest.mark.asyncio
    async def test_returns_zero_on_missing_data(self):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {}
        with patch("omlx.admin.ms_downloader.requests.get", return_value=resp):
            assert await _fetch_model_detail_size("owner/m") == 0

    @pytest.mark.asyncio
    async def test_returns_zero_on_non_200(self):
        resp = MagicMock()
        resp.status_code = 500
        with patch("omlx.admin.ms_downloader.requests.get", return_value=resp):
            assert await _fetch_model_detail_size("owner/m") == 0


class TestEnrichMsEntry:
    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        _ENRICH_CACHE.clear()
        yield
        _ENRICH_CACHE.clear()

    @pytest.mark.asyncio
    async def test_fills_params_and_keeps_existing_size(self):
        entry = {
            "repo_id": "owner/m",
            "size": 500_000_000,
            "size_formatted": "476.8 MB",
            "params": None,
            "params_formatted": None,
        }
        config = {
            "vocab_size": 128256, "hidden_size": 2048,
            "num_hidden_layers": 16, "intermediate_size": 8192,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 64,
        }
        sem = asyncio.Semaphore(1)
        with patch(
            "omlx.admin.ms_downloader._fetch_model_config",
            new=AsyncMock(return_value=config),
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_detail_size",
            new=AsyncMock(return_value=0),
        ):
            result = await _enrich_ms_entry(entry, sem)
        assert result["size"] == 500_000_000  # preserved
        assert result["params"] > 0
        assert "B" in result["params_formatted"] or "M" in result["params_formatted"]

    @pytest.mark.asyncio
    async def test_fills_size_when_missing(self):
        entry = {
            "repo_id": "owner/m",
            "size": 0,
            "size_formatted": "",
            "params": None,
            "params_formatted": None,
        }
        sem = asyncio.Semaphore(1)
        with patch(
            "omlx.admin.ms_downloader._fetch_model_config",
            new=AsyncMock(return_value=None),
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_detail_size",
            new=AsyncMock(return_value=987654321),
        ):
            result = await _enrich_ms_entry(entry, sem)
        assert result["size"] == 987654321
        assert result["size_formatted"]  # human-readable, non-empty

    @pytest.mark.asyncio
    async def test_skips_detail_fetch_when_size_known(self):
        entry = {"repo_id": "owner/m", "size": 1024, "size_formatted": "1.0 KB"}
        sem = asyncio.Semaphore(1)
        detail_mock = AsyncMock(return_value=999)
        with patch(
            "omlx.admin.ms_downloader._fetch_model_config",
            new=AsyncMock(return_value=None),
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_detail_size",
            new=detail_mock,
        ):
            await _enrich_ms_entry(entry, sem)
        detail_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_uses_cache_on_second_call(self):
        entry = {"repo_id": "owner/m", "size": 0, "size_formatted": ""}
        sem = asyncio.Semaphore(1)
        config_mock = AsyncMock(return_value={
            "vocab_size": 100, "hidden_size": 64, "num_hidden_layers": 2,
            "intermediate_size": 256, "num_attention_heads": 8,
            "num_key_value_heads": 8,
        })
        detail_mock = AsyncMock(return_value=42)
        with patch(
            "omlx.admin.ms_downloader._fetch_model_config", new=config_mock,
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_detail_size", new=detail_mock,
        ):
            await _enrich_ms_entry(entry, sem)
            await _enrich_ms_entry(entry, sem)
        # Both fetchers invoked exactly once across two enrich calls.
        assert config_mock.call_count == 1
        assert detail_mock.call_count == 1

    @pytest.mark.asyncio
    async def test_empty_repo_id_is_noop(self):
        entry = {"repo_id": "", "size": 0}
        sem = asyncio.Semaphore(1)
        config_mock = AsyncMock(return_value={})
        with patch(
            "omlx.admin.ms_downloader._fetch_model_config", new=config_mock,
        ):
            result = await _enrich_ms_entry(entry, sem)
        assert result is entry
        config_mock.assert_not_called()


class TestRecommendedEnrichmentEndToEnd:
    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        _ENRICH_CACHE.clear()
        yield
        _ENRICH_CACHE.clear()

    @pytest.mark.asyncio
    async def test_recommended_models_get_size_and_params(self):
        mock_api = MagicMock()
        mock_api.list_models.return_value = {
            "Models": [
                {"Path": "qwen", "Name": "Qwen2.5-7B-MLX",
                 "Downloads": 1000, "Likes": 50, "StorageSize": 0},
            ],
        }
        llama_config = {
            "vocab_size": 128256, "hidden_size": 2048,
            "num_hidden_layers": 16, "intermediate_size": 8192,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 64,
        }
        with patch(
            "omlx.admin.ms_downloader._get_ms_api", return_value=mock_api,
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_config",
            new=AsyncMock(return_value=llama_config),
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_detail_size",
            new=AsyncMock(return_value=1_500_000_000),
        ):
            result = await MSDownloader.get_recommended_models(
                max_memory_bytes=64 * 1024**3,
            )
        m = result["trending"][0]
        assert m["repo_id"] == "qwen/Qwen2.5-7B-MLX"
        assert m["size"] == 1_500_000_000
        assert m["size_formatted"]  # non-empty human string
        assert m["params"] > 0
        assert m["params_formatted"]  # non-empty (e.g., "1.2B")

    @pytest.mark.asyncio
    async def test_memory_filter_reapplied_after_enrichment(self):
        # list_models reports size=0; enrichment reveals it's 100 GB — should
        # be filtered out for a 32 GB machine.
        mock_api = MagicMock()
        mock_api.list_models.return_value = {
            "Models": [
                {"Path": "x", "Name": "huge", "Downloads": 1000, "Likes": 1},
                {"Path": "x", "Name": "small", "Downloads": 1000, "Likes": 1},
            ],
        }
        async def fake_size(model_id):
            return 100 * 1024**3 if "huge" in model_id else 1024**3
        with patch(
            "omlx.admin.ms_downloader._get_ms_api", return_value=mock_api,
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_config",
            new=AsyncMock(return_value=None),
        ), patch(
            "omlx.admin.ms_downloader._fetch_model_detail_size",
            side_effect=fake_size,
        ):
            result = await MSDownloader.get_recommended_models(
                max_memory_bytes=32 * 1024**3,
            )
        names = [m["name"] for m in result["trending"]]
        assert "small" in names
        assert "huge" not in names


class TestMSDiskPreflightAndCancelCleanup:
    """Disk preflight, queue reservations, and CancelledError cleanup for MSDownloader."""

    @pytest.mark.asyncio
    async def test_ms_preflight_blocks_download_before_snapshot_download(
        self, tmp_path
    ):
        downloader = MSDownloader(model_dir=str(tmp_path))
        mock_api = MagicMock()
        mock_api.get_model_files.return_value = [{"Size": 20 * 1024**3}]
        disk_usage = MagicMock(
            total=100 * 1024**3, used=80 * 1024**3, free=20 * 1024**3
        )

        with (
            patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True),
            patch("omlx.admin.ms_downloader._get_ms_api", return_value=mock_api),
            patch("omlx.admin.ms_downloader.ms_snapshot_download") as mock_dl,
            patch("omlx.quant_preflight.shutil.disk_usage", return_value=disk_usage),
        ):
            task = await downloader.start_download("qwen/Qwen2.5-32B-MLX")
            await _wait_for(lambda: task.status == DownloadStatus.FAILED)

        assert not mock_dl.called
        assert "21.0 GB" in task.error
        assert "20.0 GB" in task.error
        assert "1.0 GB" in task.error

    @pytest.mark.asyncio
    async def test_ms_cancel_cleans_up_files_on_cancelled_error(self, tmp_path):
        downloader = MSDownloader(model_dir=str(tmp_path))
        started = threading.Event()
        release = threading.Event()

        def fake_download(**kwargs):
            target = tmp_path / "qwen" / "Qwen2.5-7B-MLX"
            target.mkdir(parents=True, exist_ok=True)
            (target / "partial.safetensors").write_bytes(b"p" * 4096)
            started.set()
            release.wait(timeout=5.0)
            raise _DownloadAborted("cancelled")

        with (
            patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True),
            patch("omlx.admin.ms_downloader._get_ms_api", return_value=None),
            patch(
                "omlx.admin.ms_downloader.ms_snapshot_download",
                side_effect=fake_download,
            ),
        ):
            task = await downloader.start_download("qwen/Qwen2.5-7B-MLX")
            await _wait_for(started.is_set)
            assert (
                tmp_path / "qwen" / "Qwen2.5-7B-MLX" / "partial.safetensors"
            ).exists()

            assert await downloader.cancel_download(task.task_id) is True
            release.set()
            await _wait_for(lambda: task.task_id not in downloader._active_tasks)

        assert task.status == DownloadStatus.CANCELLED
        assert not (tmp_path / "qwen" / "Qwen2.5-7B-MLX").exists()
        assert not (tmp_path / "qwen").exists()

    def test_ms_delete_files_route_and_model_info_disk_free(self, tmp_path):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from omlx.admin import routes as admin_routes
        from omlx.admin.auth import require_admin

        downloader = MSDownloader(model_dir=str(tmp_path))
        partial_dir = tmp_path / "qwen" / "orphaned-ms"
        partial_dir.mkdir(parents=True)
        (partial_dir / "weights.bin").write_bytes(b"w" * 2048)

        downloader._tasks["ms-1"] = DownloadTask(
            task_id="ms-1",
            repo_id="qwen/orphaned-ms",
            status=DownloadStatus.FAILED,
        )

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[require_admin] = lambda: True
        client = TestClient(app)

        mock_info = AsyncMock(
            return_value={"repo_id": "qwen/Qwen2.5-7B", "size": 5 * 1024**3}
        )
        with (
            patch.object(admin_routes, "_ms_downloader", downloader),
            patch.object(admin_routes, "_get_engine_pool", None),
            patch.object(MSDownloader, "get_model_info", new=mock_info),
        ):
            info_resp = client.get(
                "/admin/api/ms/model-info", params={"model_id": "qwen/Qwen2.5-7B"}
            )
            assert info_resp.status_code == 200
            assert isinstance(info_resp.json()["disk_free"], int)

            del_resp = client.delete(
                "/admin/api/ms/task/ms-1", params={"delete_files": "true"}
            )
            assert del_resp.status_code == 200
            assert not partial_dir.exists()
            assert not (tmp_path / "qwen").exists()


class TestMSDownloaderThreadOffloading:
    """Verify blocking filesystem scans and cleanup run off the event loop."""

    @pytest.mark.asyncio
    async def test_poll_progress_offloads_scans_and_handles_cancel(
        self, tmp_path, monkeypatch
    ):
        import omlx.admin.ms_downloader as ms_downloader_mod

        downloader = MSDownloader(model_dir=str(tmp_path))
        target = tmp_path / "owner" / "model"
        target.mkdir(parents=True)
        task = DownloadTask(
            task_id="t-ms-offload",
            repo_id="owner/model",
            status=DownloadStatus.DOWNLOADING,
            total_size=500,
        )
        task.speed_bps = 10.0
        task.eta_speed_bps = 5.0
        downloader._tasks[task.task_id] = task

        loop_thread = threading.get_ident()
        scan_threads: list[int] = []
        second_entered = threading.Event()
        release_second = threading.Event()

        def tracked_scan(_path):
            scan_threads.append(threading.get_ident())
            if len(scan_threads) == 2:
                second_entered.set()
                release_second.wait(timeout=5.0)
            return _DownloadActivity(
                file_count=1,
                logical_size=100,
                allocated_size=100,
                latest_mtime_ns=int(time.time() * 1e9),
                files={"a": 100},
            )

        monkeypatch.setattr(ms_downloader_mod, "_PROGRESS_POLL_INTERVAL", 0.01)
        with patch.object(
            downloader, "_get_download_activity", side_effect=tracked_scan
        ):
            poll = asyncio.create_task(downloader._poll_progress(task.task_id, target))
            await _wait_for(second_entered.is_set)
            poll.cancel()
            release_second.set()
            await poll

        assert len(scan_threads) == 2
        assert all(tid != loop_thread for tid in scan_threads)
        assert task.speed_bps == 0.0
        assert task.eta_speed_bps == 0.0

    @pytest.mark.asyncio
    async def test_poll_progress_skips_update_when_completed_during_scan(
        self, tmp_path, monkeypatch
    ):
        import omlx.admin.ms_downloader as ms_downloader_mod

        downloader = MSDownloader(model_dir=str(tmp_path))
        target = tmp_path / "owner" / "model"
        target.mkdir(parents=True)
        task = DownloadTask(
            task_id="t-ms-race",
            repo_id="owner/model",
            status=DownloadStatus.DOWNLOADING,
            total_size=1000,
        )
        downloader._tasks[task.task_id] = task

        scan_count = 0
        second_entered = threading.Event()
        release_second = threading.Event()

        def racing_scan(_path):
            nonlocal scan_count
            scan_count += 1
            if scan_count == 2:
                second_entered.set()
                release_second.wait(timeout=5.0)
                return _DownloadActivity(
                    file_count=1,
                    logical_size=400,
                    allocated_size=400,
                    latest_mtime_ns=int(time.time() * 1e9),
                    files={"a": 400},
                )
            return _DownloadActivity()

        monkeypatch.setattr(ms_downloader_mod, "_PROGRESS_POLL_INTERVAL", 0.01)
        with patch.object(
            downloader, "_get_download_activity", side_effect=racing_scan
        ):
            poll = asyncio.create_task(downloader._poll_progress(task.task_id, target))
            await _wait_for(second_entered.is_set)
            task.status = DownloadStatus.COMPLETED
            task.downloaded_size = 1000
            task.progress = 100.0
            release_second.set()
            await poll

        assert task.downloaded_size == 1000
        assert task.progress == 100.0

    @pytest.mark.asyncio
    async def test_run_download_offloads_dir_size_and_rmtree(self, tmp_path):
        import shutil

        loop_thread = threading.get_ident()
        downloader = MSDownloader(model_dir=str(tmp_path))
        mock_api = MagicMock()
        mock_api.get_model_files.return_value = []

        # 1. Completion _get_dir_size runs off the event loop thread.
        size_threads: list[int] = []

        def tracked_dir_size(path):
            size_threads.append(threading.get_ident())
            return 512

        def complete_snapshot(**kwargs):
            from pathlib import Path

            target = Path(kwargs["local_dir"])
            target.mkdir(parents=True, exist_ok=True)
            (target / "config.json").write_text("{}")

        with (
            patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True),
            patch("omlx.admin.ms_downloader._get_ms_api", return_value=mock_api),
            patch(
                "omlx.admin.ms_downloader.ms_snapshot_download",
                side_effect=complete_snapshot,
            ),
            patch.object(downloader, "_get_dir_size", side_effect=tracked_dir_size),
        ):
            task = await downloader.start_download("owner/ms-complete")
            await _wait_for(lambda: task.status == DownloadStatus.COMPLETED)

        assert task.downloaded_size == 512
        assert size_threads
        assert all(tid != loop_thread for tid in size_threads)

        # 2. Cancelled shutil.rmtree runs off the event loop thread.
        rmtree_threads: list[int] = []
        real_rmtree = shutil.rmtree

        def tracked_rmtree(path, *args, **kwargs):
            rmtree_threads.append(threading.get_ident())
            return real_rmtree(path, *args, **kwargs)

        created_task_id: list[str] = []
        task_ready = threading.Event()

        def cancelled_snapshot(**kwargs):
            from pathlib import Path

            target = Path(kwargs["local_dir"])
            target.mkdir(parents=True, exist_ok=True)
            (target / "weights.bin").write_bytes(b"1234")
            assert task_ready.wait(timeout=5.0)
            downloader._cancelled.add(created_task_id[0])

        with (
            patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True),
            patch("omlx.admin.ms_downloader._get_ms_api", return_value=mock_api),
            patch(
                "omlx.admin.ms_downloader.ms_snapshot_download",
                side_effect=cancelled_snapshot,
            ),
            patch("omlx.admin.ms_downloader.shutil.rmtree", side_effect=tracked_rmtree),
        ):
            cancelled_task = await downloader.start_download("owner/ms-cancel")
            created_task_id.append(cancelled_task.task_id)
            task_ready.set()
            await _wait_for(
                lambda: cancelled_task.task_id not in downloader._active_tasks
            )

        assert rmtree_threads
        assert all(tid != loop_thread for tid in rmtree_threads)
        assert not (tmp_path / "owner" / "ms-cancel").exists()


class TestMSPauseResume:
    """Pause and resume lifecycle, target preservation, and routes for ModelScope."""

    @pytest.mark.asyncio
    async def test_pause_downloading_stops_via_abort_and_preserves_files(
        self, tmp_path
    ):
        downloader = MSDownloader(model_dir=str(tmp_path))
        started = threading.Event()
        abort_seen = threading.Event()

        def pausable_snapshot(**kwargs):
            from pathlib import Path

            target = Path(kwargs["local_dir"])
            target.mkdir(parents=True, exist_ok=True)
            (target / "weights.bin").write_bytes(b"w" * 2048)
            cb_cls = kwargs["progress_callbacks"][0]
            cb = cb_cls("weights.bin", 4096)
            started.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    cb.update(16)
                except BaseException:
                    abort_seen.set()
                    raise
                time.sleep(0.01)

        mock_api = MagicMock()
        mock_api.get_model_files.return_value = [{"Size": 4096}]

        with (
            patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True),
            patch("omlx.admin.ms_downloader._get_ms_api", return_value=mock_api),
            patch(
                "omlx.admin.ms_downloader.ms_snapshot_download",
                side_effect=pausable_snapshot,
            ),
        ):
            task = await downloader.start_download("owner/ms-pause")
            await asyncio.to_thread(started.wait, 5.0)
            task.downloaded_size = 2048
            task.progress = 50.0
            task.speed_bps = 999.0

            assert await downloader.pause_download(task.task_id) is True
            await _wait_for(lambda: task.task_id not in downloader._active_tasks)

        assert abort_seen.is_set()
        assert task.status == DownloadStatus.PAUSED
        assert task.speed_bps == 0.0
        assert (tmp_path / "owner" / "ms-pause" / "weights.bin").exists()
        rows = {row["task_id"]: row for row in downloader.get_tasks()}
        assert rows[task.task_id]["partial_bytes_on_disk"] == 2048

        # Resume completes the same task_id without deleting existing files.
        def finish_snapshot(**kwargs):
            from pathlib import Path

            target = Path(kwargs["local_dir"])
            assert (target / "weights.bin").exists()
            (target / "weights.bin").write_bytes(b"w" * 4096)

        with (
            patch("omlx.admin.ms_downloader.MS_SDK_AVAILABLE", True),
            patch("omlx.admin.ms_downloader._get_ms_api", return_value=mock_api),
            patch(
                "omlx.admin.ms_downloader.ms_snapshot_download",
                side_effect=finish_snapshot,
            ),
        ):
            resumed = await downloader.resume_download(task.task_id)
            assert resumed.task_id == task.task_id
            assert resumed.downloaded_size == 2048
            assert resumed.progress == 50.0
            await _wait_for(lambda: task.status == DownloadStatus.COMPLETED)

        assert task.progress == 100.0

    @pytest.mark.asyncio
    async def test_cancel_paused_cleans_up_target_dir(self, tmp_path):
        downloader = MSDownloader(model_dir=str(tmp_path))
        target_dir = tmp_path / "owner" / "ms-cancel-paused"
        target_dir.mkdir(parents=True)
        (target_dir / "partial.bin").write_bytes(b"x" * 1024)

        task = DownloadTask(
            task_id="ms-p1",
            repo_id="owner/ms-cancel-paused",
            status=DownloadStatus.PAUSED,
        )
        downloader._tasks["ms-p1"] = task
        downloader._paused.add("ms-p1")

        assert await downloader.cancel_download("ms-p1") is True
        assert task.status == DownloadStatus.CANCELLED
        assert not target_dir.exists()

    def test_pause_and_resume_routes_for_ms(self, tmp_path):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        downloader = MSDownloader(model_dir=str(tmp_path))
        downloader.pause_download = AsyncMock(return_value=True)
        resumed_task = DownloadTask(
            task_id="ms-1",
            repo_id="owner/ms-model",
            status=DownloadStatus.PENDING,
            progress=25.0,
            downloaded_size=250,
            total_size=1000,
        )
        downloader.resume_download = AsyncMock(return_value=resumed_task)

        from omlx.admin import routes as admin_routes

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[admin_routes.require_admin] = lambda: True
        client = TestClient(app)

        with patch.object(admin_routes, "_ms_downloader", downloader):
            r_pause = client.post("/admin/api/ms/pause/ms-1")
            r_resume = client.post("/admin/api/ms/resume/ms-1")

        assert r_pause.status_code == 200
        assert r_pause.json() == {"success": True}
        assert r_resume.status_code == 200
        assert r_resume.json()["task"]["task_id"] == "ms-1"
        downloader.resume_download.assert_awaited_once_with("ms-1", "")


class TestMSDiscoveryParityWithHF:
    """Tests for ModelScope search, show, recommended, and admin route parity with HF."""

    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        _ENRICH_CACHE.clear()
        yield
        _ENRICH_CACHE.clear()

    def test_parse_ms_model_entry_preserves_timestamps_and_format(self):
        entry = {
            "Path": "unsloth",
            "Name": "Qwen3-8B-GGUF",
            "Downloads": 420,
            "CreatedTime": 1700000100,
            "LastUpdatedTime": "2026-02-01T10:00:00Z",
        }
        parsed = _parse_ms_model_entry(entry)
        assert parsed["model_format"] == "gguf"
        assert parsed["created_at"] == 1700000100
        assert parsed["updated_at"] == "2026-02-01T10:00:00Z"

        tagged = _parse_ms_model_entry(
            {
                "Path": "org",
                "Name": "Qwen3-8B",
                "Tags": "text-generation, GGUF",
                "GmtCreate": 1700000200,
                "GmtModified": 1700000300,
            }
        )
        assert tagged["model_format"] == "gguf"
        assert tagged["created_at"] == 1700000200
        assert tagged["updated_at"] == 1700000300

        unknown = _parse_ms_model_entry({"Path": "Qwen", "Name": "Qwen3-8B"})
        assert unknown["model_format"] is None
        assert unknown["created_at"] == ""
        assert unknown["updated_at"] == ""

    @pytest.mark.asyncio
    async def test_search_models_gguf_filters_non_gguf_and_emits_format(self):
        raw_models = [
            {"Path": "Qwen", "Name": "Qwen3-8B", "Downloads": 9000},
            {"Path": "mlx-community", "Name": "Qwen3-8B-MLX", "Downloads": 5000},
            {"Path": "unsloth", "Name": "Qwen3-8B-GGUF", "Downloads": 3000},
            {
                "Path": "bartowski",
                "Name": "Qwen3-4B",
                "Tags": ["gguf"],
                "Downloads": 1000,
            },
        ]
        list_mock = AsyncMock(return_value=raw_models)
        with patch.object(MSDownloader, "_list_raw_models", new=list_mock):
            gguf_res = await MSDownloader.search_models("qwen3", model_format="gguf")
            list_mock.assert_awaited_with(mlx_only=False, page_size=200, query="qwen3")
            assert [m["repo_id"] for m in gguf_res["models"]] == [
                "unsloth/Qwen3-8B-GGUF",
                "bartowski/Qwen3-4B",
            ]
            assert all(m["model_format"] == "gguf" for m in gguf_res["models"])

            all_res = await MSDownloader.search_models("qwen3", model_format="all")
            formats = {m["repo_id"]: m["model_format"] for m in all_res["models"]}
            assert formats == {
                "Qwen/Qwen3-8B": None,
                "mlx-community/Qwen3-8B-MLX": "mlx",
                "unsloth/Qwen3-8B-GGUF": "gguf",
                "bartowski/Qwen3-4B": "gguf",
            }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sort_mode,expected_order,expects_enrich",
        [
            (
                "trending",
                ["o/Qwen3-mid", "o/Qwen3-big", "o/Qwen3-small", "o/Qwen3-unknown"],
                False,
            ),
            (
                "downloads",
                ["o/Qwen3-big", "o/Qwen3-small", "o/Qwen3-mid", "o/Qwen3-unknown"],
                False,
            ),
            (
                "created",
                ["o/Qwen3-small", "o/Qwen3-mid", "o/Qwen3-big", "o/Qwen3-unknown"],
                False,
            ),
            (
                "updated",
                ["o/Qwen3-big", "o/Qwen3-small", "o/Qwen3-mid", "o/Qwen3-unknown"],
                False,
            ),
            (
                "most_params",
                ["o/Qwen3-big", "o/Qwen3-mid", "o/Qwen3-small", "o/Qwen3-unknown"],
                True,
            ),
            (
                "least_params",
                ["o/Qwen3-small", "o/Qwen3-mid", "o/Qwen3-big", "o/Qwen3-unknown"],
                True,
            ),
            (
                "largest",
                ["o/Qwen3-big", "o/Qwen3-mid", "o/Qwen3-small", "o/Qwen3-unknown"],
                True,
            ),
            (
                "smallest",
                ["o/Qwen3-small", "o/Qwen3-mid", "o/Qwen3-big", "o/Qwen3-unknown"],
                True,
            ),
        ],
    )
    async def test_search_models_all_eight_sort_modes(
        self, sort_mode, expected_order, expects_enrich
    ):
        raw_models = [
            {
                "Path": "o",
                "Name": "Qwen3-mid",
                "Downloads": 200,
                "CreatedTime": "2026-01-15T00:00:00Z",
                "LastUpdatedTime": "2026-01-20T00:00:00Z",
                "StorageSize": 0,
            },
            {
                "Path": "o",
                "Name": "Qwen3-big",
                "Downloads": 500,
                "CreatedTime": "2025-12-01T00:00:00Z",
                "LastUpdatedTime": "2026-03-10T00:00:00Z",
                "StorageSize": 0,
            },
            {
                "Path": "o",
                "Name": "Qwen3-small",
                "Downloads": 350,
                "CreatedTime": "2026-02-10T00:00:00Z",
                "LastUpdatedTime": "2026-02-15T00:00:00Z",
                "StorageSize": 0,
            },
            {
                "Path": "o",
                "Name": "Qwen3-unknown",
                "Downloads": 10,
                "StorageSize": 0,
            },
        ]
        configs = {
            "o/Qwen3-small": {
                "vocab_size": 32000,
                "hidden_size": 1024,
                "num_hidden_layers": 12,
                "intermediate_size": 4096,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
            },
            "o/Qwen3-mid": {
                "vocab_size": 32000,
                "hidden_size": 2048,
                "num_hidden_layers": 24,
                "intermediate_size": 8192,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
            },
            "o/Qwen3-big": {
                "vocab_size": 32000,
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "intermediate_size": 16384,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
            },
            "o/Qwen3-unknown": None,
        }
        sizes = {
            "o/Qwen3-small": 2 * 1024**3,
            "o/Qwen3-mid": 5 * 1024**3,
            "o/Qwen3-big": 18 * 1024**3,
            "o/Qwen3-unknown": 0,
        }
        config_mock = AsyncMock(side_effect=lambda mid: configs[mid])
        size_mock = AsyncMock(side_effect=lambda mid: sizes[mid])

        with (
            patch.object(
                MSDownloader, "_list_raw_models", new=AsyncMock(return_value=raw_models)
            ),
            patch("omlx.admin.ms_downloader._fetch_model_config", new=config_mock),
            patch("omlx.admin.ms_downloader._fetch_model_detail_size", new=size_mock),
        ):
            res = await MSDownloader.search_models(
                "qwen3", sort=sort_mode, model_format="all"
            )

        assert [m["repo_id"] for m in res["models"]] == expected_order
        if expects_enrich:
            assert config_mock.await_count == 4
            assert size_mock.await_count == 4
        else:
            config_mock.assert_not_awaited()
            size_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_model_info_token_params_and_gguf_classification(self):
        class FakeHubApi:
            def __init__(self):
                self.headers = {"User-Agent": "test-agent"}

            def get_model(self, model_id):
                return {
                    "Name": "Qwen3-8B-GGUF",
                    "Downloads": 1234,
                    "Likes": 56,
                    "Tags": ["gguf"],
                }

            def get_model_files(self, model_id):
                return [
                    {
                        "Path": "Qwen3-8B-Q4_K_M.gguf",
                        "Name": "Qwen3-8B-Q4_K_M.gguf",
                        "Size": 4_500_000_000,
                    },
                    {
                        "Path": "Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf",
                        "Name": "Qwen3-8B-Q8_0-00001-of-00002.gguf",
                        "Size": 5_000_000_000,
                    },
                    {
                        "Path": "Q8_0/Qwen3-8B-Q8_0-00002-of-00002.gguf",
                        "Name": "Qwen3-8B-Q8_0-00002-of-00002.gguf",
                        "Size": 4_000_000_000,
                    },
                    {
                        "Path": "mmproj-BF16.gguf",
                        "Name": "mmproj-BF16.gguf",
                        "Size": 600_000_000,
                    },
                    {"Path": "config.json", "Name": "config.json", "Size": 512},
                ]

        fake_api = FakeHubApi()
        seen_requests: list[tuple[str, dict]] = []

        def fake_requests_get(url, **kwargs):
            seen_requests.append((url, kwargs))
            resp = MagicMock()
            resp.status_code = 200
            if "FilePath=config.json" in url:
                resp.text = json.dumps(
                    {
                        "vocab_size": 152064,
                        "hidden_size": 3584,
                        "num_hidden_layers": 28,
                        "intermediate_size": 18944,
                        "num_attention_heads": 28,
                        "num_key_value_heads": 4,
                        "head_dim": 128,
                        "tie_word_embeddings": False,
                    }
                )
            else:
                resp.text = "# Qwen3 GGUF"
            return resp

        with (
            patch("omlx.admin.ms_downloader._get_ms_api", return_value=fake_api),
            patch(
                "omlx.admin.ms_downloader.requests.get", side_effect=fake_requests_get
            ),
        ):
            info = await MSDownloader.get_model_info(
                "unsloth/Qwen3-8B-GGUF", token="ms_secret_token"
            )

        assert fake_api.headers["Authorization"] == "Bearer ms_secret_token"
        assert fake_api.headers["User-Agent"] == "test-agent"
        assert len(seen_requests) == 2
        for _, kwargs in seen_requests:
            assert kwargs["headers"] == {"Authorization": "Bearer ms_secret_token"}
        assert _ENRICH_CACHE == {}

        assert info["layout"] == "gguf"
        assert info["params"] is not None and 6.5e9 < info["params"] < 8.5e9
        assert info["params_formatted"] is not None and "B" in info["params_formatted"]
        assert info["model_card"] == "# Qwen3 GGUF"

        files_by_name = {f["name"]: f for f in info["files"]}
        assert files_by_name["Qwen3-8B-Q4_K_M.gguf"]["kind"] == "gguf"
        assert files_by_name["Qwen3-8B-Q4_K_M.gguf"]["group"] is None
        assert files_by_name["Qwen3-8B-Q4_K_M.gguf"]["mmproj"] == "mmproj-BF16.gguf"
        assert files_by_name["Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf"]["kind"] == "gguf"
        assert (
            files_by_name["Q8_0/Qwen3-8B-Q8_0-00001-of-00002.gguf"]["group"]
            == "Q8_0/Qwen3-8B-Q8_0"
        )
        assert files_by_name["mmproj-BF16.gguf"]["kind"] == "mmproj"

    def test_ms_discovery_routes_format_token_and_disk(self, tmp_path):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from omlx.admin import routes as admin_routes
        from omlx.admin.auth import require_admin

        downloader = MSDownloader(model_dir=str(tmp_path))
        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[require_admin] = lambda: True
        client = TestClient(app)

        mock_search = AsyncMock(return_value={"models": [], "total": 0})
        mock_info = AsyncMock(
            return_value={"repo_id": "owner/model", "files": [], "size": 0}
        )
        mock_rec = AsyncMock(return_value={"trending": [], "popular": []})

        with (
            patch.object(admin_routes, "_ms_downloader", downloader),
            patch.object(MSDownloader, "search_models", new=mock_search),
            patch.object(MSDownloader, "get_model_info", new=mock_info),
            patch.object(MSDownloader, "get_recommended_models", new=mock_rec),
        ):
            r_gguf = client.get(
                "/admin/api/ms/search",
                params={"q": "qwen3", "model_format": "gguf", "sort": "smallest"},
            )
            assert r_gguf.status_code == 200
            mock_search.assert_awaited_with(
                query="qwen3",
                sort="smallest",
                limit=100,
                mlx_only=False,
                model_format="gguf",
                capabilities=None,
            )

            r_bad = client.get(
                "/admin/api/ms/search",
                params={"q": "qwen3", "model_format": "invalid"},
            )
            assert r_bad.status_code == 400

            r_legacy = client.get(
                "/admin/api/ms/search",
                params={"q": "qwen3", "mlx_only": "false"},
            )
            assert r_legacy.status_code == 200
            mock_search.assert_awaited_with(
                query="qwen3",
                sort="trending",
                limit=100,
                mlx_only=False,
                model_format="all",
                capabilities=None,
            )

            r_info = client.get(
                "/admin/api/ms/model-info",
                params={"model_id": "owner/model"},
                headers={"x-ms-token": "secret-ms-tok"},
            )
            assert r_info.status_code == 200
            mock_info.assert_awaited_with(
                model_id="owner/model",
                local_dir=tmp_path / "owner/model",
                token="secret-ms-tok",
            )

            r_rec = client.get("/admin/api/ms/recommended")
            assert r_rec.status_code == 200
            rec_body = r_rec.json()
            assert "trending" in rec_body and "popular" in rec_body
            assert rec_body["disk"]["model_dir"] == str(tmp_path)
            assert isinstance(rec_body["disk"]["free_bytes"], int)
            assert rec_body["disk"]["free_bytes"] >= 0


class TestMSCapabilitiesAndFiltering:
    """Tests for ModelScope capability extraction and search filtering."""

    def test_parse_ms_model_entry_extracts_capabilities(self):
        plain = _parse_ms_model_entry({"Path": "qwen", "Name": "Qwen2.5-7B"})
        assert plain["capabilities"] == []

        vision_entry = _parse_ms_model_entry(
            {
                "Path": "mlx-community",
                "Name": "Qwen2.5-VL-7B",
                "Tasks": [{"Name": "image-text-to-text"}],
                "Tags": ["tool-use", "reasoning"],
            }
        )
        assert vision_entry["capabilities"] == ["vision", "tools", "reasoning"]

        embed_entry = _parse_ms_model_entry(
            {
                "Path": "mlx-community",
                "Name": "bge-m3-mlx",
                "Task": "sentence-similarity",
            }
        )
        assert embed_entry["capabilities"] == ["embedding"]

    @pytest.mark.asyncio
    async def test_search_models_filters_by_capabilities(self):
        mock_api = MagicMock()
        mock_api.list_models.return_value = {
            "Models": [
                {
                    "Path": "mlx-community",
                    "Name": "Qwen2.5-VL-7B",
                    "Downloads": 1000,
                    "Tasks": [{"Name": "image-text-to-text"}],
                    "Tags": ["vision"],
                },
                {
                    "Path": "mlx-community",
                    "Name": "Qwen3-Thinking-8B",
                    "Downloads": 900,
                    "Tags": ["tool-use", "reasoning"],
                },
                {
                    "Path": "mlx-community",
                    "Name": "Qwen2.5-Base-7B",
                    "Downloads": 800,
                },
            ],
        }

        with patch("omlx.admin.ms_downloader._get_ms_api", return_value=mock_api):
            res_vision = await MSDownloader.search_models(
                "qwen", capabilities=["vision"]
            )
            assert [m["repo_id"] for m in res_vision["models"]] == [
                "mlx-community/Qwen2.5-VL-7B"
            ]

            res_multi = await MSDownloader.search_models(
                "qwen", capabilities="tools,reasoning"
            )
            assert [m["repo_id"] for m in res_multi["models"]] == [
                "mlx-community/Qwen3-Thinking-8B"
            ]

            res_all = await MSDownloader.search_models("qwen")
            assert len(res_all["models"]) == 3

    def test_search_ms_route_capabilities_and_validation(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from omlx.admin import routes as admin_routes

        app = FastAPI()
        app.include_router(admin_routes.router)
        app.dependency_overrides[admin_routes.require_admin] = lambda: True
        client = TestClient(app)

        mock_search = AsyncMock(return_value={"models": [], "total": 0})
        with patch.object(MSDownloader, "search_models", mock_search):
            r_ok = client.get("/admin/api/ms/search?q=qwen&capabilities=vision,tools")
            assert r_ok.status_code == 200
            assert mock_search.call_args.kwargs["capabilities"] == ["vision", "tools"]

            r_bad = client.get("/admin/api/ms/search?q=qwen&capabilities=invalid")
            assert r_bad.status_code == 400
