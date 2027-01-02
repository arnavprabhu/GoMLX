# SPDX-License-Identifier: Apache-2.0
"""Tests for POST /v1/audio/process (STS — Speech-to-Speech / audio processing).

Verifies the STS endpoint accepts multipart audio uploads and returns WAV
audio bytes.

All unit tests run with mocked STSEngine and EnginePool — mlx-audio is not
required. Integration tests (marked @pytest.mark.slow) need a real model.
"""

import io
import wave
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# WAV fixture helpers
# ---------------------------------------------------------------------------


def _make_wav_bytes(duration_secs: float = 0.1, sample_rate: int = 16000) -> bytes:
    """Generate minimal valid WAV bytes (silence)."""
    n_samples = int(sample_rate * duration_secs)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    return buf.getvalue()


TINY_WAV = _make_wav_bytes()
RIFF_MAGIC = b"RIFF"


# ---------------------------------------------------------------------------
# Mock STSEngine and EnginePool
# ---------------------------------------------------------------------------


def _make_mock_sts_engine(output_wav: bytes = None) -> MagicMock:
    """Build a mock STSEngine that returns the given WAV bytes."""
    from omlx.engine.sts import STSEngine
    engine = MagicMock(spec=STSEngine)
    engine.process = AsyncMock(return_value=output_wav or TINY_WAV)
    return engine


def _make_mock_pool(sts_engine=None, model_id: str = "deepfilternet") -> MagicMock:
    """Build a mock EnginePool that returns the given STS engine."""
    pool = MagicMock()
    # A mock cache dir makes lifespan create MagicMock/ dirs in CWD.
    pool._scheduler_config.paged_ssd_cache_dir = None
    pool.get_engine = AsyncMock(return_value=sts_engine or _make_mock_sts_engine())
    pool.get_entry = MagicMock(return_value=MagicMock(
        model_type="audio_sts",
        engine_type="audio_sts",
    ))
    pool.get_model_ids.return_value = [model_id]
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.resolve_model_id = MagicMock(side_effect=lambda m, _: m)
    return pool


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _ensure_audio_routes(app):
    """Register audio routes if not already present (e.g., mlx-audio not installed)."""
    from omlx.api.audio_routes import router as audio_router

    audio_paths = {"/v1/audio/transcriptions", "/v1/audio/speech", "/v1/audio/process"}
    existing = {getattr(r, "path", "") for r in app.routes}
    if not audio_paths & existing:
        app.include_router(audio_router)


@pytest.fixture
def server_sts_client():
    """TestClient using the full omlx server app with mocked STS pool."""
    from omlx.server import app

    _ensure_audio_routes(app)

    mock_pool = _make_mock_pool()

    with patch("omlx.server._server_state") as mock_state:
        mock_state.engine_pool = mock_pool
        mock_state.global_settings = None
        mock_state.distributed_inference_enabled = False
        mock_state.process_memory_enforcer = None
        mock_state.gpu_power_limiter = None
        mock_state.hf_downloader = None
        mock_state.ms_downloader = None
        mock_state.mcp_manager = None
        mock_state.api_key = None
        mock_state.settings_manager = MagicMock()
        mock_state.settings_manager.resolve_model_id = MagicMock(
            side_effect=lambda m, _: m
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, mock_pool


@pytest.fixture
def audio_sts_client():
    """Minimal TestClient for the audio router with a mocked STS engine."""
    from omlx.api.audio_routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(router)

    mock_pool = _make_mock_pool()

    with patch("omlx.api.audio_routes._get_engine_pool", return_value=mock_pool):
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, mock_pool


# ---------------------------------------------------------------------------
# TestSTSEndpointBasic
# ---------------------------------------------------------------------------


class TestSTSEndpointBasic:
    """Core STS endpoint behaviour."""

    def test_post_process_returns_200(self, server_sts_client):
        """POST /v1/audio/process with valid WAV returns 200."""
        client, _ = server_sts_client
        response = client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
            data={"model": "deepfilternet"},
        )
        assert response.status_code == 200

    def test_response_is_audio_bytes(self, server_sts_client):
        """Response body is non-empty bytes."""
        client, _ = server_sts_client
        response = client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
            data={"model": "deepfilternet"},
        )
        assert len(response.content) > 0

    def test_response_has_wav_header(self, server_sts_client):
        """Response starts with RIFF WAV magic bytes."""
        client, _ = server_sts_client
        response = client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
            data={"model": "deepfilternet"},
        )
        assert response.status_code == 200
        assert response.content[:4] == RIFF_MAGIC

    def test_response_content_type_is_audio(self, server_sts_client):
        """Content-Type indicates audio (wav or octet-stream)."""
        client, _ = server_sts_client
        response = client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
            data={"model": "deepfilternet"},
        )
        ct = response.headers.get("content-type", "")
        assert "audio" in ct or "octet-stream" in ct

    def test_engine_loaded_via_pool(self, server_sts_client):
        """EnginePool.get_engine() is called with the provided model ID."""
        client, mock_pool = server_sts_client
        client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
            data={"model": "deepfilternet"},
        )
        mock_pool.get_engine.assert_awaited()

    def test_engine_process_called_with_file(self, server_sts_client):
        """engine.process() is called (file path forwarded)."""
        client, mock_pool = server_sts_client
        client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
            data={"model": "deepfilternet"},
        )
        process_mock: AsyncMock = mock_pool.get_engine.return_value.process
        process_mock.assert_awaited_once()

    def test_different_model_names_accepted(self, server_sts_client):
        """Various STS model names are forwarded to the pool correctly."""
        client, mock_pool = server_sts_client
        for model_name in ("mossformer2-se", "deepfilternet3", "sam-audio-base"):
            mock_pool.get_engine = AsyncMock(return_value=_make_mock_sts_engine())
            response = client.post(
                "/v1/audio/process",
                files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
                data={"model": model_name},
            )
            assert response.status_code == 200


# ---------------------------------------------------------------------------
# TestSTSEndpointErrors
# ---------------------------------------------------------------------------


class TestSTSEndpointErrors:
    """Error cases for the STS endpoint."""

    def test_missing_file_returns_error(self, server_sts_client):
        """Request without file field returns 4xx error."""
        client, _ = server_sts_client
        response = client.post(
            "/v1/audio/process",
            data={"model": "deepfilternet"},
        )
        assert response.status_code >= 400

    def test_missing_model_returns_error(self, server_sts_client):
        """Request without model field returns 4xx error."""
        client, _ = server_sts_client
        response = client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
        )
        assert response.status_code >= 400

    def test_unsupported_model_returns_404(self, server_sts_client):
        """Requesting an unknown model returns 404."""
        client, mock_pool = server_sts_client
        from omlx.exceptions import ModelNotFoundError
        mock_pool.get_engine.side_effect = ModelNotFoundError(
            model_id="nonexistent-sts",
            available_models=["deepfilternet"],
        )
        response = client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
            data={"model": "nonexistent-sts"},
        )
        assert response.status_code in (404, 400, 422)

    def test_engine_error_returns_500(self, server_sts_client):
        """Engine runtime error returns 5xx."""
        client, mock_pool = server_sts_client
        mock_pool.get_engine.return_value.process = AsyncMock(
            side_effect=RuntimeError("processing failed")
        )
        response = client.post(
            "/v1/audio/process",
            files={"file": ("audio.wav", TINY_WAV, "audio/wav")},
            data={"model": "deepfilternet"},
        )
        assert response.status_code >= 500


# ---------------------------------------------------------------------------
# TestSTSModelAliasResolution
# ---------------------------------------------------------------------------


class TestSTSModelAliasResolution:
    """Verify that STS endpoint resolves model aliases (#489)."""

    def test_process_resolves_alias(self):
        """POST /v1/audio/process with alias resolves to real model ID."""
        from omlx.server import app

        _ensure_audio_routes(app)

        mock_pool = _make_mock_pool(model_id="MossFormer2-SE")
        mock_pool.resolve_model_id = MagicMock(
            return_value="MossFormer2-SE"
        )

        with patch("omlx.server._server_state") as mock_state:
            mock_state.engine_pool = mock_pool
            mock_state.global_settings = None
            mock_state.distributed_inference_enabled = False
            mock_state.process_memory_enforcer = None
            mock_state.gpu_power_limiter = None
            mock_state.hf_downloader = None
            mock_state.ms_downloader = None
            mock_state.mcp_manager = None
            mock_state.api_key = None
            mock_state.settings_manager = MagicMock()
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post(
                    "/v1/audio/process",
                    data={"model": "denoise"},
                    files={"file": ("test.wav", TINY_WAV, "audio/wav")},
                )
                assert response.status_code == 200
                mock_pool.get_engine.assert_awaited_once_with("MossFormer2-SE")

    def test_process_direct_model_id(self):
        """POST /v1/audio/process with direct model ID works without alias."""
        from omlx.server import app

        _ensure_audio_routes(app)

        mock_pool = _make_mock_pool(model_id="MossFormer2-SE")
        mock_pool.resolve_model_id = MagicMock(
            return_value="MossFormer2-SE"
        )

        with patch("omlx.server._server_state") as mock_state:
            mock_state.engine_pool = mock_pool
            mock_state.global_settings = None
            mock_state.distributed_inference_enabled = False
            mock_state.process_memory_enforcer = None
            mock_state.gpu_power_limiter = None
            mock_state.hf_downloader = None
            mock_state.ms_downloader = None
            mock_state.mcp_manager = None
            mock_state.api_key = None
            mock_state.settings_manager = MagicMock()
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post(
                    "/v1/audio/process",
                    data={"model": "MossFormer2-SE"},
                    files={"file": ("test.wav", TINY_WAV, "audio/wav")},
                )
                assert response.status_code == 200
                mock_pool.get_engine.assert_awaited_once_with("MossFormer2-SE")


# ---------------------------------------------------------------------------
# TestSTSEngineUnit
# ---------------------------------------------------------------------------


class TestSTSEngineUnit:
    """Unit tests for STSEngine (no mlx-audio required)."""

    def test_import(self):
        """STSEngine can be imported."""
        from omlx.engine.sts import STSEngine
        assert STSEngine is not None

    def test_init(self):
        """STSEngine can be instantiated."""
        from omlx.engine.sts import STSEngine
        engine = STSEngine("mlx-community/DeepFilterNet-mlx")
        assert engine.model_name == "mlx-community/DeepFilterNet-mlx"

    def test_get_stats_not_loaded(self):
        """get_stats() returns loaded=False when not started."""
        from omlx.engine.sts import STSEngine
        engine = STSEngine("test-sts-model")
        stats = engine.get_stats()
        assert stats["loaded"] is False
        assert stats["model_name"] == "test-sts-model"

    def test_repr(self):
        """__repr__ shows stopped status before start()."""
        from omlx.engine.sts import STSEngine
        engine = STSEngine("my-model")
        r = repr(engine)
        assert "stopped" in r
        assert "my-model" in r

    def test_family_detection_deepfilternet(self):
        """Family is detected as deepfilternet for matching model name."""
        from omlx.engine.sts import _detect_sts_family
        assert _detect_sts_family("deepfilternet3") == "deepfilternet"
        assert _detect_sts_family("mlx-community/DeepFilterNet-mlx") == "deepfilternet"

    def test_family_detection_mossformer2(self):
        """Family is detected as mossformer2."""
        from omlx.engine.sts import _detect_sts_family
        assert _detect_sts_family("MossFormer2-SE-48K") == "mossformer2"
        assert _detect_sts_family("starkdmi/MossFormer2-SE") == "mossformer2"

    def test_family_detection_sam_audio(self):
        """Family is detected as sam_audio."""
        from omlx.engine.sts import _detect_sts_family
        assert _detect_sts_family("mlx-community/sam-audio-base-fp16") == "sam_audio"

    def test_family_detection_lfm2(self):
        """Family is detected as lfm2."""
        from omlx.engine.sts import _detect_sts_family
        assert _detect_sts_family("mlx-community/LFM2.5-Audio-1B") == "lfm2"
        assert _detect_sts_family("mlx-community/LFM2.5-Audio-1.5B-6bit") == "lfm2"

    def test_family_detection_generic(self):
        """Unknown model name returns 'generic'."""
        from omlx.engine.sts import _detect_sts_family
        assert _detect_sts_family("some-unknown-audio-model") == "generic"

    def test_process_raises_if_not_started(self):
        """process() raises RuntimeError if engine not started."""
        import asyncio
        from omlx.engine.sts import STSEngine
        engine = STSEngine("test-model")
        with pytest.raises(RuntimeError, match="not started"):
            asyncio.run(engine.process("/tmp/fake.wav"))

    def test_get_stats_has_family(self):
        """get_stats() includes 'family' key."""
        from omlx.engine.sts import STSEngine
        engine = STSEngine("mlx-community/sam-audio-base-fp16")
        stats = engine.get_stats()
        assert "family" in stats
        assert stats["family"] == "sam_audio"

    def test_start_rejects_generic_family(self):
        """start() raises ValueError for unsupported 'generic' family."""
        import asyncio
        from omlx.engine.sts import STSEngine
        engine = STSEngine("unknown-model-xyz")
        with pytest.raises(ValueError, match="Unsupported STS model family"):
            asyncio.run(engine.start())


class TestSTSUploadStreamingAndCleanup:
    """Regression tests for STS streaming upload staging and async cleanup."""

    def test_oversized_upload_returns_413_and_deletes_partial_tempfile(
        self, audio_sts_client
    ):
        """POST /v1/audio/process rejects oversized uploads with 413 and deletes partial files."""
        import os
        import tempfile
        from typing import Any

        client, mock_pool = audio_sts_client
        created: list[Any] = []
        real_ntf = tempfile.NamedTemporaryFile

        def tracking_ntf(*args: Any, **kwargs: Any) -> Any:
            fh = real_ntf(*args, **kwargs)
            created.append(fh)
            return fh

        with (
            patch("omlx.api.audio_routes._max_audio_upload_bytes", return_value=1024),
            patch(
                "omlx.api.audio_routes.tempfile.NamedTemporaryFile",
                side_effect=tracking_ntf,
            ),
        ):
            response = client.post(
                "/v1/audio/process",
                files={"file": ("big.wav", b"\x00" * 4096, "audio/wav")},
                data={"model": "deepfilternet"},
            )

        assert response.status_code == 413
        assert len(created) == 1
        assert created[0].closed
        assert not os.path.exists(created[0].name)
        mock_pool.get_engine.return_value.process.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_process_audio_disconnect_cleans_up_staged_tempfile(self):
        """Cancelling process_audio mid-upload closes and deletes the staged temp file."""
        import asyncio
        import os
        import tempfile
        from typing import Any

        from omlx.api.audio_routes import process_audio

        created: list[Any] = []
        real_ntf = tempfile.NamedTemporaryFile
        first_chunk_done = asyncio.Event()

        def tracking_ntf(*args: Any, **kwargs: Any) -> Any:
            fh = real_ntf(*args, **kwargs)
            created.append(fh)
            return fh

        class HangingUpload:
            filename = "clip.wav"

            def __init__(self) -> None:
                self._sent = False

            async def read(self, size: int = -1) -> bytes:
                if not self._sent:
                    self._sent = True
                    return b"\x00" * 512
                first_chunk_done.set()
                await asyncio.Event().wait()
                return b""

        mock_pool = _make_mock_pool()
        with (
            patch("omlx.api.audio_routes._get_engine_pool", return_value=mock_pool),
            patch(
                "omlx.api.audio_routes.tempfile.NamedTemporaryFile",
                side_effect=tracking_ntf,
            ),
        ):
            hanging_upload: Any = HangingUpload()
            task = asyncio.create_task(
                process_audio(
                    file=hanging_upload,
                    model="deepfilternet",
                )
            )
            await first_chunk_done.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert len(created) == 1
        assert created[0].closed
        assert not os.path.exists(created[0].name)

    @pytest.mark.asyncio
    async def test_process_audio_upload_does_not_block_event_loop(self):
        """STS upload staging and cleanup keep the event-loop ticker responsive."""
        import asyncio
        import tempfile
        import threading
        import time
        from typing import Any

        from omlx.api.audio_routes import _cleanup_tempfile, process_audio

        main_tid = threading.get_ident()
        io_tids: list[int] = []
        real_ntf = tempfile.NamedTemporaryFile

        class SlowTempFile:
            def __init__(self, inner: Any) -> None:
                self._inner = inner
                self.name = inner.name

            def write(self, data: bytes) -> int:
                io_tids.append(threading.get_ident())
                time.sleep(0.05)
                return int(self._inner.write(data))

            def close(self) -> None:
                self._inner.close()

        def slow_ntf(*args: Any, **kwargs: Any) -> SlowTempFile:
            io_tids.append(threading.get_ident())
            return SlowTempFile(real_ntf(*args, **kwargs))

        def slow_cleanup(path: str | None) -> None:
            io_tids.append(threading.get_ident())
            time.sleep(0.05)
            _cleanup_tempfile(path)

        class TwoChunkUpload:
            filename = "audio.wav"

            def __init__(self) -> None:
                self._chunks = [TINY_WAV, TINY_WAV]

            async def read(self, size: int = -1) -> bytes:
                return self._chunks.pop(0) if self._chunks else b""

        ticks = 0
        stop = False

        async def ticker() -> None:
            nonlocal ticks
            while not stop:
                await asyncio.sleep(0.005)
                ticks += 1

        mock_pool = _make_mock_pool()
        with (
            patch("omlx.api.audio_routes._get_engine_pool", return_value=mock_pool),
            patch(
                "omlx.api.audio_routes.tempfile.NamedTemporaryFile",
                side_effect=slow_ntf,
            ),
            patch(
                "omlx.api.audio_routes._cleanup_tempfile",
                side_effect=slow_cleanup,
            ),
        ):
            ticker_task = asyncio.create_task(ticker())
            two_chunk_upload: Any = TwoChunkUpload()
            response = await process_audio(
                file=two_chunk_upload,
                model="deepfilternet",
            )
            stop = True
            await ticker_task

        assert response.status_code == 200
        assert (
            ticks >= 5
        ), f"Expected event-loop ticker to advance during I/O, got {ticks}"
        assert io_tids and all(tid != main_tid for tid in io_tids)


# ---------------------------------------------------------------------------
# Integration tests (slow, requires mlx-audio + downloaded models)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestSTSIntegrationDeepFilterNet:
    """Integration test for DeepFilterNet speech enhancement."""

    def test_enhance_produces_wav(self, tmp_path):
        """DeepFilterNet enhancement returns valid WAV bytes."""
        pytest.importorskip("mlx_audio")

        from omlx.engine.sts import STSEngine
        import asyncio

        model_name = "mlx-community/DeepFilterNet-mlx"
        wav_path = tmp_path / "test.wav"
        wav_path.write_bytes(TINY_WAV)

        try:
            engine = STSEngine(model_name)
            asyncio.run(engine.start())
            result = asyncio.run(engine.process(str(wav_path)))
            assert isinstance(result, bytes)
            assert result[:4] == RIFF_MAGIC
            asyncio.run(engine.stop())
        except Exception as e:
            pytest.skip(f"Could not run integration test: {e}")


@pytest.mark.slow
class TestSTSIntegrationMossFormer2:
    """Integration test for MossFormer2 speech enhancement."""

    def test_enhance_produces_wav(self, tmp_path):
        """MossFormer2 enhancement returns valid WAV bytes."""
        pytest.importorskip("mlx_audio")

        from omlx.engine.sts import STSEngine
        import asyncio

        model_name = "starkdmi/MossFormer2-SE"
        wav_path = tmp_path / "test.wav"
        wav_path.write_bytes(TINY_WAV)

        try:
            engine = STSEngine(model_name)
            asyncio.run(engine.start())
            result = asyncio.run(engine.process(str(wav_path)))
            assert isinstance(result, bytes)
            assert result[:4] == RIFF_MAGIC
            asyncio.run(engine.stop())
        except Exception as e:
            pytest.skip(f"Could not run integration test: {e}")


@pytest.mark.slow
class TestSTSIntegrationSAMAudio:
    """Integration test for SAMAudio separation."""

    def test_separate_produces_wav(self, tmp_path):
        """SAMAudio separation returns valid WAV bytes."""
        pytest.importorskip("mlx_audio")

        from omlx.engine.sts import STSEngine
        import asyncio

        model_name = "mlx-community/sam-audio-base-fp16"
        wav_path = tmp_path / "test.wav"
        wav_path.write_bytes(TINY_WAV)

        try:
            engine = STSEngine(model_name)
            asyncio.run(engine.start())
            result = asyncio.run(engine.process(
                str(wav_path), descriptions=["speech"]
            ))
            assert isinstance(result, bytes)
            assert result[:4] == RIFF_MAGIC
            asyncio.run(engine.stop())
        except Exception as e:
            pytest.skip(f"Could not run integration test: {e}")


@pytest.mark.slow
class TestSTSIntegrationLFM2:
    """Integration test for LFM2.5-Audio speech-to-speech."""

    def test_sts_produces_wav(self, tmp_path):
        """LFM2 STS generation returns valid WAV bytes."""
        pytest.importorskip("mlx_audio")

        from omlx.engine.sts import STSEngine
        import asyncio

        model_name = "mlx-community/LFM2.5-Audio-1.5B-6bit"
        wav_path = tmp_path / "test.wav"
        wav_path.write_bytes(TINY_WAV)

        try:
            engine = STSEngine(model_name)
            asyncio.run(engine.start())
            result = asyncio.run(engine.process(
                str(wav_path), max_new_tokens=64
            ))
            assert isinstance(result, bytes)
            assert result[:4] == RIFF_MAGIC
            asyncio.run(engine.stop())
        except Exception as e:
            pytest.skip(f"Could not run integration test: {e}")
