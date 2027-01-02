# SPDX-License-Identifier: Apache-2.0
"""Unit tests for _NonStreamingEngineBase and _DualBackendNonStreamingEngineBase."""

from __future__ import annotations

import asyncio
import gc
import logging
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import omlx.engine as engine_pkg
from omlx.engine.base import (
    BaseNonStreamingEngine,
    _DualBackendNonStreamingEngineBase,
    _NonStreamingEngineBase,
)


class _DummyNonStreamingEngine(_NonStreamingEngineBase):
    _engine_label = "dummy"

    def __init__(self, model_name: str = "dummy-model", model: Any = None) -> None:
        super().__init__()
        self._model_name = model_name
        self._model = model
        self.events: list[str] = []

    async def start(self) -> None:
        if self._model is None:
            self._model = object()

    async def _before_model_clear(
        self, model: Any, loop: asyncio.AbstractEventLoop
    ) -> None:
        assert self._model is model
        self.events.append("before_clear")

    async def _after_model_clear(
        self, model: Any, loop: asyncio.AbstractEventLoop
    ) -> None:
        assert self._model is None
        self.events.append("after_clear")


class _NoCacheClearEngine(_DummyNonStreamingEngine):
    _engine_label = "nocache"
    _clear_mlx_cache_on_stop = False


class _DualBackendDummy(_DualBackendNonStreamingEngineBase):
    _engine_label = "dual"

    def __init__(self, model_name: str, transformers: bool = False) -> None:
        super().__init__()
        self._model_name = model_name
        self._transformers = transformers
        self._model: Any = None

    async def start(self) -> None:
        pass


class TestNonStreamingEngineBaseContract:
    """Verify hierarchy, exports, and ABC contracts."""

    def test_private_bases_not_exported_in_engine_package(self) -> None:
        assert "_NonStreamingEngineBase" not in engine_pkg.__all__
        assert "_DualBackendNonStreamingEngineBase" not in engine_pkg.__all__
        assert not hasattr(engine_pkg, "_NonStreamingEngineBase")
        assert not hasattr(engine_pkg, "_DualBackendNonStreamingEngineBase")

    def test_base_non_streaming_engine_abstract_methods_unchanged(self) -> None:
        abstract_methods = {
            name
            for name in dir(BaseNonStreamingEngine)
            if not name.startswith("_")
            and getattr(
                getattr(BaseNonStreamingEngine, name), "__isabstractmethod__", False
            )
        }
        assert abstract_methods == {"model_name", "start", "stop", "get_stats"}

    def test_all_six_engines_inherit_expected_bases(self) -> None:
        from omlx.engine.decision import DecisionEngine
        from omlx.engine.embedding import EmbeddingEngine
        from omlx.engine.reranker import RerankerEngine
        from omlx.engine.sts import STSEngine
        from omlx.engine.stt import STTEngine
        from omlx.engine.tts import TTSEngine

        all_engines = (
            DecisionEngine,
            EmbeddingEngine,
            RerankerEngine,
            STSEngine,
            STTEngine,
            TTSEngine,
        )
        for cls in all_engines:
            assert issubclass(cls, _NonStreamingEngineBase)
            assert issubclass(cls, BaseNonStreamingEngine)

        for cls in (EmbeddingEngine, RerankerEngine):
            assert issubclass(cls, _DualBackendNonStreamingEngineBase)
            assert cls._executor is _DualBackendNonStreamingEngineBase._executor
            assert cls.processor is _DualBackendNonStreamingEngineBase.processor
            assert (
                cls.get_model_info is _DualBackendNonStreamingEngineBase.get_model_info
            )


class TestNonStreamingEngineBaseBehavior:
    """Verify stop(), hooks, GC order, cache clearing, stats, and repr."""

    def test_get_stats_and_repr(self) -> None:
        engine = _DummyNonStreamingEngine("test-model")
        assert engine.model_name == "test-model"
        assert engine.get_stats() == {"model_name": "test-model", "loaded": False}
        assert (
            repr(engine) == "<_DummyNonStreamingEngine model=test-model status=stopped>"
        )

        engine._model = object()
        assert engine.get_stats() == {"model_name": "test-model", "loaded": True}
        assert (
            repr(engine) == "<_DummyNonStreamingEngine model=test-model status=running>"
        )

    def test_stop_noop_when_not_loaded(self) -> None:
        engine = _DummyNonStreamingEngine("test-model")
        with (
            patch("omlx.engine.base.gc.collect") as mock_gc,
            patch("omlx.engine.base.mx") as mock_mx,
        ):
            asyncio.run(engine.stop())

        assert engine.events == []
        mock_gc.assert_not_called()
        mock_mx.synchronize.assert_not_called()
        mock_mx.clear_cache.assert_not_called()

    def test_stop_hook_order_del_before_gc_and_mlx_cache_clear(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _TrackableModel:
            pass

        model_obj = _TrackableModel()
        model_ref = weakref.ref(model_obj)
        engine = _DummyNonStreamingEngine("test-model", model=model_obj)
        del model_obj

        events = engine.events

        real_gc_collect = gc.collect

        def _gc_spy() -> int:
            # Local `model` reference in stop() must already be deleted before gc.collect().
            assert model_ref() is None
            events.append("gc_collect")
            return real_gc_collect()

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            caplog.at_level(logging.INFO, logger="omlx.engine.base"),
            patch("omlx.engine.base.gc.collect", side_effect=_gc_spy),
            patch("omlx.engine.base.mx") as mock_mx,
            patch("omlx.engine_core.get_mlx_executor", return_value=executor),
        ):
            mock_mx.synchronize.side_effect = lambda: events.append("mx_sync")
            mock_mx.clear_cache.side_effect = lambda: events.append("mx_clear")
            asyncio.run(engine.stop())

        assert engine._model is None
        assert events == [
            "before_clear",
            "after_clear",
            "gc_collect",
            "mx_sync",
            "mx_clear",
        ]
        assert "Stopping dummy engine: test-model" in caplog.text
        assert "Dummy engine stopped: test-model" in caplog.text

    def test_stop_skips_mlx_cache_clear_when_flag_false(self) -> None:
        engine = _NoCacheClearEngine("test-model", model=object())
        with (
            patch("omlx.engine.base.gc.collect") as mock_gc,
            patch("omlx.engine.base.mx") as mock_mx,
        ):
            asyncio.run(engine.stop())

        assert engine._model is None
        assert engine.events == ["before_clear", "after_clear"]
        mock_gc.assert_called_once()
        mock_mx.synchronize.assert_not_called()
        mock_mx.clear_cache.assert_not_called()

    def test_dual_backend_helpers(self) -> None:
        mlx_exec = MagicMock()
        torch_exec = MagicMock()
        mlx_engine = _DualBackendDummy("m-mlx", transformers=False)
        torch_engine = _DualBackendDummy("m-torch", transformers=True)

        with (
            patch("omlx.engine_core.get_mlx_executor", return_value=mlx_exec),
            patch("omlx.engine_core.get_torch_executor", return_value=torch_exec),
        ):
            assert mlx_engine._executor() is mlx_exec
            assert torch_engine._executor() is torch_exec

        assert mlx_engine.processor is None
        assert mlx_engine.get_model_info() == {"loaded": False, "model_name": "m-mlx"}

        mock_model = MagicMock()
        mock_model.processor = "fake-proc"
        mock_model.get_model_info.return_value = {"loaded": True, "model_name": "m-mlx"}
        mlx_engine._model = mock_model
        assert mlx_engine.processor == "fake-proc"
        assert mlx_engine.get_model_info() == {"loaded": True, "model_name": "m-mlx"}


class TestConcreteNonStreamingEnginesStopAndRepr:
    """Verify exact per-engine shutdown hooks, cache flags, stats, and repr."""

    def test_decision_engine_stop_closes_model_and_clears_cache(self) -> None:
        from omlx.engine.decision import DecisionEngine

        engine = DecisionEngine("decision-model")
        mock_model = MagicMock()
        engine._model = mock_model
        engine._kind = "clef"
        assert isinstance(engine, BaseNonStreamingEngine)
        assert engine.get_stats() == {
            "model_name": "decision-model",
            "loaded": True,
            "decision_kind": "clef",
        }
        assert repr(engine) == "<DecisionEngine model=decision-model status=running>"

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch("omlx.engine.decision.get_mlx_executor", return_value=executor),
            patch("omlx.engine_core.get_mlx_executor", return_value=executor),
            patch("omlx.engine.base.mx") as mock_mx,
        ):
            asyncio.run(engine.stop())

        mock_model.close.assert_called_once()
        mock_mx.synchronize.assert_called_once()
        mock_mx.clear_cache.assert_called_once()
        assert engine._model is None

    def test_embedding_engine_stop_closes_model_and_skips_mlx_cache_clear(self) -> None:
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine("embed-model", batch_size=8)
        mock_model = MagicMock()
        mock_model.hidden_size = 768
        engine._model = mock_model
        assert engine.get_stats() == {
            "model_name": "embed-model",
            "loaded": True,
            "hidden_size": 768,
            "batch_size": 8,
        }
        assert repr(engine) == "<EmbeddingEngine model=embed-model status=running>"

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch("omlx.engine_core.get_mlx_executor", return_value=executor),
            patch("omlx.engine.base.mx") as mock_mx,
        ):
            asyncio.run(engine.stop())

        mock_model.close.assert_called_once()
        mock_mx.synchronize.assert_not_called()
        mock_mx.clear_cache.assert_not_called()
        assert engine._model is None

    def test_reranker_engine_stop_guards_close_and_clears_cache(self) -> None:
        from omlx.engine.reranker import RerankerEngine

        engine = RerankerEngine("rerank-model")
        # Model without callable close attribute should not raise.
        engine._model = type("_NoCloseModel", (), {"close": "not-callable"})()
        assert repr(engine) == "<RerankerEngine model=rerank-model status=running>"

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch("omlx.engine_core.get_mlx_executor", return_value=executor),
            patch("omlx.engine.base.mx") as mock_mx,
        ):
            asyncio.run(engine.stop())

        mock_mx.synchronize.assert_called_once()
        mock_mx.clear_cache.assert_called_once()
        assert engine._model is None

        # Model with callable close should invoke close on self._executor().
        mock_model = MagicMock()
        engine._model = mock_model
        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch("omlx.engine_core.get_mlx_executor", return_value=executor),
            patch("omlx.engine.base.mx") as mock_mx,
        ):
            asyncio.run(engine.stop())

        mock_model.close.assert_called_once()
        mock_mx.synchronize.assert_called_once()
        mock_mx.clear_cache.assert_called_once()

    def test_tts_engine_stop_clears_model_before_release_ming3_state(self) -> None:
        from omlx.engine.tts import TTSEngine

        engine = TTSEngine("tts-model")
        sentinel_model = object()
        engine._model = sentinel_model
        observed: list[tuple[Any, Any]] = []

        def _fake_release(model: Any) -> None:
            observed.append((model, engine._model))

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch("omlx.engine_core.get_mlx_executor", return_value=executor),
            patch(
                "omlx.patches.mlx_audio_ming3.release_ming3_state",
                side_effect=_fake_release,
            ),
            patch("omlx.engine.base.mx") as mock_mx,
        ):
            asyncio.run(engine.stop())

        assert observed == [(sentinel_model, None)]
        mock_mx.synchronize.assert_called_once()
        mock_mx.clear_cache.assert_called_once()
        assert repr(engine) == "<TTSEngine model=tts-model status=stopped>"

    def test_sts_and_stt_stop_logs_and_repr(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from omlx.engine.sts import STSEngine
        from omlx.engine.stt import STTEngine

        sts = STSEngine("mlx-community/DeepFilterNet-mlx")
        sts._model = object()
        assert (
            repr(sts)
            == "<STSEngine model=mlx-community/DeepFilterNet-mlx family=deepfilternet running>"
        )
        assert sts.get_stats() == {
            "model_name": "mlx-community/DeepFilterNet-mlx",
            "loaded": True,
            "family": "deepfilternet",
        }

        stt = STTEngine("whisper-model")
        stt._model = object()
        assert repr(stt) == "<STTEngine model=whisper-model status=running>"
        assert stt.get_stats() == {"model_name": "whisper-model", "loaded": True}

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            caplog.at_level(logging.INFO, logger="omlx.engine.base"),
            patch("omlx.engine_core.get_mlx_executor", return_value=executor),
            patch("omlx.engine.base.mx") as mock_mx,
        ):
            asyncio.run(sts.stop())
            asyncio.run(stt.stop())

        assert mock_mx.synchronize.call_count == 2
        assert mock_mx.clear_cache.call_count == 2
        assert "Stopping STS engine: mlx-community/DeepFilterNet-mlx" in caplog.text
        assert "STS engine stopped: mlx-community/DeepFilterNet-mlx" in caplog.text
        assert "Stopping STT engine: whisper-model" in caplog.text
        assert "STT engine stopped: whisper-model" in caplog.text
        assert (
            repr(sts)
            == "<STSEngine model=mlx-community/DeepFilterNet-mlx family=deepfilternet stopped>"
        )
        assert repr(stt) == "<STTEngine model=whisper-model status=stopped>"
