# SPDX-License-Identifier: Apache-2.0
"""
Non-lifecycle dispatch mixin shared by RerankerEngine and EmbeddingEngine.

Provides executor selection, processor access, model info delegation, and
shared executor model loading inside start() without touching
BaseNonStreamingEngine lifecycle methods (model_name, stop, get_stats, __repr__).
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import Executor
from typing import Any

from ..engine_core import get_mlx_executor, get_torch_executor

logger = logging.getLogger(__name__)


class EncoderEngineDispatchMixin:
    """Shared non-lifecycle dispatch helpers for encoder-backed engines."""

    _engine_label: str = "encoder"
    _model_name: str
    _transformers: bool
    _model: Any

    def _executor(self) -> Executor:
        return get_torch_executor() if self._transformers else get_mlx_executor()

    @property
    def processor(self) -> Any:
        """Get the processor/tokenizer."""
        return self._model.processor if self._model else None

    def _create_model(self) -> Any:
        """Instantiate the underlying model wrapper for start()."""
        raise NotImplementedError

    async def start(self) -> None:
        """Start the engine (load model if not loaded).

        Model loading runs on the global MLX executor to avoid Metal
        command buffer races with concurrent BatchGenerator steps.
        """
        if self._model is not None:
            return

        logger.info(f"Starting {self._engine_label} engine: {self._model_name}")
        self._model = self._create_model()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor(), self._model.load)
        logger.info(
            f"{self._engine_label.capitalize()} engine started: {self._model_name}"
        )

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the loaded model."""
        if self._model is None:
            return {"loaded": False, "model_name": self._model_name}
        info: dict[str, Any] = self._model.get_model_info()
        return info
