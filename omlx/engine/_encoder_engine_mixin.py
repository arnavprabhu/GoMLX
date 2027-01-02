# SPDX-License-Identifier: Apache-2.0
"""
Encoder engine dispatch base shared by RerankerEngine and EmbeddingEngine.

Inherits dual-backend executor selection, processor access, model info
delegation, and non-streaming lifecycle behavior from
``_DualBackendNonStreamingEngineBase``, and adds shared ``start()`` model
loading.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .base import _DualBackendNonStreamingEngineBase

logger = logging.getLogger(__name__)


class EncoderEngineDispatchMixin(_DualBackendNonStreamingEngineBase):
    """Shared encoder model loading for RerankerEngine and EmbeddingEngine."""

    _engine_label: str = "encoder"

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
