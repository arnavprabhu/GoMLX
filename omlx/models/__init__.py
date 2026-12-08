# SPDX-License-Identifier: Apache-2.0
"""
MLX Model wrappers for oMLX.

This module provides wrappers around mlx-lm and mlx-embeddings
for integration with oMLX's model execution system.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MLXLanguageModel": ("omlx.models.llm", "MLXLanguageModel"),
    "MLXEmbeddingModel": ("omlx.models.embedding", "MLXEmbeddingModel"),
    "EmbeddingOutput": ("omlx.models.embedding", "EmbeddingOutput"),
}

__all__ = ["MLXLanguageModel", "MLXEmbeddingModel", "EmbeddingOutput"]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
