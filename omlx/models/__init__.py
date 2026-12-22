# SPDX-License-Identifier: Apache-2.0
"""
MLX Model wrappers for oMLX.

This module provides wrappers around mlx-embeddings
for integration with oMLX's model execution system.
"""

from __future__ import annotations

from omlx._lazy import make_lazy_exports

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MLXEmbeddingModel": ("omlx.models.embedding", "MLXEmbeddingModel"),
    "EmbeddingOutput": ("omlx.models.embedding", "EmbeddingOutput"),
}

__all__ = ["MLXEmbeddingModel", "EmbeddingOutput"]


_lazy_import, __getattr__, __dir__ = make_lazy_exports(
    globals(), _LAZY_EXPORTS, extra_dir=__all__
)
