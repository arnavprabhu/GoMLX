# SPDX-License-Identifier: Apache-2.0
"""
Engine abstraction for oMLX inference.

Provides multiple engine implementations:
- BatchedEngine: Continuous batching for multiple concurrent users
- VLMBatchedEngine: Vision-language model engine with image support
- EmbeddingEngine: Batch embedding generation using mlx-embeddings
- RerankerEngine: Document reranking using SequenceClassification models
- DecisionEngine: Typed decisions for /v1/systemone (Clef, OpenJev, Decision 3.0, d1)

Also re-exports core engine components for backwards compatibility.
"""

from __future__ import annotations

from omlx._lazy import make_lazy_exports

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EngineCore": ("omlx.engine_core", "EngineCore"),
    "AsyncEngineCore": ("omlx.engine_core", "AsyncEngineCore"),
    "EngineConfig": ("omlx.engine_core", "EngineConfig"),
    "BaseEngine": ("omlx.engine.base", "BaseEngine"),
    "BaseNonStreamingEngine": ("omlx.engine.base", "BaseNonStreamingEngine"),
    "GenerationOutput": ("omlx.engine.base", "GenerationOutput"),
    "BatchedEngine": ("omlx.engine.batched", "BatchedEngine"),
    "DecisionEngine": ("omlx.engine.decision", "DecisionEngine"),
    "EmbeddingEngine": ("omlx.engine.embedding", "EmbeddingEngine"),
    "RerankerEngine": ("omlx.engine.reranker", "RerankerEngine"),
    "STTEngine": ("omlx.engine.stt", "STTEngine"),
    "STSEngine": ("omlx.engine.sts", "STSEngine"),
    "TTSEngine": ("omlx.engine.tts", "TTSEngine"),
    "VLMBatchedEngine": ("omlx.engine.vlm", "VLMBatchedEngine"),
}

__all__ = [
    "BaseEngine",
    "BaseNonStreamingEngine",
    "GenerationOutput",
    "BatchedEngine",
    "VLMBatchedEngine",
    "EmbeddingEngine",
    "RerankerEngine",
    "DecisionEngine",
    "STTEngine",
    "STSEngine",
    "TTSEngine",
    # Core engine components
    "EngineCore",
    "AsyncEngineCore",
    "EngineConfig",
]


_lazy_import, __getattr__, __dir__ = make_lazy_exports(
    globals(), _LAZY_EXPORTS, extra_dir=__all__
)
