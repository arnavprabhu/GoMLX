# SPDX-License-Identifier: Apache-2.0
"""
omlx: LLM inference server, optimized for your Mac

This package provides native Apple Silicon GPU acceleration using
Apple's MLX framework and mlx-lm for LLMs.

Features:
- Continuous batching via vLLM-style scheduler
- OpenAI-compatible API server
- Paged KV cache with prefix sharing
- Tiered cache (GPU + paged SSD offloading)
"""

import os
import sys

from omlx._lazy import make_lazy_exports
from omlx._version import __version__

# Apple's Metal driver reads this once, when the process creates its GPU device,
# and relaxes the compute preemption timeout behind ImpactingInteractivity kills.
if sys.platform == "darwin":
    os.environ.setdefault("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1")
    # macOS: unwires an idle process's GPU memory unless MLX renews its residency.
    os.environ.setdefault("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")

_LAZY: dict[str, tuple[str, str]] = {
    "Request": ("omlx.request", "Request"),
    "RequestOutput": ("omlx.request", "RequestOutput"),
    "RequestStatus": ("omlx.request", "RequestStatus"),
    "SamplingParams": ("omlx.request", "SamplingParams"),
    "Scheduler": ("omlx.scheduler", "Scheduler"),
    "SchedulerConfig": ("omlx.scheduler", "SchedulerConfig"),
    "SchedulerOutput": ("omlx.scheduler", "SchedulerOutput"),
    "EngineCore": ("omlx.engine_core", "EngineCore"),
    "AsyncEngineCore": ("omlx.engine_core", "AsyncEngineCore"),
    "EngineConfig": ("omlx.engine_core", "EngineConfig"),
    "BlockAwarePrefixCache": ("omlx.cache.prefix_cache", "BlockAwarePrefixCache"),
    "PagedCacheManager": ("omlx.cache.paged_cache", "PagedCacheManager"),
    "CacheBlock": ("omlx.cache.paged_cache", "CacheBlock"),
    "BlockTable": ("omlx.cache.paged_cache", "BlockTable"),
    "PrefixCacheStats": ("omlx.cache.stats", "PrefixCacheStats"),
    "PagedCacheStats": ("omlx.cache.stats", "PagedCacheStats"),
    "CacheStats": ("omlx.cache.stats", "PagedCacheStats"),
    "get_registry": ("omlx.model_registry", "get_registry"),
    "ModelOwnershipError": ("omlx.model_registry", "ModelOwnershipError"),
}

__all__ = [
    # Request management
    "Request",
    "RequestOutput",
    "RequestStatus",
    "SamplingParams",
    # Scheduler
    "Scheduler",
    "SchedulerConfig",
    "SchedulerOutput",
    # Engine
    "EngineCore",
    "AsyncEngineCore",
    "EngineConfig",
    # Model registry
    "get_registry",
    "ModelOwnershipError",
    # Prefix cache (paged SSD-only)
    "BlockAwarePrefixCache",
    # Paged cache (memory efficiency)
    "PagedCacheManager",
    "CacheBlock",
    "BlockTable",
    "PagedCacheStats",
    "CacheStats",  # Backward compatibility alias
    # Version
    "__version__",
]

_lazy_import, __getattr__, __dir__ = make_lazy_exports(
    globals(), _LAZY, extra_dir=__all__
)
