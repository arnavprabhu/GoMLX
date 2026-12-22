# SPDX-License-Identifier: Apache-2.0
"""
Hybrid cache configuration for models with mixed cache types.

This module provides configuration classes for models that use different
cache types across layers (e.g., Qwen3-Next with ArraysCache + KVCache).
"""

import logging
from dataclasses import dataclass, field
from typing import Any, List

from .type_handlers import CacheType
from .type_registry import CacheTypeRegistry

logger = logging.getLogger(__name__)


@dataclass
class LayerCacheConfig:
    """Configuration for a single layer's cache.

    Attributes:
        layer_idx: Index of the layer
        cache_type: Type of cache used by this layer
        supports_block_slicing: Whether this layer's cache can be block-sliced
        class_name: Original mlx-lm class name
    """

    layer_idx: int
    cache_type: CacheType
    supports_block_slicing: bool
    class_name: str = ""


@dataclass
class ModelCacheConfig:
    """Cache configuration for an entire model.

    Contains per-layer cache type information and model-level metadata.
    This is used to properly handle hybrid models that mix different
    cache types (e.g., KVCache + ArraysCache).

    Attributes:
        model_name: Name of the model
        num_layers: Total number of layers
        layer_configs: Per-layer cache configurations
        is_hybrid: True if model uses multiple cache types
        sliceable_layer_count: Number of layers that support block slicing
    """

    model_name: str = ""
    num_layers: int = 0
    layer_configs: List[LayerCacheConfig] = field(default_factory=list)
    is_hybrid: bool = False
    sliceable_layer_count: int = 0

    @classmethod
    def from_cache_list(
        cls,
        cache_list: List[Any],
        model_name: str = "",
    ) -> "ModelCacheConfig":
        """Create configuration from mlx-lm cache list.

        Args:
            cache_list: List of cache objects from model.make_cache()
            model_name: Optional model name for identification

        Returns:
            ModelCacheConfig with per-layer type information
        """
        if not cache_list:
            return cls(model_name=model_name)

        layer_configs = []
        cache_types_seen = set()
        sliceable_count = 0

        for idx, cache_obj in enumerate(cache_list):
            cache_type = CacheTypeRegistry.detect_cache_type(cache_obj)
            handler = CacheTypeRegistry.get_handler(cache_type)
            class_name = type(cache_obj).__name__

            cache_types_seen.add(cache_type)
            if handler.supports_block_slicing:
                sliceable_count += 1

            layer_configs.append(
                LayerCacheConfig(
                    layer_idx=idx,
                    cache_type=cache_type,
                    supports_block_slicing=handler.supports_block_slicing,
                    class_name=class_name,
                )
            )

        return cls(
            model_name=model_name,
            num_layers=len(cache_list),
            layer_configs=layer_configs,
            is_hybrid=len(cache_types_seen) > 1,
            sliceable_layer_count=sliceable_count,
        )

    @classmethod
    def from_type_list(
        cls,
        cache_types: List[str],
        model_name: str = "",
    ) -> "ModelCacheConfig":
        """Create configuration from list of type names.

        Useful for reconstructing config from serialized metadata.

        Args:
            cache_types: List of cache type names (e.g., ["KVCache", "ArraysCache"])
            model_name: Optional model name

        Returns:
            ModelCacheConfig
        """
        if not cache_types:
            return cls(model_name=model_name)

        layer_configs = []
        cache_types_seen = set()
        sliceable_count = 0

        for idx, type_name in enumerate(cache_types):
            handler = CacheTypeRegistry.get_handler_by_class_name(type_name)
            cache_type = handler.cache_type

            cache_types_seen.add(cache_type)
            if handler.supports_block_slicing:
                sliceable_count += 1

            layer_configs.append(
                LayerCacheConfig(
                    layer_idx=idx,
                    cache_type=cache_type,
                    supports_block_slicing=handler.supports_block_slicing,
                    class_name=type_name,
                )
            )

        return cls(
            model_name=model_name,
            num_layers=len(cache_types),
            layer_configs=layer_configs,
            is_hybrid=len(cache_types_seen) > 1,
            sliceable_layer_count=sliceable_count,
        )

    def get_type_names(self) -> List[str]:
        """Get list of cache type names for serialization.

        Returns:
            List of class name strings
        """
        return [cfg.class_name for cfg in self.layer_configs]

    def __repr__(self) -> str:
        types = [cfg.class_name for cfg in self.layer_configs[:5]]
        if len(self.layer_configs) > 5:
            types.append(f"... +{len(self.layer_configs) - 5} more")
        return (
            f"ModelCacheConfig(model='{self.model_name}', "
            f"layers={self.num_layers}, "
            f"hybrid={self.is_hybrid}, "
            f"types={types})"
        )


def create_default_kvcache_config(num_layers: int, model_name: str = "") -> ModelCacheConfig:
    """Create a default KVCache-only configuration.

    Convenience function for models that use only KVCache.

    Args:
        num_layers: Number of model layers
        model_name: Optional model name

    Returns:
        ModelCacheConfig with all KVCache layers
    """
    layer_configs = [
        LayerCacheConfig(
            layer_idx=idx,
            cache_type=CacheType.KVCACHE,
            supports_block_slicing=True,
            class_name="KVCache",
        )
        for idx in range(num_layers)
    ]

    return ModelCacheConfig(
        model_name=model_name,
        num_layers=num_layers,
        layer_configs=layer_configs,
        is_hybrid=False,
        sliceable_layer_count=num_layers,
    )
