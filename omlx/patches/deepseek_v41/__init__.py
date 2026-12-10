# SPDX-License-Identifier: MIT
"""DeepSeek V4.1 reference port for oMLX's pinned mlx-vlm runtime."""

import logging

from .._shared_layers import register_module_alias

logger = logging.getLogger(__name__)


def apply_patch():
    import mlx_lm.models.cache as caches

    from omlx.cache.type_handlers import CacheType
    from omlx.cache.type_registry import CacheTypeRegistry

    from . import model
    from .cache import DeepseekV41Cache, DeepseekV41CacheHandler

    # Overwrite any pre-imported upstream module so import order never disables
    # this stack silently.
    register_module_alias("mlx_vlm.models.deepseek_v41", model, warn_replace=True)
    caches.DeepseekV41Cache = DeepseekV41Cache
    CacheTypeRegistry.register(DeepseekV41CacheHandler())
    CacheTypeRegistry._class_name_map["DeepseekV41Cache"] = CacheType.DEEPSEEK_V41
