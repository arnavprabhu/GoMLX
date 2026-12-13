# SPDX-License-Identifier: Apache-2.0
"""Register the Muse Spark processor and chat prompt format with mlx-vlm."""

from __future__ import annotations

import logging
import types
from typing import Any

from .._shared_layers import register_module_alias

logger = logging.getLogger(__name__)

_MODEL_TYPE = "muse_spark"
_APPLIED = False


def apply_mlx_vlm_muse_spark_compat_patch() -> bool:
    """Install the processor-only ``mlx_vlm.models.muse_spark`` shim and prompt format."""
    global _APPLIED
    if _APPLIED:
        return False

    from ..mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )
    from ..mlx_vlm_muse_glimmer_compat import is_applied as glimmer_applied

    apply_mlx_vlm_muse_glimmer_compat_patch()
    if not glimmer_applied():
        raise RuntimeError(
            "Muse Spark needs the Muse Glimmer mlx-vlm compatibility patch."
        )

    import mlx_vlm.prompt_utils as prompt_utils
    from mlx_vlm.models.base import install_auto_processor_patch
    from mlx_vlm.models.muse_glimmer.processing_muse_glimmer import (
        MuseGlimmerProcessor,
    )

    class MuseSparkProcessor(MuseGlimmerProcessor):
        def __call__(self, images=None, text=None, videos=None, audio=None, **kwargs):
            if videos is not None or audio is not None:
                raise ValueError("Muse Spark video and audio inputs are not supported.")
            return super().__call__(images=images, text=text, **kwargs)

    install_auto_processor_patch(_MODEL_TYPE, MuseSparkProcessor)

    proc_mod = types.ModuleType("mlx_vlm.models.muse_spark.processing_muse_spark")
    proc_mod.MuseSparkProcessor = MuseSparkProcessor
    pkg_mod = types.ModuleType("mlx_vlm.models.muse_spark")
    pkg_mod.__path__ = []
    pkg_mod.processing_muse_spark = proc_mod
    pkg_mod.MuseSparkProcessor = MuseSparkProcessor
    pkg_mod.__all__ = ["MuseSparkProcessor"]
    register_module_alias("mlx_vlm.models.muse_spark", pkg_mod)
    register_module_alias("mlx_vlm.models.muse_spark.processing_muse_spark", proc_mod)

    _register_prompt_format(prompt_utils)

    _APPLIED = True
    logger.info("Muse Spark mlx-vlm compatibility patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


def _register_prompt_format(prompt_utils: Any) -> None:
    model_config = getattr(prompt_utils, "MODEL_CONFIG", None)
    message_format = getattr(prompt_utils, "MessageFormat", None)
    if isinstance(model_config, dict) and message_format is not None:
        model_config.setdefault(_MODEL_TYPE, message_format.LIST_WITH_IMAGE_FIRST)


__all__ = ["apply_mlx_vlm_muse_spark_compat_patch", "is_applied"]
