# SPDX-License-Identifier: Apache-2.0
"""Register oMLX Muse Glimmer patches against upstream mlx-vlm."""

from __future__ import annotations

import importlib
import logging
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_TYPE = "muse_glimmer"
_APPLIED = False


def apply_mlx_vlm_muse_glimmer_compat_patch() -> bool:
    """Attach oMLX's ``Model.encode_image`` and prompt format to ``muse_glimmer``."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        import mlx_vlm.prompt_utils as prompt_utils

        module = importlib.import_module(f"mlx_vlm.models.{_MODEL_TYPE}")
        model_cls = module.Model
        if not hasattr(model_cls, "encode_image"):

            def encode_image(self, pixel_values, image_grid_thw=None, **kwargs):
                return self._encode_image(pixel_values, image_grid_thw=image_grid_thw)

            model_cls.encode_image = encode_image

        _register_prompt_format(prompt_utils)
    except Exception as exc:
        logger.debug("Muse Glimmer mlx-vlm compat patch failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("Muse Glimmer mlx-vlm compatibility patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


def _register_prompt_format(prompt_utils: Any) -> None:
    model_config = getattr(prompt_utils, "MODEL_CONFIG", None)
    message_format = getattr(prompt_utils, "MessageFormat", None)
    if isinstance(model_config, dict) and message_format is not None:
        placeholder = getattr(message_format, "LIST_WITH_IMAGE_FIRST", None)
        if placeholder is not None:
            model_config.setdefault(_MODEL_TYPE, placeholder)


__all__ = ["apply_mlx_vlm_muse_glimmer_compat_patch", "is_applied"]
