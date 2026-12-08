# SPDX-License-Identifier: Apache-2.0
"""Keep a single <image> token in Unlimited-OCR prompts that already carry one."""

from __future__ import annotations

import logging
from typing import Any

from .._shared_layers import patch_prompt_utils_get_message_json

logger = logging.getLogger(__name__)

# Config model_type carried by baidu/Unlimited-OCR checkpoints.
_MODEL_TYPE = "unlimited-ocr"

_APPLIED = False


def apply_mlx_vlm_unlimited_ocr_compat_patch() -> bool:
    """Wrap mlx-vlm's get_message_json for Unlimited-OCR prompts."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        import mlx_vlm.prompt_utils as prompt_utils

        _patch_prompt_utils(prompt_utils)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unlimited-OCR mlx-vlm compat patch failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("Unlimited-OCR mlx-vlm compatibility patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


def _build_unlimited_ocr_message(
    prompt_utils: Any,
    model_name: str,
    prompt: Any,
    role: str,
    skip_image_token: bool,
    num_images: int,
):
    if not _is_unlimited_ocr(model_name):
        return None
    content = prompt_utils.extract_text_from_content(prompt)
    if (
        role == "user"
        and not skip_image_token
        and num_images > 0
        and "<image>" not in content
    ):
        content = f"<image>{content}"
    return {"role": role, "content": content}


def _patch_prompt_utils(prompt_utils: Any) -> None:
    patch_prompt_utils_get_message_json(
        prompt_utils, "_omlx_unlimited_ocr_compat", _build_unlimited_ocr_message
    )


def _is_unlimited_ocr(model_name: Any) -> bool:
    return (
        isinstance(model_name, str)
        and model_name.lower().replace("_", "-") == _MODEL_TYPE
    )


__all__ = ["apply_mlx_vlm_unlimited_ocr_compat_patch", "is_applied"]
