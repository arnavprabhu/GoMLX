# SPDX-License-Identifier: Apache-2.0
"""Patch mlx-vlm's Qwen3.5 MoE ``Model.sanitize`` to preserve MTP weights."""

from __future__ import annotations

import logging

from ._qwen35_vlm_shared import sanitize_qwen35_vlm_weights

logger = logging.getLogger(__name__)
_APPLIED = False


def apply() -> bool:
    global _APPLIED
    if _APPLIED:
        return True

    try:
        from mlx_vlm.models.qwen3_5_moe import qwen3_5_moe as q35moevlm
    except Exception as e:
        logger.debug(f"mlx_vlm qwen3_5_moe not importable: {e}")
        return False

    cls = q35moevlm.Model
    if cls.__dict__.get("_omlx_mtp_vlm_patched", False):
        _APPLIED = True
        return True

    def sanitize(self, weights):
        return sanitize_qwen35_vlm_weights(self, weights, is_moe=True)

    cls.sanitize = sanitize
    cls._omlx_mtp_vlm_patched = True
    _APPLIED = True
    logger.info("Patched mlx_vlm.models.qwen3_5_moe.Model.sanitize for MTP")
    return True
