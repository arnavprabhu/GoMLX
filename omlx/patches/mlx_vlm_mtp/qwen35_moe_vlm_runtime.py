# SPDX-License-Identifier: Apache-2.0
"""Runtime MTP head attachment for the mlx-vlm Qwen3.5-MoE VLM path."""

from __future__ import annotations

import logging
from typing import Any

from ._qwen35_vlm_shared import (
    patch_text_config as _patch_text_config,
    patch_vlm_model_adapter as _patch_vlm_model_adapter,
    patch_vlm_language_model,
    register_mtp_classes,
    sanitize_qwen35_vlm_weights,
)

logger = logging.getLogger(__name__)
_APPLIED = False


def apply() -> bool:
    """Apply the mlx-vlm Qwen3.5-MoE runtime MTP patches. Idempotent."""
    global _APPLIED
    if _APPLIED:
        return True

    try:
        from mlx_vlm.models.qwen3_5_moe import config as q35moe_config
        from mlx_vlm.models.qwen3_5_moe import language as q35moe_lang
        from mlx_vlm.models.qwen3_5_moe import qwen3_5_moe as q35moe_outer
    except Exception as e:
        logger.debug(f"mlx_vlm.qwen3_5_moe not importable for MTP runtime: {e}")
        return False

    from mlx_vlm.models.qwen3_5 import language as q35_lang

    from . import qwen35_verify_attention, qwen35_verify_linear

    qwen35_verify_linear.apply()
    qwen35_verify_attention.apply(q35_lang)
    _patch_text_config(q35moe_config)
    _register_mtp_classes_for_vlm(q35moe_lang)
    _patch_vlm_language_model(q35moe_lang)
    _patch_vlm_outer_model_sanitize(q35moe_outer)
    _patch_vlm_model_adapter()

    _APPLIED = True
    logger.info("mlx-vlm Qwen3.5-MoE runtime MTP patch applied")
    return True


def _register_mtp_classes_for_vlm(q35moe_lang: Any) -> None:
    from mlx_vlm.models.qwen3_5.language import (
        Qwen3_5Attention,
        Qwen3_5MLP,
        create_attention_mask,
    )

    SparseMoeBlock = q35moe_lang.Qwen3_5MoeSparseMoeBlock

    def mlp_factory(args):
        if int(getattr(args, "num_experts", 0) or 0) > 0:
            return SparseMoeBlock(args)
        return Qwen3_5MLP(args.hidden_size, args.intermediate_size)

    register_mtp_classes(
        q35moe_lang,
        attention_cls=Qwen3_5Attention,
        mlp_factory=mlp_factory,
        create_attention_mask=create_attention_mask,
    )


def _patch_vlm_language_model(q35moe_lang: Any) -> None:
    patch_vlm_language_model(q35moe_lang, guard_subclass=False)


def _patch_vlm_outer_model_sanitize(q35moe_outer: Any) -> None:
    cls = q35moe_outer.Model
    if "_omlx_mtp_runtime_sanitize_patched" in cls.__dict__:
        return

    def sanitize(self, weights):
        return sanitize_qwen35_vlm_weights(self, weights, is_moe=True)

    cls.sanitize = sanitize
    cls._omlx_mtp_runtime_sanitize_patched = True
