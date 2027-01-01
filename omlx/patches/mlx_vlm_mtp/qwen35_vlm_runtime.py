# SPDX-License-Identifier: Apache-2.0
"""Runtime MTP head attachment for the mlx-vlm Qwen3.5 (dense) VLM path."""

from __future__ import annotations

import logging
from typing import Any

from ..mlx_lm_mtp import prompt_priming
from ..mlx_lm_mtp._model_patch import patch_inner_model_capture
from ._qwen35_vlm_shared import (
    patch_text_config as _patch_text_config,
)
from ._qwen35_vlm_shared import (
    patch_vlm_language_model,
    register_mtp_classes,
)
from ._qwen35_vlm_shared import (
    patch_vlm_model_adapter as _patch_vlm_model_adapter,
)

logger = logging.getLogger(__name__)
_APPLIED = False


def apply() -> bool:
    """Apply the mlx-vlm Qwen3.5 (dense) runtime MTP patches. Idempotent."""
    global _APPLIED
    if _APPLIED:
        return True

    try:
        from mlx_vlm.models.qwen3_5 import config as q35_config
        from mlx_vlm.models.qwen3_5 import language as q35_lang
    except Exception as e:
        logger.debug(f"mlx_vlm.qwen3_5 not importable for MTP runtime: {e}")
        return False

    from . import qwen35_verify_attention, qwen35_verify_linear

    qwen35_verify_linear.apply()
    qwen35_verify_attention.apply(q35_lang)
    _patch_text_config(q35_config)
    _register_mtp_classes_for_vlm(q35_lang)
    _patch_vlm_language_model(q35_lang)
    _patch_inner_model_capture(q35_lang)
    _patch_vlm_model_adapter()
    _patch_vlm_outer_model_load_weights()

    _APPLIED = True
    logger.info("mlx-vlm Qwen3.5 (dense) runtime MTP patch applied")
    return True


def _register_mtp_classes_for_vlm(q35_lang: Any) -> None:
    from mlx_vlm.models.qwen3_5.language import create_attention_mask

    register_mtp_classes(
        q35_lang,
        attention_cls=q35_lang.Qwen3_5Attention,
        mlp_factory=lambda args: q35_lang.Qwen3_5MLP(
            args.hidden_size, args.intermediate_size
        ),
        create_attention_mask=create_attention_mask,
    )


def _patch_vlm_language_model(q35_lang: Any) -> None:
    patch_vlm_language_model(q35_lang, guard_subclass=True)


def _patch_vlm_outer_model_load_weights() -> None:
    try:
        from mlx_vlm.models import qwen3_5 as q35_outer
    except Exception as e:
        logger.debug(f"mlx_vlm outer qwen3_5 not importable: {e}")
        return

    cls = q35_outer.Model
    if getattr(cls, "_omlx_mtp_norm_repair_patched", False):
        return

    own_load_weights = cls.__dict__.get("load_weights")

    def load_weights(self, weights, strict=True):
        from ..mlx_lm_mtp.norm_repair import repair_legacy_head_norms

        weights = _remap_root_mtp_weights(self, weights)
        try:
            weights, _ = repair_legacy_head_norms(weights)
        except Exception:
            logger.warning("MTP head-norm repair failed", exc_info=True)
        if own_load_weights is not None:
            return own_load_weights(self, weights, strict=strict)
        return super(cls, self).load_weights(weights, strict=strict)

    cls.load_weights = load_weights
    cls._omlx_mtp_norm_repair_patched = True


def _remap_root_mtp_weights(model: Any, weights: Any) -> Any:
    language_model = getattr(model, "language_model", None)
    if language_model is None or getattr(language_model, "mtp", None) is None:
        return weights
    if not isinstance(weights, list):
        return weights

    keys = {key for key, _ in weights if isinstance(key, str)}
    remapped = []
    remapped_count = 0
    for key, value in weights:
        if isinstance(key, str) and key.startswith("mtp."):
            target = "language_model." + key
            if target in keys:
                raise ValueError(
                    "Checkpoint contains both root and canonical MTP weights: "
                    f"{key!r} and {target!r}"
                )
            key = target
            remapped_count += 1
        remapped.append((key, value))

    if not remapped_count:
        return weights
    logger.info(
        "Remapped %d root mtp.* weight(s) to language_model.mtp.*", remapped_count
    )
    return remapped


def _extract_qwen35_call_args(args: tuple[Any, ...], kwargs: dict[str, Any]):
    inputs = args[0] if len(args) > 0 else kwargs.get("inputs")
    inputs_embeds = args[1] if len(args) > 1 else kwargs.get("inputs_embeds")
    cache = args[3] if len(args) > 3 else kwargs.get("cache")
    extra_positional = len(args) > 4
    return inputs, inputs_embeds, cache, extra_positional


def _patch_inner_model_capture(q35_lang: Any) -> None:
    def _should_capture(
        _model: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> bool:
        _, inputs_embeds, cache, extra_positional = _extract_qwen35_call_args(
            args, kwargs
        )
        return (
            inputs_embeds is None
            and cache is not None
            and not extra_positional
            and kwargs.get("capture_layer_ids") is None
            and kwargs.get("hidden_sink") is None
            and kwargs.get("gdn_sink") is None
        )

    def _capture(
        host: Any, out: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        inputs, _, cache, _ = _extract_qwen35_call_args(args, kwargs)
        prompt_priming.maybe_capture(host, inputs, out, cache)

    patch_inner_model_capture(
        q35_lang.Qwen3_5Model,
        predicate=_should_capture,
        capture_fn=_capture,
        log=logger,
    )
