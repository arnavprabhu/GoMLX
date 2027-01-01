# SPDX-License-Identifier: Apache-2.0
"""Register oMLX Muse Glimmer patches against upstream mlx-vlm."""

from __future__ import annotations

import importlib
import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_TYPE = "muse_glimmer"
_APPLIED = False

_BF16_ONLY_PREFIXES = (
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
)

_NESTED_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.perception_emb_norm.",
)


def apply_mlx_vlm_muse_glimmer_compat_patch() -> bool:
    """Attach oMLX's Muse Glimmer runtime patches against upstream mlx-vlm."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        import mlx_vlm.prompt_utils as prompt_utils

        module: Any = importlib.import_module(f"mlx_vlm.models.{_MODEL_TYPE}")
        muse_mod: Any = importlib.import_module(
            f"mlx_vlm.models.{_MODEL_TYPE}.muse_glimmer"
        )
        model_cls: Any = module.Model
        if not hasattr(model_cls, "encode_image"):

            def encode_image(self, pixel_values, image_grid_thw=None, **kwargs):
                return self._encode_image(pixel_values, image_grid_thw=image_grid_thw)

            model_cls.encode_image = encode_image

        _patch_model_runtime(muse_mod, model_cls)

        proc_module: Any = importlib.import_module(
            f"mlx_vlm.models.{_MODEL_TYPE}.processing_muse_glimmer"
        )
        _patch_processor_add_special_tokens(proc_module)

        config_module = importlib.import_module(f"mlx_vlm.models.{_MODEL_TYPE}.config")
        vision_module = importlib.import_module(f"mlx_vlm.models.{_MODEL_TYPE}.vision")
        _patch_use_ij_pos_encoding(config_module, vision_module)

        _register_prompt_format(prompt_utils)
    except Exception as exc:
        logger.debug("Muse Glimmer mlx-vlm compat patch failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("Muse Glimmer mlx-vlm compatibility patch applied")
    return True


def _patch_model_runtime(muse_mod: Any, model_cls: Any) -> None:
    """Patch bf16_only_prefixes, row-wise masked_scatter, and text-only sanitize."""
    from ..mlx_vlm_masked_scatter import masked_scatter

    if not getattr(model_cls, "bf16_only_prefixes", None):
        model_cls.bf16_only_prefixes = _BF16_ONLY_PREFIXES

    muse_mod.masked_scatter = masked_scatter

    if not getattr(model_cls, "_omlx_sanitize_patched", False):

        def _sanitize(self, weights):
            sanitized = {}
            for key, value in weights.items():
                if "rotary_emb.inv_freq" in key:
                    continue
                if key.startswith("model.language_model."):
                    key = key.replace(
                        "model.language_model.", "language_model.model.", 1
                    )
                elif key.startswith(_NESTED_VISION_PREFIXES):
                    key = key[len("model.") :]
                elif key.startswith(("model.", "lm_head.")):
                    key = "language_model." + key
                sanitized[key] = value
            return sanitized

        model_cls.sanitize = _sanitize
        model_cls._omlx_sanitize_patched = True


def _patch_processor_add_special_tokens(proc_module: Any) -> None:
    """Forward ``add_special_tokens=False`` to ``MuseGlimmerProcessor.tokenizer``."""
    proc_cls: Any = getattr(proc_module, "MuseGlimmerProcessor", None)
    if proc_cls is None or getattr(proc_cls, "_omlx_add_special_tokens_patched", False):
        return
    orig_call = proc_cls.__call__
    sig = inspect.signature(orig_call)
    if "add_special_tokens" in sig.parameters:
        return

    def _patched_call(
        self,
        images=None,
        text=None,
        add_special_tokens: bool = False,
        **kwargs,
    ):
        return orig_call(
            self,
            images=images,
            text=text,
            add_special_tokens=add_special_tokens,
            **kwargs,
        )

    proc_cls.__call__ = _patched_call
    proc_cls._omlx_add_special_tokens_patched = True


def _patch_use_ij_pos_encoding(config_module: Any, vision_module: Any) -> None:
    """Honor ``use_ij_pos_encoding`` on installed ``mlx-vlm`` without vendoring."""
    vision_config_cls = getattr(config_module, "VisionConfig", None)
    patch_embedder_cls = getattr(vision_module, "PatchEmbedder", None)
    if vision_config_cls is None or patch_embedder_cls is None:
        return

    orig_vc_init = vision_config_cls.__init__
    vc_sig = inspect.signature(orig_vc_init)
    # If installed mlx-vlm already defines use_ij_pos_encoding natively, leave it alone.
    if "use_ij_pos_encoding" in vc_sig.parameters:
        return

    if not getattr(vision_config_cls, "_omlx_ij_pos_patched", False):
        vision_config_cls.use_ij_pos_encoding = False

        def _vision_config_init(
            self, *args, use_ij_pos_encoding: bool = False, **kwargs
        ):
            orig_vc_init(self, *args, **kwargs)
            self.use_ij_pos_encoding = bool(use_ij_pos_encoding)

        params = list(vc_sig.parameters.values())
        ij_param = inspect.Parameter(
            "use_ij_pos_encoding",
            inspect.Parameter.KEYWORD_ONLY,
            default=False,
            annotation=bool,
        )
        if params and params[-1].kind is inspect.Parameter.VAR_KEYWORD:
            params.insert(len(params) - 1, ij_param)
        else:
            params.append(ij_param)
        vc_init: Any = _vision_config_init
        vc_init.__signature__ = vc_sig.replace(parameters=params)
        vision_config_cls.__init__ = _vision_config_init
        vision_config_cls._omlx_ij_pos_patched = True

    if not getattr(patch_embedder_cls, "_omlx_ij_pos_patched", False):
        orig_pe_init = patch_embedder_cls.__init__
        orig_pos_emb = patch_embedder_cls._position_embeddings

        def _patch_embedder_init(self, config, *args, **kwargs):
            orig_pe_init(self, config, *args, **kwargs)
            self.use_ij_pos_encoding = bool(
                getattr(config, "use_ij_pos_encoding", False)
            )

        def _position_embeddings(self, grid):
            # Installed mlx-vlm unconditionally swaps (height, width) for "xy"
            # indexing; pre-swapping when use_ij_pos_encoding=True restores "ij".
            if getattr(self, "use_ij_pos_encoding", False):
                grid = [(t, w, h) for t, h, w in grid]
            return orig_pos_emb(self, grid)

        patch_embedder_cls.__init__ = _patch_embedder_init
        patch_embedder_cls._position_embeddings = _position_embeddings
        patch_embedder_cls._omlx_ij_pos_patched = True


def is_applied() -> bool:
    return _APPLIED


def _register_prompt_format(prompt_utils: Any) -> None:
    model_config = getattr(prompt_utils, "MODEL_CONFIG", None)
    message_format = getattr(prompt_utils, "MessageFormat", None)
    if isinstance(model_config, dict) and message_format is not None:
        placeholder = getattr(message_format, "LIST_WITH_IMAGE_FIRST", None)
        if placeholder is not None:
            model_config.setdefault(_MODEL_TYPE, placeholder)


def muse_attention_sdpa(
    attn: Any,
    queries: Any,
    keys: Any,
    values: Any,
    gate: Any,
    mask: Any = None,
    cache: Any = None,
) -> Any:
    """Shared Muse Glimmer QK-norm, RoPE, SDPA, and sigmoid gating body."""
    import mlx.core as mx
    from mlx_vlm.models.muse_glimmer import language as muse_language

    batch, length = queries.shape[0], queries.shape[1]
    queries = queries.reshape(batch, length, attn.n_heads, attn.head_dim)
    keys = keys.reshape(batch, length, attn.n_kv_heads, attn.head_dim)
    values = values.reshape(batch, length, attn.n_kv_heads, attn.head_dim)

    queries = attn.qk_norm(queries)
    queries = (queries.astype(mx.float32) * attn.qk_scale_factor).astype(queries.dtype)
    queries = queries.transpose(0, 2, 1, 3)
    keys = attn.qk_norm(keys).transpose(0, 2, 1, 3)
    values = values.transpose(0, 2, 1, 3)

    if attn.use_rope:
        offset = cache.offset if cache is not None else 0
        queries = attn.rope(queries, offset=offset)
        keys = attn.rope(keys, offset=offset)

    if cache is not None:
        keys, values = cache.update_and_fetch(keys, values)

    output = muse_language.scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=attn.scale,
        mask=mask,
    )
    output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    return output * mx.sigmoid(gate)


__all__ = [
    "apply_mlx_vlm_muse_glimmer_compat_patch",
    "is_applied",
    "muse_attention_sdpa",
]
