# SPDX-License-Identifier: Apache-2.0
"""Shared MTP head, LanguageModel, and sanitize helpers for Qwen3.5 dense/MoE VLM."""

from __future__ import annotations

import copy
import logging
import weakref
from collections.abc import Callable
from typing import Any

import mlx.core as mx
import mlx.nn as nn

try:
    from mlx_vlm.models.switch_layers import EXPERT_WEIGHT_SUFFIXES
except ImportError:
    EXPERT_WEIGHT_SUFFIXES = ("weight", "scales", "biases", "weight_scale_2")

logger = logging.getLogger(__name__)

_MTP_NORM_KEYS = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".pre_fc_norm_hidden.weight",
    ".pre_fc_norm_embedding.weight",
    "mtp.norm.weight",
)


def set_mtp_expert_attrs(instance: Any, params: Any) -> None:
    if params:
        raw_mtp_exp = params.get("mtp_num_experts", None)
        instance.mtp_num_experts = int(raw_mtp_exp) if raw_mtp_exp is not None else None
        raw_mtp_topk = params.get("mtp_num_experts_per_tok", None)
        instance.mtp_num_experts_per_tok = (
            int(raw_mtp_topk) if raw_mtp_topk is not None else None
        )
    else:
        instance.mtp_num_experts = None
        instance.mtp_num_experts_per_tok = None


def make_mtp_mlp(args: Any, sparse_moe_cls: Any, dense_mlp_cls: Any) -> nn.Module:
    mtp_exp = getattr(args, "mtp_num_experts", None)
    eff_exp = (
        int(mtp_exp)
        if mtp_exp is not None
        else int(getattr(args, "num_experts", 0) or 0)
    )
    if eff_exp > 0:
        mtp_args = copy.copy(args)
        mtp_args.num_experts = eff_exp
        mtp_topk = getattr(args, "mtp_num_experts_per_tok", None)
        if mtp_topk is not None:
            mtp_args.num_experts_per_tok = int(mtp_topk)
        return sparse_moe_cls(mtp_args)
    return dense_mlp_cls(args.hidden_size, args.intermediate_size)


def patch_text_config(config_mod: Any) -> None:
    cls = config_mod.TextConfig
    if getattr(cls, "_omlx_mtp_from_dict_patched", False):
        return
    original_from_dict = cls.from_dict.__func__

    def patched_from_dict(cls_inner, params):
        instance = original_from_dict(cls_inner, params)
        instance.mtp_num_hidden_layers = (
            int(params.get("mtp_num_hidden_layers", 0) or 0) if params else 0
        )
        set_mtp_expert_attrs(instance, params)
        return instance

    cls.from_dict = classmethod(patched_from_dict)
    cls._omlx_mtp_from_dict_patched = True


def register_mtp_classes(
    lang_mod: Any,
    *,
    attention_cls: Any,
    mlp_factory: Callable[[Any], nn.Module],
    create_attention_mask: Any,
    position_ids_3d: bool = True,
) -> None:
    if hasattr(lang_mod, "MTPModule"):
        return

    class MTPDecoderLayer(nn.Module):
        def __init__(self, args):
            super().__init__()
            self.self_attn = attention_cls(args)
            self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.mlp = mlp_factory(args)

        def __call__(self, x, mask=None, cache=None, position_ids=None):
            if position_ids_3d:
                r = self.self_attn(self.input_layernorm(x), mask, cache, position_ids)
            else:
                r = self.self_attn(self.input_layernorm(x), mask, cache)
            h = x + r
            return h + self.mlp(self.post_attention_layernorm(h))

    class MTPModule(nn.Module):
        def __init__(self, args):
            super().__init__()
            self.pre_fc_norm_hidden = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.pre_fc_norm_embedding = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.fc = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
            self.layers = [
                MTPDecoderLayer(args) for _ in range(args.mtp_num_hidden_layers)
            ]
            self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        def __call__(self, hidden_states, next_token_ids, embed_tokens, cache=None):
            embeds = embed_tokens(next_token_ids)
            e = self.pre_fc_norm_embedding(embeds)
            h = self.pre_fc_norm_hidden(hidden_states)
            fused = self.fc(mx.concatenate([e, h], axis=-1))

            if cache is None:
                cache = [None] * len(self.layers)

            mask = create_attention_mask(fused, cache[0] if cache else None)
            position_ids = None
            if position_ids_3d:
                offset = getattr(cache[0], "offset", 0) if cache else 0
                if isinstance(offset, int):
                    batch, length = fused.shape[:2]
                    positions = mx.arange(offset, offset + length)
                    position_ids = mx.broadcast_to(positions, (3, batch, length))
            for layer, c in zip(self.layers, cache):
                fused = (
                    layer(fused, mask, c, position_ids)
                    if position_ids_3d
                    else layer(fused, mask, c)
                )

            return self.norm(fused)

    lang_mod.MTPDecoderLayer = MTPDecoderLayer
    lang_mod.MTPModule = MTPModule


def mtp_forward_impl(
    model: Any,
    hidden_states,
    next_token_ids,
    mtp_cache,
    return_hidden: bool = False,
    logits_keep: int = 0,
):
    mtp_out = model.mtp(
        hidden_states, next_token_ids, model.model.embed_tokens, mtp_cache
    )
    logits_source = mtp_out
    if logits_keep and logits_source.shape[1] > logits_keep:
        logits_source = logits_source[:, -logits_keep:, :]
    if model.args.tie_word_embeddings:
        logits = model.model.embed_tokens.as_linear(logits_source)
    else:
        logits = model.lm_head(logits_source)
    if return_hidden:
        return logits, mtp_out
    return logits


def patch_vlm_language_model(
    lang_mod: Any, *, guard_subclass: bool = False
) -> None:
    cls = lang_mod.LanguageModel
    if "_omlx_mtp_runtime_patched" in cls.__dict__:
        return

    from mlx_lm.models.cache import KVCache

    original_init = cls.__init__
    original_call = cls.__call__

    def __init__(self, args, config=None):
        from ..mlx_lm_mtp import is_mtp_active
        from . import is_mtp_attach_enabled

        if guard_subclass and type(self) is not cls:
            return original_init(self, args, config)
        original_init(self, args, config)
        n_mtp = int(getattr(args, "mtp_num_hidden_layers", 0) or 0)
        self._omlx_mtp_multi_request = True
        attach_enabled = bool(is_mtp_attach_enabled())
        self._omlx_mtp_decode_enabled = bool(
            n_mtp > 0 and attach_enabled and is_mtp_active()
        )
        if n_mtp > 0 and attach_enabled:
            self.mtp = lang_mod.MTPModule(args)
        if self._omlx_mtp_decode_enabled:
            from ..mlx_lm_mtp import get_mtp_depth, is_mtp_depth_fixed

            self._omlx_mtp_chain = True
            self._omlx_mtp_batch_rollback = True
            self._omlx_mtp_depth = get_mtp_depth()
            self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()
            self.model._omlx_mtp_prime_host = weakref.ref(self)

    def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        if guard_subclass and type(self) is not cls:
            return original_call(self, inputs, inputs_embeds, mask, cache, **kwargs)
        return_hidden = kwargs.pop("return_hidden", False)
        return_shared_kv = kwargs.pop("return_shared_kv", False)
        kwargs.pop("n_confirmed", None)
        if not return_hidden:
            drafter = getattr(self, "_omlx_drafter", None)
            scope = getattr(drafter, "scope_uids", None)
            if (
                scope
                and inputs is not None
                and inputs.ndim == 2
                and inputs.shape[0] == len(scope)
                and inputs.shape[1] == 1
                and kwargs.get("capture_layer_ids") is None
            ):
                out = original_call(
                    self,
                    inputs,
                    inputs_embeds,
                    mask,
                    cache,
                    capture_layer_ids=list(drafter.target_layer_ids),
                    **kwargs,
                )
                drafter.observe(scope, out.hidden_states)
                return out
            return original_call(self, inputs, inputs_embeds, mask, cache, **kwargs)

        requested = list(kwargs.pop("capture_layer_ids", None) or [])
        last_layer_idx = len(self.model.layers) - 1
        out = original_call(
            self,
            inputs,
            inputs_embeds,
            mask,
            cache,
            capture_layer_ids=sorted({*requested, last_layer_idx}),
            speculative_verify=True,
            **kwargs,
        )
        from mlx_vlm.models.base import LanguageModelOutput

        by_layer = dict(zip(sorted({*requested, last_layer_idx}), out.hidden_states))
        hidden_states = [by_layer[i] for i in requested] + [by_layer[last_layer_idx]]
        return LanguageModelOutput(
            logits=out.logits,
            hidden_states=hidden_states,
            gdn_states=out.gdn_states,
            shared_kv_states={} if return_shared_kv else None,
        )

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        return mtp_forward_impl(
            self, hidden_states, next_token_ids, mtp_cache, return_hidden, logits_keep
        )

    def make_mtp_cache(self):
        return [KVCache() for _ in self.mtp.layers] if hasattr(self, "mtp") else []

    mtp_forward._omlx_lm_head_logits = True
    mtp_forward._omlx_head_cache_only = True
    cls.__init__ = __init__
    cls.__call__ = __call__
    cls.mtp_forward = mtp_forward
    cls.make_mtp_cache = make_mtp_cache
    cls._omlx_mtp_runtime_patched = True


def patch_vlm_model_adapter() -> None:
    try:
        from omlx.models.vlm import VLMModelAdapter
    except Exception as e:
        logger.debug(f"VLMModelAdapter not importable: {e}")
        return

    if getattr(VLMModelAdapter, "_omlx_mtp_adapter_patched", False):
        return

    @property
    def mtp(self):
        return getattr(self._language_model, "mtp", None)

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        if return_hidden or logits_keep:
            return self._language_model.mtp_forward(
                hidden_states,
                next_token_ids,
                mtp_cache,
                return_hidden=return_hidden,
                logits_keep=logits_keep,
            )
        return self._language_model.mtp_forward(
            hidden_states, next_token_ids, mtp_cache
        )

    def make_mtp_cache(self):
        if hasattr(self._language_model, "make_mtp_cache"):
            return self._language_model.make_mtp_cache()
        return []

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        return self._language_model.rollback_speculative_cache(
            caches, gdn_states, accepted, block_size
        )

    def mtp_clamp_accept(self, cache, accepted, num_drafts):
        fn = getattr(self._language_model, "mtp_clamp_accept", None)
        if not callable(fn):
            return accepted
        return fn(cache, accepted, num_drafts)

    VLMModelAdapter.mtp = mtp
    VLMModelAdapter.mtp_forward = mtp_forward
    VLMModelAdapter.make_mtp_cache = make_mtp_cache
    VLMModelAdapter.rollback_speculative_cache = rollback_speculative_cache
    if not hasattr(VLMModelAdapter, "mtp_clamp_accept"):
        VLMModelAdapter.mtp_clamp_accept = mtp_clamp_accept
    VLMModelAdapter._omlx_mtp_adapter_patched = True


def _stack_per_expert(weights: dict, prefix: str, num_experts: int) -> None:
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for suffix in EXPERT_WEIGHT_SUFFIXES:
            if f"{prefix}.experts.0.{proj}.{suffix}" not in weights:
                continue
            weights[f"{prefix}.switch_mlp.{proj}.{suffix}"] = mx.stack(
                [
                    weights.pop(f"{prefix}.experts.{e}.{proj}.{suffix}")
                    for e in range(num_experts)
                ]
            )


def _unfuse_layer_experts(weights: dict, prefix: str) -> bool:
    gate_up_key = f"{prefix}.experts.gate_up_proj"
    if gate_up_key not in weights:
        return False
    gate_up = weights.pop(gate_up_key)
    mid = gate_up.shape[-2] // 2
    weights[f"{prefix}.switch_mlp.gate_proj.weight"] = gate_up[..., :mid, :]
    weights[f"{prefix}.switch_mlp.up_proj.weight"] = gate_up[..., mid:, :]
    down_key = f"{prefix}.experts.down_proj"
    if down_key in weights:
        weights[f"{prefix}.switch_mlp.down_proj.weight"] = weights.pop(down_key)
    return True


def _repack_moe_weights(model: Any, weights: dict) -> None:
    num_experts = int(getattr(model.config.text_config, "num_experts", 0) or 0)
    for layer_idx in range(model.config.text_config.num_hidden_layers):
        prefix = f"model.language_model.layers.{layer_idx}.mlp"
        if f"{prefix}.switch_mlp.gate_proj.weight" not in weights:
            if not _unfuse_layer_experts(weights, prefix) and num_experts > 0:
                _stack_per_expert(weights, prefix, num_experts)

    for prefix_root in ("mtp.layers.", "language_model.mtp.layers."):
        layer_idxs = sorted(
            {
                int(k[len(prefix_root) :].split(".")[0])
                for k in weights
                if k.startswith(prefix_root)
                and k[len(prefix_root) :].split(".")[0].isdigit()
            }
        )
        for layer_idx in layer_idxs:
            prefix = f"{prefix_root}{layer_idx}.mlp"
            if f"{prefix}.switch_mlp.gate_proj.weight" not in weights:
                if not _unfuse_layer_experts(weights, prefix):
                    mtp_exp = sum(
                        k.startswith(f"{prefix}.experts.")
                        and k.endswith(".gate_proj.weight")
                        for k in weights
                    )
                    if mtp_exp > 0:
                        _stack_per_expert(weights, prefix, mtp_exp)


def sanitize_qwen35_vlm_weights(
    model: Any,
    weights: dict,
    *,
    is_moe: bool,
    key_transform: Callable[[str], str] | None = None,
    preprocess_weights: Callable[[dict], dict] | None = None,
) -> dict:
    if preprocess_weights is not None:
        weights = preprocess_weights(weights)

    has_unsanitized_conv1d = any(
        "conv1d.weight" in k and getattr(v, "shape", (1,))[-1] != 1
        for k, v in weights.items()
    )
    if model.config.text_config.tie_word_embeddings:
        weights.pop("lm_head.weight", None)

    if is_moe:
        _repack_moe_weights(model, weights)

    sanitized = {}
    for key, value in weights.items():
        if key_transform is not None:
            key = key_transform(key)
        if "model.language_model" in key:
            key = key.replace("model.language_model", "language_model.model")
        elif key.startswith("model.visual") or ("model" in key and "model.visual" in key):
            key = key.replace("model.visual", "vision_tower")
        elif key.startswith("lm_head") or ("model" not in key and "lm_head" in key):
            key = key.replace("lm_head", "language_model.lm_head")
        elif key.startswith("mtp."):
            key = "language_model." + key

        if key.startswith("language_model.model.visual."):
            key = "vision_tower." + key[len("language_model.model.visual.") :]

        if "conv1d.weight" in key and value.shape[-1] != 1:
            value = mx.moveaxis(value, 2, 1)
        if (
            has_unsanitized_conv1d
            and value.ndim == 1
            and any(key.endswith(sfx) for sfx in _MTP_NORM_KEYS)
        ):
            value = value + 1.0
        sanitized[key] = value

    return sanitized
