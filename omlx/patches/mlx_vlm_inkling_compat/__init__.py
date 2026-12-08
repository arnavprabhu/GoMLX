# SPDX-License-Identifier: Apache-2.0
"""Register oMLX Inkling, its processor, and checkpoint mapping."""

from __future__ import annotations

import importlib
import json
import logging
from functools import wraps
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_TYPES = ("inkling", "inkling_mm_model")
_MODULE_NAME = "inkling"

_APPLIED = False


def apply_mlx_vlm_inkling_compat_patch() -> bool:
    """Install the Inkling upstream monkey-patches and mlx-vlm discovery hooks."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        _import_vendor_modules()

        import mlx_vlm.prompt_utils as prompt_utils
        import mlx_vlm.utils as vlm_utils

        _patch_model_remapping(vlm_utils)
        _patch_prompt_utils(prompt_utils)
        _patch_load_config(vlm_utils)
        _register_auto_processor()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Inkling mlx-vlm compat patch failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("Inkling mlx-vlm compatibility patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


def _import_vendor_modules() -> None:
    importlib.import_module("mlx_vlm.models.activations")
    importlib.import_module("mlx_vlm.models.mlp")
    _patch_upstream_inkling()
    importlib.import_module(f"mlx_vlm.models.{_MODULE_NAME}")


def _patch_upstream_inkling() -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    cfg_mod = importlib.import_module("mlx_vlm.models.inkling.config")
    if not getattr(cfg_mod, "_omlx_inkling_cfg_patched", False):
        _QUANT_FIELDS = ("bits", "group_size", "mode")

        def _quant_path_candidates(path: str):
            yield path
            if path.startswith("language_model."):
                yield path[len("language_model.") :]
            else:
                yield "language_model." + path

        def _quant_spec(quantization, path: str):
            if not isinstance(quantization, dict):
                return None
            values = {field: quantization.get(field) for field in _QUANT_FIELDS}
            for candidate in _quant_path_candidates(path):
                value = quantization.get(candidate)
                if isinstance(value, dict):
                    for field in _QUANT_FIELDS:
                        if field in value:
                            values[field] = value[field]
                    break
            if all(v is None for v in values.values()):
                return None
            return tuple(values[field] for field in _QUANT_FIELDS)

        def _qkvr_specs(quantization, prefix: str):
            return tuple(_quant_spec(quantization, f"{prefix}{n}_proj") for n in "qkvr")

        def build_qkvr_fusion_policy(quantization, count: int, prefix: str):
            return [
                all(s == specs[0] for s in specs[1:])
                for layer_idx in range(count)
                for specs in (_qkvr_specs(quantization, prefix.format(layer_idx=layer_idx)),)
            ]

        def sanitize_quantization_config(quantization):
            if not isinstance(quantization, dict):
                return quantization
            out = dict(quantization)
            for key, value in quantization.items():
                if not key.endswith(".self_attn.q_proj"):
                    continue
                prefix = key[: -len("q_proj")]
                specs = _qkvr_specs(quantization, prefix)
                if all(s == specs[0] for s in specs[1:]):
                    out.setdefault(prefix + "qkvr_proj", value)
            return out

        text_cfg_cls = cfg_mod.TextConfig
        orig_text_init = text_cfg_cls.__init__

        @wraps(orig_text_init)
        def patched_text_init(
            self,
            *args,
            qkvr_fused_layers=None,
            mtp_qkvr_fused_layers=None,
            **kwargs,
        ):
            orig_text_init(self, *args, **kwargs)
            self.qkvr_fused_layers = qkvr_fused_layers
            self.mtp_qkvr_fused_layers = mtp_qkvr_fused_layers

        text_cfg_cls.qkvr_fused_layers = None
        text_cfg_cls.mtp_qkvr_fused_layers = None
        text_cfg_cls.__init__ = patched_text_init

        model_cfg_cls = cfg_mod.ModelConfig
        orig_post_init = model_cfg_cls.__post_init__

        def patched_post_init(self):
            orig_post_init(self)
            quantization = (
                self.quantization
                if isinstance(self.quantization, dict)
                else self.quantization_config
            )
            if self.text_config.qkvr_fused_layers is None:
                self.text_config.qkvr_fused_layers = build_qkvr_fusion_policy(
                    quantization,
                    self.text_config.num_hidden_layers,
                    "language_model.model.layers.{layer_idx}.self_attn.",
                )
            mtp_layers = int(getattr(self.text_config, "mtp_num_hidden_layers", 0) or 0)
            if self.text_config.mtp_qkvr_fused_layers is None:
                self.text_config.mtp_qkvr_fused_layers = build_qkvr_fusion_policy(
                    quantization,
                    mtp_layers,
                    "language_model.mtp.blocks.{layer_idx}.transformer_block.self_attn.",
                )

        model_cfg_cls.__post_init__ = patched_post_init
        cfg_mod.build_qkvr_fusion_policy = build_qkvr_fusion_policy
        cfg_mod.sanitize_quantization_config = sanitize_quantization_config
        cfg_mod._omlx_inkling_cfg_patched = True

    lang_mod = importlib.import_module("mlx_vlm.models.inkling.language")
    if not getattr(lang_mod, "_omlx_inkling_lang_patched", False):
        def _record_conv_stash(cache, conv_idx, state, inputs):
            stash = getattr(cache, "_omlx_verify_xp", None)
            if stash is None:
                stash = {}
                cache._omlx_verify_xp = stash
            xp = mx.concatenate([state, inputs], axis=1)
            rows = getattr(cache, "_omlx_stash_rows", 0)
            if rows:
                prev = stash.get(conv_idx)
                roll = xp if prev is None else mx.concatenate([prev, inputs], axis=1)
                if roll.shape[1] > rows:
                    roll = roll[:, -rows:, :]
                stash[conv_idx] = roll
            else:
                stash[conv_idx] = xp

        def qkvr_fusion_enabled(config, layer_idx: int, *, mtp: bool = False) -> bool:
            """Return whether one layer uses the load-time stacked qkvr projection."""
            attr = "mtp_qkvr_fused_layers" if mtp else "qkvr_fused_layers"
            policy = getattr(config, attr, None)
            if policy is None or layer_idx >= len(policy):
                return True
            return bool(policy[layer_idx])

        sconv_cls = lang_mod.InklingShortConvolution
        orig_sconv_call = sconv_cls.__call__

        @wraps(orig_sconv_call)
        def patched_sconv_call(self, x, cache=None, mask=None, residual=None):
            if cache is None:
                return orig_sconv_call(self, x, cache=cache, mask=mask, residual=residual)
            ksize = self.kernel_size
            state = cache[self.conv_idx]
            if state is None:
                state = mx.zeros((x.shape[0], ksize - 1, x.shape[-1]), dtype=mx.float32)
            out = orig_sconv_call(self, x, cache=cache, mask=mask, residual=residual)
            xf = x.astype(mx.float32)
            if mask is not None:
                xf = mx.where(mask[..., None], xf, 0)
            _record_conv_stash(cache, self.conv_idx, state, xf)
            return out

        sconv_cls.__call__ = patched_sconv_call

        attn_cls = lang_mod.InklingAttention
        orig_attn_init = attn_cls.__init__

        def patched_attn_init(self, config, layer_idx: int, *, qkvr_fused=None):
            orig_attn_init(self, config, layer_idx)
            self.qkvr_fused = (
                qkvr_fusion_enabled(config, layer_idx)
                if qkvr_fused is None
                else bool(qkvr_fused)
            )
            if not self.qkvr_fused:
                del self.qkvr_proj
                dq, dk, dv, dr = self.qkvr_dims
                self.q_proj = nn.Linear(config.hidden_size, dq, bias=False)
                self.k_proj = nn.Linear(config.hidden_size, dk, bias=False)
                self.v_proj = nn.Linear(config.hidden_size, dv, bias=False)
                self.r_proj = nn.Linear(config.hidden_size, dr, bias=False)

        def patched_attn_call(self, x, cache=None, conv_mask=None):
            B, L, _ = x.shape
            kv = cache[0] if cache is not None else None
            conv = cache[1] if cache is not None else None
            dq, dk, dv, _ = self.qkvr_dims
            if self.qkvr_fused:
                qkvr = self.qkvr_proj(x)
                q = qkvr[..., :dq]
                k = qkvr[..., dq : dq + dk]
                v = qkvr[..., dq + dk : dq + dk + dv]
                r = qkvr[..., dq + dk + dv :]
            else:
                q = self.q_proj(x)
                k = self.k_proj(x)
                v = self.v_proj(x)
                r = self.r_proj(x)
            k = self.k_sconv(k, cache=conv, mask=conv_mask)
            v = self.v_sconv(v, cache=conv, mask=conv_mask)
            r = r.reshape(B, L, self.n_heads, self.d_rel)
            q = self.q_norm(q.reshape(B, L, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k = self.k_norm(k.reshape(B, L, self.n_kv, self.head_dim)).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
            if kv is not None:
                k, v = kv.update_and_fetch(k, v)
            S = k.shape[2]
            cut = 0
            if self.sliding > 0 and S > self.sliding + L - 1:
                cut = S - (self.sliding + L - 1)
                k = k[:, :, cut:, :]
                v = v[:, :, cut:, :]
                S = k.shape[2]
            offset = S - L
            mask = lang_mod.banded_additive_mask(
                r, self.rel_proj.astype(x.dtype), offset, S, self.sliding, self.rel_extent,
                shape_ref=k,
            )
            lengths = getattr(conv, "lengths", None) if conv is not None else None
            left_padding = getattr(kv, "left_padding", None) if kv is not None else None
            valid_k = None
            if lengths is not None:
                valid_k = mx.arange(S) < (offset + lengths)[:, None]
            if left_padding is not None:
                lower = mx.arange(S) >= (left_padding - cut)[:, None]
                valid_k = lower if valid_k is None else (valid_k & lower)
            if valid_k is not None:
                mask = mx.where(valid_k[:, None, None, :], mask, mx.array(-1e30, mask.dtype))
            if self.log_floor is not None:
                qpos = (mx.arange(L) + offset + 1).astype(mx.float32)
                if left_padding is not None:
                    qpos = qpos[None, :] - left_padding[:, None].astype(mx.float32)
                    tau_shape = (B, 1, L, 1)
                else:
                    tau_shape = (1, 1, L, 1)
                tau = 1.0 + self.log_alpha * mx.log(mx.maximum(qpos / self.log_floor, 1.0))
                tau = tau.reshape(tau_shape).astype(x.dtype)
                q = q * tau
                mask = mx.where(mask > -1e29, mask * tau, mask)
            out = lang_mod.scaled_dot_product_attention(
                q, k, v, cache=None, scale=self.scale, mask=mask
            )
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

        attn_cls.__init__ = patched_attn_init
        attn_cls.__call__ = patched_attn_call

        dense_cls = lang_mod.InklingDenseMLP
        orig_dense_init = dense_cls.__init__

        def patched_dense_init(self, config):
            if config.dense_intermediate_size is None:
                raise ValueError(
                    "inkling config declares dense MLP layers but has no "
                    "dense_intermediate_size; the checkpoint config.json is "
                    "expected to define it"
                )
            orig_dense_init(self, config)

        dense_cls.__init__ = patched_dense_init

        moe_cls = lang_mod.InklingSparseMoE
        orig_moe_call = moe_cls.__call__

        if hasattr(lang_mod, "_ROUTE_SRC") and "const device T* lg =" in lang_mod._ROUTE_SRC:
            lang_mod._ROUTE_SRC = lang_mod._ROUTE_SRC.replace(
                "const device T* lg =", "auto lg ="
            )
            lang_mod._route_kernel = mx.fast.metal_kernel(
                name="omlx_inkling_moe_route",
                input_names=["logits", "corr", "wscale"],
                output_names=["idx", "wk", "gamma"],
                source=lang_mod._ROUTE_SRC,
            )

        def patched_moe_call(self, x):
            if self.top_k <= 8:
                return orig_moe_call(self, x)
            B, L, D = x.shape
            xf = x.reshape(-1, D)
            gw = self.gate_weight if self.gate_weight.dtype == x.dtype else self.gate_weight.astype(x.dtype)
            idx, topk_w, gamma = self._route(xf @ gw.T)
            yr = (self.switch_mlp(xf, idx) * topk_w[..., None]).sum(axis=-2)
            return (yr + self.shared_experts(xf, gamma)).reshape(B, L, D).astype(x.dtype)

        moe_cls.__call__ = patched_moe_call

        layer_cls = lang_mod.InklingDecoderLayer
        orig_layer_init = layer_cls.__init__
        orig_layer_call = layer_cls.__call__

        def patched_layer_init(self, config, layer_idx: int, *, qkvr_fused=None):
            orig_layer_init(self, config, layer_idx)
            if qkvr_fused is not None and bool(qkvr_fused) != self.self_attn.qkvr_fused:
                self.self_attn = attn_cls(config, layer_idx, qkvr_fused=qkvr_fused)

        def patched_layer_call(self, x, cache=None, conv_mask=None):
            conv = cache[1] if cache is not None else None
            if conv is None or hasattr(conv, "advance"):
                return orig_layer_call(self, x, cache=cache, conv_mask=conv_mask)
            if conv_mask is None:
                conv_mask = lang_mod._cache_padding_mask(conv, x.shape[1])
            r = self.self_attn(self.input_layernorm(x), cache=cache, conv_mask=conv_mask)
            h = self.attn_sconv(r, cache=conv, mask=conv_mask, residual=x)
            r = self.mlp(self.post_attention_layernorm(h))
            return self.mlp_sconv(r, cache=conv, mask=conv_mask, residual=h)

        layer_cls.__init__ = patched_layer_init
        layer_cls.__call__ = patched_layer_call

        model_base_cls = lang_mod.InklingModel
        orig_model_call = model_base_cls.__call__

        def patched_model_call(
            self,
            inputs,
            cache=None,
            input_embeddings=None,
            skip_final_norm: bool = False,
        ):
            if cache is None or not cache or cache[0] is None:
                return orig_model_call(
                    self, inputs, cache=cache, input_embeddings=input_embeddings, skip_final_norm=skip_final_norm
                )
            h = input_embeddings if input_embeddings is not None else self.embed(inputs)
            conv_mask = lang_mod._cache_padding_mask(cache[0][1], h.shape[1])
            for layer, c in zip(self.layers, cache):
                h = layer(h, cache=c, conv_mask=conv_mask)
            return h if skip_final_norm else self.norm(h)

        model_base_cls.__call__ = patched_model_call

        def patched_fuse_qkvr(weights, config=None):
            """Stack compatible q/k/v/r tensors while preserving mixed-quant layers."""
            out = dict(weights)
            prefixes = {
                key[: -len("q_proj.weight")]
                for key in weights
                if key.endswith(".self_attn.q_proj.weight")
            }
            for prefix in prefixes:
                mtp = ".mtp.blocks." in prefix
                marker = ".mtp.blocks." if mtp else ".model.layers."
                try:
                    layer_idx = int(prefix.split(marker, 1)[1].split(".", 1)[0])
                except (IndexError, ValueError):
                    layer_idx = 0
                if config is not None and not qkvr_fusion_enabled(config, layer_idx, mtp=mtp):
                    continue
                for leaf in ("weight", "scales", "biases"):
                    parts = [out.pop(f"{prefix}{name}_proj.{leaf}", None) for name in "qkvr"]
                    if all(value is not None for value in parts):
                        out[f"{prefix}qkvr_proj.{leaf}"] = mx.concatenate(parts, axis=0)
                    elif any(value is not None for value in parts):
                        raise ValueError(f"partial q/k/v/r {leaf} set under {prefix}")
            return out

        lang_mod.fuse_qkvr = patched_fuse_qkvr
        lang_mod.qkvr_fusion_enabled = qkvr_fusion_enabled
        lang_mod._record_conv_stash = _record_conv_stash
        lang_mod._omlx_inkling_lang_patched = True

    inkling_mod = importlib.import_module("mlx_vlm.models.inkling.inkling")
    if not getattr(inkling_mod, "_omlx_inkling_model_patched", False):

        def _to_mlx_sconv_weight(v):
            if getattr(v, "ndim", 0) == 3 and v.shape[1] == 1 and v.shape[2] != 1:
                return v.transpose(0, 2, 1)
            return v

        inkling_mod._to_mlx_conv = _to_mlx_sconv_weight
        inkling_mod._to_mlx_sconv_weight = _to_mlx_sconv_weight
        model_cls = inkling_mod.Model

        def patched_call(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
            spec_kwargs = {
                k: kwargs.pop(k)
                for k in ("return_hidden", "return_shared_kv", "skip_logits")
                if k in kwargs
            }
            embeds = self.get_input_embeddings(input_ids, pixel_values=pixel_values, **kwargs)
            return self.language_model(
                inputs_embeds=embeds.inputs_embeds, cache=cache, **spec_kwargs
            )

        def patched_map_llm_layer(self, base, sub, v):
            out = {}
            if sub.startswith("attn."):
                name, leaf = sub[len("attn.") :].rsplit(".", 1)
                if name in self._ATTN:
                    out[base + f"self_attn.{self._ATTN[name]}.{leaf}"] = v
                elif name in ("q_norm", "k_norm"):
                    out[base + f"self_attn.{name}.{leaf}"] = v
                elif name in ("k_sconv", "v_sconv"):
                    if leaf == "weight":
                        v = _to_mlx_sconv_weight(v)
                    out[base + f"self_attn.{name}.conv.{leaf}"] = v
                elif name == "rel_logits_proj":
                    out[base + "self_attn.rel_proj"] = v
                else:
                    out[base + "self_attn." + name + "." + leaf] = v
            elif sub == "attn_norm.weight":
                out[base + "input_layernorm.weight"] = v
            elif sub == "mlp_norm.weight":
                out[base + "post_attention_layernorm.weight"] = v
            elif sub == "attn_sconv.weight":
                out[base + "attn_sconv.conv.weight"] = _to_mlx_sconv_weight(v)
            elif sub == "mlp_sconv.weight":
                out[base + "mlp_sconv.conv.weight"] = _to_mlx_sconv_weight(v)
            elif sub.startswith("mlp."):
                m = sub[len("mlp.") :]
                p = base + "mlp."
                if m == "gate.weight":
                    out[p + "gate_weight"] = v
                elif m == "gate.bias":
                    out[p + "e_score_correction_bias"] = v
                elif m in ("gate.global_scale", "global_scale"):
                    out[p + "global_scale"] = v
                elif m == "shared_experts.shared_w13_weight":
                    g, u = inkling_mod._split_gate_up(v)
                    out[p + "shared_experts.gate_proj.weight"] = g
                    out[p + "shared_experts.up_proj.weight"] = u
                elif m == "shared_experts.shared_w2_weight":
                    out[p + "shared_experts.down_proj.weight"] = v
                elif m == "w13_dn.weight":
                    g, u = inkling_mod._split_gate_up(v)
                    out[p + "gate_proj.weight"] = g
                    out[p + "up_proj.weight"] = u
                elif m == "w2_md.weight":
                    out[p + "down_proj.weight"] = v
                elif m.startswith("experts."):
                    out[p + "switch_mlp." + m[len("experts.") :]] = v
                else:
                    out[p + m] = v
            else:
                out[base + sub] = v
            return out

        def patched_sanitize(self, weights):
            out = {}
            experts = {}
            split_experts = set()
            hook = getattr(inkling_mod, "_OMLX_MTP_SANITIZE_HOOK", None)
            for k, v in weights.items():
                if ".mtp" in k or k.startswith("model.mtp") or k.endswith("training_args"):
                    if hook is not None and not k.endswith("training_args"):
                        out.update(hook(k, v))
                    continue
                if ".mlp.experts.w13_weight" in k or ".mlp.experts.w2_weight" in k:
                    head, tail = k.split(".mlp.experts.")
                    i = head.split("layers.")[1]
                    which = "w13" if tail.startswith("w13") else "w2"
                    leaf = tail.split("_weight", 1)[1].lstrip(".") or "weight"
                    if leaf in ("input_amax", "original_shape"):
                        continue
                    experts.setdefault(i, {}).setdefault(which, {})[leaf] = v
                    continue
                if k.startswith("model.llm.embed."):
                    out["language_model.model.embed_tokens." + k[len("model.llm.embed.") :]] = v
                elif k.startswith("model.llm.unembed."):
                    out["language_model.lm_head." + k[len("model.llm.unembed.") :]] = v
                elif k in ("model.llm.embed_norm.weight", "model.llm.norm.weight"):
                    out["language_model.model." + k[len("model.llm.") :]] = v
                elif k.startswith("model.llm.layers."):
                    i, sub = k[len("model.llm.layers.") :].split(".", 1)
                    if sub.startswith("mlp.experts."):
                        split_experts.add(i)
                    out.update(self._map_llm_layer(f"language_model.model.layers.{i}.", sub, v))
                elif k.startswith("model.visual."):
                    sub = k[len("model.visual.") :]
                    if sub.startswith("layers.linear_"):
                        j, leaf = sub[len("layers.linear_") :].split(".", 1)
                        out[f"vision_tower.encoder_layers.{j}.projection.{leaf}"] = v
                    elif sub.startswith("layers.norm_"):
                        j, leaf = sub[len("layers.norm_") :].split(".", 1)
                        out[f"vision_tower.encoder_layers.{j}.layer_norm.{leaf}"] = v
                    else:
                        out["vision_tower." + sub] = v
                elif k.startswith("model.audio."):
                    sub = k[len("model.audio.") :]
                    if sub.startswith("encoder."):
                        out["audio_tower.embed_audio_tokens." + sub[len("encoder.") :]] = v
                    elif sub == "final_norm.weight":
                        out["audio_tower.norm.weight"] = v
                    else:
                        out["audio_tower." + sub] = v
                else:
                    out[k] = v
            for i, buf in experts.items():
                out.update(self._map_experts(i, buf))
            for i in split_experts:
                p = f"language_model.model.layers.{i}.mlp.switch_mlp."
                gate = out.get(p + "gate_proj.weight")
                if gate is not None:
                    n = gate.shape[0]
                    out.setdefault(p + "gate_scale", mx.ones((n,)))
                    out.setdefault(p + "out_scale", mx.ones((n,)))
            model_config = getattr(self, "config", None)
            return lang_mod.fuse_qkvr(
                lang_mod.shared_experts_to_dense(out),
                getattr(model_config, "text_config", None),
            )

        def _shared_experts_to_dense(weights):
            out = {}
            for k, v in weights.items():
                if ".shared_experts." in k and getattr(v, "ndim", 0) == 3:
                    if ".down_proj." in k:
                        v = v.transpose(1, 0, 2).reshape(v.shape[1], -1)
                    else:
                        v = v.reshape(-1, v.shape[2])
                out[k] = v
            return out

        lang_mod.shared_experts_to_dense = _shared_experts_to_dense

        def patched_load_weights(self, weights, strict=True):
            if isinstance(weights, str):
                return super(model_cls, self).load_weights(weights, strict=strict)
            transformed = lang_mod.fuse_qkvr(
                lang_mod.shared_experts_to_dense(dict(weights)),
                self.config.text_config,
            )
            return super(model_cls, self).load_weights(
                list(transformed.items()), strict=strict
            )

        model_cls.__call__ = patched_call
        model_cls._map_llm_layer = patched_map_llm_layer
        model_cls.sanitize = patched_sanitize
        model_cls.load_weights = patched_load_weights
        inkling_mod._omlx_inkling_model_patched = True

    proc_mod = importlib.import_module("mlx_vlm.models.inkling.processing_inkling")
    if not getattr(proc_mod, "_omlx_inkling_proc_patched", False):
        img_cls = proc_mod.InklingImageProcessor
        orig_preprocess = img_cls.preprocess

        def patched_preprocess(self, images, **kwargs):
            out = orig_preprocess(self, images, **kwargs)
            out["num_patches"] = np.asarray(out["num_patches"], dtype=np.int32)
            return out

        img_cls.preprocess = patched_preprocess
        proc_mod._omlx_inkling_proc_patched = True


def _patch_model_remapping(vlm_utils: Any) -> None:
    remapping = getattr(vlm_utils, "MODEL_REMAPPING", None)
    if isinstance(remapping, dict):
        remapping.setdefault("inkling_mm_model", _MODULE_NAME)


def _is_inkling(model_name: Any) -> bool:
    return isinstance(model_name, str) and model_name.lower() in _MODEL_TYPES


def _patch_prompt_utils(prompt_utils: Any) -> None:
    # apply_chat_template short-circuits to text-only formatting for any
    # model_type missing from MODEL_CONFIG, dropping image parts entirely.
    # Register both keys; the mapped format is never consulted because the
    # get_message_json wrapper intercepts inkling first.
    model_config = getattr(prompt_utils, "MODEL_CONFIG", None)
    message_format = getattr(prompt_utils, "MessageFormat", None)
    if isinstance(model_config, dict) and message_format is not None:
        placeholder = getattr(message_format, "LIST_WITH_IMAGE_FIRST", None) or getattr(
            message_format, "LIST_WITH_IMAGE", None
        )
        if placeholder is not None:
            for model_type in _MODEL_TYPES:
                model_config.setdefault(model_type, placeholder)

    from .._shared_layers import patch_prompt_utils_get_message_json

    patch_prompt_utils_get_message_json(
        prompt_utils, "_omlx_inkling_compat", _build_inkling_message
    )


def _build_inkling_message(
    prompt_utils: Any,
    model_name: str,
    prompt: Any,
    role: str,
    skip_image_token: bool,
    num_images: int,
):
    if not _is_inkling(model_name):
        return None
    text = prompt_utils.extract_text_from_content(prompt)
    content: list[dict[str, Any]] | str
    if role == "user" and not skip_image_token and num_images > 0:
        content = [{"type": "image"} for _ in range(num_images)]
        content.append({"type": "text", "text": text})
    else:
        content = text
    return {"role": role, "content": content}


def _patch_load_config(vlm_utils: Any) -> None:
    original = getattr(vlm_utils, "load_config", None)
    if original is None or getattr(original, "_omlx_inkling_compat", False):
        return

    def patched_load_config(model_path, **kwargs):
        config = original(model_path, **kwargs)
        try:
            if (
                not isinstance(config, dict)
                or config.get("model_type") not in _MODEL_TYPES
            ):
                return config
            if not config.get("quantization") and not config.get(
                "quantization_config"
            ):
                hf_quant_path = Path(model_path) / "hf_quant_config.json"
                if hf_quant_path.exists():
                    with open(hf_quant_path, encoding="utf-8") as f:
                        hf_quant = json.load(f).get("quantization", {})
                    if hf_quant.get("quant_algo") == "NVFP4":
                        # nvfp4 implies group_size=16 (PR #1756). The
                        # sanitize in the vendored model passes the packed
                        # expert codes/scales through byte-identically.
                        config["quantization"] = config["quantization_config"] = {
                            "group_size": 16,
                            "bits": 4,
                            "mode": "nvfp4",
                        }

            from mlx_vlm.models.inkling.config import build_qkvr_fusion_policy

            text_config = config.setdefault("text_config", {})
            quantization = config.get("quantization")
            if not isinstance(quantization, dict):
                quantization = config.get("quantization_config")
            mtp_config = config.get("mtp_config") or {}
            mtp_layers = int(
                text_config.get("mtp_num_hidden_layers")
                or mtp_config.get("num_nextn_predict_layers")
                or mtp_config.get("num_mtp_layers")
                or 0
            )
            trunk_policy = build_qkvr_fusion_policy(
                quantization,
                int(text_config.get("num_hidden_layers") or 0),
                "language_model.model.layers.{layer_idx}.self_attn.",
            )
            mtp_policy = build_qkvr_fusion_policy(
                quantization,
                mtp_layers,
                "language_model.mtp.blocks.{layer_idx}.transformer_block.self_attn.",
            )
            text_config["qkvr_fused_layers"] = trunk_policy
            text_config["mtp_qkvr_fused_layers"] = mtp_policy
        except Exception as exc:  # noqa: BLE001
            logger.debug("Inkling hf_quant_config translation failed: %s", exc)
        return config

    patched_load_config._omlx_inkling_compat = True
    patched_load_config._omlx_original = original
    vlm_utils.load_config = patched_load_config


def _register_auto_processor() -> None:
    from mlx_vlm.models.base import install_auto_processor_patch

    # Import through the installed namespace (the vendor tree has no
    # package __init__ chain of its own).
    processing = importlib.import_module(
        f"mlx_vlm.models.{_MODULE_NAME}.processing_inkling"
    )
    install_auto_processor_patch(list(_MODEL_TYPES), processing.InklingProcessor)


__all__ = ["apply_mlx_vlm_inkling_compat_patch", "is_applied"]
