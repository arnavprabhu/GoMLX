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

        lang_module = importlib.import_module(f"mlx_vlm.models.{_MODEL_TYPE}.language")
        _patch_language_runtime(lang_module)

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


_MAX_VERIFY_ROWS = 32


def _attention_sdpa(
    queries: Any,
    keys: Any,
    values: Any,
    *,
    cache: Any,
    scale: float,
    mask: Any,
    sliding_window: int | None,
) -> Any:
    import mlx.core as mx
    from mlx_vlm.models.base import scaled_dot_product_attention

    if sliding_window and mask is None and not isinstance(keys, tuple):
        return mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask="causal",
            window_size=sliding_window,
        )
    return scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=scale,
        mask=mask,
    )


def _rescale(x: Any, factor: float) -> Any:
    import mlx.core as mx

    return (x.astype(mx.float32) * factor).astype(x.dtype)


def _patch_language_runtime(lang_mod: Any) -> None:
    """Attach Wave C fused norms, windowed SDPA, and packed-row support at runtime."""
    if getattr(lang_mod, "_omlx_wave_c_patched", False):
        return

    import mlx.core as mx
    from mlx_vlm.models.base import LanguageModelOutput, create_attention_mask
    from mlx_vlm.models.cache import RotatingKVCache

    from ..mlx_lm_mtp import packed_rows
    from ..qwen35_verify_qmm import _is_armed as is_verify_armed
    from . import norm_kernels, span_attention

    compiled_rescale = mx.compile(_rescale)
    lang_mod._attention_sdpa = _attention_sdpa
    lang_mod._rescale = compiled_rescale

    centered_cls = getattr(lang_mod, "CenteredRMSNorm", None)
    if centered_cls is not None and not getattr(
        centered_cls, "_omlx_norm_kernel_patched", False
    ):
        orig_centered_call = centered_cls.__call__

        def _centered_call(self, x):
            if norm_kernels.fits(x):
                return norm_kernels.norm_add_norm(None, x, self)
            return orig_centered_call(self, x)

        centered_cls.__call__ = _centered_call
        centered_cls._omlx_norm_kernel_patched = True

    attn_cls = getattr(lang_mod, "Attention", None)
    if attn_cls is not None and not getattr(attn_cls, "_omlx_wave_c_patched", False):
        orig_attn_init = attn_cls.__init__

        def _attn_init(self, args, layer_idx: int):
            orig_attn_init(self, args, layer_idx)
            self.sliding_window = args.sliding_window if self.is_sliding else None
            self.rope_base = args.layer_rope_theta[layer_idx] or None

        def _attn_packed_call(self, x, spans, cache, layout):
            rows = x.shape[1]
            queries = self.q_proj(x)
            keys = self.k_proj(x)
            values = self.v_proj(x)
            gate = self.gate_proj(x)
            if mx.default_device() == mx.gpu:
                queries, keys = norm_kernels.queries_keys(
                    queries.squeeze(0),
                    keys.squeeze(0),
                    (self.n_heads, self.n_kv_heads),
                    self.qk_norm.eps,
                    self.qk_scale_factor,
                    layout.positions,
                    self.rope_base,
                )
            else:
                q_shaped = queries.reshape(rows, self.n_heads, 1, self.head_dim)
                k_shaped = keys.reshape(rows, self.n_kv_heads, 1, self.head_dim)
                q_shaped = compiled_rescale(
                    self.qk_norm(q_shaped), self.qk_scale_factor
                )
                k_shaped = self.qk_norm(k_shaped)
                if self.use_rope:
                    q_shaped = self.rope(q_shaped, offset=layout.positions)
                    k_shaped = self.rope(k_shaped, offset=layout.positions)
                queries = q_shaped.transpose(2, 1, 0, 3)
                keys = k_shaped.squeeze(2)
            values = values.reshape(rows, self.n_kv_heads, self.head_dim)
            keys, values = cache.append_rows(keys, values, layout)
            plain = isinstance(keys, mx.array)
            if plain and span_attention.reads(queries, keys):
                output = span_attention.span_attention(
                    queries, keys, values, self.scale, spans, layout.leads, gate
                )
                return self.o_proj(output)
            queries = queries.transpose(2, 1, 0, 3)
            if plain:
                output = mx.fast.scaled_dot_product_attention(
                    queries,
                    keys[layout.request],
                    values[layout.request],
                    scale=self.scale,
                    mask=layout.seen(spans, keys.shape[2])[:, None, None],
                )
            else:
                output = cache.attend_rows(
                    queries, keys, values, self.scale, spans, layout
                )
            output = output.transpose(2, 0, 1, 3).reshape(1, rows, -1)
            return self.o_proj(output * mx.sigmoid(gate))

        def _attn_call(self, x, mask=None, cache=None):
            layout = packed_rows.current()
            if layout is not None and cache is not None:
                return _attn_packed_call(self, x, mask, cache, layout)

            batch, length, _ = x.shape
            queries = self.q_proj(x).reshape(batch, length, self.n_heads, self.head_dim)
            keys = self.k_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim)
            values = self.v_proj(x).reshape(
                batch, length, self.n_kv_heads, self.head_dim
            )

            queries = compiled_rescale(self.qk_norm(queries), self.qk_scale_factor)
            queries = queries.transpose(0, 2, 1, 3)
            keys = self.qk_norm(keys).transpose(0, 2, 1, 3)
            values = values.transpose(0, 2, 1, 3)

            if self.use_rope:
                offset = cache.offset if cache is not None else 0
                queries = self.rope(queries, offset=offset)
                keys = self.rope(keys, offset=offset)

            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)

            output = _attention_sdpa(
                queries,
                keys,
                values,
                cache=cache,
                scale=self.scale,
                mask=mask,
                sliding_window=getattr(self, "sliding_window", None),
            )
            output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
            output = output * mx.sigmoid(self.gate_proj(x))
            return self.o_proj(output)

        attn_cls.__init__ = _attn_init
        attn_cls.__call__ = _attn_call
        attn_cls._omlx_wave_c_patched = True

    decoder_cls = getattr(lang_mod, "DecoderLayer", None)
    if decoder_cls is not None and not getattr(
        decoder_cls, "_omlx_norm_kernel_patched", False
    ):
        orig_decoder_call = decoder_cls.__call__

        def _decoder_call(self, x, mask=None, cache=None):
            if not norm_kernels.fits(x):
                return orig_decoder_call(self, x, mask=mask, cache=cache)
            residual = x
            x = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
            residual, mlp_input = norm_kernels.norm_add_norm(
                residual,
                x,
                self.post_attention_layernorm,
                self.pre_feedforward_layernorm,
            )
            return norm_kernels.norm_add_norm(
                residual, self.mlp(mlp_input), self.post_feedforward_layernorm
            )

        decoder_cls.__call__ = _decoder_call
        decoder_cls._omlx_norm_kernel_patched = True

    text_cls = getattr(lang_mod, "TextModel", None)
    lm_cls = getattr(lang_mod, "LanguageModel", None)
    if text_cls is not None and not getattr(text_cls, "_omlx_wave_c_patched", False):

        def _takes_spans(self) -> bool:
            """Whether this GPU runs the span kernels on the model's attention."""
            return span_attention.takes(
                self.args.num_attention_heads,
                self.args.num_key_value_heads,
                self.args.head_dim,
                self.norm.weight.dtype,
            )

        def _packed_spans(self, cache, layout):
            offsets = mx.array(cache[0].offset).reshape(-1)
            layout.positions = offsets[layout.request] + layout.depth
            bounds = [layer_cache.open_rows(layout.cap) for layer_cache in cache]
            full_mask = layout.spans(*bounds[self.full_attention_idx], None)
            if self.sliding_attention_idx is None:
                return full_mask, None
            sliding = bounds[self.sliding_attention_idx]
            return full_mask, layout.spans(*sliding, self.sliding_window)

        def _is_lone_chain(self, hidden_states, cache) -> bool:
            batch, length, _ = hidden_states.shape
            return (
                cache is not None
                and batch == 1
                and 1 < length <= _MAX_VERIFY_ROWS
                and is_verify_armed()
                and lm_cls is not None
                and lm_cls.packs_rows(cache)
                and self.takes_spans()
            )

        def _run_lone_chain(
            self,
            hidden_states,
            cache,
            capture_layer_ids=None,
            hidden_sink=None,
        ):
            length = hidden_states.shape[1]
            depth = mx.arange(length, dtype=mx.int32)
            layout = packed_rows.RowLayout(mx.zeros_like(depth), depth, 1, length)
            with packed_rows.window(layout):
                hidden_states = self._run_layers(
                    hidden_states,
                    cache,
                    layout,
                    capture_layer_ids=capture_layer_ids,
                    hidden_sink=hidden_sink,
                )
            for layer_cache in cache:
                layer_cache.commit_rows([length])
            return hidden_states

        def _run_layers(
            self,
            hidden_states,
            cache,
            layout,
            capture_layer_ids=None,
            hidden_sink=None,
        ):
            if cache is None:
                cache = [None] * len(self.layers)

            if layout is not None:
                full_mask, sliding_mask = self._packed_spans(cache, layout)
            else:
                full_mask = create_attention_mask(
                    hidden_states, cache[self.full_attention_idx]
                )
                sliding_mask = None
                if self.sliding_attention_idx is not None:
                    sliding_cache = cache[self.sliding_attention_idx]
                    if not isinstance(sliding_cache, RotatingKVCache):
                        sliding_mask = create_attention_mask(
                            hidden_states,
                            sliding_cache,
                            window_size=self.sliding_window,
                        )

            capture_set = set(capture_layer_ids) if capture_layer_ids else set()
            for layer_idx, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
                mask = sliding_mask if layer.is_sliding else full_mask
                hidden_states = layer(hidden_states, mask=mask, cache=layer_cache)
                if hidden_sink is not None and layer_idx in capture_set:
                    hidden_sink.append(hidden_states)
            return self.norm(hidden_states)

        def _text_call(
            self,
            inputs,
            cache=None,
            inputs_embeds=None,
            capture_layer_ids=None,
            hidden_sink=None,
        ):
            hidden_states = inputs_embeds
            if hidden_states is None:
                hidden_states = self.embed_norm(self.embed_tokens(inputs))
            layout = packed_rows.current()
            if layout is not None:
                hidden_states = layout.pack(hidden_states)[None]
            elif self._is_lone_chain(hidden_states, cache):
                return self._run_lone_chain(
                    hidden_states,
                    cache,
                    capture_layer_ids=capture_layer_ids,
                    hidden_sink=hidden_sink,
                )
            return self._run_layers(
                hidden_states,
                cache,
                layout,
                capture_layer_ids=capture_layer_ids,
                hidden_sink=hidden_sink,
            )

        text_cls.takes_spans = _takes_spans
        text_cls._packed_spans = _packed_spans
        text_cls._is_lone_chain = _is_lone_chain
        text_cls._run_lone_chain = _run_lone_chain
        text_cls._run_layers = _run_layers
        text_cls.__call__ = _text_call
        text_cls._omlx_wave_c_patched = True

    if lm_cls is not None and not getattr(lm_cls, "_omlx_wave_c_patched", False):
        lm_cls._omlx_mtp_max_verify_rows = _MAX_VERIFY_ROWS
        lm_cls._omlx_mtp_wide_copy_rows = _MAX_VERIFY_ROWS
        lm_cls.prefills_last_token = True

        def _packs_rows(cache) -> bool:
            """Whether a verify may give each request its own number of rows."""
            from omlx.affine4 import Affine4KVCache

            return all(
                hasattr(type(layer), "open_rows")
                and (not isinstance(layer, Affine4KVCache) or layer.attends_rows())
                for layer in cache
            )

        def _takes_trees(self, cache) -> bool:
            """Whether a verify step may hold draft trees."""
            return bool(self.packs_rows(cache) and self.model.takes_spans())

        def _lm_call(
            self,
            inputs=None,
            cache=None,
            inputs_embeds=None,
            logits_to_keep: int = 0,
            **kwargs,
        ):
            if inputs is None:
                inputs = kwargs.get("input_ids")
            capture_layer_ids = kwargs.pop("capture_layer_ids", None)
            hidden_sink: list[Any] | None = (
                [] if capture_layer_ids is not None else None
            )
            hidden_states = self.model(
                inputs,
                cache=cache,
                inputs_embeds=inputs_embeds,
                capture_layer_ids=capture_layer_ids,
                hidden_sink=hidden_sink,
            )
            if logits_to_keep:
                hidden_states = hidden_states[:, -logits_to_keep:]
            logits = self.lm_head(hidden_states) * self.output_multiplier
            softcap = self.final_logit_softcapping
            logits = mx.tanh(logits / softcap) * softcap
            return LanguageModelOutput(logits=logits, hidden_states=hidden_sink)

        lm_cls.packs_rows = staticmethod(_packs_rows)
        lm_cls.takes_trees = _takes_trees
        lm_cls.__call__ = _lm_call
        lm_cls._omlx_wave_c_patched = True

    lang_mod._omlx_wave_c_patched = True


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

    rescale = getattr(muse_language, "_rescale", _rescale)
    queries = rescale(attn.qk_norm(queries), attn.qk_scale_factor)
    queries = queries.transpose(0, 2, 1, 3)
    keys = attn.qk_norm(keys).transpose(0, 2, 1, 3)
    values = values.transpose(0, 2, 1, 3)

    if attn.use_rope:
        offset = cache.offset if cache is not None else 0
        queries = attn.rope(queries, offset=offset)
        keys = attn.rope(keys, offset=offset)

    if cache is not None:
        keys, values = cache.update_and_fetch(keys, values)

    sdpa = getattr(muse_language, "_attention_sdpa", _attention_sdpa)
    output = sdpa(
        queries,
        keys,
        values,
        cache=cache,
        scale=attn.scale,
        mask=mask,
        sliding_window=getattr(attn, "sliding_window", None),
    )
    output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    return output * mx.sigmoid(gate)


__all__ = [
    "apply_mlx_vlm_muse_glimmer_compat_patch",
    "is_applied",
    "muse_attention_sdpa",
]
