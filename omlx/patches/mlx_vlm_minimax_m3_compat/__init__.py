# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 compatibility layer for newer mlx-vlm pins.

The mlx-vlm e390667 pin removed the out-of-tree MiniMax M3 implementation
that oMLX currently depends on. This module keeps the compatibility surface
small: it vendors the removed model/parser modules and restores only the
server-facing helpers oMLX uses.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import logging
from functools import wraps
from pathlib import Path
from typing import Any

from .._shared_layers import (
    patch_prompt_utils_get_message_json,
    register_vendored_package,
)
from .virtual_nvfp4 import has_nvfp4_routed_experts

logger = logging.getLogger(__name__)

_VENDOR_MLX_VLM = Path(__file__).resolve().parent / "vendor" / "mlx_vlm"
_GOMLX_SUBMODULES = {
    f"mlx_vlm.models.minimax_m3_vl.{name}": f"omlx.patches.mlx_vlm_minimax_m3_compat.{name}"
    for name in (
        "decode_kernels",
        "moe_rows",
        "msa",
        "msa_nax",
        "qmv_rows",
    )
}
_MINIMAX_MODEL_TYPES = {"minimax_m3", "minimax_m3_vl"}
_MINIMAX_ARCHITECTURES = {
    "MiniMaxM3ForCausalLM",
    "MiniMaxM3SparseForCausalLM",
}

_NVFP4_QUANTIZATION = {"group_size": 16, "bits": 4, "mode": "nvfp4"}

_APPLIED = False
_IGNORED_LAYER_STACK: list[tuple[str, ...]] = []


def apply_mlx_vlm_minimax_m3_compat_patch() -> bool:
    """Install vendored MiniMax M3 modules and targeted mlx-vlm wrappers."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        _import_vendor_modules()

        import mlx_vlm.prompt_utils as prompt_utils
        import mlx_vlm.utils as vlm_utils

        _patch_utils(vlm_utils)
        _patch_prompt_utils(prompt_utils)
    except Exception as exc:  # noqa: BLE001
        logger.debug("MiniMax M3 mlx-vlm compat patch failed: %s", exc)
        return False

    _APPLIED = True
    logger.info("MiniMax M3 mlx-vlm compatibility patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


def _patch_upstream_minimax_modules() -> None:
    import mlx.core as mx

    from .virtual_nvfp4 import MLX_NVFP4_GLOBAL_SCALE

    cfg_mod = importlib.import_module("mlx_vlm.models.minimax_m3_vl.config")
    text_cfg_cls = cfg_mod.TextConfig
    if not getattr(text_cfg_cls, "_omlx_routed_scales", False):
        orig_init = text_cfg_cls.__init__
        orig_from_dict = text_cfg_cls.from_dict

        @wraps(orig_init)
        def patched_init(self, *args, routed_expert_scales: bool = False, **kwargs):
            orig_init(self, *args, **kwargs)
            self.routed_expert_scales = bool(routed_expert_scales)

        @classmethod
        def patched_from_dict(cls, params):
            raw = dict(params) if isinstance(params, dict) else {}
            routed_scales = bool(raw.pop("routed_expert_scales", False))
            inst = orig_from_dict.__func__(cls, raw)
            inst.routed_expert_scales = routed_scales
            return inst

        text_cfg_cls.routed_expert_scales = False
        text_cfg_cls.__init__ = patched_init
        text_cfg_cls.from_dict = patched_from_dict
        text_cfg_cls._omlx_routed_scales = True

    proc_mod = importlib.import_module(
        "mlx_vlm.models.minimax_m3_vl.processing_minimax_m3_vl"
    )
    proc_cls = proc_mod.MiniMaxM3VLProcessor
    if not getattr(proc_cls, "_omlx_thinking_template", False):
        orig_from_pretrained = proc_cls.from_pretrained.__func__

        @classmethod
        def patched_from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
            proc = orig_from_pretrained(cls, pretrained_model_name_or_path, **kwargs)
            tok = getattr(proc, "tokenizer", None)
            if tok is not None:
                tok.chat_template = minimax_thinking_mode_template(
                    getattr(tok, "chat_template", None)
                )
            if hasattr(proc, "chat_template"):
                proc.chat_template = minimax_thinking_mode_template(
                    getattr(proc, "chat_template", None)
                )
            return proc

        proc_cls.from_pretrained = patched_from_pretrained
        proc_cls._omlx_thinking_template = True

    vl_mod = importlib.import_module("mlx_vlm.models.minimax_m3_vl.minimax_m3_vl")
    if not getattr(vl_mod, "_omlx_minimax_vl_patched", False):
        def _pack_uint8_weight(weight: mx.array) -> mx.array:
            if weight.dtype != mx.uint8 or weight.shape[-1] % 4 != 0:
                return weight
            shape = (*weight.shape[:-1], weight.shape[-1] // 4, 4)
            weight = weight.reshape(shape).astype(mx.uint32)
            shifts = mx.array([0, 8, 16, 24], dtype=mx.uint32)
            return mx.sum(weight << shifts, axis=-1)

        def _convert_nvfp4_experts(weights: dict, prefix: str, num_experts: int) -> bool:
            if f"{prefix}.experts.0.w1.weight_packed" not in weights:
                return False
            for hf_name, mlx_name in (("w1", "gate"), ("w2", "down"), ("w3", "up")):
                inverse_scales = []
                for expert in range(num_experts):
                    base = f"{prefix}.experts.{expert}.{hf_name}"
                    packed = weights.pop(f"{base}.weight_packed")
                    weights[f"{base}.weight"] = packed.view(mx.uint32)
                    weights[f"{base}.scales"] = weights.pop(f"{base}.weight_scale")
                    global_scale = weights.pop(f"{base}.weight_global_scale")
                    inverse_scales.append(
                        mx.reciprocal(global_scale.astype(mx.float32).reshape(()))
                    )
                    weights.pop(f"{base}.input_global_scale", None)
                weights[f"{prefix}.switch_mlp.{mlx_name}_scale"] = mx.stack(inverse_scales)
            return True

        def _inverse_scales_from_global_scales(
            weights: dict, prefix: str, num_experts: int
        ) -> None:
            switch = f"{prefix}.switch_mlp"
            if f"{switch}.gate_proj.scales" not in weights:
                return
            for name in ("gate", "up", "down"):
                global_scale = weights.pop(f"{switch}.{name}_proj.global_scale", None)
                if global_scale is not None:
                    weights[f"{switch}.{name}_scale"] = (
                        global_scale.astype(mx.float32) / MLX_NVFP4_GLOBAL_SCALE
                    )
                elif f"{switch}.{name}_scale" not in weights:
                    weights[f"{switch}.{name}_scale"] = mx.ones(
                        (num_experts,), dtype=mx.float32
                    )

        orig_sanitize_moe = vl_mod._sanitize_moe_weights

        def _sanitize_moe_weights(weights: dict, args):
            num_experts = args.num_local_experts
            pack_shared = args.pack_shared_expert
            if pack_shared is None:
                pack_shared = (
                    args.n_shared_experts > 0
                    and args.shared_intermediate_size == args.intermediate_size
                )
            for layer_idx in range(args.num_hidden_layers):
                prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
                if _convert_nvfp4_experts(weights, prefix, num_experts) and pack_shared:
                    raise ValueError(
                        "MiniMax NVFP4 routed experts cannot be packed with the shared "
                        "expert; set pack_shared_expert to false."
                    )
            orig_sanitize_moe(weights, args)
            if getattr(args, "routed_expert_scales", False):
                for layer_idx in range(args.num_hidden_layers):
                    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
                    _inverse_scales_from_global_scales(weights, prefix, num_experts)

        vl_mod._pack_uint8_weight = _pack_uint8_weight
        vl_mod._sanitize_moe_weights = _sanitize_moe_weights
        vl_mod._omlx_minimax_vl_patched = True

    m3_mod = importlib.import_module("mlx_vlm.models.minimax_m3.minimax_m3")
    m3_mod.Model._is_text_model = True


def _import_vendor_modules() -> None:
    import mlx_vlm
    import mlx_vlm.models
    import mlx_vlm.tools.parsers

    register_vendored_package(
        "mlx_vlm.models.minimax_m3_vl",
        _VENDOR_MLX_VLM,
        mlx_vlm_pkg=mlx_vlm,
        mlx_vlm_models_pkg=mlx_vlm.models,
        verify_submodule="mlx_vlm.models.minimax_m3_vl.language",
        submodule_aliases=_GOMLX_SUBMODULES,
        extra_package_paths=((mlx_vlm.tools.parsers, _VENDOR_MLX_VLM / "tool_parsers"),),
    )
    _patch_upstream_minimax_modules()
    for module_name in (
        "mlx_vlm.models.minimax_m3_vl.processing_minimax_m3_vl",
        "mlx_vlm.models.minimax_m3",
        "mlx_vlm.tools.parsers.minimax_m3",
    ):
        importlib.import_module(module_name)


def _patch_utils(vlm_utils: Any) -> None:
    _patch_skip_multimodal_module(vlm_utils)
    _patch_get_model_and_args(vlm_utils)
    _patch_process_inputs(vlm_utils)
    _patch_stopping_criteria(vlm_utils)
    _patch_load_config_and_model(vlm_utils)


def _patch_skip_multimodal_module(vlm_utils: Any) -> None:
    original = getattr(vlm_utils, "skip_multimodal_module", None)
    if original is None or getattr(original, "_omlx_minimax_m3_compat", False):
        return

    def patched_skip_multimodal_module(path: str) -> bool:
        return "patch_merge_mlp" in path or original(path)

    patched_skip_multimodal_module._omlx_minimax_m3_compat = True
    patched_skip_multimodal_module._omlx_original = original
    vlm_utils.skip_multimodal_module = patched_skip_multimodal_module


def _patch_get_model_and_args(vlm_utils: Any) -> None:
    original = getattr(vlm_utils, "get_model_and_args", None)
    if original is None or getattr(original, "_omlx_minimax_m3_compat", False):
        return

    def patched_get_model_and_args(config: dict, model_path=None):
        raw_model_type = (
            config.get("model_type") if isinstance(config, dict) else None
        )
        if raw_model_type == "minimax_m3_vl":
            module, model_type = original(config, model_path=model_path)
            if model_type != "minimax_m3_vl":
                module = importlib.import_module("mlx_vlm.models.minimax_m3_vl")
                return module, "minimax_m3_vl"
            return module, model_type

        if (
            isinstance(config, dict)
            and not _is_minimax_model_type(raw_model_type)
            and _has_minimax_architecture(config)
        ):
            patched_config = dict(config)
            patched_config["model_type"] = "minimax_m3"
            return original(patched_config, model_path=model_path)
        return original(config, model_path=model_path)

    patched_get_model_and_args._omlx_minimax_m3_compat = True
    patched_get_model_and_args._omlx_original = original
    vlm_utils.get_model_and_args = patched_get_model_and_args


def _has_minimax_architecture(config: dict[str, Any]) -> bool:
    architectures = config.get("architectures") or []
    if any(str(arch) in _MINIMAX_ARCHITECTURES for arch in architectures):
        return True

    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        text_architectures = text_config.get("architectures") or []
        return any(str(arch) in _MINIMAX_ARCHITECTURES for arch in text_architectures)
    return False


def _patch_process_inputs(vlm_utils: Any) -> None:
    original = getattr(vlm_utils, "process_inputs", None)
    if original is None or getattr(original, "_omlx_minimax_m3_compat", False):
        return

    def patched_process_inputs(
        processor,
        prompts,
        images=None,
        audio=None,
        add_special_tokens=False,
        padding=True,
        padding_side="left",
        return_tensors="mlx",
        **kwargs,
    ):
        process_method = getattr(processor, "process", processor)
        parameters = inspect.signature(process_method).parameters
        accepts_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in parameters.values()
        )

        args = {
            "text": prompts,
            "images": images,
            "padding": padding,
            "return_tensors": return_tensors,
        }
        if "padding_side" in parameters:
            args["padding_side"] = padding_side
        if "add_special_tokens" in parameters:
            args["add_special_tokens"] = add_special_tokens

        for param in parameters:
            if param in kwargs:
                args[param] = kwargs[param]
        if accepts_kwargs:
            for key, value in kwargs.items():
                args.setdefault(key, value)

        if audio is not None and len(audio) > 0:
            if "audio" in parameters:
                args["audio"] = audio
            elif "audios" in parameters:
                args["audios"] = audio
            else:
                raise ValueError(
                    f"Processor {processor.__class__.__name__} does not support "
                    "audio parameter"
                )

        return process_method(**args)

    patched_process_inputs._omlx_minimax_m3_compat = True
    patched_process_inputs._omlx_original = original
    vlm_utils.process_inputs = patched_process_inputs


def _patch_stopping_criteria(vlm_utils: Any) -> None:
    original_cls = vlm_utils.StoppingCriteria
    if getattr(original_cls, "_omlx_minimax_m3_compat", False):
        return

    class PatchedStoppingCriteria(original_cls):
        def __init__(
            self, eos_token_ids, tokenizer=None, additional_eos_token_ids=None
        ):
            super().__init__(eos_token_ids, tokenizer, additional_eos_token_ids)
            if eos_token_ids is None:
                self.eos_token_ids = list(self.additional_eos_token_ids)

    PatchedStoppingCriteria.__name__ = original_cls.__name__
    PatchedStoppingCriteria.__qualname__ = original_cls.__qualname__
    PatchedStoppingCriteria._omlx_minimax_m3_compat = True
    PatchedStoppingCriteria._omlx_original = original_cls
    vlm_utils.StoppingCriteria = PatchedStoppingCriteria


def _patch_load_config_and_model(vlm_utils: Any) -> None:
    original_load_config = getattr(vlm_utils, "load_config", None)
    if original_load_config is not None and not getattr(
        original_load_config, "_omlx_minimax_m3_compat", False
    ):

        def patched_load_config(model_path, **kwargs):
            config = original_load_config(model_path, **kwargs)
            if isinstance(config, dict):
                _normalize_quantization_config(config)
            return config

        patched_load_config._omlx_minimax_m3_compat = True
        patched_load_config._omlx_original = original_load_config
        vlm_utils.load_config = patched_load_config

    _patch_nn_quantize_for_ignored_layers()

    original_load_model = getattr(vlm_utils, "load_model", None)
    if original_load_model is None or getattr(
        original_load_model, "_omlx_minimax_m3_compat", False
    ):
        return

    def patched_load_model(model_path, lazy=False, **kwargs):
        ignored_layers: tuple[str, ...] = ()
        try:
            load_kwargs = dict(kwargs)
            load_kwargs.pop("strict", None)
            config = vlm_utils.load_config(model_path, **load_kwargs)
            ignored_layers = _quantization_ignored_layers(config)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not inspect quantization ignored_layers: %s", exc)

        with _ignored_layers_context(ignored_layers):
            return original_load_model(model_path, lazy=lazy, **kwargs)

    patched_load_model._omlx_minimax_m3_compat = True
    patched_load_model._omlx_original = original_load_model
    vlm_utils.load_model = patched_load_model


def adopt_expert_global_scales(config: dict[str, Any]) -> None:
    """Route mlx-lm ``global_scale`` experts to the scaled MoE block.

    mlx-lm marks NVFP4 experts with a per-expert global scale through
    ``"global_scale": true`` in their quantization entry. The MoE block applies
    those scales itself, so the flag is dropped on the mlx-vlm and mlx-lm load
    paths alike. Left in, older mlx-lm rejects it in ``to_quantized`` and newer
    mlx-lm adds a tensor scale that sanitize never fills. Other models keep it.
    """
    if not (
        _is_minimax_model_type(config.get("model_type"))
        or _has_minimax_architecture(config)
    ):
        return
    flagged = False
    for key in ("quantization", "quantization_config"):
        quantization = config.get(key)
        if not isinstance(quantization, dict):
            continue
        for spec in quantization.values():
            if isinstance(spec, dict) and spec.pop("global_scale", False):
                flagged = True
    text_config = config.get("text_config")
    if flagged and isinstance(text_config, dict):
        text_config["pack_shared_expert"] = False
        text_config["routed_expert_scales"] = True


def _normalize_quantization_config(config: dict[str, Any]) -> None:
    adopt_expert_global_scales(config)
    quantization_config = config.get("quantization_config")
    text_config = config.get("text_config")
    if quantization_config is None and isinstance(text_config, dict):
        quantization_config = text_config.get("quantization_config")
        if isinstance(quantization_config, dict):
            config["quantization_config"] = quantization_config

    if not isinstance(quantization_config, dict):
        return

    quant_method = str(quantization_config.get("quant_method") or "").lower()
    if quant_method != "mxfp8" or "quantization" in config:
        return

    # MLX mxfp8 only supports group size 32. M3.1 reports group_size 16 at the
    # top level, which describes its NVFP4 routed experts instead.
    quantization: dict[str, Any] = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    text_config = config.get("text_config")
    if has_nvfp4_routed_experts(config) and isinstance(text_config, dict):
        # NVFP4 experts cannot share a stacked bank with the MXFP8 shared expert.
        text_config["pack_shared_expert"] = False
        text_config["routed_expert_scales"] = True
        args = importlib.import_module(
            "mlx_vlm.models.minimax_m3_vl.config"
        ).TextConfig.from_dict(text_config)
        for layer_idx in range(args.num_hidden_layers):
            if not args.is_moe_layer(layer_idx):
                continue
            prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                quantization[f"{prefix}.switch_mlp.{proj}"] = dict(_NVFP4_QUANTIZATION)
    config["quantization"] = quantization


def _quantization_ignored_layers(config: Any) -> tuple[str, ...]:
    if not isinstance(config, dict):
        return ()

    ignored: list[str] = []
    for key in ("quantization_config", "quantization"):
        value = config.get(key)
        if isinstance(value, dict):
            layers = value.get("ignored_layers") or ()
            ignored.extend(str(layer) for layer in layers)

    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        value = text_config.get("quantization_config")
        if isinstance(value, dict):
            ignored.extend(str(layer) for layer in value.get("ignored_layers") or ())

    return tuple(dict.fromkeys(layer for layer in ignored if layer))


def _patch_nn_quantize_for_ignored_layers() -> None:
    import mlx.nn as nn

    original = nn.quantize
    if getattr(original, "_omlx_minimax_m3_compat", False):
        return

    def patched_quantize(module, *args, **kwargs):
        ignored_layers = _IGNORED_LAYER_STACK[-1] if _IGNORED_LAYER_STACK else ()
        class_predicate = kwargs.get("class_predicate")
        if ignored_layers and class_predicate is not None:

            def combined_predicate(path, submodule):
                if _is_ignored_layer(path, ignored_layers):
                    return False
                return class_predicate(path, submodule)

            kwargs["class_predicate"] = combined_predicate
        return original(module, *args, **kwargs)

    patched_quantize._omlx_minimax_m3_compat = True
    patched_quantize._omlx_original = original
    nn.quantize = patched_quantize


def _is_ignored_layer(path: str, ignored_layers: tuple[str, ...]) -> bool:
    return any(path == layer or path.startswith(f"{layer}.") for layer in ignored_layers)


@contextlib.contextmanager
def _ignored_layers_context(ignored_layers: tuple[str, ...]):
    _IGNORED_LAYER_STACK.append(ignored_layers)
    try:
        yield
    finally:
        _IGNORED_LAYER_STACK.pop()


def _build_minimax_message(
    prompt_utils: Any,
    model_name: str,
    prompt: Any,
    role: str,
    skip_image_token: bool,
    num_images: int,
):
    if not _is_minimax_model_type(model_name):
        return None
    if isinstance(prompt, list):
        prompt = prompt_utils.extract_text_from_content(prompt)
    return _format_minimax_message(
        prompt, role, skip_image_token=skip_image_token, num_images=num_images
    )


def _patch_prompt_utils(prompt_utils: Any) -> None:
    patch_prompt_utils_get_message_json(
        prompt_utils, "_omlx_minimax_m3_compat", _build_minimax_message
    )

    original_apply_chat_template = getattr(prompt_utils, "apply_chat_template", None)
    if original_apply_chat_template is None or getattr(
        original_apply_chat_template, "_omlx_minimax_m3_compat", False
    ):
        return

    def patched_apply_chat_template(
        processor,
        config,
        prompt,
        add_generation_prompt: bool = True,
        return_messages: bool = False,
        num_images: int = 0,
        num_audios: int = 0,
        **kwargs,
    ):
        model_type = _config_model_type(config)
        if not _is_minimax_model_type(model_type):
            return original_apply_chat_template(
                processor,
                config,
                prompt,
                add_generation_prompt=add_generation_prompt,
                return_messages=return_messages,
                num_images=num_images,
                num_audios=num_audios,
                **kwargs,
            )

        template_kwargs = dict(kwargs)
        _apply_minimax_thinking_kwargs(template_kwargs)
        messages = _build_minimax_messages(prompt, num_images=num_images)
        if return_messages:
            return messages
        return prompt_utils.get_chat_template(
            processor,
            messages,
            add_generation_prompt,
            **template_kwargs,
        )

    patched_apply_chat_template._omlx_minimax_m3_compat = True
    patched_apply_chat_template._omlx_original = original_apply_chat_template
    prompt_utils.apply_chat_template = patched_apply_chat_template


def _is_minimax_model_type(model_type: Any) -> bool:
    return isinstance(model_type, str) and model_type.lower() in _MINIMAX_MODEL_TYPES


def _config_model_type(config: Any) -> str | None:
    if isinstance(config, dict):
        value = config.get("model_type")
    else:
        value = getattr(config, "model_type", None)
    return value if isinstance(value, str) else None


# The release template is always adaptive and has no thinking_mode, but its
# instructions still mark a disabled turn by the </mm:think> prefix and an
# enabled one by <mm:think>. Its last output is the generation prompt, so this
# block restores the prefixes the earlier template rendered for thinking_mode.
_THINKING_MODE_PREFIX = (
    "{%- if add_generation_prompt and thinking_mode is defined -%}"
    "{%- if thinking_mode == 'disabled' -%}</mm:think>"
    "{%- elif thinking_mode == 'enabled' -%}<mm:think>"
    "{%- endif -%}"
    "{%- endif -%}"
)


def minimax_thinking_mode_template(template: Any) -> Any:
    """Return a MiniMax M3 chat template that renders ``thinking_mode``."""
    if (
        not isinstance(template, str)
        or "<mm:think>" not in template
        or "thinking_mode" in template
    ):
        return template
    return template + _THINKING_MODE_PREFIX


def _apply_minimax_thinking_kwargs(kwargs: dict[str, Any]) -> None:
    enable_thinking = kwargs.pop("enable_thinking", None)
    if "thinking_mode" in kwargs:
        return
    if enable_thinking is True:
        kwargs["thinking_mode"] = "enabled"
    elif enable_thinking is False:
        kwargs["thinking_mode"] = "disabled"


def _build_minimax_messages(prompt: Any, num_images: int = 0) -> list[dict[str, Any]]:
    if isinstance(prompt, str):
        return [_format_minimax_message(prompt, "user", num_images=num_images)]

    if isinstance(prompt, dict):
        return [_minimax_message_from_dict(prompt, fallback_num_images=num_images)]

    if isinstance(prompt, list):
        last_user_idx = _last_user_message_index(prompt)
        messages = []
        for idx, item in enumerate(prompt):
            if isinstance(item, str):
                messages.append(
                    _format_minimax_message(
                        item,
                        "user",
                        skip_image_token=idx != last_user_idx,
                        num_images=num_images if idx == last_user_idx else 0,
                    )
                )
            elif isinstance(item, dict):
                messages.append(
                    _minimax_message_from_dict(
                        item,
                        fallback_num_images=num_images if idx == last_user_idx else 0,
                        skip_image_token=idx != last_user_idx,
                    )
                )
            else:
                messages.append(
                    _format_minimax_message(str(item), "user", num_images=0)
                )
        return messages

    return [_format_minimax_message(str(prompt), "user", num_images=num_images)]


def _last_user_message_index(items: list[Any]) -> int:
    last_user_idx = -1
    for idx, item in enumerate(items):
        if isinstance(item, str):
            last_user_idx = idx
        elif isinstance(item, dict):
            role = item.get("role", "user")
            if role not in ("system", "assistant", "tool"):
                last_user_idx = idx
    return last_user_idx


def _minimax_message_from_dict(
    message: dict[str, Any],
    fallback_num_images: int = 0,
    skip_image_token: bool = False,
) -> dict[str, Any]:
    role = message.get("role", "user")
    if role == "tool" or "tool_calls" in message or "tool_call_id" in message:
        return dict(message)

    raw_content = message.get("content", "")
    num_images = _count_image_parts(raw_content) or fallback_num_images
    content = _extract_text_from_content(raw_content)
    return _format_minimax_message(
        content,
        role,
        skip_image_token=skip_image_token,
        num_images=num_images,
    )


def _format_minimax_message(
    prompt: Any,
    role: str,
    skip_image_token: bool = False,
    num_images: int = 0,
) -> dict[str, Any]:
    content = "" if prompt is None else str(prompt)
    if role == "user" and not skip_image_token and num_images > 0:
        content = ("]<]image[>[" * num_images) + content
    return {"role": role, "content": content}


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") in ("text", "input_text"):
                    parts.append(str(item.get("text") or item.get("content") or ""))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return "" if content is None else str(content)


def _count_image_parts(content: Any) -> int:
    if not isinstance(content, list):
        return 0
    count = 0
    for item in content:
        if isinstance(item, dict) and item.get("type") in (
            "image",
            "image_url",
            "input_image",
        ):
            count += 1
    return count


__all__ = ["apply_mlx_vlm_minimax_m3_compat_patch", "is_applied"]
