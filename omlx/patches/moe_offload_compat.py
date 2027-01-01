# SPDX-License-Identifier: Apache-2.0
"""Header-only eligibility checks for the experimental expert offload setting."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path

from ..oqh.format import is_oqh_config
from .mistral_large5.config import TextConfig

_INSPECT_CACHE_MAXSIZE = 128
_INSPECT_CACHE_LOCK = threading.Lock()
_INSPECT_CACHE: OrderedDict[tuple[str, tuple], tuple[bool, str]] = OrderedDict()


def clear_moe_offload_compat_cache() -> None:
    """Clear the cached MoE offload compatibility inspection results."""
    with _INSPECT_CACHE_LOCK:
        _INSPECT_CACHE.clear()


_SUPPORTED_TYPES = frozenset(
    {
        "deepseek_v41",
        "deepseek_v4",
        "qwen4_exp",
        "qwen4_moe",
        "qwen3_5_moe",
        "gemma4",
        "olmoe",
        "glm_moe_dsa",
        "glm5_next",
        "minicpmv4_7",
        "inkling2_loop",
        "mistral_large5",
        "bailing_hybrid",
    }
)

_OQH_TYPES = frozenset({"deepseek_v41"})


def moe_offload_compatibility(model_path, *, parsed_config=None):
    """Return eligibility and a reason without loading any model tensors."""
    try:
        path = Path(model_path).expanduser().resolve()
        config = path / "config.json"
        raw = (
            parsed_config
            if parsed_config is not None
            else json.loads(config.read_text())
        )
        if not isinstance(raw, dict):
            return False, "Could not verify the expert checkpoint layout."
        if raw.get("model_type") not in _SUPPORTED_TYPES:
            return False, "MoE expert offload is not supported for this model type."
        if is_oqh_config(raw) and raw.get("model_type") not in _OQH_TYPES:
            return (
                False,
                "MoE expert offload does not read oQh experts of this model type.",
            )
        files = [config, *path.glob("*.safetensors")]
        index = path / "model.safetensors.index.json"
        if index.exists():
            files.append(index)
        signature = tuple(
            (str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(files)
        )
        cache_key = (str(path), signature)
        with _INSPECT_CACHE_LOCK:
            cached = _INSPECT_CACHE.get(cache_key)
            if cached is not None:
                _INSPECT_CACHE.move_to_end(cache_key)
                return cached
        result = _inspect(str(path), raw)
        with _INSPECT_CACHE_LOCK:
            _INSPECT_CACHE[cache_key] = result
            _INSPECT_CACHE.move_to_end(cache_key)
            while len(_INSPECT_CACHE) > _INSPECT_CACHE_MAXSIZE:
                _INSPECT_CACHE.popitem(last=False)
        return result
    except (OSError, TypeError, ValueError, KeyError):
        return False, "Could not verify the expert checkpoint layout."


def _inspect(path, raw):
    kind = raw["model_type"]
    if kind == "deepseek_v41":
        from .deepseek_v41.moe_offload import estimate_expert_savings

        try:
            if estimate_expert_savings(path, 0.125) > 0:
                return True, ""
        except KeyError as error:
            return False, f"Could not read the expert layout: missing {error.args[0]}"
        except ValueError as error:
            return False, f"Could not read the expert layout: {error}"
        return False, "The checkpoint has no offloadable routed experts."

    from .moe_expert_offload import CheckpointExpertStore, _qwen35_checkpoint_prefix

    if kind == "mistral_large5":
        try:
            mistral_expert_layout(raw, CheckpointExpertStore(path))
        except (KeyError, ValueError) as error:
            return False, f"Could not read the expert layout: {error}"
        return True, ""

    text = raw.get("text_config", raw)
    if kind == "bailing_hybrid":
        count = int(text.get("num_experts") or 0)
        first_moe = int(text.get("first_k_dense_replace") or 0)
        moe_freq = int(text.get("moe_layer_freq") or 1)
    elif kind in ("glm_moe_dsa", "deepseek_v4", "glm5_next", "inkling2_loop"):
        count = int(text.get("n_routed_experts") or 0)
        first_moe = int(text.get("first_k_dense_replace") or 0)
        moe_freq = int(text.get("moe_layer_freq") or 1)
    else:
        count = int(text.get("num_experts") or 0)
        first_moe, moe_freq = 0, 1
    layers = int(text.get("num_hidden_layers") or 0)
    hidden = int(text.get("hidden_size") or 0)
    intermediate = int(
        text.get(
            "intermediate_size"
            if kind in ("olmoe", "inkling2_loop")
            else "moe_intermediate_size"
        )
        or 0
    )
    if min(count, layers, hidden, intermediate) <= 0 or (
        kind == "gemma4" and not text.get("enable_moe_block")
    ):
        return False, "The model does not have the supported MoE geometry."
    # glm5_next picks sparse layers per layer, not by frequency.
    sparse_layers = None
    if kind == "glm5_next":
        types = text.get("mlp_layer_types")
        if not isinstance(types, list) or len(types) != layers:
            return False, "The model does not have the supported MoE geometry."
        sparse_layers = {i for i, t in enumerate(types) if t == "sparse"}
        if not sparse_layers:
            return False, "The model does not have the supported MoE geometry."
    quant = raw.get("quantization", text.get("quantization"))
    if not isinstance(quant, dict):
        return False, "Expert offload requires an MLX quantized checkpoint."
    store = CheckpointExpertStore(path)
    if min(layers - first_moe, moe_freq) <= 0:
        return False, "The model does not have the supported MoE geometry."
    for layer in range(layers):
        if layer < first_moe or layer % moe_freq:
            continue  # dense layer (GLM's first_k_dense_replace)
        if sparse_layers is not None and layer not in sparse_layers:
            continue  # dense layer (glm5_next's mlp_layer_types)
        if kind in ("olmoe", "glm_moe_dsa", "bailing_hybrid"):
            parent = f"model.layers.{layer}.mlp"
            prefix = parent + ".switch_mlp"
        elif kind in ("qwen4_exp", "qwen4_moe", "qwen3_5_moe", "minicpmv4_7"):
            parent = f"language_model.model.layers.{layer}.mlp"
            prefix = parent + ".switch_mlp"
        elif kind == "deepseek_v4":
            parent = f"model.layers.{layer}.ffn"
            prefix = parent + ".switch_mlp"
        elif kind == "glm5_next":
            parent = f"language_model.model.layers.{layer}.mlp"
            prefix = parent + ".switch_mlp"
        elif kind == "inkling2_loop":
            parent = f"model.layers.{layer}.mlp"
            prefix = parent + ".experts"
        else:
            parent = f"language_model.model.layers.{layer}.experts"
            prefix = parent + ".switch_glu"
        if kind in ("qwen3_5_moe", "minicpmv4_7"):
            prefix = _qwen35_checkpoint_prefix(store, prefix)
        projs = (
            (("w13", 2 * intermediate, hidden), ("w2", hidden, intermediate))
            if kind == "inkling2_loop"
            else (
                ("gate_proj", intermediate, hidden),
                ("up_proj", intermediate, hidden),
                ("down_proj", hidden, intermediate),
            )
        )
        first = f"{prefix}.{projs[0][0]}.weight"
        if kind in (
            "deepseek_v4",
            "glm5_next",
            "qwen3_5_moe",
            "minicpmv4_7",
            "inkling2_loop",
            "bailing_hybrid",
        ) and not store.has(first):
            # These adapters read the stacked slabs positionally; a
            # per-expert layout wraps nothing.
            return False, f"Checkpoint is missing expert tensor: {first}"
        per_expert = not store.has(first)
        for proj, output, width in projs:
            key = prefix + "." + proj
            spec = quant.get(key, quant)
            if not isinstance(spec, dict):
                return False, f"Unsupported expert quantization: {key}"
            bits = spec.get("bits", 4)
            group = spec.get("group_size", 64)
            mode = spec.get("mode", "affine")
            modes = ("affine", "mxfp4", "mxfp8") + (
                ("nvfp4",) if kind == "inkling2_loop" else ()
            )
            if mode not in modes or bits not in (
                2,
                3,
                4,
                5,
                6,
                8,
            ):
                return False, f"Unsupported expert quantization: {key}"
            if mode == "nvfp4" and (
                not store.has(key + ".global_scale")
                or store.spec(key + ".global_scale") != ((count,), "F32")
            ):
                return False, f"Unsupported expert tensor shape or dtype: {key}"
            if (
                not isinstance(group, int)
                or group <= 0
                or width % group
                or width * bits % 32
            ):
                return False, f"Unsupported expert packing: {key}"
            fields = (
                ("weight", "scales", "biases")
                if mode == "affine"
                else ("weight", "scales")
            )
            for expert in range(count) if per_expert else (None,):
                base = f"{parent}.experts.{expert}.{proj}" if per_expert else key
                if store.has(base + ".bias"):
                    return False, "Per-expert linear bias is not supported."
                for field in fields:
                    name = base + "." + field
                    shape = (
                        output,
                        width * bits // 32 if field == "weight" else width // group,
                    )
                    if not per_expert:
                        shape = (count, *shape)
                    dtypes = (
                        {"U32"}
                        if field == "weight"
                        else ({"F16", "BF16", "F32"} if mode == "affine" else {"U8"})
                    )
                    if not store.has(name):
                        return False, f"Checkpoint is missing expert tensor: {name}"
                    actual_shape, dtype = store.spec(name)
                    if actual_shape != shape or dtype not in dtypes:
                        return (
                            False,
                            f"Unsupported expert tensor shape or dtype: {name}",
                        )
    return True, ""


def mistral_expert_layout(raw, store):
    """Return the routed trunk layers and their bytes per expert."""
    text = TextConfig.from_dict(raw["text_config"])
    count = text.n_routed_experts
    hidden = text.moe_latent_size
    intermediate = text.moe_intermediate_size
    if (
        min(count, hidden, intermediate) <= 0
        or not 1 <= text.num_experts_per_tok <= count
        or len(text.ffn_layer_types) != text.num_hidden_layers
    ):
        raise ValueError("Invalid Mistral MoE geometry")
    paths = [
        f"language_model.model.layers.{i}.mlp.switch_mlp"
        for i, kind in enumerate(text.ffn_layer_types)
        if kind == "moe"
    ]
    if not paths:
        raise ValueError("No routed Mistral expert layers")
    return count, _mistral_quantized_sizes(
        store, raw, count, hidden, intermediate, paths
    )


def _mistral_quantized_sizes(store, raw, count, hidden, intermediate, paths):
    quant = raw.get("quantization") or raw.get("quantization_config")
    if not isinstance(quant, dict):
        raise ValueError("Expert offload requires an MLX quantized checkpoint.")
    sizes = {}
    projs = (("w1", intermediate, hidden), ("w2", hidden, intermediate))
    for prefix in paths:
        if not store.has(f"{prefix}.{projs[0][0]}.weight"):
            raise ValueError(
                f"Checkpoint is missing expert tensor: {prefix}.{projs[0][0]}.weight"
            )
        total = 0
        for proj, output, width in projs:
            key = f"{prefix}.{proj}"
            spec = quant.get(key, quant)
            if not isinstance(spec, dict):
                raise ValueError(f"Unsupported expert quantization: {key}")
            bits = spec.get("bits", 4)
            group = spec.get("group_size", 64)
            mode = spec.get("mode", "affine")
            if mode not in ("affine", "mxfp4", "mxfp8") or bits not in (
                2,
                3,
                4,
                5,
                6,
                8,
            ):
                raise ValueError(f"Unsupported expert quantization: {key}")
            if (
                not isinstance(group, int)
                or group <= 0
                or width % group
                or width * bits % 32
            ):
                raise ValueError(f"Unsupported expert packing: {key}")
            fields = (
                ("weight", "scales", "biases")
                if mode == "affine"
                else ("weight", "scales")
            )
            if store.has(f"{key}.bias"):
                raise ValueError("Per-expert linear bias is not supported.")
            for field in fields:
                name = f"{key}.{field}"
                shape = (
                    count,
                    output,
                    width * bits // 32 if field == "weight" else width // group,
                )
                dtypes = (
                    {"U32"}
                    if field == "weight"
                    else ({"F16", "BF16", "F32"} if mode == "affine" else {"U8"})
                )
                if not store.has(name):
                    raise ValueError(f"Checkpoint is missing expert tensor: {name}")
                actual_shape, dtype = store.spec(name)
                if actual_shape != shape or dtype not in dtypes:
                    raise ValueError(
                        f"Unsupported expert tensor shape or dtype: {name}"
                    )
                item_bytes = (
                    4 if dtype in ("U32", "F32") else (1 if dtype == "U8" else 2)
                )
                total += shape[1] * shape[2] * item_bytes
        sizes[prefix] = total
    return sizes
