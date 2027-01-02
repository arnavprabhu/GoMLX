"""LoRA adapters applied on top of a loaded model.

The adapter stays separate from the base weights: each targeted projection is
wrapped so it returns base(x) + (x @ A) @ B. Merging the update into quantized
weights would round most of it away, so the base module is never changed.

Two on-disk formats are read:
- Hugging Face PEFT: adapter_config.json (peft_type LORA) + adapter_model.safetensors
- mlx-lm / mlx-vlm: adapter_config.json with lora_parameters + adapters.safetensors

Only projections inside the decoder layers can be targeted, plus the untied
LM head of Qwen4 models. Embeddings, vision towers and MoE experts are refused
with a reason.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .model_settings import is_qwen4_exp_model_type

CONFIG_FILE = "adapter_config.json"
PEFT_WEIGHTS = "adapter_model.safetensors"
MLX_WEIGHTS = "adapters.safetensors"

_PEFT_KEY = re.compile(
    r"^(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.default)?\.weight$"
)
_MLX_KEY = re.compile(r"^(.+)\.lora_([ab])$")
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
_LM_HEAD = re.compile(r"^(?:language_model\.)?lm_head$")
# Containers whose "layers.N" is not the language-model decoder stack.
_NON_DECODER = re.compile(r"vision|visual|audio|image|encoder|projector|mtp")

# PEFT options that change the forward beyond base(x) + scale * B(A(x)).
_PEFT_UNSUPPORTED = {
    "use_dora": "DoRA adapters",
    "modules_to_save": "adapters that also replace whole modules (modules_to_save)",
    "trainable_token_indices": "adapters that train token embeddings",
    "target_parameters": "adapters that target raw parameters such as MoE experts",
    "layer_replication": "adapters with layer replication",
    "use_qalora": "QA-LoRA adapters",
    "alora_invocation_tokens": "activated LoRA (aLoRA) adapters",
    "arrow_config": "Arrow multi-adapter routing",
    "lora_bias": "adapters with a LoRA bias",
    "fan_in_fan_out": "fan-in/fan-out (Conv1D) adapters",
    "loftq_config": "LoftQ adapters, which need their own quantized base,",
}
# Unconverted PiSSA, OLoRA and CorDA adapters are trained on a residual base.
_RESIDUAL_INITS = ("pissa", "olora", "corda")
# Router and expert projections: decode paths read their weights directly.
_MOE_PROJECTIONS = ("gate", "router", "shared_expert_gate")
_MAX_HEADER = 100 << 20
_NO_HEAD_ADAPTER = "this model does not take LM head adapters"


class AdapterError(ValueError):
    """The adapter cannot be applied; the message says why."""


@dataclass(frozen=True)
class AdapterInfo:
    """What the admin UI shows about an adapter folder."""

    path: str
    format: str  # "peft" or "mlx"
    base_model: str | None
    rank: int
    targets: tuple[str, ...]  # Projection names, e.g. ("down_proj", "q_proj")
    num_layers: int  # Highest decoder layer it touches + 1
    dims: tuple[int, ...]  # Input and output widths of the targeted projections
    size: int  # Weight file bytes on disk
    resident_bytes: int  # Bytes once loaded in a 16-bit activation dtype
    problem: str | None  # Why oMLX cannot apply it; None when it can

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format": self.format,
            "base_model": self.base_model,
            "rank": self.rank,
            "targets": list(self.targets),
            "num_layers": self.num_layers,
            "size": self.size,
            "problem": self.problem,
        }


@dataclass(frozen=True)
class _Spec:
    format: str
    weights: Path
    config: dict


class InklingLoRASegment(nn.Module):
    """A PEFT delta over one primary Inkling attention output segment."""

    def __init__(self, a: mx.array, b: mx.array):
        super().__init__()
        self.lora_a = a
        self.lora_b = b
        self.freeze()

    def __call__(self, x: mx.array, base: mx.array) -> mx.array:
        out = mx.addmm(base, x @ self.lora_a.T, self.lora_b)
        return out if out.dtype == base.dtype else out.astype(base.dtype)


class LoRALinear(nn.Module):
    """base(x) + x @ lora_a.T @ lora_b, with the LoRA scale folded into lora_b.

    lora_a is [rank, in] and lora_b is [rank, out], both row-contiguous: the
    layouts the small decode and verify matmuls read fastest.
    """

    def __init__(self, base: nn.Module, lora_a: mx.array, lora_b: mx.array):
        super().__init__()
        self.base = base
        self.lora_a = lora_a
        self.lora_b = lora_b
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        # One kernel for the up-projection and the add: decode is launch-bound.
        out = mx.addmm(y, x @ self.lora_a.T, self.lora_b)
        return out if out.dtype == y.dtype else out.astype(y.dtype)


def is_adapter_dir(path: Path) -> bool:
    return (path / CONFIG_FILE).is_file()


def _read_spec(path: Path) -> _Spec:
    try:
        config = json.loads((path / CONFIG_FILE).read_text())
    except (OSError, ValueError) as e:
        raise AdapterError(f"Cannot read {CONFIG_FILE}: {e}") from e
    if not isinstance(config, dict):
        raise AdapterError(f"{CONFIG_FILE} is not a JSON object")

    if "peft_type" in config:
        peft_type = str(config.get("peft_type") or "")
        if peft_type.upper() != "LORA":
            raise AdapterError(f"PEFT type {peft_type} is not supported, only LoRA")
        for key, label in _PEFT_UNSUPPORTED.items():
            if config.get(key):
                raise AdapterError(f"{label} are not supported")
        init = config.get("init_lora_weights")
        if isinstance(init, str) and init.lower().startswith(_RESIDUAL_INITS):
            raise AdapterError(
                f"{init} adapters need the residual base they were trained on; "
                "convert the adapter to plain LoRA first"
            )
        if config.get("bias") not in (None, "none"):
            raise AdapterError("adapters that train biases are not supported")
        if not isinstance(config.get("lora_alpha"), (int, float)):
            raise AdapterError("lora_alpha is missing from the adapter config")
        weights = path / PEFT_WEIGHTS
        fmt = "peft"
    else:
        fine_tune_type = config.get("fine_tune_type", "lora")
        if fine_tune_type == "dora":
            raise AdapterError("DoRA adapters are not supported")
        if fine_tune_type != "lora":
            raise AdapterError(f"fine_tune_type {fine_tune_type} is not a LoRA adapter")
        params = config.get("lora_parameters")
        if not isinstance(params, dict) or not isinstance(
            params.get("scale"), (int, float)
        ):
            raise AdapterError(
                "lora_parameters.scale is missing from the adapter config"
            )
        weights = path / MLX_WEIGHTS
        fmt = "mlx"
    if not weights.is_file():
        raise AdapterError(f"{weights.name} is missing")
    return _Spec(format=fmt, weights=weights, config=config)


def _header(path: Path) -> bytes:
    try:
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length > _MAX_HEADER:
                raise ValueError(f"header length {length}")
            return f.read(length)
    except (OSError, ValueError, struct.error) as e:
        raise AdapterError(f"Cannot read {path.name}: {e}") from e


def _header_shapes(path: Path) -> dict[str, list[int]]:
    try:
        header = json.loads(_header(path))
        header.pop("__metadata__", None)
        return {key: list(value["shape"]) for key, value in header.items()}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise AdapterError(f"{path.name} has a malformed safetensors header") from e


def _split_key(spec: _Spec, key: str) -> tuple[str, str] | None:
    """Return (module path, "a" | "b"), or None for a tensor that is not A or B."""
    match = (_PEFT_KEY if spec.format == "peft" else _MLX_KEY).match(key)
    if match is None:
        return None
    return match.group(1), match.group(2).lower()


def _a_in_rank(spec: _Spec, shape) -> tuple[int, int]:
    # PEFT stores A as [rank, in]; mlx stores lora_a as [in, rank].
    return (shape[1], shape[0]) if spec.format == "peft" else (shape[0], shape[1])


def _b_out_rank(spec: _Spec, shape) -> tuple[int, int]:
    # PEFT stores B as [out, rank]; mlx stores lora_b as [rank, out].
    return (shape[0], shape[1]) if spec.format == "peft" else (shape[1], shape[0])


def _location(module_path: str) -> tuple[int | None, str] | None:
    if _LM_HEAD.match(module_path):
        return None, "lm_head"
    match = _LAYER.search(module_path)
    if match is None or _NON_DECODER.search(module_path[: match.start()]):
        return None
    return int(match.group(1)), match.group(2)


def _pairs(spec: _Spec, shapes: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Group A and B by module path as {path: {"a": (key, shape), "b": ...}}.

    Raises for anything that cannot be applied.
    """
    pairs: dict[str, dict[str, Any]] = {}
    foreign = []
    for key, shape in shapes.items():
        split = _split_key(spec, key)
        if split is None or len(shape) != 2:
            foreign.append(key)
            continue
        pairs.setdefault(split[0], {})[split[1]] = (key, shape)
    if foreign:
        raise AdapterError(
            "the adapter holds tensors oMLX does not apply: " + ", ".join(foreign[:3])
        )
    if not pairs:
        raise AdapterError("the adapter holds no LoRA tensors")
    outside = []
    for module_path, pair in pairs.items():
        if set(pair) != {"a", "b"}:
            raise AdapterError(f"{module_path} is missing its LoRA A or B tensor")
        if _a_in_rank(spec, pair["a"][1])[1] != _b_out_rank(spec, pair["b"][1])[1]:
            raise AdapterError(f"{module_path} has LoRA A and B of different ranks")
        if _location(module_path) is None:
            outside.append(module_path)
    if outside:
        raise AdapterError(
            "only the LM head and projections inside the decoder layers can be "
            f"adapted; the adapter also targets {outside[0]}"
        )
    return pairs


def read_adapter_info(path: str | Path) -> AdapterInfo | None:
    """Describe an adapter folder; None when it is not one."""
    path = Path(path)
    if not is_adapter_dir(path):
        return None
    fmt, base_model, problem = "peft", None, None
    rank = num_layers = size = resident = 0
    targets: set[str] = set()
    dims: set[int] = set()
    try:
        raw = json.loads((path / CONFIG_FILE).read_text())
        if isinstance(raw, dict):
            fmt = "peft" if "peft_type" in raw else "mlx"
            base_model = raw.get("base_model_name_or_path") or raw.get("model")
        spec = _read_spec(path)
        size = spec.weights.stat().st_size
        pairs = _pairs(spec, _header_shapes(spec.weights))
        for module_path, pair in pairs.items():
            in_dims, r = _a_in_rank(spec, pair["a"][1])
            out_dims, _ = _b_out_rank(spec, pair["b"][1])
            layer, name = _location(module_path)
            rank = max(rank, r)
            if layer is not None:
                num_layers = max(num_layers, layer + 1)
            targets.add(name.removesuffix(".linear").rsplit(".", 1)[-1])
            dims.update((in_dims, out_dims))
            resident += 2 * r * (in_dims + out_dims)
    except (AdapterError, OSError, ValueError) as e:
        problem = str(e)
    return AdapterInfo(
        path=str(path),
        format=fmt,
        base_model=base_model if isinstance(base_model, str) else None,
        rank=rank,
        targets=tuple(sorted(targets)),
        num_layers=num_layers,
        dims=tuple(sorted(dims)),
        size=size,
        resident_bytes=resident,
        problem=problem,
    )


@functools.lru_cache(maxsize=64)
def _cached_info(path: str, stamps: tuple) -> AdapterInfo | None:
    return read_adapter_info(path)


def adapter_info(path: str | Path) -> AdapterInfo | None:
    """read_adapter_info, cached until the adapter config or weights change."""
    path = Path(path).expanduser()
    stamps = []
    for name in (CONFIG_FILE, PEFT_WEIGHTS, MLX_WEIGHTS):
        try:
            stat = (path / name).stat()
        except OSError:
            if name == CONFIG_FILE:
                return None
            continue
        stamps.append((name, stat.st_mtime_ns, stat.st_size))
    return _cached_info(str(path), tuple(stamps))


def _text_config(config: dict) -> dict:
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def compatibility_problem(info: AdapterInfo, model_config: dict) -> str | None:
    """Cheap check against a model config before loading; load checks every shape."""
    if info.problem:
        return info.problem
    text = _text_config(model_config)
    layers = text.get("num_hidden_layers") or text.get("n_layer")
    hidden = text.get("hidden_size")
    if not isinstance(layers, int) or not isinstance(hidden, int):
        return "the model config does not describe decoder layers"
    hybrid_pattern = text.get("hybrid_layer_pattern")
    max_layers = (
        max(layers, len(hybrid_pattern))
        if isinstance(hybrid_pattern, str) and hybrid_pattern
        else layers
    )
    if info.num_layers > max_layers:
        return (
            f"the adapter targets {info.num_layers} decoder layers; "
            f"the model has {layers}"
        )
    if hidden not in info.dims:
        return f"no adapted projection reads or writes the model width {hidden}"
    if "lm_head" in info.targets:
        if not is_qwen4_exp_model_type(model_config.get("model_type")):
            return _NO_HEAD_ADAPTER
        if text.get("tie_word_embeddings"):
            return "the model reuses its embeddings as the LM head"
    return None


def _scale_for(spec: _Spec, module_path: str, rank: int) -> float:
    if spec.format == "mlx":
        return float(spec.config["lora_parameters"]["scale"])
    alpha = float(spec.config["lora_alpha"])
    # PEFT matches pattern keys against the module name, or a dotted suffix of it.
    for pattern, value in (spec.config.get("alpha_pattern") or {}).items():
        if re.match(rf"(.*\.)?({pattern})$", module_path):
            alpha = float(value)
            break
    denominator = math.sqrt(rank) if spec.config.get("use_rslora") else rank
    return alpha / denominator


def _language_model(model: nn.Module) -> nn.Module:
    language_model = getattr(model, "language_model", None)
    return model if language_model is None else language_model


def _decoder_layers(model: nn.Module) -> list[nn.Module]:
    layers = getattr(_language_model(model), "layers", None)
    if not isinstance(layers, (list, tuple)) or not layers:
        raise AdapterError("this model does not expose its decoder layers")
    return list(layers)


def _linear_dims(module: nn.Module) -> tuple[int, int] | None:
    if isinstance(module, nn.QuantizedLinear):
        return module.weight.shape[1] * 32 // module.bits, module.weight.shape[0]
    if isinstance(module, nn.Linear):
        return module.weight.shape[1], module.weight.shape[0]
    in_dims = getattr(module, "input_dims", None)
    out_dims = getattr(module, "output_dims", None)
    if isinstance(in_dims, int) and isinstance(out_dims, int):
        return in_dims, out_dims
    return None


def _activation_dtype(module: nn.Module) -> mx.Dtype:
    floats = (mx.bfloat16, mx.float16, mx.float32)
    # Quantized scales, oQh row scales, then dense weights follow the activations.
    for name in ("scales", "rscale", "weight"):
        value = module.get(name)
        if isinstance(value, mx.array) and value.dtype in floats:
            return value.dtype
    for _, value in tree_flatten(module.parameters()):
        if value.dtype in floats:
            return value.dtype
    return mx.bfloat16


def _probe_out_dims(module: nn.Module, in_dims: int, dtype: mx.Dtype) -> int:
    """Output width of a projection type without dimension attributes."""
    try:
        out = module(mx.zeros((1, in_dims), dtype=dtype))
        mx.eval(out)
    except Exception as e:
        raise AdapterError(f"the projection does not take {in_dims} inputs: {e}") from e
    return out.shape[-1]


def _target(layer: nn.Module, name: str, *, allow_wrapped: bool = False) -> nn.Module:
    module = dict(layer.named_modules()).get(name)
    if module is None:
        raise AdapterError(f"the model has no projection {name}")
    if isinstance(module, LoRALinear):
        if allow_wrapped:
            module = module.base
        else:
            raise AdapterError(f"{name} already has an adapter")
    if "Switch" in type(module).__name__ or name.rsplit(".", 1)[-1] in _MOE_PROJECTIONS:
        raise AdapterError(f"{name} is a MoE router or expert, which is not supported")
    if module.children() and not hasattr(module, "input_dims"):
        raise AdapterError(f"{name} is not a linear projection")
    return module


def fingerprint(path: str | Path) -> str:
    """Hash of the adapter config, the weights header, size and modification time.

    It keys the SSD cache, so a replaced weights file gets a new one without
    reading every tensor a second time.
    """
    spec = _read_spec(Path(path).expanduser())
    stat = spec.weights.stat()
    digest = hashlib.blake2b(digest_size=8)
    digest.update(json.dumps(spec.config, sort_keys=True).encode())
    digest.update(_header(spec.weights))
    digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _mistral_part_widths(
    attn: nn.Module, fused_name: str
) -> tuple[tuple[str, int], ...]:
    """Return ``((part_name, out_width), ...)`` in fusion order for a Mistral Large 5 projection."""
    if fused_name == "wqkv_gate":
        return (
            ("wq", int(attn.q_dim)),
            ("wk", int(attn.k_dim)),
            ("wv", int(attn.v_dim)),
            ("wo_gate", int(attn.output_dim)),
        )
    if fused_name == "w_decay_beta":
        num_v = int(attn.num_v_heads)
        num_h = int(attn.num_householder)
        return (
            ("w_decay", num_v),
            ("w_beta", num_v * num_h),
        )
    if fused_name == "qkv_proj":
        return (
            ("wq", int(attn.q_size)),
            ("wk", int(attn.k_size)),
            ("wv", int(attn.v_size)),
        )
    raise AdapterError(f"unknown Mistral Large 5 fused projection {fused_name}")


def _from_mistral_release(
    model: nn.Module,
    spec: _Spec,
    pairs: dict[str, dict[str, Any]],
    weights: dict[str, mx.array],
    layers: list[nn.Module],
    *,
    allow_wrapped: bool = False,
) -> tuple[
    list[tuple[nn.Module, str, nn.Module, mx.array, mx.array]],
    dict[str, dict[str, Any]],
]:
    """Map Mistral Large 5 release PEFT sublayer adapters onto fused runtime projections.

    Uses lazy function-scoped imports so startup never imports mistral_large5 patches.
    Returns ``(plan_entries, remaining_pairs)``.
    """
    lm = _language_model(model)
    args = getattr(lm, "args", None) or getattr(lm, "config", None)
    model_type = getattr(lm, "model_type", None) or getattr(args, "model_type", None)
    pattern = getattr(args, "hybrid_layer_pattern", None)
    if model_type != "mistral_large5" and not isinstance(pattern, str):
        return [], pairs

    from .patches.mistral_large5.config import blocks_of_sublayers
    from .patches.mistral_large5.release import (
        FUSED_LINEAR_PART,
        GDP_LINEAR_FUSIONS,
        MQA_LINEAR_FUSIONS,
        rename_module,
    )

    blocks = (
        blocks_of_sublayers(pattern) if isinstance(pattern, str) and pattern else None
    )
    remaining: dict[str, dict[str, Any]] = {}
    # Grouped fused parts: {(block_idx, fused_name): [(part_name, module_path, a, b, scale)]}
    fused_groups: dict[
        tuple[int, str], list[tuple[str, str, mx.array, mx.array, float]]
    ] = {}
    plan: list[tuple[nn.Module, str, nn.Module, mx.array, mx.array]] = []

    for module_path, pair in pairs.items():
        loc = _location(module_path)
        if loc is None:
            remaining[module_path] = pair
            continue
        raw_index, name = loc
        if raw_index is None:
            remaining[module_path] = pair
            continue
        fused_match = FUSED_LINEAR_PART.fullmatch(name)
        renamed = None if fused_match else rename_module(name)
        if fused_match is None and renamed is None:
            remaining[module_path] = pair
            continue
        if blocks is not None:
            if raw_index >= len(blocks):
                raise AdapterError(
                    f"the adapter targets Mistral sublayer {raw_index}; "
                    f"the model has {len(blocks)} sublayers"
                )
            block_idx = blocks[raw_index]
        else:
            block_idx = raw_index
        if block_idx >= len(layers):
            raise AdapterError(
                f"the adapter targets layer {block_idx}; the model has {len(layers)}"
            )
        layer = layers[block_idx]
        a, b = weights[pair["a"][0]], weights[pair["b"][0]]
        if spec.format == "peft":
            b = b.T
        else:
            a = a.T
        scale = _scale_for(spec, module_path, a.shape[0])

        if fused_match is not None:
            part_name = fused_match.group(1)
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                raise AdapterError(
                    f"layer {block_idx} has no self_attn for {module_path}"
                )
            fusions = (
                GDP_LINEAR_FUSIONS if hasattr(attn, "wqkv_gate") else MQA_LINEAR_FUSIONS
            )
            fused_name = next(
                (fname for fname, parts in fusions if part_name in parts),
                None,
            )
            if fused_name is None:
                raise AdapterError(
                    f"{module_path} targets {part_name}, which does not belong to "
                    f"layer {block_idx}'s attention type"
                )
            fused_groups.setdefault((block_idx, fused_name), []).append(
                (part_name, module_path, a, b, scale)
            )
        else:
            assert renamed is not None
            base = _target(layer, renamed, allow_wrapped=allow_wrapped)
            dtype = _activation_dtype(base)
            dims = _linear_dims(base) or (
                a.shape[1],
                _probe_out_dims(base, a.shape[1], dtype),
            )
            if dims != (a.shape[1], b.shape[1]):
                raise AdapterError(
                    f"{module_path} is {dims[0]} -> {dims[1]}; the adapter "
                    f"expects {a.shape[1]} -> {b.shape[1]}"
                )
            a_c = mx.contiguous(a.astype(dtype))
            b_c = mx.contiguous((b * scale).astype(dtype))
            plan.append((layer, renamed, base, a_c, b_c))

    for (block_idx, fused_name), entries in fused_groups.items():
        layer = layers[block_idx]
        attn = layer.self_attn
        target_name = f"self_attn.{fused_name}"
        base = _target(layer, target_name, allow_wrapped=allow_wrapped)
        dtype = _activation_dtype(base)
        part_widths = _mistral_part_widths(attn, fused_name)
        expected_total = sum(width for _, width in part_widths)
        dims = _linear_dims(base) or (
            entries[0][2].shape[1],
            _probe_out_dims(base, entries[0][2].shape[1], dtype),
        )
        in_dims, out_dims = dims
        if out_dims != expected_total:
            raise AdapterError(
                f"layer {block_idx} {target_name} output width {out_dims} does not "
                f"match sum of Mistral release parts {expected_total}"
            )
        offsets: dict[str, tuple[int, int]] = {}
        cursor = 0
        for pname, width in part_widths:
            offsets[pname] = (cursor, width)
            cursor += width
        seen_parts: set[str] = set()
        a_blocks: list[mx.array] = []
        b_blocks: list[mx.array] = []
        for part_name, module_path, a, b, scale in entries:
            if part_name in seen_parts:
                raise AdapterError(
                    f"duplicate Mistral release adapter for layer {block_idx} {part_name}"
                )
            seen_parts.add(part_name)
            start, width = offsets[part_name]
            if (in_dims, width) != (a.shape[1], b.shape[1]):
                raise AdapterError(
                    f"{module_path} is {in_dims} -> {width}; the adapter "
                    f"expects {a.shape[1]} -> {b.shape[1]}"
                )
            a_blocks.append(a.astype(dtype))
            b_scaled = (b * scale).astype(dtype)
            rank = b_scaled.shape[0]
            pieces: list[mx.array] = []
            if start > 0:
                pieces.append(mx.zeros((rank, start), dtype=dtype))
            pieces.append(b_scaled)
            trailing = out_dims - (start + width)
            if trailing > 0:
                pieces.append(mx.zeros((rank, trailing), dtype=dtype))
            b_blocks.append(mx.concatenate(pieces, axis=1))
        fused_a = mx.contiguous(mx.concatenate(a_blocks, axis=0))
        fused_b = mx.contiguous(mx.concatenate(b_blocks, axis=0))
        plan.append((layer, target_name, base, fused_a, fused_b))

    return plan, remaining


def _reset_projection_state(model: nn.Module) -> None:
    """Invalidate cached/compiled projection state on patched model modules."""
    for _, mod in model.named_modules():
        reset = getattr(mod, "reset_projection_state", None)
        if callable(reset):
            reset()


@dataclass(frozen=True)
class _LoadedAdapter:
    path: str
    signature: str
    plans: tuple[tuple[nn.Module, str, mx.array, mx.array], ...]
    sidecars: tuple[tuple[nn.Module, str, mx.array, mx.array], ...]


def _plan_adapter(
    model: nn.Module,
    path: str | Path,
    *,
    allow_wrapped: bool = False,
) -> tuple[
    str,
    list[tuple[nn.Module, str, nn.Module, mx.array, mx.array]],
    list[tuple[nn.Module, nn.Module, str, mx.array, mx.array]],
]:
    path = Path(path).expanduser()
    if not path.is_dir():
        raise AdapterError(f"LoRA adapter folder not found: {path}")
    spec = _read_spec(path)
    loaded_weights = mx.load(str(spec.weights))
    if not isinstance(loaded_weights, dict):
        raise AdapterError(f"Expected safetensors weight dictionary in {spec.weights}")
    weights: dict[str, mx.array] = loaded_weights
    pairs = _pairs(spec, {key: list(value.shape) for key, value in weights.items()})
    layers = _decoder_layers(model)

    plan, remaining = _from_mistral_release(
        model, spec, pairs, weights, layers, allow_wrapped=allow_wrapped
    )
    sidecars: list[tuple[nn.Module, nn.Module, str, mx.array, mx.array]] = []
    for module_path, pair in remaining.items():
        loc = _location(module_path)
        assert loc is not None
        index, name = loc
        if index is not None and index >= len(layers):
            raise AdapterError(
                f"the adapter targets layer {index}; the model has {len(layers)}"
            )
        parent = _language_model(model) if index is None else layers[index]
        if index is None and not is_qwen4_exp_model_type(
            getattr(parent, "model_type", None)
        ):
            raise AdapterError(_NO_HEAD_ADAPTER)
        inkling = None
        segment = None
        if name.startswith("self_attn.") and name.endswith(".linear"):
            attn = getattr(parent, "attn", None)
            segment = name[len("self_attn.") : -len(".linear")]
            if (
                attn is not None
                and spec.format == "peft"
                and segment in ("q_proj", "k_proj", "v_proj", "o_proj")
            ):
                from .patches.inkling2.model import Inkling2Attention

                if isinstance(attn, Inkling2Attention):
                    inkling = attn
        sidecar = inkling is not None and segment != "o_proj"
        target = "attn.o_proj" if inkling is not None else name
        if sidecar:
            assert inkling is not None and segment is not None
            if (
                not allow_wrapped
                and getattr(inkling, "lora_" + segment, None) is not None
            ):
                raise AdapterError(f"{name} already has an adapter")
            base = inkling.in_proj if inkling.sliding else getattr(inkling, segment)
            if isinstance(base, LoRALinear) and allow_wrapped:
                base = base.base
        else:
            base = _target(parent, target, allow_wrapped=allow_wrapped)
        # A as [rank, in] and B as [rank, out], whatever the file stores.
        a, b = weights[pair["a"][0]], weights[pair["b"][0]]
        if spec.format == "peft":
            b = b.T
        else:
            a = a.T
        dtype = _activation_dtype(base)
        dims = _linear_dims(base) or (
            a.shape[1],
            _probe_out_dims(base, a.shape[1], dtype),
        )
        if sidecar:
            assert inkling is not None and segment is not None
            if segment == "q_proj":
                dims = (dims[0], inkling.n_heads * inkling.head_dim)
            else:
                dims = (dims[0], inkling.dkv)
        if dims != (a.shape[1], b.shape[1]):
            raise AdapterError(
                f"{module_path} is {dims[0]} -> {dims[1]}; the adapter "
                f"expects {a.shape[1]} -> {b.shape[1]}"
            )
        scale = _scale_for(spec, module_path, a.shape[0])
        a = mx.contiguous(a.astype(dtype))
        b = mx.contiguous((b * scale).astype(dtype))
        if sidecar:
            assert inkling is not None and segment is not None
            sidecars.append((parent, inkling, segment, a, b))
        else:
            plan.append((parent, target, base, a, b))

    for layer, attn, *_ in sidecars:
        if attn.sliding:
            in_proj = attn.in_proj
            if isinstance(in_proj, LoRALinear) and allow_wrapped:
                in_proj = in_proj.base
            if type(in_proj) not in (nn.Linear, nn.QuantizedLinear) or any(
                planned_layer is layer and planned_name == "attn.in_proj"
                for planned_layer, planned_name, *_ in plan
            ):
                raise AdapterError(
                    "cannot combine an Inkling attention sidecar with a wrapped in_proj"
                )

    signature = fingerprint(path)
    return signature, plan, sidecars


class AdapterSwitch:
    """Lazy multi-LoRA switcher sharing one loaded base model.

    Base requests keep the original load-time packed projections, oQh fused
    MLPs, and SymBlock fused norms untouched until the first ``select(path)``
    activates an adapter. Switching back to ``select(None)`` unwraps all
    projections and restores all released fused classes.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._adapters: dict[str, _LoadedAdapter] = {}
        self._active: str | None = None
        self._bases: dict[tuple[int, str], tuple[nn.Module, str, nn.Module]] = {}
        self._active_sidecars: list[tuple[nn.Module, str]] = []
        self._released_oqh: list[tuple[nn.Module, type]] = []
        self._released_sym: list[tuple[nn.Module, type]] = []
        self._active_adapter_provider: Any = None

    def set_active_adapter_provider(self, provider: Any) -> None:
        """Register a callback returning adapter paths currently used by active batches."""
        self._active_adapter_provider = provider

    @staticmethod
    def _norm(path: str | Path) -> str:
        return str(Path(path).expanduser())

    @property
    def active(self) -> str | None:
        return self._active

    @property
    def loaded_paths(self) -> tuple[str, ...]:
        return tuple(self._adapters.keys())

    def has_adapter(self, path: str | Path) -> bool:
        return self._norm(path) in self._adapters

    def cache_key(self, path: str | Path | None) -> str | None:
        if not path:
            return None
        loaded = self._adapters.get(self._norm(path))
        return f"lora:{loaded.signature}" if loaded is not None else None

    def load(self, path: str | Path) -> int:
        """Validate and load adapter weights without mutating base projections."""
        key = self._norm(path)
        existing = self._adapters.get(key)
        if existing is not None:
            return len(existing.plans) + len(existing.sidecars)
        signature, plan, sidecars = _plan_adapter(self.model, key, allow_wrapped=True)
        mx.eval([(entry[3], entry[4]) for entry in plan + sidecars])
        loaded = _LoadedAdapter(
            path=key,
            signature=signature,
            plans=tuple((p, name, a, b) for p, name, _, a, b in plan),
            sidecars=tuple((attn, seg, a, b) for _, attn, seg, a, b in sidecars),
        )
        self._adapters[key] = loaded
        return len(loaded.plans) + len(loaded.sidecars)

    def unload(self, path: str | Path) -> None:
        """Remove a loaded adapter, switching back to base first if active."""
        key = self._norm(path)
        if self._active == key:
            self.select(None)
        self._adapters.pop(key, None)

    def sync(
        self,
        paths: list[str] | tuple[str, ...] | set[str],
        *,
        protected_paths: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> dict[str, str]:
        """Synchronize loaded adapters to match ``paths``; return ``{path: error}``.

        Adapters still referenced by active scheduler batches are retained
        (deferred for a later sync) instead of being unloaded mid-step; the
        scheduler's next adapter selection restores/removes them when idle.
        """
        wanted: dict[str, str] = {}
        for raw in paths:
            if raw:
                wanted[self._norm(raw)] = str(raw)
        protected: set[str] = set()
        if protected_paths is not None:
            for raw in protected_paths:
                if raw:
                    protected.add(self._norm(raw))
        elif self._active_adapter_provider is not None:
            try:
                active_paths = self._active_adapter_provider() or ()
            except Exception:
                active_paths = ()
            for raw in active_paths:
                if raw:
                    protected.add(self._norm(raw))
        else:
            # Direct callers without a scheduler: never tear down the adapter
            # currently selected on the model.
            if self._active is not None and self._active not in wanted:
                protected.add(self._active)
        for existing in list(self._adapters.keys()):
            if existing not in wanted and existing not in protected:
                self.unload(existing)
        failures: dict[str, str] = {}
        for norm, raw in wanted.items():
            if norm in self._adapters:
                continue
            try:
                self.load(norm)
            except (AdapterError, OSError, ValueError) as exc:
                failures[raw] = str(exc)
        return failures

    def _restore_base_modules(self) -> None:
        for parent, name, orig_base in self._bases.values():
            parent.update_modules(tree_unflatten([(name, orig_base)]))
        self._bases.clear()
        for attn, segment in self._active_sidecars:
            setattr(attn, "lora_" + segment, None)
            attn.__dict__.pop("_omlx_lora_signature", None)
        self._active_sidecars.clear()
        for mod, cls in self._released_oqh:
            mod.__class__ = cls
        self._released_oqh.clear()
        for mod, cls in self._released_sym:
            mod.__class__ = cls
        self._released_sym.clear()

    def select(self, path: str | Path | None) -> None:
        """Activate ``path`` (or ``None`` for base). No-op when already active."""
        key = self._norm(path) if path else None
        if key == self._active:
            return
        if key is not None and key not in self._adapters:
            raise AdapterError(f"LoRA adapter is not loaded: {key}")

        if self._active is not None:
            self._restore_base_modules()

        if key is not None:
            loaded = self._adapters[key]
            for attn, segment, a, b in loaded.sidecars:
                setattr(attn, "lora_" + segment, InklingLoRASegment(a, b))
                object.__setattr__(attn, "_omlx_lora_signature", loaded.signature)
                self._active_sidecars.append((attn, segment))
            for parent, name, a, b in loaded.plans:
                orig_base = dict(parent.named_modules())[name]
                self._bases[(id(parent), name)] = (parent, name, orig_base)
                wrapped = LoRALinear(orig_base, a, b)
                if name != "lm_head":
                    object.__setattr__(
                        wrapped, "_omlx_lora_signature", loaded.signature
                    )
                parent.update_modules(tree_unflatten([(name, wrapped)]))
            from .oqh import runtime as oqh_runtime

            self._released_oqh.extend(oqh_runtime.release_wrapped(self.model))
            from . import sym_block_int

            self._released_sym.extend(sym_block_int.release_wrapped(self.model))

        _reset_projection_state(self.model)
        self._active = key


def apply_adapter(model: nn.Module, path: str | Path) -> int:
    """Wrap the projections the adapter targets; return how many were wrapped.

    Every target is checked before any module is replaced, so a refused
    adapter leaves the model unchanged.
    """
    signature, plan, sidecars = _plan_adapter(model, path, allow_wrapped=False)
    for _, attn, segment, a, b in sidecars:
        setattr(attn, "lora_" + segment, InklingLoRASegment(a, b))
        object.__setattr__(attn, "_omlx_lora_signature", signature)
    for layer, name, base, a, b in plan:
        wrapped = LoRALinear(base, a, b)
        # Plain attribute: read by the SSD cache numerics revision.
        if name != "lm_head":
            object.__setattr__(wrapped, "_omlx_lora_signature", signature)
        layer.update_modules(tree_unflatten([(name, wrapped)]))
    # oQh fused MLPs and GoMLX SymBlock fused norms read unwrapped projections.
    from .oqh import runtime as oqh_runtime

    oqh_runtime.release_wrapped(model)
    from . import sym_block_int

    sym_block_int.release_wrapped(model)
    _reset_projection_state(model)
    mx.eval([(entry[3], entry[4]) for entry in plan + sidecars])
    return len(plan) + len(sidecars)
