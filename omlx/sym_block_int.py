# SPDX-License-Identifier: Apache-2.0
"""GoMLX Symmetric Block-Integer quantization (W8S / W6S / W4S, GS=128).

Provides symmetric zero-point-free block-integer weights with optional
block-Hadamard (FWHT-128) rotation and MSE-optimal block clipping:

- Prefill (M >= a8_min_tokens, N % 64 == 0): fused FWHT-128 + GS=128 Stage A
  (zero Ra, zero bias) feeding the M5 Metal 4 NAX INT8 x INT8 -> INT32 GEMM.
- Decode / small-M: optional FWHT-128 + symmetric A16 GEMV (lossless BF16/FP16
  activations, 1 FMA per weight).
- Checkpoint format: standard safetensors with ``quantization_config.quant_method
  == "gomlx_sym_block_int"`` so ``omlx serve`` loads it transparently.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from omlx.custom_kernels.quant_matmul import fast

logger = logging.getLogger(__name__)

SYM_QUANT_METHOD = "gomlx_sym_block_int"
SYM_GROUP_SIZE = 128
SYM_SUPPORTED_BITS = (4, 6, 8)
_DEFAULT_A8_MIN_TOKENS = 16

# Sensitivity-matched presets: (dense_bits, mlp_bits)
PRESETS: dict[str, tuple[int, int]] = {
    "w8s": (8, 8),
    "w6s": (6, 6),
    "w4s": (4, 4),
    "hybrid_w6_w4": (6, 4),
    "hybrid_w8_w4": (8, 4),
    "dense_w6s": (6, 6),
    "dense_w8s": (8, 8),
}
_DENSE_ONLY_PRESETS = frozenset(("dense_w6s", "dense_w8s"))
_DENSE_SKIP_MARKERS = (
    "hyper_connection",
    "shared_expert_gate",
    ".ple.",
    "visual.",
    "vision_tower",
    "mtp.",
    "switch_mlp",
    "embed",
)

_MLP_MARKERS = (
    ".feed_forward.",
    ".mlp.",
    ".w1",
    ".w2",
    ".w3",
    ".gate_proj",
    ".up_proj",
    ".down_proj",
    ".switch_mlp.",
)
_SENSITIVE_MARKERS = (
    "lm_head",
    "embed",
    "shared_expert",
    "self_attn",
    "linear_attn",
    "conv",
    "indexer",
    "hyper_connection",
)


def _is_mlp_body_path(path: str, total_layers: int) -> bool:
    if any(m in path for m in _SENSITIVE_MARKERS):
        return False
    if not any(m in path for m in _MLP_MARKERS):
        return False
    # Keep first and last transformer layers at the higher precision tier.
    if total_layers >= 4:
        if ".layers.0." in path or f".layers.{total_layers - 1}." in path:
            return False
    return True


def pack_sym_weights(
    weight: mx.array,
    bits: int,
    *,
    hadamard: bool = True,
    mse_clip: bool = True,
) -> tuple[mx.array, mx.array]:
    """Quantize a 2D [N, K] float16/bfloat16 weight into packed W{4,6,8}S.

    Returns ``(packed_weight uint32 [N, K*bits/32], scales [N, K/128])``.
    """
    if bits not in SYM_SUPPORTED_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {SYM_SUPPORTED_BITS}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {weight.shape}")
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if K % SYM_GROUP_SIZE != 0:
        raise ValueError(f"K={K} must be a multiple of {SYM_GROUP_SIZE}")
    if weight.dtype not in (mx.float16, mx.bfloat16):
        weight = weight.astype(mx.bfloat16)

    w_rot = fast.sym_fwht_128(mx.contiguous(weight)) if hadamard else weight
    wf = w_rot.astype(mx.float32).reshape(N, K // SYM_GROUP_SIZE, SYM_GROUP_SIZE)
    qmax = float((1 << (bits - 1)) - 1)
    amax = mx.max(mx.abs(wf), axis=-1)

    if mse_clip and bits < 8:
        # Per-block grid search for MSE-optimal clipping threshold.
        best_err = mx.full(amax.shape, float("inf"), dtype=mx.float32)
        best_amax = amax
        alphas = (0.78, 0.84, 0.90, 0.95, 1.00) if bits == 4 else (0.86, 0.92, 0.96, 1.00)
        for alpha in alphas:
            cand = amax * alpha
            sc_f = mx.where(cand > 0, cand / qmax, 0.0)
            inv = mx.where(sc_f > 0, 1.0 / sc_f, 0.0)
            q_c = mx.clip(mx.round(wf * inv[..., None]), -qmax, qmax)
            err = mx.mean((wf - q_c * sc_f[..., None]) ** 2, axis=-1)
            better = err < best_err
            best_err = mx.where(better, err, best_err)
            best_amax = mx.where(better, cand, best_amax)
        amax = best_amax

    scales = mx.where(amax > 0, amax / qmax, 0.0).astype(weight.dtype)
    scales_f = scales.astype(mx.float32)
    inv = mx.where(scales_f > 0, 1.0 / scales_f, 0.0)
    q = (
        mx.clip(mx.round(wf * inv[..., None]), -qmax, qmax)
        .astype(mx.int32)
        .reshape(N, K // 16, 4, 4)
    )

    if bits == 8:
        packed = q.astype(mx.int8).reshape(N, K).view(mx.uint32).reshape(N, K // 4)
        return mx.contiguous(packed), mx.contiguous(scales)

    if bits == 4:
        u = (q + 8).astype(mx.uint32)
        b0 = u[:, :, 0, :] | (u[:, :, 1, :] << 4)
        b1 = u[:, :, 2, :] | (u[:, :, 3, :] << 4)
        w0 = b0[:, :, 0] | (b0[:, :, 1] << 8) | (b0[:, :, 2] << 16) | (b0[:, :, 3] << 24)
        w1 = b1[:, :, 0] | (b1[:, :, 1] << 8) | (b1[:, :, 2] << 16) | (b1[:, :, 3] << 24)
        packed = mx.stack([w0, w1], axis=-1).reshape(N, K // 8)
        return mx.contiguous(packed), mx.contiguous(scales)

    u = (q + 32).astype(mx.uint32)
    lo = u & 0xF
    hi = (u >> 4) & 0x3
    b0 = lo[:, :, 0, :] | (lo[:, :, 1, :] << 4)
    b1 = lo[:, :, 2, :] | (lo[:, :, 3, :] << 4)
    b2 = (
        hi[:, :, 0, :]
        | (hi[:, :, 1, :] << 2)
        | (hi[:, :, 2, :] << 4)
        | (hi[:, :, 3, :] << 6)
    )
    w0 = b0[:, :, 0] | (b0[:, :, 1] << 8) | (b0[:, :, 2] << 16) | (b0[:, :, 3] << 24)
    w1 = b1[:, :, 0] | (b1[:, :, 1] << 8) | (b1[:, :, 2] << 16) | (b1[:, :, 3] << 24)
    w2 = b2[:, :, 0] | (b2[:, :, 1] << 8) | (b2[:, :, 2] << 16) | (b2[:, :, 3] << 24)
    packed = mx.stack([w0, w1, w2], axis=-1).reshape(N, (K // 16) * 3)
    return mx.contiguous(packed), mx.contiguous(scales)


class SymBlockLinear(nn.Module):
    """Symmetric block-integer (W8S/W6S/W4S, GS=128) linear projection."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        bits: int = 6,
        *,
        hadamard: bool = True,
        bias: bool = False,
        dtype: mx.Dtype = mx.bfloat16,
        a8_min_tokens: int = _DEFAULT_A8_MIN_TOKENS,
    ) -> None:
        super().__init__()
        if bits not in SYM_SUPPORTED_BITS:
            raise ValueError(f"Unsupported bits={bits}")
        if input_dims % SYM_GROUP_SIZE != 0:
            raise ValueError(
                f"input_dims={input_dims} must be divisible by {SYM_GROUP_SIZE}"
            )
        self.input_dims = int(input_dims)
        self.output_dims = int(output_dims)
        self.bits = int(bits)
        self.group_size = SYM_GROUP_SIZE
        self.hadamard = bool(hadamard)
        self.a8_min_tokens = int(a8_min_tokens)
        self.weight = mx.zeros(
            (self.output_dims, (self.input_dims * self.bits) // 32), dtype=mx.uint32
        )
        self.scales = mx.zeros(
            (self.output_dims, self.input_dims // SYM_GROUP_SIZE), dtype=dtype
        )
        if bias:
            self.bias = mx.zeros((self.output_dims,), dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        x_in = mx.contiguous(x)
        if x_in.dtype != self.scales.dtype:
            x_in = x_in.astype(self.scales.dtype)
        m = x_in.size // int(x_in.shape[-1])
        if (
            m >= self.a8_min_tokens
            and self.output_dims % 64 == 0
            and fast.sym_int_nax_available()
        ):
            qa, sa = fast.sym_a8_stage_a(x_in, hadamard=self.hadamard)
            out = fast.sym_qmm_t_nax(qa, sa, self.weight, self.scales, self.bits)
        else:
            if self.hadamard and m > 1:
                x_in = fast.sym_fwht_128(x_in)
                out = fast.sym_qmv(
                    x_in, self.weight, self.scales, self.bits, hadamard=False
                )
            else:
                out = fast.sym_qmv(
                    x_in, self.weight, self.scales, self.bits, hadamard=self.hadamard
                )
        if "bias" in self:
            out = out + self.bias
        return out

    @classmethod
    def from_linear(
        cls,
        linear: nn.Module,
        *,
        bits: int = 6,
        hadamard: bool = True,
        mse_clip: bool = True,
        a8_min_tokens: int = _DEFAULT_A8_MIN_TOKENS,
    ) -> "SymBlockLinear":
        """Convert an ``nn.Linear`` or ``nn.QuantizedLinear`` to ``SymBlockLinear``."""
        if isinstance(linear, nn.QuantizedLinear):
            w = mx.dequantize(
                linear.weight,
                linear.scales,
                linear.biases,
                group_size=linear.group_size,
                bits=linear.bits,
                mode=linear.mode,
            )
            dtype = linear.scales.dtype
        elif isinstance(linear, nn.Linear):
            w = linear.weight
            dtype = w.dtype if w.dtype in (mx.float16, mx.bfloat16) else mx.bfloat16
        else:
            raise TypeError(f"Unsupported linear type: {type(linear)}")

        out_dims, in_dims = int(w.shape[0]), int(w.shape[1])
        has_bias = "bias" in linear and linear.bias is not None
        layer = cls(
            in_dims,
            out_dims,
            bits=bits,
            hadamard=hadamard,
            bias=has_bias,
            dtype=dtype,
            a8_min_tokens=a8_min_tokens,
        )
        packed, scales = pack_sym_weights(
            w.astype(dtype), bits, hadamard=hadamard, mse_clip=mse_clip
        )
        layer.weight = packed
        layer.scales = scales
        if has_bias:
            layer.bias = linear.bias.astype(dtype)
        mx.eval(layer.weight, layer.scales)
        return layer


def _sym_stacked_weights(
    linears: tuple[SymBlockLinear, ...],
) -> tuple[mx.array, mx.array, list[int]] | None:
    """Row-concatenate uniform SymBlockLinear weights once with zero extra RAM."""
    if len(linears) < 2:
        return None
    first = linears[0]
    bits = first.bits
    hadamard = first.hadamard
    dtype = first.scales.dtype
    if not all(
        lin.bits == bits
        and lin.hadamard == hadamard
        and lin.scales.dtype == dtype
        and "bias" not in lin
        for lin in linears
    ):
        return None
    key = tuple((id(lin), id(lin.weight), id(lin.scales)) for lin in linears)
    cached = getattr(first, "_sym_stacked_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2], cached[3]

    weights = mx.concatenate([lin.weight for lin in linears], axis=0)
    scales = mx.concatenate([lin.scales for lin in linears], axis=0)
    mx.eval(weights, scales)
    splits: list[int] = []
    offset = 0
    for lin in linears:
        rows = lin.output_dims
        lin.weight = weights[offset : offset + rows]
        lin.scales = scales[offset : offset + rows]
        offset += rows
        splits.append(offset)
    splits.pop()
    mx.eval([(lin.weight, lin.scales) for lin in linears])
    mx.clear_cache()
    new_key = tuple((id(lin), id(lin.weight), id(lin.scales)) for lin in linears)
    first._sym_stacked_cache = (new_key, weights, scales, splits)
    return weights, scales, splits


def sym_block_stacked_call(
    x: mx.array, linears: tuple[SymBlockLinear, ...]
) -> tuple[mx.array, list[int]] | None:
    """Run uniform ``SymBlockLinear`` projections in one fused launch, returning ``(out, splits)``."""
    stacked = _sym_stacked_weights(linears)
    if stacked is None:
        return None
    first = linears[0]
    weights, scales, splits = stacked
    x_in = mx.contiguous(x)
    if x_in.dtype != first.scales.dtype:
        x_in = x_in.astype(first.scales.dtype)
    m = x_in.size // int(x_in.shape[-1])
    hadamard = first.hadamard
    if (
        m >= first.a8_min_tokens
        and int(weights.shape[0]) % 64 == 0
        and fast.sym_int_nax_available()
    ):
        qa, sa = fast.sym_a8_stage_a(x_in, hadamard=hadamard)
        out = fast.sym_qmm_t_nax(qa, sa, weights, scales, first.bits)
    elif hadamard and m > 1:
        out = fast.sym_qmv(
            fast.sym_fwht_128(x_in), weights, scales, first.bits, hadamard=False
        )
    else:
        out = fast.sym_qmv(x_in, weights, scales, first.bits, hadamard=hadamard)
    return out, splits


def sym_block_shared_call(
    x: mx.array, linears: tuple[SymBlockLinear, ...]
) -> tuple[mx.array, ...]:
    """Run several ``SymBlockLinear`` projections sharing one Stage A or FWHT-128.

    Works even across mixed bit widths (e.g., W8S + W4S) because all bit widths
    share the same natural-order GS=128 activation representation.
    """
    stacked_res = sym_block_stacked_call(x, linears)
    if stacked_res is not None:
        out, splits = stacked_res
        return tuple(mx.split(out, splits, axis=-1))

    first = linears[0]
    x_in = mx.contiguous(x)
    if x_in.dtype != first.scales.dtype:
        x_in = x_in.astype(first.scales.dtype)
    m = x_in.size // int(x_in.shape[-1])
    hadamard = first.hadamard
    use_nax = (
        m >= first.a8_min_tokens
        and fast.sym_int_nax_available()
        and all(
            lin.output_dims % 64 == 0 and lin.hadamard == hadamard for lin in linears
        )
    )
    if use_nax:
        qa, sa = fast.sym_a8_stage_a(x_in, hadamard=hadamard)
        outs = []
        for lin in linears:
            y = fast.sym_qmm_t_nax(qa, sa, lin.weight, lin.scales, lin.bits)
            if "bias" in lin:
                y = y + lin.bias
            outs.append(y)
        return tuple(outs)

    shared_x = (
        fast.sym_fwht_128(x_in)
        if m > 1 and hadamard and all(lin.hadamard for lin in linears)
        else None
    )
    outs = []
    for lin in linears:
        if shared_x is not None:
            y = fast.sym_qmv(shared_x, lin.weight, lin.scales, lin.bits, hadamard=False)
        elif m > 1 and lin.hadamard:
            y = fast.sym_qmv(
                fast.sym_fwht_128(x_in), lin.weight, lin.scales, lin.bits, hadamard=False
            )
        else:
            y = fast.sym_qmv(
                x_in, lin.weight, lin.scales, lin.bits, hadamard=lin.hadamard
            )
        if "bias" in lin:
            y = y + lin.bias
        outs.append(y)
    return tuple(outs)


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent: Any = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else parent[part]
    leaf = parts[-1]
    if leaf.isdigit():
        parent[int(leaf)] = module
    else:
        parent[leaf] = module


def _infer_layer_count(model: nn.Module) -> int:
    max_idx = -1
    for path, _ in model.named_modules():
        if ".layers." not in path:
            continue
        tail = path.split(".layers.", 1)[1].split(".", 1)[0]
        if tail.isdigit():
            max_idx = max(max_idx, int(tail))
    return max_idx + 1


def convert_model_to_sym_block_int(
    model: nn.Module,
    preset: str = "w6s",
    *,
    hadamard: bool = True,
    mse_clip: bool = True,
    min_output_dims: int = 64,
    include_quantized: bool = False,
    a8_min_tokens: int = _DEFAULT_A8_MIN_TOKENS,
) -> dict[str, Any]:
    """Replace eligible linear modules in ``model`` with ``SymBlockLinear``.

    Returns the ``quantization_config`` metadata dict describing every converted
    module.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    dense_bits, mlp_bits = PRESETS[preset]
    dense_only = preset in _DENSE_ONLY_PRESETS
    total_layers = _infer_layer_count(model)

    layer_specs: dict[str, dict[str, Any]] = {}
    targets: list[tuple[str, nn.Module, int]] = []
    for path, mod in model.named_modules():
        if not path:
            continue
        if isinstance(mod, nn.Linear):
            if dense_only:
                continue
            out_dims, in_dims = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        elif (include_quantized or dense_only) and isinstance(mod, nn.QuantizedLinear):
            if dense_only and (mod.bits != 8 or any(m in path for m in _DENSE_SKIP_MARKERS)):
                continue
            out_dims = int(mod.weight.shape[0])
            in_dims = int(mod.scales.shape[1]) * int(mod.group_size)
        else:
            continue
        if in_dims % SYM_GROUP_SIZE != 0 or out_dims < min_output_dims:
            continue
        if "embed" in path or path.endswith("lm_head"):
            continue
        bits = (
            dense_bits
            if dense_only
            else (mlp_bits if _is_mlp_body_path(path, total_layers) else dense_bits)
        )
        targets.append((path, mod, bits))

    for path, mod, bits in targets:
        sym = SymBlockLinear.from_linear(
            mod,
            bits=bits,
            hadamard=hadamard,
            mse_clip=mse_clip,
            a8_min_tokens=a8_min_tokens,
        )
        _set_submodule(model, path, sym)
        layer_specs[path] = {
            "bits": bits,
            "hadamard": hadamard,
            "in_dims": sym.input_dims,
            "out_dims": sym.output_dims,
            "bias": "bias" in sym,
            "dtype": "float16" if sym.scales.dtype == mx.float16 else "bfloat16",
        }

    result: dict[str, Any] = {
        "quant_method": SYM_QUANT_METHOD,
        "group_size": SYM_GROUP_SIZE,
        "preset": preset,
        "hadamard": hadamard,
        "mse_clip": mse_clip,
        "a8_min_tokens": a8_min_tokens,
        "layers": layer_specs,
    }
    if dense_only:
        result["preserve_mlx_quantization"] = True
    return result


def _copy_non_weight_files(src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name.startswith(".") or item.is_dir():
            continue
        if item.suffix == ".safetensors" or item.name == "model.safetensors.index.json":
            continue
        if item.name == "config.json":
            continue
        shutil.copy2(item, out_dir / item.name)


def save_sym_block_int_checkpoint(
    model: nn.Module,
    src_dir: str | Path,
    out_dir: str | Path,
    quant_config: dict[str, Any],
    *,
    max_shard_bytes: int = 4_500_000_000,
) -> Path:
    """Save a converted model and ``config.json`` to ``out_dir``."""
    src_path = Path(src_dir)
    out_path = Path(out_dir)
    _copy_non_weight_files(src_path, out_path)

    config = json.loads((src_path / "config.json").read_text())
    sym_layers = set((quant_config.get("layers") or {}).keys())
    if quant_config.get("preserve_mlx_quantization") and isinstance(
        config.get("quantization"), dict
    ):
        # Keep MLX quantization metadata for unconverted layers (e.g. routed
        # MoE experts, PLE, hyper-connections, lm_head), removing only keys
        # replaced by SymBlockLinear.
        mlx_q = {
            k: v for k, v in config["quantization"].items() if k not in sym_layers
        }
        config["quantization"] = mlx_q
    else:
        config.pop("quantization", None)
    config["quantization_config"] = quant_config
    (out_path / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    weights = dict(tree_flatten(model.parameters()))
    mx.eval(*weights.values())

    shards: list[dict[str, mx.array]] = [{}]
    cur_bytes = 0
    for key, arr in weights.items():
        if cur_bytes > 0 and cur_bytes + arr.nbytes > max_shard_bytes:
            shards.append({})
            cur_bytes = 0
        shards[-1][key] = arr
        cur_bytes += arr.nbytes

    if len(shards) == 1:
        mx.save_safetensors(str(out_path / "model.safetensors"), shards[0])
    else:
        weight_map: dict[str, str] = {}
        total_size = 0
        for idx, shard in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{len(shards):05d}.safetensors"
            mx.save_safetensors(str(out_path / fname), shard)
            for key, arr in shard.items():
                weight_map[key] = fname
                total_size += arr.nbytes
        index = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        (out_path / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n"
        )
    return out_path


def install_sym_block_int_shells(
    model: nn.Module, quant_config: dict[str, Any]
) -> int:
    """Replace modules listed in ``quant_config['layers']`` with empty shells."""
    layers = quant_config.get("layers") or {}
    a8_min = int(quant_config.get("a8_min_tokens", _DEFAULT_A8_MIN_TOKENS))
    installed = 0
    for path, spec in layers.items():
        dtype = mx.float16 if spec.get("dtype") == "float16" else mx.bfloat16
        shell = SymBlockLinear(
            int(spec["in_dims"]),
            int(spec["out_dims"]),
            bits=int(spec["bits"]),
            hadamard=bool(spec.get("hadamard", True)),
            bias=bool(spec.get("bias", False)),
            dtype=dtype,
            a8_min_tokens=a8_min,
        )
        _set_submodule(model, path, shell)
        installed += 1
    return installed


def load_sym_block_int_model(
    model_dir: str | Path, *, is_vlm: bool
) -> tuple[nn.Module, Any]:
    """Load a ``gomlx_sym_block_int`` checkpoint (pure or hybrid with MLX quant)."""
    model_path = Path(model_dir)
    config = json.loads((model_path / "config.json").read_text())
    quant_config = config.get("quantization_config") or {}
    if quant_config.get("quant_method") != SYM_QUANT_METHOD:
        raise ValueError(f"{model_path} is not a {SYM_QUANT_METHOD} checkpoint")

    sym_layers = set((quant_config.get("layers") or {}).keys())
    mlx_quant = config.get("quantization") if isinstance(config.get("quantization"), dict) else None
    raw_config = dict(config)
    raw_config.pop("quantization_config", None)
    if mlx_quant is None:
        raw_config.pop("quantization", None)

    weights: dict[str, mx.array] = {}
    index_file = model_path / "model.safetensors.index.json"
    if index_file.exists():
        weight_map = json.loads(index_file.read_text()).get("weight_map", {})
        shard_files = [
            model_path / s for s in sorted(set(weight_map.values())) if (model_path / s).exists()
        ]
    else:
        shard_files = sorted(model_path.glob("*.safetensors"))
    for sf in shard_files:
        weights.update(mx.load(str(sf)))

    if is_vlm:
        from mlx_vlm.utils import (
            _has_quantized_weights,
            _quantization_for_module_path,
            _quantization_for_path,
            apply_generation_config_defaults,
            get_model_and_args,
            load_processor,
            skip_multimodal_module,
            update_module_configs,
        )

        raw_config.setdefault("text_config", raw_config.pop("llm_config", {}))
        raw_config.setdefault("vision_config", {})
        raw_config.setdefault("audio_config", {})
        model_class, _ = get_model_and_args(raw_config, model_path=model_path)
        model_cfg = model_class.ModelConfig.from_dict(raw_config)
        model_cfg = update_module_configs(
            model_cfg,
            model_class,
            raw_config,
            ["text", "vision", "perceiver", "projector", "audio"],
        )
        model_cfg = apply_generation_config_defaults(model_cfg, raw_config)
        if hasattr(model_cfg, "model_path"):
            model_cfg.model_path = str(model_path)
        model = model_class.Model(model_cfg)
        processor = load_processor(model_path, trust_remote_code=True)

        if mlx_quant is not None:
            skip_vision = (raw_config.get("vision_config") or {}).get("skip_vision", False)

            def _pred(p, m):
                if p in sym_layers:
                    return False
                per_mod = _quantization_for_module_path(mlx_quant, p, model)
                if skip_multimodal_module(p) and skip_vision and not _has_quantized_weights(p, weights):
                    return False
                mod_q = per_mod if per_mod is not None else _quantization_for_path(mlx_quant, p)
                if mod_q.get("bits") == 1:
                    return False
                if per_mod is not None:
                    return per_mod
                if not hasattr(m, "to_quantized"):
                    return False
                if hasattr(m, "weight") and m.weight.size % 64 != 0:
                    return False
                return f"{p}.scales" in weights

            nn.quantize(
                model,
                group_size=mlx_quant["group_size"],
                bits=mlx_quant["bits"],
                mode=mlx_quant.get("mode", "affine"),
                class_predicate=_pred,
            )
    else:
        from mlx_lm.utils import _get_classes, load_tokenizer

        model_class, model_args_class = _get_classes(raw_config)
        model = model_class(model_args_class.from_dict(raw_config))
        processor = load_tokenizer(model_path)
        if mlx_quant is not None:
            def _lm_pred(p, m):
                if p in sym_layers or not hasattr(m, "to_quantized"):
                    return False
                return f"{p}.scales" in weights

            nn.quantize(
                model,
                group_size=mlx_quant["group_size"],
                bits=mlx_quant["bits"],
                mode=mlx_quant.get("mode", "affine"),
                class_predicate=_lm_pred,
            )

    installed = install_sym_block_int_shells(model, quant_config)
    if hasattr(model, "sanitize"):
        sym_keys = set(dict(tree_flatten(model.parameters())).keys())
        if not sym_keys.issubset(weights.keys()):
            weights = model.sanitize(weights)
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())
    model.model_path = model_path
    model.eval()
    logger.info(
        "Loaded %s checkpoint (%s, %d SymBlockLinear layers, hybrid=%s, hadamard=%s)",
        SYM_QUANT_METHOD,
        quant_config.get("preset", "custom"),
        installed,
        mlx_quant is not None,
        quant_config.get("hadamard", True),
    )
    return model, processor


def quantize_checkpoint(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    preset: str = "w6s",
    hadamard: bool = True,
    mse_clip: bool = True,
    is_vlm: bool | None = None,
    include_quantized: bool = False,
) -> dict[str, Any]:
    """Load a local checkpoint, convert to ``SymBlockLinear``, and save it."""
    src_path = Path(src_dir)
    src_cfg = json.loads((src_path / "config.json").read_text())
    has_src_mlx_quant = isinstance(src_cfg.get("quantization"), dict)

    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    try:
        maybe_apply_pre_load_patches(str(src_path), for_vlm=(is_vlm is not False))
    except Exception:
        pass

    if is_vlm is None:
        try:
            import mlx_vlm

            model, _ = mlx_vlm.load(str(src_path), lazy=False)
            resolved_vlm = True
        except Exception:
            import mlx_lm

            model, _ = mlx_lm.load(str(src_path))
            resolved_vlm = False
    elif is_vlm:
        import mlx_vlm

        model, _ = mlx_vlm.load(str(src_path), lazy=False)
        resolved_vlm = True
    else:
        import mlx_lm

        model, _ = mlx_lm.load(str(src_path))
        resolved_vlm = False

    quant_config = convert_model_to_sym_block_int(
        model,
        preset=preset,
        hadamard=hadamard,
        mse_clip=mse_clip,
        include_quantized=include_quantized,
    )
    quant_config["is_vlm"] = resolved_vlm
    quant_config["preserve_mlx_quantization"] = has_src_mlx_quant and (
        preset in _DENSE_ONLY_PRESETS or include_quantized
    )
    save_sym_block_int_checkpoint(model, src_path, out_dir, quant_config)
    return quant_config
