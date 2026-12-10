# SPDX-License-Identifier: Apache-2.0
"""Shared stage lifecycle and warm-up helpers for CUDA helper model families."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .. import checkpoint, tensors


def device_name() -> str:
    info = mx.device_info()
    return str(info.get("device_name") or info.get("architecture") or "")


def resident_layer_names(
    index: dict[str, Any],
    resident_fn: Callable[[str], bool],
    first: int,
    last: int,
) -> list[str]:
    return [
        name
        for name in index
        if resident_fn(name)
        and (
            first <= layer < last
            if (layer := checkpoint.layer_of(name)) is not None
            else first == 0
        )
    ]


def unpack_embedding(
    embedding: list[mx.array],
    tokens: mx.array,
    quant: dict[str, Any] | None,
) -> mx.array:
    weight, *quantized = (part[tokens] for part in embedding)
    if not quantized:
        return weight
    scales = quantized[0]
    biases = quantized[1] if len(quantized) > 1 else None
    return tensors.unpack(weight, scales, biases, quant)


def materialize_layer(build: Callable[[], Any], *, clear_cache: bool = True) -> Any:
    """Build one layer, evaluate its parameters, and release temporary buffers."""
    layer = build()
    mx.eval(layer.parameters())
    if clear_cache:
        mx.clear_cache()
    return layer


def load_embedding(
    model_dir: str | Path,
    names: list[str],
    config: dict[str, Any],
    prefix: str,
    *,
    first: int = 0,
) -> tuple[list[mx.array] | None, dict[str, Any] | None]:
    """Load and evaluate embedding parts for stage 0, or (None, None) later."""
    if first != 0:
        return None, None
    wanted = [n for n in names if checkpoint.layer_of(n) is None]
    arrays = tensors.load(model_dir, wanted)
    parts = load_embed_parts(arrays, prefix)
    mx.eval(parts)
    return parts, checkpoint.quantization(config, prefix)


def capture_window(
    capture: dict[str, Any] | None, start: int, length: int
) -> dict[int, int] | None:
    """Map each captured layer id to the first chunk row to keep, or None."""
    if not capture or start + length <= capture["from"]:
        return None
    row = max(0, capture["from"] - start)
    return {i: row for i in capture["layers"]}


def two_pass_warm(step_fn: Callable[[], Any], *, synchronize: bool = True) -> float:
    seconds = 0.0
    for _ in range(2):
        began = time.perf_counter()
        step_fn()
        if synchronize:
            mx.synchronize()
        seconds = time.perf_counter() - began
    mx.clear_cache()
    return seconds


def depthwise_conv(
    x: mx.array, taps: mx.array, dilation: int = 1
) -> mx.array:
    """Causal depthwise conv of [1, rows, C] with float32 ``taps`` [C, K]."""
    rows = x.shape[1] - (taps.shape[1] - 1) * dilation
    acc = x[:, :rows].astype(mx.float32) * taps[:, 0]
    for i in range(1, taps.shape[1]):
        lo = i * dilation
        acc = acc + x[:, lo : lo + rows].astype(mx.float32) * taps[:, i]
    return acc.astype(x.dtype)


def load_embed_parts(arrays: dict[str, mx.array], prefix: str) -> list[mx.array]:
    """Return existing embedding weight/scales/biases arrays for ``prefix``."""
    return [
        arrays[f"{prefix}.{part}"]
        for part in ("weight", "scales", "biases")
        if f"{prefix}.{part}" in arrays
    ]


class BaseWeights:
    """Lazy checkpoint tensors under one name prefix, with their quantization."""

    def __init__(self, arrays: dict[str, mx.array], config: dict[str, Any], root: str):
        self.arrays, self.config, self.root = arrays, config, root

    def at(self, path: str) -> "BaseWeights":
        return type(self)(self.arrays, self.config, f"{self.root}{path}.")

    def __contains__(self, name: str) -> bool:
        return self.root + name in self.arrays

    def __getitem__(self, name: str) -> mx.array:
        return self.arrays[self.root + name]

    def quantization(self, name: str) -> dict[str, Any] | None:
        return checkpoint.quantization(self.config, self.root + name)


class BaseStage:
    """Common memory, layer-mutation, and job-trimming methods for family stages."""

    _layers_attr: str = "layers"
    _kernels_mod: Any = None

    def memory_bytes(self) -> int:
        return mx.get_active_memory()

    def peak_bytes(self) -> int:
        return tensors.peak_bytes()

    def drop_layer(self) -> None:
        """Free the weights of the last layer held."""
        getattr(self, self._layers_attr).pop()
        self.last -= 1
        mx.clear_cache()

    def _after_add_layer(self, layer: Any) -> None:
        if self._kernels_mod is not None and self._kernels_mod.available():
            layer.enable_kernels()

    def enable_kernels(self) -> None:
        """Take the CUDA kernels whose results match the plain-ops reference."""
        if self._kernels_mod is not None and self._kernels_mod.available():
            for layer in getattr(self, self._layers_attr):
                layer.enable_kernels()

    def new_job(self, layers: int) -> list:
        return [layer.new_cache() for layer in getattr(self, self._layers_attr)[:layers]]

    def add_layer(self) -> None:
        """Load the layer after the last one held, as the stage loaded it."""
        layer = self._load_layer(self.last)
        self._after_add_layer(layer)
        getattr(self, self._layers_attr).append(layer)
        self.last += 1

    def _embed(self, tokens: mx.array) -> mx.array:
        return unpack_embedding(self.embedding, tokens, self.embedding_quant)

    def trim(self, job: Any, layers: int) -> None:
        del job[layers:]


class BaseGatedDeltaNet:
    """Shared projection, gate, and parameter scaffolding for GatedDeltaNet layers."""

    def __init__(self, w: BaseWeights, text: dict[str, Any]):
        self.key_heads = text["linear_num_key_heads"]
        self.value_heads = text["linear_num_value_heads"]
        self.key_dim = text["linear_key_head_dim"]
        self.value_dim = text["linear_value_head_dim"]
        self.eps = text["rms_norm_eps"]
        self.qkv = w.linear("in_proj_qkv")
        self.z = w.linear("in_proj_z")
        self.b = w.linear("in_proj_b")
        self.a = w.linear("in_proj_a")
        self.out = w.linear("out_proj")
        self.taps = w["conv1d.weight"][..., 0].astype(mx.float32)
        self.decay = mx.exp(w["A_log"].astype(mx.float32))
        self.dt_bias = w["dt_bias"]
        self.norm_weight = w["norm.weight"]

    def parameters(self) -> list[mx.array]:
        linears = (self.qkv, self.z, self.b, self.a, self.out)
        own = [self.taps, self.decay, self.dt_bias, self.norm_weight]
        return own + [a for layer in linears for a in layer.parameters()]

    def gates(self, a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
        """(decay in float32, update rate) of each step and value head."""
        return mx.exp(-self.decay * nn.softplus(a + self.dt_bias)), mx.sigmoid(b)
