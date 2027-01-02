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

import contextlib
import json
import logging
import math
import re
import shutil
import struct
import threading
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from omlx.custom_kernels.quant_matmul import fast

logger = logging.getLogger(__name__)

SYM_QUANT_METHOD = "gomlx_sym_block_int"
SYM_GROUP_SIZE = 128
SYM_SUPPORTED_BITS = (2, 3, 4, 5, 6, 8, 14, 22, 23, 25)
SYM_NONUNIFORM_BITS = frozenset((2, 3, 5, 14))
SYM_VQ_BITS = frozenset((22, 23, 25))
SYM_CODEBOOKS: dict[int, tuple[int, ...]] = {
    2: (-10, -3, 3, 10),
    3: (-35, -22, -12, -4, 4, 12, 22, 35),
    5: (
        -127, -108, -95, -84, -76, -68, -60, -53,
        -47, -40, -34, -28, -22, -15, -9, -3,
        3, 9, 15, 22, 28, 34, 40, 47,
        53, 60, 68, 76, 84, 95, 108, 127,
    ),
    14: (-64, -48, -38, -29, -22, -16, -9, -3, 3, 9, 16, 22, 29, 38, 48, 64),
}
_DEFAULT_A8_MIN_TOKENS = 9
_DEFAULT_MOE_NAX_MIN_ROUTES = 64
_SYM_MEMO_SIZE = 8
_FP16_MAX = 65504.0


def _cast_sym_scale(scale: mx.array, scale_dtype: mx.Dtype) -> mx.array:
    s = mx.maximum(scale, 0.0)
    if scale_dtype == mx.float16:
        s = mx.minimum(s, _FP16_MAX)
    return s.astype(scale_dtype).astype(mx.float32)


def _search_wls_scales(
    wf: mx.array,
    init_scales: mx.array,
    candidates: Sequence[mx.array],
    scale_dtype: mx.Dtype,
    quantize_fn: Callable[[mx.array], mx.array],
    *,
    chan_weights: mx.array | None = None,
    refit_iters: int = 0,
) -> mx.array:
    best_s = _cast_sym_scale(init_scales, scale_dtype)

    def _score(s_c: mx.array) -> mx.array:
        inv_c = mx.where(s_c > 0, 1.0 / mx.maximum(s_c, 1e-30), 0.0)
        q_c = quantize_fn(wf * inv_c[..., None])
        sq_err = (wf - q_c * s_c[..., None]) ** 2
        if chan_weights is not None:
            return mx.sum(sq_err * chan_weights, axis=-1)
        return mx.mean(sq_err, axis=-1)

    init_err = _score(best_s)
    best_err = mx.where(mx.isfinite(init_err), init_err, float("inf"))

    for s_raw in candidates:
        s_c = _cast_sym_scale(s_raw, scale_dtype)
        err = _score(s_c)
        take = mx.isfinite(s_c) & mx.isfinite(err) & (err < best_err)
        best_err = mx.where(take, err, best_err)
        best_s = mx.where(take, s_c, best_s)

    for _ in range(refit_iters):
        inv_c = mx.where(best_s > 0, 1.0 / mx.maximum(best_s, 1e-30), 0.0)
        q_val = quantize_fn(wf * inv_c[..., None])
        if chan_weights is not None:
            num = mx.sum((wf * q_val) * chan_weights, axis=-1)
            den = mx.sum((q_val * q_val) * chan_weights, axis=-1)
        else:
            num = mx.sum(wf * q_val, axis=-1)
            den = mx.sum(q_val * q_val, axis=-1)
        s_fit = mx.where(den > 0, mx.maximum(num / mx.maximum(den, 1e-30), 0.0), best_s)
        s_c = _cast_sym_scale(s_fit, scale_dtype)
        err_n = _score(s_c)
        take = mx.isfinite(s_c) & mx.isfinite(err_n) & (err_n < best_err)
        best_err = mx.where(take, err_n, best_err)
        best_s = mx.where(take, s_c, best_s)

    return best_s


def _sym_eff_bits(bits: int) -> float:
    if bits == 22:
        return 2.0
    if bits == 23:
        return 3.0
    if bits == 25:
        return 2.5
    if bits == 14:
        return 4.0
    return float(bits)


def _sym_pack_words(k_dim: int, bits: int) -> int:
    if bits == 22:
        return (int(k_dim) * 2) // 32
    if bits == 23:
        return (int(k_dim) * 3) // 32
    if bits == 25:
        return (int(k_dim) * 5) // 64
    eff = 4 if bits == 14 else int(bits)
    return (int(k_dim) * eff) // 32


def _sym_out_dtype_mode(dtype: mx.Dtype) -> int:
    return 1 if dtype == mx.bfloat16 else 0


# Sensitivity-matched presets: (dense_bits, mlp_bits)
PRESETS: dict[str, tuple[int, int]] = {
    "w8s": (8, 8),
    "w6s": (6, 6),
    "w5n": (5, 5),
    "w4s": (4, 4),
    "w4n": (14, 14),
    "w3n": (3, 3),
    "w2n": (2, 2),
    "hybrid_w6_w4": (6, 4),
    "hybrid_w8_w4": (8, 4),
    "moe_w6_w4": (6, 4),
    "moe_w8_w4": (8, 4),
    "dense_w6s": (6, 6),
    "dense_w8s": (8, 8),
    "auto_45": (6, 4),
    "auto_47": (6, 4),
    "auto_50": (6, 4),
    "auto_60": (6, 6),
    "v4_2bpw": (3, 2),
    "v4_4bpw": (6, 14),
    "v4_8bpw": (8, 8),
}
_DENSE_ONLY_PRESETS = frozenset(("dense_w6s", "dense_w8s"))
_MOE_EXPERT_PRESETS = frozenset(("moe_w6_w4", "moe_w8_w4"))
_V4_PRESETS = frozenset(("w2n", "w3n", "w4n", "w5n", "v4_2bpw", "v4_4bpw", "v4_8bpw"))
_AUTO_BUDGET_BPW: dict[str, float] = {
    "auto_45": 4.50,
    "auto_47": 4.71,
    "auto_50": 5.00,
    "auto_60": 6.00,
    "v4_2bpw": 2.45,
    "v4_4bpw": 4.125,
}


def preset_uses_auto_budget(preset: str) -> bool:
    """Return whether preset derives its bit allocation from the automatic YAQA budget."""
    return preset in _AUTO_BUDGET_BPW
_DEFAULT_GPTAQ_ALPHA: dict[int, float] = {
    2: 0.50,
    22: 0.50,
    25: 0.50,
    23: 0.50,
    3: 0.50,
    4: 0.50,
    14: 0.50,
    5: 0.35,
    6: 0.20,
    8: 0.0,
}
_DEFAULT_GPTAQ_SHRINK: dict[int, float] = {
    2: 1.0,
    22: 1.0,
    25: 1.0,
    23: 1.0,
    3: 1.0,
    4: 1.0,
    14: 1.0,
    5: 2.0,
    6: 3.0,
    8: 3.0,
}

PRESET_METADATA: dict[str, dict[str, Any]] = {
    "w8s": {
        "label": "W8S - Max Quality (8-bit)",
        "description": "8-bit across all layers for highest accuracy and prefill speed",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "w6s": {
        "label": "W6S - Balanced (6-bit)",
        "description": "6-bit across all layers; near-FP8 quality with ~25% smaller size",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "w5n": {
        "label": "W5N - High Quality Non-Uniform (5-bit)",
        "description": "5-bit non-uniform quantization across all layers for strong quality and speed",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "w4s": {
        "label": "W4S - Compact & Fast (4-bit)",
        "description": "4-bit across all layers for smallest footprint and fastest decode",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "w4n": {
        "label": "W4N - Compact Non-Uniform (4-bit)",
        "description": "4-bit non-uniform quantization across all layers for higher accuracy than uniform 4-bit",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "w3n": {
        "label": "W3N - Ultra-Compact Non-Uniform (3-bit)",
        "description": "3-bit non-uniform quantization across all layers for a very small memory footprint",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "w2n": {
        "label": "W2N - Extreme Compression (2-bit)",
        "description": "2-bit non-uniform quantization across all layers for minimum model size",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "hybrid_w6_w4": {
        "label": "Hybrid W6/W4 (6b Attn, 4b MLP)",
        "description": "Keeps attention layers at 6-bit while compressing MLP layers to 4-bit",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "hybrid_w8_w4": {
        "label": "Hybrid W8/W4 (8b Attn, 4b MLP)",
        "description": "Keeps attention layers at 8-bit while compressing MLP layers to 4-bit",
        "target_model_type": "general",
        "requires_calibration": False,
    },
    "moe_w6_w4": {
        "label": "MoE W6/W4 (6b Shared, 4b Experts)",
        "description": "6-bit for attention and shared layers, 4-bit for routed MoE experts",
        "target_model_type": "moe",
        "requires_calibration": False,
    },
    "moe_w8_w4": {
        "label": "MoE W8/W4 (8b Shared, 4b Experts)",
        "description": "8-bit for attention and shared layers, 4-bit for routed MoE experts",
        "target_model_type": "moe",
        "requires_calibration": False,
    },
    "dense_w6s": {
        "label": "Dense W6S (MLX MoE)",
        "description": "Quantizes dense layers to 6-bit while keeping existing MLX MoE experts",
        "target_model_type": "mlx_moe",
        "requires_calibration": False,
    },
    "dense_w8s": {
        "label": "Dense W8S (MLX MoE)",
        "description": "Quantizes dense layers to 8-bit while keeping existing MLX MoE experts",
        "target_model_type": "mlx_moe",
        "requires_calibration": False,
    },
    "auto_45": {
        "label": "Auto 4.5 bpw (Calibrated)",
        "description": "Calibrates layer sensitivity to allocate 4/6/8-bit layers at ~4.5 bpw",
        "target_model_type": "general",
        "requires_calibration": True,
    },
    "auto_47": {
        "label": "Auto 4.7 bpw (Calibrated)",
        "description": "Calibrates layer sensitivity to allocate 4/6/8-bit layers at ~4.7 bpw",
        "target_model_type": "general",
        "requires_calibration": True,
    },
    "auto_50": {
        "label": "Auto 5.0 bpw (Calibrated)",
        "description": "Calibrates layer sensitivity to allocate 4/6/8-bit layers at ~5.0 bpw",
        "target_model_type": "general",
        "requires_calibration": True,
    },
    "auto_60": {
        "label": "Auto 6.0 bpw (Calibrated)",
        "description": "Calibrates layer sensitivity to allocate 4/6/8-bit layers at ~6.0 bpw",
        "target_model_type": "general",
        "requires_calibration": True,
    },
    "v4_2bpw": {
        "label": "V4 Ultra-Compact ~2.5 bpw (Calibrated)",
        "description": "Calibrates layer sensitivity across 2-to-8-bit non-uniform tiers at ~2.45 bpw",
        "target_model_type": "general",
        "requires_calibration": True,
    },
    "v4_4bpw": {
        "label": "V4 Compact ~4.1 bpw (Calibrated)",
        "description": "Calibrates layer sensitivity across 3-to-8-bit non-uniform tiers at ~4.1 bpw",
        "target_model_type": "general",
        "requires_calibration": True,
    },
    "v4_8bpw": {
        "label": "V4 Max Quality (8-bit)",
        "description": "V4 8-bit quantization across all layers with FP16 scales for peak accuracy",
        "target_model_type": "general",
        "requires_calibration": False,
    },
}


class _SymRotMemo(threading.local):
    def __init__(self) -> None:
        self.entries: list[tuple[weakref.ref, mx.array]] = []
        self.a8_entries: list[tuple[weakref.ref, bool, mx.array, mx.array]] = []
        self.moe_tile_entries: list[
            tuple[weakref.ref, int, bool, mx.array, mx.array, mx.array]
        ] = []


_SYM_ROT_MEMO = _SymRotMemo()


def _remember_sym_rot(plain: mx.array, rotated: mx.array) -> None:
    entries = _SYM_ROT_MEMO.entries

    def _drop(ref: weakref.ref) -> None:
        entries[:] = [e for e in entries if e[0] is not ref]

    entries.append((weakref.ref(plain, _drop), rotated))
    if len(entries) > _SYM_MEMO_SIZE:
        del entries[0]


def _lookup_sym_rot(x: mx.array) -> mx.array | None:
    for ref, rotated in reversed(_SYM_ROT_MEMO.entries):
        if ref() is x:
            return rotated
    return None


def _remember_sym_a8(
    x: mx.array, hadamard: bool, qa: mx.array, sa: mx.array
) -> None:
    entries = _SYM_ROT_MEMO.a8_entries

    def _drop(ref: weakref.ref) -> None:
        entries[:] = [e for e in entries if e[0] is not ref]

    entries.append((weakref.ref(x, _drop), bool(hadamard), qa, sa))
    if len(entries) > _SYM_MEMO_SIZE:
        del entries[0]


def _lookup_sym_a8(x: mx.array, hadamard: bool) -> tuple[mx.array, mx.array] | None:
    h = bool(hadamard)
    for ref, entry_h, qa, sa in reversed(_SYM_ROT_MEMO.a8_entries):
        if entry_h == h and ref() is x:
            return qa, sa
    return None


def _remember_sym_moe_tiles(
    indices: mx.array,
    num_experts: int,
    sorted_indices: bool,
    tile_meta: mx.array,
    tile_count: mx.array,
    row_order: mx.array,
) -> None:
    entries = _SYM_ROT_MEMO.moe_tile_entries

    def _drop(ref: weakref.ref) -> None:
        entries[:] = [e for e in entries if e[0] is not ref]

    entries.append(
        (
            weakref.ref(indices, _drop),
            int(num_experts),
            bool(sorted_indices),
            tile_meta,
            tile_count,
            row_order,
        )
    )
    if len(entries) > _SYM_MEMO_SIZE:
        del entries[0]


def _lookup_sym_moe_tiles(
    indices: mx.array, num_experts: int, sorted_indices: bool
) -> tuple[mx.array, mx.array, mx.array] | None:
    ne = int(num_experts)
    si = bool(sorted_indices)
    for ref, e, s, tile_meta, tile_count, row_order in reversed(
        _SYM_ROT_MEMO.moe_tile_entries
    ):
        if e == ne and s == si and ref() is indices:
            return tile_meta, tile_count, row_order
    return None


def _propagate_sym_memo(src: mx.array, dst: mx.array) -> None:
    rot = _lookup_sym_rot(src)
    if rot is not None:
        _remember_sym_rot(dst, rot.reshape(dst.shape))
    for h in (True, False):
        a8 = _lookup_sym_a8(src, h)
        if a8 is not None:
            _remember_sym_a8(dst, h, a8[0], a8[1])


def _clear_sym_rot_memo() -> None:
    _SYM_ROT_MEMO.entries.clear()
    _SYM_ROT_MEMO.a8_entries.clear()
    _SYM_ROT_MEMO.moe_tile_entries.clear()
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


def compute_block_hessian(
    x: mx.array,
    *,
    hadamard: bool = True,
    damp: float = 1e-4,
) -> mx.array:
    """Compute per-128-block damped Gram matrix ``[K/128, 128, 128]`` in float32."""
    if x.ndim < 2:
        raise ValueError(f"Expected >=2D activations, got shape {x.shape}")
    K = int(x.shape[-1])
    if K <= 0 or K % SYM_GROUP_SIZE != 0:
        raise ValueError(f"K={K} must be a positive multiple of {SYM_GROUP_SIZE}")
    x_2d = mx.contiguous(x.reshape(-1, K))
    if hadamard:
        if x_2d.dtype not in (mx.float16, mx.bfloat16):
            x_2d = x_2d.astype(mx.bfloat16)
        x_2d = fast.sym_fwht_128(x_2d)
    M = int(x_2d.shape[0])
    G = K // SYM_GROUP_SIZE
    xg = x_2d.astype(mx.float32).reshape(M, G, SYM_GROUP_SIZE).transpose(1, 0, 2)
    # H[g] = (X_g^T X_g) / M
    gram = mx.matmul(xg.transpose(0, 2, 1), xg) / float(max(1, M))
    if damp > 0.0:
        diag = mx.diagonal(gram, axis1=-2, axis2=-1)
        mean_diag = mx.maximum(mx.mean(diag, axis=-1, keepdims=True), 1e-8)
        eye = mx.eye(SYM_GROUP_SIZE, dtype=mx.float32)[None, :, :]
        gram = gram + (damp * mean_diag)[..., None] * eye
    return gram


def _hessian_refine_codes(
    wf: mx.array,
    scales_f: mx.array,
    q: mx.array,
    hessian: mx.array,
    qmax: float,
    *,
    qmin: float | None = None,
    sweeps: int = 2,
) -> mx.array:
    """Vectorized coordinate-descent rounding minimizing ``Tr((W - Wq) H (W - Wq)^T)``."""
    lo = -qmax if qmin is None else float(qmin)
    _, G, B = int(wf.shape[0]), int(wf.shape[1]), int(wf.shape[2])
    if hessian.shape != (G, B, B):
        raise ValueError(
            f"Expected hessian shape ({G}, {B}, {B}), got {hessian.shape}"
        )
    H = hessian.astype(mx.float32)
    # Transpose to [G, N, 128] so batched matmul over G is contiguous.
    w_gn = wf.transpose(1, 0, 2)
    s_gn = scales_f.transpose(1, 0)[..., None]
    q_gn = q.astype(mx.float32).transpose(1, 0, 2)
    err = w_gn - q_gn * s_gn
    h_diag = mx.maximum(mx.diagonal(H, axis1=-2, axis2=-1), 1e-12)  # [G, 128]

    for _ in range(sweeps):
        grad = mx.matmul(err, H)  # [G, N, 128]
        for j in range(B):
            g_j = grad[:, :, j]
            hd_j = h_diag[:, j : j + 1]
            s_j = s_gn[:, :, 0]
            denom = mx.maximum(s_j * hd_j, 1e-12)
            raw_step = mx.clip(mx.round(g_j / denom), -1.0, 1.0)
            old_q = q_gn[:, :, j]
            new_q = mx.clip(old_q + raw_step, lo, qmax)
            step = new_q - old_q
            dw = step * s_j
            d_obj = dw * (hd_j * dw - 2.0 * g_j)
            accept = (s_j > 0.0) & (step != 0.0) & mx.isfinite(d_obj) & (d_obj < 0.0)
            eff_step = mx.where(accept, step, 0.0)
            eff_dw = eff_step * s_j
            q_gn = q_gn.at[:, :, j].add(eff_step)
            err = err.at[:, :, j].add(-eff_dw)
            grad = grad - eff_dw[:, :, None] * H[:, j : j + 1, :]

    return mx.round(q_gn).astype(mx.int32).transpose(1, 0, 2)


def _hessian_refine_nonuniform_codes(
    wf: mx.array,
    scales_f: mx.array,
    idx_blk: mx.array,
    hessian: mx.array,
    bits: int,
    *,
    sweeps: int = 2,
) -> mx.array:
    """Vectorized coordinate-descent rounding for non-uniform LUT codes over ``(G, 128, 128)`` Hessians."""
    _, g, b = int(wf.shape[0]), int(wf.shape[1]), int(wf.shape[2])
    if hessian.shape != (g, b, b):
        raise ValueError(f"Expected hessian shape ({g}, {b}, {b}), got {hessian.shape}")
    lut = _sym_lut_array(bits)
    h_mat = hessian.astype(mx.float32)
    w_gn = wf.transpose(1, 0, 2)
    s_gn = scales_f.transpose(1, 0)[..., None]
    idx_gn = idx_blk.astype(mx.int32).transpose(1, 0, 2)
    err = w_gn - lut[idx_gn] * s_gn
    h_diag = mx.maximum(mx.diagonal(h_mat, axis1=-2, axis2=-1), 1e-12)

    for _ in range(sweeps):
        grad = mx.matmul(err, h_mat)
        for j in range(b):
            g_j = grad[:, :, j]
            hd_j = h_diag[:, j : j + 1]
            s_j = s_gn[:, :, 0]
            denom = mx.maximum(s_j * hd_j, 1e-12)
            old_idx = idx_gn[:, :, j]
            old_c = lut[old_idx]
            target = old_c + g_j / denom
            new_idx = _nearest_lut_idx(target, lut)
            new_c = lut[new_idx]
            dw = (new_c - old_c) * s_j
            d_obj = dw * (hd_j * dw - 2.0 * g_j)
            accept = (
                (s_j > 0.0) & (new_idx != old_idx) & mx.isfinite(d_obj) & (d_obj < 0.0)
            )
            eff_idx = mx.where(accept, new_idx, old_idx)
            eff_dw = mx.where(accept, dw, 0.0)
            idx_gn = idx_gn.at[:, :, j].add(eff_idx - old_idx)
            err = err.at[:, :, j].add(-eff_dw)
            grad = grad - eff_dw[:, :, None] * h_mat[:, j : j + 1, :]

    return idx_gn.transpose(1, 0, 2)


def _shrink_sym_gram(
    gram: mx.array, shrink: float = 1.0, ridge: float = 1e-4
) -> mx.array:
    """Damp a rotated KxK Gram matrix: ``H + shrink * diag(H) + ridge * mean(diag(H)) * I``."""
    in_dim = int(gram.shape[-1])
    g = gram.reshape(in_dim, in_dim).astype(mx.float32)
    diag = mx.diagonal(g)
    mean_d = mx.maximum(mx.mean(diag), 1e-8)
    idx = mx.arange(in_dim)
    g = g.at[idx, idx].add(float(shrink) * mx.maximum(diag, 0.0) + float(ridge) * mean_d)
    mx.eval(g)
    return g[None]


_NU_CD_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= T) return;
    const device float* h = hbb + (t / ROWS) * GS * GS;
    const float s = scales[t];
    float r[GS];
    int q[GS];
    float lut_c[NLEV];
    for (int l = 0; l < NLEV; ++l) lut_c[l] = lut[l];
    for (int k = 0; k < GS; ++k) {
        r[k] = res[t * GS + k];
        q[k] = int(codes[t * GS + k]);
    }
    if (s > 0.0f) {
        for (int p = 0; p < PASSES; ++p) {
            bool moved = false;
            for (int j = 0; j < GS; ++j) {
                float hjj = h[j * GS + j];
                float den = s * hjj;
                if (den <= 0.0f) continue;
                float c_old = lut_c[q[j]];
                float target = c_old - r[j] / den;
                if (!isfinite(target)) continue;
                int best_l = q[j];
                float best_d = abs(c_old - target);
                for (int l = 0; l < NLEV; ++l) {
                    float d = abs(lut_c[l] - target);
                    if (d < best_d) {
                        best_d = d;
                        best_l = l;
                    }
                }
                if (best_l != q[j]) {
                    float dw = s * (lut_c[best_l] - c_old);
                    float d_obj = dw * (hjj * dw + 2.0f * r[j]);
                    if (d_obj < 0.0f) {
                        for (int k = 0; k < GS; ++k) r[k] += dw * h[j * GS + k];
                        q[j] = best_l;
                        moved = true;
                    }
                }
            }
            if (!moved) break;
        }
    }
    for (int k = 0; k < GS; ++k) {
        int q0 = int(codes[t * GS + k]);
        out_delta[t * GS + k] = s * (lut_c[q[k]] - lut_c[q0]);
        out_codes[t * GS + k] = float(q[k]);
    }
"""

_NU_CD_KERNEL: Any = None
_SYM_LUT_CACHE: dict[int, mx.array] = {}


def _nu_code_refine_kernel() -> Any:
    global _NU_CD_KERNEL
    if _NU_CD_KERNEL is None:
        _NU_CD_KERNEL = mx.fast.metal_kernel(
            name="gomlx_nu_code_refine",
            input_names=["codes", "scales", "res", "hbb", "lut"],
            output_names=["out_codes", "out_delta"],
            source=_NU_CD_SOURCE,
        )
    return _NU_CD_KERNEL


def _sym_lut_array(bits: int) -> mx.array:
    arr = _SYM_LUT_CACHE.get(bits)
    if arr is None:
        arr = mx.array(SYM_CODEBOOKS[bits], dtype=mx.float32)
        _SYM_LUT_CACHE[bits] = arr
    return arr


def _nearest_lut_idx(vals: mx.array, lut: mx.array) -> mx.array:
    mids = 0.5 * (lut[:-1] + lut[1:])
    return mx.sum(vals[..., None] > mids, axis=-1).astype(mx.int32)


def _refit_block_scales_full_h(
    w2: mx.array,
    q_cur: mx.array,
    cur_s: mx.array,
    H0: mx.array,
    scale_dtype: mx.Dtype,
    *,
    rhs: mx.array | None = None,
) -> mx.array:
    n_groups = int(cur_s.shape[-1])
    B = SYM_GROUP_SIZE
    err2 = w2 - q_cur * mx.repeat(cur_s, B, axis=-1)
    grad = mx.matmul(err2, H0)
    if rhs is not None:
        grad = grad + rhs
    new_s_cols: list[mx.array] = []
    for g in range(n_groups):
        c0, c1 = g * B, (g + 1) * B
        qg = q_cur[..., c0:c1]
        h_gg = H0[..., c0:c1, c0:c1]
        den = mx.sum(mx.matmul(qg, h_gg) * qg, axis=-1)
        num = mx.sum(grad[..., c0:c1] * qg, axis=-1)
        ds = mx.where(den > 1e-12, num / mx.maximum(den, 1e-12), 0.0)
        sg = cur_s[..., g]
        s_cand = _cast_sym_scale(sg + ds, scale_dtype)
        eff_ds = s_cand - sg
        d_obj = eff_ds * (eff_ds * den - 2.0 * num)
        accept = (
            mx.isfinite(ds)
            & mx.isfinite(ds * num)
            & mx.isfinite(s_cand)
            & mx.isfinite(d_obj)
            & (d_obj < 0.0)
        )
        eff_ds = mx.where(accept, eff_ds, 0.0)
        new_s_cols.append(sg + eff_ds)
        grad = grad - mx.matmul(eff_ds[..., None] * qg, H0[..., c0:c1, :])
        if g % 16 == 15:
            mx.eval(grad, new_s_cols)
    out = mx.stack(new_s_cols, axis=-1)
    mx.eval(out)
    return out


def _validate_cd_sweep_step(
    cand: mx.array,
    s_full: mx.array,
    w: mx.array,
    r: mx.array,
    last: float,
    base_scale: float,
    *,
    rhs: mx.array | None = None,
    lut: mx.array | None = None,
    qmin: float = 0.0,
    max_code: int | None = None,
    vq_idx_cand: mx.array | None = None,
    vq_sgn_cand: mx.array | None = None,
    max_vq_idx: int | None = None,
    max_vq_sgn: int | None = None,
) -> tuple[bool, bool, float]:
    """Validate a coordinate-descent sweep candidate and enforce monotonic rollback.

    Clips non-uniform LUT indices to ``[0, n_lev - 1]`` before indexing, checks
    candidate code and VQ index/sign finiteness and range, injects ``NaN`` into
    the objective on any invalid candidate, and rejects sweeps whose objective
    is non-finite or exceeds ``last``.

    Returns ``(accepted, should_stop, updated_last)``.
    """
    if lut is not None:
        n_lev = int(lut.shape[0])
        u_idx = mx.clip(mx.round(cand).astype(mx.int32), 0, n_lev - 1)
        valid_cand = mx.isfinite(cand) & (cand >= 0.0) & (cand <= float(n_lev - 1))
        q_cand = lut[u_idx]
    elif vq_idx_cand is not None or vq_sgn_cand is not None:
        valid_cand = mx.isfinite(cand)
        q_cand = cand
    else:
        valid_cand = mx.isfinite(cand)
        if max_code is not None:
            valid_cand = valid_cand & (cand >= 0.0) & (cand <= float(max_code))
        q_cand = cand + qmin

    err_now = mx.where(valid_cand, s_full * q_cand - w, float("nan"))
    grad = r - rhs if rhs is not None else r
    obj_arr = mx.sum(err_now * grad)

    if vq_idx_cand is not None:
        idx_ok = mx.isfinite(vq_idx_cand) & (vq_idx_cand >= 0.0)
        if max_vq_idx is not None:
            idx_ok = idx_ok & (vq_idx_cand <= float(max_vq_idx))
        obj_arr = mx.where(
            mx.all(idx_ok), obj_arr, mx.array(float("nan"), dtype=mx.float32)
        )
    if vq_sgn_cand is not None:
        sgn_ok = mx.isfinite(vq_sgn_cand) & (vq_sgn_cand >= 0.0)
        if max_vq_sgn is not None:
            sgn_ok = sgn_ok & (vq_sgn_cand <= float(max_vq_sgn))
        obj_arr = mx.where(
            mx.all(sgn_ok), obj_arr, mx.array(float("nan"), dtype=mx.float32)
        )

    obj_value = obj_arr.item()
    if isinstance(obj_value, complex):
        obj_value = obj_value.real
    obj = float(obj_value)
    if not math.isfinite(obj) or obj > last:
        return False, True, last
    converged = (last - obj) <= 1e-4 * base_scale
    return True, converged, obj


def _run_gpu_cd_refinement(
    w3: mx.array,
    codes: mx.array,
    cur_s: mx.array,
    h_b: mx.array,
    *,
    rounds: int,
    sweeps_for_round: int | Callable[[int], int],
    eval_every: int,
    group_step: Callable[
        [mx.array, mx.array, mx.array, mx.array, mx.array | None, mx.array | None],
        tuple[mx.array, ...],
    ],
    rhs: mx.array | None = None,
    lut: mx.array | None = None,
    qmin: float = 0.0,
    max_code: int | None = None,
    vq_idx: mx.array | None = None,
    vq_sgn: mx.array | None = None,
    max_vq_idx: int | None = None,
    max_vq_sgn: int | None = None,
    refit_scales_fn: Callable[[mx.array, mx.array], mx.array] | None = None,
) -> tuple[mx.array, mx.array, mx.array | None, mx.array | None]:
    b_e, n_rows, k_dim = int(w3.shape[0]), int(w3.shape[1]), int(w3.shape[2])
    total_rows = b_e * n_rows
    gs_cd = 64
    n_cd_groups = k_dim // gs_cd
    is_vq = vq_idx is not None or vq_sgn is not None
    nvec_cd = int(vq_idx.shape[2]) // n_cd_groups if vq_idx is not None else 0

    def _decode_q(c_arr: mx.array) -> mx.array:
        if lut is not None:
            n_lev = int(lut.shape[0])
            return lut[mx.clip(mx.round(c_arr).astype(mx.int32), 0, n_lev - 1)]
        if is_vq:
            return c_arr
        return c_arr + qmin

    for r_idx in range(max(1, rounds)):
        s64 = mx.repeat(cur_s, 2, axis=-1)
        s_full = mx.repeat(cur_s, SYM_GROUP_SIZE, axis=-1)
        err = s_full * _decode_q(codes) - w3
        r = mx.matmul(err, h_b)
        if rhs is not None:
            r = r - rhs
        obj_grad = r - rhs if rhs is not None else r
        before = last = float(mx.sum(err * obj_grad).item())
        base_scale = max(abs(before), float(mx.sum(err * err).item()), 1e-12)
        n_sw = (
            sweeps_for_round(r_idx) if callable(sweeps_for_round) else sweeps_for_round
        )
        for _ in range(n_sw):
            blocks: list[mx.array] = []
            i_blks: list[mx.array] = []
            s_blks: list[mx.array] = []
            for g in range(n_cd_groups):
                c0, c1 = g * gs_cd, (g + 1) * gs_cd
                vq_i_g = (
                    vq_idx[:, :, g * nvec_cd : (g + 1) * nvec_cd].reshape(
                        total_rows, nvec_cd
                    )
                    if vq_idx is not None
                    else None
                )
                vq_s_g = (
                    vq_sgn[:, :, g * nvec_cd : (g + 1) * nvec_cd].reshape(
                        total_rows, nvec_cd
                    )
                    if vq_sgn is not None
                    else None
                )
                step_out = group_step(
                    codes[:, :, c0:c1].reshape(total_rows, gs_cd),
                    s64[:, :, g].reshape(total_rows),
                    r[:, :, c0:c1].reshape(total_rows, gs_cd),
                    h_b[:, c0:c1, c0:c1],
                    vq_i_g,
                    vq_s_g,
                )
                r = r + mx.matmul(
                    step_out[1].reshape(b_e, n_rows, gs_cd), h_b[:, c0:c1, :]
                )
                blocks.append(step_out[0].reshape(b_e, n_rows, gs_cd))
                if is_vq:
                    i_blks.append(step_out[2].reshape(b_e, n_rows, nvec_cd))
                    s_blks.append(step_out[3].reshape(b_e, n_rows, nvec_cd))
                if g % eval_every == eval_every - 1:
                    if is_vq:
                        mx.eval(r, blocks, i_blks, s_blks)
                    else:
                        mx.eval(r, blocks)
            codes_cand = mx.concatenate(blocks, axis=-1)
            idx_cand = mx.concatenate(i_blks, axis=-1) if vq_idx is not None else None
            sgn_cand = mx.concatenate(s_blks, axis=-1) if vq_sgn is not None else None
            accepted, should_stop, last = _validate_cd_sweep_step(
                codes_cand,
                s_full,
                w3,
                r,
                last,
                base_scale,
                rhs=rhs,
                lut=lut,
                qmin=qmin,
                max_code=max_code,
                vq_idx_cand=idx_cand,
                vq_sgn_cand=sgn_cand,
                max_vq_idx=max_vq_idx,
                max_vq_sgn=max_vq_sgn,
            )
            if not accepted:
                break
            codes = codes_cand
            if idx_cand is not None:
                vq_idx = idx_cand
            if sgn_cand is not None:
                vq_sgn = sgn_cand
            if should_stop:
                break
        if vq_idx is not None and vq_sgn is not None:
            mx.eval(codes, vq_idx, vq_sgn)
        else:
            mx.eval(codes)
        if refit_scales_fn is not None:
            cur_s = refit_scales_fn(_decode_q(codes), cur_s)
    return codes, cur_s, vq_idx, vq_sgn


def _hessian_refine_nonuniform_gpu(
    wf: mx.array,
    scales_f: mx.array,
    idx_blk: mx.array,
    gram_full: mx.array,
    bits: int,
    scale_dtype: mx.Dtype,
    *,
    asym_rhs: mx.array | None = None,
    rounds: int = 2,
    refit_scales: bool = True,
) -> tuple[mx.array, mx.array]:
    """Full-KxK non-uniform Lloyd-Max GPU coordinate descent + exact Full-H scale refit."""
    n_rows, n_groups, blk_size = int(wf.shape[0]), int(wf.shape[1]), int(wf.shape[2])
    k_dim = n_groups * blk_size
    lut = _sym_lut_array(bits)
    n_lev = len(SYM_CODEBOOKS[bits])
    h_mat = gram_full.astype(mx.float32)
    if h_mat.ndim == 2:
        h_mat = h_mat[None]
    h0 = h_mat[0]
    w2 = wf.reshape(n_rows, k_dim)
    u3 = idx_blk.astype(mx.float32).reshape(1, n_rows, k_dim)
    rhs = (
        asym_rhs.astype(mx.float32).reshape(n_rows, k_dim)
        if asym_rhs is not None
        else None
    )
    kernel = _nu_code_refine_kernel()
    sweeps_per_round = 2 if k_dim >= 8192 else 4
    tpl = [("T", n_rows), ("GS", 64), ("ROWS", n_rows), ("NLEV", n_lev), ("PASSES", 2)]

    u3_out, s_out, _, _ = _run_gpu_cd_refinement(
        w2[None],
        u3,
        scales_f[None],
        h_mat,
        rounds=max(1, rounds),
        sweeps_for_round=lambda r_idx: (
            1 if (k_dim >= 8192 and r_idx > 0) else sweeps_per_round
        ),
        eval_every=16,
        group_step=lambda c_g, s_g, r_g, h_gg, _vi, _vs: kernel(
            inputs=[c_g, s_g, r_g, h_gg, lut],
            template=tpl,
            grid=(n_rows, 1, 1),
            threadgroup=(min(256, n_rows), 1, 1),
            output_shapes=[(n_rows, 64)] * 2,
            output_dtypes=[mx.float32, mx.float32],
        ),
        rhs=rhs[None] if rhs is not None else None,
        lut=lut,
        refit_scales_fn=(
            (
                lambda q_cur, s_cur: _refit_block_scales_full_h(
                    w2, q_cur[0], s_cur[0], h0, scale_dtype, rhs=rhs
                )[None]
            )
            if refit_scales
            else None
        ),
    )
    return (
        mx.round(u3_out[0]).astype(mx.int32).reshape(n_rows, n_groups, blk_size),
        s_out[0],
    )


def _hessian_refine_full_gpu(
    wf: mx.array,
    scales_f: mx.array,
    q_blk: mx.array,
    gram_full: mx.array,
    bits: int,
    scale_dtype: mx.Dtype,
    *,
    asym_rhs: mx.array | None = None,
    rounds: int = 2,
    refit_scales: bool = True,
) -> tuple[mx.array, mx.array]:
    """Full-KxK GPU coordinate descent + exact Full-H block scale refit.

    When ``asym_rhs`` (``[N, K]``) is supplied, minimizes the direct-gradient
    GPTAQ/QEP objective ``Tr((Wq - W) H (Wq - W)^T) - 2 Tr((Wq - W) asym_rhs^T)``
    without inverting ``H``.
    """
    from . import oq

    n_rows, n_groups, blk_size = int(wf.shape[0]), int(wf.shape[1]), int(wf.shape[2])
    k_dim = n_groups * blk_size
    qmin = float(-(1 << (bits - 1)))
    qmax = float((1 << (bits - 1)) - 1)
    h_mat = gram_full.astype(mx.float32)
    if h_mat.ndim == 2:
        h_mat = h_mat[None]
    h0 = h_mat[0]
    w2 = wf.reshape(n_rows, k_dim)
    w3 = w2[None]
    u3 = (q_blk.astype(mx.float32) - qmin).reshape(1, n_rows, k_dim)
    cur_s = scales_f
    n_rounds = 1 if bits >= 6 else max(1, rounds)
    rhs = (
        asym_rhs.astype(mx.float32).reshape(n_rows, k_dim)
        if asym_rhs is not None
        else None
    )
    rhs3 = rhs[None] if rhs is not None else None
    qmax_u = (1 << bits) - 1

    if rhs3 is None and k_dim < 8192 and bits < 6:
        for _ in range(n_rounds):
            s64 = mx.repeat(cur_s, 2, axis=-1)[None]
            b64 = qmin * s64
            u3_cand, before, after = oq._refine_code_block(
                w3, u3, s64, b64, h_mat, bits, 64
            )
            if math.isfinite(after) and after <= before:
                u3 = mx.clip(u3_cand, 0.0, float(qmax_u))
                mx.eval(u3)
            if refit_scales:
                cur_s = _refit_block_scales_full_h(
                    w2, u3[0] + qmin, cur_s, h0, scale_dtype, rhs=rhs
                )
    else:
        kernel = oq._code_refine_kernel()
        max_sweeps = 2 if (k_dim >= 8192 or bits >= 6) else oq._OQE_REFINE_SWEEPS
        tpl = [
            ("T", n_rows),
            ("GS", 64),
            ("ROWS", n_rows),
            ("QMAX", qmax_u),
            ("PASSES", oq._OQE_REFINE_PASSES),
        ]
        u3, s_out, _, _ = _run_gpu_cd_refinement(
            w3,
            u3,
            cur_s[None],
            h_mat,
            rounds=n_rounds,
            sweeps_for_round=max_sweeps,
            eval_every=16,
            group_step=lambda c_g, s_g, r_g, h_gg, _vi, _vs: kernel(
                inputs=[c_g, s_g, r_g, h_gg],
                template=tpl,
                grid=(n_rows, 1, 1),
                threadgroup=(min(256, n_rows), 1, 1),
                output_shapes=[(n_rows, 64)] * 2,
                output_dtypes=[mx.float32, mx.float32],
            ),
            rhs=rhs3,
            qmin=qmin,
            max_code=qmax_u,
            refit_scales_fn=(
                (
                    lambda q_cur, s_cur: _refit_block_scales_full_h(
                        w2, q_cur[0], s_cur[0], h0, scale_dtype, rhs=rhs
                    )[None]
                )
                if refit_scales
                else None
            ),
        )
        cur_s = s_out[0]

    q_out = (
        mx.clip(mx.round(u3[0] + qmin), qmin, qmax)
        .astype(mx.int32)
        .reshape(n_rows, n_groups, blk_size)
    )
    return q_out, cur_s


def _pack_sym_uint_indices(u_flat: mx.array, bits: int) -> mx.array:
    """Bit-pack unsigned code indices ``u_flat [N, K]`` into uint32 words."""
    N, K = int(u_flat.shape[0]), int(u_flat.shape[1])
    u = u_flat.astype(mx.uint32)
    if bits == 2:
        b = (u & 0x3).reshape(N, K // 16, 4, 4)
        byte_val = (
            b[:, :, 0, :]
            | (b[:, :, 1, :] << 2)
            | (b[:, :, 2, :] << 4)
            | (b[:, :, 3, :] << 6)
        )
        packed = (
            byte_val[:, :, 0]
            | (byte_val[:, :, 1] << 8)
            | (byte_val[:, :, 2] << 16)
            | (byte_val[:, :, 3] << 24)
        )
        return mx.contiguous(packed)
    if bits == 3:
        b = u.reshape(N, K // 32, 2, 4, 4)
        lo = b & 0x3
        hi = (b >> 2) & 0x1
        b0 = (
            lo[:, :, 0, 0, :]
            | (lo[:, :, 0, 1, :] << 2)
            | (lo[:, :, 0, 2, :] << 4)
            | (lo[:, :, 0, 3, :] << 6)
        )
        b1 = (
            lo[:, :, 1, 0, :]
            | (lo[:, :, 1, 1, :] << 2)
            | (lo[:, :, 1, 2, :] << 4)
            | (lo[:, :, 1, 3, :] << 6)
        )
        b2 = (
            hi[:, :, 0, 0, :]
            | (hi[:, :, 0, 1, :] << 1)
            | (hi[:, :, 0, 2, :] << 2)
            | (hi[:, :, 0, 3, :] << 3)
            | (hi[:, :, 1, 0, :] << 4)
            | (hi[:, :, 1, 1, :] << 5)
            | (hi[:, :, 1, 2, :] << 6)
            | (hi[:, :, 1, 3, :] << 7)
        )
        w0 = b0[:, :, 0] | (b0[:, :, 1] << 8) | (b0[:, :, 2] << 16) | (b0[:, :, 3] << 24)
        w1 = b1[:, :, 0] | (b1[:, :, 1] << 8) | (b1[:, :, 2] << 16) | (b1[:, :, 3] << 24)
        w2 = b2[:, :, 0] | (b2[:, :, 1] << 8) | (b2[:, :, 2] << 16) | (b2[:, :, 3] << 24)
        return mx.contiguous(mx.stack([w0, w1, w2], axis=-1).reshape(N, (K // 32) * 3))
    if bits in (4, 14):
        b = (u & 0xF).reshape(N, K // 16, 4, 4)
        b0 = b[:, :, 0, :] | (b[:, :, 1, :] << 4)
        b1 = b[:, :, 2, :] | (b[:, :, 3, :] << 4)
        w0 = b0[:, :, 0] | (b0[:, :, 1] << 8) | (b0[:, :, 2] << 16) | (b0[:, :, 3] << 24)
        w1 = b1[:, :, 0] | (b1[:, :, 1] << 8) | (b1[:, :, 2] << 16) | (b1[:, :, 3] << 24)
        return mx.contiguous(mx.stack([w0, w1], axis=-1).reshape(N, K // 8))
    if bits == 5:
        b = u.reshape(N, K // 32, 2, 4, 4)
        lo = b & 0xF
        hi = (b >> 4) & 0x1
        b0 = lo[:, :, 0, 0, :] | (lo[:, :, 0, 1, :] << 4)
        b1 = lo[:, :, 0, 2, :] | (lo[:, :, 0, 3, :] << 4)
        b2 = lo[:, :, 1, 0, :] | (lo[:, :, 1, 1, :] << 4)
        b3 = lo[:, :, 1, 2, :] | (lo[:, :, 1, 3, :] << 4)
        b4 = (
            hi[:, :, 0, 0, :]
            | (hi[:, :, 0, 1, :] << 1)
            | (hi[:, :, 0, 2, :] << 2)
            | (hi[:, :, 0, 3, :] << 3)
            | (hi[:, :, 1, 0, :] << 4)
            | (hi[:, :, 1, 1, :] << 5)
            | (hi[:, :, 1, 2, :] << 6)
            | (hi[:, :, 1, 3, :] << 7)
        )
        w0 = b0[:, :, 0] | (b0[:, :, 1] << 8) | (b0[:, :, 2] << 16) | (b0[:, :, 3] << 24)
        w1 = b1[:, :, 0] | (b1[:, :, 1] << 8) | (b1[:, :, 2] << 16) | (b1[:, :, 3] << 24)
        w2 = b2[:, :, 0] | (b2[:, :, 1] << 8) | (b2[:, :, 2] << 16) | (b2[:, :, 3] << 24)
        w3 = b3[:, :, 0] | (b3[:, :, 1] << 8) | (b3[:, :, 2] << 16) | (b3[:, :, 3] << 24)
        w4 = b4[:, :, 0] | (b4[:, :, 1] << 8) | (b4[:, :, 2] << 16) | (b4[:, :, 3] << 24)
        return mx.contiguous(
            mx.stack([w0, w1, w2, w3, w4], axis=-1).reshape(N, (K // 32) * 5)
        )
    b = u.reshape(N, K // 16, 4, 4)
    lo = b & 0xF
    hi = (b >> 4) & 0x3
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
    return mx.contiguous(mx.stack([w0, w1, w2], axis=-1).reshape(N, (K // 16) * 3))


def pack_sym_weights(
    weight: mx.array,
    bits: int,
    *,
    hadamard: bool = True,
    mse_clip: bool = True,
    imatrix: mx.array | None = None,
    hessian: mx.array | None = None,
    asym_rhs: mx.array | None = None,
    scale_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array]:
    """Quantize a 2D [N, K] float16/bfloat16 weight into packed W{2N,3N,4N,4S,6S,8S}.

    Returns ``(packed_weight uint32 [N, K*eff_bits/32], scales [N, K/128])``.
    Optional ``imatrix`` (``[K]`` diagonal importance) and ``hessian``
    (either block-diagonal ``[K/128, 128, 128]`` or full rotated Gram
    ``[K, K]`` / ``[1, K, K]``) improve scale selection and run monotonically
    non-increasing Hessian rounding refinement.
    """
    if bits not in SYM_SUPPORTED_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {SYM_SUPPORTED_BITS}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {weight.shape}")
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if N <= 0 or K <= 0:
        raise ValueError(f"Weight dimensions must be positive, got shape ({N}, {K})")
    if K % SYM_GROUP_SIZE != 0:
        raise ValueError(f"K={K} must be a multiple of {SYM_GROUP_SIZE}")
    if scale_dtype is not None:
        dt = scale_dtype
    elif bits in SYM_NONUNIFORM_BITS or bits in SYM_VQ_BITS:
        dt = mx.float16
    else:
        dt = weight.dtype if weight.dtype in (mx.float16, mx.bfloat16) else mx.bfloat16

    G = K // SYM_GROUP_SIZE
    wf = weight.astype(mx.float32).reshape(N, G, SYM_GROUP_SIZE)
    if hadamard:
        wf = mx.hadamard_transform(wf)
    amax = mx.max(mx.abs(wf), axis=-1)
    rms = mx.sqrt(mx.mean(wf * wf, axis=-1))

    is_full_gram = False
    chan_weights: mx.array | None = None
    if hessian is not None:
        if hessian.shape == (K, K) or hessian.shape == (1, K, K):
            is_full_gram = True
            h_mat = hessian[0] if hessian.ndim == 3 else hessian
            chan_weights = mx.maximum(
                mx.diagonal(h_mat.astype(mx.float32)), 1e-12
            ).reshape(1, G, SYM_GROUP_SIZE)
        elif hessian.shape == (G, SYM_GROUP_SIZE, SYM_GROUP_SIZE):
            chan_weights = mx.maximum(
                mx.diagonal(hessian.astype(mx.float32), axis1=-2, axis2=-1), 1e-12
            )[None, :, :]
        else:
            raise ValueError(
                f"Expected hessian shape ({G}, {SYM_GROUP_SIZE}, {SYM_GROUP_SIZE}) "
                f"or ({K}, {K}), got {hessian.shape}"
            )
    elif imatrix is not None:
        imp = mx.maximum(imatrix.astype(mx.float32).reshape(G, SYM_GROUP_SIZE), 1e-12)
        if hadamard:
            imp = mx.broadcast_to(
                mx.mean(imp, axis=-1, keepdims=True), (G, SYM_GROUP_SIZE)
            )
        chan_weights = imp[None, :, :]

    if bits in SYM_VQ_BITS:
        from . import _sym_vq

        return _sym_vq.pack_vq_weights(
            wf,
            bits,
            dt,
            mse_clip=mse_clip,
            hessian=hessian,
            is_full_gram=is_full_gram,
            chan_weights=chan_weights,
            asym_rhs=asym_rhs,
            refit_fn=_refit_block_scales_full_h,
        )

    if bits in SYM_NONUNIFORM_BITS:
        lut = _sym_lut_array(bits)
        lut_rms = float(mx.sqrt(mx.mean(lut * lut)).item())
        lut_max = float(mx.max(mx.abs(lut)).item())
        base_s = rms / lut_rms
        scales_f = _cast_sym_scale(base_s, dt)
        if mse_clip:
            mults = (
                (0.65, 0.72, 0.78, 0.84, 0.90, 0.96, 1.00, 1.05, 1.12, 1.20, 1.30, 1.42)
                if bits <= 3
                else (
                    0.85, 0.95, 1.05, 1.15, 1.25, 1.35, 1.45,
                    1.55, 1.65, 1.75, 1.88, 2.02,
                )
            )
            cands = [base_s * f for f in mults] + [
                amax * (a / lut_max) for a in (0.75, 0.85, 0.95, 1.00)
            ]
            scales_f = _search_wls_scales(
                wf,
                scales_f,
                cands,
                dt,
                lambda scaled: lut[_nearest_lut_idx(scaled, lut)],
                chan_weights=chan_weights,
                refit_iters=3,
            )
        inv = mx.where(scales_f > 0, 1.0 / mx.maximum(scales_f, 1e-30), 0.0)
        idx_blk = _nearest_lut_idx(wf * inv[..., None], lut)
        if hessian is not None:
            if is_full_gram and (
                mx.default_device() == mx.gpu
                or hessian.shape != (G, SYM_GROUP_SIZE, SYM_GROUP_SIZE)
            ):
                idx_blk, scales_f = _hessian_refine_nonuniform_gpu(
                    wf,
                    scales_f,
                    idx_blk,
                    hessian,
                    bits,
                    dt,
                    asym_rhs=asym_rhs,
                    refit_scales=mse_clip,
                )
            else:
                idx_blk = _hessian_refine_nonuniform_codes(
                    wf, scales_f, idx_blk, hessian, bits
                )
        scales = _cast_sym_scale(scales_f, dt).astype(dt)
        return _pack_sym_uint_indices(idx_blk.reshape(N, K), bits), mx.contiguous(scales)

    qmin = float(-(1 << (bits - 1)))
    qmax = float((1 << (bits - 1)) - 1)
    scales_f = _cast_sym_scale(mx.where(amax > 0, amax / qmax, 0.0), dt)
    if mse_clip and bits < 8:
        if bits == 4:
            rms_mults = (
                0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38,
                0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56,
            )
            amax_mults = (0.72, 0.80, 0.88, 0.95, 1.00)
        else:
            rms_mults = (
                0.065, 0.072, 0.078, 0.085, 0.092, 0.098,
                0.105, 0.112, 0.120, 0.128, 0.136, 0.145,
            )
            amax_mults = (0.85, 0.92, 0.96, 1.00)
        cands = [rms * f for f in rms_mults] + [amax * (a / qmax) for a in amax_mults]
        scales_f = _search_wls_scales(
            wf,
            scales_f,
            cands,
            dt,
            lambda scaled: mx.clip(mx.round(scaled), qmin, qmax),
            chan_weights=chan_weights,
            refit_iters=3,
        )
    elif mse_clip and bits == 8 and chan_weights is not None:
        cands = [
            amax * (alpha / qmax) for alpha in (0.95, 0.97, 0.985, 0.995, 1.00, 1.005)
        ]
        scales_f = _search_wls_scales(
            wf,
            scales_f,
            cands,
            dt,
            lambda scaled: mx.clip(mx.round(scaled), qmin, qmax),
            chan_weights=chan_weights,
            refit_iters=0,
        )

    inv = mx.where(scales_f > 0, 1.0 / mx.maximum(scales_f, 1e-30), 0.0)
    q_blk = mx.clip(mx.round(wf * inv[..., None]), qmin, qmax).astype(mx.int32)
    if hessian is not None:
        if is_full_gram:
            q_blk, scales_f = _hessian_refine_full_gpu(
                wf,
                scales_f,
                q_blk,
                hessian,
                bits,
                dt,
                asym_rhs=asym_rhs,
                refit_scales=mse_clip,
            )
        else:
            q_blk = _hessian_refine_codes(
                wf, scales_f, q_blk, hessian, qmax, qmin=qmin
            )
    scales = _cast_sym_scale(scales_f, dt).astype(dt)
    if bits == 8:
        packed = q_blk.astype(mx.int8).reshape(N, K).view(mx.uint32).reshape(N, K // 4)
        return mx.contiguous(packed), mx.contiguous(scales)
    bias_u = 8 if bits == 4 else 32
    return _pack_sym_uint_indices((q_blk + bias_u).reshape(N, K), bits), mx.contiguous(scales)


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
            (self.output_dims, _sym_pack_words(self.input_dims, self.bits)),
            dtype=mx.uint32,
        )
        self.scales = mx.zeros(
            (self.output_dims, self.input_dims // SYM_GROUP_SIZE), dtype=dtype
        )
        if bias:
            self.bias = mx.zeros((self.output_dims,), dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        m = x.size // int(x.shape[-1])
        act_dt = (
            x.dtype if x.dtype in (mx.float16, mx.bfloat16) else self.scales.dtype
        )
        if (
            m >= self.a8_min_tokens
            and self.output_dims % 64 == 0
            and fast.sym_int_nax_available()
        ):
            cached_a8 = _lookup_sym_a8(x, self.hadamard)
            if cached_a8 is not None and cached_a8[0].shape == x.shape:
                qa, sa = cached_a8
            else:
                pre_rot = _lookup_sym_rot(x) if self.hadamard else None
                effective_hadamard = self.hadamard and pre_rot is None
                x_in = mx.contiguous(pre_rot if pre_rot is not None else x)
                if x_in.dtype != act_dt:
                    x_in = x_in.astype(act_dt)
                qa, sa = fast.sym_a8_stage_a(x_in, hadamard=effective_hadamard)
                _remember_sym_a8(x, self.hadamard, qa, sa)
            out = fast.sym_qmm_t_nax(
                qa,
                sa,
                self.weight,
                self.scales,
                self.bits,
                out_dtype_mode=_sym_out_dtype_mode(act_dt),
            )
        else:
            pre_rot = _lookup_sym_rot(x) if self.hadamard else None
            effective_hadamard = self.hadamard and pre_rot is None
            x_in = mx.contiguous(pre_rot if pre_rot is not None else x)
            if x_in.dtype != act_dt:
                x_in = x_in.astype(act_dt)
            if effective_hadamard and m > 1:
                x_rot = fast.sym_fwht_128(x_in)
                _remember_sym_rot(x, x_rot)
                out = fast.sym_qmv(
                    x_rot, self.weight, self.scales, self.bits, hadamard=False
                )
            else:
                out = fast.sym_qmv(
                    x_in,
                    self.weight,
                    self.scales,
                    self.bits,
                    hadamard=effective_hadamard,
                )
        if "bias" in self:
            b = self.bias
            out = out + (b if b.dtype == out.dtype else b.astype(out.dtype))
        return out

    @classmethod
    def from_linear(
        cls,
        linear: nn.Module,
        *,
        bits: int = 6,
        hadamard: bool = True,
        mse_clip: bool = True,
        imatrix: mx.array | None = None,
        hessian: mx.array | None = None,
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
            w.astype(dtype),
            bits,
            hadamard=hadamard,
            mse_clip=mse_clip,
            imatrix=imatrix,
            hessian=hessian,
        )
        layer.weight = packed
        layer.scales = scales
        if has_bias:
            layer.bias = linear.bias.astype(dtype)
        mx.eval(layer.weight, layer.scales)
        return layer


class SymSwitchLinear(nn.Module):
    """Routed MoE symmetric block-integer (W8S/W6S/W4S, GS=128) switch linear."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        bits: int = 4,
        *,
        hadamard: bool = True,
        bias: bool = False,
        dtype: mx.Dtype = mx.bfloat16,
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
        self.num_experts = int(num_experts)
        self.bits = int(bits)
        self.group_size = SYM_GROUP_SIZE
        self.hadamard = bool(hadamard)
        self.nax_min_routes = max(_DEFAULT_MOE_NAX_MIN_ROUTES, 2 * self.num_experts)
        self.weight = mx.zeros(
            (
                self.num_experts,
                self.output_dims,
                _sym_pack_words(self.input_dims, self.bits),
            ),
            dtype=mx.uint32,
        )
        self.scales = mx.zeros(
            (self.num_experts, self.output_dims, self.input_dims // SYM_GROUP_SIZE),
            dtype=dtype,
        )
        if bias:
            self.bias = mx.zeros((self.num_experts, self.output_dims), dtype=dtype)

    def _should_use_nax(self, total_routes: int) -> bool:
        return (
            total_routes >= self.nax_min_routes
            and self.output_dims % 64 == 0
            and fast.sym_int_nax_available()
            and fast.has_symbol("sym_gather_qmm_nax")
            and fast.has_symbol("sym_moe_tile_scan")
        )

    def _run_nax_gather(
        self,
        x_orig: mx.array,
        x_2d: mx.array,
        indices: mx.array,
        effective_hadamard: bool,
        sorted_indices: bool,
        routes_per_x: int,
    ) -> mx.array:
        K = self.input_dims
        x_rows = x_2d.size // K
        act_dt = (
            x_2d.dtype if x_2d.dtype in (mx.float16, mx.bfloat16) else self.scales.dtype
        )
        cached_a8 = _lookup_sym_a8(x_orig, self.hadamard)
        if cached_a8 is not None and cached_a8[0].size // K == x_rows:
            qa, sa = cached_a8
        else:
            qa, sa = fast.sym_a8_stage_a(x_2d, hadamard=effective_hadamard)
            _remember_sym_a8(x_orig, self.hadamard, qa, sa)

        cached_tiles = _lookup_sym_moe_tiles(
            indices, self.num_experts, sorted_indices
        )
        if cached_tiles is not None:
            tile_meta, tile_count, row_order = cached_tiles
        else:
            idx_flat = mx.contiguous(indices.reshape(-1))
            if idx_flat.dtype != mx.uint32:
                idx_flat = idx_flat.astype(mx.uint32)
            if sorted_indices:
                tile_meta, tile_count = fast.sym_moe_tile_scan(
                    idx_flat, self.num_experts
                )
                row_order = idx_flat
            else:
                row_order = mx.argsort(idx_flat).astype(mx.uint32)
                sorted_idx = mx.take(idx_flat, row_order, axis=0)
                tile_meta, tile_count = fast.sym_moe_tile_scan(
                    sorted_idx, self.num_experts
                )
            _remember_sym_moe_tiles(
                indices,
                self.num_experts,
                sorted_indices,
                tile_meta,
                tile_count,
                row_order,
            )

        return fast.sym_gather_qmm_nax(
            qa,
            sa,
            self.weight,
            self.scales,
            tile_meta,
            tile_count,
            row_order,
            self.bits,
            routes_per_x=routes_per_x,
            use_order=not sorted_indices,
            out_dtype_mode=_sym_out_dtype_mode(act_dt),
        )

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        K = self.input_dims
        x_rows = x.size // K
        total_routes = int(indices.size)
        act_dt = (
            x.dtype if x.dtype in (mx.float16, mx.bfloat16) else self.scales.dtype
        )
        if total_routes == 0:
            return mx.zeros((*indices.shape, 1, self.output_dims), dtype=act_dt)

        # Match MLX SwitchLinear broadcasting when x has trailing [..., 1, K].
        if x.ndim >= 2 and x.shape[-2] == 1 and total_routes % x_rows == 0:
            routes_per_x = total_routes // x_rows
            if self._should_use_nax(total_routes):
                cached_a8 = _lookup_sym_a8(x, self.hadamard)
                if cached_a8 is not None and cached_a8[0].size // K == x_rows:
                    x_2d = mx.contiguous(x.reshape(x_rows, K))
                    effective_hadamard = False
                else:
                    pre_rot = _lookup_sym_rot(x) if self.hadamard else None
                    effective_hadamard = self.hadamard and pre_rot is None
                    x_src = pre_rot if pre_rot is not None else x
                    if x_src.dtype != act_dt:
                        x_src = x_src.astype(act_dt)
                    x_2d = mx.contiguous(x_src.reshape(x_rows, K))
                out = self._run_nax_gather(
                    x,
                    x_2d,
                    indices,
                    effective_hadamard,
                    bool(sorted_indices),
                    routes_per_x,
                ).reshape(*indices.shape, 1, self.output_dims)
            else:
                pre_rot = _lookup_sym_rot(x) if self.hadamard else None
                effective_hadamard = self.hadamard and pre_rot is None
                x_src = pre_rot if pre_rot is not None else x
                if x_src.dtype != act_dt:
                    x_src = x_src.astype(act_dt)
                x_2d = mx.contiguous(x_src.reshape(x_rows, K))
                if effective_hadamard and total_routes > x_rows:
                    # Share one FWHT-128 across all top_k experts and sibling up/gate projections.
                    x_2d = fast.sym_fwht_128(x_2d)
                    _remember_sym_rot(x, x_2d.reshape(x.shape))
                    effective_hadamard = False
                out = fast.sym_gather_qmv(
                    x_2d,
                    self.weight,
                    self.scales,
                    indices,
                    self.bits,
                    hadamard=effective_hadamard,
                )
                out = mx.expand_dims(out, -2)
        else:
            # General broadcast fallback: expand x and indices to a common batch shape.
            pre_rot = _lookup_sym_rot(x) if self.hadamard else None
            effective_hadamard = self.hadamard and pre_rot is None
            x_src = pre_rot if pre_rot is not None else x
            if x_src.dtype != act_dt:
                x_src = x_src.astype(act_dt)
            x_batch = x_src.shape[:-2]
            idx_batch = indices.shape
            b_shape = mx.broadcast_shapes(x_batch, idx_batch)
            m_inner = int(x_src.shape[-2])
            x_exp = mx.contiguous(
                mx.broadcast_to(x_src, (*b_shape, m_inner, K)).reshape(-1, K)
            )
            idx_exp = mx.contiguous(
                mx.broadcast_to(
                    mx.expand_dims(indices, -1), (*b_shape, m_inner)
                ).reshape(-1)
            )
            if self._should_use_nax(int(idx_exp.size)):
                out = self._run_nax_gather(
                    x_exp,
                    x_exp,
                    idx_exp,
                    effective_hadamard,
                    bool(sorted_indices),
                    1,
                ).reshape(*b_shape, m_inner, self.output_dims)
            else:
                if effective_hadamard:
                    x_exp = fast.sym_fwht_128(x_exp)
                    effective_hadamard = False
                out = fast.sym_gather_qmv(
                    x_exp,
                    self.weight,
                    self.scales,
                    idx_exp,
                    self.bits,
                    hadamard=effective_hadamard,
                ).reshape(*b_shape, m_inner, self.output_dims)

        if "bias" in self:
            b = mx.expand_dims(self["bias"][indices], -2)
            out = out + (b if b.dtype == out.dtype else b.astype(out.dtype))
        return out

    @classmethod
    def from_switch_linear(
        cls,
        switch_mod: nn.Module,
        *,
        bits: int = 4,
        hadamard: bool = True,
        mse_clip: bool = True,
        imatrix: mx.array | None = None,
        hessian: mx.array | None = None,
    ) -> "SymSwitchLinear":
        """Convert a ``SwitchLinear`` or ``QuantizedSwitchLinear`` to ``SymSwitchLinear``."""
        if hasattr(switch_mod, "scales") and hasattr(switch_mod, "group_size"):
            w = mx.dequantize(
                switch_mod.weight,
                switch_mod.scales,
                switch_mod.get("biases"),
                group_size=switch_mod.group_size,
                bits=switch_mod.bits,
                mode=getattr(switch_mod, "mode", "affine"),
            )
            dtype = switch_mod.scales.dtype
        elif hasattr(switch_mod, "weight") and switch_mod.weight.ndim == 3:
            w = switch_mod.weight
            dtype = w.dtype if w.dtype in (mx.float16, mx.bfloat16) else mx.bfloat16
        else:
            raise TypeError(f"Unsupported switch linear type: {type(switch_mod)}")

        num_experts, out_dims, in_dims = (
            int(w.shape[0]),
            int(w.shape[1]),
            int(w.shape[2]),
        )
        has_bias = "bias" in switch_mod and switch_mod.bias is not None
        layer = cls(
            in_dims,
            out_dims,
            num_experts,
            bits=bits,
            hadamard=hadamard,
            bias=has_bias,
            dtype=dtype,
        )
        w_typed = w.astype(dtype)
        packed_list: list[mx.array] = []
        scales_list: list[mx.array] = []
        for e in range(num_experts):
            pw, sc = pack_sym_weights(
                w_typed[e],
                bits,
                hadamard=hadamard,
                mse_clip=mse_clip,
                imatrix=imatrix,
                hessian=hessian,
            )
            packed_list.append(pw)
            scales_list.append(sc)
        layer.weight = mx.contiguous(mx.stack(packed_list, axis=0))
        layer.scales = mx.contiguous(mx.stack(scales_list, axis=0))
        if has_bias:
            layer.bias = switch_mod.bias.astype(dtype)
        mx.eval(layer.weight, layer.scales)
        return layer


_SYM_NORM_SUBCLASSES: dict[type, type] = {}
_SYM_SWITCH_GLU_SUBCLASSES: dict[type, type] = {}


class _SymDualNorm:
    """RMSNorm mixin emitting plain + rotated (decode) or plain + Stage-A (prefill)."""

    def __call__(self, x: mx.array) -> mx.array:
        weight = self.get("weight") if hasattr(self, "get") else getattr(self, "weight", None)
        eps = float(getattr(self, "eps", 1e-6))
        if (
            isinstance(weight, mx.array)
            and x.dtype in (mx.float16, mx.bfloat16)
            and weight.dtype == x.dtype
            and x.ndim >= 1
            and x.shape[-1] == weight.shape[0]
            and x.shape[-1] % SYM_GROUP_SIZE == 0
            and fast.sym_int_available()
        ):
            m = x.size // int(x.shape[-1])
            if (
                x.ndim >= 2
                and m >= _DEFAULT_A8_MIN_TOKENS
                and fast.sym_int_nax_available()
                and fast.has_symbol("sym_rmsnorm_a8_stage_a")
            ):
                plain, qa, sa = fast.sym_rmsnorm_a8_stage_a(
                    x, weight, eps, hadamard=True
                )
                _remember_sym_a8(plain, True, qa, sa)
                return plain
            rot, plain = fast.sym_rmsnorm_fwht_128(x, weight, eps)
            _remember_sym_rot(plain, rot)
            return plain
        return super().__call__(x)


class _SymSwitchGLU:
    """SwitchGLU mixin avoiding _gather_sort/_scatter_unsort copies for SymSwitchLinear."""

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        idx = mx.stop_gradient(indices)
        total_routes = int(idx.size)
        up = self.up_proj
        gate = self.gate_proj
        down = self.down_proj
        if (
            total_routes > 0
            and up._should_use_nax(total_routes)
            and gate._should_use_nax(total_routes)
            and down._should_use_nax(total_routes)
            and "bias" not in up
            and "bias" not in gate
            and "bias" not in down
        ):
            K = up.input_dims
            x_rows = x.size // K
            if x_rows > 0 and total_routes % x_rows == 0:
                routes_per_x = total_routes // x_rows
                act_dt = (
                    x.dtype if x.dtype in (mx.float16, mx.bfloat16) else up.scales.dtype
                )
                out_mode = _sym_out_dtype_mode(act_dt)
                cached_a8 = _lookup_sym_a8(x, up.hadamard)
                if cached_a8 is not None and cached_a8[0].size // K == x_rows:
                    qa, sa = cached_a8
                else:
                    pre_rot = _lookup_sym_rot(x) if up.hadamard else None
                    eff_h = up.hadamard and pre_rot is None
                    x_src = pre_rot if pre_rot is not None else x
                    if x_src.dtype != act_dt:
                        x_src = x_src.astype(act_dt)
                    qa, sa = fast.sym_a8_stage_a(
                        mx.contiguous(x_src.reshape(x_rows, K)), hadamard=eff_h
                    )
                    _remember_sym_a8(x, up.hadamard, qa, sa)

                cached_tiles = _lookup_sym_moe_tiles(idx, up.num_experts, False)
                if cached_tiles is not None:
                    tile_meta, tile_count, row_order = cached_tiles
                else:
                    idx_flat = mx.contiguous(idx.reshape(-1))
                    if idx_flat.dtype != mx.uint32:
                        idx_flat = idx_flat.astype(mx.uint32)
                    row_order = mx.argsort(idx_flat).astype(mx.uint32)
                    sorted_idx = mx.take(idx_flat, row_order, axis=0)
                    tile_meta, tile_count = fast.sym_moe_tile_scan(
                        sorted_idx, up.num_experts
                    )
                    _remember_sym_moe_tiles(
                        idx, up.num_experts, False, tile_meta, tile_count, row_order
                    )

                x_up = fast.sym_gather_qmm_nax(
                    qa,
                    sa,
                    up.weight,
                    up.scales,
                    tile_meta,
                    tile_count,
                    row_order,
                    up.bits,
                    routes_per_x=routes_per_x,
                    order_mode=2,
                    out_dtype_mode=out_mode,
                )
                if gate.hadamard == up.hadamard:
                    qa_g, sa_g = qa, sa
                else:
                    x_g = mx.contiguous(x.reshape(x_rows, K))
                    if x_g.dtype != act_dt:
                        x_g = x_g.astype(act_dt)
                    qa_g, sa_g = fast.sym_a8_stage_a(x_g, hadamard=gate.hadamard)
                x_gate = fast.sym_gather_qmm_nax(
                    qa_g,
                    sa_g,
                    gate.weight,
                    gate.scales,
                    tile_meta,
                    tile_count,
                    row_order,
                    gate.bits,
                    routes_per_x=routes_per_x,
                    order_mode=2,
                    out_dtype_mode=out_mode,
                )
                act = self.activation(x_up, x_gate)
                if act.dtype != act_dt:
                    act = act.astype(act_dt)
                qa_d, sa_d = fast.sym_a8_stage_a(
                    mx.contiguous(act), hadamard=down.hadamard
                )
                out = fast.sym_gather_qmm_nax(
                    qa_d,
                    sa_d,
                    down.weight,
                    down.scales,
                    tile_meta,
                    tile_count,
                    row_order,
                    down.bits,
                    routes_per_x=1,
                    order_mode=3,
                    out_dtype_mode=out_mode,
                )
                return out.reshape(*idx.shape, down.output_dims)

        x_exp = mx.expand_dims(x, (-2, -3))
        _propagate_sym_memo(x, x_exp)
        x_up = up(x_exp, idx, sorted_indices=False)
        x_gate = gate(x_exp, idx, sorted_indices=False)
        out = down(self.activation(x_up, x_gate), idx, sorted_indices=False)
        return out.squeeze(-2)


def _rebase_sym_switch_glu(mod: nn.Module) -> bool:
    base = type(mod)
    if issubclass(base, _SymSwitchGLU):
        return False
    cls = _SYM_SWITCH_GLU_SUBCLASSES.get(base)
    if cls is None:
        cls = type(f"Sym{base.__name__}", (_SymSwitchGLU, base), {})
        _SYM_SWITCH_GLU_SUBCLASSES[base] = cls
    object.__setattr__(mod, "_sym_orig_cls", base)
    mod.__class__ = cls
    return True


def _rebase_sym_norm(norm: nn.Module, readers: list[tuple[nn.Module, str]]) -> bool:
    base = type(norm)
    if issubclass(base, _SymDualNorm):
        object.__setattr__(norm, "_sym_norm_readers", tuple(readers))
        return False
    cls = _SYM_NORM_SUBCLASSES.get(base)
    if cls is None:
        cls = type(f"Sym{base.__name__}", (_SymDualNorm, base), {})
        _SYM_NORM_SUBCLASSES[base] = cls
    object.__setattr__(norm, "_sym_orig_cls", base)
    object.__setattr__(norm, "_sym_norm_readers", tuple(readers))
    norm.__class__ = cls
    return True


def _collect_sym_readers(container: Any, names: tuple[str, ...]) -> list[tuple[nn.Module, str]]:
    if container is None:
        return []
    found: list[tuple[nn.Module, str]] = []
    for name in names:
        mod = getattr(container, name, None)
        if isinstance(mod, (SymBlockLinear, SymSwitchLinear)) and mod.hadamard:
            found.append((container, name))
    return found


def install_sym_runtime(model: nn.Module) -> int:
    """Install fused RMSNorm+FWHT-128 producer fusion on eligible decoder norms."""
    if not fast.sym_int_available():
        from omlx.custom_kernels import format_kernel_recovery_hint

        logger.warning(
            "Skipping symmetric block-integer runtime fusion: native Metal kernels "
            "(quant_matmul / sym_int) are unavailable. %s",
            format_kernel_recovery_hint(),
        )
        return 0
    owner = getattr(model, "language_model", None) or model
    layers = getattr(owner, "layers", None)
    if not isinstance(layers, (list, tuple)):
        inner = getattr(owner, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
    if not isinstance(layers, (list, tuple)):
        return 0

    fused = 0
    for layer in layers:
        attn_norm = getattr(layer, "input_layernorm", None) or getattr(layer, "operator_norm", None)
        if isinstance(attn_norm, nn.RMSNorm):
            attn_readers = _collect_sym_readers(
                getattr(layer, "self_attn", None) or getattr(layer, "attn", None),
                ("q_proj", "k_proj", "v_proj", "qkv_proj"),
            ) + _collect_sym_readers(
                getattr(layer, "linear_attn", None) or getattr(layer, "conv", None),
                ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "in_proj"),
            )
            if attn_readers and _rebase_sym_norm(attn_norm, attn_readers):
                fused += 1

        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        switch_mlp = getattr(mlp, "switch_mlp", None) if mlp is not None else None
        if (
            switch_mlp is not None
            and isinstance(getattr(switch_mlp, "gate_proj", None), SymSwitchLinear)
            and isinstance(getattr(switch_mlp, "up_proj", None), SymSwitchLinear)
            and isinstance(getattr(switch_mlp, "down_proj", None), SymSwitchLinear)
            and hasattr(switch_mlp, "activation")
        ):
            _rebase_sym_switch_glu(switch_mlp)

        mlp_norm = getattr(layer, "post_attention_layernorm", None) or getattr(layer, "ffn_norm", None)
        if isinstance(mlp_norm, nn.RMSNorm):
            mlp_readers = _collect_sym_readers(
                mlp, ("gate_proj", "up_proj", "w1", "w3")
            )
            if mlp is not None:
                mlp_readers += _collect_sym_readers(
                    switch_mlp, ("gate_proj", "up_proj")
                ) + _collect_sym_readers(
                    getattr(mlp, "shared_expert", None), ("gate_proj", "up_proj")
                )
            if mlp_readers and _rebase_sym_norm(mlp_norm, mlp_readers):
                fused += 1
    return fused


def release_wrapped(model: nn.Module) -> list[tuple[Any, type[Any]]]:
    """Restore any fused RMSNorm/SwitchGLU whose SymBlock module was wrapped (e.g. LoRA).

    Returns ``(module, fused_class)`` pairs so callers (such as
    ``AdapterSwitch``) can restore the fused class when returning to the base
    model.
    """
    released: list[tuple[Any, type[Any]]] = []
    for _, mod in model.named_modules():
        if isinstance(mod, _SymSwitchGLU):
            if not (
                isinstance(getattr(mod, "gate_proj", None), SymSwitchLinear)
                and isinstance(getattr(mod, "up_proj", None), SymSwitchLinear)
                and isinstance(getattr(mod, "down_proj", None), SymSwitchLinear)
            ):
                orig = getattr(mod, "_sym_orig_cls", None)
                if orig is not None:
                    prev_cls: type[Any] = type(mod)
                    mod.__class__ = orig
                    released.append((mod, prev_cls))
            continue
        if not isinstance(mod, _SymDualNorm):
            continue
        readers = getattr(mod, "_sym_norm_readers", ())
        still_sym = any(
            isinstance(getattr(parent, attr, None), (SymBlockLinear, SymSwitchLinear))
            for parent, attr in readers
        )
        all_sym = all(
            isinstance(getattr(parent, attr, None), (SymBlockLinear, SymSwitchLinear))
            for parent, attr in readers
        )
        if not still_sym or not all_sym:
            orig = getattr(mod, "_sym_orig_cls", None)
            if orig is not None:
                prev_norm_cls: type[Any] = type(mod)
                mod.__class__ = orig
                released.append((mod, prev_norm_cls))
    return released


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
    input_dims = first.input_dims
    if not all(
        lin.bits == bits
        and lin.hadamard == hadamard
        and lin.scales.dtype == dtype
        and lin.input_dims == input_dims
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
    act_dt = x.dtype if x.dtype in (mx.float16, mx.bfloat16) else first.scales.dtype
    pre_rot = _lookup_sym_rot(x) if first.hadamard else None
    hadamard = first.hadamard and pre_rot is None
    x_in = mx.contiguous(pre_rot if pre_rot is not None else x)
    if x_in.dtype != act_dt:
        x_in = x_in.astype(act_dt)
    m = x_in.size // int(x_in.shape[-1])
    if (
        m >= first.a8_min_tokens
        and int(weights.shape[0]) % 64 == 0
        and fast.sym_int_nax_available()
    ):
        qa, sa = fast.sym_a8_stage_a(x_in, hadamard=hadamard)
        out = fast.sym_qmm_t_nax(
            qa,
            sa,
            weights,
            scales,
            first.bits,
            out_dtype_mode=_sym_out_dtype_mode(act_dt),
        )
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
    act_dt = x.dtype if x.dtype in (mx.float16, mx.bfloat16) else first.scales.dtype
    pre_rot = _lookup_sym_rot(x) if first.hadamard else None
    all_had = all(lin.hadamard for lin in linears)
    x_plain = mx.contiguous(x)
    if x_plain.dtype != act_dt:
        x_plain = x_plain.astype(act_dt)
    x_in = (
        mx.contiguous(pre_rot if pre_rot.dtype == act_dt else pre_rot.astype(act_dt))
        if pre_rot is not None and all_had
        else x_plain
    )
    m = x_in.size // int(x_in.shape[-1])
    hadamard = first.hadamard and not (pre_rot is not None and all_had)
    use_nax = (
        m >= first.a8_min_tokens
        and fast.sym_int_nax_available()
        and all(
            lin.output_dims % 64 == 0 and lin.hadamard == first.hadamard
            for lin in linears
        )
    )
    if use_nax:
        qa, sa = fast.sym_a8_stage_a(x_in, hadamard=hadamard)
        out_mode = _sym_out_dtype_mode(act_dt)
        outs = []
        for lin in linears:
            y = fast.sym_qmm_t_nax(
                qa, sa, lin.weight, lin.scales, lin.bits, out_dtype_mode=out_mode
            )
            if "bias" in lin:
                b = lin.bias
                y = y + (b if b.dtype == y.dtype else b.astype(y.dtype))
            outs.append(y)
        return tuple(outs)

    shared_x = (
        x_in
        if pre_rot is not None and all_had
        else (
            fast.sym_fwht_128(x_plain)
            if m > 1 and all_had
            else None
        )
    )
    outs = []
    for lin in linears:
        if shared_x is not None:
            y = fast.sym_qmv(shared_x, lin.weight, lin.scales, lin.bits, hadamard=False)
        elif lin.hadamard and pre_rot is not None:
            y = fast.sym_qmv(
                mx.contiguous(
                    pre_rot if pre_rot.dtype == act_dt else pre_rot.astype(act_dt)
                ),
                lin.weight,
                lin.scales,
                lin.bits,
                hadamard=False,
            )
        elif m > 1 and lin.hadamard:
            y = fast.sym_qmv(
                fast.sym_fwht_128(x_plain), lin.weight, lin.scales, lin.bits, hadamard=False
            )
        else:
            y = fast.sym_qmv(
                x_plain, lin.weight, lin.scales, lin.bits, hadamard=lin.hadamard
            )
        if "bias" in lin:
            b = lin.bias
            y = y + (b if b.dtype == y.dtype else b.astype(y.dtype))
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


def _is_switch_linear_module(mod: nn.Module) -> bool:
    name = type(mod).__name__
    return name in ("SwitchLinear", "QuantizedSwitchLinear")


def convert_model_to_sym_block_int(
    model: nn.Module,
    preset: str = "w6s",
    *,
    hadamard: bool = True,
    mse_clip: bool = True,
    min_output_dims: int = 64,
    include_quantized: bool = False,
    quantize_experts: bool = False,
    imatrices: dict[str, mx.array] | None = None,
    hessians: dict[str, mx.array] | None = None,
    bit_plan: dict[str, int] | None = None,
    a8_min_tokens: int = _DEFAULT_A8_MIN_TOKENS,
) -> dict[str, Any]:
    """Replace eligible linear and optional MoE switch modules with symmetric block-int.

    Returns the ``quantization_config`` metadata dict describing every converted
    module.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    dense_bits, mlp_bits = PRESETS[preset]
    dense_only = preset in _DENSE_ONLY_PRESETS
    do_experts = (quantize_experts or preset in _MOE_EXPERT_PRESETS) and not dense_only
    total_layers = _infer_layer_count(model)

    layer_specs: dict[str, dict[str, Any]] = {}
    switch_specs: dict[str, dict[str, Any]] = {}
    targets: list[tuple[str, nn.Module, int, bool]] = []
    for path, mod in model.named_modules():
        if not path:
            continue
        if isinstance(mod, nn.Linear):
            if dense_only:
                continue
            out_dims, in_dims = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            is_switch = False
        elif (include_quantized or dense_only) and isinstance(mod, nn.QuantizedLinear):
            if dense_only and (mod.bits != 8 or any(m in path for m in _DENSE_SKIP_MARKERS)):
                continue
            out_dims = int(mod.weight.shape[0])
            in_dims = int(mod.scales.shape[1]) * int(mod.group_size)
            is_switch = False
        elif do_experts and _is_switch_linear_module(mod):
            if hasattr(mod, "scales") and hasattr(mod, "group_size"):
                if not include_quantized:
                    continue
                out_dims = int(mod.weight.shape[1])
                in_dims = int(mod.scales.shape[2]) * int(mod.group_size)
            elif hasattr(mod, "weight") and mod.weight.ndim == 3:
                out_dims, in_dims = int(mod.weight.shape[1]), int(mod.weight.shape[2])
            else:
                continue
            is_switch = True
        else:
            continue
        if in_dims % SYM_GROUP_SIZE != 0 or out_dims < min_output_dims:
            continue
        if "embed" in path or path.endswith("lm_head"):
            continue
        if bit_plan is not None and path in bit_plan:
            bits = int(bit_plan[path])
        else:
            bits = (
                dense_bits
                if dense_only
                else (
                    mlp_bits
                    if (is_switch or _is_mlp_body_path(path, total_layers))
                    else dense_bits
                )
            )
        targets.append((path, mod, bits, is_switch))

    for path, mod, bits, is_switch in targets:
        im = imatrices.get(path) if imatrices else None
        hs = hessians.get(path) if hessians else None
        if is_switch:
            sw = SymSwitchLinear.from_switch_linear(
                mod,
                bits=bits,
                hadamard=hadamard,
                mse_clip=mse_clip,
                imatrix=im,
                hessian=hs,
            )
            _set_submodule(model, path, sw)
            switch_specs[path] = {
                "bits": bits,
                "hadamard": hadamard,
                "in_dims": sw.input_dims,
                "out_dims": sw.output_dims,
                "num_experts": sw.num_experts,
                "bias": "bias" in sw,
                "dtype": "float16" if sw.scales.dtype == mx.float16 else "bfloat16",
            }
        else:
            sym = SymBlockLinear.from_linear(
                mod,
                bits=bits,
                hadamard=hadamard,
                mse_clip=mse_clip,
                imatrix=im,
                hessian=hs,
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
    if switch_specs:
        result["switch_layers"] = switch_specs
    if dense_only:
        result["preserve_mlx_quantization"] = True
    return result


def _resolve_distinct_dirs(
    src_dir: str | Path, out_dir: str | Path
) -> tuple[Path, Path]:
    src_path = Path(src_dir).expanduser().resolve()
    out_path = Path(out_dir).expanduser().resolve()
    if src_path == out_path:
        raise ValueError(f"Source and output directories must differ: {src_path}")
    return src_path, out_path


def _clean_output_weight_files(out_dir: Path) -> None:
    if not out_dir.is_dir():
        return
    for item in out_dir.iterdir():
        if (item.is_file() or item.is_symlink()) and (
            item.name.endswith(".safetensors")
            or item.name == "model.safetensors.index.json"
        ):
            item.unlink()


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


def _is_mtp_key(key: str) -> bool:
    return key.startswith(("mtp.", "language_model.mtp."))


def _strip_mtp_config_keys(config: dict[str, Any]) -> None:
    for cfg in (config, config.get("text_config")):
        if isinstance(cfg, dict):
            cfg.pop("mtp_num_hidden_layers", None)
            cfg.pop("num_nextn_predict_layers", None)


def save_sym_block_int_checkpoint(
    model: nn.Module,
    src_dir: str | Path,
    out_dir: str | Path,
    quant_config: dict[str, Any],
    *,
    preserve_mtp: bool = True,
    max_shard_bytes: int = 4_500_000_000,
) -> Path:
    """Save a converted model and ``config.json`` to ``out_dir``."""
    src_path, out_path = _resolve_distinct_dirs(src_dir, out_dir)
    _copy_non_weight_files(src_path, out_path)

    config = json.loads((src_path / "config.json").read_text())
    sym_layers = set((quant_config.get("layers") or {}).keys()) | set(
        (quant_config.get("switch_layers") or {}).keys()
    )
    if quant_config.get("preserve_mlx_quantization") and isinstance(
        config.get("quantization"), dict
    ):
        # Keep MLX quantization metadata for unconverted layers (e.g. routed
        # MoE experts, PLE, hyper-connections, lm_head), removing only keys
        # replaced by SymBlockLinear.
        mlx_q = {
            k: v
            for k, v in config["quantization"].items()
            if k not in sym_layers and (preserve_mtp or not _is_mtp_key(k))
        }
        config["quantization"] = mlx_q
    else:
        config.pop("quantization", None)
    if not preserve_mtp:
        _strip_mtp_config_keys(config)

    weights = dict(tree_flatten(model.parameters()))
    if not preserve_mtp:
        weights = {k: v for k, v in weights.items() if not _is_mtp_key(k)}
    else:
        # Preserve source MTP head tensors that mlx_lm/mlx_vlm drop during load.
        _, src_headers = _read_safetensors_headers(src_path)
        mtp_by_shard: dict[Path, list[str]] = {}
        for key, (shard, _, _) in src_headers.items():
            if _is_mtp_key(key) and key not in weights:
                mtp_by_shard.setdefault(shard, []).append(key)
        for shard, mkeys in mtp_by_shard.items():
            sdata = mx.load(str(shard))
            for k in mkeys:
                if k in sdata:
                    weights[k] = sdata[k]
            del sdata

    quant_config["preserve_mtp"] = bool(preserve_mtp)
    config["quantization_config"] = quant_config
    (out_path / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    mx.eval(*weights.values())

    shards: list[dict[str, mx.array]] = [{}]
    cur_bytes = 0
    for key, arr in weights.items():
        if cur_bytes > 0 and cur_bytes + arr.nbytes > max_shard_bytes:
            shards.append({})
            cur_bytes = 0
        shards[-1][key] = arr
        cur_bytes += arr.nbytes

    _clean_output_weight_files(out_path)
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
    """Replace modules listed in ``layers`` and ``switch_layers`` with empty shells."""
    layers = quant_config.get("layers") or {}
    switch_layers = quant_config.get("switch_layers") or {}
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
    for path, spec in switch_layers.items():
        dtype = mx.float16 if spec.get("dtype") == "float16" else mx.bfloat16
        shell = SymSwitchLinear(
            int(spec["in_dims"]),
            int(spec["out_dims"]),
            int(spec["num_experts"]),
            bits=int(spec["bits"]),
            hadamard=bool(spec.get("hadamard", True)),
            bias=bool(spec.get("bias", False)),
            dtype=dtype,
        )
        _set_submodule(model, path, shell)
        installed += 1
    return installed


def _filter_strict_weights(
    model: nn.Module, weights: dict[str, mx.array]
) -> list[tuple[str, mx.array]]:
    """Verify every expected parameter is present and drop only known optional prefixes."""
    expected = set(dict(tree_flatten(model.parameters())).keys())
    missing = expected - weights.keys()
    if missing:
        sample = ", ".join(sorted(missing)[:6])
        raise ValueError(
            f"{SYM_QUANT_METHOD}: missing {len(missing)} parameter(s): {sample}"
        )
    optional_prefixes = (
        "vision_tower.",
        "model.visual.",
        "visual.",
        "mtp.",
        "language_model.mtp.",
    )
    extra = weights.keys() - expected
    unexpected = [
        k for k in extra if not any(k.startswith(pfx) for pfx in optional_prefixes)
    ]
    if unexpected:
        sample = ", ".join(sorted(unexpected)[:6])
        raise ValueError(
            f"{SYM_QUANT_METHOD}: received {len(unexpected)} unexpected parameter(s): {sample}"
        )
    return [(k, weights[k]) for k in expected]


def _instantiate_model_shell(
    model_path: Path,
    *,
    config: dict[str, Any] | None = None,
    is_vlm: bool | None = None,
    strip_quantization: bool = True,
) -> tuple[nn.Module, Any, bool]:
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    cfg = (
        config
        if config is not None
        else json.loads((model_path / "config.json").read_text())
    )
    resolved_vlm = (
        bool(is_vlm)
        if is_vlm is not None
        else any(
            isinstance(cfg.get(k), dict)
            for k in ("vision_config", "vit_config", "mm_vision_tower")
        )
    )
    with contextlib.suppress(Exception):
        maybe_apply_pre_load_patches(str(model_path), for_vlm=resolved_vlm)

    raw_config = dict(cfg)
    raw_config.pop("quantization_config", None)
    if strip_quantization:
        raw_config.pop("quantization", None)

    if resolved_vlm:
        from mlx_vlm.utils import (
            apply_generation_config_defaults,
            get_model_and_args,
            load_processor,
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
    else:
        from mlx_lm.utils import _get_classes, load_tokenizer

        model_class, model_args_class = _get_classes(raw_config)
        model = model_class(model_args_class.from_dict(raw_config))
        processor = load_tokenizer(model_path)
    return model, processor, resolved_vlm


def load_sym_block_int_model(
    model_dir: str | Path, *, is_vlm: bool
) -> tuple[nn.Module, Any]:
    """Load a ``gomlx_sym_block_int`` checkpoint (pure or hybrid with MLX quant)."""
    model_path = Path(model_dir)
    config = json.loads((model_path / "config.json").read_text())
    quant_config = config.get("quantization_config") or {}
    if quant_config.get("quant_method") != SYM_QUANT_METHOD:
        raise ValueError(f"{model_path} is not a {SYM_QUANT_METHOD} checkpoint")

    if not fast.sym_int_available():
        from omlx.custom_kernels import format_kernel_recovery_hint

        raise RuntimeError(
            f"Cannot load {SYM_QUANT_METHOD} checkpoint '{model_path}': "
            "native Metal kernels (quant_matmul / sym_int) are required and unavailable. "
            f"{format_kernel_recovery_hint()}"
        )

    sym_layers = set((quant_config.get("layers") or {}).keys()) | set(
        (quant_config.get("switch_layers") or {}).keys()
    )
    mlx_quant = config.get("quantization") if isinstance(config.get("quantization"), dict) else None

    weights: dict[str, mx.array] = {}
    index_file = model_path / "model.safetensors.index.json"
    skip_mmap_ple = False
    if index_file.exists():
        weight_map = json.loads(index_file.read_text()).get("weight_map", {})
        has_ple_shards = any("ngram_embedding.shards." in k for k in weight_map)
        if has_ple_shards:
            try:
                from mlx_vlm.models.qwen4_exp.language import get_ple_runtime_mode

                skip_mmap_ple = get_ple_runtime_mode() == "mmap"
            except Exception:
                skip_mmap_ple = False
        if skip_mmap_ple:
            shard_files = [
                model_path / s
                for s in sorted(
                    {
                        sh
                        for k, sh in weight_map.items()
                        if "ngram_embedding.shards." not in k
                    }
                )
                if (model_path / s).exists()
            ]
        else:
            shard_files = [
                model_path / s
                for s in sorted(set(weight_map.values()))
                if (model_path / s).exists()
            ]
    else:
        shard_files = sorted(model_path.glob("*.safetensors"))
    for sf in shard_files:
        loaded = mx.load(str(sf))
        if skip_mmap_ple:
            for k, v in loaded.items():
                if "ngram_embedding.shards." not in k:
                    weights[k] = v
        else:
            weights.update(loaded)

    model, processor, _ = _instantiate_model_shell(
        model_path,
        config=config,
        is_vlm=is_vlm,
        strip_quantization=(mlx_quant is None),
    )

    if mlx_quant is not None:
        if is_vlm:
            from mlx_vlm.utils import (
                _has_quantized_weights,
                _quantization_for_module_path,
                _quantization_for_path,
                skip_multimodal_module,
            )

            skip_vision = (config.get("vision_config") or {}).get("skip_vision", False)

            def _pred(p: str, m: nn.Module) -> Any:
                if p in sym_layers:
                    return False
                per_mod = _quantization_for_module_path(mlx_quant, p, model)
                if (
                    skip_multimodal_module(p)
                    and skip_vision
                    and not _has_quantized_weights(p, weights)
                ):
                    return False
                mod_q = (
                    per_mod
                    if per_mod is not None
                    else _quantization_for_path(mlx_quant, p)
                )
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

            def _lm_pred(p: str, m: nn.Module) -> bool:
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
    strict_items = _filter_strict_weights(model, weights)
    model.load_weights(strict_items, strict=True)
    mx.eval(model.parameters())
    fused_norms = install_sym_runtime(model)
    model.model_path = model_path
    model.eval()
    logger.info(
        "Loaded %s checkpoint (%s, %d sym modules, %d fused norms, hybrid=%s, hadamard=%s)",
        SYM_QUANT_METHOD,
        quant_config.get("preset", "custom"),
        installed,
        fused_norms,
        mlx_quant is not None,
        quant_config.get("hadamard", True),
    )
    return model, processor


_SAFETENSORS_DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def _read_safetensors_headers(
    model_path: Path,
) -> tuple[list[Path], dict[str, tuple[Path, str, list[int]]]]:
    """Read shard headers only; returns ``(shards, {key: (shard, dtype, shape)})``."""
    index_file = model_path / "model.safetensors.index.json"
    if index_file.exists():
        weight_map = json.loads(index_file.read_text()).get("weight_map", {})
        shards = [
            model_path / s for s in sorted(set(weight_map.values())) if (model_path / s).exists()
        ]
    else:
        shards = sorted(model_path.glob("*.safetensors"))
    tensors: dict[str, tuple[Path, str, list[int]]] = {}
    for shard in shards:
        with open(shard, "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(header_len))
        header.pop("__metadata__", None)
        for key, meta in header.items():
            tensors[key] = (shard, str(meta["dtype"]), [int(d) for d in meta["shape"]])
    return shards, tensors


def _infer_layers_from_keys(keys: Any, config: dict[str, Any]) -> int:
    tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    declared = int(config.get("num_hidden_layers") or tc.get("num_hidden_layers") or 0)
    if declared > 0:
        return declared
    max_idx = -1
    for key in keys:
        if ".layers." in key:
            tail = key.split(".layers.", 1)[1].split(".", 1)[0]
            if tail.isdigit():
                max_idx = max(max_idx, int(tail))
    return max_idx + 1


def _plan_streaming_tensors(
    config: dict[str, Any],
    headers: dict[str, tuple[Path, str, list[int]]],
    *,
    preset: str,
    min_output_dims: int = 64,
    include_quantized: bool = False,
    quantize_experts: bool = False,
    preserve_mtp: bool = True,
) -> dict[str, dict[str, Any]]:
    """Classify safetensors module prefixes into SymBlockLinear / SymSwitchLinear plans."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    dense_bits, mlp_bits = PRESETS[preset]
    dense_only = preset in _DENSE_ONLY_PRESETS
    do_experts = (quantize_experts or preset in _MOE_EXPERT_PRESETS) and not dense_only
    total_layers = _infer_layers_from_keys(headers.keys(), config)
    mlx_quant = config.get("quantization") if isinstance(config.get("quantization"), dict) else None
    default_bits = int(mlx_quant.get("bits", 4)) if mlx_quant else 0
    default_gs = int(mlx_quant.get("group_size", 64)) if mlx_quant else 0
    default_mode = str(mlx_quant.get("mode", "affine")) if mlx_quant else "affine"

    plans: dict[str, dict[str, Any]] = {}
    for key, (_shard, dt_name, shape) in headers.items():
        if not key.endswith(".weight"):
            continue
        if not preserve_mtp and _is_mtp_key(key):
            continue
        mod_path = key[: -len(".weight")]
        if "embed" in mod_path or mod_path.endswith("lm_head") or "norm" in mod_path:
            continue
        scales_key = f"{mod_path}.scales"
        is_mlx_q = scales_key in headers and dt_name == "U32"
        if is_mlx_q:
            if not (include_quantized or dense_only):
                continue
            mod_q = (
                mlx_quant.get(mod_path)
                if mlx_quant and isinstance(mlx_quant.get(mod_path), dict)
                else None
            )
            src_bits = int(mod_q.get("bits", default_bits)) if mod_q else default_bits
            src_gs = int(mod_q.get("group_size", default_gs)) if mod_q else default_gs
            src_mode = str(mod_q.get("mode", default_mode)) if mod_q else default_mode
            _, s_dt, s_shape = headers[scales_key]
            if len(shape) == 2:
                if dense_only and (
                    src_bits != 8 or any(m in mod_path for m in _DENSE_SKIP_MARKERS)
                ):
                    continue
                out_dims, in_dims = shape[0], s_shape[1] * src_gs
                is_switch, num_experts = False, 0
            elif len(shape) == 3 and do_experts:
                num_experts, out_dims, in_dims = shape[0], shape[1], s_shape[2] * src_gs
                is_switch = True
            else:
                continue
            out_dtype = "float16" if s_dt == "F16" else "bfloat16"
        else:
            if dense_only or dt_name not in ("F16", "BF16", "F32"):
                continue
            src_bits, src_gs, src_mode = 0, 0, ""
            if len(shape) == 2:
                out_dims, in_dims = shape[0], shape[1]
                is_switch, num_experts = False, 0
            elif len(shape) == 3 and do_experts and (
                "switch_mlp" in mod_path or "experts" in mod_path
            ):
                num_experts, out_dims, in_dims = shape[0], shape[1], shape[2]
                is_switch = True
            else:
                continue
            out_dtype = "float16" if dt_name == "F16" else "bfloat16"

        if in_dims <= 0 or in_dims % SYM_GROUP_SIZE != 0 or out_dims < min_output_dims:
            continue
        bits = (
            dense_bits
            if dense_only
            else (
                mlp_bits
                if (is_switch or _is_mlp_body_path(mod_path, total_layers))
                else dense_bits
            )
        )
        plans[mod_path] = {
            "bits": bits,
            "in_dims": in_dims,
            "out_dims": out_dims,
            "num_experts": num_experts,
            "is_switch": is_switch,
            "is_mlx_q": is_mlx_q,
            "src_bits": src_bits,
            "src_gs": src_gs,
            "src_mode": src_mode,
            "bias": f"{mod_path}.bias" in headers,
            "dtype": out_dtype,
        }
    return plans


def _load_streaming_plan(
    src_path: Path,
    *,
    preset: str,
    include_quantized: bool,
    quantize_experts: bool,
    preserve_mtp: bool,
) -> tuple[
    dict[str, Any],
    list[Path],
    dict[str, tuple[Path, str, list[int]]],
    dict[str, dict[str, Any]],
]:
    config = json.loads((src_path / "config.json").read_text())
    shards, headers = _read_safetensors_headers(src_path)
    if not headers:
        raise ValueError(f"No safetensors weights found in {src_path}")
    plans = _plan_streaming_tensors(
        config,
        headers,
        preset=preset,
        include_quantized=include_quantized,
        quantize_experts=quantize_experts,
        preserve_mtp=preserve_mtp,
    )
    return config, shards, headers, plans


class _ShardedSafetensorsWriter:
    def __init__(self, out_path: Path, max_shard_bytes: int) -> None:
        self.out_path = out_path
        self.max_shard_bytes = max_shard_bytes
        self.out_shards: list[str] = []
        self._cur_shard: dict[str, mx.array] = {}
        self._cur_bytes = 0
        self.weight_map: dict[str, str] = {}
        self.total_size = 0
        self._cleaned_existing = False

    def flush(self, force_single: bool = False) -> None:
        if not self._cur_shard:
            return
        if not self._cleaned_existing:
            _clean_output_weight_files(self.out_path)
            self._cleaned_existing = True
        idx = len(self.out_shards) + 1
        fname = (
            "model.safetensors"
            if (force_single and idx == 1)
            else f"model-{idx:05d}.tmp.safetensors"
        )
        mx.eval(*self._cur_shard.values())
        mx.save_safetensors(str(self.out_path / fname), self._cur_shard)
        self.out_shards.append(fname)
        for k, arr in self._cur_shard.items():
            self.weight_map[k] = fname
            self.total_size += arr.nbytes
        self._cur_shard = {}
        self._cur_bytes = 0
        mx.clear_cache()

    def emit(self, key: str, arr: mx.array) -> None:
        if self._cur_bytes > 0 and self._cur_bytes + arr.nbytes > self.max_shard_bytes:
            self.flush(force_single=False)
        self._cur_shard[key] = arr
        self._cur_bytes += arr.nbytes

    def finalize(self) -> None:
        self.flush(force_single=(len(self.out_shards) == 0))
        if len(self.out_shards) == 1 and self.out_shards[0] != "model.safetensors":
            tmp_name = self.out_shards[0]
            (self.out_path / tmp_name).rename(self.out_path / "model.safetensors")
            self.out_shards[0] = "model.safetensors"
            for k in self.weight_map:
                self.weight_map[k] = "model.safetensors"
            return
        if len(self.out_shards) > 1:
            final_map: dict[str, str] = {}
            rename_map: dict[str, str] = {}
            for idx, tmp_name in enumerate(self.out_shards, start=1):
                final_name = (
                    f"model-{idx:05d}-of-{len(self.out_shards):05d}.safetensors"
                )
                (self.out_path / tmp_name).rename(self.out_path / final_name)
                rename_map[tmp_name] = final_name
            for k, tmp_name in self.weight_map.items():
                final_map[k] = rename_map[tmp_name]
            self.weight_map = final_map
            (self.out_path / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": self.total_size},
                        "weight_map": final_map,
                    },
                    indent=2,
                )
                + "\n"
            )


def estimate_sym_block_int(
    model_path: str | Path,
    preset: str = "w6s",
    *,
    quantize_experts: bool = False,
    include_quantized: bool = False,
    hessian_refine: bool = False,
    preserve_mtp: bool = True,
    streaming: bool = True,
    target_bpw: float | None = None,
) -> dict[str, Any]:
    """Estimate output size and effective BPW from safetensors headers without loading weights."""
    auto_bpw: float | None
    if target_bpw is not None:
        parsed_bpw = float(target_bpw)
        if not math.isfinite(parsed_bpw) or parsed_bpw <= 0:
            raise ValueError(
                f"target_bpw must be a finite number greater than 0, got {target_bpw!r}"
            )
        auto_bpw = parsed_bpw
    else:
        auto_bpw = _AUTO_BUDGET_BPW.get(preset)
    src_path = Path(model_path).expanduser().resolve()
    config, shards, headers, plans = _load_streaming_plan(
        src_path,
        preset=preset,
        include_quantized=include_quantized,
        quantize_experts=quantize_experts,
        preserve_mtp=preserve_mtp,
    )
    mlx_quant = (
        config.get("quantization")
        if isinstance(config.get("quantization"), dict)
        else None
    )
    default_gs = int(mlx_quant.get("group_size", 64)) if mlx_quant else 64
    source_bytes = sum(s.stat().st_size for s in shards)
    est_bytes = 0
    total_params = 0
    total_tensors = 0
    converted_prefixes = set(plans.keys())

    for key, (_shard, dt_name, shape) in headers.items():
        if not preserve_mtp and _is_mtp_key(key):
            continue
        total_tensors += 1
        if key.endswith(".scales") or key.endswith(".biases"):
            pfx = key.rsplit(".", 1)[0]
            if pfx in converted_prefixes:
                continue
        if key.endswith(".weight"):
            pfx = key[: -len(".weight")]
            spec = plans.get(pfx)
            if spec is not None:
                mult = max(1, int(spec["num_experts"])) if spec["is_switch"] else 1
                elems = mult * int(spec["out_dims"]) * int(spec["in_dims"])
                if auto_bpw is not None:
                    est_bytes += int(round((elems * auto_bpw) / 8.0))
                else:
                    packed_bytes = (
                        mult
                        * int(spec["out_dims"])
                        * _sym_pack_words(int(spec["in_dims"]), int(spec["bits"]))
                        * 4
                    )
                    scale_bytes = (
                        mult
                        * int(spec["out_dims"])
                        * (int(spec["in_dims"]) // SYM_GROUP_SIZE)
                        * 2
                    )
                    est_bytes += packed_bytes + scale_bytes
                total_params += elems
                continue
        elem_size = _SAFETENSORS_DTYPE_BYTES.get(dt_name, 2)
        n = 1
        for d in shape:
            n *= d
        est_bytes += n * elem_size
        if not key.endswith(".scales") and not key.endswith(".biases"):
            if key.endswith(".weight") and dt_name == "U32":
                pfx = key[: -len(".weight")]
                scales_entry = headers.get(f"{pfx}.scales")
                if scales_entry is not None and shape and scales_entry[2]:
                    mod_q = (
                        mlx_quant.get(pfx)
                        if mlx_quant and isinstance(mlx_quant.get(pfx), dict)
                        else None
                    )
                    src_gs = (
                        int(mod_q.get("group_size", default_gs))
                        if mod_q
                        else default_gs
                    )
                    if src_gs > 0:
                        logical_n = 1
                        for d in shape[:-1]:
                            logical_n *= d
                        logical_n *= scales_entry[2][-1] * src_gs
                        total_params += logical_n
                        continue
            total_params += n

    effective_bpw = round((est_bytes * 8.0) / max(1, total_params), 2)
    if hessian_refine:
        # Hessian refinement falls back to full-model loading plus rotated Gram buffers.
        memory_streaming = int(source_bytes * 1.35) + 512 * 1024 * 1024
        memory_mode = "full_model"
    elif auto_bpw is not None or not streaming:
        memory_streaming = max(256 * 1024 * 1024, source_bytes)
        memory_mode = "full_model"
    else:
        memory_streaming = max(256 * 1024 * 1024, int(est_bytes * 0.15))
        memory_mode = "streaming"
    return {
        "preset": preset,
        "effective_bpw": effective_bpw,
        "estimated_size_bytes": est_bytes,
        "source_size_bytes": source_bytes,
        "converted_tensors": len(plans),
        "total_tensors": total_tensors,
        "memory_streaming": memory_streaming,
        "memory_mode": memory_mode,
    }


_GRAM_HOOK_SUBCLASSES: dict[type, type] = {}


class _SymGramHook:
    """Linear subclass mixin accumulating rotated input Gram matrices X_rot^T X_rot."""

    def __call__(self, x: mx.array) -> mx.array:
        p = self._sym_gram_path
        k_dim = self._sym_gram_k
        hadamard = self._sym_gram_hadamard
        grams = self._sym_gram_store
        counts = self._sym_gram_counts
        x2 = mx.stop_gradient(x.reshape(-1, k_dim)).astype(mx.float32)
        if hadamard:
            x2 = mx.hadamard_transform(
                x2.reshape(-1, k_dim // SYM_GROUP_SIZE, SYM_GROUP_SIZE)
            ).reshape(-1, k_dim)
        g = x2.T @ x2
        mx.eval(g)
        if p not in grams:
            grams[p] = g
            counts[p] = int(x2.shape[0])
        else:
            grams[p] = grams[p] + g
            counts[p] += int(x2.shape[0])
            mx.eval(grams[p])
        return super().__call__(x)


def _load_sym_calibration_texts(num_samples: int) -> list[str]:
    calib_file = Path(__file__).parent / "oqe_calibration_data.json"
    texts: list[str] = []
    if calib_file.is_file():
        raw = json.loads(calib_file.read_text())
        if isinstance(raw, dict):
            cats = [k for k, v in raw.items() if isinstance(v, list) and v]
            per_cat = max(1, (num_samples + max(1, len(cats)) - 1) // max(1, len(cats)))
            for i in range(per_cat):
                for c in cats:
                    if i < len(raw[c]):
                        item = raw[c][i]
                        texts.append(
                            str(item.get("text", item))
                            if isinstance(item, dict)
                            else str(item)
                        )
        elif isinstance(raw, list):
            texts = [
                str(item.get("text", item)) if isinstance(item, dict) else str(item)
                for item in raw
            ]
    if not texts:
        texts = [
            "The quick brown fox jumps over the lazy dog. " * 16,
            "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n" * 8,
        ]
    return texts[: max(1, num_samples)]


def collect_sym_layer_hessians(
    model: nn.Module,
    tokenizer: Any,
    *,
    hadamard: bool = True,
    num_samples: int = 48,
    seq_length: int = 256,
    progress_cb: Callable[..., None] | None = None,
) -> dict[str, mx.array]:
    """Collect per-module full rotated Gram matrices ``[1, K, K]`` via calibration forwards."""
    from . import oq

    texts = _load_sym_calibration_texts(num_samples)
    grams: dict[str, mx.array] = {}
    counts: dict[str, int] = {}
    hooked: list[nn.Module] = []

    for path, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if "embed" in path or path.endswith("lm_head") or "vision" in path:
            continue
        in_dims = int(mod.weight.shape[1])
        if in_dims % SYM_GROUP_SIZE != 0:
            continue
        base = type(mod)
        hcls = _GRAM_HOOK_SUBCLASSES.get(base)
        if hcls is None:
            hcls = type(f"SymGram{base.__name__}", (_SymGramHook, base), {})
            _GRAM_HOOK_SUBCLASSES[base] = hcls
        object.__setattr__(mod, "_sym_gram_orig_cls", base)
        object.__setattr__(mod, "_sym_gram_path", path)
        object.__setattr__(mod, "_sym_gram_k", in_dims)
        object.__setattr__(mod, "_sym_gram_hadamard", bool(hadamard))
        object.__setattr__(mod, "_sym_gram_store", grams)
        object.__setattr__(mod, "_sym_gram_counts", counts)
        mod.__class__ = hcls
        hooked.append(mod)

    runner = getattr(model, "language_model", model)
    try:
        for idx, text in enumerate(texts):
            if progress_cb is not None:
                progress_cb(
                    "calibrating",
                    10.0 + 30.0 * (idx / len(texts)),
                    f"Calibration sample {idx + 1}/{len(texts)}",
                )
            ids = tokenizer.encode(text)[:seq_length]
            if len(ids) < 16:
                continue
            out = runner(mx.array([ids], dtype=mx.int32))
            mx.eval(getattr(out, "logits", out))
    finally:
        for mod in hooked:
            mod.__class__ = mod._sym_gram_orig_cls

    hessians: dict[str, mx.array] = {}
    for path, gram in grams.items():
        hessians[path] = oq._shrunk_gram(gram / float(max(1, counts[path])))
    mx.clear_cache()
    return hessians


def _unpack_sym_codes(packed: mx.array, bits: int) -> mx.array:
    if bits not in (4, 6, 8):
        raise ValueError(
            f"_unpack_sym_codes: unsupported bits={bits}; expected one of (4, 6, 8)"
        )
    lead = packed.shape[:-1]
    if bits == 8:
        k = int(packed.shape[-1]) * 4
        return packed.view(mx.int8).reshape(*lead, k).astype(mx.int32)
    if bits == 4:
        k = int(packed.shape[-1]) * 8
        b = (
            packed.reshape(*lead, k // 16, 2)
            .view(mx.uint8)
            .reshape(*lead, k // 16, 2, 4)
        )
        u0 = (b[..., 0, :] & 0xF).astype(mx.int32) - 8
        u1 = ((b[..., 0, :] >> 4) & 0xF).astype(mx.int32) - 8
        u2 = (b[..., 1, :] & 0xF).astype(mx.int32) - 8
        u3 = ((b[..., 1, :] >> 4) & 0xF).astype(mx.int32) - 8
        return mx.stack([u0, u1, u2, u3], axis=-2).reshape(*lead, k)
    k = (int(packed.shape[-1]) // 3) * 16
    b = packed.reshape(*lead, k // 16, 3).view(mx.uint8).reshape(*lead, k // 16, 3, 4)
    b0, b1, b2 = b[..., 0, :], b[..., 1, :], b[..., 2, :]
    u0 = ((b0 & 0xF) | ((b2 & 0x3) << 4)).astype(mx.int32) - 32
    u1 = (((b0 >> 4) & 0xF) | (((b2 >> 2) & 0x3) << 4)).astype(mx.int32) - 32
    u2 = ((b1 & 0xF) | (((b2 >> 4) & 0x3) << 4)).astype(mx.int32) - 32
    u3 = (((b1 >> 4) & 0xF) | (((b2 >> 6) & 0x3) << 4)).astype(mx.int32) - 32
    return mx.stack([u0, u1, u2, u3], axis=-2).reshape(*lead, k)


def _load_sym_calibration_batches(
    tokenizer: Any,
    *,
    num_samples: int = 160,
    seq_length: int = 512,
    batch_size: int = 8,
) -> list[mx.array]:
    """Build fixed-shape multi-domain calibration batches (including European text)."""
    calib_dir = Path(__file__).parent
    texts = _load_sym_calibration_texts(num_samples)
    refine_file = calib_dir / "oqe_refine_calibration_data.json"
    if refine_file.is_file():
        refine_raw = json.loads(refine_file.read_text())
        if isinstance(refine_raw, dict):
            n_eu = min(24, max(3, num_samples // 6))
            eu_langs = [
                k for k in ("de", "fr", "es") if isinstance(refine_raw.get(k), list)
            ]
            eu_texts: list[str] = []
            for i in range(16):
                for lang in eu_langs:
                    pool = refine_raw[lang]
                    if i < len(pool) and len(eu_texts) < n_eu:
                        item = pool[i]
                        eu_texts.append(
                            str(item.get("text", item))
                            if isinstance(item, dict)
                            else str(item)
                        )
            if eu_texts:
                texts = texts[: max(1, num_samples - len(eu_texts))] + eu_texts

    chunks: list[list[int]] = []
    buf: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) >= seq_length:
            chunks.append(ids[:seq_length])
        else:
            buf.extend(ids)
            while len(buf) >= seq_length:
                chunks.append(buf[:seq_length])
                buf = buf[seq_length:]
        if len(chunks) >= num_samples:
            break
    if not chunks and buf:
        chunks.append(buf)
    if not chunks:
        return []

    eff_bs = min(max(1, int(batch_size)), len(chunks))
    full_count = (len(chunks) // eff_bs) * eff_bs
    batches: list[mx.array] = []
    for i in range(0, full_count, eff_bs):
        batches.append(mx.array(chunks[i : i + eff_bs], dtype=mx.int32))
    return batches


def _solve_bit_knapsack(
    sens: dict[str, tuple[dict[int, float], int]],
    target_bpw: float,
    *,
    tiers: tuple[int, ...] = (4, 6, 8),
) -> dict[str, int]:
    """Greedy marginal sensitivity-per-byte knapsack over sorted bit tiers."""
    ordered = tuple(sorted(tiers, key=_sym_eff_bits))
    eff_hb = {b: int(round(_sym_eff_bits(b) * 2)) for b in ordered}
    tiers_by_hb: dict[int, list[int]] = {}
    for b in ordered:
        tiers_by_hb.setdefault(eff_hb[b], []).append(b)
    base_b = ordered[0]
    base_hb = eff_hb[base_b]
    base_eff = _sym_eff_bits(base_b)
    total_elems = sum(elems for _, elems in sens.values())
    plan: dict[str, int] = {}
    for p, (errs, _elems) in sens.items():
        best_b = base_b
        best_err = errs.get(base_b, float("inf"))
        for cand_b in tiers_by_hb[base_hb]:
            if cand_b in errs and errs[cand_b] < best_err:
                best_err = errs[cand_b]
                best_b = cand_b
        plan[p] = best_b
    # Base tier uses eff_bits + 0.125 bpw (weight bits + 16-bit scale per 128 elements).
    extra_bpw = max(0.0, float(target_bpw) - (base_eff + 0.125))
    extra_half_bits_budget = int(extra_bpw * total_elems * 2.0)
    used_hb = 0
    while True:
        best_p: str | None = None
        best_next_b = base_b
        best_ratio = 0.0
        best_cost_hb = 0
        for p, (errs, elems) in sens.items():
            cur_b = plan[p]
            cur_hb = eff_hb[cur_b]
            if cur_b not in errs:
                continue
            cur_err = errs[cur_b]
            for nxt_hb, hb_tiers in tiers_by_hb.items():
                if nxt_hb <= cur_hb:
                    continue
                cost_hb = (nxt_hb - cur_hb) * elems
                if used_hb + cost_hb > extra_half_bits_budget:
                    continue
                best_hb_b: int | None = None
                cand_err = float("inf")
                for nxt_b in hb_tiers:
                    if nxt_b in errs and errs[nxt_b] < cand_err:
                        cand_err = errs[nxt_b]
                        best_hb_b = nxt_b
                if best_hb_b is None:
                    continue
                gain = max(0.0, cur_err - cand_err)
                ratio = gain / max(1, cost_hb)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_p = p
                    best_next_b = best_hb_b
                    best_cost_hb = cost_hb
        if best_p is None:
            break
        plan[best_p] = best_next_b
        used_hb += best_cost_hb
    return plan


_SYM_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _resolve_sym_layer_weight(
    path: str,
    is_routed: bool,
    layer_scores: dict[int | str, float] | None,
    routed_scores: dict[int | str, float] | None,
) -> float:
    scores = (
        routed_scores if (is_routed and routed_scores is not None) else layer_scores
    )
    if scores is None:
        return 1.0
    match = _SYM_LAYER_INDEX_RE.search(path)
    if match is None:
        return 1.0
    layer_idx = int(match.group(1))
    raw = scores.get(layer_idx, scores.get(str(layer_idx), 0.0))
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite sensitivity score for layer {layer_idx}: {raw!r}")
    return max(0.0, val)


def plan_sym_bits_by_sensitivity(
    model: nn.Module,
    hessians: dict[str, mx.array],
    target_bpw: float,
    *,
    hadamard: bool = True,
    layer_scores: dict[int | str, float] | None = None,
    routed_scores: dict[int | str, float] | None = None,
) -> dict[str, int]:
    """Greedy Hessian-sensitivity knapsack allocating W4S/W6S/W8S to match ``target_bpw``.

    By default (``layer_scores=None`` and ``routed_scores=None``) uses pure YAQA
    Hessian rate-distortion planning. When output-change ``layer_scores`` (and
    optional ``routed_scores`` for MoE switch/expert projections) are supplied,
    each layer's per-bit quantization error is weighted by its output-change
    sensitivity score so higher-sensitivity layers win bit upgrades first.
    """
    sens: dict[str, tuple[dict[int, float], int]] = {}
    for path, mod in model.named_modules():
        if path not in hessians:
            continue
        need_hadamard = hadamard
        is_routed = False
        if isinstance(mod, nn.Linear):
            w = mod.weight
            dt = w.dtype if w.dtype in (mx.float16, mx.bfloat16) else mx.bfloat16
        elif isinstance(mod, SymSwitchLinear):
            if mod.bits not in (4, 6, 8):
                continue
            is_routed = True
            dt = (
                mod.scales.dtype
                if mod.scales.dtype in (mx.float16, mx.bfloat16)
                else mx.bfloat16
            )
            if mod.weight.dtype == mx.uint32:
                q = _unpack_sym_codes(mod.weight, mod.bits).astype(mx.float32)
                w = q * mx.repeat(
                    mod.scales.astype(mx.float32), SYM_GROUP_SIZE, axis=-1
                )
                need_hadamard = bool(hadamard) != bool(mod.hadamard)
            else:
                w = mod.weight
        elif _is_switch_linear_module(mod):
            is_routed = True
            if hasattr(mod, "scales") and hasattr(mod, "group_size"):
                w = mx.dequantize(
                    mod.weight,
                    mod.scales,
                    (
                        mod.get("biases")
                        if hasattr(mod, "get")
                        else getattr(mod, "biases", None)
                    ),
                    group_size=mod.group_size,
                    bits=mod.bits,
                    mode=getattr(mod, "mode", "affine"),
                )
                dt = (
                    mod.scales.dtype
                    if mod.scales.dtype in (mx.float16, mx.bfloat16)
                    else mx.bfloat16
                )
            elif hasattr(mod, "weight") and mod.weight.ndim == 3:
                w = mod.weight
                dt = w.dtype if w.dtype in (mx.float16, mx.bfloat16) else mx.bfloat16
            else:
                continue
        else:
            continue

        if not is_routed and (".switch_mlp." in path or ".experts." in path):
            is_routed = True

        if w.ndim == 3:
            n_exp, n_out, k_in = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
            rows = n_exp * n_out
        elif w.ndim == 2:
            n_exp = 1
            n_out, k_in = int(w.shape[0]), int(w.shape[1])
            rows = n_out
        else:
            continue
        if rows <= 0 or k_in <= 0 or k_in % SYM_GROUP_SIZE != 0:
            continue
        n_grp = k_in // SYM_GROUP_SIZE
        wf = w.astype(mx.float32).reshape(rows, n_grp, SYM_GROUP_SIZE)
        if need_hadamard:
            wf = mx.hadamard_transform(wf)
        h_mat = hessians[path]
        if h_mat.ndim == 2 or (h_mat.ndim == 3 and h_mat.shape[0] == 1):
            h_diag = (
                mx.maximum(mx.diagonal(h_mat[0] if h_mat.ndim == 3 else h_mat), 1e-12)
                .astype(mx.float32)
                .reshape(1, n_grp, SYM_GROUP_SIZE)
            )
        elif w.ndim == 3 and h_mat.ndim == 3 and h_mat.shape == (n_exp, k_in, k_in):
            h_diag = mx.maximum(
                mx.diagonal(h_mat.astype(mx.float32), axis1=-2, axis2=-1), 1e-12
            ).reshape(n_exp, 1, n_grp, SYM_GROUP_SIZE)
            h_diag = mx.broadcast_to(
                h_diag, (n_exp, n_out, n_grp, SYM_GROUP_SIZE)
            ).reshape(rows, n_grp, SYM_GROUP_SIZE)
        else:
            h_diag = mx.maximum(
                mx.diagonal(h_mat.astype(mx.float32), axis1=-2, axis2=-1), 1e-12
            )[None]
        sig = max(float(mx.sum((wf * wf) * h_diag).item()), 1e-12)
        amax = mx.max(mx.abs(wf), axis=-1)
        rms = mx.sqrt(mx.mean(wf * wf, axis=-1))
        layer_weight = _resolve_sym_layer_weight(
            path, is_routed, layer_scores, routed_scores
        )
        errs: dict[int, float] = {}
        for b in (4, 6, 8):
            qmin = float(-(1 << (b - 1)))
            qmax = float((1 << (b - 1)) - 1)
            if b == 4:
                s = (rms * 0.35).astype(dt).astype(mx.float32)
            elif b == 6:
                s = (rms * 0.10).astype(dt).astype(mx.float32)
            else:
                s = mx.where(amax > 0, amax / qmax, 0.0).astype(dt).astype(mx.float32)
            inv = mx.where(s > 0, 1.0 / mx.maximum(s, 1e-30), 0.0)
            q = mx.clip(mx.round(wf * inv[..., None]), qmin, qmax)
            err_item = mx.sum(((wf - q * s[..., None]) ** 2) * h_diag).item()
            assert isinstance(err_item, (int, float))
            errs[b] = layer_weight * float(err_item) / sig
        sens[path] = (errs, rows * k_in)
    return _solve_bit_knapsack(sens, target_bpw)


def plan_sym_bits_by_yaqa_fisher(
    model: nn.Module,
    probe_batches: list[mx.array],
    target_bpw: float,
    *,
    hadamard: bool = True,
    min_output_dims: int = 64,
    tiers: tuple[int, ...] = (4, 6, 8),
    scale_dtype: mx.Dtype | None = None,
) -> dict[str, int]:
    """Allocate bit tiers by 1-backward-pass diagonal KL-Fisher rate-distortion knapsack."""
    targets: list[tuple[str, nn.Linear, int, int]] = []
    for path, mod in model.named_modules():
        if not path or not isinstance(mod, nn.Linear):
            continue
        if "embed" in path or path.endswith("lm_head") or "vision" in path:
            continue
        out_d, in_d = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        if in_d % SYM_GROUP_SIZE != 0 or out_d < min_output_dims:
            continue
        targets.append((path, mod, out_d, in_d))
    if not targets or not probe_batches:
        return {}

    target_paths = {p for p, _, _, _ in targets}
    fisher_acc: dict[str, mx.array] = {}
    runner = getattr(model, "language_model", model)
    mx.random.seed(42)

    for x_b in probe_batches:
        t_res = runner(x_b)
        t_logits = mx.stop_gradient(getattr(t_res, "logits", t_res).astype(mx.float32))
        y_sample = mx.stop_gradient(mx.random.categorical(t_logits))
        mx.eval(y_sample)

        def _ce_loss(m: nn.Module) -> mx.array:
            res = (getattr(m, "language_model", m))(x_b)
            logits = getattr(res, "logits", res).astype(mx.float32)
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            nll = -mx.take_along_axis(logp, y_sample[..., None], axis=-1)[..., 0]
            return mx.mean(nll)

        _, grads = nn.value_and_grad(model, _ce_loss)(model)
        for k, g in tree_flatten(grads):
            if k.endswith(".weight"):
                p = k[: -len(".weight")]
                if p in target_paths:
                    g2 = g.astype(mx.float32) ** 2
                    fisher_acc[p] = g2 if p not in fisher_acc else (fisher_acc[p] + g2)
        if fisher_acc:
            mx.eval(*fisher_acc.values())
        mx.clear_cache()

    n_b = float(max(1, len(probe_batches)))
    sens: dict[str, tuple[dict[int, float], int]] = {}
    for path, lin, out_d, in_d in targets:
        if path not in fisher_acc:
            continue
        f_mat = fisher_acc[path] / n_b
        dt = lin.weight.dtype if lin.weight.dtype in (mx.float16, mx.bfloat16) else mx.bfloat16
        w_f = lin.weight.astype(mx.float32)
        errs: dict[int, float] = {}
        for b in tiers:
            pw, sc = pack_sym_weights(
                lin.weight.astype(dt),
                b,
                hadamard=hadamard,
                mse_clip=True,
                scale_dtype=scale_dtype,
            )
            wq_rot = fast.sym_dequant(pw, sc, b).astype(mx.float32)
            if hadamard:
                wq = mx.hadamard_transform(
                    wq_rot.reshape(out_d, in_d // SYM_GROUP_SIZE, SYM_GROUP_SIZE)
                ).reshape(out_d, in_d)
            else:
                wq = wq_rot
            errs[b] = float(mx.sum(f_mat * ((w_f - wq) ** 2)).item())
        sens[path] = (errs, out_d * in_d)
    mx.clear_cache()
    return _solve_bit_knapsack(sens, target_bpw, tiers=tiers)


def _locate_decoder_layers(model: nn.Module) -> list[nn.Module] | None:
    owner = getattr(model, "language_model", None) or model
    layers = getattr(owner, "layers", None)
    if isinstance(layers, (list, tuple)) and layers:
        return list(layers)
    inner = getattr(owner, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if isinstance(layers, (list, tuple)) and layers:
        return list(layers)
    return None


_CAP_IN_SUBCLASSES: dict[type, type] = {}


class _SymCaptureInputHook:
    def __call__(self, x: mx.array) -> mx.array:
        self._sym_cap_buf[self._sym_cap_key] = mx.stop_gradient(x)
        return super().__call__(x)


def _capture_layer_linear_inputs(
    layer: nn.Module,
    subpaths: list[str],
    h_in: mx.array,
    extra_args: tuple[Any, ...],
    extra_kwargs: dict[str, Any],
) -> tuple[mx.array, dict[str, mx.array]]:
    buf: dict[str, mx.array] = {}
    hooked: list[tuple[nn.Module, type]] = []
    mods = dict(layer.named_modules())
    for sp in subpaths:
        mod = mods.get(sp)
        if mod is None:
            continue
        base = type(mod)
        hcls = _CAP_IN_SUBCLASSES.get(base)
        if hcls is None:
            hcls = type(f"SymCap{base.__name__}", (_SymCaptureInputHook, base), {})
            _CAP_IN_SUBCLASSES[base] = hcls
        object.__setattr__(mod, "_sym_cap_buf", buf)
        object.__setattr__(mod, "_sym_cap_key", sp)
        mod.__class__ = hcls
        hooked.append((mod, base))
    try:
        out = layer(h_in, *extra_args, **extra_kwargs)
    finally:
        for mod, base in hooked:
            mod.__class__ = base
    return out, buf


def _gptaq_stage_index(subpath: str) -> int:
    is_attn_like = any(
        m in subpath for m in ("self_attn", "attn", "conv", "linear_attn")
    )
    is_mlp = not is_attn_like and any(
        m in subpath
        for m in ("feed_forward", "mlp", "w1", "w2", "w3", "gate_proj", "up_proj", "down_proj")
    )
    if not is_mlp:
        return 1 if subpath.endswith((".o_proj", ".out_proj")) else 0
    return 3 if subpath.endswith((".w2", ".down_proj")) else 2


def _eval_w4_rot_mse(w_mat: mx.array, x_rms: mx.array, *, hadamard: bool) -> float:
    N, K = int(w_mat.shape[0]), int(w_mat.shape[1])
    G = K // SYM_GROUP_SIZE
    wf = w_mat.astype(mx.float32).reshape(N, G, SYM_GROUP_SIZE)
    if hadamard:
        wf = mx.hadamard_transform(wf)
    blk_var = mx.mean((x_rms * x_rms).reshape(G, SYM_GROUP_SIZE), axis=-1)
    rms = mx.sqrt(mx.mean(wf * wf, axis=-1))
    best = mx.full((N, G), float("inf"), dtype=mx.float32)
    for mult in (0.30, 0.36, 0.42, 0.48, 0.54):
        s = (rms * mult).astype(mx.bfloat16).astype(mx.float32)
        inv = mx.where(s > 0, 1.0 / mx.maximum(s, 1e-30), 0.0)
        q = mx.clip(mx.round(wf * inv[..., None]), -8.0, 7.0)
        err = mx.mean((wf - q * s[..., None]) ** 2, axis=-1)
        best = mx.minimum(best, err)
    return float(mx.sum(best * blk_var[None, :]).item())


def _apply_foldable_rmsnorm_scaling(
    layer: nn.Module,
    probe_inputs: list[mx.array],
    extra_args: tuple[Any, ...],
    extra_kwargs: dict[str, Any],
    bits_map: dict[str, int],
    *,
    hadamard: bool = True,
    max_bits: int = 4,
) -> int:
    """Fold exact equivalent diagonal scales ``S`` into RMSNorm -> 4-bit consumers."""
    mods = dict(layer.named_modules())
    norm_groups: list[tuple[Any, tuple[str, ...], tuple[str, ...]]] = [
        (
            getattr(layer, "operator_norm", None)
            or getattr(layer, "input_layernorm", None),
            ("self_attn.", "attn.", "conv.", "linear_attn."),
            (".o_proj", ".out_proj"),
        ),
        (
            getattr(layer, "ffn_norm", None)
            or getattr(layer, "post_attention_layernorm", None),
            ("feed_forward.", "mlp."),
            (".w2", ".down_proj"),
        ),
    ]
    eligible_groups: list[tuple[nn.RMSNorm, list[str], list[str]]] = []
    probe_paths: list[str] = []
    for norm, prefixes, excluded_suffixes in norm_groups:
        if not isinstance(norm, nn.RMSNorm):
            continue
        k_dim = int(norm.weight.shape[0])
        if k_dim % SYM_GROUP_SIZE != 0:
            continue
        prefix_roots = tuple(p[:-1] for p in prefixes)
        consumers: list[str] = []
        group_ok = True
        for sp, mod in mods.items():
            if not sp or not (sp.startswith(prefixes) or sp in prefix_roots):
                continue
            children = mod.children()
            direct_params = {
                k: v
                for k, v in mod.parameters().items()
                if k not in children and k not in ("A_log", "dt_bias")
            }
            if not tree_flatten(direct_params):
                continue
            if isinstance(mod, (nn.RMSNorm, nn.Conv1d)):
                # q/k norm, gated norm and GDN conv read projected tensors, not the
                # norm output; a k_dim-wide input would mean they read it directly.
                in_width = int(mod.weight.shape[-1])
                if isinstance(mod, nn.Conv1d):
                    in_width *= int(mod.groups)
                if in_width == k_dim:
                    group_ok = False
                    break
                continue
            if not isinstance(mod, nn.Linear):
                group_ok = False
                break
            if sp.endswith(excluded_suffixes):
                continue
            if int(mod.weight.shape[1]) != k_dim:
                group_ok = False
                break
            consumers.append(sp)
        if not group_ok or not consumers:
            continue
        q_consumers = [sp for sp in consumers if sp in bits_map]
        if not q_consumers or any(_sym_eff_bits(bits_map[sp]) > max_bits for sp in q_consumers):
            continue
        eligible_groups.append((norm, consumers, q_consumers))
        probe_paths.append(q_consumers[0])

    if not eligible_groups:
        return 0

    sq_sum: dict[str, mx.array] = {}
    cnts: dict[str, int] = {}
    for hb in probe_inputs[:4]:
        _, buf = _capture_layer_linear_inputs(
            layer, probe_paths, hb, extra_args, extra_kwargs
        )
        for sp, act in buf.items():
            k = int(act.shape[-1])
            a2 = act.reshape(-1, k).astype(mx.float32)
            ss = mx.sum(a2 * a2, axis=0)
            mx.eval(ss)
            sq_sum[sp] = ss if sp not in sq_sum else (sq_sum[sp] + ss)
            cnts[sp] = cnts.get(sp, 0) + int(a2.shape[0])

    folded = 0
    for norm, consumers, q_consumers in eligible_groups:
        rep = q_consumers[0]
        if rep not in sq_sum:
            continue
        k_dim = int(norm.weight.shape[0])
        x_rms = mx.sqrt(mx.maximum(sq_sum[rep] / max(1, cnts[rep]), 1e-12))
        w_rms = mx.sqrt(
            mx.maximum(
                sum(
                    mx.mean(mods[sp].weight.astype(mx.float32) ** 2, axis=0)
                    for sp in q_consumers
                )
                / len(q_consumers),
                1e-12,
            )
        )
        best_p = 0.0
        best_s: mx.array | None = None
        best_loss = float("inf")
        for p in (0.0, 0.125, 0.25, 0.375, 0.50, 0.625, 0.75):
            if p == 0.0:
                s = mx.ones((k_dim,), dtype=mx.float32)
            else:
                s_raw = (x_rms**p) / (w_rms ** (1.0 - p))
                s_geo = mx.exp(mx.mean(mx.log(mx.maximum(s_raw, 1e-8))))
                s = mx.clip(s_raw / mx.maximum(s_geo, 1e-8), 0.25, 4.0)
            loss = sum(
                _eval_w4_rot_mse(
                    mods[sp].weight.astype(mx.float32) * s[None, :],
                    x_rms / s,
                    hadamard=hadamard,
                )
                for sp in q_consumers
            )
            if loss < best_loss:
                best_loss = loss
                best_p = p
                best_s = s
        if best_p > 0.0 and best_s is not None:
            dt_n = norm.weight.dtype
            norm.weight = (norm.weight.astype(mx.float32) / best_s).astype(dt_n)
            mx.eval(norm.weight)
            for sp in consumers:
                lin = mods[sp]
                dt_w = lin.weight.dtype
                lin.weight = (lin.weight.astype(mx.float32) * best_s[None, :]).astype(dt_w)
                mx.eval(lin.weight)
            folded += 1
    return folded


def quantize_model_gptaq(
    model: nn.Module,
    batches: list[mx.array],
    preset: str = "w6s",
    *,
    hadamard: bool = True,
    mse_clip: bool = True,
    min_output_dims: int = 64,
    bit_plan: dict[str, int] | None = None,
    alpha_by_bits: dict[int, float] | None = None,
    shrink_by_bits: dict[int, float] | None = None,
    fold_norms_max_bits: int = 4,
    scale_dtype: mx.Dtype | None = None,
    a8_min_tokens: int = _DEFAULT_A8_MIN_TOKENS,
    progress_cb: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Quantize decoder linears via 4-stage direct-gradient GPTAQ + W4 foldable RMSNorm scaling."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    layers = _locate_decoder_layers(model)
    if layers is None or not batches:
        raise ValueError("quantize_model_gptaq requires a decoder model with layers and non-empty batches")

    a_map = alpha_by_bits or _DEFAULT_GPTAQ_ALPHA
    s_map = shrink_by_bits or _DEFAULT_GPTAQ_SHRINK
    dense_bits, mlp_bits = PRESETS[preset]
    total_layers = len(layers)

    h0_list: list[mx.array] = []
    layer_meta: list[tuple[tuple[Any, ...], dict[str, Any]] | None] = [None] * total_layers

    class _LayerProbe:
        def __call__(self, x: mx.array, *args: Any, **kwargs: Any) -> mx.array:
            idx = self._sym_probe_idx
            if idx == 0:
                h0_list.append(mx.stop_gradient(x))
            if layer_meta[idx] is None:
                layer_meta[idx] = (args, kwargs)
            return super().__call__(x, *args, **kwargs)

    probe_map: dict[type, type] = {}
    orig_cls: list[type] = []
    for i, lyr in enumerate(layers):
        base = type(lyr)
        orig_cls.append(base)
        pcls = probe_map.get(base)
        if pcls is None:
            pcls = type(f"SymProbe{base.__name__}", (_LayerProbe, base), {})
            probe_map[base] = pcls
        object.__setattr__(lyr, "_sym_probe_idx", i)
        lyr.__class__ = pcls

    runner = getattr(model, "language_model", model)
    try:
        for b_idx, batch in enumerate(batches):
            if progress_cb is not None:
                progress_cb(
                    "calibrating",
                    10.0 + 15.0 * (b_idx / len(batches)),
                    f"Capturing layer-0 states ({b_idx + 1}/{len(batches)})",
                )
            out = runner(batch)
            mx.eval(getattr(out, "logits", out))
    finally:
        for lyr, base in zip(layers, orig_cls):
            lyr.__class__ = base
    mx.eval(*h0_list)
    mx.clear_cache()

    layer_prefixes = [""] * total_layers
    id_to_idx = {id(lyr): i for i, lyr in enumerate(layers)}
    for path, mod in model.named_modules():
        if id(mod) in id_to_idx:
            layer_prefixes[id_to_idx[id(mod)]] = path

    H_bf16 = list(h0_list)
    H_q = list(h0_list)
    layer_specs: dict[str, dict[str, Any]] = {}
    folded_norms = 0

    def _rot_flat(x: mx.array, k_dim: int) -> mx.array:
        x2 = x.reshape(-1, k_dim).astype(mx.float32)
        if hadamard:
            x2 = mx.hadamard_transform(
                x2.reshape(-1, k_dim // SYM_GROUP_SIZE, SYM_GROUP_SIZE)
            ).reshape(-1, k_dim)
        return x2

    for l_idx, layer in enumerate(layers):
        if progress_cb is not None:
            progress_cb(
                "quantizing",
                25.0 + 65.0 * (l_idx / max(1, total_layers)),
                f"GPTAQ layer {l_idx + 1}/{total_layers}",
            )
        pfx = layer_prefixes[l_idx]
        meta = layer_meta[l_idx]
        ea, ek = meta if meta is not None else ((), {})
        targets: list[tuple[str, str, int, int, int]] = []
        bits_map: dict[str, int] = {}
        for sp, mod in layer.named_modules():
            if not sp or not isinstance(mod, nn.Linear):
                continue
            out_d, in_d = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            if in_d % SYM_GROUP_SIZE != 0 or out_d < min_output_dims:
                continue
            full_path = f"{pfx}.{sp}" if pfx else sp
            if "embed" in full_path or full_path.endswith("lm_head"):
                continue
            bits = (
                int(bit_plan[full_path])
                if bit_plan is not None and full_path in bit_plan
                else (
                    mlp_bits
                    if _is_mlp_body_path(full_path, total_layers)
                    else dense_bits
                )
            )
            targets.append((sp, full_path, out_d, in_d, bits))
            bits_map[sp] = bits

        if fold_norms_max_bits > 0 and bits_map:
            folded_norms += _apply_foldable_rmsnorm_scaling(
                layer,
                H_q,
                ea,
                ek,
                bits_map,
                hadamard=hadamard,
                max_bits=fold_norms_max_bits,
            )

        by_stage: dict[int, list[tuple[str, str, int, int, int]]] = {
            0: [],
            1: [],
            2: [],
            3: [],
        }
        for t in targets:
            by_stage[_gptaq_stage_index(t[0])].append(t)
        stages = [by_stage[k] for k in (0, 1, 2, 3) if by_stage[k]]

        mods_map = dict(layer.named_modules())
        bf16_linears = {t[0]: mods_map[t[0]] for t in targets}
        quantized_done: dict[str, nn.Module] = {}
        H_bf16_next: list[mx.array] = []

        for st_idx, st in enumerate(stages):
            st_subpaths = [t[0] for t in st]
            h_qq: dict[str, mx.array] = {}
            h_qb: dict[str, mx.array] = {}
            counts: dict[str, int] = {}

            for b_idx in range(len(batches)):
                if quantized_done:
                    for sp0 in quantized_done:
                        _set_submodule(layer, sp0, bf16_linears[sp0])
                hb_out, buf_b = _capture_layer_linear_inputs(
                    layer, st_subpaths, H_bf16[b_idx], ea, ek
                )
                if st_idx == 0:
                    mx.eval(hb_out)
                    H_bf16_next.append(hb_out)
                if quantized_done:
                    for sp0, qm in quantized_done.items():
                        _set_submodule(layer, sp0, qm)
                _, buf_q = _capture_layer_linear_inputs(
                    layer, st_subpaths, H_q[b_idx], ea, ek
                )

                for sp, _, _, in_d, _ in st:
                    if sp not in buf_q or sp not in buf_b:
                        continue
                    xq = _rot_flat(buf_q[sp], in_d)
                    xb = _rot_flat(buf_b[sp], in_d)
                    g_qq = xq.T @ xq
                    g_qb = xq.T @ xb
                    mx.eval(g_qq, g_qb)
                    if sp not in h_qq:
                        h_qq[sp] = g_qq
                        h_qb[sp] = g_qb
                        counts[sp] = int(xq.shape[0])
                    else:
                        h_qq[sp] = h_qq[sp] + g_qq
                        h_qb[sp] = h_qb[sp] + g_qb
                        counts[sp] += int(xq.shape[0])
                        mx.eval(h_qq[sp], h_qb[sp])
                del buf_b, buf_q

            for sp, full_path, out_d, in_d, bits in st:
                lin = bf16_linears[sp]
                dt = (
                    lin.weight.dtype
                    if lin.weight.dtype in (mx.float16, mx.bfloat16)
                    else mx.bfloat16
                )
                w_typed = lin.weight.astype(dt)
                h_reg: mx.array | None = None
                asym_rhs: mx.array | None = None
                if sp in h_qq:
                    cnt = float(max(1, counts[sp]))
                    raw_qq = h_qq[sp] / cnt
                    raw_qb = h_qb[sp] / cnt
                    h_reg = _shrink_sym_gram(raw_qq, s_map.get(bits, 1.0))
                    alpha = float(a_map.get(bits, 0.0))
                    if alpha > 0.0:
                        wf = w_typed.astype(mx.float32).reshape(
                            out_d, in_d // SYM_GROUP_SIZE, SYM_GROUP_SIZE
                        )
                        if hadamard:
                            wf = mx.hadamard_transform(wf)
                        diff_bq = raw_qb.astype(mx.float32).T - raw_qq.astype(mx.float32)
                        asym_rhs = alpha * (wf.reshape(out_d, in_d) @ diff_bq)
                packed, scales = pack_sym_weights(
                    w_typed,
                    bits,
                    hadamard=hadamard,
                    mse_clip=mse_clip,
                    hessian=h_reg,
                    asym_rhs=asym_rhs,
                    scale_dtype=scale_dtype,
                )
                has_bias = "bias" in lin and lin.bias is not None
                sc_dt = scales.dtype
                sym = SymBlockLinear(
                    in_d,
                    out_d,
                    bits=bits,
                    hadamard=hadamard,
                    bias=has_bias,
                    dtype=sc_dt,
                    a8_min_tokens=a8_min_tokens,
                )
                sym.weight = packed
                sym.scales = scales
                if has_bias:
                    sym.bias = lin.bias.astype(dt)
                mx.eval(sym.weight, sym.scales)
                _set_submodule(layer, sp, sym)
                quantized_done[sp] = sym
                layer_specs[full_path] = {
                    "bits": bits,
                    "hadamard": hadamard,
                    "in_dims": in_d,
                    "out_dims": out_d,
                    "bias": has_bias,
                    "dtype": "float16" if sc_dt == mx.float16 else "bfloat16",
                }
            del h_qq, h_qb
            mx.clear_cache()

        H_q_next: list[mx.array] = []
        for b_idx in range(len(batches)):
            hq_out = layer(H_q[b_idx], *ea, **ek)
            mx.eval(hq_out)
            H_q_next.append(hq_out)
        H_bf16 = H_bf16_next if H_bf16_next else H_bf16
        H_q = H_q_next
        mx.clear_cache()

    return {
        "quant_method": SYM_QUANT_METHOD,
        "group_size": SYM_GROUP_SIZE,
        "preset": preset,
        "hadamard": hadamard,
        "mse_clip": mse_clip,
        "a8_min_tokens": a8_min_tokens,
        "asymmetric_gptaq": True,
        "folded_norms": folded_norms,
        "layers": layer_specs,
    }


def _pack_float_tensor(
    pfx: str,
    w: mx.array,
    spec: dict[str, Any],
    hadamard: bool,
    mse_clip: bool,
    emit: Callable[[str, mx.array], None],
) -> None:
    if spec["is_switch"]:
        pw_list: list[mx.array] = []
        sc_list: list[mx.array] = []
        for e in range(int(w.shape[0])):
            pw, sc = pack_sym_weights(
                w[e], spec["bits"], hadamard=hadamard, mse_clip=mse_clip
            )
            pw_list.append(pw)
            sc_list.append(sc)
        emit(f"{pfx}.weight", mx.contiguous(mx.stack(pw_list, axis=0)))
        emit(f"{pfx}.scales", mx.contiguous(mx.stack(sc_list, axis=0)))
    else:
        pw, sc = pack_sym_weights(w, spec["bits"], hadamard=hadamard, mse_clip=mse_clip)
        emit(f"{pfx}.weight", pw)
        emit(f"{pfx}.scales", sc)


def _pack_mlx_deferred(
    pfx: str,
    spec: dict[str, Any],
    buf: dict[str, mx.array],
    hadamard: bool,
    mse_clip: bool,
    emit: Callable[[str, mx.array], None],
) -> None:
    missing = [k for k in ("weight", "scales") if k not in buf]
    if missing:
        raise ValueError(
            f"Corrupt MLX quantized tensor {pfx!r}: missing {', '.join(missing)}"
        )
    w = mx.dequantize(
        buf["weight"],
        buf["scales"],
        buf.get("biases"),
        group_size=spec["src_gs"],
        bits=spec["src_bits"],
        mode=spec["src_mode"],
    )
    dt = mx.float16 if spec["dtype"] == "float16" else mx.bfloat16
    _pack_float_tensor(pfx, w.astype(dt), spec, hadamard, mse_clip, emit)


def quantize_checkpoint_streaming(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    preset: str = "w6s",
    hadamard: bool = True,
    mse_clip: bool = True,
    quantize_experts: bool = False,
    hessian_refine: bool = False,
    include_quantized: bool = False,
    preserve_mtp: bool = True,
    is_vlm: bool | None = None,
    progress_cb: Callable[..., None] | None = None,
    max_shard_bytes: int = 4_500_000_000,
) -> dict[str, Any]:
    """Stream safetensors shards into a ``gomlx_sym_block_int`` checkpoint without full-model RAM."""
    src_path, out_path = _resolve_distinct_dirs(src_dir, out_dir)
    if hessian_refine or preset in _AUTO_BUDGET_BPW:
        return quantize_checkpoint(
            src_path,
            out_path,
            preset=preset,
            hadamard=hadamard,
            mse_clip=mse_clip,
            is_vlm=is_vlm,
            include_quantized=include_quantized,
            quantize_experts=quantize_experts,
            hessian_refine=hessian_refine,
            preserve_mtp=preserve_mtp,
            progress_cb=progress_cb,
            max_shard_bytes=max_shard_bytes,
        )

    config, shards, headers, plans = _load_streaming_plan(
        src_path,
        preset=preset,
        include_quantized=include_quantized,
        quantize_experts=quantize_experts,
        preserve_mtp=preserve_mtp,
    )
    has_src_mlx_quant = isinstance(config.get("quantization"), dict)
    _copy_non_weight_files(src_path, out_path)

    layer_specs: dict[str, dict[str, Any]] = {}
    switch_specs: dict[str, dict[str, Any]] = {}
    for mod_path, spec in plans.items():
        entry: dict[str, Any] = {
            "bits": spec["bits"],
            "hadamard": hadamard,
            "in_dims": spec["in_dims"],
            "out_dims": spec["out_dims"],
            "bias": spec["bias"],
            "dtype": spec["dtype"],
        }
        if spec["is_switch"]:
            entry["num_experts"] = spec["num_experts"]
            switch_specs[mod_path] = entry
        else:
            layer_specs[mod_path] = entry

    keys_by_shard: dict[Path, list[str]] = {s: [] for s in shards}
    for key, (shard, _, _) in headers.items():
        keys_by_shard[shard].append(key)

    total_keys = max(1, len(headers))
    processed = 0
    writer = _ShardedSafetensorsWriter(out_path, max_shard_bytes)

    converted_set = set(plans.keys())
    deferred_mlx: dict[str, dict[str, mx.array]] = {}
    packed_mlx: set[str] = set()

    def _try_pack_deferred_mlx(pfx: str) -> None:
        buf = deferred_mlx[pfx]
        if "weight" not in buf or "scales" not in buf:
            return
        spec = plans[pfx]
        if (
            spec["src_mode"] != "affine"
            or "biases" in buf
            or f"{pfx}.biases" not in headers
        ):
            _pack_mlx_deferred(
                pfx,
                spec,
                deferred_mlx.pop(pfx),
                hadamard,
                mse_clip,
                writer.emit,
            )
            packed_mlx.add(pfx)

    for shard in shards:
        shard_data = mx.load(str(shard))
        for key in keys_by_shard[shard]:
            processed += 1
            if progress_cb is not None and (
                processed == 1 or processed % 8 == 0 or processed == total_keys
            ):
                pct = 5.0 + 88.0 * (processed / total_keys)
                progress_cb(
                    "quantizing", pct, f"Tensor {processed}/{total_keys}: {key}"
                )

            if not preserve_mtp and _is_mtp_key(key):
                continue

            if key.endswith((".scales", ".biases")):
                pfx, suffix = key.rsplit(".", 1)
                if pfx in converted_set and plans[pfx]["is_mlx_q"]:
                    if pfx in packed_mlx:
                        continue
                    deferred_mlx.setdefault(pfx, {})[suffix] = shard_data[key]
                    _try_pack_deferred_mlx(pfx)
                    continue

            if key.endswith(".weight"):
                pfx = key[: -len(".weight")]
                spec = plans.get(pfx)
                if spec is not None:
                    if spec["is_mlx_q"]:
                        if pfx in packed_mlx:
                            continue
                        buf = deferred_mlx.setdefault(pfx, {})
                        buf["weight"] = shard_data[key]
                        if f"{pfx}.scales" in shard_data:
                            buf["scales"] = shard_data[f"{pfx}.scales"]
                        if f"{pfx}.biases" in shard_data:
                            buf["biases"] = shard_data[f"{pfx}.biases"]
                        _try_pack_deferred_mlx(pfx)
                    else:
                        w = shard_data[key]
                        dt = mx.float16 if spec["dtype"] == "float16" else mx.bfloat16
                        _pack_float_tensor(
                            pfx, w.astype(dt), spec, hadamard, mse_clip, writer.emit
                        )
                    continue

            writer.emit(key, shard_data[key])
        del shard_data
        mx.clear_cache()

    for pfx, buf in list(deferred_mlx.items()):
        _pack_mlx_deferred(pfx, plans[pfx], buf, hadamard, mse_clip, writer.emit)

    if progress_cb is not None:
        progress_cb("saving", 95.0, "Finalizing checkpoint shards...")
    writer.finalize()

    preserve_mlx = has_src_mlx_quant and (
        preset in _DENSE_ONLY_PRESETS or include_quantized
    )
    quant_config: dict[str, Any] = {
        "quant_method": SYM_QUANT_METHOD,
        "group_size": SYM_GROUP_SIZE,
        "preset": preset,
        "hadamard": hadamard,
        "mse_clip": mse_clip,
        "a8_min_tokens": _DEFAULT_A8_MIN_TOKENS,
        "layers": layer_specs,
        "is_vlm": bool(is_vlm)
        if is_vlm is not None
        else any(
            isinstance(config.get(k), dict)
            for k in ("vision_config", "vit_config", "mm_vision_tower")
        ),
        "preserve_mlx_quantization": preserve_mlx,
        "preserve_mtp": bool(preserve_mtp),
    }
    if switch_specs:
        quant_config["switch_layers"] = switch_specs
    if preserve_mlx and isinstance(config.get("quantization"), dict):
        config["quantization"] = {
            k: v
            for k, v in config["quantization"].items()
            if k not in converted_set and (preserve_mtp or not _is_mtp_key(k))
        }
    else:
        config.pop("quantization", None)
    if not preserve_mtp:
        _strip_mtp_config_keys(config)
    config["quantization_config"] = quant_config
    (out_path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return quant_config


def quantize_checkpoint(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    preset: str = "w6s",
    hadamard: bool = True,
    mse_clip: bool = True,
    is_vlm: bool | None = None,
    include_quantized: bool = False,
    quantize_experts: bool = False,
    hessian_refine: bool = False,
    asymmetric: bool = True,
    target_bpw: float | None = None,
    streaming: bool = False,
    preserve_mtp: bool = True,
    progress_cb: Callable[..., None] | None = None,
    max_shard_bytes: int = 4_500_000_000,
) -> dict[str, Any]:
    """Convert a local checkpoint to ``gomlx_sym_block_int`` and save it."""
    src_path, out_path = _resolve_distinct_dirs(src_dir, out_dir)
    resolved_bpw = (
        float(target_bpw)
        if target_bpw is not None
        else _AUTO_BUDGET_BPW.get(preset)
    )
    use_auto = resolved_bpw is not None
    if streaming and not hessian_refine and not use_auto:
        return quantize_checkpoint_streaming(
            src_path,
            out_path,
            preset=preset,
            hadamard=hadamard,
            mse_clip=mse_clip,
            quantize_experts=quantize_experts,
            include_quantized=include_quantized,
            preserve_mtp=preserve_mtp,
            is_vlm=is_vlm,
            progress_cb=progress_cb,
            max_shard_bytes=max_shard_bytes,
        )

    src_cfg = json.loads((src_path / "config.json").read_text())
    has_src_mlx_quant = isinstance(src_cfg.get("quantization"), dict)

    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    try:
        maybe_apply_pre_load_patches(str(src_path), for_vlm=(is_vlm is not False))
    except Exception:
        pass

    if progress_cb is not None:
        progress_cb("loading", 5.0, "Loading source model...")
    if is_vlm is None:
        try:
            import mlx_vlm

            model, tokenizer = mlx_vlm.load(str(src_path), lazy=False)
            resolved_vlm = True
        except Exception:
            import mlx_lm

            model, tokenizer = mlx_lm.load(str(src_path))
            resolved_vlm = False
    elif is_vlm:
        import mlx_vlm

        model, tokenizer = mlx_vlm.load(str(src_path), lazy=False)
        resolved_vlm = True
    else:
        import mlx_lm

        model, tokenizer = mlx_lm.load(str(src_path))
        resolved_vlm = False

    hessians: dict[str, mx.array] | None = None
    bit_plan: dict[str, int] | None = None
    quant_config: dict[str, Any] | None = None
    can_gptaq = (
        asymmetric
        and not include_quantized
        and not quantize_experts
        and preset not in _DENSE_ONLY_PRESETS
        and preset not in _MOE_EXPERT_PRESETS
        and _locate_decoder_layers(model) is not None
    )

    if hessian_refine or use_auto:
        tok = getattr(tokenizer, "tokenizer", tokenizer)
        if can_gptaq:
            batches = _load_sym_calibration_batches(tok)
            is_v4 = preset in _V4_PRESETS
            sc_dt = mx.float16 if is_v4 else None
            tiers = (
                (2, 3, 14, 6, 8)
                if (is_v4 and resolved_bpw is not None and resolved_bpw < 3.5)
                else ((3, 14, 6, 8) if is_v4 else (4, 6, 8))
            )
            if use_auto and resolved_bpw is not None and batches:
                if progress_cb is not None:
                    progress_cb(
                        "calibrating",
                        8.0,
                        f"Profiling YAQA Fisher sensitivity ({resolved_bpw:.2f} bpw)...",
                    )
                probe_bs = [b[:4, :256] for b in batches[:6]]
                bit_plan = plan_sym_bits_by_yaqa_fisher(
                    model,
                    probe_bs,
                    resolved_bpw,
                    hadamard=hadamard,
                    tiers=tiers,
                    scale_dtype=sc_dt,
                )
            if batches:
                quant_config = quantize_model_gptaq(
                    model,
                    batches,
                    preset=preset,
                    hadamard=hadamard,
                    mse_clip=mse_clip,
                    bit_plan=bit_plan,
                    scale_dtype=sc_dt,
                    progress_cb=progress_cb,
                )
        if quant_config is None:
            hessians = collect_sym_layer_hessians(
                model, tok, hadamard=hadamard, progress_cb=progress_cb
            )
            if use_auto and resolved_bpw is not None:
                bit_plan = plan_sym_bits_by_sensitivity(
                    model, hessians, resolved_bpw, hadamard=hadamard
                )

    if quant_config is None:
        if progress_cb is not None:
            progress_cb("quantizing", 50.0, f"Packing {preset} weights...")
        quant_config = convert_model_to_sym_block_int(
            model,
            preset=preset,
            hadamard=hadamard,
            mse_clip=mse_clip,
            include_quantized=include_quantized,
            quantize_experts=quantize_experts,
            hessians=hessians if hessian_refine else None,
            bit_plan=bit_plan,
        )
    if resolved_bpw is not None:
        quant_config["target_bpw"] = resolved_bpw
    quant_config["is_vlm"] = resolved_vlm
    quant_config["preserve_mlx_quantization"] = has_src_mlx_quant and (
        preset in _DENSE_ONLY_PRESETS or include_quantized
    )
    if progress_cb is not None:
        progress_cb("saving", 90.0, "Writing checkpoint shards...")
    save_sym_block_int_checkpoint(
        model,
        src_path,
        out_path,
        quant_config,
        preserve_mtp=preserve_mtp,
        max_shard_bytes=max_shard_bytes,
    )
    return quant_config
