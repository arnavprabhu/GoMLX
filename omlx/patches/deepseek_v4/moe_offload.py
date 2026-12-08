# SPDX-License-Identifier: Apache-2.0
"""Expert offload for the DeepSeek V4 / GLM-5.x-flash MoE block."""

from __future__ import annotations

import logging
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from ...custom_kernels.quant_matmul import fast as quant_fast
from ..moe_expert_offload import CheckpointExpertStore, _GLUStoreView
from ..moe_slot_cache import (
    SlotOffloadedSwitchGLU,
    apply_slot_offload,
    resolve_switch_glu_view,
)
from .switch_layers import _sort_threshold

logger = logging.getLogger(__name__)

_PROJS = ("gate_proj", "up_proj", "down_proj")
_LAYOUT = [(p, (p,)) for p in _PROJS]


def is_deepseek_v4_switch_glu(obj) -> bool:
    """This package's SwitchGLU (never an already-wrapped one)."""
    return (
        type(obj).__name__ == "SwitchGLU"
        and type(obj).__module__ == "omlx.patches.deepseek_v4.switch_layers"
    )


def resolve_view(glu, store: CheckpointExpertStore, path: str):
    """Validate the checkpoint against the module; ``(view, None)`` or ``(None, reason)``."""
    return resolve_switch_glu_view(glu, store, path, _LAYOUT)


class OffloadedSwitchGLU(SlotOffloadedSwitchGLU):
    """DeepSeek V4 SwitchGLU whose experts live in a :class:`SlotCache`."""

    def __init__(self, glu, capacity: int, view: _GLUStoreView):
        super().__init__(glu, capacity, view, projs=_PROJS)

    def __call__(self, x: mx.array, indices: mx.array, scores=None, weighted_sum=False):
        c = self.cache
        y, fits = self._run_routed(x, indices, scores, weighted_sum)
        if fits:
            return y
        if (
            weighted_sum
            and scores is not None
            and indices.size
            >= _sort_threshold(c.glu.gate_proj, c.glu.up_proj, c.glu.down_proj)
            and scores.shape[-1] in (6, 8)
            and scores.dtype == mx.float32
            and y.dtype in (mx.float16, mx.bfloat16)
            and quant_fast.has_symbol("moe_weighted_sum")
        ):
            y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        return y


def apply_deepseek_v4_moe_expert_offload(
    model,
    model_path: str | Path,
    resident_fraction: float = 0.25,
    *,
    mtp_resident: bool = False,
) -> int:
    """Wrap every covered DeepSeek V4 SwitchGLU; returns the number wrapped."""
    wrapped = apply_slot_offload(
        model,
        model_path,
        resident_fraction,
        label="deepseek_v4 moe expert offload",
        logger=logger,
        predicate=is_deepseek_v4_switch_glu,
        resolve_fn=resolve_view,
        layout_fn=lambda _glu: _LAYOUT,
        wrapper_cls=OffloadedSwitchGLU,
        mtp_resident=mtp_resident,
    )
    if not wrapped:
        return 0
    for module in model.modules():
        if not getattr(module, "compile_ffn", False):
            continue
        if any(isinstance(c, OffloadedSwitchGLU) for c in module.modules()):
            module.compile_ffn = False
            module._ffn_c = None
    return wrapped


__all__ = [
    "OffloadedSwitchGLU",
    "apply_deepseek_v4_moe_expert_offload",
    "is_deepseek_v4_switch_glu",
    "resolve_view",
]
