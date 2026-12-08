# SPDX-License-Identifier: Apache-2.0
"""Expert offload for the GLM DSA MoE block (``glm_moe_dsa``)."""

from __future__ import annotations

import logging
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from ..moe_expert_offload import CheckpointExpertStore, _GLUStoreView
from ..moe_slot_cache import (
    SlotOffloadedSwitchGLU,
    apply_slot_offload,
    resolve_switch_glu_view,
)
from .kernels import fast as glm_fast

logger = logging.getLogger(__name__)

_SOURCES = ("gate_proj", "up_proj", "down_proj")


def is_glm_switch_glu(obj) -> bool:
    """The GLM package's SwitchGLU, fused or not (never a wrapped one)."""
    return (
        type(obj).__name__ == "SwitchGLU"
        and type(obj).__module__ == "omlx.patches.glm_moe_dsa.switch_layers"
    )


def _layout(glu) -> list[tuple[str, tuple[str, ...]]]:
    if "gate_up_proj" in glu:
        return [
            ("gate_up_proj", ("gate_proj", "up_proj")),
            ("down_proj", ("down_proj",)),
        ]
    return [(p, (p,)) for p in _SOURCES]


def resolve_view(glu, store: CheckpointExpertStore, path: str):
    """Validate the checkpoint against the module; ``(view, None)`` or ``(None, reason)``."""
    return resolve_switch_glu_view(
        glu, store, path, _layout(glu), allow_per_expert=True
    )


class OffloadedSwitchGLU(SlotOffloadedSwitchGLU):
    """GLM SwitchGLU whose experts live in a :class:`SlotCache`."""

    def __init__(self, glu, capacity: int, view: _GLUStoreView):
        super().__init__(glu, capacity, view, layout=_layout(glu))

    def __call__(self, x: mx.array, indices: mx.array, scores=None, weighted_sum=False):
        y, fits = self._run_routed(x, indices, scores, weighted_sum)
        if fits:
            return y
        if (
            weighted_sum
            and scores is not None
            and indices.size >= 64
            and hasattr(glm_fast, "moe_weighted_sum")
        ):
            y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        return y


def apply_glm_moe_expert_offload(
    model, model_path: str | Path, resident_fraction: float = 0.25
) -> int:
    """Wrap every covered GLM SwitchGLU; returns the number wrapped."""
    return apply_slot_offload(
        model,
        model_path,
        resident_fraction,
        label="glm moe expert offload",
        logger=logger,
        predicate=is_glm_switch_glu,
        resolve_fn=resolve_view,
        layout_fn=_layout,
        wrapper_cls=OffloadedSwitchGLU,
    )


__all__ = [
    "OffloadedSwitchGLU",
    "apply_glm_moe_expert_offload",
    "is_glm_switch_glu",
    "resolve_view",
]
