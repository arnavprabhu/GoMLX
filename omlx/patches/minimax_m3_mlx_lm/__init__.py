# SPDX-License-Identifier: Apache-2.0
"""Let mlx-lm load MiniMax-M3, so the cluster can serve it.

oMLX already runs MiniMax-M3 on one Mac, through a vendored mlx-vlm. The
cluster cannot: every rank is an ``mlx_lm.server``, and pinned mlx-lm has no
``minimax_m3_vl`` — ``_get_classes`` raises *"Model type minimax_m3_vl not
supported."* before a single weight is read. A 225 GiB model that fits two Macs
comfortably was therefore unservable across them while fitting one Mac only at
~1k tokens of context.

This registers ``mlx_lm.models.minimax_m3_vl`` in ``sys.modules`` so mlx-lm's
own ``importlib.import_module(f"mlx_lm.models.{model_type}")`` finds it —
exactly what ``omlx.patches.deepseek_v4`` does for the same reason. The model
itself is oMLX's existing vendored implementation, not a second copy: one
definition serves both the single-node and clustered paths, so they cannot
drift.

Gated on ``model_type == "minimax_m3_vl"``; other models pay nothing.

mlx-lm now ships its own ``minimax_m3_vl``. It lacks the oMLX cache types,
pipeline split, ``inner.`` quantization paths, and the rank-0 ``skip_logits``
contract, so the vendored module replaces it even when it was imported first.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .._shared_layers import register_vendored_module

logger = logging.getLogger(__name__)

_QUALNAME = "mlx_lm.models.minimax_m3_vl"
# Converted checkpoints label the text-only export differently; both resolve to
# the same module, matching how deepseek_v4 aliases its MTP variant.
_ALIASES = ("mlx_lm.models.minimax_m3",)


def _register_module(
    qualname: str, file_name: str, *, aliases: tuple[str, ...] = ()
) -> None:
    """Load a local file as if it were ``qualname``. Idempotent."""
    register_vendored_module(
        qualname,
        Path(__file__).parent / file_name,
        aliases=aliases,
        warn_replace=True,
    )


def apply_minimax_m3_mlx_lm_patch() -> bool:
    """Make ``minimax_m3_vl`` loadable by mlx-lm. Safe to call repeatedly."""

    try:
        _register_module(_QUALNAME, "minimax_m3_vl_model.py", aliases=_ALIASES)
    except Exception as exc:
        logger.warning("Could not register %s: %s", _QUALNAME, exc)
        return False
    return True


def is_minimax_m3(config: dict) -> bool:
    """Does this config describe a model this patch is for?"""

    model_type = str(config.get("model_type", ""))
    return model_type.startswith("minimax_m3")
