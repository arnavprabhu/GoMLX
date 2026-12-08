# SPDX-License-Identifier: Apache-2.0
"""Ling 3.0 Flash support for the pinned mlx-lm dependency.

Vendors ``mlx_lm.models.bailing_hybrid`` from scaryrawr/mlx-lm's
``ling-3.0-flash`` branch without changing oMLX's official mlx-lm pin. The
branch is based on that exact pinned revision and adds the mixed MLA/KDA model
used by Ling 3.0 Flash.

MLX-LM resolves architectures by importing modules under its own namespace.
Upstream mlx-lm ships a different ``bailing_hybrid`` (Ling 2.6 Flash) under the
same name, so the vendored Ling 3.0 module always replaces it.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

from .._shared_layers import register_vendored_module
from .swiglu_clamp import ensure_swiglu_clamp

logger = logging.getLogger(__name__)

BRANCH_HEAD_SHA = "d719464ff754e65d9dec496ef3fea27bddefd79c"
SOURCE_URL = (
    "https://github.com/scaryrawr/mlx-lm/blob/ling-3.0-flash/"
    "mlx_lm/models/bailing_hybrid.py"
)

_MODULE_NAME = "mlx_lm.models.bailing_hybrid"
_APPLIED = False


def _register_module() -> None:
    register_vendored_module(
        _MODULE_NAME, Path(__file__).parent / "bailing_hybrid_model.py", warn_replace=True
    )


def apply_bailing_hybrid_patch() -> bool:
    """Register Ling 3.0's ``bailing_hybrid`` model under mlx-lm."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        importlib.import_module("mlx_lm.models")
    except ModuleNotFoundError as error:
        if error.name == "mlx_lm":
            logger.debug("mlx_lm not importable - bailing_hybrid patch skipped")
            return False
        raise
    _register_module()

    module = sys.modules[_MODULE_NAME]
    if ensure_swiglu_clamp(module):
        logger.info("Ling SwiGLU clamp installed on %s", _MODULE_NAME)

    from mlx_lm import utils

    # The upstream alternative lacks the trained clamp and mixed FP8/MXFP4 loader.
    utils.MODEL_ARCHITECTURE_REMAPPING.pop(
        ("bailing_hybrid", "BailingMoeV3ForCausalLM"), None
    )
    _APPLIED = True
    logger.info(
        "Ling 3.0 Flash mlx-lm patch applied (branch head %s)",
        BRANCH_HEAD_SHA[:8],
    )
    return True


def is_applied() -> bool:
    return _APPLIED


__all__ = [
    "BRANCH_HEAD_SHA",
    "SOURCE_URL",
    "apply_bailing_hybrid_patch",
    "is_applied",
]
