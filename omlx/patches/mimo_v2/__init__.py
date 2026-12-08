# SPDX-License-Identifier: Apache-2.0
"""Register the MiMo V2 text, multimodal, and Lightning MTP implementation.

The vendored model extends mlx-lm PR 1219. Both model aliases must resolve to it because the upstream modules lack oMLX's embedding and MTP contracts.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

from .._shared_layers import register_vendored_module

logger = logging.getLogger(__name__)

PR_HEAD_SHA = "96dd6fc2e0d2a1c43fcbd5b3c4be7dee640ad304"
PR_URL = "https://github.com/ml-explore/mlx-lm/pull/1219"

_MODULE_NAME = "mlx_lm.models.mimo_v2"
_FLASH_MODULE_NAME = "mlx_lm.models.mimo_v2_flash"
_APPLIED = False


def _register_module() -> None:
    register_vendored_module(
        _MODULE_NAME,
        Path(__file__).parent / "mimo_v2_model.py",
        aliases=(_FLASH_MODULE_NAME,),
        skip_if_same_file=False,
    )


def apply_mimo_v2_patch() -> bool:
    """Register oMLX's extended ``mlx_lm.models.mimo_v2`` implementation."""
    global _APPLIED
    file_path = (Path(__file__).parent / "mimo_v2_model.py").resolve()
    current = sys.modules.get(_MODULE_NAME)
    flash_current = sys.modules.get(_FLASH_MODULE_NAME)
    current_path = getattr(current, "__file__", None)
    if (
        _APPLIED
        and current is flash_current
        and current_path
        and Path(current_path).resolve() == file_path
    ):
        return False

    try:
        importlib.import_module("mlx_lm.models")
    except ModuleNotFoundError as error:
        if error.name == "mlx_lm":
            logger.debug("mlx_lm not importable - MiMo V2.5 patch skipped")
            return False
        raise

    _register_module()
    _APPLIED = True
    logger.info(
        "MiMo V2.5 mlx-lm patch applied (PR 1219 head %s)",
        PR_HEAD_SHA[:8],
    )
    return True


def is_applied() -> bool:
    return _APPLIED


__all__ = ["PR_HEAD_SHA", "PR_URL", "apply_mimo_v2_patch", "is_applied"]
