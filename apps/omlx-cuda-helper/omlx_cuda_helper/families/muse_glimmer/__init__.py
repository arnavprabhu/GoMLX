# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer (``muse_glimmer``): planning without a GPU library."""

from ..qwen3_5 import (
    FIRST_STAGE_MIN,
    PACKS_WEIGHTS,
    check_layout,
    plan,
    resident,
)

CONTRACT = 1

__all__ = [
    "CONTRACT",
    "FIRST_STAGE_MIN",
    "PACKS_WEIGHTS",
    "check_layout",
    "plan",
    "resident",
]
