# SPDX-License-Identifier: Apache-2.0
"""
Utility modules for oMLX.

This package contains shared utility functions and helpers used across
the oMLX codebase.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .formatting import format_bytes
from .install import (
    get_cli_command_prefix,
    get_cli_prefix,
    get_install_method,
    is_app_bundle,
    is_homebrew,
)
from .tokenizer import apply_qwen3_fix, get_tokenizer_config

if TYPE_CHECKING:
    from .hardware import (
        DEFAULT_MEMORY_BYTES,
        HardwareInfo,
        detect_hardware,
        get_chip_name,
        get_max_working_set_bytes,
        get_mlx_device_name,
        get_mlx_lm_version,
        get_mlx_version,
        get_mlx_vlm_version,
        get_total_memory_bytes,
        get_total_memory_gb,
        is_apple_silicon,
        is_mlx_available,
    )

_LAZY_HARDWARE_EXPORTS: frozenset[str] = frozenset(
    {
        "DEFAULT_MEMORY_BYTES",
        "HardwareInfo",
        "detect_hardware",
        "get_chip_name",
        "get_max_working_set_bytes",
        "get_mlx_device_name",
        "get_mlx_lm_version",
        "get_mlx_version",
        "get_mlx_vlm_version",
        "get_total_memory_bytes",
        "get_total_memory_gb",
        "is_apple_silicon",
        "is_mlx_available",
    }
)


def __getattr__(name: str):
    if name in _LAZY_HARDWARE_EXPORTS:
        module = importlib.import_module(".hardware", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    # Tokenizer utilities
    "get_tokenizer_config",
    "apply_qwen3_fix",
    # Hardware utilities
    "HardwareInfo",
    "detect_hardware",
    "get_chip_name",
    "get_total_memory_bytes",
    "get_total_memory_gb",
    "get_max_working_set_bytes",
    "get_mlx_device_name",
    "is_mlx_available",
    "is_apple_silicon",
    "get_mlx_version",
    "get_mlx_lm_version",
    "get_mlx_vlm_version",
    "format_bytes",
    "DEFAULT_MEMORY_BYTES",
    # Install detection
    "get_cli_command_prefix",
    "get_cli_prefix",
    "get_install_method",
    "is_app_bundle",
    "is_homebrew",
]
