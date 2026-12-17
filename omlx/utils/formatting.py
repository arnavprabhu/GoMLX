# SPDX-License-Identifier: Apache-2.0
"""Formatting utilities for oMLX."""


from __future__ import annotations

from collections.abc import Mapping

_UNITS = ("B", "KB", "MB", "GB", "TB", "PB")


def format_bytes(
    bytes_value: int | float,
    *,
    decimals: int = 2,
    space: bool = True,
    min_unit: str = "B",
    max_unit: str = "GB",
    unit_decimals: Mapping[str, int] | None = None,
) -> str:
    """Format bytes as human-readable string.

    Args:
        bytes_value: Number of bytes to format.
        decimals: Decimal places for scaled units.
        space: Whether to include a space between number and unit.
        min_unit: Smallest unit to display ("B", "KB", "MB", "GB", "TB", "PB").
        max_unit: Largest unit to display ("B", "KB", "MB", "GB", "TB", "PB").
        unit_decimals: Optional per-unit decimal precision overrides.

    Returns:
        Human-readable string (e.g., "1.50 GB", "256.00 MB").
    """
    min_idx = _UNITS.index(min_unit)
    max_idx = _UNITS.index(max_unit)
    if min_idx > max_idx:
        raise ValueError(f"min_unit {min_unit!r} exceeds max_unit {max_unit!r}")

    unit_idx = min_idx
    abs_bytes = abs(bytes_value)
    while unit_idx < max_idx and abs_bytes >= 1024 ** (unit_idx + 1):
        unit_idx += 1

    unit = _UNITS[unit_idx]
    sep = " " if space else ""
    value = bytes_value / (1024**unit_idx) if unit_idx > 0 else bytes_value
    precision = unit_decimals.get(unit) if unit_decimals is not None else None
    if precision is None:
        if unit == "B":
            return f"{value}{sep}{unit}"
        precision = decimals
    return f"{value:.{precision}f}{sep}{unit}"
