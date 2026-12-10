# SPDX-License-Identifier: Apache-2.0
"""Shared disk space preflight helpers for downloaders and quantizers."""

from __future__ import annotations

import logging
import math
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

DISK_SAFETY_MARGIN = 0.05


class InsufficientDiskSpaceError(ValueError):
    """Raised when a target volume lacks free space for a planned write."""

    def __init__(
        self,
        message: str,
        *,
        required_bytes: int,
        available_bytes: int,
        shortfall_bytes: int,
        reserved_bytes: int = 0,
        target_dir: Path | str = "",
    ) -> None:
        super().__init__(message)
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes
        self.shortfall_bytes = shortfall_bytes
        self.reserved_bytes = reserved_bytes
        self.target_dir = str(target_dir)


def format_disk_bytes(size_bytes: int) -> str:
    """Format byte count as a human-readable string."""
    size = max(0, int(size_bytes))
    if size < 1024:
        return f"{size} B"
    if size < 1024**2:
        return f"{size / 1024:.1f} KB"
    if size < 1024**3:
        return f"{size / 1024**2:.1f} MB"
    return f"{size / 1024**3:.1f} GB"


def compute_disk_required_bytes(estimated_output_bytes: int) -> int:
    """Return required free disk bytes including the 5% safety buffer."""
    return int(
        math.ceil(max(0, int(estimated_output_bytes)) * (1.0 + DISK_SAFETY_MARGIN))
    )


def _nearest_existing_path(target_dir: Path | str) -> Path:
    check_path = Path(target_dir).expanduser().resolve()
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    return check_path


def get_host_disk_free_bytes(target_dir: Path | str) -> int | None:
    """Return live free disk bytes on the volume backing target_dir."""
    try:
        check_path = _nearest_existing_path(target_dir)
        return int(shutil.disk_usage(check_path).free)
    except OSError as exc:
        logger.warning("Failed to query free disk space for %s: %s", target_dir, exc)
        return None


def same_volume(path_a: Path | str, path_b: Path | str) -> bool:
    """Return True if path_a and path_b resolve to the same filesystem volume."""
    try:
        existing_a = _nearest_existing_path(path_a)
        existing_b = _nearest_existing_path(path_b)
        return os.stat(existing_a).st_dev == os.stat(existing_b).st_dev
    except OSError:
        try:
            return (
                Path(path_a).expanduser().resolve()
                == Path(path_b).expanduser().resolve()
            )
        except OSError:
            return str(path_a) == str(path_b)


def check_disk_space(
    target_dir: Path | str,
    remaining_bytes: int,
    *,
    reserved_bytes: int = 0,
) -> None:
    """Raise InsufficientDiskSpaceError if available space is below required + 5%.

    Falls back gracefully (no error) when ``shutil.disk_usage`` fails with
    ``OSError`` on an unsupported volume.
    """
    required_bytes = compute_disk_required_bytes(remaining_bytes)
    if required_bytes <= 0:
        return

    disk_free = get_host_disk_free_bytes(target_dir)
    if disk_free is None:
        return

    reserved = max(0, int(reserved_bytes))
    available_bytes = max(0, disk_free - reserved)
    if available_bytes >= required_bytes:
        return

    shortfall_bytes = required_bytes - available_bytes
    avail_detail = (
        f"only {format_disk_bytes(available_bytes)} available after queued downloads"
        if reserved > 0
        else f"only {format_disk_bytes(available_bytes)} available"
    )
    raise InsufficientDiskSpaceError(
        f"Insufficient free disk space on {target_dir}: "
        f"need {format_disk_bytes(required_bytes)} (includes 5% buffer), "
        f"{avail_detail} (short by {format_disk_bytes(shortfall_bytes)}).",
        required_bytes=required_bytes,
        available_bytes=available_bytes,
        shortfall_bytes=shortfall_bytes,
        reserved_bytes=reserved,
        target_dir=target_dir,
    )
