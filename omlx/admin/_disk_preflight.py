# SPDX-License-Identifier: Apache-2.0
"""Disk space preflight helpers shared by the model downloaders."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from ..quant_preflight import (
    compute_disk_required_bytes,
    format_size,
    get_host_disk_free_bytes,
)

logger = logging.getLogger(__name__)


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


def _nearest_existing_path(target_dir: Path | str) -> Path:
    check_path = Path(target_dir).expanduser().resolve()
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    return check_path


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
        f"only {format_size(available_bytes)} available after queued downloads"
        if reserved > 0
        else f"only {format_size(available_bytes)} available"
    )
    raise InsufficientDiskSpaceError(
        f"Insufficient free disk space on {target_dir}: "
        f"need {format_size(required_bytes)} (includes 5% buffer), "
        f"{avail_detail} (short by {format_size(shortfall_bytes)}).",
        required_bytes=required_bytes,
        available_bytes=available_bytes,
        shortfall_bytes=shortfall_bytes,
        reserved_bytes=reserved,
        target_dir=target_dir,
    )
