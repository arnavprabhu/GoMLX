# SPDX-License-Identifier: Apache-2.0
"""Shared disk and RAM preflight checks for CLI and Web quantization."""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

DISK_SAFETY_MARGIN = 0.05


class PreflightError(ValueError):
    """Typed preflight failure for insufficient disk space or host RAM."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        required_bytes: int,
        available_bytes: int,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes


def format_size(size_bytes: int) -> str:
    """Format byte count as human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024**3:
        return f"{size_bytes / 1024**2:.1f} MB"
    return f"{size_bytes / 1024**3:.1f} GB"


def compute_disk_required_bytes(estimated_output_bytes: int) -> int:
    """Return required free disk bytes including the 5% safety buffer."""
    return int(
        math.ceil(max(0, int(estimated_output_bytes)) * (1.0 + DISK_SAFETY_MARGIN))
    )


def get_host_disk_free_bytes(target_dir: Path | str) -> int | None:
    """Return live free disk bytes on the volume backing target_dir."""
    try:
        check_path = Path(target_dir).expanduser().resolve()
        while not check_path.exists() and check_path.parent != check_path:
            check_path = check_path.parent
        return int(shutil.disk_usage(check_path).free)
    except OSError as exc:
        logger.warning("Failed to query free disk space for %s: %s", target_dir, exc)
        return None


def get_host_ram_available_bytes() -> int | None:
    """Return live available host RAM in bytes via psutil_compat."""
    try:
        from .utils import psutil_compat

        return int(psutil_compat.virtual_memory().available)
    except Exception as exc:
        logger.debug("Failed to query available host RAM: %s", exc)
        return None


def build_hardware_fit(
    output_dir: Path | str,
    estimated_output_bytes: int,
    ram_required_bytes: int,
    *,
    memory_mode: str = "streaming",
) -> dict[str, int | str | bool]:
    """Build live host disk and RAM fit metadata for quantization estimates."""
    disk_required = compute_disk_required_bytes(estimated_output_bytes)
    disk_free = get_host_disk_free_bytes(output_dir)
    fits_disk = True if disk_free is None else disk_free >= disk_required

    ram_required = max(0, int(ram_required_bytes))
    ram_available = get_host_ram_available_bytes()
    fits_ram = (
        True
        if ram_available is None or ram_required == 0
        else ram_available >= ram_required
    )

    return {
        "disk_free_bytes": disk_free if disk_free is not None else 0,
        "disk_required_bytes": disk_required,
        "disk_free_formatted": (
            format_size(disk_free) if disk_free is not None else "Unknown"
        ),
        "disk_required_formatted": format_size(disk_required),
        "fits_disk": fits_disk,
        "ram_available_bytes": ram_available if ram_available is not None else 0,
        "ram_required_bytes": ram_required,
        "ram_available_formatted": (
            format_size(ram_available) if ram_available is not None else "Unknown"
        ),
        "ram_required_formatted": format_size(ram_required),
        "fits_ram": fits_ram,
        "memory_mode": memory_mode,
    }


def validate_quant_preflight(
    output_dir: Path | str,
    estimated_output_bytes: int,
    ram_required_bytes: int,
    *,
    allow_low_memory: bool = False,
    memory_mode: str = "streaming",
    surface: str = "web",
    can_stream: bool = False,
) -> dict[str, int | str | bool]:
    """Enforce hard disk-space check and soft RAM guardrail before quantization."""
    disk_required = compute_disk_required_bytes(estimated_output_bytes)
    disk_free = get_host_disk_free_bytes(output_dir)
    if disk_free is not None and disk_free < disk_required:
        raise PreflightError(
            f"Insufficient free disk space on {output_dir}: "
            f"need at least {format_size(disk_required)} (includes 5% safety buffer), "
            f"only {format_size(disk_free)} available.",
            reason="disk",
            required_bytes=disk_required,
            available_bytes=disk_free,
        )

    ram_required = max(0, int(ram_required_bytes))
    ram_available = get_host_ram_available_bytes()
    if (
        not allow_low_memory
        and ram_required > 0
        and ram_available is not None
        and ram_available < ram_required
    ):
        mode_label = "full-model" if memory_mode == "full_model" else "streaming"
        if surface == "cli":
            if can_stream:
                guidance = (
                    "Re-run with --streaming to reduce peak RAM usage, "
                    "or pass --allow-low-memory to proceed anyway."
                )
            else:
                guidance = "Re-run with --allow-low-memory to proceed anyway."
        else:
            guidance = (
                "Confirm low-memory override (allow_low_memory=true) to start anyway."
            )
        raise PreflightError(
            f"Estimated {mode_label} memory ({format_size(ram_required)}) exceeds "
            f"currently available RAM ({format_size(ram_available)}). "
            f"{guidance}",
            reason="ram",
            required_bytes=ram_required,
            available_bytes=ram_available,
        )

    return {
        "disk_free_bytes": disk_free if disk_free is not None else 0,
        "disk_required_bytes": disk_required,
        "disk_free_formatted": (
            format_size(disk_free) if disk_free is not None else "Unknown"
        ),
        "disk_required_formatted": format_size(disk_required),
        "fits_disk": True if disk_free is None else disk_free >= disk_required,
        "ram_available_bytes": ram_available if ram_available is not None else 0,
        "ram_required_bytes": ram_required,
        "ram_available_formatted": (
            format_size(ram_available) if ram_available is not None else "Unknown"
        ),
        "ram_required_formatted": format_size(ram_required),
        "fits_ram": (
            True
            if ram_available is None or ram_required == 0
            else ram_available >= ram_required
        ),
        "memory_mode": memory_mode,
    }
