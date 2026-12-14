# SPDX-License-Identifier: Apache-2.0
"""Shared model directory path confinement helper for admin routes."""

from collections.abc import Sequence
from pathlib import Path


def resolve_confined_model_path(
    raw_path: str | Path,
    model_dirs: Sequence[Path | str],
    *,
    label: str = "Model path",
    allow_root: bool = False,
) -> Path:
    """Resolve *raw_path* and ensure it lies within a configured model dir.

    Rejects empty paths, empty model_dirs, paths resolving to a configured root
    directory itself (unless *allow_root* is True), and paths escaping every
    configured model directory via traversal, tilde expansion, or symlinks.
    """
    if not str(raw_path).strip():
        raise ValueError(f"{label} must not be empty")

    roots: list[Path] = []
    for model_dir in model_dirs:
        if not str(model_dir).strip():
            continue
        try:
            roots.append(Path(model_dir).expanduser().resolve())
        except (OSError, RuntimeError):
            continue

    if not roots:
        raise ValueError(
            f"{label} not found within configured model directories: {raw_path}"
        )

    try:
        resolved = Path(raw_path).expanduser().resolve()
    except (OSError, RuntimeError):
        raise ValueError(f"Invalid {label.lower()}: {raw_path}") from None

    if not allow_root and any(resolved == root for root in roots):
        raise ValueError(
            f"{label} must be inside a configured model directory, not the root itself: {raw_path}"
        )

    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(
            f"{label} not found within configured model directories: {raw_path}"
        )

    return resolved
