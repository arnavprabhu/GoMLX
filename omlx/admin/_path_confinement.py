# SPDX-License-Identifier: Apache-2.0
"""Shared model directory path confinement helper for admin routes."""

from collections.abc import Sequence
from pathlib import Path


def resolve_confined_model_path(
    raw_path: str | Path,
    model_dirs: Sequence[Path | str],
    *,
    label: str = "Model path",
) -> Path:
    """Resolve *raw_path* and ensure it lies strictly inside a configured model dir.

    Rejects empty paths, empty model_dirs, paths resolving to a configured root
    directory itself, and paths escaping every configured model directory via
    traversal or symlinks.
    """
    if not str(raw_path).strip():
        raise ValueError(f"{label} must not be empty")

    roots: list[Path] = []
    for model_dir in model_dirs:
        if not str(model_dir).strip():
            continue
        try:
            roots.append(Path(model_dir).resolve())
        except (OSError, RuntimeError):
            continue

    if not roots:
        raise ValueError(
            f"{label} not found within configured model directories: {raw_path}"
        )

    try:
        resolved = Path(raw_path).resolve()
    except (OSError, RuntimeError):
        raise ValueError(f"Invalid {label.lower()}: {raw_path}") from None

    if any(resolved == root for root in roots):
        raise ValueError(
            f"{label} must be inside a configured model directory, not the root itself: {raw_path}"
        )

    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(
            f"{label} not found within configured model directories: {raw_path}"
        )

    return resolved
