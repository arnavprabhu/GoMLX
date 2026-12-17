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


def resolve_confined_imatrix_cache_path(
    raw_path: str | Path,
    model_dirs: Sequence[Path | str],
    *,
    label: str = "Imatrix cache path",
) -> Path:
    """Resolve *raw_path* to a confined .npz imatrix cache path and check its sidecar.

    Confines both the .npz file and its companion .npz.json metadata sidecar to
    configured model directories, rejecting empty/whitespace strings, directories,
    and paths whose resolved filename does not end with .npz.
    """
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise ValueError(f"{label} must not be empty")
    if raw_str.endswith(("/", "\\")):
        raise ValueError(f"{label} must be a .npz file, not a directory: {raw_path}")

    resolved = resolve_confined_model_path(raw_str, model_dirs, label=label)
    if resolved.suffix != ".npz":
        raise ValueError(f"{label} must end with .npz: {raw_path}")
    if resolved.exists() and resolved.is_dir():
        raise ValueError(f"{label} must be a .npz file, not a directory: {raw_path}")

    metadata_path = resolved.with_suffix(resolved.suffix + ".json")
    resolved_metadata = resolve_confined_model_path(
        metadata_path, model_dirs, label=f"{label} metadata"
    )
    if resolved_metadata.exists() and resolved_metadata.is_dir():
        raise ValueError(
            f"{label} metadata must be a file, not a directory: {raw_path}"
        )

    return resolved
