# SPDX-License-Identifier: Apache-2.0
"""Local model validation, import planning, and materialization for the admin API."""

from __future__ import annotations

import errno
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .. import gguf
from ..model_discovery import _is_adapter_dir

ImportMode = Literal["symbolic-link", "hard-link", "copy"]
ImportFormat = Literal["gguf", "mlx"]

VALID_IMPORT_MODES: frozenset[str] = frozenset({"symbolic-link", "hard-link", "copy"})


class LocalImportError(ValueError):
    """Validation or materialization error mapped to an HTTP status code."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class PlannedFile:
    """One source file and its relative destination path under destination_path."""

    source: Path
    relative_dest: Path


@dataclass(frozen=True)
class ImportPlan:
    """Resolved, validated local model import plan."""

    format: ImportFormat
    mode: ImportMode
    source_path: Path
    destination_path: Path
    model_id: str
    model_ids: tuple[str, ...]
    files: tuple[PlannedFile, ...]
    overwrite: bool = False
    is_directory_symlink: bool = False

    def to_response(
        self,
        *,
        dry_run: bool,
        reloaded: bool,
        message: str,
    ) -> dict[str, object]:
        return {
            "status": "ok",
            "dry_run": dry_run,
            "reloaded": reloaded,
            "format": self.format,
            "mode": self.mode,
            "model_id": self.model_id,
            "model_ids": list(self.model_ids),
            "source_path": str(self.source_path),
            "source_files": [str(item.source) for item in self.files],
            "destination_path": str(self.destination_path),
            "message": message,
        }


def validate_user_repo(user_repo: str) -> tuple[str, ...]:
    """Validate and split a --user-repo value into 1 or 2 safe path segments."""
    if not isinstance(user_repo, str):
        raise LocalImportError("user_repo must be a string", status_code=400)
    raw = user_repo.strip()
    if not raw:
        raise LocalImportError("Invalid --user-repo: value cannot be empty.")
    if "\x00" in raw or "\\" in raw:
        raise LocalImportError(
            f"Invalid --user-repo '{user_repo}': must not contain backslashes or null bytes."
        )
    if raw.startswith("/") or raw.endswith("/"):
        raise LocalImportError(
            f"Invalid --user-repo '{user_repo}': must be a relative name like "
            "'my-model' or 'owner/my-model'."
        )
    parts = tuple(raw.split("/"))
    if len(parts) > 2:
        raise LocalImportError(
            f"Invalid --user-repo '{user_repo}': expected '<model>' or '<owner>/<model>' "
            "(at most 2 path segments)."
        )
    for segment in parts:
        if not segment or segment in (".", ".."):
            raise LocalImportError(
                f"Invalid --user-repo '{user_repo}': path traversal segments are not allowed."
            )
        if segment.startswith("."):
            raise LocalImportError(
                f"Invalid --user-repo '{user_repo}': hidden directory names starting with '.' "
                "are not supported."
            )
        if ":" in segment:
            raise LocalImportError(
                f"Invalid --user-repo '{user_repo}': ':' is not allowed in repository names."
            )
    return parts


def _validate_gguf_file(path: Path) -> None:
    try:
        gguf.read_metadata(path)
    except (gguf.GgufError, OSError) as exc:
        raise LocalImportError(
            f"Invalid GGUF file '{path.name}': {exc}", status_code=400
        ) from exc


def _resolve_gguf_file_source(
    source: Path,
) -> tuple[tuple[str, ...], tuple[PlannedFile, ...], str]:
    """Validate a single or sharded .gguf file and any sibling mmproj projectors."""
    if not source.name.lower().endswith(".gguf"):
        raise LocalImportError(
            f"Unsupported file type '{source.name}'. "
            "Expected a .gguf file or an MLX model directory containing config.json.",
            status_code=400,
        )

    kind = gguf.file_kind(source.name)
    if kind != "gguf":
        raise LocalImportError(
            f"Cannot import standalone {kind} file '{source.name}' directly. "
            "Import the main GGUF model file or its parent directory instead.",
            status_code=400,
        )

    split = gguf.SPLIT_RE.match(source.name)
    if split:
        prefix = split["prefix"]
        count = int(split["count"])
        if count <= 0:
            raise LocalImportError(
                f"Invalid split GGUF filename '{source.name}': shard count must be positive.",
                status_code=400,
            )
        shard_by_index: dict[int, Path] = {}
        try:
            siblings = sorted(source.parent.iterdir())
        except OSError as exc:
            raise LocalImportError(
                f"Cannot read parent directory of '{source}': {exc}", status_code=400
            ) from exc
        for candidate in siblings:
            if not candidate.is_file():
                continue
            match = gguf.SPLIT_RE.match(candidate.name)
            if (
                match
                and match["prefix"] == prefix
                and int(match["count"]) == count
                and gguf.file_kind(candidate.name) == "gguf"
            ):
                shard_by_index[int(match["index"])] = candidate.resolve()
        missing = [idx for idx in range(1, count + 1) if idx not in shard_by_index]
        if missing:
            missing_str = ", ".join(f"{idx:05d}-of-{count:05d}" for idx in missing[:5])
            raise LocalImportError(
                f"Incomplete split GGUF set for '{prefix}': missing shard(s) {missing_str}.",
                status_code=400,
            )
        part_paths = [shard_by_index[idx] for idx in range(1, count + 1)]
        model_id = prefix
    else:
        part_paths = [source.resolve()]
        model_id = source.name[: -len(".gguf")]

    for part in part_paths:
        _validate_gguf_file(part)

    projectors = [p.resolve() for p in gguf._projectors(source.parent)]
    for projector in projectors:
        _validate_gguf_file(projector)

    planned: list[PlannedFile] = []
    seen_names: set[str] = set()
    for path in (*part_paths, *projectors):
        if path.name not in seen_names:
            seen_names.add(path.name)
            planned.append(PlannedFile(source=path, relative_dest=Path(path.name)))

    return (model_id,), tuple(planned), model_id


def _resolve_gguf_folder_source(
    source: Path,
) -> tuple[tuple[str, ...], tuple[PlannedFile, ...], str]:
    """Validate a directory of GGUF model files (including split sets & mmproj)."""
    models = gguf.find_models(source)
    if not models:
        raise LocalImportError(
            f"Directory '{source}' does not contain any complete GGUF models "
            "(incomplete split GGUF shards or projector-only files cannot be imported).",
            status_code=400,
        )

    planned: list[PlannedFile] = []
    seen_rel: set[Path] = set()
    for model in models:
        for path in (*model.parts, *model.projectors):
            _validate_gguf_file(path)
            rel = path.relative_to(source)
            if rel not in seen_rel:
                seen_rel.add(rel)
                planned.append(PlannedFile(source=path.resolve(), relative_dest=rel))

    model_ids = tuple(model.model_id for model in models)
    return model_ids, tuple(planned), source.name


def _resolve_mlx_folder_source(
    source: Path,
) -> tuple[tuple[PlannedFile, ...], str]:
    """Validate an MLX checkpoint directory containing a readable config.json."""
    if _is_adapter_dir(source):
        raise LocalImportError(
            f"Directory '{source}' appears to be a LoRA adapter rather than a base MLX model.",
            status_code=400,
        )
    config_path = source / "config.json"
    if not config_path.is_file():
        raise LocalImportError(
            f"Directory '{source}' is not a valid MLX model or GGUF folder "
            "(missing config.json and no .gguf model files found).",
            status_code=400,
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LocalImportError(
            f"Invalid config.json in '{source}': {exc}", status_code=400
        ) from exc
    if not isinstance(config, dict):
        raise LocalImportError(
            f"Invalid config.json in '{source}': expected a JSON object.",
            status_code=400,
        )

    planned: list[PlannedFile] = []
    for root, dirs, filenames in os.walk(source):
        dirs.sort()
        filenames.sort()
        root_path = Path(root)
        for filename in filenames:
            file_path = root_path / filename
            if file_path.is_file() or file_path.is_symlink():
                planned.append(
                    PlannedFile(
                        source=file_path.resolve(),
                        relative_dest=file_path.relative_to(source),
                    )
                )

    return tuple(planned), source.name


def _resolve_destination(
    primary_model_dir: Path,
    *,
    user_repo: str | None,
    default_leaf: str,
) -> Path:
    root = primary_model_dir.expanduser().resolve()
    if user_repo is not None:
        segments = validate_user_repo(user_repo)
        rel = Path(*segments)
    else:
        segments = validate_user_repo(default_leaf)
        rel = Path(*segments)

    dest = root / rel
    # Lexical + resolved containment check against primary_model_dir.
    try:
        parent_resolved = dest.parent.resolve()
        candidate_resolved = parent_resolved / dest.name
        if candidate_resolved == root or not candidate_resolved.is_relative_to(root):
            raise LocalImportError(
                f"Destination '{dest}' resolves outside primary model directory '{root}'.",
                status_code=400,
            )
    except (OSError, ValueError) as exc:
        raise LocalImportError(
            f"Invalid destination path '{dest}': {exc}", status_code=400
        ) from exc

    return dest


def _paths_overlap(source: Path, dest: Path) -> bool:
    src_res = source.resolve()
    dst_parent = dest.parent.resolve()
    dst_lexical = dst_parent / dest.name
    if dst_lexical == src_res:
        return True
    if dest.exists() and not dest.is_symlink():
        dst_res = dest.resolve()
        if (
            dst_res == src_res
            or dst_res.is_relative_to(src_res)
            or src_res.is_relative_to(dst_res)
        ):
            return True
    return bool(
        dst_lexical.is_relative_to(src_res) or src_res.is_relative_to(dst_lexical)
    )


def _parse_import_mode(mode: str) -> ImportMode:
    if mode == "symbolic-link":
        return "symbolic-link"
    if mode == "hard-link":
        return "hard-link"
    if mode == "copy":
        return "copy"
    raise LocalImportError(
        f"Invalid import mode '{mode}'. Choose one of: symbolic-link, hard-link, copy.",
        status_code=400,
    )


def plan_local_import(
    source_path: str | Path,
    primary_model_dir: Path,
    *,
    mode: str = "symbolic-link",
    user_repo: str | None = None,
    overwrite: bool = False,
) -> ImportPlan:
    """Validate inputs and produce a non-mutating ImportPlan."""
    typed_mode = _parse_import_mode(mode)

    raw_source = str(source_path).strip()
    if not raw_source:
        raise LocalImportError("Source path cannot be empty.", status_code=400)

    source = Path(raw_source).expanduser()
    if not source.exists():
        raise LocalImportError(f"Source path does not exist: {source}", status_code=404)

    resolved_source = source.resolve()

    if source.is_file():
        model_ids, planned_files, default_leaf = _resolve_gguf_file_source(source)
        dest_path = _resolve_destination(
            primary_model_dir, user_repo=user_repo, default_leaf=default_leaf
        )
        fmt: ImportFormat = "gguf"
        is_dir_symlink = False
    elif source.is_dir():
        if gguf.is_gguf_folder(source):
            model_ids, planned_files, default_leaf = _resolve_gguf_folder_source(source)
            dest_path = _resolve_destination(
                primary_model_dir, user_repo=user_repo, default_leaf=default_leaf
            )
            fmt = "gguf"
            is_dir_symlink = False
        else:
            planned_files, default_leaf = _resolve_mlx_folder_source(source)
            dest_path = _resolve_destination(
                primary_model_dir, user_repo=user_repo, default_leaf=default_leaf
            )
            model_ids = (dest_path.name,)
            fmt = "mlx"
            is_dir_symlink = typed_mode == "symbolic-link"
    else:
        raise LocalImportError(
            f"Source path is neither a regular file nor a directory: {source}",
            status_code=400,
        )

    if _paths_overlap(resolved_source, dest_path):
        raise LocalImportError(
            f"Destination '{dest_path}' overlaps with source '{resolved_source}'. "
            "Choose a different --user-repo.",
            status_code=400,
        )

    if (dest_path.exists() or dest_path.is_symlink()) and not overwrite:
        raise LocalImportError(
            f"Destination already exists: {dest_path}. "
            "Pass --overwrite to replace it or specify a different --user-repo.",
            status_code=409,
        )

    return ImportPlan(
        format=fmt,
        mode=typed_mode,
        source_path=resolved_source,
        destination_path=dest_path,
        model_id=model_ids[0],
        model_ids=model_ids,
        files=planned_files,
        overwrite=overwrite,
        is_directory_symlink=is_dir_symlink,
    )


def _remove_existing_destination(dest: Path) -> None:
    if dest.is_symlink() or dest.is_file():
        dest.unlink()
    elif dest.is_dir():
        shutil.rmtree(dest)


def _link_or_copy_file(src: Path, dst: Path, mode: ImportMode) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symbolic-link":
        os.symlink(src, dst)
    elif mode == "hard-link":
        try:
            os.link(src, dst)
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                raise LocalImportError(
                    f"Cannot hard-link '{src}' to '{dst}' across different filesystems. "
                    "Retry with --symbolic-link or --copy.",
                    status_code=400,
                ) from exc
            raise LocalImportError(
                f"Failed to hard-link '{src}' to '{dst}': {exc}",
                status_code=400,
            ) from exc
    elif mode == "copy":
        shutil.copy2(src, dst)


def execute_local_import(plan: ImportPlan) -> None:
    """Materialize a validated ImportPlan into the primary model directory."""
    dest = plan.destination_path
    dest_existed = dest.exists() or dest.is_symlink()
    if dest_existed:
        if not plan.overwrite:
            raise LocalImportError(
                f"Destination already exists: {dest}. "
                "Pass --overwrite to replace it or specify a different --user-repo.",
                status_code=409,
            )
        _remove_existing_destination(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        if plan.is_directory_symlink:
            os.symlink(plan.source_path, dest, target_is_directory=True)
            return

        if plan.format == "mlx" and plan.mode == "copy":
            shutil.copytree(plan.source_path, dest)
            return

        dest.mkdir(parents=True, exist_ok=False)
        for item in plan.files:
            target = dest / item.relative_dest
            _link_or_copy_file(item.source, target, plan.mode)
    except Exception:
        # Clean up any partial materialization on failure.
        try:
            if dest.is_symlink() or dest.is_file():
                dest.unlink(missing_ok=True)
            elif dest.is_dir():
                shutil.rmtree(dest, ignore_errors=True)
        except OSError:
            pass
        raise
