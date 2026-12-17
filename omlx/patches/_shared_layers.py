# SPDX-License-Identifier: Apache-2.0
"""Shared module registration, prompt-utils wrapping, and prefill helpers."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdaptivePrefillConfig:
    """Adaptive prefill chunk schedule for long-context models."""

    step_size: int
    after: int
    min_remaining: int


def prefill_step_size_for_progress(
    prefill_step_size: int,
    processed_tokens: int,
    remaining_tokens: int,
    adaptive_prefill: AdaptivePrefillConfig | None,
) -> int:
    """Return adaptive chunk size once threshold and tail conditions hold."""
    if (
        adaptive_prefill is not None
        and processed_tokens >= adaptive_prefill.after
        and remaining_tokens >= adaptive_prefill.min_remaining
    ):
        return adaptive_prefill.step_size
    return prefill_step_size


def register_vendored_module(
    qualname: str,
    file_path: Path,
    *,
    package: str = "mlx_lm.models",
    aliases: tuple[str, ...] = (),
    skip_if_present: bool = False,
    skip_if_same_file: bool = True,
    warn_replace: bool = False,
    rollback_on_error: bool = True,
) -> Any:
    """Load ``file_path`` as ``qualname`` under ``package`` and attach package attrs."""
    existing = sys.modules.get(qualname)
    if skip_if_present and existing is not None:
        for alias in aliases:
            register_module_alias(
                alias, existing, warn_replace=warn_replace, skip_if_present=True
            )
        return existing
    if (
        skip_if_same_file
        and existing is not None
        and getattr(existing, "__file__", None) == str(file_path)
    ):
        for alias in aliases:
            register_module_alias(
                alias,
                existing,
                warn_replace=warn_replace,
                skip_if_present=skip_if_present,
            )
        return existing
    if warn_replace and existing is not None:
        logger.warning("Replacing %s (%s) with the vendored module", qualname, getattr(existing, "__file__", "?"))

    spec = importlib.util.spec_from_file_location(qualname, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for {qualname} from {file_path}")
    names = (qualname, *aliases)
    previous = {name: sys.modules.get(name) for name in names}
    module = importlib.util.module_from_spec(spec)
    module.__package__ = package
    for name in names:
        sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        parent = importlib.import_module(package)
        for name in names:
            setattr(parent, name.rsplit(".", 1)[1], module)
    except BaseException:
        if rollback_on_error:
            for name, old_module in previous.items():
                if sys.modules.get(name) is not module:
                    continue
                if old_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_module
        raise
    logger.info("Registered %s from %s", qualname, file_path.name)
    return module


def append_package_path(package: Any, path: Path) -> None:
    """Prepend ``path`` to ``package.__path__`` once."""
    package_path = getattr(package, "__path__", None)
    if package_path is None:
        return
    path_string = str(path)
    if path_string not in package_path:
        package_path.insert(0, path_string)


def prepend_vendor_paths(mlx_vlm_pkg: Any, mlx_vlm_models_pkg: Any, vendor_vlm_dir: Path) -> None:
    """Prepend a compat package's vendor tree to ``mlx_vlm`` and ``mlx_vlm.models``."""
    append_package_path(mlx_vlm_pkg, vendor_vlm_dir)
    append_package_path(mlx_vlm_models_pkg, vendor_vlm_dir / "models")


def register_module_alias(
    qualname: str,
    module: Any,
    *,
    warn_replace: bool = True,
    skip_if_present: bool = False,
    ensure_parent: bool = True,
) -> Any:
    """Install ``module`` at ``sys.modules[qualname]`` and evict stale submodules."""
    existing = sys.modules.get(qualname)
    if skip_if_present and existing is not None:
        return existing
    prefix = f"{qualname}."
    if existing is not None and existing is not module:
        if warn_replace:
            logger.warning(
                "Replacing %s (%s) with %s",
                qualname,
                getattr(existing, "__file__", "?"),
                getattr(module, "__file__", "?"),
            )
        for name in [n for n in list(sys.modules) if n.startswith(prefix)]:
            sys.modules.pop(name, None)

    sys.modules[qualname] = module
    if "." in qualname:
        parent_name, leaf = qualname.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is None and ensure_parent:
            try:
                parent = importlib.import_module(parent_name)
            except ImportError:
                parent = None
        if parent is not None:
            setattr(parent, leaf, module)

    active = sys.modules.get(qualname)
    if active is not module:
        raise RuntimeError(
            f"Module alias {qualname} failed to install {getattr(module, '__file__', '?')} (got {active!r})"
        )
    return module


def _module_is_under(module: Any, resolved_root: Path) -> bool:
    module_file = getattr(module, "__file__", None)
    if not module_file:
        return False
    try:
        return Path(module_file).resolve().is_relative_to(resolved_root)
    except (OSError, ValueError):
        return False


def register_vendored_package(
    qualname: str,
    vendor_root: Path,
    *,
    mlx_vlm_pkg: Any,
    mlx_vlm_models_pkg: Any,
    verify_submodule: str | None = None,
    submodule_aliases: dict[str, str] | None = None,
    extra_package_paths: tuple[tuple[Any, Path], ...] = (),
) -> Any:
    """Deterministically load ``qualname`` from ``vendor_root`` and verify its path.

    Replaces any pre-imported upstream module under ``qualname`` (and its
    submodules) with a warning, binds GoMLX-owned ``submodule_aliases`` before
    importing so relative imports resolve to the canonical linted modules, and
    verifies the active module path is inside ``vendor_root``.
    """
    resolved_root = vendor_root.resolve()
    prepend_vendor_paths(mlx_vlm_pkg, mlx_vlm_models_pkg, vendor_root)
    for pkg, path in extra_package_paths:
        append_package_path(pkg, path)

    alias_modules: dict[str, Any] = {}
    if submodule_aliases:
        for alias_qualname, target_qualname in submodule_aliases.items():
            alias_modules[alias_qualname] = importlib.import_module(target_qualname)

    prefix = f"{qualname}."
    existing_pkg = sys.modules.get(qualname)
    existing_check = sys.modules.get(verify_submodule) if verify_submodule else None
    stale_pkg = existing_pkg is not None and not _module_is_under(existing_pkg, resolved_root)
    stale_check = existing_check is not None and not _module_is_under(existing_check, resolved_root)

    if stale_pkg or stale_check:
        stale_mod = existing_pkg if stale_pkg else existing_check
        logger.warning(
            "Replacing %s (%s) with vendored package under %s",
            qualname,
            getattr(stale_mod, "__file__", "?"),
            resolved_root,
        )
        for name in [n for n in list(sys.modules) if n == qualname or n.startswith(prefix)]:
            sys.modules.pop(name, None)
        leaf = qualname.rsplit(".", 1)[-1]
        if (
            existing_pkg is not None
            and getattr(mlx_vlm_models_pkg, leaf, None) is existing_pkg
        ):
            delattr(mlx_vlm_models_pkg, leaf)
        importlib.invalidate_caches()

    for alias_qualname, alias_mod in alias_modules.items():
        sys.modules[alias_qualname] = alias_mod

    pkg = importlib.import_module(qualname)
    leaf = qualname.rsplit(".", 1)[-1]
    setattr(mlx_vlm_models_pkg, leaf, pkg)
    for alias_qualname, alias_mod in alias_modules.items():
        if alias_qualname.startswith(prefix):
            sub_leaf = alias_qualname[len(prefix) :]
            if "." not in sub_leaf:
                setattr(pkg, sub_leaf, alias_mod)

    check_mod = importlib.import_module(verify_submodule) if verify_submodule else pkg
    if not _module_is_under(check_mod, resolved_root):
        raise RuntimeError(
            f"Vendored package {qualname} did not take effect: "
            f"{check_mod.__name__} resolves to {getattr(check_mod, '__file__', None)}"
        )
    return pkg


def patch_prompt_utils_get_message_json(
    prompt_utils: Any,
    marker_attr: str,
    build_message: (
        Callable[[Any, str, Any, str, bool, int], dict[str, Any] | None] | None
    ) = None,
    *,
    rewrite_model_name: Callable[[str], str] | None = None,
) -> None:
    """Wrap ``mlx_vlm.prompt_utils.get_message_json`` once using ``marker_attr``."""
    original = getattr(prompt_utils, "get_message_json", None)
    if original is None or getattr(original, marker_attr, False):
        return

    def patched_get_message_json(
        model_name: str,
        prompt: str,
        role: str = "user",
        skip_image_token: bool = False,
        skip_audio_token: bool = False,
        num_images: int = 0,
        num_audios: int = 0,
        **kwargs,
    ):
        if rewrite_model_name is not None:
            model_name = rewrite_model_name(model_name)
        if build_message is not None:
            custom = build_message(
                prompt_utils, model_name, prompt, role, skip_image_token, num_images
            )
            if custom is not None:
                return custom
        return original(
            model_name,
            prompt,
            role=role,
            skip_image_token=skip_image_token,
            skip_audio_token=skip_audio_token,
            num_images=num_images,
            num_audios=num_audios,
            **kwargs,
        )

    setattr(patched_get_message_json, marker_attr, True)
    patched_get_message_json._omlx_original = original
    prompt_utils.get_message_json = patched_get_message_json


def grouped_topk_expert_select(
    gates: Any,
    e_score_correction_bias: Any,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    score_function: str = "sigmoid",
    *,
    dropped_group_value: float = 0.0,
    require_multi_topk_for_norm: bool = True,
) -> tuple[Any, Any]:
    """Shared group-partitioned top-k MoE routing for MiMo-V2, Bailing Hybrid, and Hy4."""
    import mlx.core as mx

    scores = (
        mx.sigmoid(gates.astype(mx.float32))
        if score_function == "sigmoid"
        else mx.softmax(gates.astype(mx.float32), axis=-1)
    )
    orig_scores = scores
    if e_score_correction_bias is not None:
        scores = scores + e_score_correction_bias
    if n_group > 1:
        scores = mx.unflatten(scores, axis=-1, shape=(n_group, -1))
        group_scores = mx.topk(scores, 2, axis=-1).sum(axis=-1, keepdims=True)
        k = n_group - topk_group
        group_idx = mx.argpartition(group_scores, kth=k - 1, axis=-2)[..., :k, :]
        scores = mx.put_along_axis(
            scores,
            mx.stop_gradient(group_idx),
            mx.array(dropped_group_value),
            axis=-2,
        )
        scores = mx.flatten(scores, -2, -1)
    inds = mx.argpartition(-scores, kth=top_k - 1, axis=-1)[..., :top_k]
    scores = mx.take_along_axis(orig_scores, inds, axis=-1)
    if norm_topk_prob and (not require_multi_topk_for_norm or top_k > 1):
        scores = scores / (scores.sum(axis=-1, keepdims=True) + 1e-20)
    return inds, scores * routed_scaling_factor


def gather_sparse_mla_decode_kv(
    q_pe,
    k_pe,
    kv_latent,
    mask,
    topk,
    scale: float,
    *,
    clamp_bounds: bool = False,
    masked_fill: float | None = None,
):
    """Gather top-k latent/RoPE KV slices and compute masked decode PE scores."""
    import mlx.core as mx

    if topk is not None:
        if clamp_bounds:
            total = kv_latent.shape[2]
            idx = mx.minimum(topk[:, :, 0, :, None], total - 1)
            valid = topk[:, :, 0, :] < total
        else:
            idx = topk[:, :, 0, :, None]
        kv_latent = mx.take_along_axis(
            kv_latent,
            mx.broadcast_to(idx, idx.shape[:-1] + (kv_latent.shape[-1],)),
            axis=2,
        )
        k_pe = mx.take_along_axis(
            k_pe,
            mx.broadcast_to(idx, idx.shape[:-1] + (k_pe.shape[-1],)),
            axis=2,
        )
        if clamp_bounds:
            keep = valid[:, :, None, :]
            if mask is not None:
                mask = mx.broadcast_to(
                    mask, (topk.shape[0],) + mask.shape[1:3] + (total,)
                )
                keep = keep & mx.take_along_axis(
                    mask, mx.minimum(topk[:, :, :1, :], total - 1), axis=-1
                )
            mask = keep
        elif mask is not None:
            mask = mx.take_along_axis(mask, topk, axis=-1)
    pe_scores = (q_pe * scale) @ k_pe.swapaxes(-1, -2)
    if mask is not None:
        fill = mx.finfo(pe_scores.dtype).min if masked_fill is None else masked_fill
        pe_scores = mx.where(mask, pe_scores, mx.array(fill, pe_scores.dtype))
    return kv_latent, pe_scores, mask
