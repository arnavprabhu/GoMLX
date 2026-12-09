# SPDX-License-Identifier: Apache-2.0
"""Shared module registration, prompt-utils wrapping, and prefill helpers."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Callable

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
    if skip_if_present and qualname in sys.modules:
        return sys.modules[qualname]
    existing = sys.modules.get(qualname)
    if skip_if_same_file and existing is not None and getattr(existing, "__file__", None) == str(file_path):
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


def patch_prompt_utils_get_message_json(
    prompt_utils: Any,
    marker_attr: str,
    build_message: Callable[[Any, str, Any, str, bool, int], dict[str, Any] | None],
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
        custom = build_message(prompt_utils, model_name, prompt, role, skip_image_token, num_images)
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
):
    """Shared group-partitioned top-k MoE routing for MiMo-V2 and Bailing Hybrid."""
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
        scores = mx.put_along_axis(scores, mx.stop_gradient(group_idx), mx.array(0.0), axis=-2)
        scores = mx.flatten(scores, -2, -1)
    inds = mx.argpartition(-scores, kth=top_k - 1, axis=-1)[..., :top_k]
    scores = mx.take_along_axis(orig_scores, inds, axis=-1)
    if top_k > 1 and norm_topk_prob:
        scores = scores / (scores.sum(axis=-1, keepdims=True) + 1e-20)
    return inds, scores * routed_scaling_factor


def gather_sparse_mla_decode_kv(q_pe, k_pe, kv_latent, mask, topk, scale: float):
    """Gather top-k latent/RoPE KV slices and compute masked decode PE scores."""
    import mlx.core as mx

    if topk is not None:
        idx = topk[:, :, 0, :, None]
        kv_latent = mx.take_along_axis(
            kv_latent, mx.broadcast_to(idx, idx.shape[:-1] + (kv_latent.shape[-1],)), axis=2
        )
        k_pe = mx.take_along_axis(
            k_pe, mx.broadcast_to(idx, idx.shape[:-1] + (k_pe.shape[-1],)), axis=2
        )
        if mask is not None:
            mask = mx.take_along_axis(mask, topk, axis=-1)
    pe_scores = (q_pe * scale) @ k_pe.swapaxes(-1, -2)
    if mask is not None:
        pe_scores = mx.where(mask, pe_scores, mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype))
    return kv_latent, pe_scores, mask
