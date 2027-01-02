# SPDX-License-Identifier: Apache-2.0
"""oQ: oMLX Universal Dynamic Quantization.

Mixed-precision quantization combining GGUF K-quant layer position strategy,
unsloth Dynamic 2.0 selective non-quantization, and BnB MSE-optimal clipping.

Supported levels: oQ2, oQ2.5, oQ2.7, oQ3, oQ3.5, oQ4, oQ5, oQ6, oQ8
(base bits differ, same predicate). Fractional levels keep the lower level's
base bits and add targeted routed-expert protection plus a higher bpw budget.
"""

import contextlib
import copy
import functools
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import struct as _struct
import sys
import tempfile
import threading
import time as _time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple, Optional, Union

import numpy as np

from omlx.utils.formatting import format_bytes

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.utils import _get_classes

    from omlx.oqh import format as oqh_format
    from omlx.oqh import targets as oqh_targets
    from omlx.oqh.writer import OqhWriter
    from omlx.patches import minimax_m3_dspark as minimax_dspark
    from omlx.patches.ernie5_5 import oq as ernie5_5_oq
    from omlx.patches.ernie5_5.loading import repack as ernie5_5_repack
    from omlx.patches.inkling2 import apply_inkling2_patch
    from omlx.patches.inkling2 import oq_layout as inkling2_layout
    from omlx.patches.mistral_large5 import oq as mistral_large5_oq
    from omlx.patches.mlx_vlm_minimax_m3_compat import virtual_nvfp4 as minimax_nvfp4
    from omlx.utils.model_loading import _nextn_weight_prefixes_from_config

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

try:
    from mlx_lm.tokenizer_utils import load as load_mlx_lm_tokenizer
    from mlx_lm.utils import load_model

    from omlx.patches.muse_spark import model as muse_spark_serving
    from omlx.patches.muse_spark import oq_layout as muse_spark_layout
except ImportError:
    muse_spark_layout = muse_spark_serving = None

from omlx.model_discovery import (
    D3_DECISION_CONFIG,
    DECISION_SIDECAR_FILES,
    DECISION_SIDECAR_WEIGHTS,
    EMBEDDING_ARCHITECTURES,
    EMBEDDING_MODEL_TYPES,
    MLX_LM_TEXT_ONLY_MODEL_TYPES,
    VLM_NATIVE_TEXT_MODEL_TYPES,
    _has_vision_subconfig,
    decision_kind,
)
from omlx.model_settings import (
    GLOBAL_ATTENTION_LAYER_TYPES,
    QWEN4_EXP_MODEL_TYPES,
    is_qwen4_exp_model_type,
)

logger = logging.getLogger(__name__)

OQ_LEVELS = {2, 2.5, 2.7, 3, 3.5, 4, 5, 6, 8}

OQ_DTYPES: tuple[str, ...] = ("bfloat16", "float16")

_OQ_DEFAULT_GROUP_SIZE = 64

_GLM_INDEXER_Q8 = {"bits": 8, "group_size": 64, "mode": "affine"}
_GLM_INDEXER_PROJECTIONS = ("wq_b", "wk", "weights_proj")
_MINIMAX_INDEXER_PROJECTIONS = ("index_q_proj", "index_k_proj")
_NEMOTRON_H_MODEL_TYPES = ("nemotron_h", "nemotron_h_puzzle")
_HY_V4_MODEL_TYPES = ("hy_v4_vl", "hy_v4_flash")
_HY_V4_INDEXER_PROJECTIONS = (
    ".self_attn.indexer.wq_b",
    ".self_attn.indexer.wk",
    ".self_attn.indexer.weights_proj",
    ".self_attn.compressed_indexer.query_projection",
    ".self_attn.compressed_indexer.head_weight_projection",
    ".self_attn.compressed_indexer.token_key_projection",
)
# Hy4-flash pools its compressed-indexer keys with these weights in fp32.
_HY_V4_FP32_PROJECTIONS = (
    ".self_attn.compressed_indexer.key_value_projection",
    ".self_attn.compressed_indexer.key_gate_projection",
)
_HY_V4_ENGRAM_TABLE = ".engram_layer.multi_head_embedding.embedding"

_QWEN4_EXP_NGRAM_GROUP_SIZE = 32
_QWEN4_EXP_NGRAM_SHARD_RE = re.compile(
    r"\.ple\.ple_embedding\.ngram_embedding\." r"(?:shard_\d+|shards\.\d+)$"
)


def _is_qwen4_exp_config(config: dict) -> bool:
    """Return whether *config* selects the Qwen4-Exp/Flash-Next family."""
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    return any(
        is_qwen4_exp_model_type(model_type)
        for model_type in (config.get("model_type"), text_config.get("model_type"))
    )


def _is_muse_spark(config: dict) -> bool:
    return str(config.get("model_type", "")).lower() == "muse_spark"


def _is_muse_spark_modelopt_nvfp4(config: dict) -> bool:
    """Return whether *config* is a Muse Spark ModelOpt NVFP4 export."""
    return _is_muse_spark(config) and muse_spark_layout.is_modelopt_nvfp4(config)


def _muse_spark_passthrough_capture_skip(
    config: dict, oq_level: float, group_size: int
) -> frozenset:
    """Expert modules whose NVFP4 source tensors this level passes through.

    Their imatrix is never used, so calibration does not capture them and
    their expert coverage does not drive extra calibration rounds.
    """
    if not _is_muse_spark_modelopt_nvfp4(config):
        return frozenset()
    floor_config = {**config, "_oq_boost_map": {}}
    names = set()
    for i in muse_spark_layout.modelopt_nvfp4_expert_layers(config):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            name = f"language_model.model.layers.{i}.mlp.switch_mlp.{proj}"
            bits, _, _ = _get_predicate_bits(
                f"{name}.weight", floor_config, oq_level, group_size
            )
            if bits is not None and bits >= 4:
                # Calibration names the experts as mlx-lm's model does,
                # per layer (streamed) or from the model root (resident).
                names.add(name)
                names.add(f"language_model.model.layers.{i}.mlp.experts.{proj}")
                names.add(f"model.language_model.layers.{i}.mlp.experts.{proj}")
    return frozenset(names)


def _inkling2_passthrough_capture_skip(
    all_weights, config: dict, oq_level: float, group_size: int
) -> frozenset:
    """Expert modules whose packed source tensors this level passes through.

    Same role as the Muse Spark helper above: their imatrix is never used.
    Calibration names them as the runtime model does, ``ExpertProj`` paths.
    """
    floor_config = {**config, "_oq_boost_map": {}}
    names = set()
    layers = int(inkling2_layout.text_config(config)["num_hidden_layers"])
    for layer in range(layers):
        for proj in ("w13", "w2"):
            name = f"model.layers.{layer}.mlp.experts.{proj}"
            source_key = f"{inkling2_layout.SOURCE_PREFIX}{name[len('model.') :]}"
            info = all_weights.source_quant_info(f"{source_key}.weight")
            if info is None:
                continue
            bits, _, _ = _get_predicate_bits(
                f"{name}.weight", floor_config, oq_level, group_size
            )
            if bits is not None and bits >= info["bits"]:
                names.add(name)
    return frozenset(names)


def _muse_spark_folded_scales(
    all_weights, config: dict, oq_level: float, group_size: int
) -> frozenset:
    """Tensor scales of the NVFP4 experts this level does not pass through.

    Those experts are written dequantized or requantized, so their weights take
    the per-expert tensor scale and no ``global_scale`` is written. The output
    then holds plain affine experts that mlx-lm loads as well. Experts passed
    through as NVFP4 keep their ``global_scale``. Inkling 2 follows the same
    rule for its NVFP4 layers.
    """
    if not (
        _is_muse_spark_modelopt_nvfp4(config) or inkling2_layout.is_inkling2(config)
    ):
        return frozenset()
    names = set()
    for name in all_weights.keys():
        if not name.endswith(".global_scale"):
            continue
        weight = name[: -len("global_scale")] + "weight"
        info = all_weights.source_quant_info(weight)
        if info is None:
            continue
        bits, _, _ = _get_predicate_bits(weight, config, oq_level, group_size)
        if bits is None or bits < info["bits"]:
            names.add(name)
    return frozenset(names)


_MUSE_SPARK_QKVG_RE = re.compile(r"\.self_attn\.(?:q|k|v|gate)_proj$")


def _shared_bits_group(path: str, config: dict) -> str | None:
    """The fused module whose quantization ``path`` must share, if any.

    Muse Spark output uses the layout of mlx-lm's Muse Spark model, which
    stores q, k, v and the attention output gate of a layer as one
    ``qkvg_proj``.
    """
    if str(config.get("model_type", "")).lower() != "muse_spark":
        return None
    match = _MUSE_SPARK_QKVG_RE.search(path)
    return path[: match.start()] + ".self_attn.qkvg_proj" if match else None


def _unify_shared_bits(
    named_shapes: dict[str, tuple],
    config: dict,
    boost_map: dict[str, dict],
    fixed_overrides: dict[str, dict],
    base: dict,
) -> int:
    """Give every module of a fused group the widest format in the group.

    Returns the added bits. This runs after the budget allocation and may end
    slightly above the hard cap: a fused module needs one format to load.
    """
    from collections import defaultdict

    added_bits = 0
    groups = defaultdict(list)
    for path, shape in named_shapes.items():
        group = _shared_bits_group(path, config)
        if group is not None and path not in fixed_overrides:
            groups[group].append((path, shape))
    for members in groups.values():
        specs = [{**base, **boost_map.get(path, {})} for path, _ in members]
        widest = max(specs, key=lambda spec: (spec["bits"], -spec["group_size"]))
        for (path, shape), spec in zip(members, specs):
            if spec == widest:
                continue
            old_cost = _tensor_quantized_bytes(
                shape, spec["bits"], spec["group_size"], spec["mode"]
            )
            new_cost = _tensor_quantized_bytes(
                shape, widest["bits"], widest["group_size"], widest["mode"]
            )
            boost_map[path] = dict(widest)
            added_bits += 8 * (new_cost - old_cost)
    return added_bits


def _fold_nvfp4_tensor_scale(weight: mx.array, global_scale: mx.array) -> mx.array:
    """Scale each expert of a dequantized NVFP4 weight to its real magnitude."""
    scale = global_scale.astype(mx.float32) * (
        1.0 / muse_spark_layout.NVFP4_GLOBAL_SCALE
    )
    return (weight.astype(mx.float32) * scale[:, None, None]).astype(weight.dtype)


def _configure_qwen4_exp_quantization_runtime(
    model_path: str | Path,
    config: dict,
    *,
    preserve_mtp: bool,
) -> bool:
    """Register Qwen4 and bind its mmap PLE/MTP state for quantization."""
    if not _is_qwen4_exp_config(config):
        return False
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

    configure_qwen4_exp_runtime(
        model_path,
        mode="mmap",
        mtp_enabled=bool(preserve_mtp),
    )
    return True


_MAX_MODEL_RAM_FRACTION = 0.75

# Auto-built proxy for sensitivity measurement when the source model
# exceeds available RAM. Uniform 4-bit affine quant — same shape as a
# user-supplied --sensitivity-model, but built on demand.
_PROXY_QUANT_BITS = 4
_PROXY_QUANT_GROUP_SIZE = 64

_LEVEL_BITS: dict[float, int] = {
    2: 2,
    2.5: 2,
    2.7: 2,
    3: 3,
    3.5: 3,
    4: 4,
    5: 5,
    6: 6,
    8: 8,
}

# Fractional levels that reserve a blanket Super Weights floor.
# 3.5 -> routed expert down_proj 4-bit.
_LEVEL_EXPERT_DOWN_BOOST: dict[float, int] = {3.5: 1}

_OQ_BPW_TARGETS: dict[float, tuple[float, float]] = {
    2: (2.8, 3.0),
    2.5: (3.1, 3.3),
    2.7: (3.25, 3.35),
    3: (3.6, 3.8),
    3.5: (3.8, 4.0),
    4: (4.7, 4.8),
    5: (5.5, 5.7),
    6: (6.5, 6.7),
}

_ROUTED_LAYER_BOOST_LEVELS = {2.5, 2.7}
_VALID_QUANT_BITS = (2, 3, 4, 5, 6, 8)

_NATIVE_FLOAT8_QUANT_METHODS = frozenset(("fp8", "mxfp8"))


def _bpw_targets_for_level(oq_level: float) -> tuple[float, float] | None:
    """Return (target_bpw, hard_cap_bpw) for the given oQ level, or None."""
    return _OQ_BPW_TARGETS.get(oq_level)


def _is_deepseek_v4_config(config: dict) -> bool:
    model_type = str(config.get("model_type", "")).lower()
    if model_type.startswith("deepseek_v4"):
        return True

    architectures = config.get("architectures") or []
    return any(
        str(arch).lower().replace("_", "") == "deepseekv4forcausallm"
        for arch in architectures
    )


def _validate_oq_dtype_for_model(config: dict, dtype: str) -> None:
    if dtype == "float16" and _is_deepseek_v4_config(config):
        raise ValueError(
            "oQ dtype=float16 is unsupported for deepseek_v4. "
            "DeepSeek V4 fp16 oQ can collapse to repeated BOS tokens during "
            "generation; use dtype='bfloat16' instead."
        )


_V41_OQ_LEVELS = (2, 2.5, 2.7, 3, 4)


def _validate_v41_oq_settings(oq_level, dtype="bfloat16", group_size=64):
    if oq_level not in _V41_OQ_LEVELS:
        raise ValueError(
            f"DeepSeek V4.1 does not support oQ{oq_level:g}/oQ{oq_level:g}e. "
            "Choose oQ2, oQ2.5, oQ2.7, oQ3 or oQ4, with or without e. oQ4 "
            "preserves the original FP4/FP8 projection precision, and every "
            "level quantizes Engram tables to 4 bits."
        )
    if dtype != "bfloat16" or group_size != 64:
        raise ValueError(
            "DeepSeek V4.1 requires dtype='bfloat16' and group_size=64 "
            "for oQ export."
        )


def _canonical_output_dtype(dtype: str) -> str:
    """Name the dtype oQ will actually store, mirroring ``target_dtype``.

    Both write paths store fp16 for anything not exactly ``"bfloat16"``, so
    deriving the label from the same test keeps the config from disagreeing
    with the tensors. Assumes ``dtype`` already passed the ``OQ_DTYPES``
    check, which is what keeps the fallback from mislabelling a third value.
    """
    return "bfloat16" if dtype == "bfloat16" else "float16"


def _apply_output_dtype(config: dict, dtype: str) -> None:
    """Record the dtype oQ wrote, replacing the source's inherited claim.

    A source config describes the checkpoint oQ read, not the one it writes,
    and nothing in the load path corrects it, so a float16 build of a bfloat16
    source reads back as bfloat16. Follows ``_clone_config`` in
    ``scripts/clone_mlx_model_fp16.py``, but only rewrites keys the source
    declared rather than adding any. ``vision_config`` is left alone: under a
    float16 target, vision and audio weights are stored as float32.
    """
    resolved = _canonical_output_dtype(dtype)
    for section in (config, config.get("text_config")):
        if not isinstance(section, dict):
            continue
        for key in ("dtype", "torch_dtype"):
            if key in section:
                section[key] = resolved


def _is_vlm_load(config: dict) -> bool:
    """VLM routing predicate for oQ's model-load helpers.

    Mirrors the VLM decision in :func:`_build_model_sanitizer`, but for the
    sensitivity / imatrix / proxy load paths: route a checkpoint through
    mlx-vlm only when it carries a vision sub-config *and* its model_type is
    not one mlx-lm serves text-only (e.g. ``mimo_v2``). Without the text-only
    exclusion these paths send a text-only-supported multimodal base -- which
    still ships a ``vision_config`` -- to mlx-vlm, where ``get_model_and_args``
    cannot resolve the model_type and falls through to the
    ``mlx_vlm.speculative.drafters.<type>`` lookup and fails.
    """
    model_type = str(config.get("model_type", "")).lower().replace("-", "_")
    if inkling2_layout.is_inkling2(config):
        # mlx-lm's Inkling 2 module holds the vision tower too.
        return False
    return model_type in VLM_NATIVE_TEXT_MODEL_TYPES or (
        _has_vision_subconfig(config) and model_type not in MLX_LM_TEXT_ONLY_MODEL_TYPES
    )


def _calibration_model_settings(
    config: dict,
    *,
    has_mtp_heads: bool,
    has_mtp_weights: bool,
):
    """Build the temporary serving settings used by calibration loads."""
    mtp_enabled = bool(has_mtp_heads and has_mtp_weights)
    if not mtp_enabled and not _is_qwen4_exp_config(config):
        return None
    from types import SimpleNamespace

    return SimpleNamespace(
        mtp_enabled=mtp_enabled,
        mtp_adaptive_max_depth=1,
        # Calibration executes Qwen4 PLE, but only as sparse row gathers.
        # Force the existing SSD mmap path even when a compact proxy falls
        # below serving's automatic offload threshold.
        qwen4_ple_ssd_offload=_is_qwen4_exp_config(config),
    )


def _uses_quantized_source_sensitivity(config: dict) -> bool:
    """Return whether source sensitivity must perturb quantized modules."""
    if config.get("model_type") == mistral_large5_oq.MODEL_TYPE:
        return True
    quantization_config = config.get("quantization_config") or {}
    if not isinstance(quantization_config, dict):
        return False
    quant_method = str(quantization_config.get("quant_method", "")).lower()
    if quant_method == "mxfp8":
        return True
    return quant_method == "fp8" and (
        _is_deepseek_v4_config(config)
        or config.get("model_type") in ("bailing_hybrid", "ernie5_5_moe")
        or (
            config.get("model_type") in {"mimo_v2", "mimo_v2_flash"}
            and quantization_config.get("store_dtype") == "mxfp4"
        )
    )


def _is_minimax_m3_config(config: dict) -> bool:
    """Return whether a config resolves to the MiniMax M3 model family."""
    tc = config.get("text_config")
    mts = (
        config.get("model_type"),
        tc.get("model_type") if isinstance(tc, dict) else None,
    )
    if any(mt in ("minimax_m3", "minimax_m3_vl") for mt in mts):
        return True
    archs = list(config.get("architectures") or []) + (
        list(tc.get("architectures") or []) if isinstance(tc, dict) else []
    )
    return any(str(arch).startswith("MiniMaxM3") for arch in archs)


def _uses_minimax_mxfp8_scale_inv_source(config: dict) -> bool:
    """Return whether MiniMax's U8 scale-inverse layout is native MXFP8."""
    if not _is_minimax_m3_config(config):
        return False
    tc = config.get("text_config")
    qcs = [
        config.get("quantization_config"),
        tc.get("quantization_config") if isinstance(tc, dict) else None,
    ]
    return any(
        isinstance(qc, dict) and str(qc.get("quant_method", "")).lower() == "mxfp8"
        for qc in qcs
    )


def _configure_minimax_shared_expert_layout(config: dict, oq_level: float) -> bool:
    """Force an unpacked MiniMax shared expert for mixed-bit oQ outputs."""
    if not _is_minimax_m3_config(config):
        return False
    if int(
        _LEVEL_BITS.get(oq_level, oq_level)
    ) >= 8 and not minimax_nvfp4.has_nvfp4_routed_experts(config):
        return False
    tc = config.get("text_config")
    if not isinstance(tc, dict) or int(tc.get("n_shared_experts") or 0) <= 0:
        return False
    config["text_config"] = {**tc, "pack_shared_expert": False}
    return True


def _normalize_sensitivity_map_override(
    config: dict,
    sensitivity_map_override: dict[int | str, float] | None,
) -> dict[int, float] | None:
    """Validate an explicit positive layer-priority map."""
    if sensitivity_map_override is None:
        return None
    if not isinstance(sensitivity_map_override, dict) or not sensitivity_map_override:
        raise ValueError("sensitivity_map_override must be a non-empty dict")

    tc = config.get("text_config")
    num_layers = int(
        config.get("num_hidden_layers")
        or (tc.get("num_hidden_layers", 0) if isinstance(tc, dict) else 0)
        or 0
    )
    if num_layers <= 0:
        raise ValueError(
            "sensitivity_map_override requires num_hidden_layers in config"
        )

    normalized = {}
    for raw_idx, raw_score in sensitivity_map_override.items():
        if isinstance(raw_idx, bool) or (
            isinstance(raw_idx, float) and not float(raw_idx).is_integer()
        ):
            raise ValueError(
                "sensitivity layer indices must be integers"
                if isinstance(raw_idx, bool)
                else f"invalid sensitivity layer index: {raw_idx!r}"
            )
        try:
            layer_idx = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid sensitivity layer index: {raw_idx!r}") from exc
        if layer_idx < 0 or layer_idx >= num_layers:
            raise ValueError(
                f"sensitivity layer index {layer_idx} is outside [0, {num_layers})"
            )
        try:
            score = float(raw_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid sensitivity score for layer {layer_idx}: {raw_score!r}"
            ) from exc
        if not np.isfinite(score) or score <= 0:
            raise ValueError(
                f"sensitivity score for layer {layer_idx} must be finite and > 0"
            )
        normalized[layer_idx] = score
    return dict(sorted(normalized.items()))


@dataclass
class QuantPlan:
    """Byte-budgeted mixed-precision plan for a single quantization run."""

    boost_map: dict[str, dict]
    effective_bpw: float
    target_bpw: float
    hard_cap_bpw: float


@dataclass
class OQImatrixEntry:
    """Activation-energy statistics for one quantized weight tensor."""

    in_sum2: np.ndarray
    counts: np.ndarray


@dataclass
class OQImatrixData:
    """Loaded oQe imatrix cache and the metadata used to validate it."""

    entries: dict[str, OQImatrixEntry]
    metadata: dict[str, Any]
    path: str
    reused: bool = False


def _is_hy_v4_config(config: dict) -> bool:
    return str(config.get("model_type", "")) in _HY_V4_MODEL_TYPES


def _indexer_q8_override(path: str, config: dict) -> dict | None:
    norm = _normalize_quant_path(path)
    tc = config.get("text_config")
    tmt = tc.get("model_type") if isinstance(tc, dict) else None
    is_glm = (
        config.get("model_type") in ("glm_moe_dsa", "glm5_next")
        or tmt == "glm5_next_text"
    )
    matched = (
        (
            is_glm
            and ".self_attn.indexer." in norm
            and norm.endswith(tuple(f".{n}" for n in _GLM_INDEXER_PROJECTIONS))
        )
        or (
            _is_minimax_m3_config(config)
            and norm.endswith(
                tuple(f".self_attn.{n}" for n in _MINIMAX_INDEXER_PROJECTIONS)
            )
        )
        or (_is_hy_v4_config(config) and norm.endswith(_HY_V4_INDEXER_PROJECTIONS))
    )
    return dict(_GLM_INDEXER_Q8) if matched else None


_ERNIE5_5_FLOAT_WEIGHTS = (
    "embed_tokens",
    "lm_head",
    "compressor.wkv",
    "compressor.wgate",
    "indexer.wk",
    "indexer.weights_proj",
    "embed_q",
    "unembed_out",
    "mapping_proj",
)
_ERNIE5_5_SOURCE_SPEC = {"bits": 8, "group_size": 32, "mode": "mxfp8"}


def _ernie5_5_fixed_spec(path: str, config: dict) -> dict | bool | None:
    if config.get("model_type") != "ernie5_5_moe":
        return None
    if _is_routed_expert(path) and not _is_mtp_tensor(path):
        return None
    if path.endswith(_ERNIE5_5_FLOAT_WEIGHTS) or _is_moe_router(path):
        return False
    return dict(_ERNIE5_5_SOURCE_SPEC)


def _is_hy_v4_engram_table(path: str, config: dict) -> bool:
    """Hy4-flash's hashed n-gram tables (about 31.7 GB each in BF16).

    Rows are gathered by id, 96 wide, so they take the offload-table policy:
    group 32 and no share of the resident bit budget.
    """
    return _is_hy_v4_config(config) and _HY_V4_ENGRAM_TABLE in path


def _is_qwen4_exp_ngram_embedding_tensor(path: str, config: dict) -> bool:
    """Return whether *path* is one Qwen4-Exp PLE embedding shard.

    The source checkpoint spells shards as ``shard_N`` while the model
    sanitizer maps them to the runtime module path ``shards.N``. Match both
    forms so proxy construction and final streaming quantization use the same
    policy.
    """
    if not _is_qwen4_exp_config(config):
        return False
    return _QWEN4_EXP_NGRAM_SHARD_RE.search(_normalize_quant_path(path)) is not None


def _is_token_embedding_tensor(path: str) -> bool:
    """Return whether a weight is indexed by token id rather than activations."""
    return path.lower().endswith(
        (
            ".embed_tokens.weight",
            ".tok_embeddings.weight",
            ".word_embeddings.weight",
            ".wte.weight",
            "backbone.embeddings.weight",
            f"{inkling2_layout.EMBED_PATH}.weight",
        )
    )


def _is_lfm3_speech_module(path: str, config: dict) -> bool:
    """Speech modules that mlx-vlm's LFM3 quant predicate keeps in floating point."""
    return config.get("model_type") == "lfm3_omni" and path.startswith(
        ("audio_tower", "audio_projector", "depth_decoder", "codebook_embedding")
    )


_SKIP_SSM_SUBSTRINGS = ("ssm_alpha", "ssm_beta", "a_log", "time_decay", "time_faaaa")
_PREDICATE_BIT_RULES = (
    (8, ("ssm_output", "ssm_out", "lora.2")),
    (
        6,
        (
            "lm_head",
            "output.weight",
            "classifier",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "q_a_proj",
            "q_b_proj",
        ),
    ),
)
_PREDICATE_SENSITIVE_ATTN = ("q_proj", "k_proj", "qkv_proj", "in_proj_qkv", "attn_qkv")
_PREDICATE_5BIT_SUBSTRINGS = (
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "delta_net",
    "mixer.in_proj",
    "mixer.out_proj",
    "x_proj",
    "dt_proj",
)


def universal_quant_predicate(
    path: str, module, config: dict, oq_level: int | float = 4
) -> bool | dict:
    """Per-tensor quantization decision based on GGUF/unsloth/llama.cpp rules.

    Protection levels vary by oQ level:
        oQ2: minimal protection (router fp16, lm_head 4-bit only) -> ~2.5 bpw
        oQ2.5/oQ2.7: base 2-bit + routed layer boosts selected by layer
            sensitivity; routed w2/down_proj first, then w1/w3 as paired
            layer-wide boosts while staying under the bpw cap
        oQ3.5: base 3-bit with routed expert down_proj protected above base per
            _LEVEL_EXPERT_DOWN_BOOST (Super Weights protection)
        oQ3: base 3-bit + full protection -> ~3.5 bpw
        oQ4-oQ6: base N-bit + full protection
        oQ7: base 8-bit + full protection
        oQ8: near-uniform 8-bit (router fp16 only) -> ~8.0 bpw

    Args:
        path: Dot-separated module path (e.g. "model.layers.0.self_attn.v_proj").
        module: The nn.Module being quantized.
        config: Model config.json dict.
        oq_level: oQ quantization level (2-8).

    Returns:
        False to skip quantization (keep fp16),
        True to use default bits,
        dict with {"bits": N, "group_size": M} for per-layer override.
    """
    path = _normalize_quant_path(path)
    path_l = path.lower()

    if path in config.get("_oq_non_quantizable", ()):
        return False
    if (fixed := _ernie5_5_fixed_spec(path, config)) is not None:
        return fixed
    if (fixed := mistral_large5_oq.quant_override(path, config)) is not None:
        return fixed
    if (indexer := _indexer_q8_override(path, config)) is not None:
        return indexer
    if _is_hy_v4_config(config) and path.endswith(_HY_V4_FP32_PROJECTIONS):
        return False

    tc = config.get("text_config", {})
    num_layers = config.get("num_hidden_layers") or tc.get("num_hidden_layers", 32)
    num_experts = (
        config.get("num_local_experts")
        or tc.get("num_local_experts")
        or config.get("num_experts")
        or tc.get("num_experts", 0)
        or inkling2_layout.n_routed_experts(config)
        or 0
    )
    hidden_size = config.get("hidden_size") or tc.get("hidden_size", 0)
    is_moe = num_experts > 0
    base_bits = int(_LEVEL_BITS.get(oq_level, oq_level))
    raw_gs = 128 if (num_experts >= 150 and not _is_moe_router(path)) else 64

    def bits(n):
        eff = int(max(n, base_bits))
        return {
            "bits": eff,
            "group_size": _gs_for_mode(eff, raw_gs),
            "mode": _mode_for_bits(eff),
        }

    if (
        _is_moe_router(path)
        or ".dash_router." in path
        or (
            path.endswith("lm_head")
            and str(config.get("model_type", "")) == "muse_spark"
        )
        or _is_vision_tensor(path)
        or _is_audio_tensor(path)
        or _is_lfm3_speech_module(path, config)
        or path.endswith(".D")
        or path_l.endswith(("dt_bias", "sconv.conv"))
        or any(p in path_l for p in _SKIP_SSM_SUBSTRINGS)
    ):
        return False

    if ("shared_expert_gate" in path and "gate_proj" not in path) or (
        _is_qwen4_exp_config(config) and "hyper_connection" in path
    ):
        return {"bits": 8, "group_size": 64, "mode": "affine"}
    if "shared_expert" in path and not path.endswith("shared_expert_gate"):
        return bits(8)
    if "conv1d" in path_l and "linear_attn" in path_l:
        return bits(8)
    if "linear_attn.out_proj" in path_l:
        planned = (config.get("_oq_boost_map") or {}).get(path)
        if planned is not None and int(planned["bits"]) > 5:
            return dict(planned)
        return bits(5)

    boost_map = config.get("_oq_boost_map") or {}
    if path in boost_map:
        return dict(boost_map[path])

    if config.get("_oq_use_budget_plan"):
        return bits(8) if any(p in path for p in _PREDICATE_BIT_RULES[0][1]) else True

    for tier_bits, patterns in _PREDICATE_BIT_RULES:
        if any(p in path for p in patterns):
            return bits(tier_bits)
    if "cross_attn" in path and "o_proj" in path:
        return bits(6)
    if "o_proj" in path and "shared_expert" not in path and not is_moe:
        return bits(5)
    if num_experts >= 512 and hidden_size >= 4096 and "shared_expert" not in path:
        if "gate_proj" in path:
            return bits(4)
        if "down_proj" in path:
            return bits(3)

    layer_idx = _extract_layer_index(path)
    sensitivity_map = config.get("_oq_sensitivity_map")
    if sensitivity_map and layer_idx >= 0:
        scores = sorted(sensitivity_map.values(), reverse=True)
        threshold = scores[max(0, len(scores) // 4 - 1)] if scores else 0
        sensitive = sensitivity_map.get(str(layer_idx), 0) >= threshold
    else:
        sensitive = layer_idx >= 0 and (
            layer_idx < num_layers // 8 or layer_idx >= 7 * num_layers // 8
        )

    if (
        config.get("model_type") in ("inkling", "inkling_mm_model")
        and "qkvr_proj" in path
    ) or inkling2_layout.is_attention_projection(config, path):
        return bits(8)
    if any(p in path for p in ("v_proj", "v_a_proj", "v_b_proj")):
        return bits(6) if sensitive else True
    if any(p in path for p in ("down_proj", "w2", "mlp.fc2", "wo")):
        if (
            is_moe
            and "shared_expert" not in path
            and ("switch_mlp" in path or "experts" in path)
        ):
            down_boost = _LEVEL_EXPERT_DOWN_BOOST.get(oq_level)
            return bits(base_bits + down_boost) if down_boost else True
        return bits(6 if sensitive else 5)
    if sensitive and any(p in path for p in _PREDICATE_SENSITIVE_ATTN):
        return bits(5)
    if any(p in path for p in _PREDICATE_5BIT_SUBSTRINGS):
        return bits(5)
    return True


def _is_vision_tensor(name: str) -> bool:
    """Check if a tensor belongs to the vision encoder/projector."""
    if name.startswith("mlp1."):
        return True
    return any(
        p in name
        for p in (
            "visual.",
            "vision_",
            # DeepSeek-OCR / Unlimited-OCR SAM encoder. Kept full precision like
            # the rest of the vision tower: its neck/net_2/net_3 are nn.Conv2d,
            # which mlx cannot quantize at all, so quantizing them yields
            # unloadable .scales/.biases the model has no slot for.
            "sam_model",
            "patch_embed",
            "pos_embed",
            "image_newline",
            "multi_modal_projector",
            # MiniMax M3: maps merged image patches into the text space after
            # multi_modal_projector.
            "patch_merge_mlp",
            "visual.merger",
            "image_norm",
            "temporal_embed",
        )
    )


def _is_audio_tensor(name: str) -> bool:
    """Check if a tensor belongs to the audio encoder.

    Mirrors `_is_vision_tensor`: matches `audio_tower.*` only, not
    `embed_audio.*` (the projection from audio output to text hidden size,
    which is quantized like `embed_vision.embedding_projection`).
    """
    return "audio_tower" in name


def _is_moe_router(path: str) -> bool:
    """Detect MoE router/gate layers (distinct from gate_proj)."""
    if path.endswith(
        ("mlp.gate", ".router", ".router.layer", ".v_router", ".router.proj")
    ):
        return True
    if path.endswith(".gate") and "gate_proj" not in path:
        return True
    if ".gate." in path and "gate_proj" not in path:
        return True
    return False


def _extract_layer_index(path: str) -> int:
    """Extract transformer layer index from module path. Returns -1 if absent."""
    m = re.search(r"layers\.(\d+)\.", path)
    return int(m.group(1)) if m else -1


def _normalize_quant_path(path: str) -> str:
    """Normalize tensor/module names to the module path used in configs."""
    if path.endswith(".weight"):
        return path[:-7]
    if path.endswith(".scales"):
        return path[:-7]
    if path.endswith(".biases"):
        return path[:-7]
    return path


def _base_bits_for_level(oq_level: int) -> int:
    return int(_LEVEL_BITS.get(oq_level, oq_level))


def _bytes_per_group(mode: str) -> int:
    if mode in ("mxfp4", "nvfp4"):
        return 1
    if mode == "mxfp8":
        return 2
    return 4


def _tensor_quantized_bytes(shape: tuple, bits: int, group_size: int, mode: str) -> int:
    """Estimate serialized bytes for a quantized tensor."""
    n_elements = 1
    for dim in shape:
        n_elements *= dim
    if len(shape) < 2:
        return n_elements * 2
    if shape[-1] % group_size != 0:
        return n_elements * 2
    rows = n_elements // max(shape[-1], 1)
    n_groups = shape[-1] // group_size
    weight_bytes = (n_elements * bits + 7) // 8
    overhead_bytes = rows * n_groups * _bytes_per_group(mode)
    return weight_bytes + overhead_bytes


def _estimate_effective_bpw(
    named_shapes: dict[str, tuple],
    base_bits: int,
    base_group_size: int,
    base_mode: str,
    overrides: dict[str, dict] | None = None,
) -> float:
    """Estimate effective bpw for quantizable weights only."""
    overrides = overrides or {}
    total_bits = 0
    total_params = 0

    for path, shape in named_shapes.items():
        n_elements = 1
        for dim in shape:
            n_elements *= dim
        total_params += n_elements

        override = overrides.get(path)
        if override is None:
            bits = base_bits
            gs = base_group_size
            mode = base_mode
        else:
            bits = int(override.get("bits", base_bits))
            gs = int(override.get("group_size", base_group_size))
            mode = override.get("mode", _mode_for_bits(bits))

        total_bits += 8 * _tensor_quantized_bytes(shape, bits, gs, mode)

    return total_bits / max(total_params, 1)


# Qwen4-Exp N-gram and DeepSeek V4.1 Engram rows are gathered by id and can
# stay on SSD, so these tables never drop below 4 bits and stay outside the
# bit budget of the resident weights.
_OFFLOAD_TABLE_MIN_BITS = 4


def _offload_table_bits(oq_level) -> int:
    return max(_base_bits_for_level(oq_level), _OFFLOAD_TABLE_MIN_BITS)


def _budgeted_shapes(named_shapes: dict[str, tuple], config: dict) -> dict[str, tuple]:
    """Return the shapes that compete for the level's bit budget.

    The Qwen4-Exp N-gram table is about 51B parameters. Pricing it would make
    a 4-bit table consume most of a sub-4-bit budget, so it is quantized by its
    own table policy instead. Vision and audio tensors are never quantized, so
    pricing them would only shrink the budget left for the decoder.
    """
    return {
        path: shape
        for path, shape in named_shapes.items()
        if not _is_qwen4_exp_ngram_embedding_tensor(path, config)
        and not _is_hy_v4_engram_table(path, config)
        and not _is_vision_tensor(path)
        and not _is_audio_tensor(path)
        and not _is_lfm3_speech_module(path, config)
        and _ernie5_5_fixed_spec(path, config) is None
    }


def _collect_named_weight_shapes_from_weights(
    weights: dict[str, Any],
) -> dict[str, tuple]:
    """Collect quantizable weight shapes from sanitized weight tensors."""
    named_shapes = {}
    for name, tensor in weights.items():
        norm_name = _normalize_quant_path(name)
        if name != f"{norm_name}.weight":
            continue
        if getattr(tensor, "ndim", 0) < 2:
            continue
        named_shapes[norm_name] = tuple(tensor.shape)
    return named_shapes


def _is_routed_expert(path: str) -> bool:
    """Check if a tensor belongs to routed MoE experts (93-98% of params)."""
    if "switch_mlp" in path:
        return True
    if "experts" in path and "shared_expert" not in path:
        return True
    if "block_sparse_moe" in path and "shared_expert" not in path:
        return True
    return False


def _routed_expert_projection(path: str) -> str | None:
    """Return the routed expert projection family for a module/tensor path."""
    if not _is_routed_expert(path):
        return None
    if any(p in path for p in ("down_proj", ".w2", "mlp.fc2", ".fc2")):
        return "down"
    if any(p in path for p in ("gate_proj", ".w1", "mlp.fc1", ".fc1")):
        return "gate"
    if any(p in path for p in ("up_proj", ".w3")):
        return "up"
    return None


# Output head and token embeddings, sized by _mandatory_head_bits before any
# other boost.
_MANDATORY_BOOST_PATTERNS = ("lm_head", "embeddings", "embed_tokens", "wte")


def _mandatory_boost_patterns(config: dict) -> tuple[str, ...]:
    """Head and embedding names; Inkling 2's table is the bare ``model.embed``."""
    if inkling2_layout.is_inkling2(config):
        return (*_MANDATORY_BOOST_PATTERNS, inkling2_layout.EMBED_PATH)
    return _MANDATORY_BOOST_PATTERNS


# Dense models below 3-bit lift every decoder tensor to this floor first;
# wider groups keep it inside the low-level budgets. Widths that 128 does not
# divide use the default group, which would otherwise leave them unquantized.
_DENSE_FLOOR_BITS = 3
_DENSE_FLOOR_GROUP_SIZE = 128
# MoE always-on tensors climb these widths one step per round.
_ALWAYS_ON_LADDER = (3, 4, 5, 6, 8)

# Token embeddings above this share of the budgeted parameters cost enough at
# 8-bit to starve the layers that every token runs through.
_LARGE_EMBEDDING_SHARE = 0.03

_GLOBAL_ATTENTION_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.[qkvo]_proj$")


def _global_attention_layers(config: dict) -> set[int]:
    """Full-attention layers of a hybrid model (sliding or linear attention elsewhere)."""
    text_config = config.get("text_config") or {}
    layer_types = config.get("layer_types") or text_config.get("layer_types") or []
    if len(set(layer_types)) < 2:
        return set()
    return {
        i for i, kind in enumerate(layer_types) if kind in GLOBAL_ATTENTION_LAYER_TYPES
    }


def _is_always_on_tensor(path: str, config: dict) -> bool:
    """Decoder weights every token runs through: all but routed experts and heads."""
    if _is_routed_expert(path) or _is_vision_tensor(path) or _is_audio_tensor(path):
        return False
    return not any(p in path for p in _mandatory_boost_patterns(config))


def _always_on_candidates(
    named_shapes: dict[str, tuple],
    config: dict,
    oq_level: float,
    fixed_overrides: dict[str, dict],
    layer_scores: dict,
) -> list[tuple[str, tuple]]:
    """Quantized always-on tensors as (path, shape), most sensitive layer first."""
    pred_config = {**config, "_oq_boost_map": {}}
    found = []
    for path, shape in named_shapes.items():
        if path in fixed_overrides or not _is_always_on_tensor(path, config):
            continue
        if universal_quant_predicate(path, None, pred_config, oq_level) is False:
            continue
        score = float(layer_scores.get(str(_extract_layer_index(path)), 0.0))
        found.append((score, path, shape))
    return [(path, shape) for _, path, shape in sorted(found, key=lambda x: -x[0])]


def _mandatory_head_bits(
    pattern: str,
    numel: int,
    total_params: int,
    base_bits: int,
    tied: bool,
    is_moe: bool,
) -> int:
    """Bits for the output head and token embeddings at a given base width.

    The output head is a full matmul on every token, so it stays a few bits
    above the base. Embeddings are row lookups: small tables stay at 8-bit,
    large ones get one bit above the base. A tied embedding is both, and at
    vocabulary size three extra bits starve the layers every token runs
    through, so it gets one. MoE budgets can leave the experts out, so the
    share test only applies to dense models.
    """
    if pattern == "lm_head":
        bits = base_bits + 3
    elif tied or (
        not is_moe and numel / max(total_params, 1) >= _LARGE_EMBEDDING_SHARE
    ):
        bits = base_bits + 1
    else:
        bits = 8
    return max(b for b in _VALID_QUANT_BITS if b <= min(bits, 8))


@dataclass
class _QuantBudget:
    boost_map: dict[str, dict]
    base: dict
    total_params: int
    total_bits: float
    hard_cap_bpw: float

    @property
    def bpw(self) -> float:
        return self.total_bits / self.total_params if self.total_params > 0 else 0.0

    def spec_for(self, path: str) -> dict:
        return self.boost_map.get(path) or self.base

    def try_set(
        self,
        path: str,
        shape: tuple,
        bits: int,
        gs: int | None = None,
        mode: str | None = None,
        *,
        check_cap: bool = True,
    ) -> bool:
        cur = self.spec_for(path)
        cand_gs = _gs_for_mode(bits, _OQ_DEFAULT_GROUP_SIZE) if gs is None else gs
        cand_mode = _mode_for_bits(bits) if mode is None else mode
        cur_gs = int(cur.get("group_size", _OQ_DEFAULT_GROUP_SIZE))
        delta = 8 * (
            _tensor_quantized_bytes(shape, bits, cand_gs, cand_mode)
            - _tensor_quantized_bytes(
                shape,
                int(cur["bits"]),
                cur_gs,
                cur.get("mode", _mode_for_bits(int(cur["bits"]))),
            )
        )
        if delta <= 0:
            return False
        if (
            check_cap
            and (self.total_bits + delta) / max(self.total_params, 1)
            > self.hard_cap_bpw
        ):
            return False
        self.boost_map[path] = {"bits": bits, "group_size": cand_gs, "mode": cand_mode}
        self.total_bits += delta
        return True

    def try_group(
        self, items: list[tuple[str, tuple]], bits: int, gs: int, mode: str
    ) -> bool:
        delta = 0
        updates = []
        for path, shape in items:
            cur = self.spec_for(path)
            if int(cur["bits"]) >= bits:
                continue
            item_delta = 8 * (
                _tensor_quantized_bytes(shape, bits, gs, mode)
                - _tensor_quantized_bytes(
                    shape,
                    int(cur["bits"]),
                    int(cur.get("group_size", self.base["group_size"])),
                    cur.get("mode", self.base["mode"]),
                )
            )
            if item_delta > 0:
                delta += item_delta
                updates.append(path)
        if (
            not updates
            or (self.total_bits + delta) / max(self.total_params, 1) > self.hard_cap_bpw
        ):
            return False
        spec = {"bits": bits, "group_size": gs, "mode": mode}
        for path in updates:
            self.boost_map[path] = dict(spec)
        self.total_bits += delta
        return True

    def raise_ladder(
        self, items: list[tuple[str, tuple]], supported_bits: tuple[int, ...]
    ) -> None:
        ladder = [b for b in _ALWAYS_ON_LADDER if b in supported_bits]
        raised = True
        while raised:
            raised = False
            for path, shape in items:
                cur_bits = int(self.spec_for(path)["bits"])
                next_bits = next((b for b in ladder if b > cur_bits), None)
                if next_bits is not None and self.try_set(
                    path, shape, next_bits, _OQ_DEFAULT_GROUP_SIZE, "affine"
                ):
                    raised = True


def _apply_routed_layer_boosts(
    named_shapes: dict[str, tuple],
    config: dict,
    oq_level: float,
    boost_map: dict[str, dict],
    fixed_overrides: dict[str, dict],
    base_bits: int,
    base_group_size: int,
    base_mode: str,
    total_bits_f: float,
    total_params: int,
    current_bpw: float,
    target_bpw: float,
    hard_cap_bpw: float,
) -> tuple[float, float]:
    """Boost routed expert modules by layer while staying MLX-loader portable."""
    if oq_level not in _ROUTED_LAYER_BOOST_LEVELS or base_bits >= 3:
        return total_bits_f, current_bpw

    from collections import defaultdict

    layer_scores = (
        config.get("_oq_routed_sensitivity_map")
        or config.get("_oq_sensitivity_map")
        or {}
    )
    grouped: dict[tuple[int, str], list[tuple[str, tuple]]] = defaultdict(list)
    for path, shape in named_shapes.items():
        if path in fixed_overrides:
            continue
        projection = _routed_expert_projection(path)
        layer_idx = _extract_layer_index(path)
        if projection is not None and layer_idx >= 0:
            grouped[(layer_idx, "down" if projection == "down" else "gate_up")].append(
                (path, shape)
            )

    budget = _QuantBudget(
        boost_map=boost_map,
        base={"bits": base_bits, "group_size": base_group_size, "mode": base_mode},
        total_params=total_params,
        total_bits=total_bits_f,
        hard_cap_bpw=hard_cap_bpw,
    )
    cand_gs = _gs_for_mode(3, _OQ_DEFAULT_GROUP_SIZE)
    cand_mode = _mode_for_bits(3)
    for phase in ("down", "gate_up"):
        candidates = [
            (layer_idx, items)
            for (layer_idx, group_phase), items in grouped.items()
            if group_phase == phase
        ]
        candidates.sort(
            key=lambda item: (-float(layer_scores.get(str(item[0]), 0.0)), item[0])
        )
        for _layer_idx, items in candidates:
            if budget.bpw >= target_bpw:
                break
            budget.try_group(items, 3, cand_gs, cand_mode)
    return budget.total_bits, budget.bpw


def _try_highest_supported(
    budget: _QuantBudget,
    path: str,
    shape: tuple,
    levels,
    supported_bits: tuple[int, ...],
) -> bool:
    cur_bits = int(budget.spec_for(path)["bits"])
    for cand_bits in levels:
        if (
            cand_bits in supported_bits
            and cand_bits > cur_bits
            and budget.try_set(path, shape, cand_bits)
        ):
            return True
    return False


def _build_quant_plan(
    named_shapes: dict[str, tuple],
    config: dict,
    oq_level: int | float,
    target_bpw: float = 4.6,
    hard_cap_bpw: float = 4.7,
    fixed_overrides: dict[str, dict] | None = None,
    supported_bits: tuple[int, ...] = _VALID_QUANT_BITS,
) -> QuantPlan:
    """Allocate byte-budgeted boosts using sensitivity-driven allocation."""
    head_shapes = {p: s for p, s in named_shapes.items() if _is_mtp_tensor(p)}
    if head_shapes:
        backbone_shapes = {
            p: s for p, s in named_shapes.items() if p not in head_shapes
        }
        plan = _build_quant_plan(
            backbone_shapes,
            config,
            oq_level,
            target_bpw=target_bpw,
            hard_cap_bpw=hard_cap_bpw,
            fixed_overrides=fixed_overrides,
            supported_bits=supported_bits,
        )
        return _plan_mtp_head(
            plan,
            backbone_shapes,
            head_shapes,
            config,
            oq_level,
            fixed_overrides or {},
            supported_bits,
        )

    base_bits = _base_bits_for_level(oq_level)
    if base_bits not in supported_bits:
        raise ValueError("Base quantization width is not supported by this model")
    base_mode = _mode_for_bits(base_bits)
    base_gs = _gs_for_mode(base_bits, _OQ_DEFAULT_GROUP_SIZE)
    fixed_overrides = fixed_overrides or {}
    boost_map: dict[str, dict] = {}
    for path in named_shapes:
        if (
            path not in fixed_overrides
            and (ovr := _indexer_q8_override(path, config)) is not None
        ):
            boost_map[path] = ovr

    layer_scores = config.get("_oq_sensitivity_map") or {}
    max_layer_score = max(layer_scores.values(), default=0.0)
    total_params = sum(math.prod(s) for s in named_shapes.values())
    expert_params = sum(
        math.prod(s) for p, s in named_shapes.items() if _is_routed_expert(p)
    )
    current_bpw = _estimate_effective_bpw(
        named_shapes,
        base_bits,
        base_gs,
        base_mode,
        overrides={**fixed_overrides, **boost_map},
    )
    budget = _QuantBudget(
        boost_map=boost_map,
        base={"bits": base_bits, "group_size": base_gs, "mode": base_mode},
        total_params=total_params,
        total_bits=current_bpw * total_params,
        hard_cap_bpw=hard_cap_bpw,
    )
    is_moe = expert_params > 0 or _config_expects_moe_expert_counts(config)
    tied_embeddings = not any("lm_head" in p or p == "output" for p in named_shapes)
    pred_base_cfg = {**config, "_oq_boost_map": {}}
    floor_cfg = {**config, "_oq_use_budget_plan": False, "_oq_boost_map": {}}
    mandatory_pats = _mandatory_boost_patterns(config)

    for path, shape in named_shapes.items():
        if (
            path in fixed_overrides
            or universal_quant_predicate(path, None, pred_base_cfg, oq_level) is False
        ):
            continue
        for pat in mandatory_pats:
            if pat in path:
                cand_bits = _mandatory_head_bits(
                    pat,
                    math.prod(shape),
                    total_params,
                    base_bits,
                    tied_embeddings,
                    is_moe,
                )
                if cand_bits > base_bits:
                    budget.try_set(path, shape, cand_bits)
                break

    if not is_moe and base_bits >= 3 and (base_bits + 1) in supported_bits:
        global_layers = _global_attention_layers(config)
        for path, shape in named_shapes.items():
            if (
                path in boost_map
                or path in fixed_overrides
                or _is_mtp_tensor(path)
                or _is_vision_tensor(path)
            ):
                continue
            m = _GLOBAL_ATTENTION_RE.search(path)
            if (
                m
                and int(m.group(1)) in global_layers
                and universal_quant_predicate(path, None, pred_base_cfg, oq_level)
                is not False
            ):
                budget.try_set(
                    path, shape, base_bits + 1, _OQ_DEFAULT_GROUP_SIZE, "affine"
                )

    down_boost = _LEVEL_EXPERT_DOWN_BOOST.get(oq_level)
    if down_boost and (base_bits + down_boost) in _VALID_QUANT_BITS:
        for path, shape in named_shapes.items():
            if (
                path not in boost_map
                and path not in fixed_overrides
                and _is_routed_expert(path)
                and any(p in path for p in ("down_proj", "w2"))
            ):
                budget.try_set(path, shape, base_bits + down_boost, check_cap=False)

    if not is_moe and base_bits < 3:
        for path, shape in _always_on_candidates(
            named_shapes, config, oq_level, fixed_overrides, layer_scores
        ):
            if path not in boost_map:
                floor_gs = (
                    _OQ_DEFAULT_GROUP_SIZE
                    if shape[-1] % _DENSE_FLOOR_GROUP_SIZE
                    else _DENSE_FLOOR_GROUP_SIZE
                )
                budget.try_set(path, shape, _DENSE_FLOOR_BITS, floor_gs, "affine")

    for path, shape in named_shapes.items():
        if path in boost_map or path in fixed_overrides or _is_routed_expert(path):
            continue
        floor_pred = universal_quant_predicate(path, None, floor_cfg, oq_level)
        if isinstance(floor_pred, dict) and int(floor_pred["bits"]) > base_bits:
            fb = int(floor_pred["bits"])
            budget.try_set(
                path,
                shape,
                fb,
                int(
                    floor_pred.get(
                        "group_size", _gs_for_mode(fb, _OQ_DEFAULT_GROUP_SIZE)
                    )
                ),
                floor_pred.get("mode", _mode_for_bits(fb)),
            )

    if expert_params > 0:
        budget.raise_ladder(
            _always_on_candidates(
                named_shapes, config, oq_level, fixed_overrides, layer_scores
            ),
            supported_bits,
        )

    candidates = []
    for path, shape in named_shapes.items():
        if _is_routed_expert(path) or path in fixed_overrides:
            continue
        if universal_quant_predicate(path, None, pred_base_cfg, oq_level) is False:
            continue
        layer_idx = _extract_layer_index(path)
        if layer_idx < 0:
            continue
        layer_score = float(layer_scores.get(str(layer_idx), 0.0))
        cur_bits = int(budget.spec_for(path)["bits"])
        ratio = layer_score / max_layer_score if max_layer_score > 0 else 0
        max_target = (
            8 if ratio >= 0.5 else min(cur_bits + (2 if ratio >= 0.2 else 1), 8)
        )
        if max_target > cur_bits:
            candidates.append((layer_score, path, shape, cur_bits, max_target))
    for _score, path, shape, cur_bits, max_target in sorted(
        candidates, key=lambda x: x[0], reverse=True
    ):
        _try_highest_supported(
            budget, path, shape, range(max_target, cur_bits, -1), supported_bits
        )

    if budget.bpw < target_bpw:
        fb_cands = [
            (float(layer_scores.get(str(_extract_layer_index(path)), 0.0)), path, shape)
            for path, shape in named_shapes.items()
            if not _is_routed_expert(path)
            and path not in fixed_overrides
            and not any(p in path for p in mandatory_pats)
            and path in boost_map
            and boost_map[path]["bits"] < 8
        ]
        for _score, path, shape in sorted(fb_cands, key=lambda x: x[0], reverse=True):
            _try_highest_supported(budget, path, shape, (8, 6, 5, 4, 3), supported_bits)
            if budget.bpw >= target_bpw:
                break

    full_gs, full_mode = _gs_for_mode(8, _OQ_DEFAULT_GROUP_SIZE), _mode_for_bits(8)
    for path in sorted(boost_map, key=lambda p: "lm_head" not in p):
        if boost_map[path]["bits"] < 8 and any(p in path for p in mandatory_pats):
            budget.try_set(path, named_shapes[path], 8, full_gs, full_mode)

    if budget.bpw < target_bpw:
        budget.total_bits, _ = _apply_routed_layer_boosts(
            named_shapes,
            config,
            oq_level,
            boost_map,
            fixed_overrides,
            base_bits,
            base_gs,
            base_mode,
            budget.total_bits,
            total_params,
            budget.bpw,
            target_bpw,
            hard_cap_bpw,
        )

    budget.total_bits += _unify_shared_bits(
        named_shapes, config, boost_map, fixed_overrides, budget.base
    )

    if boost_map:
        bits_dist = Counter(v["bits"] for v in boost_map.values())
        route_dist = Counter()
        layer_bits: dict[str, int] = {}
        for k, v in boost_map.items():
            proj = _routed_expert_projection(k)
            key_lbl = (
                f"{proj}:{v['bits']}bit"
                if proj
                else (
                    f"routed_other:{v['bits']}bit"
                    if _is_routed_expert(k)
                    else f"non_expert:{v['bits']}bit"
                )
            )
            route_dist[key_lbl] += 1
            idx = _extract_layer_index(k)
            lbl = f"L{idx}" if idx >= 0 else k.split(".")[-1]
            layer_bits[lbl] = max(layer_bits.get(lbl, 0), v["bits"])
        logger.info(
            "  plan detail: %s | routes: %s | top: %s",
            ", ".join(
                f"{b}bit×{c}" for b, c in sorted(bits_dist.items(), reverse=True)
            ),
            ", ".join(f"{n}×{c}" for n, c in sorted(route_dist.items())),
            ", ".join(
                f"{layer}={b}b"
                for layer, b in sorted(layer_bits.items(), key=lambda x: -x[1])[:8]
            ),
        )

    return QuantPlan(
        boost_map=boost_map,
        effective_bpw=budget.bpw,
        target_bpw=target_bpw,
        hard_cap_bpw=hard_cap_bpw,
    )


def _plan_mtp_head(
    plan: QuantPlan,
    backbone_shapes: dict[str, tuple],
    head_shapes: dict[str, tuple],
    config: dict,
    oq_level,
    fixed_overrides: dict[str, dict],
    supported_bits: tuple[int, ...],
) -> QuantPlan:
    """Add the MTP head to a backbone plan without moving the backbone."""
    base_bits = _base_bits_for_level(oq_level)
    base_group_size = _gs_for_mode(base_bits, _OQ_DEFAULT_GROUP_SIZE)
    base_mode = _mode_for_bits(base_bits)
    base = {
        "bits": base_bits,
        "group_size": base_group_size,
        "mode": base_mode,
    }
    floor_bits = _mtp_bits_override(base_bits)
    boost_map = dict(plan.boost_map)
    lift = []
    for path, shape in head_shapes.items():
        if path in fixed_overrides or len(shape) < 2:
            continue
        if (indexer := _indexer_q8_override(path, config)) is not None:
            boost_map[path] = indexer
            continue
        if (
            universal_quant_predicate(
                path, None, {**config, "_oq_boost_map": {}}, oq_level
            )
            is False
        ):
            continue
        if floor_bits > base_bits:
            boost_map[path] = {
                "bits": floor_bits,
                "group_size": _OQ_DEFAULT_GROUP_SIZE,
                "mode": _mode_for_bits(floor_bits),
            }
        if not _is_routed_expert(path):
            lift.append((path, shape))

    named_shapes = {**backbone_shapes, **head_shapes}
    total_params = sum(math.prod(shape) for shape in named_shapes.values())
    cur_bits = total_params * _estimate_effective_bpw(
        named_shapes,
        base_bits,
        base_group_size,
        base_mode,
        overrides={**fixed_overrides, **boost_map},
    )
    budget = _QuantBudget(
        boost_map=boost_map,
        base=base,
        total_params=total_params,
        total_bits=cur_bits,
        hard_cap_bpw=plan.hard_cap_bpw,
    )
    budget.raise_ladder(lift, supported_bits)
    budget.total_bits += _unify_shared_bits(
        head_shapes, config, boost_map, fixed_overrides, base
    )
    logger.info(
        f"  MTP head planned after the backbone: bits {sorted({boost_map.get(p, base)['bits'] for p, _ in lift})}"
    )
    return QuantPlan(
        boost_map=boost_map,
        effective_bpw=budget.bpw,
        target_bpw=plan.target_bpw,
        hard_cap_bpw=plan.hard_cap_bpw,
    )


def resolve_output_name(
    model_name: str,
    oq_level: int,
    dtype: str = "bfloat16",
    preserve_mtp: bool = False,
    enhanced: bool = False,
    preserve_ngram_table: bool = False,
    hadamard: bool = False,
) -> str:
    """Generate output model name: strip existing quant suffixes, append oQ tag.

    Appends `-fp16` suffix when dtype is float16. bfloat16 is the default and
    produces no dtype suffix (backwards compatible). When preserve_mtp is True,
    appends `-mtp` so the resulting name reflects that mtp.* tensors and
    config fields were preserved through quantization. `-ngram` marks N-gram
    lookup tables kept at source precision.

    Examples:
        "Qwen3.5-122B-A10B" + 4 + bfloat16 -> "Qwen3.5-122B-A10B-oQ4"
        "Qwen3.5-122B-A10B" + 4 + enhanced -> "Qwen3.5-122B-A10B-oQ4e"
        "Qwen3.5-122B-A10B" + 2.5 + hadamard -> "Qwen3.5-122B-A10B-oQ2.5h"
        "Qwen3.5-122B-A10B" + 4 + float16  -> "Qwen3.5-122B-A10B-oQ4-fp16"
        "Qwen3.5-122B-A10B-oQ6-fp16" + 2 + bfloat16 -> "Qwen3.5-122B-A10B-oQ2"
        "Qwen3.5-27B" + 4 + bfloat16 + preserve_mtp -> "Qwen3.5-27B-oQ4-mtp"
        "DeepSeek-V4.1-Flash" + 4 + enhanced + preserve_ngram_table
            + preserve_mtp -> "DeepSeek-V4.1-Flash-oQ4e-ngram-mtp"
    """
    pattern = re.compile(
        r"-(oQ[\d.]+[eh]?|[0-9]+[_-]?bit|fp\d+|bf\d+|ngram|mtp)$",
        flags=re.IGNORECASE,
    )
    base = model_name
    while True:
        new = pattern.sub("", base)
        if new == base:
            break
        base = new
    level_str = f"{oq_level:g}"
    suffix = f"-oQ{level_str}{'h' if hadamard else ('e' if enhanced else '')}"
    if dtype == "float16":
        suffix += "-fp16"
    if preserve_ngram_table:
        suffix += "-ngram"
    if preserve_mtp:
        suffix += "-mtp"
    return f"{base}{suffix}"


# ── Gemma 4 assistant MTP combine ───────────────────────────────────────

GEMMA4_ASSISTANT_MTP_PREFIX = "language_model.mtp."
GEMMA4_ASSISTANT_MTP_SHARD = "model-mtp.safetensors"
# Assistant model_type released for each Gemma 4 base model_type.
GEMMA4_ASSISTANT_TYPES = {
    "gemma4": "gemma4_assistant",
    "gemma4_unified": "gemma4_unified_assistant",
}
MTPLX_SIDECAR_SHARD = "mtp.safetensors"
MTPLX_RUNTIME_FILE = "mtplx_runtime.json"

# MTPLX forge calibrates the contract per model; oMLX's Lightning MTP
# runtime implements exactly one execution convention, so anything else is
# rejected fail-closed at import time. Missing fields mean the MTPLX
# documented defaults (mtplx.mtp_patch.MTPContract), which is how
# pre-calibration exports (mtplx 0.1.0-preview) ship.
_MTPLX_CONTRACT_DEFAULTS = {
    "base_hidden_variant": "post_norm",
    "hidden_variant": "post_norm",
    "concat_order": "embedding_hidden",
    "mtp_position_mode": "cache",
}

_MTPLX_CONTRACT_ALLOWLIST = {
    "arch_id": ("qwen3-next-mtp",),
    "base_hidden_variant": ("post_norm",),
    "hidden_variant": ("post_norm",),
    "concat_order": ("embedding_hidden",),
    "mtp_position_mode": ("local", "cache"),
}
_MTPLX_DELTA_NORM_ENCODINGS = {"delta", "delta_plus_one", "mlx_delta"}


def validate_gemma4_assistant_pair(base_config: dict, assistant_config: dict) -> None:
    """Validate that a Gemma 4 assistant checkpoint can be merged into a base."""
    base_type = base_config.get("model_type")
    expected = GEMMA4_ASSISTANT_TYPES.get(base_type)
    if expected is None:
        raise ValueError(
            f"Assistant MTP combine requires a gemma4 base model (gemma4 or gemma4_unified), got model_type={base_type!r}"
        )
    if assistant_config.get("model_type") != expected:
        raise ValueError(
            f"Assistant model for a {base_type} base must have model_type {expected!r}, got {assistant_config.get('model_type')!r}"
        )
    if (
        int(
            (assistant_config.get("text_config") or {}).get("num_hidden_layers", 0) or 0
        )
        <= 0
    ):
        raise ValueError(
            "Assistant model config declares no text_config.num_hidden_layers"
        )
    base_hidden = (base_config.get("text_config") or {}).get("hidden_size")
    backbone_hidden = assistant_config.get("backbone_hidden_size")
    if base_hidden and backbone_hidden and base_hidden != backbone_hidden:
        raise ValueError(
            f"Assistant model does not match the base model: backbone_hidden_size={backbone_hidden} "
            f"but the base hidden_size={base_hidden}. Use the assistant checkpoint released for this exact model size."
        )


def combine_gemma4_assistant_mtp(
    output_path: Union[str, Path],
    assistant_path: Union[str, Path],
) -> None:
    """Merge a Gemma 4 assistant checkpoint into a quantized output directory.

    Writes the assistant weights as one extra shard under
    ``language_model.mtp.*`` (kept at their shipped dtype, bf16), merges the
    safetensors index, and embeds the assistant config at
    ``text_config.mtp_assistant_config`` plus ``mtp_num_hidden_layers`` so
    the gemma4 Lightning MTP runtime patch detects and attaches the head at
    load time. The base weights and quantization config are untouched.
    """
    output = Path(output_path)
    assistant = Path(assistant_path)

    with open(output / "config.json") as f:
        config = json.load(f)
    with open(assistant / "config.json") as f:
        assistant_config = json.load(f)
    validate_gemma4_assistant_pair(config, assistant_config)

    # Assistant checkpoints ship as a single file today, but read through
    # the index when present so sharded re-exports keep working.
    index_path = assistant / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = sorted(p.name for p in assistant.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"No safetensors found in assistant model: {assistant}")

    weights: dict = {}
    for shard in shards:
        weights.update(mx.load(str(assistant / shard)))
    mtp_weights = {GEMMA4_ASSISTANT_MTP_PREFIX + k: v for k, v in weights.items()}

    mtp_size = _write_mtp_shard_and_merge_index(output, mtp_weights)

    text_config = config.setdefault("text_config", {})
    text_config["mtp_num_hidden_layers"] = int(
        (assistant_config.get("text_config") or {}).get("num_hidden_layers", 0) or 0
    )
    text_config["mtp_assistant_config"] = assistant_config
    _atomic_write_json(output / "config.json", config)

    logger.info(
        "Merged gemma4 assistant MTP head into %s " "(%d tensors, %.2f GB, source=%s)",
        output.name,
        len(mtp_weights),
        mtp_size / 1e9,
        assistant.name,
    )


# ── Native MTP head donor combine (Qwen3.5/3.6) ─────────────────────────


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically replace a JSON file (tmp write + rename)."""
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, prefix=f"{path.name}.tmp.", delete=False
        ) as tmp:
            # Record the name first so a failed dump still cleans up.
            temp_name = tmp.name
            json.dump(payload, tmp, indent=2)
            tmp.flush()
            # Make the data durable before the rename.
            os.fsync(tmp.fileno())
        Path(temp_name).replace(path)
        temp_name = None
    finally:
        if temp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)


def _write_mtp_shard_and_merge_index(
    output: Path,
    mtp_weights: dict,
    *,
    write_shard: bool = True,
) -> int:
    """Write mtp weights as one extra shard and merge the safetensors index.

    Shared by the gemma4 assistant combine and native MTP imports (the shard
    was renamed into place already when ``write_shard`` is False). The index
    merge is a no-op when the output has no ``model.safetensors.index.json``.
    Returns the tensor byte size.
    """
    if write_shard:
        mx.save_safetensors(
            str(output / GEMMA4_ASSISTANT_MTP_SHARD),
            mtp_weights,
            metadata={"format": "mlx"},
        )
    mtp_size = sum(v.nbytes for v in mtp_weights.values())

    out_index_path = output / "model.safetensors.index.json"
    if out_index_path.exists():
        with open(out_index_path) as f:
            index = json.load(f)
        weight_map = index.setdefault("weight_map", {})
        for key in mtp_weights:
            weight_map[key] = GEMMA4_ASSISTANT_MTP_SHARD
        metadata = index.get("metadata") or {}
        metadata["total_size"] = int(metadata.get("total_size", 0) or 0) + mtp_size
        index["metadata"] = metadata
        _atomic_write_json(out_index_path, index)
    return mtp_size


def _synthesize_mtp_quant_entries(
    donor_quant: dict,
    mtp_key_shards: dict,
    *,
    recipient_prefix: str,
) -> dict:
    """Build per-layer quant entries for modules with explicit ``.scales``."""
    if not isinstance(donor_quant, dict):
        return {}
    donor_global = {
        k: donor_quant[k] for k in ("group_size", "bits", "mode") if k in donor_quant
    }
    quant_entries: dict = {}
    for key in mtp_key_shards:
        if not key.endswith(".scales"):
            continue
        base = key[: -len(".scales")]
        bare_module = _strip_mtp_key_prefix(base)
        if bare_module is None:
            continue
        candidates = (
            base,
            bare_module,
            "language_model." + bare_module,
            "model." + bare_module,
            "model.language_model." + bare_module,
        )
        spec = None
        for candidate in candidates:
            value = donor_quant.get(candidate)
            if isinstance(value, dict):
                spec = value
                break
        if spec is None:
            if not donor_global:
                raise ValueError(
                    "Donor MTP head is quantized but its config declares no "
                    "global quantization parameters"
                )
            spec = donor_global
        quant_entries[recipient_prefix + bare_module] = dict(spec)
    return quant_entries


def _resolve_mtplx_sidecar(model_path: Path, config: dict) -> Optional[Path]:
    """Resolve the MTPLX side-car weights file, or None.

    Follows MTPLX's own resolution order: the config-declared
    ``mlx_lm_extra_tensors.mtp_file`` first, then the conventional
    locations (``mtplx.artifacts.expected_mtp_file``).
    """
    candidates: list[str] = []
    extra = config.get("mlx_lm_extra_tensors")
    if isinstance(extra, dict) and extra.get("mtp_file"):
        candidates.append(str(extra["mtp_file"]))
    candidates += [
        MTPLX_SIDECAR_SHARD,
        "mtp/weights.safetensors",
        GEMMA4_ASSISTANT_MTP_SHARD,
    ]
    for rel in candidates:
        path = model_path / rel
        if path.is_file():
            return path
    return None


def _validate_mtplx_runtime_contract(model_path: Path, config: dict) -> None:
    """Fail-closed check that the export's contract matches oMLX's runtime.

    The contract comes from ``mtplx_runtime.json`` (Forge always writes it),
    with ``config.json -> mtplx_mtp_contract`` as the base layer and the
    MTPLX documented defaults filling anything omitted.
    """
    runtime_path = model_path / MTPLX_RUNTIME_FILE
    if runtime_path.exists():
        with open(runtime_path) as f:
            runtime = json.load(f)
    elif _is_optiq_mtp_sidecar(config) and _mtp_family_token(config):
        # OptiQ ships the stock Qwen MTP head, which uses the MTPLX defaults,
        # without a runtime contract file.
        runtime = {"arch_id": "qwen3-next-mtp"}
    else:
        raise ValueError(f"Missing required runtime contract: {runtime_path}")

    checks: dict = dict(_MTPLX_CONTRACT_DEFAULTS)
    for layer in (config.get("mtplx_mtp_contract"), runtime.get("mtp_contract")):
        if isinstance(layer, dict):
            checks.update({k: layer[k] for k in _MTPLX_CONTRACT_DEFAULTS if k in layer})
    checks["arch_id"] = runtime.get("arch_id")

    for field, allowed in _MTPLX_CONTRACT_ALLOWLIST.items():
        if checks.get(field) not in allowed:
            raise ValueError(
                f"Unsupported MTPLX contract {field}={checks.get(field)!r}; "
                f"oMLX's MTP runtime supports {' / '.join(allowed)}"
            )


def _is_optiq_mtp_sidecar(config: dict) -> bool:
    return str(config.get("mtp_policy") or "").startswith("optiq")


def _mtplx_head_norms_are_zero_centered(config: dict) -> bool:
    """Whether the side-car head stores raw (zero-centered) RMSNorm gammas.

    MTPLX declares this with a ``delta`` norm encoding (same keys as
    ``mtplx.mtp_patch._mtp_norms_are_delta_encoded``). OptiQ copies the
    Hugging Face head unchanged and does not declare it.
    """
    declared = [config.get("mtplx_mtp_norm_encoding"), config.get("mtp_norm_encoding")]
    mtp_quant = config.get("mtplx_mtp_quantization")
    if isinstance(mtp_quant, dict):
        declared += [
            mtp_quant.get("norm_encoding"),
            mtp_quant.get("norm_weight_encoding"),
        ]
    declared = [str(value).strip().lower() for value in declared if value is not None]
    if declared:
        return any(value in _MTPLX_DELTA_NORM_ENCODINGS for value in declared)
    return _is_optiq_mtp_sidecar(config)


def _remap_mtp_weights(
    weights: dict, recipient_prefix: str, *, shift_norms: bool
) -> dict:
    remapped = {}
    for key, value in weights.items():
        bare = _strip_mtp_key_prefix(key)
        if bare is None:
            continue
        if shift_norms and value.ndim == 1 and bare.endswith(_QWEN_MTP_NORM_SUFFIXES):
            value = value + 1.0
        remapped[recipient_prefix + bare] = value
    return remapped


def import_mtplx_sidecar(model_path: Union[str, Path]) -> dict:
    """Import an MTPLX side-car head into the model's checkpoint index.

    Fail-closed on unsupported runtime contracts. Normalizes the side-car
    onto a ``model-mtp.safetensors`` shard (zero-copy rename when the tensor
    keys already match the checkpoint's naming, remapped copy otherwise) so
    the stock mlx-lm/mlx-vlm weight globs and the index-based MTP detection
    see the head with no load-time special casing. mlx_lm only ever opens
    ``model*.safetensors``, which is why pointing the index at the original
    side-car name is not enough. Idempotent: re-running is a no-op.
    """
    output = Path(model_path)
    config = json.loads((output / "config.json").read_text())

    sidecar = _resolve_mtplx_sidecar(output, config)
    if sidecar is None:
        raise ValueError(f"No MTPLX side-car weights found in {output}")
    _validate_mtplx_runtime_contract(output, config)

    audit = config.get("mtplx_mtp_payload_audit")
    if isinstance(audit, dict) and not bool(audit.get("passed", True)):
        raise ValueError("mtplx_mtp_payload_audit.passed is false")

    output_keys = _shard_key_map(output)
    recipient_prefix = (
        "language_model."
        if any(k.startswith("language_model.") for k in output_keys)
        else ""
    )
    shift_norms = _mtplx_head_norms_are_zero_centered(config)
    sidecar_weights = mx.load(str(sidecar))
    mtp_weights = _remap_mtp_weights(
        sidecar_weights, recipient_prefix, shift_norms=shift_norms
    )
    if not mtp_weights:
        raise ValueError(f"No mtp.* tensors found in side-car: {sidecar}")

    index_path = output / "model.safetensors.index.json"
    if index_path.exists():
        indexed = json.loads(index_path.read_text()).get("weight_map") or {}
        if all(key in indexed for key in mtp_weights):
            logger.info("MTPLX side-car already imported into %s", output.name)
            return {"merge_mode": "noop", "mtp_tensors": len(mtp_weights)}

    shard_path = output / GEMMA4_ASSISTANT_MTP_SHARD
    if set(mtp_weights) == set(sidecar_weights) and not shift_norms:
        merge_mode = "rename"
        if sidecar != shard_path:
            sidecar.replace(shard_path)
        mtp_size = _write_mtp_shard_and_merge_index(
            output, mtp_weights, write_shard=False
        )
    else:
        merge_mode = "remap"
        mx.eval(*mtp_weights.values())
        mtp_size = _write_mtp_shard_and_merge_index(output, mtp_weights)
        if sidecar.parent == output and sidecar != shard_path:
            sidecar.replace(sidecar.with_name(sidecar.name + ".orig"))

    donor_quant = (
        config.get("mtplx_mtp_quantization") or config.get("quantization") or {}
    )
    _apply_quant_entries_to_config(
        config,
        _synthesize_mtp_quant_entries(
            donor_quant,
            {k: GEMMA4_ASSISTANT_MTP_SHARD for k in sidecar_weights},
            recipient_prefix=recipient_prefix,
        ),
    )
    _mtp_text_scope(config)["mtp_num_hidden_layers"] = max(
        _mtp_declared_layers(config), 1
    )
    _atomic_write_json(output / "config.json", config)
    logger.info(
        "Imported MTPLX side-car into %s (%s, %d tensors, %.2f GB)",
        output.name,
        merge_mode,
        len(mtp_weights),
        mtp_size / 1e9,
    )
    return {"merge_mode": merge_mode, "mtp_tensors": len(mtp_weights)}


def _file_sha256(path: Path) -> str:
    """Chunked sha256 of a file (tokenizer.json can be tens of MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mtp_family_token(config: dict) -> Optional[str]:
    """Qwen family token ("qwen3_5" / "qwen3_6") for a config, else None."""
    model_type = config.get("model_type") or (config.get("text_config") or {}).get(
        "model_type"
    )
    if not isinstance(model_type, str):
        return None
    for token in ("qwen3_6", "qwen3_5"):
        if model_type.startswith(token):
            return token
    return None


def _mtp_text_scope(config: dict) -> dict:
    """The dict holding the text-model geometry (text_config for VLM wrappers)."""
    text_config = config.get("text_config")
    if isinstance(text_config, dict) and "num_hidden_layers" in text_config:
        return text_config
    return config


_MTP_GEOMETRY_FIELDS = (
    "vocab_size",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "num_experts",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "rms_norm_eps",
    "rope_theta",
)


def _mtp_geometry(config: dict) -> dict:
    """Geometry fields the MTP head build depends on (absent fields kept as
    None so a dense donor cannot pair with a MoE recipient and vice versa)."""
    scope = _mtp_text_scope(config)
    geometry = {field: scope.get(field) for field in _MTP_GEOMETRY_FIELDS}
    if geometry["rope_theta"] is None:
        # VLM-wrapper configs nest it at text_config.rope_parameters.rope_theta.
        rope_params = scope.get("rope_parameters")
        if isinstance(rope_params, dict):
            geometry["rope_theta"] = rope_params.get("rope_theta")
    return geometry


def _mtp_declared_layers(config: dict) -> int:
    """Declared mtp_num_hidden_layers (top level or text_config)."""
    top = int(config.get("mtp_num_hidden_layers", 0) or 0)
    text = int((config.get("text_config") or {}).get("mtp_num_hidden_layers", 0) or 0)
    return max(top, text)


def _read_safetensors_header(sf_path: Path) -> tuple[dict, int]:
    with open(sf_path, "rb") as f:
        hlen = _struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hlen)), 8 + hlen


def _apply_quant_entries_to_config(config: dict, quant_entries: dict) -> None:
    if not quant_entries:
        return
    for section in ("quantization", "quantization_config"):
        section_cfg = config.get(section)
        if isinstance(section_cfg, dict):
            section_cfg.update(quant_entries)


def _shard_key_map(model_dir: Path) -> dict:
    """Map tensor key -> shard filename without loading tensor data."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        return dict(json.loads(index_path.read_text()).get("weight_map") or {})
    key_map: dict = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        header, _ = _read_safetensors_header(shard)
        for key in header:
            if key != "__metadata__":
                key_map[key] = shard.name
    return key_map


_QWEN_MTP_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".pre_fc_norm_hidden.weight",
    ".pre_fc_norm_embedding.weight",
    "mtp.norm.weight",
)


def _checkpoint_has_unsanitized_conv1d(model_dir: Path, key_map: dict) -> bool:
    conv_key = next(
        (k for k in key_map if "conv1d.weight" in k and "mtp." not in k), None
    )
    if conv_key is None:
        return False
    header, _ = _read_safetensors_header(model_dir / key_map[conv_key])
    shape = header.get(conv_key, {}).get("shape") or ()
    return bool(shape) and shape[-1] != 1


def _strip_mtp_key_prefix(key: str) -> Optional[str]:
    """Normalize an mtp tensor key to its bare ``mtp.<rest>`` form."""
    from omlx.utils.model_loading import _MTP_WEIGHT_PREFIXES

    for prefix in _MTP_WEIGHT_PREFIXES:
        if key.startswith(prefix):
            return "mtp." + key[len(prefix) :]
    return None


def validate_mtp_donor_pair(
    recipient_path: Union[str, Path],
    donor_path: Union[str, Path],
) -> None:
    """Validate that a native MTP head can be grafted donor -> recipient."""
    from omlx.utils.model_loading import _checkpoint_has_mtp_weights

    recipient, donor = Path(recipient_path), Path(donor_path)
    recipient_config = json.loads((recipient / "config.json").read_text())
    donor_config = json.loads((donor / "config.json").read_text())

    recipient_family = _mtp_family_token(recipient_config)
    if recipient_family is None:
        raise ValueError(
            f"MTP head combine supports Qwen3.5/Qwen3.6 recipients, got model_type={recipient_config.get('model_type')!r}"
        )
    donor_family = _mtp_family_token(donor_config)
    if donor_family != recipient_family:
        raise ValueError(
            f"Donor model family ({donor_family or donor_config.get('model_type')!r}) does not match the recipient ({recipient_family})"
        )
    if _mtp_declared_layers(donor_config) <= 0 or not _checkpoint_has_mtp_weights(
        donor
    ):
        raise ValueError(
            "Donor model has no MTP head (mtp_num_hidden_layers missing or mtp.* weights stripped)"
        )
    donor_geometry, recipient_geometry = _mtp_geometry(donor_config), _mtp_geometry(
        recipient_config
    )
    for field in _MTP_GEOMETRY_FIELDS:
        if donor_geometry[field] != recipient_geometry[field]:
            raise ValueError(
                f"Donor/recipient geometry mismatch: {field} {donor_geometry[field]} != {recipient_geometry[field]}"
            )
    for tok_path in (recipient / "tokenizer.json", donor / "tokenizer.json"):
        if not tok_path.exists():
            raise ValueError(
                f"Cannot verify tokenizer identity: tokenizer.json missing in {tok_path.parent}"
            )
    if _file_sha256(recipient / "tokenizer.json") != _file_sha256(
        donor / "tokenizer.json"
    ):
        raise ValueError(
            "Donor and recipient tokenizers differ; the MTP head reuses the recipient's embedding and lm_head, so tokenizers must be byte-identical"
        )


def combine_mtp_donor(
    output_path: Union[str, Path],
    donor_path: Union[str, Path],
) -> None:
    """Graft a native Qwen3.5/3.6 MTP head from a donor checkpoint.

    Donor mtp.* tensors are written as one extra shard at their shipped
    dtype: bf16 heads stay bf16 and pre-quantized heads pass through
    packed, with explicit per-layer entries synthesized into the output's
    quantization config (the donor's global bits may differ from the
    recipient's). Head RMSNorm gammas follow the same rule as model
    loading: a raw-HF donor (unsanitized conv1d layout) gets +1 on every
    zero-centered gamma, an MLX-format donor is copied as stored.
    """
    output = Path(output_path)
    donor = Path(donor_path)

    validate_mtp_donor_pair(output, donor)

    with open(output / "config.json") as f:
        config = json.load(f)
    with open(donor / "config.json") as f:
        donor_config = json.load(f)

    donor_key_map = _shard_key_map(donor)
    mtp_key_shards = {
        key: shard
        for key, shard in donor_key_map.items()
        if _strip_mtp_key_prefix(key) is not None
    }
    if not mtp_key_shards:
        raise ValueError(f"No mtp.* tensors found in donor model: {donor}")

    output_keys = _shard_key_map(output)
    recipient_prefix = (
        "language_model."
        if any(k.startswith("language_model.") for k in output_keys)
        else ""
    )
    donor_is_raw_hf = _checkpoint_has_unsanitized_conv1d(donor, donor_key_map)
    mtp_weights: dict = {}
    for shard in sorted(set(mtp_key_shards.values())):
        shard_weights = mx.load(str(donor / shard))
        mtp_weights.update(
            _remap_mtp_weights(
                shard_weights, recipient_prefix, shift_norms=donor_is_raw_hf
            )
        )
        del shard_weights

    mtp_size = _write_mtp_shard_and_merge_index(output, mtp_weights)
    _apply_quant_entries_to_config(
        config,
        _synthesize_mtp_quant_entries(
            donor_config.get("quantization") or {},
            mtp_key_shards,
            recipient_prefix=recipient_prefix,
        ),
    )
    _mtp_text_scope(config)["mtp_num_hidden_layers"] = _mtp_declared_layers(
        donor_config
    )
    _atomic_write_json(output / "config.json", config)

    logger.info(
        "Grafted donor MTP head into %s (%d tensors, %.2f GB, source=%s)",
        output.name,
        len(mtp_weights),
        mtp_size / 1e9,
        donor.name,
    )


def combine_mtp_into_output(
    output_path: Union[str, Path],
    donor_path: Union[str, Path],
) -> None:
    """Merge an MTP head into a quantized output, routed on donor type."""
    donor = Path(donor_path)
    with open(donor / "config.json") as f:
        donor_config = json.load(f)
    if donor_config.get("model_type") in GEMMA4_ASSISTANT_TYPES.values():
        combine_gemma4_assistant_mtp(output_path, donor_path)
    else:
        combine_mtp_donor(output_path, donor_path)


# ── Auto-discovery streaming sanitizer ──────────────────────────────────


class _TrackedTensor:
    """Fake tensor proxy recording shape, dtype, lineage, and transforms without GPU data."""

    __slots__ = (
        "shape",
        "ndim",
        "dtype",
        "sources",
        "transform",
        "axis",
        "recipe",
        "expr",
    )

    def __init__(
        self,
        shape,
        dtype,
        sources=None,
        transform="passthrough",
        axis=None,
        recipe=None,
        expr=None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.sources = sources or []
        self.transform = transform
        self.axis = axis
        self.recipe = list(recipe or [])
        if expr is None and transform == "passthrough" and len(self.sources) == 1:
            expr = ("source", self.sources[0])
        self.expr = expr

    def _clone(self, shape=None, dtype=None, transform=None):
        if self.transform == "nested_unreplayable":
            return self._unreplayable(shape=shape, dtype=dtype)
        new_transform = transform if transform is not None else self.transform
        return _TrackedTensor(
            shape if shape is not None else self.shape,
            dtype if dtype is not None else self.dtype,
            list(self.sources),
            new_transform,
            recipe=list(self.recipe),
            expr=self.expr if new_transform == self.transform else None,
        )

    def _unreplayable(self, shape=None, dtype=None, extra_sources=()):
        """Sticky poison: marks unreplayable lineage so discovery falls back cleanly."""
        sources = list(self.sources)
        sources.extend(s for s in extra_sources if s not in sources)
        return _TrackedTensor(
            shape if shape is not None else self.shape,
            dtype if dtype is not None else self.dtype,
            sources,
            "nested_unreplayable",
        )

    def _binary(self, other, transform):
        if isinstance(other, _TrackedTensor):
            return self._unreplayable(extra_sources=other.sources)
        if transform == "mul":
            if isinstance(other, (int, float)) and self.as_expr() is not None:
                return self._with_recipe(self.shape, "mul", ("mul", float(other)))
            return self._unreplayable()
        return self._clone(transform=transform)

    def __add__(self, other):
        return self._binary(other, "add")

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return self._binary(other, "sub")

    def __mul__(self, other):
        return self._binary(other, "mul")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        return self._binary(other, "div")

    @staticmethod
    def _slice_length(dim, sl):
        return len(range(*sl.indices(dim)))

    @staticmethod
    def _detect_half_split(dim, sl):
        start, stop, step = sl.indices(dim)
        if step != 1 or dim <= 0 or dim % 2 != 0:
            return None
        if len(range(start, stop, step)) != dim // 2:
            return None
        if start == 0:
            return 0
        return 1 if start == dim // 2 else None

    @staticmethod
    def _expand_index(idx, rank):
        if not isinstance(idx, tuple) or Ellipsis not in idx:
            return idx
        explicit = sum(1 for p in idx if p is not Ellipsis and p is not None)
        pad = max(0, rank - explicit)
        expanded: list = []
        seen = False
        for part in idx:
            if part is Ellipsis:
                if seen:
                    raise ValueError("only one Ellipsis allowed in index")
                seen = True
                expanded.extend([slice(None)] * pad)
            else:
                expanded.append(part)
        return tuple(expanded)

    def _with_recipe(
        self, shape, transform, op, axis=None, dtype=None, track_expr=True
    ):
        if self.transform == "nested_unreplayable":
            return self._unreplayable(shape=shape, dtype=dtype)
        expr = self.as_expr() if track_expr else None
        if expr is not None:
            expr = self._wrap_expr_op(expr, op)
        return _TrackedTensor(
            shape,
            self.dtype if dtype is None else dtype,
            list(self.sources),
            transform,
            axis=axis,
            recipe=list(self.recipe) + [op],
            expr=expr,
        )

    @staticmethod
    def _wrap_expr_op(expr, op):
        kind = op[0]
        if kind == "moveaxis":
            return ("moveaxis", op[1], op[2], expr)
        if kind in ("reshape", "slice", "transpose", "astype", "expand_dims", "mul"):
            return (kind, op[1], expr)
        return None

    def as_expr(self):
        if self.expr is not None:
            return self.expr
        if self.recipe and len(self.sources) == 1:
            expr = ("source", self.sources[0])
            for op in self.recipe:
                expr = self._wrap_expr_op(expr, op)
                if expr is None:
                    return None
            return expr
        if self.transform == "passthrough" and len(self.sources) == 1:
            return ("source", self.sources[0])
        if self.transform in ("stack", "concatenate"):
            axis = self.axis if self.axis is not None else 0
            return (self.transform, axis, [("source", src) for src in self.sources])
        return None

    @staticmethod
    def _normalize_expand_axes(axis, ndim):
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        out_ndim = ndim + len(axes)
        normalized = []
        for ax in axes:
            ax = ax + out_ndim if ax < 0 else ax
            if ax < 0 or ax >= out_ndim:
                raise ValueError(f"axis {ax} is out of bounds for expand_dims")
            normalized.append(ax)
        if len(set(normalized)) != len(normalized):
            raise ValueError("repeated axis in expand_dims")
        return tuple(sorted(normalized))

    def expand_dims(self, axis):
        axes = self._normalize_expand_axes(axis, self.ndim)
        axis_set = set(axes)
        src_i = 0
        new_shape = []
        for i in range(self.ndim + len(axes)):
            if i in axis_set:
                new_shape.append(1)
            else:
                new_shape.append(self.shape[src_i])
                src_i += 1
        return self._with_recipe(
            tuple(new_shape),
            "expand_dims",
            ("expand_dims", axes),
            axis=axes[0] if len(axes) == 1 else axes,
        )

    def _split_tensor(self, shape, axis, idx_n, total, sl):
        if self.as_expr() is None:
            return self._unreplayable(shape=shape)
        return _TrackedTensor(
            shape,
            self.dtype,
            list(self.sources),
            f"split_{idx_n}_{total}",
            axis=axis,
            recipe=list(self.recipe) + [("slice", sl)],
        )

    def __getitem__(self, idx):
        new_shape = list(self.shape)
        idx = self._expand_index(idx, len(new_shape))
        if isinstance(idx, tuple):
            result_shape, axis, split_info = [], 0, None
            for part in idx:
                if part is None:
                    result_shape.append(1)
                elif isinstance(part, slice):
                    if axis < len(new_shape):
                        dim = new_shape[axis]
                        result_shape.append(self._slice_length(dim, part))
                        half = self._detect_half_split(dim, part)
                        if half is not None:
                            split_info = (axis, half, 2)
                        axis += 1
                    else:
                        result_shape.append(1)
                elif axis < len(new_shape):
                    axis += 1
            result_shape.extend(new_shape[axis:])
            if split_info is not None:
                ax, idx_n, total = split_info
                return self._split_tensor(result_shape, ax, idx_n, total, idx)
            return self._with_recipe(result_shape, "slice", ("slice", idx))
        if isinstance(idx, slice):
            dim = new_shape[0] if new_shape else 0
            length = self._slice_length(dim, idx) if dim > 0 else 0
            half = self._detect_half_split(dim, idx) if dim > 0 else None
            shape = [length] + new_shape[1:] if new_shape else []
            if half is not None:
                return self._split_tensor(shape, 0, half, 2, idx)
            return self._with_recipe(shape, "slice", ("slice", idx))
        return self._with_recipe(
            new_shape[1:] if new_shape else self.shape, "slice", ("slice", idx)
        )

    def reshape(self, *new_shape):
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            new_shape = tuple(new_shape[0])
        total = self.size
        resolved, unknown_idx, known_prod = [], -1, 1
        for i, d in enumerate(new_shape):
            if d == -1:
                unknown_idx = i
                resolved.append(-1)
            else:
                resolved.append(d)
                known_prod *= d
        if unknown_idx >= 0 and known_prod > 0:
            resolved[unknown_idx] = total // known_prod
        shape = tuple(resolved)
        return self._with_recipe(shape, "reshape", ("reshape", shape), track_expr=False)

    def squeeze(self, axis=None):
        if axis is None:
            axes = {i for i, d in enumerate(self.shape) if d == 1}
        else:
            raw = (axis,) if isinstance(axis, int) else axis
            axes = {a % self.ndim for a in raw}
            if any(self.shape[a] != 1 for a in axes):
                raise ValueError("cannot squeeze an axis whose size is not 1")
        return self.reshape(tuple(d for i, d in enumerate(self.shape) if i not in axes))

    def astype(self, dtype):
        return self._with_recipe(
            self.shape, "astype", ("astype", dtype), dtype=dtype, track_expr=False
        )

    def moveaxis(self, src_ax, dst_ax):
        if src_ax < 0:
            src_ax %= self.ndim
        if dst_ax < 0:
            dst_ax %= self.ndim
        dims = list(range(self.ndim))
        dims.insert(dst_ax, dims.pop(src_ax))
        new_shape = tuple(self.shape[d] for d in dims)
        if self.transform == "nested_unreplayable":
            return self._unreplayable(shape=new_shape)
        op = ("moveaxis", src_ax, dst_ax)
        if len(self.sources) > 1:
            expr = self.as_expr()
            expr = self._wrap_expr_op(expr, op) if expr is not None else None
            if expr is None:
                return self._unreplayable(shape=new_shape)
            return _TrackedTensor(
                new_shape, self.dtype, list(self.sources), "expr", expr=expr
            )
        return _TrackedTensor(
            new_shape,
            self.dtype,
            list(self.sources),
            f"moveaxis_{src_ax}_{dst_ax}",
            recipe=list(self.recipe) + [op],
        )

    def transpose(self, *axes):
        if not axes:
            axes_list = list(reversed(range(self.ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (list, tuple)):
            axes_list = list(axes[0])
        else:
            axes_list = list(axes)
        axes_list = [a % self.ndim if a < 0 else a for a in axes_list]
        new_shape = tuple(self.shape[a] for a in axes_list)
        if self.transform == "nested_unreplayable" or self.as_expr() is None:
            return self._unreplayable(shape=new_shape)
        return self._with_recipe(
            new_shape,
            "transpose_" + "_".join(str(a) for a in axes_list),
            ("transpose", tuple(axes_list)),
            track_expr=False,
        )

    def swapaxes(self, axis1, axis2):
        axes_list = list(range(self.ndim))
        a1 = axis1 % self.ndim if axis1 < 0 else axis1
        a2 = axis2 % self.ndim if axis2 < 0 else axis2
        axes_list[a1], axes_list[a2] = axes_list[a2], axes_list[a1]
        return self.transpose(axes_list)

    @property
    def T(self):
        return self.transpose()

    @property
    def size(self):
        return math.prod(self.shape)


_FP8_WEIGHT_DTYPES = frozenset(("F8_E4M3", "F8_E5M2", "I8"))


def _block_dequant_fp8(weight_raw, scale_raw, w_dtype, s_dtype):
    """Block-scaled dequant of a single FP8/I8 weight+scale pair to BF16."""
    if weight_raw.ndim == 3 and scale_raw.ndim == 3:
        # Fused expert stacks (Hy4-flash experts.gate_up_proj) carry one scale
        # grid per expert; dequantize one expert at a time.
        return mx.stack(
            [
                _block_dequant_fp8(weight_raw[e], scale_raw[e], w_dtype, s_dtype)
                for e in range(weight_raw.shape[0])
            ]
        )
    # MXFP8 checkpoints (e.g. MiniMax-M3) save the e8m0 shared exponents
    # with safetensors dtype U8: fp8 weight, one scale byte per 32 columns.
    # Those bytes are exponents, not linear scales. Float-typed scales
    # (DeepSeek block-128 weight_scale_inv) stay linear.
    e8m0 = s_dtype == "F8_E8M0" or (
        s_dtype in ("U8", "UINT8")
        and w_dtype in ("F8_E4M3", "F8_E5M2")
        and scale_raw.ndim == 2
        and weight_raw.shape[-1] == scale_raw.shape[-1] * 32
    )
    if e8m0:
        scale = mx.power(mx.array(2.0), scale_raw.astype(mx.float32) - 127.0)
    else:
        scale = scale_raw

    if w_dtype in ("F8_E4M3", "F8_E5M2"):
        weight = mx.from_fp8(weight_raw, dtype=mx.bfloat16)
    else:
        weight = weight_raw.astype(mx.bfloat16)

    m, n = weight.shape
    sm, sn = scale.shape
    if sm == 0 or sn == 0:
        raise ValueError(f"degenerate scale shape {scale.shape}")

    def _infer_block(dim: int, blocks: int) -> int | None:
        if dim % blocks == 0:
            return dim // blocks
        for block in (128, 64, 32, 256, 16, 8):
            if (dim + block - 1) // block == blocks:
                return block
        return None

    bs_row = _infer_block(m, sm)
    bs_col = _infer_block(n, sn)
    if bs_row is None or bs_col is None:
        raise ValueError(
            f"weight shape ({m},{n}) not divisible by scale shape ({sm},{sn})"
        )

    target_m = sm * bs_row
    target_n = sn * bs_col
    pad_bottom = max(0, target_m - m)
    pad_side = max(0, target_n - n)
    if pad_bottom or pad_side:
        weight = mx.pad(weight, ((0, pad_bottom), (0, pad_side)))
    if bs_row > 1:
        weight = weight.reshape(sm, bs_row, sn, bs_col)
        weight = (weight * scale[:, None, :, None]).reshape(target_m, target_n)
    else:
        weight = weight.reshape(m, sn, bs_col)
        weight = (weight * scale[:, :, None]).reshape(m, target_n)
    if pad_bottom or pad_side:
        weight = weight[:m, :n]

    weight = weight.astype(mx.bfloat16)
    mx.eval(weight)
    return weight


# Discovery swaps mlx.core functions process-wide. Serialize it so an
# overlapping run cannot save another run's stand-ins as the originals.
_SANITIZE_DISCOVERY_LOCK = threading.RLock()


def _discover_sanitize_plan(sanitize_fn, lazy_index):
    """Run sanitize on _TrackedTensors to discover the key mapping and
    transforms without materializing any real data.

    Returns a dict: output_key -> {sources, transform, shape, axis}
    or None if discovery fails.
    """
    with _SANITIZE_DISCOVERY_LOCK:
        return _discover_sanitize_plan_locked(sanitize_fn, lazy_index)


def _discover_sanitize_plan_locked(sanitize_fn, lazy_index):
    import mlx.core as mx

    # Build tracked dict mirroring the lazy index (logical view hides scale
    # keys and reports FP8 weights as BF16 so sanitize won't call from_fp8)
    tracked = {}
    initial_meta = {}
    if hasattr(lazy_index, "logical_metadata"):
        logical = lazy_index.logical_metadata()
        for k, (shape, dtype) in logical.items():
            tracked[k] = _TrackedTensor(shape, dtype, sources=[k])
            initial_meta[k] = (tuple(shape), dtype)
    else:
        for k in lazy_index._index:
            meta = lazy_index._index[k]
            shape, dtype = meta[4], meta[5]
            tracked[k] = _TrackedTensor(shape, dtype, sources=[k])
            initial_meta[k] = (tuple(shape), dtype)

    # Monkey-patch mx ops to work on tracked tensors
    _orig = {
        "stack": mx.stack,
        "concatenate": mx.concatenate,
        "split": mx.split,
        "eval": mx.eval,
        "clear_cache": mx.clear_cache,
        "synchronize": mx.synchronize,
        "moveaxis": mx.moveaxis,
        "transpose": mx.transpose,
        "swapaxes": mx.swapaxes,
        "expand_dims": mx.expand_dims,
        "contiguous": mx.contiguous,
        "from_fp8": mx.from_fp8,
        "pad": mx.pad,
        "issubdtype": mx.issubdtype,
    }

    def _is_plain_source(tensor):
        return (
            isinstance(tensor, _TrackedTensor)
            and tensor.transform == "passthrough"
            and not tensor.recipe
            and len(tensor.sources) == 1
        )

    def _fake_combine(op_kind, tensors, axis, orig_fn):
        if not (tensors and isinstance(tensors[0], _TrackedTensor)):
            return orig_fn(tensors, axis=axis)
        base = list(tensors[0].shape)
        all_src = [src for t in tensors for src in t.sources]
        if op_kind == "stack":
            axis = axis + len(base) + 1 if axis < 0 else axis
            new_shape = base[:axis] + [len(tensors)] + base[axis:]
        else:
            axis = axis + len(base) if axis < 0 else axis
            base[axis] = sum(t.shape[axis] for t in tensors)
            new_shape = base
        if not all(_is_plain_source(t) for t in tensors):
            exprs = [t.as_expr() for t in tensors]
            if any(expr is None for expr in exprs):
                return _TrackedTensor(
                    new_shape, tensors[0].dtype, all_src, "nested_unreplayable"
                )
            return _TrackedTensor(
                new_shape,
                tensors[0].dtype,
                all_src,
                "expr",
                axis=axis,
                expr=(op_kind, axis, exprs),
            )
        return _TrackedTensor(new_shape, tensors[0].dtype, all_src, op_kind, axis=axis)

    def _fake_stack(tensors, axis=0):
        return _fake_combine("stack", tensors, axis, _orig["stack"])

    def _fake_concatenate(tensors, axis=0):
        return _fake_combine("concatenate", tensors, axis, _orig["concatenate"])

    def _fake_split(tensor, indices_or_sections, axis=0):
        if not isinstance(tensor, _TrackedTensor):
            return _orig["split"](tensor, indices_or_sections, axis=axis)
        if isinstance(indices_or_sections, int):
            n = indices_or_sections
            sz = tensor.shape[axis] // n
            parts = []
            for i in range(n):
                sh = list(tensor.shape)
                sh[axis] = sz
                parts.append(
                    tensor._unreplayable(shape=sh)
                    if tensor.transform == "nested_unreplayable"
                    else _TrackedTensor(
                        sh,
                        tensor.dtype,
                        list(tensor.sources),
                        f"split_{i}_{n}",
                        axis=axis,
                    )
                )
            return parts
        axis %= tensor.ndim
        bounds = [0, *indices_or_sections, tensor.shape[axis]]
        return [
            tensor[(slice(None),) * axis + (slice(s, e),)]
            for s, e in zip(bounds, bounds[1:])
        ]

    def _fake_moveaxis(tensor, src_ax, dst_ax):
        return (
            tensor.moveaxis(src_ax, dst_ax)
            if isinstance(tensor, _TrackedTensor)
            else _orig["moveaxis"](tensor, src_ax, dst_ax)
        )

    def _fake_transpose(tensor, axes=None):
        if isinstance(tensor, _TrackedTensor):
            return tensor.transpose(
                tuple(reversed(range(tensor.ndim)) if axes is None else axes)
            )
        return _orig["transpose"](tensor, axes=axes)

    def _fake_swapaxes(tensor, axis1, axis2):
        return (
            tensor.swapaxes(axis1, axis2)
            if isinstance(tensor, _TrackedTensor)
            else _orig["swapaxes"](tensor, axis1, axis2)
        )

    def _fake_expand_dims(tensor, axis, **kwargs):
        return (
            tensor.expand_dims(axis)
            if isinstance(tensor, _TrackedTensor)
            else _orig["expand_dims"](tensor, axis=axis, **kwargs)
        )

    def _fake_contiguous(tensor, *args, **kwargs):
        return (
            tensor
            if isinstance(tensor, _TrackedTensor)
            else _orig["contiguous"](tensor, *args, **kwargs)
        )

    def _noop(*a, **kw):
        pass

    _SF_ALIAS = {
        "BF16": mx.bfloat16,
        "F16": mx.float16,
        "F32": mx.float32,
        "F64": mx.float32,
        "F8_E4M3": mx.float16,
        "F8_E5M2": mx.float16,
        "F8_E8M0": mx.uint8,
        "I8": mx.int8,
        "I16": mx.int16,
        "I32": mx.int32,
        "I64": mx.int64,
        "U8": mx.uint8,
        "U16": mx.uint16,
        "U32": mx.uint32,
        "U64": mx.uint64,
        "BOOL": mx.bool_,
    }

    def _fake_issubdtype(dtype, category):
        return _orig["issubdtype"](
            _SF_ALIAS.get(dtype.upper(), dtype) if isinstance(dtype, str) else dtype,
            category,
        )

    def _fake_from_fp8(x, dtype=None, **kw):
        if isinstance(x, _TrackedTensor):
            return x._unreplayable(dtype=dtype or x.dtype)
        return _orig["from_fp8"](x, dtype=dtype, **kw)

    def _fake_pad(x, pad_width, **kw):
        if not isinstance(x, _TrackedTensor):
            return _orig["pad"](x, pad_width, **kw)
        new_shape = []
        for i, d in enumerate(x.shape):
            if i < len(pad_width):
                lo, hi = (
                    pad_width[i]
                    if isinstance(pad_width[i], (tuple, list))
                    else (pad_width[i], pad_width[i])
                )
                new_shape.append(d + lo + hi)
            else:
                new_shape.append(d)
        return x._unreplayable(shape=new_shape)

    patches = {
        "stack": _fake_stack,
        "concatenate": _fake_concatenate,
        "split": _fake_split,
        "eval": _noop,
        "clear_cache": _noop,
        "synchronize": _noop,
        "moveaxis": _fake_moveaxis,
        "transpose": _fake_transpose,
        "swapaxes": _fake_swapaxes,
        "expand_dims": _fake_expand_dims,
        "contiguous": _fake_contiguous,
        "from_fp8": _fake_from_fp8,
        "pad": _fake_pad,
        "issubdtype": _fake_issubdtype,
    }
    for name, fn in patches.items():
        setattr(mx, name, fn)

    try:
        result = sanitize_fn(tracked)
    finally:
        for name, fn in _orig.items():
            setattr(mx, name, fn)

    _REPLAYABLE_PREFIXES = (
        "passthrough",
        "literal",
        "stack",
        "concatenate",
        "add",
        "transpose_",
        "moveaxis_",
        "split_",
        "slice",
        "reshape",
        "astype",
        "expand_dims",
        "mul",
        "expr",
    )
    plan = {}
    for k, v in result.items():
        if not isinstance(v, _TrackedTensor):
            plan[k] = {
                "sources": [],
                "transform": "literal",
                "shape": getattr(v, "shape", ()),
                "axis": None,
                "value": v,
            }
            continue
        t = v.transform
        if not any(t == p or t.startswith(p) for p in _REPLAYABLE_PREFIXES):
            raise ValueError(
                f"non-replayable transform {t!r} for {k!r} — falling back to eager sanitize"
            )
        if t not in ("stack", "concatenate", "expr") and len(v.sources) != 1:
            raise ValueError(
                f"single-source transform {t!r} has {len(v.sources)} sources for {k!r} — falling back to eager sanitize"
            )
        entry = {
            "sources": v.sources,
            "transform": t,
            "shape": v.shape,
            "axis": v.axis,
            "recipe": list(v.recipe),
        }
        if t == "expr":
            if v.expr is None:
                raise ValueError(
                    f"missing replay expression for {k!r} — falling back to eager sanitize"
                )
            entry["expr"] = v.expr
        if v.recipe:
            if len(v.sources) != 1:
                raise ValueError(
                    f"recipe with non-trivial sources for {k!r} — falling back to eager sanitize"
                )
        elif t in ("reshape", "astype"):
            src_meta = initial_meta.get(v.sources[0]) if len(v.sources) == 1 else None
            if src_meta is None:
                raise ValueError(
                    f"{t} with non-trivial sources for {k!r} — falling back to eager sanitize"
                )
            if t == "astype" and tuple(v.shape) != src_meta[0]:
                raise ValueError(
                    f"astype after a shape-changing op for {k!r} — falling back to eager sanitize"
                )
            if t == "reshape" and v.dtype != src_meta[1]:
                raise ValueError(
                    f"reshape after a dtype-changing op for {k!r} — falling back to eager sanitize"
                )
        if t == "astype":
            entry["dtype"] = v.dtype
        plan[k] = entry

    return plan


class _DiscoveredPlan:
    """Dict-like wrapper that materializes tensors one at a time using
    a plan discovered by _discover_sanitize_plan. Supports chunked
    stacking for huge MoE expert tensors."""

    _STACK_CHUNK = 16  # experts per chunk during materialization

    def __init__(self, plan, lazy_index):
        self._plan = plan  # output_key -> {sources, transform, ...}
        self._lazy = lazy_index
        self._cache = {}  # output_key -> mx.array (for multi-consumer sources)

    def keys(self):
        return self._plan.keys()

    def __len__(self):
        return len(self._plan)

    def __contains__(self, k):
        return k in self._plan

    def __iter__(self):
        return iter(self._plan)

    def items(self):
        # Yield (key, shape_proxy) for the quantize loop shape inspection
        class _SP:
            __slots__ = ("shape", "ndim")

            def __init__(self, sh):
                self.shape = tuple(sh)
                self.ndim = len(self.shape)

        return ((k, _SP(info["shape"])) for k, info in self._plan.items())

    def nbytes(self):
        return self._lazy.nbytes()

    def plan_shape(self, key):
        """Logical output shape for a planned key without materializing."""
        return tuple(self._plan[key]["shape"])

    def source_quant_info(self, key):
        """Common pre-quantized source metadata for an output key, or None.

        Only meaningful for transforms that preserve the packed layout
        (passthrough, stack, single-source reshape, an even split off the
        packed axis) where every source is the same passthrough-capable
        format.
        """
        info = self._plan.get(key)
        if info is None or not hasattr(self._lazy, "source_quant_info"):
            return None
        transform = info["transform"]
        sources = info["sources"]
        recipe = info.get("recipe") or []
        if not sources:
            return None
        if recipe and not (
            transform == "reshape" and len(recipe) == 1 and recipe[0][0] == "reshape"
        ):
            return None
        if (
            transform not in ("passthrough", "stack")
            and not (transform == "reshape" and len(sources) == 1)
            and not self._packed_split(info)
        ):
            return None
        first = self._lazy.source_quant_info(sources[0])
        if first is None:
            return None
        for src in sources[1:]:
            if self._lazy.source_quant_info(src) != first:
                return None
        return first

    @staticmethod
    def _packed_split(info):
        """(part, parts, axis) of an even split that keeps the packed axis."""
        parts = info["transform"].split("_")
        if len(parts) != 3 or parts[0] != "split" or len(info["sources"]) != 1:
            return None
        axis = info.get("axis") or 0
        ndim = len(info["shape"])
        if axis < 0:
            axis += ndim
        # Rows split cleanly; the last axis holds the packed values.
        if axis >= ndim - 1:
            return None
        return int(parts[1]), int(parts[2]), axis

    def _chunked_stack(self, items, load_fn, axis):
        partials = []
        chunk = self._STACK_CHUNK
        for base in range(0, len(items), chunk):
            stk = mx.stack(
                [load_fn(item) for item in items[base : base + chunk]], axis=axis
            )
            mx.eval(stk)
            mx.clear_cache()
            partials.append(stk)
        if len(partials) == 1:
            return partials[0]
        result = mx.concatenate(partials, axis=axis)
        mx.eval(result)
        mx.clear_cache()
        return result

    @staticmethod
    def _split_contiguous(arr, parts: int, part: int, axis: int):
        chunk = mx.contiguous(mx.split(arr, parts, axis=axis)[part])
        mx.eval(chunk)
        return chunk

    def pop_packed(self, key):
        """Materialize a pre-quantized output tensor in mlx packed form."""
        info = self._plan.pop(key)
        transform, sources = info["transform"], info["sources"]

        if transform == "passthrough":
            return self._lazy._load_packed(sources[0])
        if transform == "reshape":
            w, s = self._lazy._load_packed(sources[0])
            lead = tuple(info["shape"][:-1])
            return mx.reshape(w, lead + (-1,)), mx.reshape(s, lead + (-1,))
        split = self._packed_split(info)
        if split is not None:
            part, parts, axis = split
            w, s = self._lazy._load_packed(sources[0])
            return (
                self._split_contiguous(w, parts, part, axis),
                self._split_contiguous(s, parts, part, axis),
            )
        if transform == "stack":
            axis = info.get("axis", 0)
            chunk = self._STACK_CHUNK
            w_parts, s_parts = [], []
            for base in range(0, len(sources), chunk):
                pairs = [
                    self._lazy._load_packed(src) for src in sources[base : base + chunk]
                ]
                w_stk = mx.stack([p[0] for p in pairs], axis=axis)
                s_stk = mx.stack([p[1] for p in pairs], axis=axis)
                mx.eval(w_stk, s_stk)
                mx.clear_cache()
                w_parts.append(w_stk)
                s_parts.append(s_stk)
            if len(w_parts) == 1:
                return w_parts[0], s_parts[0]
            w_res = mx.concatenate(w_parts, axis=axis)
            s_res = mx.concatenate(s_parts, axis=axis)
            mx.eval(w_res, s_res)
            mx.clear_cache()
            return w_res, s_res

        raise ValueError(f"cannot materialize packed {key!r}: transform={transform}")

    def _materialize_source(self, src_key):
        """Load a single source tensor from the lazy index."""
        virtual = getattr(self._lazy, "_virtual", None)
        if virtual and src_key in virtual:
            return self._lazy.materialize_virtual(src_key)
        if hasattr(self._lazy, "_fp8_pairs") and src_key in self._lazy._fp8_pairs:
            return self._lazy._dequant_one(src_key)
        if src_key not in self._lazy._index:
            raise KeyError(f"source tensor {src_key!r} not in lazy index")
        arr = self._lazy._load_raw(src_key)
        mx.eval(arr)
        return arr

    @staticmethod
    def _apply_op(arr, op):
        kind = op[0]
        if kind == "reshape":
            return mx.reshape(arr, op[1])
        if kind == "slice":
            return arr[op[1]]
        if kind == "transpose":
            return mx.transpose(arr, axes=op[1])
        if kind == "moveaxis":
            return mx.moveaxis(arr, op[1], op[2])
        if kind == "astype":
            return arr.astype(op[1])
        if kind == "expand_dims":
            return mx.expand_dims(arr, axis=op[1])
        if kind == "mul":
            return arr * op[1]
        raise ValueError(f"unsupported replay op: {kind}")

    @classmethod
    def _apply_recipe(cls, arr, recipe):
        for op in recipe:
            arr = cls._apply_op(arr, op)
        mx.eval(arr)
        return arr

    def _materialize_expr(self, expr):
        kind = expr[0]
        if kind == "source":
            return self._materialize_source(expr[1])
        if kind == "stack":
            return self._chunked_stack(expr[2], self._materialize_expr, expr[1])
        if kind == "concatenate":
            parts = [self._materialize_expr(c) for c in expr[2]]
            result = mx.concatenate(parts, axis=expr[1])
            mx.eval(result)
            mx.clear_cache()
            return result
        if kind == "moveaxis":
            arr = self._materialize_expr(expr[3])
            result = mx.moveaxis(arr, expr[1], expr[2])
            mx.eval(result)
            return result
        if kind in ("reshape", "slice", "transpose", "expand_dims", "astype", "mul"):
            result = self._apply_op(self._materialize_expr(expr[2]), expr[:2])
            mx.eval(result)
            return result
        raise ValueError(f"unsupported replay expression op: {kind}")

    def pop(self, key, *default):
        if key not in self._plan:
            if default:
                return default[0]
            raise KeyError(key)

        info = self._plan.pop(key)
        transform, sources, recipe = (
            info["transform"],
            info["sources"],
            info.get("recipe") or [],
        )

        if transform == "literal":
            return info["value"]
        if transform == "expr":
            return self._materialize_expr(info["expr"])
        if recipe and len(sources) == 1:
            return self._apply_recipe(self._materialize_source(sources[0]), recipe)
        if transform == "passthrough" and sources:
            return self._materialize_source(sources[0])
        if transform == "stack":
            return self._chunked_stack(
                sources, self._materialize_source, info.get("axis", 0)
            )
        if transform == "concatenate":
            parts = [self._materialize_source(src) for src in sources]
            result = mx.concatenate(parts, axis=info.get("axis", 0))
            mx.eval(result)
            mx.clear_cache()
            return result
        if transform == "add":
            return self._materialize_source(sources[0]) + 1.0
        if transform == "reshape":
            return mx.reshape(self._materialize_source(sources[0]), info["shape"])
        if transform == "astype":
            return self._materialize_source(sources[0]).astype(info["dtype"])
        if transform.startswith("transpose_"):
            axes = [int(a) for a in transform.split("_")[1:]]
            return mx.transpose(self._materialize_source(sources[0]), axes=axes)
        if transform.startswith("moveaxis_"):
            _, s_ax, d_ax = transform.split("_")
            return mx.moveaxis(
                self._materialize_source(sources[0]), int(s_ax), int(d_ax)
            )
        if "split_" in transform:
            parts = transform.split("_")
            arr = self._materialize_source(sources[0])
            if len(parts) == 3:
                result = self._split_contiguous(
                    arr, int(parts[2]), int(parts[1]), info.get("axis", 0)
                )
                del arr
                mx.clear_cache()
                return result
            return arr
        if transform == "slice":
            raise ValueError(
                f"cannot replay arbitrary slice for {key!r} — discovery should fall back to eager sanitize"
            )
        raise ValueError(
            f"cannot materialize {key!r}: transform={transform}, no sources"
        )


def _is_qat_unquantized_config(qc) -> bool:
    """Return True if qc is a QAT training config with full-precision weights.

    Gemma 4 QAT configs carry quant_type (e.g. "q4_0") recording the training
    regime but store weights in bfloat16 — no quant_method means no actual
    weight quantization has been applied.
    """
    return (
        isinstance(qc, dict)
        and qc.get("quant_type") == "q4_0"
        and "quant_method" not in qc
    )


def validate_quantizable(config: dict) -> bool:
    """Check if a model config indicates it can be quantized.

    Models with 'quantization' key (mlx-lm quantized) are excluded.
    Models with 'quantization_config' are excluded UNLESS they are native FP8
    or MXFP8 (e.g. MiniMax, DeepSeek) source models whose floating-point
    weights can be reconstructed from their block scales, or QAT-trained models
    (e.g. Google Gemma 4 QAT variants) whose
    quantization_config records training-time settings but whose weights are
    stored in full precision (bfloat16/float16).
    """
    if config.get("model_type") == "deepseek_v41" and "omlx_deepseek_v41" in config:
        return False
    if "quantization" in config:
        return False
    if "quantization_config" in config:
        qc = config["quantization_config"]
        if isinstance(qc, dict):
            quant_method = str(qc.get("quant_method", "")).lower()
            # Native FP8/MXFP8 sources retain floating-point weight semantics.
            # _LazyTensorIndex reconstructs them from weight+scale pairs before
            # applying the requested oQ/oQe format.
            if quant_method in _NATIVE_FLOAT8_QUANT_METHODS:
                return True
            # compressed-tensors float-quantized (e.g. Laguna FP8) is the same
            # situation with a different container: fp8 weights + block scales
            # that the lazy index dequantizes on the fly.
            if quant_method == "compressed-tensors":
                group = qc.get("config_groups", {}).get("group_0", {})
                fmt = qc.get("format") or group.get("format")
                if fmt == "float-quantized":
                    return True
            # QAT models record training-time quant_type but weights are fp16/bf16
            if _is_qat_unquantized_config(qc):
                return True
            # Muse Spark NVFP4 experts pass through; the rest is BF16.
            if _is_muse_spark_modelopt_nvfp4(config):
                return True
            # Inkling 2 releases declare their native experts as ModelOpt NVFP4.
            if inkling2_layout.is_inkling2(config) and quant_method == "modelopt":
                return True
        return False
    return True


def _sensitivity_lm_config_override(
    config: dict, model_path: str | Path | None = None
) -> dict | None:
    """Include MiMo sidecars and bypass unsupported QAT metadata during calibration."""
    if model_path is not None and config.get("model_type") in {
        "mimo_v2",
        "mimo_v2_flash",
    }:
        sidecar = Path(model_path) / "mtp" / "model_mtp.safetensors"
        if sidecar.is_file():
            return {"omlx_mtp_sidecar": str(sidecar)}
    for qc in (
        config.get("quantization_config"),
        config.get("text_config", {}).get("quantization_config"),
    ):
        if _is_qat_unquantized_config(qc):
            return {"quantization_config": None}
    return None


def make_predicate(config: dict, oq_level: int = 4) -> Callable:
    """Create a quant_predicate closure for mlx-lm's quantize_model."""

    def predicate(path: str, module) -> bool | dict:
        return universal_quant_predicate(path, module, config, oq_level)

    return predicate


def _estimate_mtp_donor_bytes(source: Path, config: dict, donor: Path) -> int:
    donor_config = json.loads((donor / "config.json").read_text())
    assistant = donor_config.get("model_type") in GEMMA4_ASSISTANT_TYPES.values()
    if assistant:
        validate_gemma4_assistant_pair(config, donor_config)
    else:
        validate_mtp_donor_pair(source, donor)
    mapping = _shard_key_map(donor)
    if not assistant:
        mapping = {
            key: shard for key, shard in mapping.items() if _strip_mtp_key_prefix(key)
        }
    if not mapping:
        raise ValueError(f"No MTP tensors found in donor model: {donor}")
    index = _LazyTensorIndex({donor / shard for shard in mapping.values()})._index
    return sum(index[key][3] - index[key][2] for key in mapping)


def estimate_bpw_and_size(
    model_path: str,
    oq_level: float,
    group_size: int = 64,
    preserve_mtp: bool = False,
    preserve_ngram_table: bool = False,
    *,
    text_only: bool = False,
    dtype: str = "bfloat16",
    mtp_assistant_model_path: str = "",
) -> dict:
    """Calculate precise effective bpw and output size by scanning actual tensors.

    Applies the universal predicate to each tensor to determine its bit width,
    then computes weighted average bpw and estimated output size.

    Args:
        model_path: Path to source model directory.
        preserve_mtp: When True, mtp.* tensors are kept (counted toward
            output size) instead of being skipped. Mirrors the matching
            argument in ``quantize_oq_streaming``.
        preserve_ngram_table: Price DeepSeek V4.1 Engram tables at their
            source bytes, as ``quantize_oq_streaming`` stores them.
        oq_level: Target oQ level (base bits).
        group_size: Quantization group size.
        text_only: Omit vision and audio tensors from the output.
        dtype: Output dtype used by the streaming exporter.
        mtp_assistant_model_path: Add the donor head's stored bytes to the
            output size. Effective bpw describes the weights priced by oQ.

    Returns:
        Dict with effective_bpw, output_size_bytes, output_size_formatted.
    """
    source = Path(model_path)
    config = source_config(source)

    if dtype not in OQ_DTYPES:
        raise ValueError(f"Invalid dtype {dtype!r}. Must be one of {OQ_DTYPES}")
    _validate_oq_dtype_for_model(config, dtype)
    ernie5_5_oq.check_level(config, oq_level)
    mistral_large5_oq.check_level(config, oq_level)
    oq_level, keep_routed_up = mistral_large5_oq.plan_level(config, oq_level)
    if text_only and decision_kind(source, config) == "d3":
        raise ValueError("Decision 3.0 requires its vision encoder")

    weight_files = _source_weight_files(source)
    if not weight_files:
        return {
            "effective_bpw": float(oq_level),
            "output_size_bytes": 0,
            "output_size_formatted": "?",
        }

    if preserve_mtp:
        from omlx.utils.model_loading import _checkpoint_has_mtp_weights

        if not _checkpoint_has_mtp_weights(source):
            preserve_mtp = False

    donor_bytes = 0
    if mtp_assistant_model_path:
        if preserve_mtp:
            raise ValueError(
                "Preserving MTP and combining an MTP head are mutually exclusive"
            )
        donor_bytes = _estimate_mtp_donor_bytes(
            source, config, Path(mtp_assistant_model_path)
        )

    if config.get("model_type") == "deepseek_v41":
        from .patches.deepseek_v41.oq import source_budget

        _validate_v41_oq_settings(oq_level, dtype, group_size)
        if text_only:
            raise ValueError("V4.1 oQ export currently preserves the vision encoder")
        if "omlx_deepseek_v41" in config:
            raise ValueError("V4.1 quantization requires the original checkpoint")
        mapping = json.loads((source / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        budget = source_budget(
            source,
            config,
            mapping,
            preserve_mtp=preserve_mtp,
            engram_bits=None if preserve_ngram_table else _offload_table_bits(oq_level),
        )
        remaining = budget["remaining_weights"]
        # Allocations below oQ4 are not known until calibration. Quote their
        # budget ceiling rather than assuming original FP4 expert bytes pass.
        remaining_bytes = remaining["tensor_bytes"]
        if oq_level < 4:
            remaining_bytes = math.ceil(
                remaining["logical_parameters"] * _OQ_BPW_TARGETS[oq_level][1] / 8
            )
        total = remaining_bytes + budget["engram"]["tensor_bytes"]
        parameters = (
            remaining["logical_parameters"] + budget["engram"]["logical_parameters"]
        )
        # Retain the existing conservative workspace multiplier, but do not
        # count the SSD-offloaded Engram table as resident model weights.
        streaming_peak = int(remaining["tensor_bytes"] * 1.5) + 5 * 1024**3
        return {
            "effective_bpw": total * 8 / max(parameters, 1),
            "output_size_bytes": total,
            "output_size_formatted": format_bytes(total, decimals=1),
            "estimate_basis": (
                "calibration_budget_ceiling" if oq_level < 4 else "source_precision"
            ),
            "engram_size_bytes": budget["engram"]["tensor_bytes"],
            "remaining_size_bytes": remaining_bytes,
            "memory_streaming_bytes": streaming_peak,
            "memory_streaming_formatted": format_bytes(streaming_peak, decimals=1),
        }

    # Header-only scan: shapes/dtypes come from the safetensors headers, so
    # checkpoints with dtypes mx.load rejects (F8_E8M0 block scales) still
    # estimate. The logical view hides .scale companions and reports
    # pre-quantized weights at their unpacked logical shape.
    idx = _LazyTensorIndex(
        weight_files,
        allow_mxfp8_scale_inv_passthrough=(
            _uses_minimax_mxfp8_scale_inv_source(config)
        ),
        config=config,
    )
    logical = idx.logical_metadata()

    # Price on post-sanitize names when a streaming sanitize plan is
    # discoverable — the quantization loop itself decides on those names.
    # Some checkpoints store quantizable tensors under source names the
    # predicate cannot see (inkling's ``experts.w13_weight`` has no
    # ``.weight`` suffix and fuses gate+up), which priced ~97% of the
    # model as fp16 passthrough (15.8 bpw for a 4-bit run). Falls back to
    # the raw header names when discovery is unavailable.
    plan_view = None
    cast_predicate = None
    try:
        _sanitize_fn = _build_model_sanitizer(
            config,
            text_only=text_only,
            model_path=source,
            preserve_mtp=preserve_mtp,
        )
        if _sanitize_fn is not None:
            cast_predicate = getattr(_sanitize_fn, "_omlx_cast_predicate", None)
            _plan = _discover_sanitize_plan(_sanitize_fn, idx)
            if _plan:
                plan_view = _DiscoveredPlan(_plan, idx)
    except Exception as e:
        logger.debug("bpw estimate: sanitize-plan discovery unavailable: %s", e)

    if plan_view is not None:
        planned_logical = {}
        for out_name, info in plan_view._plan.items():
            if info.get("transform") == "literal":
                continue
            shape = tuple(info.get("shape") or ())
            tensor_dtype = info.get("dtype")
            sources = info.get("sources") or []
            if tensor_dtype is None and len(sources) == 1:
                src_meta = logical.get(sources[0])
                if src_meta is not None:
                    tensor_dtype = src_meta[1]
            planned_logical[out_name] = (shape, tensor_dtype)
        if planned_logical:
            logical = planned_logical

    def _source_quant_info(name):
        if plan_view is not None:
            return plan_view.source_quant_info(name)
        return idx.source_quant_info(name)

    nextn_prefixes = _nextn_weight_prefixes_from_config(config)
    logical = {
        name: meta
        for name, meta in logical.items()
        if not _should_skip_tensor(name, preserve_mtp, text_only=text_only)
        and (preserve_mtp or not name.startswith(nextn_prefixes))
    }

    named_shapes = {}
    for name, (shape, _dtype) in logical.items():
        norm = _normalize_quant_path(name)
        if name == f"{norm}.weight" and len(shape) >= 2:
            named_shapes[norm] = tuple(shape)

    # Match quantize_oq_streaming: the budget-plan flag must be set BEFORE
    # any predicate evaluation so the fixed-override floors here agree with
    # the per-tensor pricing loop below (the flag changes which predicate
    # branch answers).
    config["_oq_use_budget_plan"] = oq_level in _OQ_BPW_TARGETS
    fixed_overrides = _collect_fixed_overrides(
        named_shapes, _source_quant_info, config, oq_level, group_size
    )

    _level_targets = _bpw_targets_for_level(oq_level)
    if _level_targets is not None:
        tc = config.get("text_config", {})
        num_layers = config.get("num_hidden_layers") or tc.get("num_hidden_layers", 32)
        config["_oq_sensitivity_map"] = {
            str(i): (
                0.05
                if i < num_layers // 8 or i >= 7 * num_layers // 8
                else (0.02 if i < num_layers // 4 or i >= 3 * num_layers // 4 else 0.01)
            )
            for i in range(num_layers)
        }
        plan = _build_quant_plan(
            _budgeted_shapes(named_shapes, config),
            config,
            oq_level,
            target_bpw=_level_targets[0],
            hard_cap_bpw=_level_targets[1],
            fixed_overrides=fixed_overrides,
        )
        config["_oq_boost_map"] = plan.boost_map
    else:
        config["_oq_boost_map"] = {}
    if keep_routed_up:
        config["_oq_boost_map"].update(
            mistral_large5_oq.routed_up_formats(named_shapes)
        )

    total_params = total_weighted_bits = total_output_bytes = 0
    for name, (shape, _dtype) in logical.items():
        n_elements = math.prod(shape)
        total_params += n_elements
        bits, gs, mode = (
            _get_predicate_bits(name, config, oq_level, group_size)
            if _should_quantize_tensor(name, shape)
            else (None, None, None)
        )
        src_info = _source_quant_info(name) if bits is not None else None
        if src_info is not None and bits >= src_info["bits"]:
            rows = n_elements // max(shape[-1], 1)
            n_groups = shape[-1] // src_info["group_size"]
            tensor_bytes = (n_elements * src_info["bits"] + 7) // 8 + rows * n_groups
        elif bits is not None and shape[-1] % gs == 0:
            tensor_bytes = _tensor_quantized_bytes(shape, bits, gs, mode)
        else:
            cast = cast_predicate is None or cast_predicate(name)
            fp32 = (
                _oq_media_output_is_fp32(name, dtype == "float16")
                if cast
                else _dtype is not None and _dtype in ("F32", mx.float32)
            )
            tensor_bytes = n_elements * (4 if fp32 else 2)
        total_output_bytes += tensor_bytes
        total_weighted_bits += tensor_bytes * 8

    for k in ("_oq_use_budget_plan", "_oq_boost_map", "_oq_sensitivity_map"):
        config.pop(k, None)

    effective_bpw = total_weighted_bits / max(total_params, 1)

    # Fractional-level correction: the expert down_proj boost is not
    # visible in pre-sanitize scans of fused layouts (gate_up_proj-style
    # tensors don't have a .weight suffix). After sanitize, down_proj is
    # ~31% of routed expert params, so each boost bit adds roughly this
    # much effective bpw. When the scan DID see the down tensors the boost
    # is already priced by the plan, so the correction would double-count.
    _down_boost = _LEVEL_EXPERT_DOWN_BOOST.get(oq_level)
    if _down_boost:
        _down_visible = any(
            _is_routed_expert(p) and any(s in p for s in ("down_proj", "w2"))
            for p in named_shapes
        )
        if not _down_visible:
            effective_bpw += 0.3 * _down_boost
            total_output_bytes = int(effective_bpw * total_params / 8)

    total_output_bytes += donor_bytes
    source_total = sum(sf.stat().st_size for sf in _source_weight_files(source))
    streaming_peak = int(source_total * 1.5) + 5 * 1024**3

    return {
        "effective_bpw": round(effective_bpw, 2),
        "output_size_bytes": total_output_bytes,
        "output_size_formatted": format_bytes(total_output_bytes, decimals=1),
        "memory_streaming_bytes": streaming_peak,
        "memory_streaming_formatted": format_bytes(streaming_peak, decimals=1),
    }


def estimate_memory(source_size_bytes: int) -> dict:
    """Estimate peak memory for quantization.

    This is a rough estimate used before precise calculation is available.
    The /api/oq/estimate endpoint provides precise values per tensor.

    Streaming: source (mmap) + 5GB output buffer + sanitize overhead
    """
    peak = source_size_bytes + 6 * 1024**3
    return {"peak_bytes": peak, "peak_formatted": format_bytes(peak, decimals=1)}


def _emit_progress(
    callback,
    phase: str,
    pct: float,
    detail: str = "",
    meta: dict[str, Any] | None = None,
) -> None:
    """Emit progress while preserving the older two-argument callback API."""
    if callback is None:
        return
    try:
        callback(phase, pct, detail, meta or {})
    except TypeError:
        callback(phase, pct)


def _system_available_memory_bytes() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def _metal_available_memory_bytes() -> int:
    try:
        info = mx.device_info()
        max_working_set = int(info.get("max_recommended_working_set_size", 0) or 0)
    except Exception:
        max_working_set = 0
    if max_working_set <= 0:
        return 0
    try:
        active = int(mx.get_active_memory()) + int(mx.get_cache_memory())
    except Exception:
        active = 0
    return max(0, max_working_set - active)


def source_config(model_path: str | Path) -> dict:
    """Return the source's config.json, or the one a Mistral Large 5 release implies."""
    source = Path(model_path)
    if not (source / "config.json").exists():
        release = mistral_large5_oq.release_config(source)
        if release is not None:
            return dict(release)
    with open(source / "config.json") as f:
        loaded = json.load(f)
        return dict(loaded)


def _is_inkling2_dir(path: str | Path) -> bool:
    try:
        config = json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return inkling2_layout.is_inkling2(config)


def _source_weight_files(model_path: str | Path) -> list[Path]:
    source = Path(model_path)
    index_path = source / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            shards = {source / name for name in json.load(f)["weight_map"].values()}
    else:
        shards = set(source.glob("*.safetensors"))
    files = sorted(f for f in shards if f.name not in DECISION_SIDECAR_WEIGHTS)
    if inkling2_layout.has_bundled_draft(source) and _is_inkling2_dir(source):
        files = [f for f in files if not inkling2_layout.is_draft_file(f)]
    sidecar = source / "mtp" / "model_mtp.safetensors"
    if sidecar.is_file():
        config = json.loads((source / "config.json").read_text())
        if config.get("model_type") in {"mimo_v2", "mimo_v2_flash"}:
            files.append(sidecar)
    return files


def _checkpoint_storage_bytes(weight_files) -> int:
    """Return the complete on-disk size of checkpoint weight shards.

    Calibration loads native quantization metadata such as FP8 block scales
    alongside the visible model weights.  Using the logical tensor index size
    undercounts those hidden scale tensors, so memory admission must use the
    complete safetensors storage footprint instead.
    """
    total = 0
    for path in weight_files:
        try:
            total += int(Path(path).stat().st_size)
        except OSError:
            continue
    return total


def _calibration_resident_checkpoint_bytes(
    model_path: str | Path,
    config: dict,
) -> int:
    """Estimate checkpoint bytes touched by calibration model forwards.

    Ordinary architectures retain the historical complete-file accounting.
    Qwen4-Exp calibration reads PLE rows through SSD mmap and its manual text
    layer walk invokes neither the vision tower nor the ordinary ``lm_head``.
    Safetensors headers and every other tensor remain charged to the model.
    """
    weight_files = _source_weight_files(model_path)
    checkpoint_bytes = _checkpoint_storage_bytes(weight_files)
    if not _is_qwen4_exp_config(config):
        return checkpoint_bytes

    deferred_bytes = 0
    for path in weight_files:
        try:
            with path.open("rb") as file:
                raw_size = file.read(8)
                if len(raw_size) != 8:
                    continue
                header_size = _struct.unpack("<Q", raw_size)[0]
                header = json.loads(file.read(header_size))
        except (OSError, ValueError, _struct.error):
            # Failure to classify a file stays conservative: charge it all.
            continue
        for tensor_name, metadata in header.items():
            if tensor_name == "__metadata__":
                continue
            if not (
                _is_qwen4_exp_ngram_embedding_tensor(tensor_name, config)
                or _is_vision_tensor(tensor_name)
                or tensor_name.endswith("lm_head.weight")
            ):
                continue
            try:
                start, end = metadata["data_offsets"]
                deferred_bytes += max(0, int(end) - int(start))
            except (KeyError, TypeError, ValueError):
                continue
    return max(0, checkpoint_bytes - deferred_bytes)


def _calibration_memory_budget(
    checkpoint_bytes: int = 0,
    *,
    fallback_system_bytes: int = 0,
    model_fraction: float = _MAX_MODEL_RAM_FRACTION,
) -> dict[str, int | bool]:
    """Return the live memory budget for full-model calibration forwards.

    Apple Silicon uses unified memory, but Metal exposes a recommended working
    set that can be smaller than physical RAM. The safe capacity is therefore
    the smaller positive value of live system memory and remaining Metal
    working-set memory. A proportional 25% reserve scales down to 16/32 GiB
    machines without imposing a fixed reserve that would reject every model.
    """
    system_available = _system_available_memory_bytes()
    metal_available = _metal_available_memory_bytes()
    candidates = [value for value in (system_available, metal_available) if value > 0]
    capacity = min(candidates) if candidates else max(0, int(fallback_system_bytes))
    model_limit = int(capacity * model_fraction)
    checkpoint_bytes = max(0, int(checkpoint_bytes))
    return {
        "system_available_bytes": int(system_available),
        "metal_available_bytes": int(metal_available),
        "capacity_bytes": int(capacity),
        "model_limit_bytes": int(model_limit),
        "reserve_bytes": max(0, int(capacity) - int(model_limit)),
        "checkpoint_bytes": checkpoint_bytes,
        "requires_proxy": checkpoint_bytes > model_limit,
    }


def _nested_config_int(config: dict, keys: tuple[str, ...], default: int = 0) -> int:
    text_config = config.get("text_config", {})
    for source in (config, text_config if isinstance(text_config, dict) else {}):
        for key in keys:
            value = source.get(key)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return int(default)


def _oqe_calibration_batch_plan(
    config: dict,
    *,
    requested_samples: int,
    seq_length: int,
    model_bytes: int = 0,
) -> dict[str, Any]:
    """Choose an oQe calibration micro-batch from live memory and model shape."""
    hidden_size = _nested_config_int(
        config,
        ("hidden_size", "model_dim", "n_embd", "d_model"),
        default=4096,
    )
    num_experts = _nested_config_int(
        config,
        ("num_local_experts", "num_experts", "n_routed_experts"),
        default=0,
    )
    top_k = _nested_config_int(
        config,
        ("top_k_experts", "num_experts_per_tok", "moe_top_k", "top_k"),
        default=1,
    )
    route_factor = max(1, top_k if num_experts > 0 else 1)
    sample_bytes = max(1, int(seq_length) * max(1, hidden_size) * 4 * route_factor)

    # Gemma 4 E2B/E4B keeps two additional activation families alive during
    # its layer walk: the projected per-layer inputs and the K/V tensors that
    # the tail layers reuse.  The generic hidden-state estimate misses both
    # and can choose a micro-batch that exhausts unified memory once oQe uses
    # the real Gemma 4 forward contract.  Account for the persistent bf16/fp16
    # state here without changing batch sizing for dense 26B/31B variants.
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    model_type = str(
        text_config.get("model_type") or config.get("model_type") or ""
    ).lower()
    num_hidden_layers = _nested_config_int(
        config, ("num_hidden_layers", "n_layers", "num_layers"), default=0
    )
    num_kv_shared_layers = _nested_config_int(
        config, ("num_kv_shared_layers",), default=0
    )
    per_layer_input_size = _nested_config_int(
        config, ("hidden_size_per_layer_input",), default=0
    )
    gemma4_state_bytes = 0
    if model_type.startswith("gemma4") and (
        num_kv_shared_layers > 0 or per_layer_input_size > 0
    ):
        persistent_width = max(0, num_hidden_layers) * max(0, per_layer_input_size)
        non_shared = max(0, num_hidden_layers - num_kv_shared_layers)
        num_kv_heads = _nested_config_int(config, ("num_key_value_heads",), default=1)
        head_dim = _nested_config_int(config, ("head_dim",), default=0)
        global_head_dim = _nested_config_int(
            config, ("global_head_dim",), default=head_dim
        )
        layer_types = text_config.get("layer_types")
        if not isinstance(layer_types, list):
            layer_types = config.get("layer_types")
        kv_head_dims = (
            sum(
                global_head_dim if lt == "full_attention" else head_dim
                for lt in layer_types[:non_shared]
            )
            if isinstance(layer_types, list) and len(layer_types) >= non_shared
            else non_shared * max(head_dim, global_head_dim)
        )
        persistent_width += 2 * max(1, num_kv_heads) * max(0, kv_head_dims)
        gemma4_state_bytes = max(1, int(seq_length)) * max(0, persistent_width) * 2
        sample_bytes += gemma4_state_bytes

    system_available = _system_available_memory_bytes()
    metal_available = _metal_available_memory_bytes()
    live_available = min(
        (b for b in (system_available, metal_available) if b > 0), default=0
    )
    model_bytes = max(0, int(model_bytes))
    remaining_available = max(0, live_available - model_bytes)
    capture_budget = (
        min(768 * 1024**2, remaining_available // 100)
        if live_available > 0
        else 256 * 1024**2
    )
    micro_batch_size = max(
        1,
        min(
            int(requested_samples),
            capture_budget // sample_bytes,
            16 if num_experts > 0 else 32,
        ),
    )
    return {
        "micro_batch_size": int(micro_batch_size),
        "estimated_sample_bytes": int(sample_bytes),
        "capture_budget_bytes": int(capture_budget),
        "system_available_bytes": int(system_available),
        "metal_available_bytes": int(metal_available),
        "live_available_bytes": int(live_available),
        "model_bytes": int(model_bytes),
        "remaining_available_bytes": int(remaining_available),
        "fits_one_sample": bool(
            live_available <= 0 or remaining_available >= sample_bytes
        ),
        "hidden_size": int(hidden_size),
        "num_experts": int(num_experts),
        "top_k": int(top_k),
        "gemma4_state_bytes": int(gemma4_state_bytes),
        "num_hidden_layers": int(num_hidden_layers),
        "num_kv_shared_layers": int(num_kv_shared_layers),
        "per_layer_input_size": int(per_layer_input_size),
    }


_MAX_SHARD_BYTES = 5_000_000_000

_SKIP_QUANT_PATTERNS = (
    "layernorm",
    "rmsnorm",
    "norm.weight",
    "norm.bias",
    "ln_",
    "layer_norm",
)


def _should_skip_tensor(
    name: str, preserve_mtp: bool = False, *, text_only: bool = False
) -> bool:
    return (not preserve_mtp and _is_mtp_tensor(name)) or (
        text_only and (_is_vision_tensor(name) or _is_audio_tensor(name))
    )


def _is_mtp_tensor(name: str) -> bool:
    """Return True iff the tensor key belongs to an MTP head.

    Hy4's DFly2 drafter is ``model.dfly_layers.*`` in the checkpoint and
    ``language_model.dfly.*`` after sanitize.
    """
    return (
        name.startswith(("mtp.", "mtp_layers."))
        or ".mtp." in name
        or ".dfly." in name
        or ".dfly_layers." in name
    )


def _source_has_nextn_tensors(keys, config: dict) -> bool:
    """True iff the checkpoint stores its MTP head as extra decoder layers.

    DeepSeek-V3-style checkpoints (GLM-5.2 among them) keep the MTP layers
    as ``model.layers.<num_hidden_layers + i>.*`` rather than ``mtp.*``;
    the model patch's sanitize remaps them, so for preservation purposes
    they count as MTP tensors even though ``_is_mtp_tensor`` (which sees
    post-sanitize names) doesn't match them.
    """
    from omlx.utils.model_loading import _nextn_weight_prefixes_from_config

    prefixes = _nextn_weight_prefixes_from_config(config)
    return any(k.startswith(prefixes) for k in keys)


def _normalize_mtp_in_config(config: dict) -> None:
    """Zero out MTP layer counts in the output config (in place).

    Used when preserve_mtp is False so the resulting quantized model
    presents itself as MTP-free. Without this, the source config's
    mtp_num_hidden_layers / num_nextn_predict_layers values would survive
    while the actual mtp.* tensors are stripped, producing the
    "Missing N parameters" load error we hit on Qwen3.5-27B.
    """
    for key in (
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
        "dfly_num_hidden_layers",
    ):
        if key in config and config[key]:
            config[key] = 0
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict):
        for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
            if key in text_cfg and text_cfg[key]:
                text_cfg[key] = 0
        text_cfg.pop("mtp_config", None)
    # Inkling nests the declaration under a top-level mtp_config block.
    if isinstance(config.get("mtp_config"), dict):
        config.pop("mtp_config", None)
    # DeepSeek-V4-Flash-0731 uses these fields as the embedded-DSpark
    # discriminator. Leaving them behind after mtp.* tensors are stripped
    # would make the shared Lightning MTP toggle select a missing drafter.
    for key in (
        "dspark_block_size",
        "dspark_noise_token_id",
        "dspark_target_layer_ids",
        "dspark_markov_rank",
        "n_mtp_layers",
    ):
        config.pop(key, None)


def _normalize_text_only_in_config(config: dict) -> None:
    """Drop multimodal metadata from a text-only output config (in place).

    Same rationale as :func:`_normalize_mtp_in_config`: a text-only
    conversion strips the vision / audio / speech tensors, so the output
    config must not keep advertising modalities whose weights are gone.

    Covers several spellings because families differ. Most VLMs nest a
    ``vision_config``, while MiMo V2.5 instead carries a top-level
    ``vision_model_type`` and ``processor_config``, which earlier revisions
    of this list did not remove.
    """
    for key in (
        "vision_config",
        "vision_model_type",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "audio_config",
        "audio_token_id",
        "boa_token_id",
        "eoa_token_id",
        "eoa_token_index",
        "processor_config",
    ):
        config.pop(key, None)


def _should_quantize_tensor(name: str, shape: tuple) -> bool:
    """Check if a tensor should be quantized based on name and shape."""
    if not name.endswith(".weight"):
        # Only module weights are quantizable. 2D plain parameters (e.g.
        # DeepSeek V4 hyper-connection fn/base tables, compressor.ape)
        # must pass through untouched — emitting weight/scales pairs for
        # them would corrupt the checkpoint.
        return False
    if len(shape) < 2:
        return False
    name_lower = name.lower()
    if any(p in name_lower for p in _SKIP_QUANT_PATTERNS):
        return False
    if name.endswith(".bias"):
        return False
    return True


def _oq_media_output_is_fp32(name: str, fp16: bool) -> bool:
    return fp16 and (_is_vision_tensor(name) or _is_audio_tensor(name))


def _cast_passthrough_tensor(tensor_name: str, w_mx, target_dtype):
    """Cast an unquantized output tensor to its storage dtype."""
    if not mx.issubdtype(w_mx.dtype, mx.floating):
        return w_mx

    if _oq_media_output_is_fp32(tensor_name, target_dtype == mx.float16):
        if w_mx.dtype != mx.float32:
            return w_mx.astype(mx.float32)
        return w_mx

    if w_mx.dtype != target_dtype:
        return w_mx.astype(target_dtype)
    return w_mx


def _sanitize_uses_zero_arg_super(model_cls) -> bool:
    """Return whether any ``sanitize`` in the model's MRO calls ``super()``.

    Zero-argument ``super()`` compiles to a ``__class__`` closure cell, so the
    cell is a reliable marker without running the method.
    """
    for klass in getattr(model_cls, "__mro__", ()):
        method = klass.__dict__.get("sanitize")
        method = getattr(method, "__func__", method)
        code = getattr(method, "__code__", None)
        if code is not None and "__class__" in code.co_freevars:
            return True
    return False


def _apply_optional_patch(module_path: str, fn_name: str, label: str) -> bool:
    try:
        mod = importlib.import_module(module_path)
        getattr(mod, fn_name)()
        return True
    except Exception as patch_err:
        logger.warning("%s not applied: %s", label, patch_err)
        return False


def _build_model_sanitizer(
    config: dict,
    text_only: bool = False,
    *,
    model_path: str | Path | None = None,
    preserve_mtp: bool = False,
):
    """Build a sanitize function from the model class."""
    from omlx.utils.model_loading import normalize_qwen35_text_config

    normalize_qwen35_text_config(config)
    if _is_muse_spark(config):
        return muse_spark_layout.sanitizer(config, text_only=text_only)
    if inkling2_layout.is_inkling2(config):
        return inkling2_layout.sanitizer(config, text_only=text_only)
    if config.get("model_type") == "flint":
        from mlx_vlm.models.flint import Model, ModelConfig

        return Model(ModelConfig.from_dict(config)).sanitize
    if config.get("model_type") == "ernie5_5_moe":
        return ernie5_5_oq.sanitizer(config)
    if config.get("model_type") == mistral_large5_oq.MODEL_TYPE:
        return mistral_large5_oq.sanitizer(config, text_only=text_only)
    architectures = config.get("architectures", [])
    model_type = str(config.get("model_type", "")).lower().replace("-", "_")
    mlx_lm_text_only = model_type in MLX_LM_TEXT_ONLY_MODEL_TYPES
    is_vlm = (
        any("ForConditionalGeneration" in a for a in architectures)
        or _has_vision_subconfig(config)
        or model_type in VLM_NATIVE_TEXT_MODEL_TYPES
    ) and not (
        mlx_lm_text_only
        or (
            text_only
            and model_type
            not in ("glm5_next", *_HY_V4_MODEL_TYPES, *QWEN4_EXP_MODEL_TYPES)
        )
    )

    if _is_qwen4_exp_config(config):
        try:
            if model_path is not None:
                _configure_qwen4_exp_quantization_runtime(
                    model_path, config, preserve_mtp=preserve_mtp
                )
            else:
                from omlx.patches.mlx_vlm_qwen4_exp_compat import (
                    apply_mlx_vlm_qwen4_exp_compat_patch,
                )

                apply_mlx_vlm_qwen4_exp_compat_patch()
        except Exception as patch_err:
            logger.warning("Qwen4-Exp quantization patch not applied: %s", patch_err)

    _VLM_COMPAT_PATCHES = (
        (
            {"minimax_m3", "minimax_m3_vl"},
            "omlx.patches.mlx_vlm_minimax_m3_compat",
            "apply_mlx_vlm_minimax_m3_compat_patch",
        ),
        (
            {"inkling", "inkling_mm_model"},
            "omlx.patches.mlx_vlm_inkling_compat",
            "apply_mlx_vlm_inkling_compat_patch",
        ),
        (
            {"muse_glimmer"},
            "omlx.patches.mlx_vlm_muse_glimmer_compat",
            "apply_mlx_vlm_muse_glimmer_compat_patch",
        ),
        (set(_HY_V4_MODEL_TYPES), "omlx.patches.hy_v4", "apply_patch"),
        (
            {"glm5_next"},
            "omlx.patches.mlx_vlm_glm5_next_compat",
            "apply_mlx_vlm_glm5_next_compat_patch",
        ),
    )

    if is_vlm:
        try:
            raw_mt = config.get("model_type")
            text_cfg = config.get("text_config")
            text_mt = text_cfg.get("model_type") if isinstance(text_cfg, dict) else None
            for types_set, mod_path, fn_name in _VLM_COMPAT_PATCHES:
                if raw_mt in types_set or text_mt in types_set:
                    _apply_optional_patch(
                        mod_path, fn_name, "mlx-vlm compatibility patch"
                    )
            if raw_mt == "glm5_next" and preserve_mtp:
                try:
                    from omlx.patches.mlx_vlm_mtp import glm5_next_vlm_runtime

                    glm5_next_vlm_runtime.apply()
                except Exception as patch_err:
                    logger.warning(
                        "mlx-vlm compatibility patch not applied: %s", patch_err
                    )

            from mlx_vlm.utils import get_model_and_args, sanitize_weights

            _apply_optional_patch(
                "omlx.patches.mlx_vlm_mtp",
                "apply_mlx_vlm_mtp_patch",
                "mlx-vlm MTP patch",
            )
            _apply_optional_patch(
                "omlx.patches.qwen3_6_nested_visual",
                "apply_qwen3_6_nested_visual_patch",
                "qwen3_6 nested-visual patch",
            )

            model_module, _ = get_model_and_args(config)
            model_config = model_module.ModelConfig.from_dict(config)
            if isinstance(model_config.vision_config, dict):
                model_config.vision_config = model_module.VisionConfig.from_dict(
                    model_config.vision_config
                )
            if isinstance(model_config.text_config, dict):
                model_config.text_config = model_module.TextConfig.from_dict(
                    model_config.text_config
                )
            audio_config = getattr(model_config, "audio_config", None)
            if isinstance(audio_config, dict) and hasattr(model_module, "AudioConfig"):
                model_config.audio_config = model_module.AudioConfig.from_dict(
                    audio_config
                )
            vision_config, text_config = (
                model_config.vision_config,
                model_config.text_config,
            )

            has_audio = config.get("audio_config") is not None
            _AUDIO_SENTINEL = object() if has_audio else None
            has_vision = config.get("vision_config") is not None
            sanitize_uses_super = _sanitize_uses_zero_arg_super(model_module.Model)

            def _vlm_sanitize(weights):
                class _Proxy:
                    audio_tower = _AUDIO_SENTINEL
                    embed_audio = _AUDIO_SENTINEL
                    _omlx_preserve_qwen4_ple_for_quantization = True

                    def __getattr__(self, name):
                        attr = getattr(model_module.Model, name)
                        return (
                            attr.__get__(self, type(self)) if callable(attr) else attr
                        )

                proxy_cls = (
                    type(
                        "_ModelProxy",
                        (_Proxy, model_module.Model),
                        {"__init__": lambda self: None},
                    )
                    if sanitize_uses_super
                    else _Proxy
                )
                proxy = proxy_cls()
                proxy.config = model_config
                if has_vision:
                    proxy.vision_tower = proxy.embed_vision = object()
                if model_type == "diffusion_gemma":
                    proxy.model = SimpleNamespace(
                        encoder=SimpleNamespace(
                            vision_tower=object() if has_vision else None
                        )
                    )
                _lm_proxy = SimpleNamespace(args=text_config)
                if model_type == "glm5_next":
                    _lm_proxy.model = SimpleNamespace(
                        layers=[
                            SimpleNamespace(self_attn=SimpleNamespace(embed_q=None))
                            for _ in range(text_config.num_hidden_layers)
                        ]
                    )
                    _lm_proxy.sanitize = (
                        lambda weights: model_module.LanguageModel.sanitize(
                            _lm_proxy, weights
                        )
                    )
                    proxy.vision_model = SimpleNamespace(
                        sanitize=lambda weights: model_module.VisionModel.sanitize(
                            weights
                        )
                    )
                proxy.language_model = _lm_proxy
                _san = model_module.Model.sanitize
                _san_argc = getattr(getattr(_san, "__code__", None), "co_argcount", 2)
                w = _san(proxy, weights) if _san_argc >= 2 else _san(weights)

                vision_cls = getattr(model_module, "VisionModel", None)
                if vision_cls is not None and model_type != "glm5_next":
                    w = sanitize_weights(vision_cls, w, vision_config)
                language_cls = getattr(model_module, "LanguageModel", None)
                if language_cls is not None and model_type != "glm5_next":
                    w = sanitize_weights(language_cls, w, text_config)
                return w

            if model_type == "glm5_next":
                from mlx_vlm.models.glm5_next.language import glm5_next_cast_predicate

                _vlm_sanitize._omlx_cast_predicate = glm5_next_cast_predicate
            elif model_type in _HY_V4_MODEL_TYPES:
                _vlm_sanitize._omlx_cast_predicate = model_module.cast_predicate
            elif model_type in ("minimax_m3", "minimax_m3_vl"):
                language_cls = getattr(model_module, "LanguageModel", None)
                language = sys.modules.get(getattr(language_cls, "__module__", ""))
                predicate = getattr(language, "cast_predicate", None)
                if predicate is not None:
                    _vlm_sanitize._omlx_cast_predicate = predicate

            logger.info(
                f"Using mlx-vlm full sanitize chain for "
                f"{model_module.Model.__name__} "
                f"(preserves vision{', audio' if has_audio else ''} weights)"
            )
            return _vlm_sanitize
        except Exception as e:
            logger.warning(f"mlx-vlm sanitizer not available for a VLM config: {e}")

    try:
        raw_mt = str(config.get("model_type", ""))
        _LM_PATCHES = (
            (
                raw_mt == "glm_moe_dsa",
                "omlx.patches.glm_moe_dsa",
                "apply_glm_moe_dsa_patch",
                "glm_moe_dsa patch",
            ),
            (
                raw_mt.startswith("deepseek_v4"),
                "omlx.patches.deepseek_v4",
                "apply_deepseek_v4_patch",
                "deepseek_v4 base patch",
            ),
            (
                raw_mt == "laguna",
                "omlx.patches.laguna",
                "apply_laguna_patch",
                "laguna patch",
            ),
            (
                raw_mt in {"mimo_v2", "mimo_v2_flash"},
                "omlx.patches.mimo_v2",
                "apply_mimo_v2_patch",
                "mimo_v2 patch",
            ),
            (
                raw_mt == "bailing_hybrid",
                "omlx.patches.bailing_hybrid",
                "apply_bailing_hybrid_patch",
                "bailing_hybrid patch",
            ),
        )
        for cond, mod_path, fn_name, label in _LM_PATCHES:
            if cond:
                _apply_optional_patch(mod_path, fn_name, label)
        if raw_mt == "hy_v3":
            try:
                from omlx.patches.hy_v3 import apply_hy_v3_patch
                from omlx.utils.model_loading import normalize_hy_v3_rope_config

                normalize_hy_v3_rope_config(config)
                apply_hy_v3_patch()
            except Exception as patch_err:
                logger.warning(f"hy_v3 patch not applied: {patch_err}")

        _have_mtp_patch = _apply_optional_patch(
            "omlx.patches.mlx_lm_mtp", "apply_mlx_lm_mtp_patch", "mlx-lm MTP patch"
        )
        model_class, model_args_class = _get_classes(config)
        args = model_args_class.from_dict(config)

        if _have_mtp_patch:
            from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active

            prev_active = is_mtp_active()
            try:
                set_mtp_active(True)
                model = model_class(args)
            finally:
                set_mtp_active(prev_active)
        else:
            model = model_class(args)

        if hasattr(model, "sanitize"):
            logger.info(
                f"Using mlx-lm {model_class.__name__}.sanitize() for weight transformation"
            )
            bound_sanitize = model.sanitize

            def _sanitize(weights):
                return bound_sanitize(weights)

            _sanitize._omlx_cast_predicate = getattr(model, "cast_predicate", None)
            return _sanitize
    except Exception as e:
        logger.warning(f"Could not build model sanitizer: {e}")

    return None


_SIDECAR_PATTERNS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "tiktoken.model",
    "generation_config.json",
    "chat_template.json",
    "chat_template.jinja",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
)

# Processor configs describe image / audio preprocessing. A text-only
# conversion has no vision or audio weights, so copying these advertises an
# input the artifact cannot accept.
_MULTIMODAL_SIDECAR_PATTERNS = (
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)


def _holds_chat_template(path: Path) -> bool:
    """Whether a processor config carries a chat template inline.

    Current Transformers writes chat templates to their own file, but older
    processor repos keep one under a ``chat_template`` key inside
    ``processor_config.json`` / ``preprocessor_config.json``, and Transformers
    still honours it on load. Such a file has to be kept even for a text-only
    output, because dropping it would silently take the model's chat template
    with it.

    An unreadable or non-JSON file counts as carrying one: preserving a file
    we cannot parse is the cheaper mistake.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return True
        return data.get("chat_template") is not None
    except (OSError, ValueError):
        return True


# Sidecars are copied with shutil.copy (contents and mode), not copy2 or
# copytree: files on SMB shares carry SF_ARCHIVED, which only root may set.
def _copy_sidecar_tree(src: Path, dst: Path) -> None:
    for path in src.rglob("*"):
        if path.is_file():
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, target)


def _copy_model_sidecars(
    source: Path, output: Path, *, text_only: bool = False, model_type: str = ""
) -> None:
    """Copy tokenizer/processor sidecar files needed to load the output.

    ``text_only`` skips the multimodal processor configs, matching the
    modality metadata that :func:`_normalize_text_only_in_config` drops from
    the output config. A processor config that carries an inline chat
    template is kept regardless, since that template is not modality
    metadata and may be the only copy.
    """
    for pattern in _SIDECAR_PATTERNS:
        for src_file in source.glob(pattern):
            shutil.copy(src_file, output / src_file.name)

    for pattern in _MULTIMODAL_SIDECAR_PATTERNS:
        for src_file in source.glob(pattern):
            if text_only and not _holds_chat_template(src_file):
                continue
            shutil.copy(src_file, output / src_file.name)

    for py_file in source.glob("*.py"):
        shutil.copy(py_file, output / py_file.name)

    compat = source / "tokenizer-compat"
    if compat.is_dir():
        _copy_sidecar_tree(compat, output / compat.name)

    # LFM3 speech decoding loads its codec separately from the model weights.
    if not text_only and model_type == "lfm3_omni":
        for name in ("audio_tokenizer", "audio_detokenizer"):
            codec = source / name
            if codec.is_dir():
                _copy_sidecar_tree(codec, output / name)


def _copy_bundled_drafts(source: Path, output: Path) -> None:
    """Copy a bundled speculative draft checkpoint next to the output.

    MiniMax M3.1 ships its DSpark draft in ``dspark/``. The draft stays in its
    source precision: it is small and only affects draft acceptance.
    """
    draft = minimax_dspark.bundled_dspark_path(source)
    if draft is not None:
        _copy_sidecar_tree(draft, output / draft.name)


def _build_non_quantizable_set(config: dict) -> set:
    """Find module paths with 2D weights that lack to_quantized() support.

    Loads the model class (without real weights) and walks the module tree.
    Modules like ScaledLinear in Gemma 4 have a weight attribute but no
    to_quantized(), so they cannot be loaded as QuantizedLinear after
    quantization. Returns empty set if the model class cannot be loaded.
    """
    try:
        model_class, model_args_class = _get_classes(config)
        args = model_args_class.from_dict(config)
        model = model_class(args)

        result = set()
        for path, module in tree_flatten(
            model.leaf_modules(), is_leaf=nn.Module.is_module
        ):
            if hasattr(module, "weight") and not hasattr(module, "to_quantized"):
                if inkling2_layout.is_expert_carrier(module):
                    continue
                if getattr(module.weight, "ndim", 0) >= 2:
                    result.add(_normalize_quant_path(path))

        if result:
            logger.info(
                "Non-quantizable modules (no to_quantized): "
                + ", ".join(sorted(result))
            )
        return result
    except Exception as e:
        logger.debug(f"Could not build non-quantizable set: {e}")
        return set()


def _is_mtp_protected_tensor(name: str) -> bool:
    """Tensors inside the MTP head that must stay in full precision.

    Aggressive quantization of the MTP head's fusion projection or final
    hyper-head collapses draft acceptance to ~0% (oQ4 of an MTP-preserved
    Qwen3.5-27B accepted 0/157 cycles). PR 990 protects ``mtp.fc`` for
    Qwen3.5/3.6; PR 15's DeepSeek-V4 ``MTPBlock`` exposes the same
    semantics under different names (``e_proj`` + ``h_proj`` for the
    embedding/hidden fusion; ``hc_head.*`` for the final projection);
    GLM-5.2's ``GlmMTPBlock`` calls it ``eh_proj``. All of these stay in
    full precision; the MTP block's internal decoder block (attn/ffn)
    gets the same quantization as the backbone's other layers.
    """
    if not _is_mtp_tensor(name):
        return False
    # Qwen3.5/3.6 fusion projection
    if name.endswith("mtp.fc.weight") or ".mtp.fc.weight" in name:
        return True
    # DeepSeek-V4 / GLM-5.2 MTP block fusion projections. Embedded DSpark
    # combines target-layer taps through main_proj instead of e_proj/h_proj.
    if name.endswith(
        (
            ".e_proj.weight",
            ".h_proj.weight",
            ".eh_proj.weight",
            ".main_proj.weight",
            ".eagle_linear.weight",
        )
    ):
        return True
    # DeepSeek-V4 HyperHead final projection (sanitized form has the dot;
    # the raw-HF form arrives as ``hc_head_<param>`` and we cover both).
    if ".hc_head." in name:
        return True
    if (
        name.endswith(".hc_head_fn")
        or name.endswith(".hc_head_base")
        or name.endswith(".hc_head_scale")
    ):
        return True
    # DSpark's rank-R Markov transition is added directly to draft logits;
    # quantizing it can change every proposal distribution. The confidence
    # head is tiny and precision-sensitive, so neither is worth compressing.
    if ".markov_head." in name or ".confidence_head." in name:
        return True
    return False


def _get_predicate_bits(
    tensor_name: str, config: dict, oq_level: int | float, group_size: int
) -> tuple:
    """Get quantization bits, group_size, and mode for a tensor.

    Returns:
        (bits, group_size, mode) or (None, None, None) if not quantized.
    """
    # See _is_mtp_protected_tensor for why these tensors stay full precision.
    if _is_mtp_protected_tensor(tensor_name):
        return None, None, None

    base_bits = _base_bits_for_level(oq_level)

    # Qwen4-Exp's PLE rows are 160 elements wide, so the default group size
    # 64 leaves the 100 GB N-gram table unquantized. Keep the table uniform
    # and use the group-32 layout published by existing Qwen4-Exp
    # quantizations. Embeddings have no input-channel imatrix entry; the
    # streaming loop deliberately applies ordinary affine quantization.
    if (
        _is_qwen4_exp_ngram_embedding_tensor(tensor_name, config)
        or (
            config.get("model_type") == "deepseek_v41"
            and ".engram.embed" in tensor_name
        )
        or _is_hy_v4_engram_table(tensor_name, config)
    ):
        return _offload_table_bits(oq_level), _QWEN4_EXP_NGRAM_GROUP_SIZE, "affine"

    result = universal_quant_predicate(tensor_name, None, config, oq_level)
    if result is False:
        return None, None, None
    if isinstance(result, dict):
        bits = result.get("bits", base_bits)
        gs = result.get("group_size", group_size)
        mode = result.get("mode", _mode_for_bits(bits))
        if _is_mtp_tensor(tensor_name):
            raised = _mtp_bits_override(bits)
            if raised != bits:
                # Floor lift re-derives mode and group size; unchanged bits
                # keep the predicate's choice (e.g. mxfp8 head projections).
                bits, mode = raised, _mode_for_bits(raised)
                gs = _gs_for_mode(raised, group_size)
        return bits, gs, mode
    bits = base_bits
    if _is_mtp_tensor(tensor_name):
        bits = _mtp_bits_override(bits)
    return bits, _gs_for_mode(bits, group_size), _mode_for_bits(bits)


# Minimum bits for quantized MTP-head tensors. Sub-4-bit oQ levels drag the
# head down with the trunk (DeepSeek-V4 oQ2.5e stored its head's routed
# experts and attention at 2-bit gs64), but the head only shapes drafts —
# every emitted token is trunk-verified — so its footprint (~2 GB on
# DeepSeek-V4-Flash, ~15 MB on Qwen3.6) buys draft acceptance directly and
# costs almost nothing relative to the model.
_MTP_MIN_BITS = 4


def _mtp_bits_override(bits: int) -> int:
    if bits and bits < _MTP_MIN_BITS:
        return _MTP_MIN_BITS
    return bits


def _mode_for_bits(bits: int) -> str:
    """Select quantization mode. Always affine to minimize kernel combos."""
    return "affine"


def _gs_for_mode(bits: int, default_gs: int) -> int:
    """Get group_size. Always default to minimize kernel combos."""
    return default_gs


# --- chunked-quantize helpers (added for Qwen3.5-397B) ---------------------
import numpy as _np


def _metal_max_buffer_bytes() -> int:
    try:
        info = mx.device_info()
    except Exception:
        return 1 << 30
    return int(info.get("max_buffer_length", 1 << 30))


_METAL_MAX_BUFFER = _metal_max_buffer_bytes()
_QUANTIZE_CHUNK_BYTES = max(1 << 20, _METAL_MAX_BUFFER // 4)
_LOAD_CHUNK_BYTES = max(1 << 20, _METAL_MAX_BUFFER // 2)
_WEIGHTED_QUANTIZE_CHUNK_ELEMS = 1 << 23


class _VirtualTensor(NamedTuple):
    """A logical tensor produced on demand from hidden on-disk sources."""

    shape: tuple
    dtype: str
    materialize: Callable
    hides: tuple
    # Optional packed source form: ``load_packed()`` returns (weight, scales)
    # in the mlx format that ``quant_info`` describes, so the quantizer can
    # pass the source through instead of re-quantizing the materialized value.
    quant_info: dict | None = None
    load_packed: Callable | None = None


_SAFETENSORS_DTYPES = {
    "BF16": (2, mx.bfloat16, _np.uint16),
    "F16": (2, mx.float16, _np.float16),
    "F32": (4, mx.float32, _np.float32),
    "F64": (8, mx.bfloat16, _np.float64),
    "I8": (1, mx.int8, _np.int8),
    "U8": (1, mx.uint8, _np.uint8),
    "I16": (2, mx.int16, _np.int16),
    "U16": (2, mx.uint16, _np.uint16),
    "I32": (4, mx.int32, _np.int32),
    "U32": (4, mx.uint32, _np.uint32),
    "I64": (8, mx.int64, _np.int64),
    "U64": (8, mx.uint64, _np.uint64),
    "BOOL": (1, mx.bool_, _np.bool_),
    "F8_E4M3": (1, mx.uint8, _np.uint8),
    "F8_E5M2": (1, mx.uint8, _np.uint8),
    "F8_E8M0": (1, mx.uint8, _np.uint8),
}


class _LazyTensorIndex:
    _DTYPE_BYTES = {k: v[0] for k, v in _SAFETENSORS_DTYPES.items()}

    def __init__(
        self,
        weight_files,
        *,
        allow_mxfp8_scale_inv_passthrough: bool = False,
        config: dict | None = None,
    ):
        self._allow_mxfp8_scale_inv_passthrough = allow_mxfp8_scale_inv_passthrough
        self._u8_mxfp4 = bool(
            config
            and (
                config.get("model_type") == mistral_large5_oq.MODEL_TYPE
                or (
                    config.get("model_type") in {"mimo_v2", "mimo_v2_flash"}
                    and (config.get("quantization_config") or {}).get("store_dtype")
                    == "mxfp4"
                )
            )
        )
        self._modelopt_nvfp4_experts = bool(
            config and _is_muse_spark_modelopt_nvfp4(config)
        )
        self._ernie5_5 = bool(config and config.get("model_type") == "ernie5_5_moe")
        self._index = {}
        for sf_path in weight_files:
            header, data_offset = _read_safetensors_header(sf_path)
            for k, meta in header.items():
                if k != "__metadata__":
                    self._index[k] = (
                        sf_path,
                        data_offset,
                        meta["data_offsets"][0],
                        meta["data_offsets"][1],
                        tuple(meta["shape"]),
                        meta["dtype"],
                    )
        self._fp8_pairs = {}
        self._fp8_scale_keys = set()
        self._src_quant = {}
        self._virtual: dict[str, _VirtualTensor] = {}
        self._hidden = set()
        self._overrides: dict = {}
        self._discover_fp8_pairs()
        if config:
            from .patches.virtual_tensors import register_virtual_tensors

            register_virtual_tensors(self, config)

    def register_virtual(
        self,
        key,
        shape,
        dtype,
        materializer,
        *,
        hides=(),
        quant_info=None,
        load_packed=None,
    ):
        """Declare a virtual tensor computed on demand from hidden source keys."""
        if (quant_info is None) != (load_packed is None):
            raise ValueError("quant_info and load_packed must be given together")
        self._virtual[key] = _VirtualTensor(
            tuple(shape), dtype, materializer, tuple(hides), quant_info, load_packed
        )
        self._hidden.update(hides)
        if quant_info is not None:
            self._src_quant[key] = dict(quant_info)

    def materialize_virtual(self, key):
        return self._virtual[key].materialize()

    def _forget_virtual(self, key) -> None:
        entry = self._virtual.pop(key, None)
        if entry is None:
            return
        if entry.quant_info is not None:
            self._src_quant.pop(key, None)
        still_hidden = {s for o in self._virtual.values() for s in o.hides}
        for src in entry.hides:
            if src not in still_hidden:
                self._hidden.discard(src)

    def source_shape(self, key):
        meta = self._index.get(key)
        return None if meta is None else meta[4]

    def source_dtype(self, key):
        meta = self._index.get(key)
        return None if meta is None else meta[5]

    def load_source(self, key):
        return self._load_raw(key)

    def _discover_fp8_pairs(self):
        seen = set()
        for k in list(self._index):
            if k.endswith("_scale_inv"):
                wk = k[: -len("_scale_inv")]
                allowed = _FP8_WEIGHT_DTYPES
            elif k.endswith(".scale"):
                wk = k[: -len(".scale")] + ".weight"
                allowed = _FP8_WEIGHT_DTYPES
            elif k.endswith(".weight_scale"):
                wk = k[: -len("_scale")]
                allowed = _FP8_WEIGHT_DTYPES | ({"U8"} if self._u8_mxfp4 else set())
            elif self._modelopt_nvfp4_experts and k.endswith("_weight_scale"):
                wk = k[: -len("_weight_scale")]
                allowed = {"U8"}
            else:
                continue
            if wk in self._index and wk not in seen and self._index[wk][5] in allowed:
                self._fp8_pairs[wk] = k
                seen.add(wk)
        self._fp8_scale_keys = set(self._fp8_pairs.values())
        for wk, sk in self._fp8_pairs.items():
            info = self._classify_pair(wk, sk)
            if info is not None:
                self._src_quant[wk] = info
        if self._fp8_pairs:
            logger.info(
                f"FP8 on-the-fly dequant: {len(self._fp8_pairs)} weight+scale pairs detected"
            )

    def _classify_pair(self, wk, sk):
        w_shape, w_dtype = self._index[wk][4], self._index[wk][5]
        s_shape, s_dtype = self._index[sk][4], self._index[sk][5]
        if self._modelopt_nvfp4_experts and sk.endswith("_weight_scale"):
            cols = w_shape[-1] * 2
            if (
                w_dtype != "U8"
                or s_dtype != "F8_E4M3"
                or cols % 16
                or tuple(s_shape) != (*w_shape[:-1], cols // 16)
            ):
                raise ValueError(f"Invalid ModelOpt NVFP4 weight/scale pair: {wk}")
            return {"kind": "nvfp4", "bits": 4, "group_size": 16, "mode": "nvfp4"}
        if len(w_shape) != 2 or len(s_shape) != 2:
            return None
        rows, cols = w_shape
        if self._u8_mxfp4 and sk.endswith(".weight_scale") and w_dtype == "U8":
            if s_dtype != "U8" or cols % 16 or tuple(s_shape) != (rows, cols // 16):
                raise ValueError(f"Invalid U8 MXFP4 weight/scale pair: {wk}")
            return {"kind": "mxfp4", "bits": 4, "group_size": 32, "mode": "mxfp4"}
        if (
            self._allow_mxfp8_scale_inv_passthrough
            and sk.endswith(".weight_scale_inv")
            and (w_dtype, s_dtype) == ("F8_E4M3", "U8")
            and cols % 32 == 0
            and cols % 4 == 0
            and tuple(s_shape) == (rows, cols // 32)
        ):
            return {
                "kind": "minimax_mxfp8",
                "bits": 8,
                "group_size": 32,
                "mode": "mxfp8",
            }
        if self._ernie5_5 and sk.endswith("_scale_inv"):
            if (w_dtype, s_dtype) == ("F8_E4M3", "F32"):
                return {
                    "kind": "fp8_ue8m0",
                    "bits": 8,
                    "group_size": 32,
                    "mode": "mxfp8",
                }
        elif not sk.endswith(".scale"):
            return None
        if (
            (w_dtype, s_dtype) == ("I8", "F8_E8M0")
            and cols % 16 == 0
            and tuple(s_shape) == (rows, cols // 16)
        ):
            return {"kind": "mxfp4", "bits": 4, "group_size": 32, "mode": "mxfp4"}
        if (
            (w_dtype, s_dtype) == ("F8_E4M3", "F8_E8M0")
            and s_shape[0] > 0
            and s_shape[1] > 0
            and rows % s_shape[0] == 0
            and cols % s_shape[1] == 0
            and (cols // s_shape[1]) % 32 == 0
            and cols % 4 == 0
        ):
            return {"kind": "fp8_block", "bits": 8, "group_size": 32, "mode": "mxfp8"}
        return None

    def _dequant_one(self, wk):
        sk = self._fp8_pairs[wk]
        w_meta, s_meta = self._index[wk], self._index[sk]
        weight_raw = _LazyTensor(*w_meta).load()
        scale_raw = _LazyTensor(*s_meta).load()
        mx.eval(weight_raw, scale_raw)
        info = self._src_quant.get(wk)
        if info is not None and info["kind"] in ("mxfp4", "nvfp4"):
            weight = mx.dequantize(
                weight_raw.view(mx.uint32),
                scale_raw,
                None,
                group_size=info["group_size"],
                bits=4,
                mode=info["kind"],
            ).astype(mx.bfloat16)
        else:
            weight = _block_dequant_fp8(weight_raw, scale_raw, w_meta[5], s_meta[5])
        del weight_raw, scale_raw
        mx.clear_cache()
        return weight

    def _load_packed(self, wk):
        """Load a passthrough-capable pair in mlx packed quantized form."""
        virtual = self._virtual.get(wk)
        if virtual is not None and virtual.load_packed is not None:
            return virtual.load_packed()
        sk = self._fp8_pairs[wk]
        info = self._src_quant[wk]
        weight_raw = self._load_raw(wk)
        scale_raw = self._load_raw(sk)
        packed = weight_raw.view(mx.uint32)
        if info["kind"] == "fp8_block":
            rows, cols = self._index[wk][4]
            sm, sn = self._index[sk][4]
            row_rep, col_rep = rows // sm, (cols // 32) // sn
            if col_rep > 1:
                scale_raw = mx.repeat(scale_raw, col_rep, -1)
            if row_rep > 1:
                scale_raw = mx.repeat(scale_raw, row_rep, 0)
        elif info["kind"] == "fp8_ue8m0":
            packed, scale_raw, exact = ernie5_5_repack(weight_raw, scale_raw)
            if not exact.item():
                raise ValueError(f"FP8 block scales of {wk} are not powers of two")
        mx.eval(packed, scale_raw)
        return packed, scale_raw

    def source_quant_info(self, key):
        return self._src_quant.get(key)

    def _is_visible(self, k):
        return k not in self._fp8_scale_keys and k not in self._hidden

    def logical_metadata(self):
        result = {}
        for k, meta in self._index.items():
            if not self._is_visible(k):
                continue
            shape, dtype = meta[4], meta[5]
            if k in self._fp8_pairs:
                dtype = "BF16"
                info = self._src_quant.get(k)
                if info is not None and info["kind"] in ("mxfp4", "nvfp4"):
                    shape = (*shape[:-1], shape[-1] * 2)
            result[k] = (shape, dtype)
        for k, entry in self._virtual.items():
            result[k] = (entry.shape, entry.dtype)
        return result

    def __iter__(self):
        seen = set()
        for k in self._index:
            if self._is_visible(k):
                seen.add(k)
                yield k
        for k in self._virtual:
            if k not in seen:
                seen.add(k)
                yield k
        for k in self._overrides:
            if k not in seen:
                yield k

    def keys(self):
        return list(self)

    def __len__(self):
        return sum(1 for _ in self)

    def __contains__(self, k):
        return (
            (k in self._index and self._is_visible(k))
            or k in self._virtual
            or k in self._overrides
        )

    def nbytes(self):
        return sum(
            e - s
            for k, (_, _, s, e, _, _) in self._index.items()
            if k not in self._fp8_scale_keys
        )

    def _load_raw(self, key):
        return _LazyTensor(*self._index[key]).load()

    def __getitem__(self, key):
        if key in self._overrides:
            return self._overrides[key]
        if key in self._virtual:
            return self.materialize_virtual(key)
        if key not in self._index:
            raise KeyError(key)
        return self._dequant_one(key) if key in self._fp8_pairs else self._load_raw(key)

    def items(self):
        for k in list(self):
            yield k, self[k]
            mx.clear_cache()

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __setitem__(self, key, value):
        self._overrides[key] = value
        for d in (self._index, self._fp8_pairs, self._src_quant):
            d.pop(key, None)
        self._forget_virtual(key)

    def __delitem__(self, key):
        if key in self._fp8_pairs:
            sk = self._fp8_pairs.pop(key)
            self._fp8_scale_keys.discard(sk)
            self._index.pop(sk, None)
        self._forget_virtual(key)
        for d in (self._index, self._src_quant, self._overrides):
            d.pop(key, None)

    def update(self, other):
        pairs = other.items() if hasattr(other, "items") else other
        for k, v in pairs:
            self[k] = v

    def pop(self, key, *default):
        if key in self._overrides:
            return self._overrides.pop(key)
        if key in self._virtual:
            result = self.materialize_virtual(key)
            self._forget_virtual(key)
            return result
        if key not in self._index:
            if default:
                return default[0]
            raise KeyError(key)
        if key in self._fp8_pairs:
            result = self._dequant_one(key)
            sk = self._fp8_pairs.pop(key)
            self._fp8_scale_keys.discard(sk)
            self._src_quant.pop(key, None)
            self._index.pop(key, None)
            self._index.pop(sk, None)
            return result
        arr = _LazyTensor(*self._index.pop(key)).load()
        mx.eval(arr)
        return arr


class _LazyTensor:
    def __init__(self, sf_path, data_offset, start, end, shape, dtype):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self._sf_path = sf_path
        self._data_offset = data_offset
        self._start = start
        self._end = end
        self._dtype = dtype
        info = _SAFETENSORS_DTYPES.get(dtype, (2, mx.bfloat16, _np.uint16))
        self._bpe, self._mlx_dt, self._np_dt = info
        self._epr = math.prod(self.shape[1:])
        self._bpr = self._epr * self._bpe

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self._end - self._start

    def _mlx_dtype(self):
        return self._mlx_dt

    def _np_view_dtype(self):
        return self._np_dt

    def _load_rows(self, r0, r1):
        n = r1 - r0
        if n <= 0:
            return mx.zeros((0, *self.shape[1:]), dtype=self._mlx_dt)
        b0, b1 = self._start + r0 * self._bpr, self._start + r1 * self._bpr
        with open(self._sf_path, "rb") as f:
            f.seek(self._data_offset + b0)
            raw = f.read(b1 - b0)
        arr = _np.frombuffer(raw, dtype=self._np_dt)
        chunk_shape = (n, *self.shape[1:])
        max_rows = min(
            max(1, _LOAD_CHUNK_BYTES // max(self._bpr, 1)),
            max(1, (1 << 30) // max(self._epr, 1)),
        )
        if n <= max_rows:
            t = mx.array(arr).view(self._mlx_dt).reshape(chunk_shape)
            mx.eval(t)
            return t
        parts = []
        epc = max_rows * self._epr
        for s in range(0, arr.size, epc):
            sub = arr[s : s + epc]
            t = (
                mx.array(sub)
                .view(self._mlx_dt)
                .reshape((sub.size // self._epr, *self.shape[1:]))
            )
            mx.eval(t)
            parts.append(t)
            mx.clear_cache()
        result = mx.concatenate(parts, axis=0)
        mx.eval(result)
        return result

    def load(self):
        if self.ndim == 0:
            with open(self._sf_path, "rb") as f:
                f.seek(self._data_offset + self._start)
                raw = f.read(self._end - self._start)
            t = (
                mx.array(_np.frombuffer(raw, dtype=self._np_dt))
                .view(self._mlx_dt)
                .reshape(())
            )
            mx.eval(t)
            return t
        return self._load_rows(0, self.shape[0])

    def __getitem__(self, idx):
        if len(self.shape) == 0:
            raise IndexError("0-dim _LazyTensor cannot be indexed; use load()")
        if isinstance(idx, tuple):
            return self._load_rows(0, self.shape[0])[idx]
        if isinstance(idx, slice):
            start = idx.start or 0
            stop = self.shape[0] if idx.stop is None else idx.stop
            return self._load_rows(start, stop)
        return self._load_rows(idx, idx + 1)


def _tensor_shape_nbytes(shape, bytes_per_element: int) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n * bytes_per_element


def _logical_footprint_bytes(index) -> int:
    """Bytes in the dequantized logical view exposed by ``index``.

    The lazy index's logical view already reports every tensor at its
    post-dequantization shape and dtype: native fp8 weights as bf16, packed
    fp4 experts at two values per stored byte, virtual tensors at the shape
    they will be produced in, and folded-away scale companions not at all.
    This is the resident calibration footprint for sources whose model
    sanitizer materializes that view. Sources calibrated as quantized modules
    remain packed and are handled by :func:`_calibration_footprint_bytes`.
    """
    if not hasattr(index, "logical_metadata"):
        return 0
    total = 0
    for shape, dtype in index.logical_metadata().values():
        total += _tensor_shape_nbytes(
            shape, _LazyTensorIndex._DTYPE_BYTES.get(dtype, 2)
        )
    return total


def _calibration_footprint_bytes(index, storage_bytes: int, config: dict) -> int:
    """Estimate resident model bytes for the selected calibration load path.

    MiMo-style native FP8 sources are dequantized by model sanitize, so their
    logical BF16 view determines admission. MiniMax MXFP8 and DeepSeek V4 FP4
    sources take the quantized-source sensitivity path and remain packed in
    quantized modules; pricing those as BF16 would force an unnecessary proxy.
    Inkling 2 calibrates on its packed source model, which is what it stores.
    """
    if config.get("model_type") == mistral_large5_oq.MODEL_TYPE:
        return mistral_large5_oq.calibration_bytes(index, config)
    storage_bytes = max(0, int(storage_bytes))
    if _uses_quantized_source_sensitivity(config) or inkling2_layout.is_inkling2(
        config
    ):
        return storage_bytes
    return max(storage_bytes, _logical_footprint_bytes(index))


def _progress_total_bytes(all_weights, source: Path) -> int:
    """Conservative denominator for streaming quantization progress.

    Packed or transformed checkpoints can expose a logical tensor view that
    is larger than the physical source shards. Using only source file sizes
    lets progress exceed 100% and makes ETA negative.
    """
    candidates = [
        sum(sf.stat().st_size for sf in _source_weight_files(source)),
    ]

    if hasattr(all_weights, "nbytes"):
        try:
            candidates.append(int(all_weights.nbytes()))
        except Exception:
            pass

    if hasattr(all_weights, "logical_metadata"):
        try:
            logical_total = 0
            for shape, dtype in all_weights.logical_metadata().values():
                logical_total += _tensor_shape_nbytes(
                    shape, _LazyTensorIndex._DTYPE_BYTES.get(dtype, 2)
                )
            candidates.append(logical_total)
        except Exception:
            pass

    plan = getattr(all_weights, "_plan", None)
    if isinstance(plan, dict):
        try:
            # _DiscoveredPlan entries no longer carry dtype. Two bytes per
            # element matches the BF16 logical view used for packed sources,
            # while source-file bytes remain a lower bound for wider tensors.
            candidates.append(
                sum(_tensor_shape_nbytes(info["shape"], 2) for info in plan.values())
            )
        except Exception:
            pass

    return max(1, *candidates)


def _imatrix_metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".json")


def _source_imatrix_signature(
    source: Path,
    config: dict,
    *,
    num_samples: int,
    seq_length: int,
    calib_dataset: str,
) -> dict[str, Any]:
    """Build a cheap invalidation signature for an oQe imatrix cache."""
    stable_config = {k: v for k, v in config.items() if not str(k).startswith("_oq_")}
    h = hashlib.sha256(
        json.dumps(stable_config, sort_keys=True, default=str).encode("utf-8")
    )
    for sf in _source_weight_files(source):
        st = sf.stat()
        h.update(str(sf.relative_to(source)).encode("utf-8"))
        h.update(f"{st.st_size}:{int(st.st_mtime_ns)}".encode("ascii"))
    calib_file = (
        "oqe_calibration_data.json"
        if calib_dataset == _OQE_CALIB_DATASET
        else (
            "oq_calibration_data.json"
            if calib_dataset in ("code_multilingual", "code", "multilingual")
            else None
        )
    )
    calib_hash = (
        _file_sha256(Path(__file__).parent / calib_file)
        if calib_file and (Path(__file__).parent / calib_file).exists()
        else ""
    )

    tc = config.get("text_config")
    tc = tc if isinstance(tc, dict) else {}
    mt = str(tc.get("model_type") or config.get("model_type") or "").lower()
    root_mt = str(config.get("model_type", "")).lower()
    llm_cfg = config.get("llm_config")
    if mt.startswith("gemma4") and (
        _nested_config_int(config, ("num_kv_shared_layers",), default=0) > 0
        or _nested_config_int(config, ("hidden_size_per_layer_input",), default=0) > 0
    ):
        walk = "gemma4_shared_kv_v1"
    elif mt.startswith(("lfm2", "lfm3")) or mt == "gear":
        walk = "conv_mask_v1"
    elif _is_qwen4_exp_config(config):
        walk = "qwen4_mtp_final_mixer_lm_head_v2"
    elif root_mt == "deepseek_v41":
        walk = "deepseek_v41_full_forward_v1"
    elif root_mt == "glm5_next":
        walk = "glm5_next_hc_moe_lm_head_v4"
    elif mt in _NEMOTRON_H_MODEL_TYPES or (
        isinstance(llm_cfg, dict)
        and str(llm_cfg.get("model_type", "")).lower() in _NEMOTRON_H_MODEL_TYPES
    ):
        walk = "nemotron_h_ssm_mask_lm_head_v1"
    elif root_mt == "muse_glimmer":
        walk = "muse_glimmer_lm_head_v1"
    else:
        walk = "native_inputs_v1"

    return {
        "format": _OQE_IMATRIX_FORMAT,
        "model_name": source.name,
        "source_hash": h.hexdigest(),
        "calib_dataset": calib_dataset,
        "calib_data_hash": calib_hash,
        "num_samples": int(num_samples),
        "seq_length": int(seq_length),
        "layer_walk": walk,
    }


def _save_oqe_imatrix(
    path: Path,
    entries: dict[str, OQImatrixEntry],
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, entry in sorted(entries.items()):
        arrays[f"{name}.in_sum2"] = np.asarray(entry.in_sum2, dtype=np.float32)
        arrays[f"{name}.counts"] = np.asarray(entry.counts, dtype=np.int64)
    np.savez_compressed(path, **arrays)
    _imatrix_metadata_path(path).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_oqe_imatrix(path: Path) -> OQImatrixData:
    metadata_path = _imatrix_metadata_path(path)
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    entries: dict[str, OQImatrixEntry] = {}
    with np.load(path, allow_pickle=False) as data:
        names = {
            key[: -len(".in_sum2")] for key in data.files if key.endswith(".in_sum2")
        }
        for name in names:
            counts_key = f"{name}.counts"
            if counts_key not in data.files:
                continue
            entries[name] = OQImatrixEntry(
                in_sum2=np.asarray(data[f"{name}.in_sum2"], dtype=np.float32),
                counts=np.asarray(data[counts_key], dtype=np.int64),
            )
    return OQImatrixData(entries=entries, metadata=metadata, path=str(path))


def _oqe_cache_matches(cache: OQImatrixData, expected: dict[str, Any]) -> bool:
    return all(cache.metadata.get(k) == v for k, v in expected.items())


def _oqe_cache_covers_capture_skip(cache: OQImatrixData, config: dict) -> bool:
    """Whether the cache captured every module this level requantizes.

    A cache serves any level that skips at least the modules it skipped, so
    one collection without skips (e.g. Muse Spark NVFP4 at oQ3e) also serves
    levels that pass those experts through (oQ4e).
    """
    if "capture_skip_hash" in cache.metadata:
        # Older caches stored only a hash, so their skip set is unknown.
        return False
    skipped = set(cache.metadata.get("capture_skip", ()))
    return skipped <= set(config.get("_oq_imatrix_capture_skip", ()))


def _oqe_cache_load_kind(cache: OQImatrixData) -> str | None:
    """How the cached imatrix was collected, or None for pre-field caches.

    "streaming" marks a layer-streamed collection against the real source
    weights; "resident" marks the whole-model walk (possibly against a
    RAM-safe proxy). The source signature cannot tell these apart, so the
    field is what keeps a proxy-collected cache from silently satisfying a
    streaming request.
    """
    collection = cache.metadata.get("collection")
    if isinstance(collection, dict) and collection.get("load_kind"):
        return str(collection["load_kind"])
    kind = cache.metadata.get("load_kind")
    return str(kind) if kind else None


def _oqe_cache_has_required_expert_coverage(
    cache: OQImatrixData,
) -> bool:
    collection = cache.metadata.get("collection")
    require_expert_counts = bool(cache.metadata.get("requires_expert_counts", False))
    if isinstance(collection, dict):
        require_expert_counts = bool(
            collection.get("requires_expert_counts", require_expert_counts)
        )
    if not require_expert_counts:
        return True
    coverage = cache.metadata.get("expert_coverage")
    if not isinstance(coverage, dict):
        if isinstance(collection, dict):
            coverage = collection.get("coverage")
    return isinstance(coverage, dict) and bool(coverage.get("has_expert_counts", False))


def _normalised_imatrix_values(entry: OQImatrixEntry) -> np.ndarray:
    sums = np.asarray(entry.in_sum2, dtype=np.float32)
    counts = np.asarray(entry.counts, dtype=np.float32)
    if counts.ndim == 0:
        count = float(counts.item())
        return sums / count if count > 0 else np.ones_like(sums, dtype=np.float32)
    if counts.size == 1:
        count = float(counts.reshape(-1)[0])
        return sums / count if count > 0 else np.ones_like(sums, dtype=np.float32)
    flat = sums.reshape(counts.size, -1)
    denom = counts.reshape(-1, 1)
    values = np.divide(
        flat,
        np.maximum(denom, 1.0),
        out=np.ones_like(flat, dtype=np.float32),
        where=denom > 0,
    )
    return values.reshape(sums.shape)


def _imatrix_expert_coverage_stats(
    entries: dict[str, OQImatrixEntry],
) -> dict[str, Any]:
    """Summarise expert coverage across collected SwitchLinear entries."""
    expert_counts = [
        np.asarray(e.counts, dtype=np.int64).reshape(-1)
        for e in entries.values()
        if np.asarray(e.counts).size > 1
    ]
    base = {
        "has_expert_counts": bool(expert_counts),
        "expert_modules": len(expert_counts),
        "min_required_count": _OQE_MIN_EXPERT_COUNT,
        "required_percentile": _OQE_MIN_EXPERT_COUNT_PERCENTILE,
    }
    if not expert_counts:
        return {
            **base,
            "total_experts": 0,
            "active_experts": 0,
            "zero_count_experts": 0,
            "active_ratio": 1.0,
            "min_count": 0,
            "p05_count": 0.0,
            "p10_count": 0.0,
            "median_count": 0.0,
            "max_count": 0,
        }
    counts = np.concatenate(expert_counts)
    total = int(counts.size)
    zero = int((counts <= 0).sum())
    return {
        **base,
        "total_experts": total,
        "active_experts": total - zero,
        "zero_count_experts": zero,
        "active_ratio": float((total - zero) / max(total, 1)),
        "min_count": int(counts.min()) if total else 0,
        "p05_count": float(np.percentile(counts, 5)) if total else 0.0,
        "p10_count": float(np.percentile(counts, 10)) if total else 0.0,
        "median_count": float(np.percentile(counts, 50)) if total else 0.0,
        "max_count": int(counts.max()) if total else 0,
    }


def _config_expects_moe_expert_counts(config: dict) -> bool:
    """Return True when the model config describes routed MoE experts."""
    configs = [config]
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        configs.append(text_config)
    ffn_config = config.get("ffn_config")
    if isinstance(ffn_config, dict):
        configs.append(ffn_config)

    for cfg in configs:
        for key in (
            "n_routed_experts",
            "num_experts",
            "num_local_experts",
            "moe_num_experts",
        ):
            try:
                if int(cfg.get(key) or 0) > 1:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _imatrix_requires_expert_counts(config: dict, switch_capture_modules: int) -> bool:
    return switch_capture_modules > 0 and _config_expects_moe_expert_counts(config)


def _imatrix_expert_coverage_sufficient(
    stats: dict[str, Any],
    *,
    require_expert_counts: bool = False,
) -> bool:
    if not stats.get("has_expert_counts", False):
        return not require_expert_counts
    required_key = f"p{_OQE_MIN_EXPERT_COUNT_PERCENTILE:02d}_count"
    return (
        int(stats.get("zero_count_experts", 0)) == 0
        and float(stats.get(required_key, 0.0)) >= _OQE_MIN_EXPERT_COUNT
    )


def _imatrix_coverage_stalled(rounds: list[dict[str, Any]]) -> bool:
    if len(rounds) < 2:
        return False
    previous = rounds[-2].get("coverage") or {}
    current = rounds[-1].get("coverage") or {}
    if int(current.get("zero_count_experts", 0)) != int(
        previous.get("zero_count_experts", 0)
    ):
        return False
    return _imatrix_expert_coverage_sufficient(
        {**current, "zero_count_experts": 0},
        require_expert_counts=True,
    )


def _lookup_imatrix_importance(
    imatrix: OQImatrixData | None,
    tensor_name: str,
    shape: tuple[int, ...],
    *,
    config: dict | None = None,
    strict: bool,
    report: dict[str, Any] | None,
):
    if imatrix is None or not tensor_name.endswith(".weight"):
        return None
    if (
        config is not None and _is_qwen4_exp_ngram_embedding_tensor(tensor_name, config)
    ) or _is_token_embedding_tensor(tensor_name):
        return None

    base = tensor_name[: -len(".weight")]
    entry = imatrix.entries.get(base)
    if entry is None and config is not None:
        tc = config.get("text_config")
        tmt = tc.get("model_type") if isinstance(tc, dict) else None
        if (
            config.get("model_type") == "glm5_next" or tmt == "glm5_next_text"
        ) and base.endswith(".self_attn.indexer.weights_proj"):
            entry = imatrix.entries.get(base[: -len("weights_proj")] + "wk")
    if entry is None:
        if report is not None:
            report["missing"].append(base)
        if strict:
            raise RuntimeError(f"oQe imatrix missing entry for {base}")
        return None

    values = _normalised_imatrix_values(entry)
    in_dim = int(shape[-1])
    if (values.ndim == 1 and values.shape[0] == in_dim) or (
        values.ndim == 2
        and values.shape[-1] == in_dim
        and len(shape) >= 3
        and int(shape[0]) == int(values.shape[0])
    ):
        if report is not None:
            report["applied"].append(base)
            if values.ndim == 2:
                report["zero_count_experts"] += int(
                    (np.asarray(entry.counts) <= 0).sum()
                )
        return mx.array(values)

    if report is not None:
        report["mismatched"].append(
            {
                "tensor": base,
                "weight_shape": list(shape),
                "imatrix_shape": list(values.shape),
            }
        )
    if strict:
        raise RuntimeError(
            f"oQe imatrix shape mismatch for {base}: weight={shape}, imatrix={values.shape}"
        )
    return None


def _affine_minmax_params(grouped, bits: int):
    n_bins = mx.array((1 << bits) - 1, mx.float32)
    eps = mx.array(1e-7, mx.float32)
    zero = mx.array(0.0, mx.float32)
    w_max = mx.max(grouped, axis=-1, keepdims=True).astype(mx.float32)
    w_min = mx.min(grouped, axis=-1, keepdims=True).astype(mx.float32)
    mask = mx.abs(w_min) > mx.abs(w_max)
    scales = mx.maximum((w_max - w_min) / n_bins, eps)
    scales = mx.where(mask, scales, -scales)
    edge = mx.where(mask, w_min, w_max)
    q0 = mx.round(edge / scales)
    scales = mx.where(q0 != zero, edge / q0, scales)
    biases = mx.where(q0 == zero, zero, edge)
    return scales, biases


def _pack_affine_codes(w, scales, biases, group_size: int, bits: int):
    orig = tuple(w.shape)
    grouped = w.reshape(-1, orig[-1] // group_size, group_size)
    n_bins = mx.array((1 << bits) - 1, mx.float32)
    codes = mx.clip(mx.round((grouped - biases) / scales), 0, n_bins).astype(mx.uint32)

    el_per_int = 32 // bits
    if bits in (2, 4, 8):
        shifts = mx.power(
            mx.array(2, mx.uint32),
            mx.arange(0, 32, bits, dtype=mx.uint32),
        )
        packed = codes.reshape(codes.shape[0], -1, el_per_int)
        packed = mx.sum(packed * shifts, axis=2)
    else:
        bits_arange = mx.arange(bits, dtype=mx.uint32)
        bit_values = mx.bitwise_and(mx.right_shift(codes[..., None], bits_arange), 1)
        bit_values = bit_values.reshape(codes.shape[0], -1, 32)
        shifts = mx.arange(32, dtype=mx.uint32)
        packed = mx.sum(mx.left_shift(bit_values, shifts), axis=-1)

    packed_shape = (*orig[:-1], orig[-1] * bits // 32)
    return packed.reshape(packed_shape)


_FP16_MAX = 65504.0
_LSQ_ROUNDS = 5
_LSQ_START_FACTORS = (0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15)


def _weighted_lsq_refit(grouped, imp, scales, biases, bits, dtype):
    """Refit each group's scale and bias by weighted least squares.

    Rounding alternates with the closed-form fit of ``v ~ s * c + b`` for the
    current codes, from the given parameters and from symmetric clipping
    starts. Errors use the stored precision of scale and bias, and a group
    keeps its parameters unless the weighted error drops.
    """
    n_bins = mx.array((1 << bits) - 1, mx.float32)
    tiny = mx.array(1e-7, mx.float32)
    fp16_max = mx.array(_FP16_MAX, mx.float32) if dtype == mx.float16 else None

    def stored(x):
        if fp16_max is not None:
            x = mx.clip(x, -fp16_max, fp16_max)
        return x.astype(dtype).astype(mx.float32)

    scale_floor = stored(
        mx.array(2.0**-24 if dtype == mx.float16 else 1e-7, mx.float32)
    )

    def stored_scale(x):
        s = stored(x)
        floor = mx.where(x < 0, -scale_floor, scale_floor)
        return mx.where(s == 0, floor, s)

    def fit(s, b):
        codes = mx.clip(mx.round((grouped - b) / s), 0, n_bins)
        err = mx.sum(imp * (grouped - (codes * s + b)) ** 2, axis=-1, keepdims=True)
        return codes, err

    total = mx.sum(imp, axis=-1, keepdims=True)
    sum_v = mx.sum(imp * grouped, axis=-1, keepdims=True)
    best_s, best_b = stored_scale(scales), stored(biases)
    _, best_err = fit(best_s, best_b)
    w_min = mx.min(grouped, axis=-1, keepdims=True)
    w_max = mx.max(grouped, axis=-1, keepdims=True)
    starts = [(best_s, best_b)]
    for factor in _LSQ_START_FACTORS:
        s = mx.maximum((w_max - w_min) * factor / n_bins, tiny)
        starts.append((s, (w_max + w_min) * 0.5 - n_bins * 0.5 * s))
    for s, b in starts:
        s, b = stored_scale(s), stored(b)
        for _ in range(_LSQ_ROUNDS):
            codes, err = fit(s, b)
            take = mx.isfinite(err) & ((err < best_err) | ~mx.isfinite(best_err))
            best_err = mx.where(take, err, best_err)
            best_s = mx.where(take, s, best_s)
            best_b = mx.where(take, b, best_b)
            sum_c = mx.sum(imp * codes, axis=-1, keepdims=True)
            sum_cc = mx.sum(imp * codes * codes, axis=-1, keepdims=True)
            sum_cv = mx.sum(imp * codes * grouped, axis=-1, keepdims=True)
            denom = sum_cc - sum_c * sum_c / total
            safe = mx.where(denom > 0, denom, mx.array(1.0, mx.float32))
            new_s = (sum_cv - sum_c * sum_v / total) / safe
            new_b = (sum_v - new_s * sum_c) / total
            cand_s = stored(new_s)
            cand_b = stored(new_b)
            ok = (
                (denom > 0)
                & (mx.abs(new_s) > tiny)
                & mx.isfinite(new_s)
                & mx.isfinite(new_b)
                & mx.isfinite(cand_s)
                & (cand_s != 0)
                & mx.isfinite(cand_b)
            )
            s = stored_scale(mx.where(ok, cand_s, s))
            b = mx.where(ok, cand_b, b)
        mx.eval(best_s, best_b, best_err)
    return best_s, best_b


_LSQ_REFIT_HEADER = """
template <typename T>
inline float _lsq_stored(float x, bool clamp_fp16) {
    const float clamped = clamp_fp16 ? clamp(x, -65504.0f, 65504.0f) : x;
    return float(T(clamped));
}

template <typename T>
inline float _lsq_stored_scale(float x, float floor_val, bool clamp_fp16) {
    const float v = _lsq_stored<T>(x, clamp_fp16);
    return (v == 0.0f) ? (x < 0.0f ? -floor_val : floor_val) : v;
}
"""

# One simdgroup per quantization group; the same steps as _weighted_lsq_refit.
_LSQ_REFIT_SOURCE = """
    constexpr int VPL = GS / 32;
    constexpr float FACTORS[7] = {FACTOR_LIST};
    const uint lane = thread_index_in_simdgroup;
    const uint g = thread_position_in_grid.x / 32;
    if (g >= meta[0]) {
        return;
    }
    const float nb = float(NB);
    const float tiny = 1e-7f;
    const bool is_fp16 = (float(T(0x1p-25f)) == 0.0f);
    const float scale_floor =
        is_fp16 ? float(T(0x1p-24f)) : float(T(tiny));
    float v[VPL];
    float w[VPL];
    float lo = INFINITY;
    float hi = -INFINITY;
    float part_w = 0.0f;
    float part_v = 0.0f;
    for (int k = 0; k < VPL; ++k) {
        const uint i = g * GS + k * 32 + lane;
        v[k] = x[i];
        w[k] = imp[i];
        lo = min(lo, v[k]);
        hi = max(hi, v[k]);
        part_w += w[k];
        part_v += w[k] * v[k];
    }
    const float w_min = simd_min(lo);
    const float w_max = simd_max(hi);
    const float total = simd_sum(part_w);
    const float sum_v = simd_sum(part_v);

    float best_s = _lsq_stored_scale<T>(s0[g], scale_floor, is_fp16);
    float best_b = _lsq_stored<T>(b0[g], is_fp16);
    float part = 0.0f;
    for (int k = 0; k < VPL; ++k) {
        const float c = clamp(rint((v[k] - best_b) / best_s), 0.0f, nb);
        const float d = v[k] - (c * best_s + best_b);
        part += w[k] * d * d;
    }
    float best_err = simd_sum(part);
    const float start_s = best_s;
    const float start_b = best_b;

    for (int start = 0; start < 8; ++start) {
        float s = start_s;
        float b = start_b;
        if (start > 0) {
            s = max((w_max - w_min) * FACTORS[start - 1] / nb, tiny);
            b = (w_max + w_min) * 0.5f - nb * 0.5f * s;
        }
        s = _lsq_stored_scale<T>(s, scale_floor, is_fp16);
        b = _lsq_stored<T>(b, is_fp16);
        for (int round = 0; round < ROUNDS; ++round) {
            float pe = 0.0f;
            float pc = 0.0f;
            float pcc = 0.0f;
            float pcv = 0.0f;
            for (int k = 0; k < VPL; ++k) {
                const float c = clamp(rint((v[k] - b) / s), 0.0f, nb);
                const float d = v[k] - (c * s + b);
                pe += w[k] * d * d;
                pc += w[k] * c;
                pcc += w[k] * c * c;
                pcv += w[k] * c * v[k];
            }
            const float err = simd_sum(pe);
            if (isfinite(err) && (err < best_err || !isfinite(best_err))) {
                best_err = err;
                best_s = s;
                best_b = b;
            }
            const float sum_c = simd_sum(pc);
            const float sum_cc = simd_sum(pcc);
            const float sum_cv = simd_sum(pcv);
            const float denom = sum_cc - sum_c * sum_c / total;
            const float new_s =
                (sum_cv - sum_c * sum_v / total) / (denom > 0.0f ? denom : 1.0f);
            if (denom > 0.0f && fabs(new_s) > tiny && isfinite(new_s)) {
                const float new_b = (sum_v - new_s * sum_c) / total;
                if (isfinite(new_b)) {
                    const float cand_s = _lsq_stored<T>(new_s, is_fp16);
                    const float cand_b = _lsq_stored<T>(new_b, is_fp16);
                    if (isfinite(cand_s) && cand_s != 0.0f && isfinite(cand_b)) {
                        s = _lsq_stored_scale<T>(cand_s, scale_floor, is_fp16);
                        b = cand_b;
                    }
                }
            }
        }
    }
    if (lane == 0) {
        s_out[g] = best_s;
        b_out[g] = best_b;
    }
""".replace("FACTOR_LIST", ", ".join(f"{f}f" for f in _LSQ_START_FACTORS))


@functools.cache
def _lsq_refit_kernel():
    return mx.fast.metal_kernel(
        name="oq_weighted_lsq_refit",
        input_names=["x", "imp", "s0", "b0", "meta"],
        output_names=["s_out", "b_out"],
        header=_LSQ_REFIT_HEADER,
        source=_LSQ_REFIT_SOURCE,
    )


def _weighted_lsq_refit_metal(grouped, imp, scales, biases, bits, dtype):
    """Metal version of :func:`_weighted_lsq_refit` for 32/64/128 groups."""
    n = grouped.shape[0] * grouped.shape[1]
    s, b = _lsq_refit_kernel()(
        inputs=[
            grouped.reshape(-1),
            imp.reshape(-1),
            scales.reshape(-1),
            biases.reshape(-1),
            mx.array([n], dtype=mx.uint32),
        ],
        template=[
            ("T", dtype),
            ("GS", grouped.shape[-1]),
            ("NB", (1 << bits) - 1),
            ("ROUNDS", _LSQ_ROUNDS),
        ],
        grid=(n * 32, 1, 1),
        threadgroup=(min(256, n * 32), 1, 1),
        output_shapes=[(n,), (n,)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return s.reshape(scales.shape), b.reshape(biases.shape)


def _weighted_affine_quantize(w, group_size: int, bits: int, importance):
    """Quantize with an imatrix-weighted clipping search and least-squares refit."""
    orig = tuple(w.shape)
    grouped_f = w.reshape(-1, orig[-1] // group_size, group_size).astype(mx.float32)

    imp = importance if isinstance(importance, mx.array) else mx.array(importance)
    if tuple(imp.shape) == (orig[-1],):
        imp = mx.broadcast_to(imp, orig)
    elif len(orig) >= 3 and tuple(imp.shape) == (orig[0], orig[-1]):
        imp = mx.broadcast_to(imp[:, None, :], orig)
    else:
        imp = mx.broadcast_to(imp, orig)
    imp = mx.maximum(
        imp.reshape(grouped_f.shape).astype(mx.float32), mx.array(1e-8, mx.float32)
    )

    n_bins = mx.array((1 << bits) - 1, mx.float32)
    eps, zero = mx.array(1e-7, mx.float32), mx.array(0.0, mx.float32)
    best_scales, best_biases = _affine_minmax_params(grouped_f, bits)
    best_codes = mx.clip(mx.round((grouped_f - best_biases) / best_scales), 0, n_bins)
    best_err = mx.sum(
        imp * (grouped_f - (best_codes * best_scales + best_biases)) ** 2,
        axis=-1,
        keepdims=True,
    )

    w_min = mx.min(grouped_f, axis=-1, keepdims=True)
    w_max = mx.max(grouped_f, axis=-1, keepdims=True)
    for edge, opposite, sign in ((w_max, w_min, -1.0), (w_min, w_max, 1.0)):
        raw = mx.maximum(mx.abs(edge - opposite) / n_bins, eps) * sign
        q0 = mx.round(edge / raw)
        scale0 = mx.where(q0 != 0, edge / q0, raw)
        biases = mx.where(q0 == 0, zero, edge)
        for factor in (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25):
            scales = scale0 * mx.array(factor, mx.float32)
            recon = (
                mx.clip(mx.round((grouped_f - biases) / scales), 0, n_bins) * scales
                + biases
            )
            err = mx.sum(imp * (grouped_f - recon) ** 2, axis=-1, keepdims=True)
            take = err < best_err
            best_err, best_scales, best_biases = (
                mx.where(take, err, best_err),
                mx.where(take, scales, best_scales),
                mx.where(take, biases, best_biases),
            )

    refit = (
        _weighted_lsq_refit_metal
        if group_size in (32, 64, 128) and mx.default_device() == mx.gpu
        else _weighted_lsq_refit
    )
    best_scales, best_biases = refit(
        grouped_f, imp, best_scales, best_biases, bits, w.dtype
    )

    packed = _pack_affine_codes(
        grouped_f.reshape(orig), best_scales, best_biases, group_size, bits
    )
    scale_shape = (*orig[:-1], orig[-1] // group_size)
    scales, biases = best_scales.reshape(scale_shape).astype(
        w.dtype
    ), best_biases.reshape(scale_shape).astype(w.dtype)
    mx.eval(packed, scales, biases)
    return packed, scales, biases


# H + 3 diag(H) keeps the code refinement from overfitting the calibration data.
_OQE_REFINE_SAMPLES = 176
_OQE_REFINE_EXTRA_SAMPLES = 16
_OQE_REFINE_SHRINK = 3.0
_OQE_REFINE_SWEEPS = 4
_OQE_REFINE_PASSES = 2
_OQE_REFINE_CHUNK_ELEMS = 1 << 26

# One thread per (row, group); r is the group's slice of (W_hat - W) @ H.
_CODE_REFINE_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= T) return;
    const device float* h = hbb + (t / ROWS) * GS * GS;
    const float s = scales[t];
    const float qmax = float(QMAX);
    float r[GS];
    float q[GS];
    for (int k = 0; k < GS; ++k) {
        r[k] = res[t * GS + k];
        q[k] = codes[t * GS + k];
    }
    if (s != 0.0f) {
        for (int p = 0; p < PASSES; ++p) {
            bool moved = false;
            for (int j = 0; j < GS; ++j) {
                float den = s * h[j * GS + j];
                float target = q[j] - r[j] / den;
                if (den == 0.0f || !isfinite(target)) continue;
                float qn = clamp(rint(target), 0.0f, qmax);
                float dq = qn - q[j];
                if (dq != 0.0f) {
                    for (int k = 0; k < GS; ++k) r[k] += s * dq * h[j * GS + k];
                    q[j] = qn;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    }
    for (int k = 0; k < GS; ++k) {
        out_delta[t * GS + k] = s * (q[k] - codes[t * GS + k]);
        out_codes[t * GS + k] = q[k];
    }
"""

_CODE_REFINE_KERNEL = None


def _code_refine_kernel():
    global _CODE_REFINE_KERNEL
    if _CODE_REFINE_KERNEL is None:
        _CODE_REFINE_KERNEL = mx.fast.metal_kernel(
            name="oqe_code_refine",
            input_names=["codes", "scales", "res", "hbb"],
            output_names=["out_codes", "out_delta"],
            source=_CODE_REFINE_SOURCE,
        )
    return _CODE_REFINE_KERNEL


def _unpack_affine_codes(packed, bits: int, group_size: int, in_dim: int):
    flat = packed.reshape(-1, packed.shape[-1])
    ones = mx.ones((flat.shape[0], in_dim // group_size), mx.float32)
    codes = mx.dequantize(
        flat, ones, mx.zeros_like(ones), group_size=group_size, bits=bits
    )
    return codes.reshape(*packed.shape[:-1], in_dim)


def _refine_code_block(w, codes, scales, biases, h, bits, group_size):
    """Refine (experts, rows, in) codes against h (experts, in, in)."""
    n_exp, n_rows, n_in = w.shape
    s_full = mx.repeat(scales, group_size, axis=-1)
    b_full = mx.repeat(biases, group_size, axis=-1)
    err = s_full * codes + b_full - w
    r = err @ h
    before = last = float(mx.sum(err * r).item())
    if not math.isfinite(before):
        return codes, before, last
    base_scale = max(abs(before), float(mx.sum(err * err).item()), 1e-12)
    kernel = _code_refine_kernel()
    qmax = (1 << bits) - 1
    for _ in range(_OQE_REFINE_SWEEPS):
        blocks = []
        for g in range(n_in // group_size):
            c0, c1 = g * group_size, (g + 1) * group_size
            new_codes, delta = kernel(
                inputs=[
                    codes[..., c0:c1].reshape(n_exp * n_rows, group_size),
                    scales[..., g].reshape(n_exp * n_rows),
                    r[..., c0:c1].reshape(n_exp * n_rows, group_size),
                    h[:, c0:c1, c0:c1],
                ],
                template=[
                    ("T", n_exp * n_rows),
                    ("GS", group_size),
                    ("ROWS", n_rows),
                    ("QMAX", qmax),
                    ("PASSES", _OQE_REFINE_PASSES),
                ],
                grid=(n_exp * n_rows, 1, 1),
                threadgroup=(min(256, n_exp * n_rows), 1, 1),
                output_shapes=[(n_exp * n_rows, group_size)] * 2,
                output_dtypes=[mx.float32, mx.float32],
            )
            r = r + delta.reshape(n_exp, n_rows, group_size) @ h[:, c0:c1, :]
            blocks.append(new_codes.reshape(n_exp, n_rows, group_size))
            if g % 8 == 7:
                mx.eval(r, blocks)
        cand_codes = mx.concatenate(blocks, axis=-1)
        objective = float(mx.sum((s_full * cand_codes + b_full - w) * r).item())
        if not math.isfinite(objective) or objective > last:
            break
        prev_last = last
        codes, last = cand_codes, objective
        if prev_last - objective <= 1e-4 * base_scale:
            break
    return codes, before, last


def _shrunk_gram(gram):
    in_dim = int(gram.shape[-1])
    gram = gram.reshape(-1, in_dim, in_dim).astype(mx.float32)
    idx = mx.arange(in_dim)
    gram = gram.at[:, idx, idx].add(_OQE_REFINE_SHRINK * gram[:, idx, idx])
    mx.eval(gram)
    return gram


def _refine_affine_codes(weight, packed, scales, biases, hessian, bits, group_size):
    """Re-pick the codes of one affine tensor, keeping its scales and biases."""
    lead, in_dim = weight.shape[:-1], int(weight.shape[-1])
    w3 = weight.reshape(-1, *weight.shape[-2:]) if weight.ndim == 3 else weight[None]
    n_exp, n_rows = int(w3.shape[0]), int(w3.shape[1])
    codes = _unpack_affine_codes(packed, bits, group_size, in_dim).reshape(
        n_exp, n_rows, in_dim
    )
    s_all = scales.astype(mx.float32).reshape(n_exp, n_rows, -1)
    b_all = biases.astype(mx.float32).reshape(n_exp, n_rows, -1)
    rows = max(1, _OQE_REFINE_CHUNK_ELEMS // (n_exp * in_dim))
    out, before, after = [], 0.0, 0.0
    for r0 in range(0, n_rows, rows):
        r1 = min(n_rows, r0 + rows)
        q, b0, b1 = _refine_code_block(
            w3[:, r0:r1].astype(mx.float32),
            codes[:, r0:r1],
            s_all[:, r0:r1],
            b_all[:, r0:r1],
            hessian,
            bits,
            group_size,
        )
        mx.eval(q)
        out.append(q)
        before += b0
        after += b1
    if not (math.isfinite(after) and after <= before):
        return None
    one = mx.ones((1, 1, 1), mx.float32)
    new_packed = _pack_affine_codes(
        mx.concatenate(out, axis=1).reshape(-1, in_dim),
        one,
        mx.zeros_like(one),
        group_size,
        bits,
    ).reshape(*lead, -1)
    mx.eval(new_packed)
    return new_packed, before, after


def _importance_is_uniform(importance) -> bool:
    try:
        imp = importance if isinstance(importance, mx.array) else mx.array(importance)
        if imp.size == 0:
            return True
        lo = mx.min(imp.astype(mx.float32))
        hi = mx.max(imp.astype(mx.float32))
        mx.eval(lo, hi)
        return abs(float(hi.item()) - float(lo.item())) <= 1e-8
    except Exception:
        return False


def _row_chunks_with_bounds(t, max_elems):
    rows = t.shape[0]
    if rows == 0:
        return
    epr = max(1, t.size // rows)
    rpc = max(1, max_elems // epr)
    for r0 in range(0, rows, rpc):
        r1 = min(rows, r0 + rpc)
        if isinstance(t, _LazyTensor):
            chunk = t._load_rows(r0, r1)
        else:
            chunk = t[r0:r1]
            mx.eval(chunk)
        yield r0, r1, chunk


def _quantize_chunked(w, group_size, bits, mode, importance=None):
    max_elems = max(group_size, min(_QUANTIZE_CHUNK_BYTES // 2, 1 << 30))
    if importance is not None and _importance_is_uniform(importance):
        importance = None
    weighted = importance is not None and mode == "affine"
    if weighted:
        max_elems = min(max_elems, _WEIGHTED_QUANTIZE_CHUNK_ELEMS)
    if not isinstance(w, _LazyTensor) and w.size <= max_elems:
        if weighted:
            return _weighted_affine_quantize(w, group_size, bits, importance)
        qw, scales, *rest = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
        return qw, scales, (rest[0] if rest else None)

    orig = tuple(w.shape)
    qws, scs, bis = [], [], []
    for r0, r1, chunk in _row_chunks_with_bounds(w, max_elems):
        mx.eval(chunk)
        if weighted:
            imp = (
                importance[r0:r1]
                if isinstance(importance, mx.array)
                and importance.ndim > 1
                and importance.shape[0] == orig[0]
                else importance
            )
            cqw, csc, cbi = _weighted_affine_quantize(chunk, group_size, bits, imp)
            mx.eval(cqw, csc, cbi)
        else:
            cqw, csc, *crest = mx.quantize(
                chunk.reshape(-1, chunk.shape[-1]),
                group_size=group_size,
                bits=bits,
                mode=mode,
            )
            cbi = crest[0] if crest else None
            mx.eval(cqw, csc)
        qws.append(cqw)
        scs.append(csc)
        if cbi is not None:
            bis.append(cbi)
        mx.synchronize()
        mx.clear_cache()

    qw = mx.concatenate(qws, axis=0)
    scales = mx.concatenate(scs, axis=0)
    biases = mx.concatenate(bis, axis=0) if bis else None
    mx.eval(*(x for x in (qw, scales, biases) if x is not None))
    flat_rows = math.prod(orig[:-1])
    if qw.shape[0] == flat_rows and len(orig) > 2:
        qw = qw.reshape(*orig[:-1], -1)
        scales = scales.reshape(*orig[:-1], -1)
        if biases is not None:
            biases = biases.reshape(*orig[:-1], -1)
    return qw, scales, biases


# --- end chunked-quantize helpers ---


def _block_fp8_source(config: dict) -> bool:
    """Whether the checkpoint stores block-FP8 weights that a whole-model load
    re-quantizes (mlx-vlm converts them to mxfp8)."""
    quantization = config.get("quantization_config") or {}
    return (
        isinstance(quantization, dict)
        and quantization.get("quant_method") == "fp8"
        and quantization.get("fmt", "e4m3") == "e4m3"
        and quantization.get("weight_block_size") == [128, 128]
    )


def _resolve_stream_calibration(
    stream_calibration: bool | None,
    *,
    model_exceeds_ram: bool,
    model_type: str | None,
    block_fp8: bool = False,
) -> bool:
    """Decide whether oQe calibration streams layers from the checkpoint.

    Explicit argument first, then the auto rule: stream when the source does
    not fit in RAM, where the resident collector would otherwise calibrate on
    a lossy quantized proxy of the model, or when its block-FP8 weights would
    be re-quantized by a resident load. The streamed walk decodes them exactly.

    Streaming only works for the layouts the sourcer understands
    (_STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES). For every other model_type
    the auto rule stays on the proxy path, and an explicit
    stream_calibration=True fails fast here with a clear message rather than
    an AttributeError deep in the sourcer.
    """
    supported = _stream_calibration_supported(model_type)
    if stream_calibration is not None:
        if stream_calibration and not supported:
            raise ValueError(
                f"stream_calibration=True was requested for "
                f"model_type={model_type!r}, but the streaming imatrix sourcer "
                f"only supports {sorted(_STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES)}. "
                "Leave stream_calibration unset to calibrate through the RAM-safe "
                "proxy, or extend the streamed sourcer for this layout."
            )
        return bool(stream_calibration)
    return (model_exceeds_ram or block_fp8) and supported


def _collect_fixed_overrides(
    named_shapes: dict[str, tuple],
    source_quant_info_fn,
    config: dict,
    oq_level,
    group_size: int,
) -> dict[str, dict]:
    fixed: dict[str, dict] = {}
    pre_boost = {**config, "_oq_boost_map": {}}
    for path in named_shapes:
        info = source_quant_info_fn(f"{path}.weight")
        if info is None:
            continue
        floor_bits, _, _ = _get_predicate_bits(
            f"{path}.weight", pre_boost, oq_level, group_size
        )
        if floor_bits is not None and floor_bits >= info["bits"]:
            fixed[path] = {
                "bits": info["bits"],
                "group_size": info["group_size"],
                "mode": info["mode"],
            }
    return fixed


def _discover_or_fallback_sanitize(
    all_weights,
    config: dict,
    *,
    source: Path,
    text_only: bool,
    preserve_mtp: bool,
    oq_level=None,
    allow_eager: bool = False,
    model_requires_proxy: bool = False,
    calibration_bytes: int = 0,
    model_limit_bytes: int = 0,
    log_prefix: str = "oQ proxy",
):
    sanitize_fn = _build_model_sanitizer(
        config, text_only=text_only, model_path=source, preserve_mtp=preserve_mtp
    )
    cast_predicate = getattr(sanitize_fn, "_omlx_cast_predicate", None)
    if sanitize_fn is None:
        return all_weights, cast_predicate, False
    try:
        plan = _discover_sanitize_plan(sanitize_fn, all_weights)
        all_weights = _DiscoveredPlan(plan, all_weights)
        logger.info(
            f"{log_prefix}: discovered streaming sanitize plan, "
            f"{len(all_weights)} output tensors"
        )
        return all_weights, cast_predicate, True
    except Exception as e:
        if not allow_eager:
            raise RuntimeError(
                f"{log_prefix}: streaming sanitize-plan discovery failed ({e}). "
                "Extend _TrackedTensor for this sanitize pattern or provide "
                "sensitivity_model_path explicitly."
            ) from e
        if inkling2_layout.is_inkling2(config):
            raise RuntimeError(
                f"{log_prefix}: Inkling 2 sanitize-plan discovery failed ({e}); "
                "the eager fallback would materialize the whole model in BF16"
            ) from e
        if model_requires_proxy:
            raise RuntimeError(
                f"{log_prefix}: streaming sanitize-plan discovery failed ({e}) and "
                f"the eager fallback is unsafe with calibration footprint "
                f"{format_bytes(calibration_bytes, decimals=1)} exceeding the "
                f"{format_bytes(int(model_limit_bytes), decimals=1)} full-model calibration limit. "
                "Run on a machine with enough RAM, or extend _TrackedTensor to "
                "cover the indexing pattern the sanitize uses."
            ) from e
        logger.warning(
            f"Streaming discovery failed ({e}), falling back to eager sanitize"
        )
        try:
            all_weights = sanitize_fn(all_weights)
            logger.info(
                f"{log_prefix}: eager sanitize applied, {len(all_weights)} tensors"
            )
        except Exception as e2:
            logger.warning(f"Sanitize failed ({e2}), using original names")
        return all_weights, cast_predicate, True


class _ShardWriter:

    def __init__(
        self, output: Path, upstream_writer=None, log_prefix: str | None = None
    ):
        self.output = output
        self.upstream_writer = upstream_writer
        self.log_prefix = log_prefix
        self.data: dict = {}
        self.shard_idx = 0
        self.weight_map: dict[str, str] = {}

    def flush(self, *, finish_upstream: bool = False) -> None:
        if self.upstream_writer is not None:
            self.data = self.upstream_writer(self.data)
            if finish_upstream:
                self.upstream_writer.finish()
        if not self.data:
            return
        shard_name = f"model-{self.shard_idx + 1:05d}-of-PLACEHOLDER.safetensors"
        mx.save_safetensors(
            str(self.output / shard_name), self.data, metadata={"format": "mlx"}
        )
        for k in self.data:
            self.weight_map[k] = shard_name
        self.shard_idx += 1
        self.data = {}
        mx.synchronize()
        mx.clear_cache()
        if self.log_prefix is not None:
            logger.info(f"{self.log_prefix}: wrote output shard {self.shard_idx}")

    def maybe_flush(self) -> None:
        if sum(v.nbytes for v in self.data.values()) >= _MAX_SHARD_BYTES:
            self.flush()

    def finalize_filenames(self) -> None:
        total = self.shard_idx
        if total == 1:
            old_name = "model-00001-of-PLACEHOLDER.safetensors"
            old_path = self.output / old_name
            if old_path.exists():
                old_path.rename(self.output / "model.safetensors")
                for k in list(self.weight_map):
                    if self.weight_map[k] == old_name:
                        self.weight_map[k] = "model.safetensors"
            return
        for i in range(total):
            old_name = f"model-{i + 1:05d}-of-PLACEHOLDER.safetensors"
            new_name = f"model-{i + 1:05d}-of-{total:05d}.safetensors"
            old_path = self.output / old_name
            if old_path.exists():
                old_path.rename(self.output / new_name)
                for k, v in list(self.weight_map.items()):
                    if v == old_name:
                        self.weight_map[k] = new_name

    def write_index(self) -> None:
        total_size = sum(f.stat().st_size for f in self.output.glob("*.safetensors"))
        index = {
            "metadata": {"total_size": total_size},
            "weight_map": dict(sorted(self.weight_map.items())),
        }
        with open(self.output / "model.safetensors.index.json", "w") as f:
            json.dump(index, f, indent=2)


def _stream_quantize_tensors(
    all_weights,
    writer: _ShardWriter,
    config: dict,
    *,
    target_dtype,
    cast_predicate,
    base_spec: tuple[int, int, str],
    get_spec,
    text_only: bool = False,
    preserve_mtp: bool = False,
    preserve_ngram_table: bool = False,
    oqh_plan: dict | None = None,
    imatrix_data: OQImatrixData | None = None,
    imatrix_strict: bool = False,
    imatrix_report: dict | None = None,
    folded_scales: set[str] | frozenset[str] | None = None,
    on_tensor=None,
) -> dict:
    per_layer_config: dict = {}
    base_bits, base_gs, base_mode = base_spec
    folded = folded_scales or set()
    pending_scales: dict = {}
    consumed_scales: set[str] = set()
    has_packed = hasattr(all_weights, "pop_packed")
    skip_oqh = oqh_plan or {}

    for tensor_name in list(all_weights.keys()):
        if tensor_name in folded:
            if tensor_name not in consumed_scales:
                scale = all_weights.pop(tensor_name)
                pending_scales[tensor_name] = (
                    scale[:] if isinstance(scale, _LazyTensor) else scale
                )
                if on_tensor is not None:
                    on_tensor(pending_scales[tensor_name].nbytes)
            continue

        skip_by_filter = (
            text_only
            and (_is_vision_tensor(tensor_name) or _is_audio_tensor(tensor_name))
        ) or (not preserve_mtp and _is_mtp_tensor(tensor_name))
        ngram_exempt = preserve_ngram_table and _is_qwen4_exp_ngram_embedding_tensor(
            tensor_name, config
        )

        handled_packed = False
        if has_packed and not skip_by_filter:
            src_info = all_weights.source_quant_info(tensor_name)
            if (
                src_info is not None
                and tensor_name.removesuffix(".weight") not in skip_oqh
                and _should_quantize_tensor(
                    tensor_name, all_weights.plan_shape(tensor_name)
                )
                and not ngram_exempt
            ):
                bits, _gs, _qmode = get_spec(
                    tensor_name, all_weights.plan_shape(tensor_name)
                )
                if bits is not None and bits >= src_info["bits"]:
                    qw, scales = all_weights.pop_packed(tensor_name)
                    tensor_bytes = qw.nbytes + scales.nbytes
                    base = tensor_name[: -len(".weight")]
                    writer.data[f"{base}.weight"] = qw
                    writer.data[f"{base}.scales"] = scales
                    per_layer_config[base] = {
                        "bits": src_info["bits"],
                        "group_size": src_info["group_size"],
                        "mode": src_info["mode"],
                    }
                    del qw, scales
                    handled_packed = True

        if not handled_packed:
            w_mx = all_weights.pop(tensor_name)
            if isinstance(w_mx, _LazyTensor):
                w_mx = w_mx[:]
            scale_name = f"{tensor_name[: -len('weight')]}global_scale"
            if tensor_name.endswith(".weight") and scale_name in folded:
                scale = pending_scales.pop(scale_name, None)
                if scale is None:
                    scale = all_weights.pop(scale_name)
                    if isinstance(scale, _LazyTensor):
                        scale = scale[:]
                    consumed_scales.add(scale_name)
                    if on_tensor is not None:
                        on_tensor(scale.nbytes)
                w_mx = _fold_nvfp4_tensor_scale(w_mx, scale)
            tensor_bytes = w_mx.nbytes
            shape = w_mx.shape

            if skip_by_filter or (
                _should_quantize_tensor(tensor_name, shape)
                and tensor_name.removesuffix(".weight") in skip_oqh
            ):
                del w_mx
                if on_tensor is not None:
                    on_tensor(tensor_bytes)
                continue

            quantized_emitted = False
            if _should_quantize_tensor(tensor_name, shape) and not ngram_exempt:
                bits, gs, qmode = get_spec(tensor_name, shape)
                if bits is not None and len(shape) >= 2 and shape[-1] % gs == 0:
                    tensor_dtype = (
                        mx.bfloat16
                        if _is_hy_v4_engram_table(tensor_name, config)
                        else target_dtype
                    )
                    if (
                        mx.issubdtype(w_mx.dtype, mx.floating)
                        and w_mx.dtype != tensor_dtype
                    ):
                        w_mx = w_mx.astype(tensor_dtype)
                    importance = None
                    if imatrix_data is not None and qmode == "affine":
                        importance = _lookup_imatrix_importance(
                            imatrix_data,
                            tensor_name,
                            tuple(shape),
                            config=config,
                            strict=imatrix_strict,
                            report=imatrix_report,
                        )
                    qw, scales, biases = _quantize_chunked(
                        w_mx, gs, bits, qmode, importance=importance
                    )
                    base = (
                        tensor_name[:-7]
                        if tensor_name.endswith(".weight")
                        else tensor_name
                    )
                    writer.data[f"{base}.weight"] = qw
                    writer.data[f"{base}.scales"] = scales
                    if biases is not None:
                        writer.data[f"{base}.biases"] = biases
                    if bits != base_bits or gs != base_gs or qmode != base_mode:
                        per_layer_config[base] = {
                            "bits": bits,
                            "group_size": gs,
                            "mode": qmode,
                        }
                    del qw, scales, biases
                    quantized_emitted = True
            if not quantized_emitted:
                if cast_predicate is None or cast_predicate(tensor_name):
                    w_mx = _cast_passthrough_tensor(tensor_name, w_mx, target_dtype)
                writer.data[tensor_name] = w_mx
            del w_mx

        writer.maybe_flush()
        if on_tensor is not None:
            on_tensor(tensor_bytes)

    return per_layer_config


def _finalize_quant_config(
    source: Path,
    output: Path,
    config: dict,
    quantization_config: dict,
    per_layer_config: dict,
    dtype: str,
    *,
    preserve_mtp: bool,
    text_only: bool = False,
    bundled_draft: bool = False,
    resolve_eos: bool = False,
    trust_remote_code: bool = False,
    upstream_writer=None,
    oqh_report: dict | None = None,
    imatrix_report: dict | None = None,
    minimax_nvfp4_experts: bool = False,
) -> None:
    output_config = dict(config)
    for temp_key in (
        "_oq_sensitivity_map",
        "_oq_routed_sensitivity_map",
        "_oq_boost_map",
        "_oq_use_budget_plan",
        "_oq_non_quantizable",
        "_oq_noncausal_attention",
        "_oq_imatrix_capture_skip",
    ):
        output_config.pop(temp_key, None)
    if text_only:
        _normalize_text_only_in_config(output_config)
    if not preserve_mtp and not bundled_draft:
        _normalize_mtp_in_config(output_config)
    if resolve_eos and "eos_token_id" not in output_config:
        try:
            from transformers import AutoTokenizer

            _tok = AutoTokenizer.from_pretrained(
                str(source), trust_remote_code=trust_remote_code
            )
            if hasattr(_tok, "eos_token_id") and _tok.eos_token_id is not None:
                eos_ids = getattr(_tok, "additional_special_tokens_ids", [])
                if _tok.eos_token_id not in eos_ids:
                    eos_ids = [_tok.eos_token_id] + eos_ids
                gen_config_path = source / "generation_config.json"
                if gen_config_path.exists():
                    gen_cfg = json.loads(gen_config_path.read_text())
                    if "eos_token_id" in gen_cfg:
                        output_config["eos_token_id"] = gen_cfg["eos_token_id"]
                        logger.info(
                            f"Added eos_token_id from generation_config: {gen_cfg['eos_token_id']}"
                        )
                elif eos_ids:
                    output_config["eos_token_id"] = (
                        eos_ids if len(eos_ids) > 1 else eos_ids[0]
                    )
        except Exception as e:
            logger.debug(f"Could not resolve eos_token_id: {e}")

    if upstream_writer is not None:
        per_layer_config = upstream_writer.quantization(per_layer_config)
    quant_info = {**quantization_config, **per_layer_config}
    output_config["quantization"] = quant_info
    output_config["quantization_config"] = quant_info
    if oqh_report is not None:
        output_config[oqh_format.CONFIG_KEY] = {
            "version": oqh_format.FORMAT_VERSION,
            "tensors": oqh_report.pop("entries"),
        }
        if imatrix_report is not None:
            imatrix_report["oqh"] = oqh_report
    if minimax_nvfp4_experts:
        output_config["text_config"] = {
            **output_config["text_config"],
            "routed_expert_scales": True,
        }
    _apply_output_dtype(output_config, dtype)
    with open(output / "config.json", "w") as f:
        json.dump(output_config, f, indent=2, ensure_ascii=False)
    if imatrix_report is not None:
        for key in ("applied", "missing"):
            imatrix_report[key] = sorted(set(imatrix_report[key]))
        with open(output / "oq_imatrix_report.json", "w") as f:
            json.dump(imatrix_report, f, indent=2, ensure_ascii=False)
    _copy_model_sidecars(
        source, output, text_only=text_only, model_type=config.get("model_type", "")
    )
    if config.get("model_type") == mistral_large5_oq.MODEL_TYPE:
        mistral_large5_oq.write_sidecars(source, output, output_config)


def _resolve_quant_sensitivity_map(
    *,
    model_path: str,
    config: dict,
    oq_level,
    trust_remote_code: bool,
    static_sensitivity_map: dict | None,
    sensitivity_map_path: Path,
    sensitivity_model_path: str,
    streamed: bool,
    model_requires_proxy: bool,
    auto_proxy_sensitivity: bool,
    calibration_bytes: int,
    model_limit_bytes: int,
    ensure_proxy,
    cleanup_proxy,
    hadamard: bool = False,
) -> dict:
    if static_sensitivity_map is not None:
        logger.info(
            "oQ%s: static sensitivity override applied to layers %s",
            f"{oq_level:g}",
            ",".join(str(idx) for idx in static_sensitivity_map),
        )
        return static_sensitivity_map
    if sensitivity_map_path.exists():
        logger.info(f"{sensitivity_map_path} found, skipping measuring.")
        return json.loads(sensitivity_map_path.read_text(encoding="utf-8"))
    if sensitivity_model_path:
        logger.info(f"oQ{oq_level:g}: measuring sensitivity via proxy model")
        return _measure_sensitivity_from_quantized_model(
            sensitivity_model_path,
            config,
            oq_level,
            num_samples=_SENS_NUM_SAMPLES,
            seq_length=256,
            trust_remote_code=trust_remote_code,
            hadamard=hadamard,
        )
    if streamed:
        logger.info(
            f"oQ{oq_level:g}: measuring sensitivity by streaming layers "
            "from the source checkpoint"
        )
        return _measure_sensitivity_streaming(
            model_path,
            config,
            oq_level,
            num_samples=_SENS_NUM_SAMPLES,
            seq_length=_SENS_SEQ_LENGTH,
            trust_remote_code=trust_remote_code,
            hadamard=hadamard,
        )
    if not model_requires_proxy and _uses_quantized_source_sensitivity(config):
        logger.info(
            f"oQ{oq_level:g}: pre-quantized FP8/MXFP8 source, measuring "
            "sensitivity on source"
        )
        return _measure_sensitivity_from_quantized_model(
            model_path,
            config,
            oq_level,
            num_samples=_SENS_NUM_SAMPLES,
            seq_length=256,
            trust_remote_code=trust_remote_code,
            hadamard=hadamard,
        )
    if model_requires_proxy and auto_proxy_sensitivity:
        logger.warning(
            f"oQ{oq_level:g}: calibration footprint ({format_bytes(calibration_bytes, decimals=1)}) "
            f"exceeds the {format_bytes(int(model_limit_bytes), decimals=1)} "
            f"full-model calibration limit. Auto-building a uniform "
            f"{_PROXY_QUANT_BITS}-bit proxy on disk so sensitivity "
            "measurement stays data-driven."
        )
        try:
            proxy_dir = ensure_proxy()
            logger.info(
                f"oQ{oq_level:g}: proxy ready at {proxy_dir}, measuring sensitivity"
            )
            return _measure_sensitivity_from_quantized_model(
                str(proxy_dir),
                config,
                oq_level,
                num_samples=_SENS_NUM_SAMPLES,
                seq_length=256,
                trust_remote_code=trust_remote_code,
                hadamard=hadamard,
            )
        except Exception as e:
            raise RuntimeError(
                f"oQ{oq_level:g}: auto-proxy sensitivity failed ({e}). "
                "Pass sensitivity_model_path with a pre-quantized version "
                "of this model, or run on a machine with enough RAM for "
                "full-fp16 sensitivity measurement."
            ) from e
        finally:
            cleanup_proxy()
    if model_requires_proxy:
        raise RuntimeError(
            f"oQ{oq_level:g}: model exceeds {int(_MAX_MODEL_RAM_FRACTION * 100)}% "
            "of live calibration memory and auto_proxy_sensitivity is disabled. "
            "Enable auto_proxy_sensitivity, pass sensitivity_model_path "
            "with a pre-quantized version of this model, or run on a "
            "machine with enough RAM."
        )
    logger.info(f"oQ{oq_level:g}: measuring layer sensitivity for streaming path")
    return _measure_sensitivity(
        model_path,
        config,
        oq_level,
        num_samples=_SENS_NUM_SAMPLES,
        seq_length=256,
        trust_remote_code=trust_remote_code,
        hadamard=hadamard,
    )


def quantize_oq_streaming(
    model_path: str,
    output_path: str,
    oq_level: int | float,
    group_size: int = 64,
    progress_callback: Callable[[str, float], None] | None = None,
    text_only: bool = False,
    target_bpw: float | None = None,
    hard_cap_bpw: float | None = None,
    sensitivity_model_path: str = "",
    dtype: str = "bfloat16",
    preserve_mtp: bool = False,
    auto_proxy_sensitivity: bool = True,
    trust_remote_code: bool = False,
    enhanced: bool = False,
    imatrix_cache_path: str = "",
    imatrix_reuse_cache: bool = True,
    imatrix_strict: bool = False,
    imatrix_num_samples: int = 128,
    imatrix_seq_length: int = 512,
    sensitivity_map_override: dict[int | str, float] | None = None,
    stream_calibration: bool | None = None,
    preserve_ngram_table: bool = False,
    hadamard: bool = False,
) -> None:
    """Tensor-by-tensor quantization. Memory: ~3-4GB regardless of model size.

    Reads tensors one at a time from safetensors, quantizes with the universal
    predicate, and writes output shards. Never loads the full model.

    Args:
        model_path: Path to source model directory.
        output_path: Path for output (must not exist).
        oq_level: Quantization level from OQ_LEVELS.
        group_size: Default quantization group size.
        progress_callback: Optional fn(phase_name, progress_pct) for updates.
        text_only: Skip vision encoder weights for VLM models.
        dtype: Target fp dtype for non-quantized weights and quant scales/biases.
            Must be "bfloat16" (default) or "float16". float16 yields ~20%
            faster prefill on M1/M2 Apple Silicon (native fp16 support), but
            is unsupported for DeepSeek V4.
        preserve_mtp: Keep mtp.* tensors and config fields in the output so
            supported models retain Lightning MTP after quantization, including
            V4.1 DSpark draft stages used by server verification. Stashes mtp.*
            keys around the model.sanitize() call (which would otherwise
            strip them) and re-merges. When False (default), mtp.* tensors
            are stripped *and* the output config's mtp_num_hidden_layers /
            num_nextn_predict_layers are normalized to 0 to keep the
            quantized model self-consistent.
        auto_proxy_sensitivity: When True (default) and the source checkpoint
            exceeds 75% of live system/Metal calibration capacity,
            automatically build a temporary uniform 4-bit proxy on disk and
            run sensitivity measurement on it,
            preserving oQ's data-driven mixed-precision allocation. When
            False, the quantization aborts on RAM-exceeding models with a
            RuntimeError so callers always get a real sensitivity-driven
            output. Ignored if sensitivity_model_path is set explicitly.
        trust_remote_code: Forwarded to mlx-lm/mlx-vlm model loads when a
            checkpoint requires custom model code.
        enhanced: Enable oQe imatrix-weighted quantization. When False, the
            existing oQ streaming path is unchanged.
        imatrix_cache_path: oQe native imatrix cache path. Required when
            enhanced is True; the admin manager supplies an automatic path.
        imatrix_reuse_cache: Reuse a compatible imatrix cache if present.
        imatrix_strict: Fail on missing or mismatched imatrix entries instead
            of falling back to standard oQ quantization for those tensors.
        imatrix_num_samples: Calibration sample count for imatrix collection.
        imatrix_seq_length: Calibration sequence length for imatrix collection.
        sensitivity_map_override: Optional explicit positive layer-priority
            scores. When supplied, skips cached/measured sensitivity and the
            sensitivity proxy path. Missing layers receive score zero. This
            does not skip oQe imatrix calibration when enhanced is True.
        stream_calibration: Collect the oQe imatrix by streaming one decoder
            layer at a time from the source checkpoint instead of loading a
            whole model. Calibrates the real weights with a single layer
            resident, so it needs no RAM-safe proxy. Sensitivity measurement
            streams too: fused into the same sweep when the imatrix is
            freshly collected (one weight load serves both passes), or as a
            standalone streamed pass on an imatrix cache hit. An existing
            oq_sensitivity_map.json or an explicit sensitivity_model_path
            still wins over both. None (default) auto-enables streaming when
            the source exceeds the RAM budget. The streamed sourcer supports
            the MiniMax-M3 (minimax_m3_vl) and Qwen4-Exp (qwen4_exp) layouts,
            so the auto rule stays on the RAM-safe proxy for every other
            model_type, and an explicit stream_calibration=True on an
            unsupported layout raises a ValueError up front instead of
            failing deep in the sourcer. Only consulted when enhanced is True.
            Inkling 2 never builds a proxy: its packed source is calibrated
            resident and needs that much live memory, and the DSpark draft
            is copied with the config's mtp_config whatever preserve_mtp says.
        preserve_ngram_table: Write the qwen4_exp N-gram PLE table
            (``ple_embedding.ngram_embedding`` shard tensors) unquantized, in
            the checkpoint dtype, instead of at the selected oQ level. The
            table can then be quantized separately (its measured
            sensitivity is far below the core's), and a passthrough leaves
            no per-layer quantization entry so loaders treat the shards as
            plain weights. DeepSeek V4.1 keeps its Engram tables in the
            official FP8 storage instead of 4-bit affine. No effect on other
            model types.
        hadamard: Build oQh: the decoder linears become rotated uniform codes
            with one scale per row (see omlx/oqh/format.py), quantized against
            their input Gram. The bytes the affine plan gives them buy the
            widths (see oqh.targets.reinvest), so the size stays the same.
            Implies the oQe calibration. It needs the original weights, so a
            source that only a proxy can calibrate is refused.
    """
    if oq_level not in OQ_LEVELS:
        raise ValueError(
            f"Invalid oQ level {oq_level}. Must be one of {sorted(OQ_LEVELS)}"
        )
    if dtype not in OQ_DTYPES:
        raise ValueError(f"Invalid dtype {dtype!r}. Must be one of {OQ_DTYPES}")
    target_dtype = mx.bfloat16 if dtype == "bfloat16" else mx.float16
    if hadamard:
        enhanced = True

    source, output = Path(model_path), Path(output_path)
    if output.exists():
        raise ValueError(f"Output directory already exists: {output_path}")

    _progress_last_log = {"time": 0.0, "pct": -100.0, "detail": ""}

    def cb(
        phase: str,
        pct: float,
        detail: str = "",
        meta: dict[str, Any] | None = None,
    ) -> None:
        _emit_progress(progress_callback, phase, pct, detail, meta)
        now = _time.monotonic()
        if (
            pct >= 100.0
            or pct - float(_progress_last_log["pct"]) >= 2.0
            or now - float(_progress_last_log["time"]) >= 10.0
            or (detail and detail != _progress_last_log["detail"])
        ):
            logger.info(
                "oQ%s progress %.1f%%: %s", f"{oq_level:g}", pct, detail or phase
            )
            _progress_last_log.update({"time": now, "pct": pct, "detail": detail})

    config = source_config(source)
    normalized_model_type = str(config.get("model_type", "")).lower().replace("-", "_")
    if inkling2_layout.is_inkling2(config):
        apply_inkling2_patch()
    mimo_multimodal = (
        normalized_model_type in {"mimo_v2", "mimo_v2_flash"}
        and _has_vision_subconfig(config)
        and not text_only
    )
    if hadamard and not oqh_targets.supports(config):
        raise ValueError(
            f"oQh does not support model_type {config.get('model_type')!r}"
        )
    oqh_cap = hadamard and oqh_targets.scheme_for(config).max_level
    if oqh_cap and oq_level >= oqh_cap:
        raise ValueError(
            f"oQh for model_type {config.get('model_type')!r} takes levels "
            f"below oQ{oqh_cap:g}"
        )
    if normalized_model_type == "deepseek_v41":
        from .patches.deepseek_v41.oq import quantize as quantize_v41

        return quantize_v41(
            source,
            output,
            oq_level=oq_level,
            enhanced=enhanced,
            group_size=group_size,
            sensitivity_model_path=sensitivity_model_path,
            sensitivity_map_override=sensitivity_map_override,
            imatrix_cache_path=imatrix_cache_path,
            imatrix_reuse_cache=imatrix_reuse_cache,
            imatrix_strict=imatrix_strict,
            imatrix_num_samples=imatrix_num_samples,
            imatrix_seq_length=imatrix_seq_length,
            preserve_mtp=preserve_mtp,
            target_bpw=target_bpw,
            hard_cap_bpw=hard_cap_bpw,
            text_only=text_only,
            dtype=dtype,
            progress_callback=progress_callback,
            preserve_ngram_table=preserve_ngram_table,
            hadamard=hadamard,
        )
    if (
        normalized_model_type in MLX_LM_TEXT_ONLY_MODEL_TYPES
        and _has_vision_subconfig(config)
        and not text_only
        and not mimo_multimodal
    ):
        logger.warning(
            "oQ only supports the %s text backbone; enabling text-only output",
            config.get("model_type"),
        )
        text_only = True
    _validate_oq_dtype_for_model(config, dtype)
    ernie5_5_oq.check_level(config, oq_level)
    mistral_large5_oq.check_level(config, oq_level)
    oq_level, keep_routed_up = mistral_large5_oq.plan_level(config, oq_level)
    kind = decision_kind(source, config)
    if kind == "d3":
        if text_only:
            raise ValueError(
                "Decision 3.0 reads images with its vision tower; text-only "
                "output is not supported"
            )
        if (
            json.loads((source / D3_DECISION_CONFIG).read_text()).get("attention_mode")
            == "noncausal_full_attention"
        ):
            config["_oq_noncausal_attention"] = True
    elif kind == "nemotron":
        config["_oq_noncausal_attention"] = True
    static_sensitivity_map = _normalize_sensitivity_map_override(
        config, sensitivity_map_override
    )
    if _configure_minimax_shared_expert_layout(config, oq_level):
        logger.info(
            "oQ%s: MiniMax M3 shared expert will remain separate for mixed-bit "
            "quantization",
            f"{oq_level:g}",
        )
    config["_oq_use_budget_plan"] = oq_level in _OQ_BPW_TARGETS
    capture_skip = _muse_spark_passthrough_capture_skip(config, oq_level, group_size)
    if capture_skip:
        config["_oq_imatrix_capture_skip"] = capture_skip

    output.mkdir(parents=True, exist_ok=True)
    cb("loading", 5.0, "Reading model config")

    weight_files = _source_weight_files(source)
    if not weight_files:
        raise ValueError(f"No .safetensors files found in {model_path}")
    cb("loading", 8.0, "Indexing source weights")

    all_weights = _LazyTensorIndex(
        weight_files,
        allow_mxfp8_scale_inv_passthrough=_uses_minimax_mxfp8_scale_inv_source(config),
        config=config,
    )
    if inkling2_layout.is_inkling2(config):
        capture_skip = _inkling2_passthrough_capture_skip(
            all_weights, config, oq_level, group_size
        )
        if capture_skip:
            config["_oq_imatrix_capture_skip"] = capture_skip
    if (
        preserve_mtp
        and not any(_is_mtp_tensor(k) for k in all_weights.keys())
        and not _source_has_nextn_tensors(all_weights.keys(), config)
    ):
        logger.warning(
            "Preserve MTP requested for %s, but no mtp.* tensors were found "
            "in the checkpoint; disabling MTP preservation",
            source.name,
        )
        preserve_mtp = False

    logger.info(
        f"oQ{oq_level:g} streaming: {len(all_weights)} tensors in "
        f"{len(weight_files)} shards"
    )

    from omlx.settings import get_system_memory as _get_system_memory

    _calibration_bytes = _calibration_footprint_bytes(
        all_weights, _checkpoint_storage_bytes(weight_files), config
    )
    _calibration_budget = _calibration_memory_budget(
        _calibration_bytes,
        fallback_system_bytes=_get_system_memory(),
        model_fraction=(
            1.0 if inkling2_layout.is_inkling2(config) else _MAX_MODEL_RAM_FRACTION
        ),
    )
    _model_requires_proxy = bool(_calibration_budget["requires_proxy"])
    if _model_requires_proxy and static_sensitivity_map is None:
        logger.info(
            f"oQ{oq_level:g}: calibration footprint ({format_bytes(_calibration_bytes, decimals=1)}) "
            f"exceeds {int(_MAX_MODEL_RAM_FRACTION * 100)}% of calibration capacity "
            f"({format_bytes(int(_calibration_budget['capacity_bytes']), decimals=1)}; "
            f"limit={format_bytes(int(_calibration_budget['model_limit_bytes']), decimals=1)}, "
            f"system available={format_bytes(int(_calibration_budget['system_available_bytes']), decimals=1)}, "
            f"Metal available={format_bytes(int(_calibration_budget['metal_available_bytes']), decimals=1)}). "
            "Full-model calibration will use a proxy."
        )
    elif _model_requires_proxy:
        logger.info(
            "oQ%s: static sensitivity override supplied; skipping the "
            "full-model sensitivity proxy",
            f"{oq_level:g}",
        )

    _ram_safe_proxy_dir: Path | None = None

    def _build_proxy() -> Path:
        nonlocal _ram_safe_proxy_dir
        if _ram_safe_proxy_dir is None and (
            inkling2_layout.is_inkling2(config)
            or normalized_model_type == mistral_large5_oq.MODEL_TYPE
        ):
            raise RuntimeError(
                f"{config.get('model_type')} calibrates on its source model, which needs {format_bytes(_calibration_bytes, decimals=1)} "
                f"of live memory but only {format_bytes(int(_calibration_budget['capacity_bytes']), decimals=1)} is available, "
                "and no smaller proxy exists. Stop other model servers, or pass sensitivity_map_override and an existing imatrix cache."
            )
        if _ram_safe_proxy_dir is None:
            logger.warning(
                f"oQ{oq_level:g}: calibration footprint ({format_bytes(_calibration_bytes, decimals=1)}) "
                f"exceeds the {format_bytes(int(_calibration_budget['model_limit_bytes']), decimals=1)} "
                f"full-model calibration limit. Building a uniform {_PROXY_QUANT_BITS}-bit proxy on disk for the calibration passes."
            )
            candidate = _build_proxy_for_sensitivity(
                model_path,
                config=config,
                dtype=dtype,
                working_dir=str(output.parent),
                trust_remote_code=trust_remote_code,
                preserve_mtp=preserve_mtp,
            )
            proxy_bytes = _checkpoint_storage_bytes(candidate.glob("*.safetensors"))
            proxy_resident = _calibration_resident_checkpoint_bytes(candidate, config)
            prebuild_cap = int(_calibration_budget["capacity_bytes"])
            prebuild_limit = int(_calibration_budget["model_limit_bytes"])
            if prebuild_cap > 0 and proxy_resident > prebuild_limit:
                shutil.rmtree(candidate, ignore_errors=True)
                raise RuntimeError(
                    "calibration proxy is still too large for the pre-build live memory budget "
                    f"(proxy={format_bytes(proxy_bytes, decimals=1)}, resident={format_bytes(proxy_resident, decimals=1)}, "
                    f"limit={format_bytes(prebuild_limit, decimals=1)}, capacity={format_bytes(prebuild_cap, decimals=1)})"
                )
            _ram_safe_proxy_dir = candidate
            logger.info(
                f"oQ{oq_level:g}: calibration proxy size {format_bytes(proxy_bytes, decimals=1)} on disk, "
                f"resident calibration footprint {format_bytes(proxy_resident, decimals=1)} within {format_bytes(prebuild_limit, decimals=1)} pre-build live memory limit"
            )
        return _ram_safe_proxy_dir

    def _cleanup_proxy() -> None:
        nonlocal _ram_safe_proxy_dir
        if _ram_safe_proxy_dir is not None and _ram_safe_proxy_dir.exists():
            shutil.rmtree(_ram_safe_proxy_dir, ignore_errors=True)
            logger.info(
                f"oQ{oq_level:g}: cleaned up calibration proxy at {_ram_safe_proxy_dir}"
            )
        _ram_safe_proxy_dir = None

    _ensure_ram_safe_proxy, _cleanup_ram_safe_proxy = _build_proxy, _cleanup_proxy

    cb("loading", 12.0, "Preparing quantization inputs")

    imatrix_data: OQImatrixData | None = None
    imatrix_report: dict[str, Any] | None = None
    streamed = _resolve_stream_calibration(
        stream_calibration,
        model_exceeds_ram=_model_requires_proxy,
        model_type=str(config.get("model_type", "")),
        block_fp8=_block_fp8_source(config),
    )
    if enhanced:
        if imatrix_num_samples < 1:
            raise ValueError("imatrix_num_samples must be >= 1")
        if imatrix_seq_length < 1:
            raise ValueError("imatrix_seq_length must be >= 1")
        if not imatrix_cache_path:
            imatrix_cache_path = str(
                output.parent
                / ".oqe_imatrix"
                / f"{source.name}-oQe-s{int(imatrix_num_samples)}-l{int(imatrix_seq_length)}.npz"
            )
        cb("imatrix", 13.0, "Preparing oQe imatrix calibration")
        if streamed:
            logger.info(
                f"oQ{oq_level:g}: oQe imatrix will stream one layer at a "
                "time from the source checkpoint (no calibration proxy)"
            )
        elif hadamard and _model_requires_proxy:
            raise ValueError(
                "oQh needs the original weights during calibration; this source "
                "only fits in memory through a proxy"
            )

        def _imatrix_load_path() -> str:
            cb("imatrix", 13.0, "Building RAM-safe proxy for imatrix calibration")
            return str(_ensure_ram_safe_proxy())

        try:
            imatrix_data = _load_or_collect_imatrix(
                model_path,
                config,
                cache_path=imatrix_cache_path,
                reuse_cache=imatrix_reuse_cache,
                num_samples=int(imatrix_num_samples),
                seq_length=int(imatrix_seq_length),
                strict=imatrix_strict,
                trust_remote_code=trust_remote_code,
                progress_callback=cb,
                progress_start=13.0,
                progress_end=18.0,
                load_path_factory=(
                    _imatrix_load_path
                    if (_model_requires_proxy and not streamed)
                    else None
                ),
                stream_calibration=streamed,
                require_mtp_entries=preserve_mtp,
            )
        except BaseException:
            _cleanup_ram_safe_proxy()
            raise
        cb("imatrix", 18.0, "oQe imatrix calibration ready")
        imatrix_report = {
            "enabled": True,
            "cache_path": imatrix_data.path,
            "cache_reused": imatrix_data.reused,
            "entry_count": len(imatrix_data.entries),
            "calib_dataset": imatrix_data.metadata.get(
                "calib_dataset", _OQE_CALIB_DATASET
            ),
            "collection": imatrix_data.metadata.get("collection", {}),
            "expert_coverage": imatrix_data.metadata.get("expert_coverage", {}),
            "applied": [],
            "missing": [],
            "mismatched": [],
            "zero_count_experts": 0,
        }

    sensitivity_map = _resolve_quant_sensitivity_map(
        model_path=model_path,
        config=config,
        oq_level=oq_level,
        trust_remote_code=trust_remote_code,
        static_sensitivity_map=static_sensitivity_map,
        sensitivity_map_path=Path(model_path, "oq_sensitivity_map.json"),
        sensitivity_model_path=sensitivity_model_path,
        streamed=streamed,
        model_requires_proxy=_model_requires_proxy,
        auto_proxy_sensitivity=auto_proxy_sensitivity,
        calibration_bytes=_calibration_bytes,
        model_limit_bytes=int(_calibration_budget["model_limit_bytes"]),
        ensure_proxy=_ensure_ram_safe_proxy,
        cleanup_proxy=_cleanup_ram_safe_proxy,
        hadamard=hadamard,
    )
    if not sensitivity_map:
        _cleanup_ram_safe_proxy()
        raise RuntimeError(
            f"oQ{oq_level:g}: sensitivity measurement produced no scores. "
            "Check the preceding log lines for the root cause (model load, "
            "calibration data, or layer discovery), and either fix it or "
            "pass an explicit sensitivity_model_path."
        )
    _cleanup_ram_safe_proxy()

    cb("loading", 19.0 if enhanced else 15.0, "Preparing quantization plan")

    source_model_type = _stream_source_model_type(config)
    if is_qwen4_exp_model_type(source_model_type):
        _qwen4_exp_apply_compat_patch()
    all_weights, cast_predicate, had_sanitizer = _discover_or_fallback_sanitize(
        all_weights,
        config,
        source=source,
        text_only=text_only,
        preserve_mtp=preserve_mtp,
        oq_level=oq_level,
        allow_eager=True,
        model_requires_proxy=_model_requires_proxy,
        calibration_bytes=_calibration_bytes,
        model_limit_bytes=int(_calibration_budget["model_limit_bytes"]),
        log_prefix=f"oQ{oq_level:g}",
    )
    if not had_sanitizer and (
        is_qwen4_exp_model_type(source_model_type) or source_model_type == "glm5_next"
    ):
        raise RuntimeError(
            f"no model sanitizer for {source_model_type}: refusing to quantize on raw "
            "checkpoint keys (the recipe's tensor rules would not match)"
        )

    config["_oq_non_quantizable"] = _build_non_quantizable_set(config)
    config["_oq_sensitivity_map"] = {str(k): v for k, v in sensitivity_map.items()}
    logger.info(f"oQ{oq_level:g}: sensitivity applied ({len(sensitivity_map)} layers)")
    if imatrix_report is not None:
        imatrix_report["sensitivity"] = config["_oq_sensitivity_map"]
        if "_oq_routed_sensitivity_map" in config:
            imatrix_report["routed_sensitivity"] = config["_oq_routed_sensitivity_map"]

    named_shapes = _collect_named_weight_shapes_from_weights(all_weights)
    if text_only:
        named_shapes = {
            k: v
            for k, v in named_shapes.items()
            if not _is_vision_tensor(k) and not _is_audio_tensor(k)
        }
    if not preserve_mtp:
        named_shapes = {k: v for k, v in named_shapes.items() if not _is_mtp_tensor(k)}

    fixed_overrides = {}
    if hasattr(all_weights, "pop_packed"):
        fixed_overrides = _collect_fixed_overrides(
            named_shapes, all_weights.source_quant_info, config, oq_level, group_size
        )
        if fixed_overrides:
            logger.info(
                f"oQ{oq_level:g}: {len(fixed_overrides)} pre-quantized tensors "
                "will pass through in source precision"
            )
    _level_targets = _bpw_targets_for_level(oq_level)
    if _level_targets is not None:
        plan = _build_quant_plan(
            _budgeted_shapes(named_shapes, config),
            config,
            oq_level,
            target_bpw=target_bpw if target_bpw is not None else _level_targets[0],
            hard_cap_bpw=(
                hard_cap_bpw if hard_cap_bpw is not None else _level_targets[1]
            ),
            fixed_overrides=fixed_overrides,
        )
        config["_oq_boost_map"] = plan.boost_map
        logger.info(
            f"oQ{oq_level:g}: quant plan -> {plan.effective_bpw:.2f} bpw "
            f"with {len(plan.boost_map)} boosts"
        )
    else:
        config["_oq_boost_map"] = {}
    if keep_routed_up:
        routed_up = mistral_large5_oq.routed_up_formats(named_shapes)
        config["_oq_boost_map"].update(routed_up)
        logger.info(
            f"oQ3.5: {len(routed_up)} routed up projections keep the release "
            "MXFP4 over the oQ3 plan"
        )

    oqh_plan: dict[str, int] = {}
    oqh_group = None
    if hadamard:
        oqh_plan = _plan_oqh_bits(
            _budgeted_shapes(named_shapes, config),
            config,
            oq_level,
            group_size,
            all_weights.source_quant_info,
        )
        oqh_group = oqh_targets.scheme_for(config).group_size(oq_level)
        logger.info(
            f"oQ{oq_level:g}: oQh plan covers {len(oqh_plan)} tensors, "
            + (f"group scales of {oqh_group}" if oqh_group else "row scales")
        )

    cb("loading", 20.0, "Starting tensor quantization")

    base_bits = _base_bits_for_level(oq_level)
    base_mode = _mode_for_bits(base_bits)
    base_gs = _gs_for_mode(base_bits, group_size)
    quantization_config = {"group_size": base_gs, "bits": base_bits, "mode": base_mode}
    start_time = _time.monotonic()
    eta_state = {"pct": -1, "time": 0.0, "processed": 0}
    total_bytes = _progress_total_bytes(all_weights, source)

    def _on_tensor(nbytes: int) -> None:
        eta_state["processed"] += nbytes
        processed = eta_state["processed"]
        elapsed = _time.monotonic() - start_time
        frac = min(max(processed / max(total_bytes, 1), 0.0), 1.0)
        pct = 20.0 + frac * 70.0
        display_pct = min(100, max(0, int(frac * 100)))
        if (
            display_pct == eta_state["pct"]
            and elapsed - eta_state["time"] < 2.0
            and frac < 1.0
        ):
            return
        eta_state["pct"], eta_state["time"] = display_pct, elapsed
        if elapsed > 1.0 and frac > 0.01:
            eta_secs = max(0.0, elapsed / frac * (1.0 - frac))
            mins, secs = int(eta_secs // 60), int(eta_secs % 60)
            cb(
                f"quantizing_eta|{display_pct}|100|{mins}:{secs:02d}",
                pct,
                f"Quantized {display_pct}% of tensor bytes; ETA {mins}:{secs:02d}",
                {
                    "processed_bytes": processed,
                    "total_bytes": total_bytes,
                    "eta_seconds": int(eta_secs),
                },
            )
        else:
            cb(
                f"quantizing_eta|{display_pct}|100|",
                pct,
                f"Quantized {display_pct}% of tensor bytes",
                {"processed_bytes": processed, "total_bytes": total_bytes},
            )

    folded_scales = _muse_spark_folded_scales(all_weights, config, oq_level, group_size)
    upstream_writer = None
    if _is_muse_spark(config):
        upstream_writer = muse_spark_layout.UpstreamWriter(
            config,
            centered_norms=not muse_spark_layout.is_upstream_layout(all_weights.keys()),
        )
    writer = _ShardWriter(
        output, upstream_writer=upstream_writer, log_prefix=f"oQ{oq_level:g}"
    )
    per_layer_config = _stream_quantize_tensors(
        all_weights,
        writer,
        config,
        target_dtype=target_dtype,
        cast_predicate=cast_predicate,
        base_spec=(base_bits, _gs_for_mode(base_bits, group_size), base_mode),
        get_spec=lambda name, _shape: _get_predicate_bits(
            name, config, oq_level, group_size
        ),
        text_only=text_only,
        preserve_mtp=preserve_mtp,
        preserve_ngram_table=preserve_ngram_table,
        oqh_plan=oqh_plan,
        imatrix_data=imatrix_data,
        imatrix_strict=imatrix_strict,
        imatrix_report=imatrix_report,
        folded_scales=folded_scales,
        on_tensor=_on_tensor,
    )

    minimax_nvfp4_experts = _is_minimax_m3_config(
        config
    ) and minimax_nvfp4.has_nvfp4_routed_experts(config)
    if minimax_nvfp4_experts:
        scale_tensors = minimax_nvfp4.routed_expert_scale_tensors(
            getattr(all_weights, "_lazy", all_weights), config, per_layer_config
        )
        writer.data.update(scale_tensors)
        for key in scale_tensors:
            base = key[: -len(".global_scale")]
            per_layer_config[base] = {**per_layer_config[base], "global_scale": True}

    del all_weights
    mx.synchronize()
    mx.clear_cache()

    writer.flush(finish_upstream=True)

    oqh_report = None
    if hadamard:
        oqh_report = _write_oqh_output(
            source,
            output,
            config,
            writer.weight_map,
            {**quantization_config, **per_layer_config},
            oqh_plan,
            target_dtype,
            writer.shard_idx,
            group_size=oqh_group,
            streamed=streamed,
            trust_remote_code=trust_remote_code,
            progress_callback=cb,
        )
        writer.shard_idx = oqh_report.pop("shards")

    writer.finalize_filenames()
    total_shards = writer.shard_idx

    if enhanced and upstream_writer is None and not hadamard:
        refine_report = _refine_oqe_output(
            source,
            output,
            config,
            writer.weight_map,
            {**quantization_config, **per_layer_config},
            streamed=streamed,
            requires_proxy=_model_requires_proxy,
            trust_remote_code=trust_remote_code,
            progress_callback=cb,
        )
        if imatrix_report is not None:
            imatrix_report["refine"] = refine_report

    cb("saving", 92.0, "Writing model metadata")

    has_decision_head = any(
        (source / name).is_file() for name in DECISION_SIDECAR_WEIGHTS
    )
    if total_shards > 1 or has_decision_head:
        writer.write_index()

    bundled_draft = inkling2_layout.is_inkling2(
        config
    ) and inkling2_layout.has_bundled_draft(source)
    _finalize_quant_config(
        source,
        output,
        config,
        quantization_config,
        per_layer_config,
        dtype,
        preserve_mtp=preserve_mtp,
        text_only=text_only,
        bundled_draft=bundled_draft,
        resolve_eos=True,
        trust_remote_code=trust_remote_code,
        upstream_writer=upstream_writer,
        oqh_report=oqh_report,
        imatrix_report=imatrix_report,
        minimax_nvfp4_experts=minimax_nvfp4_experts,
    )
    for name in DECISION_SIDECAR_FILES:
        if (source / name).is_file():
            shutil.copy(source / name, output / name)
    if not text_only:
        _copy_bundled_drafts(source, output)
    if inkling2_layout.is_inkling2(config):
        inkling2_layout.copy_bundled_draft(source, output)
    if mimo_multimodal:
        from .patches.mimo_v2.omnimodal import export_sidecars

        export_sidecars(source, output, config)

    cb("saving", 100.0, "Quantized model saved")
    logger.info(
        f"oQ{oq_level:g} streaming: completed -> {output_path} ({total_shards} shards)"
    )


_SENS_NUM_SAMPLES = 64
_SENS_SEQ_LENGTH = 256
# Calibration subsampling uses a fixed key so repeated quants of the same
# source select the same samples (#2293). Keyed draws leave the global RNG
# stream untouched.
_CALIB_SAMPLE_SEED = 0
_OQE_CALIB_DATASET = "oqe_code_multilingual"
_OQE_REFINE_CALIB_DATASET = "oqe_refine"
_OQE_IMATRIX_FORMAT = "omlx-oqe-imatrix-cache"
_OQE_MAX_SAMPLE_MULTIPLIER = 8
_OQE_MAX_ADAPTIVE_SAMPLES = 1024
_OQE_MIN_EXPERT_COUNT = 16
_OQE_MIN_EXPERT_COUNT_PERCENTILE = 5
_OQE_SWITCH_LINEAR_CLASSES = {"SwitchLinear", "QuantizedSwitchLinear", "ExpertProj"}


def _is_oqe_switch_module(module) -> bool:
    return type(module).__name__ in _OQE_SWITCH_LINEAR_CLASSES or (
        type(module).__name__ == "QuantizedProjection"
        and getattr(module.weight, "ndim", 0) == 3
    )


_OQE_MULTI_LINEAR_CLASSES = {"MultiLinear", "QuantizedMultiLinear"}
_SENS_CODE_ROW_SHARE = 0.25
_OQ_MULTILINGUAL_KEYS = (
    "en",
    "ko",
    "zh",
    "ja",
    "tool_calling",
    "reasoning",
)
_OQE_CODE_MULTILINGUAL_KEYS = (
    "tool_calling",
    "chat",
    "mixed",
    "reasoning",
    "code",
    "en",
    "ko",
    "zh",
    "ja",
    "bartowski",
)


CALIB_DATASETS = {
    "default": "Built-in (General)",
    "wikitext": "WikiText-2",
    "c4": "C4 (Web Crawl)",
    "code": "Code (StarCoder)",
    "multilingual": "Multilingual (CulturaX)",
    "code_multilingual": "Code + Multilingual + Reasoning",
    _OQE_CALIB_DATASET: "oQe Balanced Code + Multilingual + Tool/Reasoning",
}


def _load_calibration_data(
    tokenizer,
    dataset: str = "code_multilingual",
    num_samples: int = _SENS_NUM_SAMPLES,
    seq_length: int = _SENS_SEQ_LENGTH,
):
    """Load calibration data for sensitivity measurement.

    Uses built-in calibration data by default (no download needed).
    Built-in data includes English, code, Korean, Chinese, Japanese.

    Args:
        tokenizer: Model tokenizer.
        dataset: "code_multilingual" (built-in default), "code", "multilingual",
                 "default" (mlx-lm generic), or HuggingFace dataset names.
        num_samples: Number of calibration samples.
        seq_length: Sequence length per sample.

    Returns:
        MLX array of shape (num_samples, seq_length) or None on failure.
    """
    if dataset == _OQE_REFINE_CALIB_DATASET:
        return _load_oqe_refine_calibration(tokenizer, num_samples, seq_length)
    if dataset == _OQE_CALIB_DATASET:
        # oQe (enhanced=True) requests this built-in corpus by name. If the data
        # file is not present in the installed package, the generic handler below
        # would swallow the error and silently calibrate the imatrix on a smaller,
        # different corpus, producing a subtly worse enhanced model with no signal
        # to the caller. Fail loudly instead: a missing built-in data file is a
        # broken installation the user cannot fix by retrying. See package-data in
        # pyproject.toml, which must ship oqe_calibration_data.json.
        oqe_path = Path(__file__).parent / "oqe_calibration_data.json"
        if not oqe_path.exists():
            raise FileNotFoundError(
                f"oQe calibration corpus not found at {oqe_path}. This file ships "
                "with omlx but is missing from the current installation, so "
                "enhanced quantization cannot calibrate correctly. Reinstall omlx "
                "from a distribution that includes oqe_calibration_data.json."
            )
    if dataset in ("code_multilingual", "code", "multilingual", _OQE_CALIB_DATASET):
        try:
            return _load_builtin_calibration(
                tokenizer, dataset, num_samples, seq_length
            )
        except Exception as e:
            logger.warning(
                f"Built-in calibration failed: {e}, falling back to mlx-lm default"
            )

    if dataset == "default":
        try:
            from mlx_lm.quant.utils import load_data

            return load_data(
                tokenizer, num_samples=num_samples, sequence_length=seq_length
            )
        except ImportError:
            logger.warning("mlx_lm.quant.utils.load_data not available")
            return None

    try:
        return _load_hf_calibration(tokenizer, dataset, num_samples, seq_length)
    except Exception as e:
        logger.warning(f"Failed to load {dataset}: {e}, falling back to built-in")

    try:
        return _load_builtin_calibration(
            tokenizer, "code_multilingual", num_samples, seq_length
        )
    except Exception:
        return None


def _encoded_ids(tokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if isinstance(ids, list):
        return ids
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)


def _load_builtin_calibration(
    tokenizer, dataset: str, num_samples: int, seq_length: int
):
    """Load from built-in calibration JSON files shipped with the package."""
    import mlx.core as mx

    data_file = (
        "oqe_calibration_data.json"
        if dataset == _OQE_CALIB_DATASET
        else "oq_calibration_data.json"
    )
    data_path = Path(__file__).parent / data_file
    if not data_path.exists():
        raise FileNotFoundError(f"Built-in calibration data not found: {data_path}")

    with open(data_path, encoding="utf-8") as f:
        all_data = json.load(f)

    if dataset == _OQE_CALIB_DATASET:
        texts = []
        for key in _OQE_CODE_MULTILINGUAL_KEYS:
            texts.extend(all_data.get(key, []))
    elif dataset == "code_multilingual":
        code = json.loads(
            (Path(__file__).parent / "oqe_calibration_data.json").read_text(
                encoding="utf-8"
            )
        )["code"]
        prose = [t for key in _OQ_MULTILINGUAL_KEYS for t in all_data.get(key, [])]
        code_rows = round(num_samples * _SENS_CODE_ROW_SHARE)
        return mx.concatenate(
            [
                _calibration_rows(tokenizer, code, code_rows, seq_length),
                _calibration_rows(
                    tokenizer, prose, num_samples - code_rows, seq_length
                ),
            ]
        )
    elif dataset == "code":
        texts = all_data.get("code", []) + all_data.get("en", [])
    elif dataset == "multilingual":
        texts = []
        for key in ("en", "ko", "zh", "ja"):
            texts.extend(all_data.get(key, []))
    else:
        texts = []
        for v in all_data.values():
            texts.extend(v)

    logger.info(f"Built-in calibration ({dataset})")
    return _calibration_rows(tokenizer, texts, num_samples, seq_length)


def _calibration_rows(tokenizer, texts: list, num_samples: int, seq_length: int):
    if not texts:
        raise ValueError("No calibration text available")

    total_kb = sum(len(t) for t in texts) // 1024
    logger.info(f"Built-in calibration: {len(texts)} texts, {total_kb} KB")

    all_ids = [i for text in texts for i in _encoded_ids(tokenizer, text)]
    tokens = mx.array(all_ids)

    usable = (tokens.size // seq_length) * seq_length
    if usable == 0:
        raise ValueError(f"Not enough tokens ({tokens.size} < {seq_length})")
    tokens = tokens[:usable].reshape(-1, seq_length)

    if num_samples > 0 and tokens.shape[0] > num_samples:
        indices = mx.random.permutation(
            tokens.shape[0], key=mx.random.key(_CALIB_SAMPLE_SEED)
        )[:num_samples]
        tokens = tokens[indices]

    logger.info(f"Calibration: {tokens.shape[0]} samples x {seq_length} tokens")
    return tokens


def _load_hf_calibration(tokenizer, dataset: str, num_samples: int, seq_length: int):
    """Load calibration data from HuggingFace datasets."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets library required for non-default calibration. "
            "Install with: pip install datasets"
        )

    logger.info(f"Loading calibration dataset: {dataset}")

    def _stream_texts(
        path: str,
        name: str,
        split: str,
        field: str,
        limit: int,
        warn: str | None = None,
    ):
        try:
            ds = load_dataset(path, name, split=split, streaming=True)
            return [item[field] for i, item in enumerate(ds) if i < limit]
        except Exception:
            if warn:
                logger.warning(warn)
            return []

    if dataset == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        texts = "\n".join(t for t in ds["text"] if t.strip())
    elif dataset in ("c4", "code"):
        spec = (
            ("allenai/c4", "en", "validation", "text")
            if dataset == "c4"
            else ("bigcode/starcoderdata", "python", "train", "content")
        )
        texts = "\n".join(_stream_texts(*spec, num_samples * 2))
    elif dataset == "multilingual":
        langs = ["en", "ko", "zh", "ja", "de", "fr", "es"]
        per_lang = max(1, num_samples // len(langs))
        texts = "\n".join(
            t
            for lang in langs
            for t in _stream_texts(
                "uonlp/CulturaX",
                lang,
                "train",
                "text",
                per_lang * 2,
                f"Failed to load CulturaX/{lang}, skipping",
            )
        )
    elif dataset == "code_multilingual":
        half = max(1, num_samples // 2)
        all_t = _stream_texts(
            "bigcode/starcoderdata",
            "python",
            "train",
            "content",
            half * 2,
            "Failed to load code dataset",
        )
        for lang in ("en", "ko", "zh", "ja"):
            all_t.extend(
                _stream_texts("uonlp/CulturaX", lang, "train", "text", half // 2)
            )
        texts = "\n".join(all_t)
    else:
        raise ValueError(f"Unknown calibration dataset: {dataset}")

    if not texts:
        raise ValueError(f"No text loaded from {dataset}")

    tokens = mx.array(_encoded_ids(tokenizer, texts))
    usable = (tokens.size // seq_length) * seq_length
    if usable == 0:
        raise ValueError(f"Not enough tokens from {dataset} (got {tokens.size})")
    tokens = tokens[:usable].reshape(-1, seq_length)
    if num_samples > 0 and tokens.shape[0] > num_samples:
        tokens = tokens[
            mx.random.permutation(
                tokens.shape[0], key=mx.random.key(_CALIB_SAMPLE_SEED)
            )[:num_samples]
        ]
    logger.info(
        f"Calibration: {tokens.shape[0]} samples × {seq_length} tokens from {dataset}"
    )
    return tokens


def _find_model_layers(model):
    """Find embedding function and transformer layers in the model."""
    mt = getattr(model, "model_type", None)
    if mt == "muse_spark":
        return model.model.language_model.embed, model.layers
    if inkling2_layout.is_inkling2_model(model):
        return inkling2_layout.embed_fn(model), inkling2_layout.walk_layers(model)
    if mt == "deepseek_v41":
        return model.language_model.embed, model.language_model.layers
    if mt == "spark2_5":
        return model.model.embedding, model.model.layers

    inner = getattr(model, "model", None)
    if inner is not None:
        if hasattr(inner, "embed_tokens"):
            return inner.embed_tokens, inner.layers
        if hasattr(inner, "word_embeddings"):
            return inner.word_embeddings, inner.layers

    lm = getattr(model, "language_model", None)
    lm_inner = getattr(lm, "model", None) if lm is not None else None
    if lm_inner is not None and hasattr(lm_inner, "embed_tokens"):
        embed_fn = (
            lm_inner.embed
            if callable(getattr(lm_inner, "embed", None))
            and getattr(lm_inner, "embed_norm", None) is not None
            else lm_inner.embed_tokens
        )
        return embed_fn, lm_inner.layers
    if lm is not None and hasattr(lm, "embed_tokens"):
        return lm.embed_tokens, lm.layers
    if hasattr(model, "embed_tokens"):
        return model.embed_tokens, model.layers
    if hasattr(model, "backbone") and hasattr(model.backbone, "embeddings"):
        return model.backbone.embeddings, model.layers
    if getattr(lm, "model_type", None) in _NEMOTRON_H_MODEL_TYPES:
        return lm.backbone.embeddings, lm.layers
    return None, None


_GEMMA4_LAYER_STATE_KIND = "gemma4_shared_kv"
_QWEN4_EXP_LAYER_STATE_KIND = "qwen4_exp"
_GLM5_NEXT_LAYER_STATE_KIND = "glm5_next"
_EMBEDDING_GEMMA2_LAYER_STATE_KIND = "embedding_gemma2"
_FLINT_LAYER_STATE_KIND = "flint"
_DEEPSEEK_V4_LAYER_STATE_KIND = "deepseek_v4"
_KIMI_K3_LAYER_STATE_KIND = "kimi_k3"
_LLAMA4_SCALED_LAYER_STATE_KIND = "llama4_attn_scale"
_INKLING2_LAYER_STATE_KIND = "inkling2"


def _find_layer_model(model, layers):
    """Return the module that owns ``layers`` and the layer-level helpers."""
    # Check the deepest language module first. VLM wrappers may expose a
    # delegated ``layers`` property while keeping the Gemma 4 text config and
    # layer-walk helpers only on ``language_model.model``.
    candidates = []
    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        language_core = getattr(language_model, "model", None)
        if language_core is not None:
            candidates.append(language_core)
        candidates.append(language_model)
    model_core = getattr(model, "model", None)
    if model_core is not None:
        candidates.append(model_core)
    candidates.append(model)

    seen = set()
    for candidate in candidates:
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if getattr(candidate, "layers", None) is layers:
            return candidate
    return None


def _object_config_int(config, key: str, default: int = 0) -> int:
    if isinstance(config, dict):
        value = config.get(key, default)
    else:
        value = getattr(config, key, default)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return int(default)


def _prepare_gemma4_layer_inputs(model, layers, calib_data, inputs):
    """Build the stateful Gemma 4 layer-walk inputs."""
    layer_model = _find_layer_model(model, layers)
    layer_config = (
        getattr(layer_model, "config", None) if layer_model is not None else None
    )
    if layer_config is None:
        return None
    mt = (
        layer_config.get("model_type", "")
        if isinstance(layer_config, dict)
        else getattr(layer_config, "model_type", "")
    ).lower()
    if not mt.startswith("gemma4"):
        return None
    num_layers = len(layers)
    num_kv_shared = _object_config_int(layer_config, "num_kv_shared_layers")
    if not 0 <= num_kv_shared <= num_layers:
        raise RuntimeError(
            f"Gemma 4 calibration has an invalid shared-KV layout: layers={num_layers}, shared={num_kv_shared}"
        )
    raw_inputs = inputs
    inputs = raw_inputs * getattr(layer_model, "embed_scale", 1.0)
    if _object_config_int(layer_config, "hidden_size_per_layer_input") > 0:
        get_pli = getattr(layer_model, "get_per_layer_inputs", None)
        proj_pli = getattr(layer_model, "project_per_layer_inputs", None)
        if callable(get_pli) and callable(proj_pli):
            pli = proj_pli(inputs, get_pli(calib_data))
        else:
            get_pli = getattr(layer_model, "_get_per_layer_inputs", None)
            proj_pli = getattr(layer_model, "_project_per_layer_inputs", None)
            if not (callable(get_pli) and callable(proj_pli)):
                raise RuntimeError(
                    f"Gemma 4 calibration cannot build per-layer inputs for {type(layer_model).__name__}"
                )
            pli = proj_pli(inputs, get_pli(calib_data, raw_inputs))
        if getattr(pli, "ndim", 0) != 4 or int(pli.shape[2]) != num_layers:
            raise RuntimeError(
                f"Gemma 4 calibration produced invalid per-layer inputs: shape={getattr(pli, 'shape', None)}, layers={num_layers}"
            )
        per_layer_inputs = [pli[:, :, idx, :] for idx in range(num_layers)]
    else:
        per_layer_inputs = [None] * num_layers

    make_masks = getattr(layer_model, "_make_masks", None)
    if not callable(make_masks):
        raise RuntimeError(
            "Gemma 4 calibration cannot build the model attention-mask schedule"
        )
    layer_masks = list(make_masks(inputs, [None] * num_layers))
    if len(layer_masks) != num_layers:
        raise RuntimeError(
            f"Gemma 4 calibration produced an invalid mask schedule: masks={len(layer_masks)}, layers={num_layers}"
        )
    previous_kvs = list(getattr(layer_model, "previous_kvs", range(num_layers)))
    if len(previous_kvs) != num_layers or any(
        not 0 <= int(p) <= idx for idx, p in enumerate(previous_kvs)
    ):
        raise RuntimeError("Gemma 4 calibration produced an invalid shared-KV schedule")
    return (
        inputs,
        layer_masks,
        {
            "kind": _GEMMA4_LAYER_STATE_KIND,
            "per_layer_inputs": per_layer_inputs,
            "previous_kvs": previous_kvs,
            "intermediates": [(None, None)] * num_layers,
        },
    )


def _expand_hc_streams(inputs, hc_mult: int):
    return mx.contiguous(
        mx.broadcast_to(
            inputs[:, :, None, :],
            (inputs.shape[0], inputs.shape[1], hc_mult, inputs.shape[2]),
        )
    )


def _qwen4_exp_walk_state(
    hc_count: int,
    hidden_size: int,
    layer_types_or_layers,
    calib_data,
    inputs,
    *,
    from_layers: bool = False,
):
    if (
        hc_count <= 0
        or hidden_size <= 0
        or (not from_layers and not layer_types_or_layers)
    ):
        raise RuntimeError(
            "Qwen4-Exp calibration requires positive hc_count, hidden_size and layer_types"
        )
    expected_width = hc_count * hidden_size
    if int(inputs.shape[-1]) == hidden_size:
        inputs = mx.tile(inputs, (1, 1, hc_count))
    elif int(inputs.shape[-1]) != expected_width:
        raise RuntimeError(
            "Qwen4-Exp calibration received an invalid hidden width: "
            f"{int(inputs.shape[-1])} (expected {hidden_size} or {expected_width})"
        )
    seq_len = int(calib_data.shape[1])
    causal = nn.MultiHeadAttention.create_additive_causal_mask(seq_len).astype(
        inputs.dtype
    )
    if from_layers:
        layer_masks = [
            None if bool(getattr(layer, "is_linear", False)) else causal
            for layer in layer_types_or_layers
        ]
    else:
        layer_masks = [
            None if lt == "linear_attention" else causal for lt in layer_types_or_layers
        ]
    position_ids = mx.broadcast_to(
        mx.arange(seq_len, dtype=mx.int32)[None],
        (int(calib_data.shape[0]), seq_len),
    )
    return inputs, layer_masks, position_ids


def _prepare_qwen4_exp_layer_inputs(model, layers, calib_data, inputs):
    """Build Qwen4-Exp's hyper-connection layer-walk inputs."""
    layer_model = _find_layer_model(model, layers)
    if layer_model is None:
        return None
    args = getattr(layer_model, "args", None)
    model_type = str(getattr(args, "model_type", "")).lower()
    if not is_qwen4_exp_model_type(model_type):
        return None
    inputs, layer_masks, position_ids = _qwen4_exp_walk_state(
        _object_config_int(args, "hc_count"),
        _object_config_int(args, "hidden_size"),
        layers,
        calib_data,
        inputs,
        from_layers=True,
    )
    return (
        inputs,
        layer_masks,
        {
            "kind": _QWEN4_EXP_LAYER_STATE_KIND,
            "input_ids": calib_data,
            "position_ids": position_ids,
        },
    )


def _prepare_embedding_gemma2_layer_inputs(model, layers, calib_data, inputs):
    """Build EmbeddingGemma 2's encoder layer-walk inputs.

    The text encoder is bidirectional: full layers see every token and sliding
    layers see tokens within ``sliding_window``. Each layer also takes its slice
    of the per-layer inputs projected from the scaled token embeddings.
    """
    layer_model = _find_layer_model(model, layers)
    config = getattr(layer_model, "config", None)
    if getattr(config, "model_type", None) != "embedding_gemma2_text":
        return None
    inputs = inputs * mx.array(config.hidden_size**0.5, dtype=inputs.dtype)
    ple = getattr(layer_model, "ple", None)
    per_layer_inputs = ple(inputs) if ple is not None else None
    batch, length = int(calib_data.shape[0]), int(calib_data.shape[1])
    positions = mx.arange(length)
    full = mx.ones((batch, 1, 1, length), dtype=mx.bool_)
    sliding = full & (
        mx.abs(positions[:, None] - positions[None, :]) <= config.sliding_window
    )
    layer_masks = [
        sliding if kind == "sliding_attention" else full for kind in config.layer_types
    ]
    state = {
        "kind": _EMBEDDING_GEMMA2_LAYER_STATE_KIND,
        "position_ids": positions[None],
        "per_layer_inputs": [
            None if per_layer_inputs is None else per_layer_inputs[:, :, i]
            for i in range(len(layers))
        ],
    }
    return inputs, layer_masks, state


def _forward_gemma4_layer_result(block, inputs, mask, state, layer_idx: int):
    if not 0 <= int(layer_idx) < len(state["previous_kvs"]):
        raise RuntimeError(f"Invalid Gemma 4 calibration layer index: {layer_idx}")
    previous_idx = int(state["previous_kvs"][layer_idx])
    shared_kv, offset = state["intermediates"][previous_idx]
    try:
        result = block(
            inputs,
            mask,
            None,
            per_layer_input=state["per_layer_inputs"][layer_idx],
            shared_kv=shared_kv,
            offset=offset,
        )
    except (TypeError, ValueError, RuntimeError, AttributeError) as e:
        raise RuntimeError(
            f"Gemma 4 calibration forward failed at layer {layer_idx}: {e}"
        ) from e
    if not isinstance(result, tuple) or len(result) < 3:
        raise RuntimeError(
            "Gemma 4 calibration expected a (hidden, shared_kv, offset) result "
            f"at layer {layer_idx}, got {type(result).__name__}"
        )
    return result[0], (result[1], result[2])


_HY_V4_LAYER_STATE_KIND = "hy_v4"


def _hy_v4_layer_inputs(args, media_token_ids, calib_data, inputs):
    """Hy4 layer inputs as its own forward builds them."""
    from omlx.patches.hy_v4.language import engram_inputs

    streams = _expand_hc_streams(inputs, args.hc_mult)
    by_kind = {
        "sparse": create_attention_mask(inputs, None, return_array=True),
        "sliding": create_attention_mask(
            inputs, None, window_size=args.sliding_window, return_array=True
        ),
    }
    masks = [by_kind[kind] for kind in args.attention_kinds]
    engram = None
    if args.engram_layer_ids:
        engram = engram_inputs(calib_data, args, media_token_ids)
    state = {
        "kind": _HY_V4_LAYER_STATE_KIND,
        "kinds": tuple(args.attention_kinds),
        "engram": engram,
        "prev_topk": None,
    }
    return streams, masks, state


def _prepare_hy_v4_layer_inputs(model, calib_data, inputs):
    language_model = model.language_model
    return _hy_v4_layer_inputs(
        language_model.config, language_model.media_token_ids, calib_data, inputs
    )


def _streamed_hy_v4_state(config: dict, calib_data, embedded):
    """Streamed counterpart of _prepare_hy_v4_layer_inputs."""
    from omlx.patches.hy_v4.config import ModelConfig

    model_config = ModelConfig.from_dict(config)
    media = (model_config.image_token_id, model_config.video_token_id)
    return _hy_v4_layer_inputs(model_config.text_config, media, calib_data, embedded)


def _hy_v4_slot_state(state: dict, lo: int, hi: int) -> dict:
    """The forward state of draw rows [lo, hi) of a streamed round."""
    engram = state["engram"]
    if engram is not None:
        engram = tuple(part[lo:hi] for part in engram)
    return {**state, "engram": engram}


def _commit_layer_forward_aux(state, layer_idx: int, aux, fallback=None) -> None:
    if not isinstance(state, dict):
        return
    if state.get("kind") == _HY_V4_LAYER_STATE_KIND:
        if state["kinds"][layer_idx] == "sparse":
            state["prev_topk"] = aux
        return
    if state.get("kind") == _GEMMA4_LAYER_STATE_KIND:
        if not isinstance(aux, tuple) or len(aux) != 2:
            raise RuntimeError(
                f"Gemma 4 calibration layer {layer_idx} returned invalid state"
            )
        # Keep K/V only for layers a shared-KV tail reads; dense models have none.
        if layer_idx in state["previous_kvs"][layer_idx + 1 :]:
            state["intermediates"][layer_idx] = aux
    elif state.get("kind") == "glm_moe_dsa":
        state["prev_topk_indices"] = aux if aux is not None else fallback
    elif state.get("kind") == _KIMI_K3_LAYER_STATE_KIND:
        state["blocks"] = aux
    elif state.get("kind") == _INKLING2_LAYER_STATE_KIND:
        state.update(aux)


def _unpack_layer_result(result, *, keep_aux: bool = True):
    if isinstance(result, tuple):
        return result[0], (result[1] if keep_aux and len(result) > 1 else None)
    return result, None


def _run_layer_kind(kind: str, block, inputs, mask, state, layer_idx):
    if kind == _HY_V4_LAYER_STATE_KIND:
        return block(inputs, mask, None, state["prev_topk"], state["engram"])
    if kind == _FLINT_LAYER_STATE_KIND:
        m = create_attention_mask(inputs, None, window_size=block.self_attn.window_size)
        return block(inputs, mask=m, cache=None), None
    if kind == _GEMMA4_LAYER_STATE_KIND:
        if layer_idx is None:
            raise RuntimeError("Gemma 4 calibration requires a layer index")
        return _forward_gemma4_layer_result(block, inputs, mask, state, int(layer_idx))
    if kind == _QWEN4_EXP_LAYER_STATE_KIND:
        return _unpack_layer_result(
            block(
                inputs,
                state["input_ids"],
                mask=mask,
                cache=None,
                position_ids=state["position_ids"],
            )
        )
    if kind == _EMBEDDING_GEMMA2_LAYER_STATE_KIND:
        if layer_idx is None:
            raise RuntimeError("EmbeddingGemma 2 calibration requires a layer index")
        return (
            block(
                inputs,
                mask,
                state["position_ids"],
                state["per_layer_inputs"][int(layer_idx)],
            ),
            None,
        )
    if kind == _GLM5_NEXT_LAYER_STATE_KIND:
        return _unpack_layer_result(block(inputs, mask=mask, cache=None))
    if kind == _KIMI_K3_LAYER_STATE_KIND:
        res = block(inputs, mask=mask, cache=None, blocks=copy.copy(state["blocks"]))
        return res[0], res[1]
    if kind == _INKLING2_LAYER_STATE_KIND:
        return inkling2_layout.walk_step(block, state, layer_idx, inputs)
    if kind == _LLAMA4_SCALED_LAYER_STATE_KIND:
        return _unpack_layer_result(
            block(inputs, state["attn_scale"], mask, cache=None), keep_aux=False
        )
    if kind == _DEEPSEEK_V4_LAYER_STATE_KIND:
        if layer_idx is None:
            raise RuntimeError("DeepSeek V4 calibration requires a layer index")
        cache = state["make_cache"]()[int(layer_idx)]
        return _unpack_layer_result(
            block(inputs, mask, cache, state["input_ids"]), keep_aux=False
        )
    if kind == "glm_moe_dsa":
        return _unpack_layer_result(
            block(inputs, mask, None, state.get("prev_topk_indices"))
        )
    if kind == "inkling":
        return _unpack_layer_result(block(inputs))
    return None


_LAYER_KIND_LABELS = {
    _HY_V4_LAYER_STATE_KIND: "Hy4",
    _QWEN4_EXP_LAYER_STATE_KIND: "Qwen4-Exp",
    _EMBEDDING_GEMMA2_LAYER_STATE_KIND: "EmbeddingGemma 2",
    _GLM5_NEXT_LAYER_STATE_KIND: "GLM-5.3",
    _KIMI_K3_LAYER_STATE_KIND: "Kimi K3",
    _INKLING2_LAYER_STATE_KIND: "Inkling 2",
    _LLAMA4_SCALED_LAYER_STATE_KIND: "Mistral",
    _DEEPSEEK_V4_LAYER_STATE_KIND: "DeepSeek V4",
}


def _forward_layer_result(block, inputs, mask, position_ids, layer_idx=None):
    """Forward pass through a transformer layer, returning output and aux."""
    if isinstance(position_ids, dict):
        kind = position_ids.get("kind")
        if kind == _GEMMA4_LAYER_STATE_KIND:
            if layer_idx is None:
                raise RuntimeError("Gemma 4 calibration requires a layer index")
            return _forward_gemma4_layer_result(
                block, inputs, mask, position_ids, int(layer_idx)
            )
        if kind in ("glm_moe_dsa", "inkling"):
            try:
                return _run_layer_kind(
                    kind, block, inputs, mask, position_ids, layer_idx
                )
            except (TypeError, ValueError, RuntimeError, AttributeError) as e:
                logger.debug(
                    "_forward_layer: %s signature failed for %s: %s",
                    kind,
                    type(block).__name__,
                    e,
                )
                return None, None
        if kind in _LAYER_KIND_LABELS or kind == _FLINT_LAYER_STATE_KIND:
            try:
                return _run_layer_kind(
                    kind, block, inputs, mask, position_ids, layer_idx
                )
            except (TypeError, ValueError, RuntimeError, AttributeError) as e:
                suffix = f" at layer {layer_idx}" if layer_idx is not None else ""
                raise RuntimeError(
                    f"{_LAYER_KIND_LABELS.get(kind, kind)} calibration forward failed{suffix}: {e}"
                ) from e

    if muse_spark_layout is not None and isinstance(
        block, muse_spark_layout.muse_spark.TransformerBlock
    ):
        return _unpack_layer_result(
            block(inputs, mask=mask, cache=None), keep_aux=False
        )

    try:
        result = _call_layer_by_name(block, inputs, mask, position_ids)
    except (TypeError, ValueError, RuntimeError, AttributeError) as e:
        logger.debug(f"_forward_layer: {type(block).__name__} failed: {e}")
        return None, None
    return _unpack_layer_result(result)


_LAYER_MASK_PARAMS = ("mask", "attention_mask", "attn_mask")


def _call_layer_by_name(block, inputs, mask, position_ids):
    """Run a decoder block on an unpadded prompt without a cache, by name."""
    params = list(inspect.signature(block).parameters.values())[1:]
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return block(inputs, mask)
    kwargs = {}
    for p in params:
        if p.name in _LAYER_MASK_PARAMS and kwargs.keys().isdisjoint(
            _LAYER_MASK_PARAMS
        ):
            kwargs[p.name] = mask
        elif p.name == "position_ids":
            kwargs[p.name] = position_ids
        elif p.default is p.empty and (p.name == "cache" or p.name.endswith("_mask")):
            kwargs[p.name] = None
    return block(inputs, **kwargs)


def _forward_layer(block, inputs, mask, position_ids):
    """Forward pass through a transformer layer with flexible signature."""
    return _forward_layer_result(block, inputs, mask, position_ids)[0]


def _is_recurrent_layer(layer) -> bool:
    """Linear-attention or SSM layer of a hybrid stack."""
    for attr, flip in (
        ("is_linear", False),
        ("is_global", True),
        ("is_attention_layer", True),
    ):
        if hasattr(layer, attr):
            val = bool(getattr(layer, attr))
            return not val if flip else val
    return getattr(layer, "block_type", None) == "M"


_SLIDING_LAYER_FLAGS = (
    "is_sliding",
    "use_sliding",
    "use_sliding_window",
    "is_sliding_window",
    "is_local",
    "is_local_attention",
)


def _is_sliding_layer(layer, layer_type) -> bool:
    for owner in (layer, getattr(layer, "self_attn", None)):
        for flag in _SLIDING_LAYER_FLAGS:
            if (value := getattr(owner, flag, None)) is not None:
                return bool(value)
    return layer_type == "sliding_attention"


def _layer_masks_for_model(model, layers, inputs):
    """Build the per-layer mask schedule used by the original model."""
    text_model = _find_layer_model(model, layers)
    args = getattr(text_model, "args", None) or getattr(text_model, "config", None)
    layer_types = (
        getattr(text_model, "layer_types", None)
        or getattr(args, "layer_types", None)
        or []
    )
    window = (
        getattr(text_model, "window_size", None)
        or getattr(text_model, "sliding_window", None)
        or getattr(args, "sliding_window", None)
    )
    causal = create_attention_mask(inputs, None, return_array=True)
    sliding = (
        create_attention_mask(inputs, None, window_size=window, return_array=True)
        if window
        else causal
    )
    return [
        (
            None
            if _is_recurrent_layer(layer)
            else (
                sliding
                if _is_sliding_layer(
                    layer, layer_types[idx] if idx < len(layer_types) else None
                )
                else causal
            )
        )
        for idx, layer in enumerate(layers)
    ]


class _FirstLayerReachedError(Exception):
    """Stops a model's own forward at its first decoder layer."""


class _FirstLayerProbe:
    """Stands in for the first decoder layer and raises with its input."""

    def __init__(self, layer):
        self._layer = layer

    def __getattr__(self, name):
        return getattr(self._layer, name)

    def __call__(self, hidden, *args, **kwargs):
        raise _FirstLayerReachedError(hidden)


def _native_first_layer_input(text_model, layers, calib_data, inputs):
    """The hidden state the model's own forward hands its first layer.

    Many families scale or normalize the token embeddings first (Gemma by
    sqrt(hidden_size), Granite and MiniCPM by a multiplier, Glimmer with
    embed_norm). Running the forward up to the first layer keeps that
    without a per-family list.
    """
    original = layers[0]
    layers[0] = _FirstLayerProbe(original)
    try:
        text_model(calib_data)
    except _FirstLayerReachedError as reached:
        return reached.args[0]
    except (TypeError, ValueError, RuntimeError, AttributeError, IndexError) as e:
        logger.warning(
            "oQe calibration: %s did not reach its first layer (%s); "
            "walking from the raw token embeddings",
            type(text_model).__name__,
            e,
        )
        return inputs
    finally:
        layers[0] = original
    logger.warning(
        "oQe calibration: %s finished without calling its first layer; "
        "walking from the raw token embeddings",
        type(text_model).__name__,
    )
    return inputs


def _noncausal_attention(config: dict) -> bool:
    return bool(config.get("_oq_noncausal_attention"))


def _prepare_layer_inputs(model, layers, calib_data, inputs, *, noncausal=False):
    """Model-specific (inputs, per-layer masks, 4th forward arg) for block walks."""
    position_ids = mx.broadcast_to(
        mx.arange(calib_data.shape[1])[None, :], calib_data.shape
    )
    if noncausal:
        return inputs, [None] * len(layers), position_ids
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(getattr(model, "args", None), "model_type", "")
        or getattr(
            getattr(getattr(model, "model", None), "args", None), "model_type", ""
        )
    )
    if model_type == "flint":
        return inputs, [None] * len(layers), {"kind": _FLINT_LAYER_STATE_KIND}
    if inkling2_layout.is_inkling2_model(model):
        return (
            inputs,
            [None] * len(layers),
            {"kind": _INKLING2_LAYER_STATE_KIND, **inkling2_layout.walk_state(model)},
        )
    for prep in (
        _prepare_gemma4_layer_inputs,
        _prepare_qwen4_exp_layer_inputs,
        _prepare_embedding_gemma2_layer_inputs,
    ):
        if (res := prep(model, layers, calib_data, inputs)) is not None:
            return res
    if model_type in _HY_V4_MODEL_TYPES:
        return _prepare_hy_v4_layer_inputs(model, calib_data, inputs)
    if model_type == "glm5_next":
        hc_mult = _object_config_int(
            getattr(getattr(model, "language_model", None), "args", None), "hc_mult"
        )
        if hc_mult <= 0:
            raise RuntimeError("GLM-5.3 calibration requires a positive hc_mult")
        attn_mask = create_attention_mask(inputs, None, return_array=True)
        masks = [
            None if bool(getattr(layer, "is_linear", False)) else attn_mask
            for layer in layers
        ]
        return (
            _expand_hc_streams(inputs, hc_mult),
            masks,
            {"kind": _GLM5_NEXT_LAYER_STATE_KIND},
        )
    if model_type.startswith("deepseek_v4"):
        args = model.args
        h = _expand_hc_streams(inputs, args.hc_mult)
        mask = create_attention_mask(
            h[:, :, 0, :], None, window_size=args.sliding_window, return_array=True
        )
        return (
            h,
            [mask] * len(layers),
            {
                "kind": _DEEPSEEK_V4_LAYER_STATE_KIND,
                "input_ids": calib_data,
                "make_cache": model.make_cache,
            },
        )
    if model_type == "glm_moe_dsa":
        mask = create_attention_mask(inputs, None, return_array=True)
        return (
            inputs,
            [mask] * len(layers),
            {"kind": "glm_moe_dsa", "prev_topk_indices": None},
        )
    if model_type in ("inkling", "inkling_mm_model"):
        return inputs, [None] * len(layers), {"kind": "inkling"}

    text_model = _find_layer_model(model, layers)
    if text_model is not None:
        inputs = _native_first_layer_input(text_model, layers, calib_data, inputs)
    masks = _layer_masks_for_model(model, layers, inputs)
    if model_type == "kimi_k3":
        blocks = None
        if getattr(text_model, "use_attn_res", False):
            blocks = sys.modules[type(text_model).__module__].ResidualBlocks(
                text_model.args.rms_norm_eps
            )
        return inputs, masks, {"kind": _KIMI_K3_LAYER_STATE_KIND, "blocks": blocks}
    text_args = getattr(text_model, "args", None) or getattr(text_model, "config", None)
    rope_parameters = getattr(text_args, "rope_parameters", None) or {}
    if "llama_4_scaling_beta" in rope_parameters:
        pos = mx.arange(calib_data.shape[1])
        scale = 1 + rope_parameters["llama_4_scaling_beta"] * mx.log(
            1 + mx.floor(pos / rope_parameters["original_max_position_embeddings"])
        )
        return (
            inputs,
            masks,
            {
                "kind": _LLAMA4_SCALED_LAYER_STATE_KIND,
                "attn_scale": scale[:, None].astype(inputs.dtype),
            },
        )
    return inputs, masks, position_ids


class _ImatrixCaptureWrapper(nn.Module):
    """Temporary module wrapper used only during oQe calibration."""

    def __init__(self, module, name: str, collector: "OQImatrixCollector"):
        super().__init__()
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_collector", collector)

    def __getattr__(self, key: str):
        try:
            return super().__getattr__(key)
        except AttributeError as exc:
            try:
                module = object.__getattribute__(self, "_module")
            except AttributeError:
                raise exc
            return getattr(module, key)

    # Parents may read parameters by key (``"global_scale" in proj``), so key
    # lookups reach the wrapped module.
    def __contains__(self, key) -> bool:
        return key in object.__getattribute__(self, "_module")

    def __getitem__(self, key):
        return object.__getattribute__(self, "_module")[key]

    def __call__(self, *args, **kwargs):
        if args:
            if _is_oqe_switch_module(self._module) and len(args) >= 2:
                self._collector.collect_switch(
                    self._name, self._module, args[0], args[1]
                )
            elif type(self._module).__name__ in _OQE_MULTI_LINEAR_CLASSES:
                transpose = kwargs.get("transpose", args[1] if len(args) >= 2 else True)
                self._collector.collect_multi(
                    self._name, self._module, args[0], transpose=transpose
                )
            else:
                self._collector.collect_dense(self._name, self._module, args[0])
        result = self._module(*args, **kwargs)
        if args and self._name.endswith(".self_attn.q_b_proj"):
            self._collector.collect_glm5_next_embed_q(self._name, result)
        return result


class OQImatrixCollector:
    """Collect input activation energy for oQe weighted quantization."""

    def __init__(self, skip: frozenset = frozenset()):
        self.entries: dict[str, OQImatrixEntry] = {}
        self._skip = skip
        self._original_modules: dict[str, Any] = {}
        self._prefixed_modules: dict[str, Any] = {}
        self._saved_attributes: list[tuple[Any, str, Any]] = []
        self.capture_module_classes: dict[str, int] = {}
        self.switch_capture_modules = 0

    @staticmethod
    def _is_capture_module(module) -> bool:
        cls = type(module).__name__
        if _is_oqe_switch_module(module) or cls in _OQE_MULTI_LINEAR_CLASSES:
            return hasattr(module, "weight") and getattr(module.weight, "ndim", 0) == 3
        return (
            cls in ("Linear", "QuantizedLinear", "QuantizedProjection")
            and hasattr(module, "weight")
            and getattr(module.weight, "ndim", 0) == 2
        )

    @staticmethod
    def _module_in_dim(module) -> int:
        w, bits = module.weight, getattr(module, "bits", None)
        return (
            int(w.shape[-1] * 32 // int(bits))
            if bits and w.dtype == mx.uint32
            else int(w.shape[-1])
        )

    def install(self, model, name_prefix: str = "") -> int:
        """Wrap capture modules; entry names get ``name_prefix`` prepended."""
        replacements = []
        for name, module in model.named_modules():
            if type(module).__name__ == "Glm5NextLinearAttention" and bool(
                getattr(module, "fuse_in", False)
            ):
                self._saved_attributes.append((module, "fuse_in", module.fuse_in))
                module.fuse_in = False
            if not name or not self._is_capture_module(module):
                continue
            full_name = f"{name_prefix}{name}"
            if full_name in self._skip:
                continue
            cls = type(module).__name__
            self.capture_module_classes[cls] = (
                self.capture_module_classes.get(cls, 0) + 1
            )
            if _is_oqe_switch_module(module):
                self.switch_capture_modules += 1
            self._original_modules[name] = module
            self._prefixed_modules[full_name] = module
            replacements.append((name, _ImatrixCaptureWrapper(module, full_name, self)))
        if replacements:
            model.update_modules(tree_unflatten(replacements), strict=False)
        return len(replacements)

    def restore(self, model) -> None:
        if self._original_modules:
            model.update_modules(
                tree_unflatten(list(self._original_modules.items())), strict=False
            )
            self._original_modules.clear()
        self._prefixed_modules.clear()
        for module, attribute, value in self._saved_attributes:
            setattr(module, attribute, value)
        self._saved_attributes.clear()

    def _ensure_entry(self, name: str, sums_shape, counts_shape) -> OQImatrixEntry:
        if (entry := self.entries.get(name)) is None:
            entry = OQImatrixEntry(
                in_sum2=np.zeros(sums_shape, dtype=np.float32),
                counts=np.zeros(counts_shape, dtype=np.int64),
            )
            self.entries[name] = entry
        return entry

    def collect_dense(self, name: str, module, x) -> None:
        try:
            in_dim = self._module_in_dim(module)
            if getattr(x, "shape", ()) and int(x.shape[-1]) != in_dim:
                return
            mx.eval(x)
            x_np = np.asarray(x.astype(mx.float32)).reshape(-1, in_dim)
            if x_np.shape[0] == 0:
                return
            entry = self._ensure_entry(name, (in_dim,), (1,))
            entry.in_sum2 += np.square(x_np, dtype=np.float32).sum(axis=0)
            entry.counts[0] += x_np.shape[0]
        except Exception as e:
            logger.debug("oQe imatrix dense capture skipped for %s: %s", name, e)

    def collect_multi(self, name: str, module, x, *, transpose: bool = True) -> None:
        """Capture per-head input energy for MLA MultiLinear weights."""
        try:
            if not transpose:
                return
            n_heads = int(module.weight.shape[0])
            in_dim = self._module_in_dim(module)
            if not getattr(x, "shape", ()) or int(x.shape[-1]) != in_dim:
                return
            mx.eval(x)
            x_np = np.asarray(x.astype(mx.float32))
            if x_np.ndim >= 2 and x_np.shape[-2] in (1, n_heads):
                per_head = np.moveaxis(x_np, -2, 0).reshape(x_np.shape[-2], -1, in_dim)
                if per_head.shape[0] == 1 and n_heads > 1:
                    per_head = np.repeat(per_head, n_heads, axis=0)
            else:
                per_head = np.repeat(x_np.reshape(-1, in_dim)[None], n_heads, axis=0)
            entry = self._ensure_entry(name, (n_heads, in_dim), (n_heads,))
            entry.in_sum2 += np.square(per_head, dtype=np.float32).sum(axis=1)
            entry.counts += per_head.shape[1]
        except Exception as e:
            logger.debug("oQe imatrix multi capture skipped for %s: %s", name, e)

    def collect_glm5_next_embed_q(self, q_b_name: str, q) -> None:
        embed_name = q_b_name[: -len("q_b_proj")] + "embed_q"
        module = self._prefixed_modules.get(embed_name)
        if module is None or type(module).__name__ not in _OQE_MULTI_LINEAR_CLASSES:
            return
        try:
            n_heads, in_dim = int(module.weight.shape[0]), self._module_in_dim(module)
            if getattr(q, "shape", ()) and int(q.shape[-1]) == n_heads * in_dim:
                self.collect_multi(
                    embed_name, module, q.reshape(*q.shape[:-1], n_heads, in_dim)
                )
        except Exception as e:
            logger.debug(
                "oQe GLM-5.3 embed_q capture skipped for %s: %s", embed_name, e
            )

    @staticmethod
    def _accumulate_switch(
        entry: OQImatrixEntry,
        idx_flat: np.ndarray,
        x_np: np.ndarray,
        n_experts: int,
        token_ids: np.ndarray | None = None,
    ) -> None:
        entry.counts += np.bincount(idx_flat, minlength=n_experts)[:n_experts]
        x_sq = np.square(x_np, dtype=np.float32)
        if token_ids is None:
            source_rows = np.arange(idx_flat.shape[0], dtype=np.int64)
        else:
            source_rows = np.asarray(token_ids, dtype=np.int64).reshape(-1)
            if source_rows.shape[0] != idx_flat.shape[0]:
                return
        order = np.argsort(idx_flat, kind="stable")
        idx_sorted = idx_flat[order]
        boundaries = np.flatnonzero(np.diff(idx_sorted)) + 1
        for start, end in zip(
            np.concatenate(([0], boundaries)),
            np.concatenate((boundaries, [idx_sorted.shape[0]])),
        ):
            entry.in_sum2[int(idx_sorted[start])] += x_sq[
                source_rows[order[start:end]]
            ].sum(axis=0)

    def collect_switch(self, name: str, module, x, indices) -> None:
        try:
            w_shape: tuple[int, ...] = tuple(getattr(module.weight, "shape", ()))
            n_experts = int(getattr(module, "num_experts", w_shape[0]))
            in_dim = (
                self._module_in_dim(module)
                if inkling2_layout.is_expert_carrier(module)
                else int(getattr(module, "input_dims", w_shape[-1]))
            )
            if getattr(x, "shape", ()) and int(x.shape[-1]) != in_dim:
                return
            mx.eval(x, indices)
            x_np = np.asarray(x.astype(mx.float32)).reshape(-1, in_dim)
            idx_np = np.asarray(indices).astype(np.int64)
            if idx_np.size == 0 or x_np.shape[0] == 0:
                return
            if idx_np.ndim == 1:
                idx_flat, token_ids = idx_np.reshape(-1), None
                if x_np.shape[0] != idx_flat.shape[0]:
                    return
            else:
                idx_2d = idx_np.reshape(-1, idx_np.shape[-1])
                idx_flat = idx_2d.reshape(-1)
                if x_np.shape[0] == idx_2d.shape[0]:
                    token_ids = np.repeat(
                        np.arange(idx_2d.shape[0], dtype=np.int64), idx_2d.shape[1]
                    )
                elif x_np.shape[0] == idx_2d.size:
                    token_ids = None
                else:
                    return
            valid = (idx_flat >= 0) & (idx_flat < n_experts)
            if not np.any(valid):
                return
            entry = self._ensure_entry(name, (n_experts, in_dim), (n_experts,))
            self._accumulate_switch(
                entry,
                idx_flat[valid],
                x_np if token_ids is not None else x_np[valid],
                n_experts,
                token_ids[valid] if token_ids is not None else None,
            )
        except Exception as e:
            logger.debug("oQe imatrix switch capture skipped for %s: %s", name, e)


def _collect_untied_lm_head_imatrix(core, hidden, collector, name) -> bool:
    """Capture normalized head inputs without materializing vocabulary logits."""
    norm = getattr(core, "norm", None)
    if norm is None:
        norm = getattr(core, "norm_f", None)
    if core is None or norm is None:
        return False
    module = collector._original_modules.get(name)
    if module is None:
        # Tied checkpoints project through embed_tokens and have no lm_head.
        return False

    if getattr(hidden, "ndim", 0) == 4:
        hidden = hidden.mean(axis=2)
    collector.collect_dense(name, module, norm(hidden))
    return name in collector.entries


def _collect_language_model_lm_head_imatrix(model, hidden, collector) -> bool:
    text_model = getattr(model, "language_model", model)
    if getattr(text_model, "model_type", None) in _NEMOTRON_H_MODEL_TYPES:
        name = "language_model.lm_head" if text_model is not model else "lm_head"
        return _collect_untied_lm_head_imatrix(
            getattr(text_model, "backbone", None), hidden, collector, name
        )
    model_type = str(getattr(model, "model_type", ""))
    if model_type not in (
        "glm5_next",
        "flint",
        "muse_glimmer",
        *_HY_V4_MODEL_TYPES,
    ):
        return False
    language_model = getattr(model, "language_model", None)
    core = getattr(language_model, "model", None)
    if model_type in _HY_V4_MODEL_TYPES and core is not None:
        # Hy4 collapses its streams with a learned head before the norm.
        hidden = core.hc_head(hidden)
    return _collect_untied_lm_head_imatrix(
        core, hidden, collector, "language_model.lm_head"
    )


def _collect_qwen4_exp_lm_head_imatrix(model, hidden, collector) -> bool:
    core = model.language_model.model
    mixer = core.hyper_connection_mixer
    name = "language_model.lm_head"
    head = collector._original_modules.get(name)
    mixed = mixer._forward(hidden)
    if head is None:
        return False
    collector.collect_dense(name, head, mixed)
    return name in collector.entries


def _collect_inkling2_lm_head_imatrix(model, hidden, state, collector) -> bool:
    """Capture the head input: the last layer's mixture of all blocks, normed."""
    if not inkling2_layout.is_inkling2_model(model):
        return False
    module = collector._original_modules.get("lm_head")
    if module is None or not isinstance(state, dict):
        return False
    x = inkling2_layout.head_input(model, hidden, state["blocks"])
    collector.collect_dense("lm_head", module, x)
    return "lm_head" in collector.entries


def _run_glm5_next_mtp_blocks(blocks, hidden, embed, input_ids) -> None:
    """Run GLM-5.3 MTP blocks on the hc-collapsed trunk hidden, without lm_head."""
    h = hidden.mean(axis=2)[:, :-1, :]
    mask = create_attention_mask(h, None, return_array=True)
    for block in blocks:
        h = block(h, embed, input_ids, mask, None)
    mx.eval(h)


def _collect_k2_horizon_lm_head_imatrix(model, hidden, collector) -> bool:
    if str(getattr(model, "model_type", "")) != "k2_horizon":
        return False
    return _collect_untied_lm_head_imatrix(
        getattr(model, "model", None), hidden, collector, "lm_head"
    )


def _collect_mtp_head_imatrix(model, batch, hidden, dspark_hiddens=None) -> bool:
    """Collect head activations with shifted tokens and decode-time normalization."""
    inner = getattr(model, "language_model", None) or model
    mtp = getattr(inner, "mtp", None)
    if mtp is None and callable(get_mtp := getattr(inner, "get_mtp_module", None)):
        mtp = get_mtp()
    if mtp is None:
        mtp = getattr(model, "mtp", None)
    if mtp is None:
        return False
    try:
        dspark_cal = getattr(inner, "dspark_calibration_forward", None)
        if (
            getattr(inner, "_omlx_dspark_decode_enabled", False)
            and callable(dspark_cal)
            and dspark_hiddens
        ):
            out = dspark_cal(mx.concatenate(dspark_hiddens, axis=-1), batch)
            mx.eval(out)
            return True
        if str(getattr(model, "model_type", "")) == "glm5_next":
            _run_glm5_next_mtp_blocks(
                mtp, hidden, inner.model.embed_tokens, batch[:, 1:]
            )
            return True
        if isinstance(mtp, (list, tuple)):
            out = inner.mtp_forward(
                hidden[:, :-1], batch[:, 1:], inner.make_mtp_cache()
            )
            mx.eval(out)
            return True
        core = getattr(inner, "model", None) or inner
        embed = getattr(core, "embed_tokens", None)
        make_cache = getattr(inner, "make_mtp_cache", None)
        if type(mtp).__name__ == "Qwen4ExpMTPModule":
            if embed is None:
                return False
            mtp_cache = (
                make_cache()
                if callable(make_cache)
                else [None for _ in getattr(mtp, "layers", ())]
            )
            out = mtp(hidden[:, :-1, :], batch[:, 1:], embed, mtp_cache)
            mx.eval(*out) if isinstance(out, tuple) else mx.eval(out)
            return True
        norm = getattr(core, "norm", None)
        if norm is None or embed is None:
            return False
        if callable(make_cache):
            mtp_cache = make_cache()
        else:
            from mlx_lm.models.cache import KVCache

            mtp_cache = [KVCache() for _ in mtp.layers]
        h = (
            hidden[:, :-1, :]
            if getattr(inner, "_omlx_mtp_head_prenorm", False)
            else norm(hidden[:, :-1, :])
        )
        out = mtp(h, batch[:, 1:], embed, mtp_cache)
        mx.eval(out)
        return True
    except Exception as e:
        logger.warning("oQe imatrix MTP head pass skipped: %s", e)
        return False


def _load_muse_spark_calibration_model(model_path):
    """The text model of a Muse Spark checkpoint as oMLX serves it."""
    path = Path(model_path)
    kwargs = muse_spark_serving.load_kwargs(path, text_only=True)
    model, _ = load_model(path, lazy=True, strict=False, **kwargs)
    return model, load_mlx_lm_tokenizer(path)


def _oq_imatrix_entries(entries: dict, config: dict) -> dict:
    """Name calibration statistics after oQ's tensors."""
    if not _is_muse_spark(config):
        return entries
    return {
        oq_name: entry
        for name, entry in entries.items()
        for oq_name in muse_spark_layout.oq_names(name)
    }


def _adaptive_sample_bounds(num_samples: int) -> tuple[int, int]:
    step_samples = max(1, int(num_samples))
    adaptive_max = max(
        int(num_samples),
        min(
            int(num_samples) * _OQE_MAX_SAMPLE_MULTIPLIER,
            _OQE_MAX_ADAPTIVE_SAMPLES,
        ),
    )
    return adaptive_max, step_samples


def _imatrix_round_status(
    entries: dict[str, OQImatrixEntry],
    processed_samples: int,
    requested_samples: int,
    require_expert_counts: bool,
) -> tuple[dict[str, Any], bool, bool]:
    coverage = _imatrix_expert_coverage_stats(entries)
    cov_ok = _imatrix_expert_coverage_sufficient(
        coverage, require_expert_counts=require_expert_counts
    )
    return coverage, cov_ok, (processed_samples >= int(requested_samples) and cov_ok)


def _build_imatrix_metadata(
    *,
    calib_dataset: str,
    num_samples: int,
    seq_length: int,
    step_samples: int,
    max_samples: int,
    available_samples: int,
    micro_batch_size: int,
    micro_batches: int,
    batch_plan: dict[str, Any],
    processed_samples: int,
    installed: int,
    capture_module_classes: dict[str, int],
    switch_capture_modules: int,
    require_expert_counts: bool,
    coverage_sufficient: bool,
    collection_sufficient: bool,
    coverage: dict[str, Any],
    rounds: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = {
        "dataset": calib_dataset,
        "requested_samples": int(num_samples),
        "seq_length": int(seq_length),
        "adaptive": True,
        "adaptive_step_samples": step_samples,
        "adaptive_max_samples": max_samples,
        "available_samples": available_samples,
        "micro_batch_size": micro_batch_size,
        "micro_batches": micro_batches,
        "batch_plan": batch_plan,
        "processed_samples": processed_samples,
        "installed_modules": installed,
        "capture_module_classes": dict(sorted(capture_module_classes.items())),
        "switch_capture_modules": int(switch_capture_modules),
        "requires_expert_counts": require_expert_counts,
        "coverage_sufficient": coverage_sufficient,
        "collection_sufficient": collection_sufficient,
        "coverage": coverage,
        "rounds": rounds,
    }
    if extra:
        meta.update(extra)
    return meta


def _record_imatrix_round(
    collector: OQImatrixCollector,
    processed_samples: int,
    max_samples: int,
    num_samples: int,
    require_expert_counts: bool,
    rounds: list[dict[str, Any]],
    log_prefix: str,
    round_label: str | None = None,
) -> tuple[dict[str, Any], bool, bool]:
    coverage, cov_ok, col_ok = _imatrix_round_status(
        collector.entries, processed_samples, num_samples, require_expert_counts
    )
    rounds.append(
        {
            "processed_samples": processed_samples,
            "coverage_sufficient": cov_ok,
            "collection_sufficient": col_ok,
            "coverage": coverage,
        }
    )
    if round_label is not None:
        logger.info(
            "%s: %s, %d/%d samples, zero experts=%d, p05=%.1f, sufficient=%s",
            log_prefix,
            round_label,
            processed_samples,
            max_samples,
            int(coverage.get("zero_count_experts", 0)),
            float(coverage.get("p05_count", 0.0)),
            col_ok,
        )
    return coverage, cov_ok, col_ok


def _check_stream_active_memory(stage: str, layer_idx: int) -> int:
    active = mx.get_active_memory()
    if active > _OQE_STREAM_ACTIVE_LIMIT_BYTES:
        raise RuntimeError(
            f"{stage}: layer {layer_idx} active memory {active / 1e9:.1f} GB exceeds "
            f"{_OQE_STREAM_ACTIVE_LIMIT_BYTES / 1e9:.0f} GB streaming budget; "
            "aborting before leakage compounds across layers"
        )
    return active


def _warn_missing_expert_counts(
    prefix: str, require_expert_counts: bool, coverage: dict[str, Any]
) -> None:
    if require_expert_counts and not coverage.get("has_expert_counts", False):
        logger.warning(
            "%s: model config expects routed experts, but no expert activation counts were captured",
            prefix,
        )


def _collect_imatrix_from_model(
    model,
    tokenizer,
    config,
    *,
    calib_dataset: str,
    num_samples: int,
    seq_length: int,
    progress_callback=None,
    progress_start: float = 13.0,
    progress_end: float = 18.0,
    model_bytes: int = 0,
) -> tuple[dict[str, OQImatrixEntry], dict[str, Any]]:
    adaptive_max_samples, step_samples = _adaptive_sample_bounds(num_samples)
    calib_data = _load_calibration_data(
        tokenizer,
        dataset=calib_dataset,
        num_samples=adaptive_max_samples,
        seq_length=seq_length,
    )
    if calib_data is None:
        return {}, {
            "dataset": calib_dataset,
            "processed_samples": 0,
            "failure_stage": "dataset",
            "failure_reason": "calibration dataset produced no usable samples",
        }

    embed_fn, layers = _find_model_layers(model)
    model_cls = f"{type(model).__module__}.{type(model).__name__}"
    if embed_fn is None or layers is None:
        return {}, {
            "dataset": calib_dataset,
            "processed_samples": 0,
            "model_class": model_cls,
            "failure_stage": "layer_discovery",
            "failure_reason": "no embedding function or decoder layers found",
        }

    layer_model = _find_layer_model(model, layers)
    layer_args, layer_cfg = getattr(layer_model, "args", None), getattr(
        layer_model, "config", None
    )
    layer_model_type = str(
        getattr(layer_args, "model_type", "")
        or getattr(layer_cfg, "model_type", "")
        or getattr(model, "model_type", "")
        or ""
    )
    layer_model_cls = (
        f"{type(layer_model).__module__}.{type(layer_model).__name__}"
        if layer_model is not None
        else None
    )
    layer_count = len(layers)

    collector = OQImatrixCollector(
        skip=config.get("_oq_imatrix_capture_skip", frozenset())
    )
    installed = collector.install(model)
    if installed == 0:
        return {}, {
            "dataset": calib_dataset,
            "installed_modules": 0,
            "processed_samples": 0,
            "model_class": model_cls,
            "layer_model_class": layer_model_cls,
            "layer_model_type": layer_model_type,
            "layer_count": layer_count,
            "failure_stage": "collector_install",
            "failure_reason": "no supported capture modules found",
        }

    available_samples = int(calib_data.shape[0])
    max_samples = min(available_samples, adaptive_max_samples)
    batch_plan = _oqe_calibration_batch_plan(
        config,
        requested_samples=step_samples,
        seq_length=seq_length,
        model_bytes=model_bytes,
    )
    if not batch_plan["fits_one_sample"]:
        collector.restore(model)
        raise RuntimeError(
            "oQe imatrix: insufficient calibration memory after model load "
            f"(available={format_bytes(int(batch_plan['live_available_bytes']), decimals=1)}, "
            f"model={format_bytes(int(batch_plan['model_bytes']), decimals=1)}, "
            f"one sample={format_bytes(int(batch_plan['estimated_sample_bytes']), decimals=1)})"
        )
    micro_batch_size = int(batch_plan["micro_batch_size"])
    processed_samples = micro_batches = 0
    layer_state_kind = None
    successful_layer_forwards = skipped_layer_forwards = mtp_head_forwards = 0
    rounds: list[dict[str, Any]] = []
    require_expert_counts = _imatrix_requires_expert_counts(
        config, collector.switch_capture_modules
    )
    coverage, coverage_sufficient, collection_sufficient = _imatrix_round_status(
        collector.entries, 0, num_samples, require_expert_counts
    )
    logger.info(
        "oQe imatrix: adaptive max=%d, step=%d, micro-batch=%d (available=%s, model=%s, remaining=%s, capture budget=%s)",
        max_samples,
        step_samples,
        micro_batch_size,
        format_bytes(int(batch_plan["live_available_bytes"]), decimals=1),
        format_bytes(int(batch_plan["model_bytes"]), decimals=1),
        format_bytes(int(batch_plan["remaining_available_bytes"]), decimals=1),
        format_bytes(int(batch_plan["capture_budget_bytes"]), decimals=1),
    )
    try:
        while processed_samples < max_samples:
            next_samples = min(processed_samples + step_samples, max_samples)
            while processed_samples < next_samples:
                micro_next = min(processed_samples + micro_batch_size, next_samples)
                batch = calib_data[processed_samples:micro_next]
                if int(batch.shape[0]) == 0:
                    break
                inputs, layer_masks, position_ids = _prepare_layer_inputs(
                    model,
                    layers,
                    batch,
                    embed_fn(batch),
                    noncausal=_noncausal_attention(config),
                )
                if isinstance(position_ids, dict):
                    layer_state_kind = position_ids.get("kind")
                elif layer_state_kind is None:
                    layer_state_kind = "generic"

                inner = getattr(model, "language_model", None) or model
                dspark_target_ids = set(
                    getattr(getattr(inner, "args", None), "dspark_target_layer_ids", ())
                    or ()
                )
                dspark_hiddens = []
                for layer_idx, block in enumerate(layers):
                    layer_mask = (
                        layer_masks[layer_idx] if layer_idx < len(layer_masks) else None
                    )
                    prev_aux = (
                        position_ids.get("prev_topk_indices")
                        if isinstance(position_ids, dict)
                        and position_ids.get("kind") == "glm_moe_dsa"
                        else None
                    )
                    out, aux = _forward_layer_result(
                        block, inputs, layer_mask, position_ids, layer_idx=layer_idx
                    )
                    if out is None:
                        skipped_layer_forwards += 1
                        continue
                    successful_layer_forwards += 1
                    mx.eval(out)
                    inputs = out
                    if layer_idx + 1 in dspark_target_ids:
                        dspark_hiddens.append(
                            out.mean(axis=2) if out.ndim == 4 else out
                        )
                    _commit_layer_forward_aux(
                        position_ids, layer_idx, aux, fallback=prev_aux
                    )
                    mx.synchronize()
                    mx.clear_cache()

                _collect_language_model_lm_head_imatrix(model, inputs, collector)
                if _is_qwen4_exp_config(config):
                    _collect_qwen4_exp_lm_head_imatrix(model, inputs, collector)
                _collect_k2_horizon_lm_head_imatrix(model, inputs, collector)
                _collect_inkling2_lm_head_imatrix(
                    model, inputs, position_ids, collector
                )
                if _collect_mtp_head_imatrix(
                    model, batch, inputs, dspark_hiddens=dspark_hiddens
                ):
                    mtp_head_forwards += 1
                    mx.synchronize()
                    mx.clear_cache()

                processed_samples = micro_next
                micro_batches += 1
                coverage, coverage_sufficient, collection_sufficient = (
                    _imatrix_round_status(
                        collector.entries,
                        processed_samples,
                        num_samples,
                        require_expert_counts,
                    )
                )
                frac = min(max(processed_samples / max(max_samples, 1), 0.0), 1.0)
                _emit_progress(
                    progress_callback,
                    "imatrix",
                    progress_start + frac * (progress_end - progress_start),
                    f"oQe imatrix {processed_samples}/{max_samples} samples (micro-batch {int(batch.shape[0])}, zero experts {coverage.get('zero_count_experts', 0)})",
                    {
                        "processed_samples": processed_samples,
                        "max_samples": max_samples,
                        "requested_samples": int(num_samples),
                        "micro_batch_size": micro_batch_size,
                        "micro_batches": micro_batches,
                        "coverage_sufficient": coverage_sufficient,
                        "collection_sufficient": collection_sufficient,
                        "requires_expert_counts": require_expert_counts,
                        "coverage": coverage,
                    },
                )
                logger.info(
                    "oQe imatrix: %d/%d samples, zero experts=%d, p05=%.1f, expert_coverage=%s, sufficient=%s",
                    processed_samples,
                    max_samples,
                    int(coverage.get("zero_count_experts", 0)),
                    float(coverage.get("p05_count", 0.0)),
                    coverage_sufficient,
                    collection_sufficient,
                )
                if collection_sufficient:
                    break
                mx.synchronize()
                mx.clear_cache()

            if int(processed_samples) == 0:
                break
            coverage, coverage_sufficient, collection_sufficient = (
                _record_imatrix_round(
                    collector,
                    processed_samples,
                    max_samples,
                    num_samples,
                    require_expert_counts,
                    rounds,
                    "oQe imatrix",
                )
            )
            if collection_sufficient or _imatrix_coverage_stalled(rounds):
                break
            mx.synchronize()
            mx.clear_cache()
    finally:
        collector.restore(model)

    coverage, coverage_sufficient, collection_sufficient = _imatrix_round_status(
        collector.entries, processed_samples, num_samples, require_expert_counts
    )
    _warn_missing_expert_counts("oQe imatrix", require_expert_counts, coverage)

    metadata = _build_imatrix_metadata(
        calib_dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
        step_samples=step_samples,
        max_samples=max_samples,
        available_samples=available_samples,
        micro_batch_size=micro_batch_size,
        micro_batches=micro_batches,
        batch_plan=batch_plan,
        processed_samples=processed_samples,
        installed=installed,
        capture_module_classes=collector.capture_module_classes,
        switch_capture_modules=collector.switch_capture_modules,
        require_expert_counts=require_expert_counts,
        coverage_sufficient=coverage_sufficient,
        collection_sufficient=collection_sufficient,
        coverage=coverage,
        rounds=rounds,
        extra={
            "model_class": model_cls,
            "layer_model_class": layer_model_cls,
            "layer_model_type": layer_model_type,
            "layer_count": layer_count,
            "layer_state_kind": layer_state_kind,
            "successful_layer_forwards": successful_layer_forwards,
            "skipped_layer_forwards": skipped_layer_forwards,
            "mtp_head_forwards": mtp_head_forwards,
        },
    )
    if not collector.entries:
        metadata["failure_stage"] = (
            "layer_forward" if successful_layer_forwards == 0 else "capture"
        )
        metadata["failure_reason"] = (
            "no decoder layer forward completed successfully"
            if successful_layer_forwards == 0
            else f"{installed} hooks were installed and {successful_layer_forwards} layer forwards completed, but no hook captured a compatible activation"
        )
    return _oq_imatrix_entries(collector.entries, config), metadata


# --- Streamed per-layer weight sourcing (layer-streaming imatrix collector) ---
# Two layouts share this sourcer: minimax_m3_vl and qwen4_exp. Both keep
# their text layers under the same checkpoint prefix and their token table
# under the same embed key, so the constants below serve both; qwen4_exp
# additionally routes its layer-2 N-gram PLE table to an mmap-backed store
# and builds its own per-layer mask schedule (see the qwen4_exp helpers
# below). A third architecture with a different tensor tree needs a
# model-type dispatch for the prefix/embed constants, and its model_type
# joins _STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES so the calibration
# decision starts routing it through the streamed path.

_STREAM_TEXT_LAYER_PREFIX = "language_model.model.layers."
_STREAM_EMBED_KEY = "language_model.model.embed_tokens.weight"

# Qwen3.5 / 3.6 and their text-only Hugging Face names.
_QWEN3_5_STREAM_MODEL_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"}
)

# Only these checkpoint model_types have a streamed sourcer. Every other layout
# keeps the RAM-safe proxy calibration path: the auto rule never streams them,
# and an explicit stream_calibration request for one fails fast (see
# _resolve_stream_calibration). Keep this in lockstep with the sourcer above.
_STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES = frozenset(
    {"minimax_m3_vl", "glm5_next", "muse_spark", "muse_glimmer", "flint"}
    | QWEN4_EXP_MODEL_TYPES
    | _QWEN3_5_STREAM_MODEL_TYPES
    | set(_HY_V4_MODEL_TYPES)
)


def _stream_calibration_supported(model_type: str | None) -> bool:
    """True when the streamed sourcer handles this checkpoint's layout."""
    return str(model_type or "").lower() in _STREAM_CALIBRATION_SUPPORTED_MODEL_TYPES


_STREAMED_TEXT_CLS_MAP = {
    "flint": (
        "mlx_vlm.models.flint.config",
        "ModelConfig",
        "mlx_vlm.models.flint.language",
        "DecoderLayer",
        False,
    ),
    "glm5_next": (
        "mlx_vlm.models.glm5_next.config",
        "TextConfig",
        "mlx_vlm.models.glm5_next.language",
        "Glm5NextDecoderLayer",
        True,
    ),
}


def _streamed_text_args(model_path, config, *, trust_remote_code: bool = False):
    """Resolve decoder classes without loading or dequantizing the checkpoint."""
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    settings = _calibration_model_settings(
        config, has_mtp_heads=False, has_mtp_weights=False
    )
    is_qwen3_5 = _is_qwen3_5_stream(config)
    maybe_apply_pre_load_patches(
        str(model_path),
        for_vlm=_is_vlm_load(config) if is_qwen3_5 else True,
        model_settings=settings,
    )
    if is_qwen3_5:
        return _qwen3_5_stream_text_args(config)
    if _is_hy_v4_config(config):
        from omlx.patches.hy_v4.config import ModelConfig
        from omlx.patches.hy_v4.language import DecoderLayer

        return ModelConfig.from_dict(config).text_config, DecoderLayer
    if _is_muse_spark(config):
        return (
            muse_spark_layout.calibration_args(config),
            muse_spark_layout.calibration_block,
        )
    mt = _stream_source_model_type(config)
    if mt == "muse_glimmer":
        from mlx_vlm.models.muse_glimmer.config import (
            ModelConfig as GlimmerModelConfig,
        )
        from mlx_vlm.models.muse_glimmer.language import (
            DecoderLayer as GlimmerDecoderLayer,
        )

        return GlimmerModelConfig.from_dict(config).text_config, GlimmerDecoderLayer
    if is_qwen4_exp_model_type(mt):
        cfg_mod, cfg_cls, lyr_mod, lyr_cls, use_tc = (
            "mlx_vlm.models.qwen4_exp.config",
            "TextConfig",
            "mlx_vlm.models.qwen4_exp.language",
            "Qwen4ExpDecoderLayer",
            True,
        )
    elif mt in _STREAMED_TEXT_CLS_MAP:
        cfg_mod, cfg_cls, lyr_mod, lyr_cls, use_tc = _STREAMED_TEXT_CLS_MAP[mt]
    else:
        cfg_mod, cfg_cls, lyr_mod, lyr_cls, use_tc = (
            "mlx_vlm.models.minimax_m3_vl.config",
            "TextConfig",
            "mlx_vlm.models.minimax_m3_vl.language",
            "MiniMaxDecoderLayer",
            True,
        )
    args_cls = getattr(importlib.import_module(cfg_mod), cfg_cls)
    layer_cls = getattr(importlib.import_module(lyr_mod), lyr_cls)
    return args_cls.from_dict(config["text_config"] if use_tc else config), layer_cls


def _streamed_source_plan(
    model_path, config: dict, *, preserve_mtp: bool = False
) -> "_DiscoveredPlan":
    """Private lazy index plus discovered sanitize plan for one pass.

    _DiscoveredPlan.pop is destructive, so every streaming pass builds its
    own instance instead of sharing the quantize loop's. The rebuild is
    header-only and costs seconds.
    """
    weight_files = _source_weight_files(model_path)
    if not weight_files:
        raise FileNotFoundError(f"no safetensors shards under {model_path}")
    lazy_index = _LazyTensorIndex(weight_files, config=config)
    sanitize_fn = _build_model_sanitizer(
        config, model_path=model_path, preserve_mtp=preserve_mtp
    )
    if sanitize_fn is None:
        raise RuntimeError(f"no sanitizer for model_type={config.get('model_type')!r}")
    plan = _discover_sanitize_plan(sanitize_fn, lazy_index)
    if plan is None:
        raise RuntimeError("sanitize plan discovery failed for streamed sourcing")
    return _DiscoveredPlan(plan, lazy_index)


def _streamed_layer_items(dp: "_DiscoveredPlan", layer_idx: int, skip_key=None) -> list:
    """Pop every tensor of one text layer, keyed relative to the bare block.

    ``skip_key`` (relative-key predicate) filters BEFORE the pop: a skipped
    tensor is never materialized and never read from disk. The qwen4_exp
    mmap path uses it for the ~100 GB of N-gram shard tensors its PLE block
    self-sources — popping them first and discarding after would read the
    whole table every round and spike process memory by the table's size.
    """
    prefix = f"{_STREAM_TEXT_LAYER_PREFIX}{layer_idx}."
    keys = sorted(k for k in dp if k.startswith(prefix))
    if not keys:
        raise KeyError(f"no checkpoint tensors for text layer {layer_idx}")
    if skip_key is not None:
        kept = [k for k in keys if not skip_key(k[len(prefix) :])]
        dropped = len(keys) - len(kept)
        if dropped:
            logger.info(
                "streamed layer %d: skipped %d tensors before sourcing "
                "(mmap-mode PLE reads them straight from the checkpoint)",
                layer_idx,
                dropped,
            )
        keys = kept
    return [(k[len(prefix) :], dp.pop(k)) for k in keys]


def _load_streamed_block_weights(block, items, layer_idx: int) -> str:
    """Fill a bare decoder block from popped checkpoint tensors.

    strict=True is the primary path. If mlx rejects the pairing (raw-array
    attributes like e_score_correction_bias could plausibly trip it), fall
    back to a lenient load guarded by an exact key-set and shape check so
    nothing goes missing silently. Returns "strict" or "lenient".
    """
    try:
        block.load_weights(items, strict=True)
        return "strict"
    except ValueError as exc:
        expected = dict(tree_flatten(block.parameters()))
        got = dict(items)
        missing = sorted(set(expected) - set(got))
        extra = sorted(set(got) - set(expected))
        if missing or extra:
            raise ValueError(
                f"streamed layer {layer_idx}: checkpoint keys do not cover "
                f"the block (missing={missing}, extra={extra})"
            ) from exc
        bad_shapes = sorted(
            k for k, v in got.items() if tuple(v.shape) != tuple(expected[k].shape)
        )
        if bad_shapes:
            raise
        logger.info(
            "streamed layer %d: strict load rejected a matching key set (%s); "
            "using lenient load with key-set and shape guards",
            layer_idx,
            exc,
        )
        block.load_weights(items, strict=False)
        return "lenient"


def _iter_streamed_layer_blocks(
    source, config: dict, *, trust_remote_code: bool = False, reverse: bool = False
):
    """Yield (layer_idx, block, is_moe) with each text layer fully resident.

    Each layer gets its own bare decoder block (attention wiring is
    layer-index dependent, so one instance cannot be reused across the
    dense/MoE boundary), filled straight from the checkpoint through a
    private sanitize plan and evaluated before the yield. The caller owns
    the block; the generator drops its own reference before popping the
    next layer so at most one layer's weights are ever resident here.
    """
    is_qwen4_exp = is_qwen4_exp_model_type(_stream_source_model_type(config))
    args, layer_cls = _streamed_text_args(
        source, config, trust_remote_code=trust_remote_code
    )
    lang_module = (
        _qwen4_exp_stream_language_module(layer_cls, source) if is_qwen4_exp else None
    )
    dp = _streamed_source_plan(source, config)
    skip_key = (
        _qwen4_exp_mmap_skip_key
        if lang_module is not None and lang_module.get_ple_runtime_mode() == "mmap"
        else None
    )
    order = range(args.num_hidden_layers)
    for layer_idx in reversed(order) if reverse else order:
        items = _streamed_layer_items(dp, layer_idx, skip_key=skip_key)
        if _is_muse_spark(config):
            items = muse_spark_layout.calibration_items(items, layer_idx, config)
        block = layer_cls(args, layer_idx)
        # Freshly constructed modules default to training mode; loaded models
        # run in eval mode. Layer implementations may branch on the flag
        # (Qwen3.5-family GDN picks its fused kernel with
        # use_kernel=not self.training), so a bare block left in training
        # mode computes the scan on a different code path than the resident
        # collector and serving do — measured as one-ulp bf16 divergence
        # that flips borderline MoE routing choices.
        block.eval()
        mode = _load_streamed_block_weights(block, items, layer_idx)
        del items
        mx.eval(block.parameters())
        is_moe = bool(
            getattr(
                block,
                "is_moe_layer",
                "SparseMoeBlock" in type(getattr(block, "mlp", None)).__name__,
            )
        )
        logger.debug(
            "streamed layer %d sourced (%s load, moe=%s)", layer_idx, mode, is_moe
        )
        yield layer_idx, block, is_moe
        del block  # delete-L before load-L+1: never two layers resident here
        mx.clear_cache()


def _streamed_embed_weight(source, config: dict):
    """Source the token embedding table (bf16 on disk)."""
    dp = _streamed_source_plan(source, config)
    weight = dp.pop(_STREAM_EMBED_KEY)
    mx.eval(weight)
    return weight


def _streamed_embed(embed_weight, calib_data, config: dict):
    """Embed calibration tokens the way the text model does."""
    embedded = embed_weight[calib_data]
    if _stream_source_model_type(config) in ("muse_spark", "muse_glimmer"):
        # Muse Spark and Muse Glimmer normalize token embeddings with a scaleless RMSNorm.
        eps = float((config.get("text_config") or {}).get("rms_norm_eps", 1e-5))
        embedded = mx.fast.rms_norm(embedded, None, eps)
    return embedded


def _stream_source_model_type(config: dict) -> str:
    return str(config.get("model_type", "")).lower()


def _is_qwen3_5_stream(config: dict) -> bool:
    return _stream_source_model_type(config) in _QWEN3_5_STREAM_MODEL_TYPES


def _qwen3_5_stream_text_args(config: dict):
    """Qwen3.5 decoder config and block of the library the resident path loads."""
    text_config = config.get("text_config") or config
    if not _is_vlm_load(config):
        from mlx_lm.models import qwen3_5

        return qwen3_5.TextModelArgs.from_dict(text_config), qwen3_5.DecoderLayer
    if "moe" in _stream_source_model_type(config):
        from mlx_vlm.models.qwen3_5_moe.config import TextConfig
        from mlx_vlm.models.qwen3_5_moe.language import (
            Qwen3_5MoeDecoderLayer as layer_cls,
        )
    else:
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer as layer_cls
    return TextConfig.from_dict(text_config), layer_cls


_QWEN4_EXP_PLE_SHARD_KEY_RE = re.compile(
    r"^ple\.ple_embedding\.ngram_embedding\.shards\.\d+\.weight$"
)


def _qwen4_exp_apply_compat_patch() -> None:
    """Expose mlx_vlm.models.qwen4_exp so the sanitize-plan build resolves."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()


def _qwen4_exp_stream_language_module(layer_cls, source):
    """Pin the PLE runtime to mmap on the module that DEFINES layer_cls.

    The vendored decoder layer reads the module-global PLE runtime mode at
    construction time; the default "resident" would materialize the full
    N-gram table (~100 GB) inside every _iter_streamed_layer_blocks pass,
    which is exactly the memory profile streaming exists to avoid. The
    catch: maybe_apply_pre_load_patches (run by _streamed_text_args) can
    re-install the vendored module, so a mode configured through the import
    path BEFORE that call can land on a different module instance than the
    one the layer class closes over. Resolving through
    sys.modules[layer_cls.__module__] pins configure and every later mode
    read to the exact globals the constructor consults.
    """
    import sys as _sys

    lang = _sys.modules[layer_cls.__module__]
    resolved = lang.configure_ple_runtime(source, mode="mmap")
    if resolved != "mmap":
        raise RuntimeError(
            "qwen4_exp streaming requires the mmap PLE runtime, but "
            f"configure_ple_runtime resolved {resolved!r} for {source}"
        )
    return lang


def _qwen4_exp_mmap_skip_key(relative_key: str) -> bool:
    """True for the N-gram shard tensors an mmap-mode PLE block self-sources.

    The sanitize plan keeps the ``ple.ple_embedding.ngram_embedding.shards.*``
    weights (the quantizer needs them), but an mmap-mode block exposes no
    matching parameters — DiskBackedShardedEmbedding reads them straight from
    the checkpoint and only registers its scale/offset metadata. Sourcing
    them would make the strict block load raise on ``extra``, and merely
    popping them materializes the whole ~100 GB table once per round, so the
    filter runs BEFORE the pop. Everything else (weight_scale, ngram_heads_*)
    matches real block parameters and stays.
    """
    return bool(_QWEN4_EXP_PLE_SHARD_KEY_RE.match(relative_key))


def _streamed_qwen4_exp_state(config: dict, calib_data, embedded):
    """Qwen4-Exp streaming boundary: hc-tiled inputs, mask schedule, state."""
    text_config = config.get("text_config") or {}
    return _qwen4_exp_walk_state(
        int(text_config.get("hc_count") or 0),
        int(text_config.get("hidden_size") or 0),
        list(text_config.get("layer_types") or []),
        calib_data,
        embedded,
        from_layers=False,
    )


def _streamed_qwen4_exp_slot_state(calib_data, position_ids, lo: int, hi: int) -> dict:
    """Per-micro-batch forward state, sliced exactly like the resident walk."""
    return {
        "kind": _QWEN4_EXP_LAYER_STATE_KIND,
        "input_ids": calib_data[lo:hi],
        "position_ids": position_ids[lo:hi],
    }


_OQE_STREAM_CALIB_SEED = 0
_OQE_STREAM_ACTIVE_LIMIT_BYTES = 50 * 1024**3


def _stream_round_micro_ranges(
    start: int, stop: int, micro_batch_size: int
) -> list[tuple[int, int]]:
    """Micro-batch boundaries for one round."""
    return [
        (lo, min(lo + micro_batch_size, stop))
        for lo in range(start, stop, micro_batch_size)
    ]


class _StreamingNoModel:
    """Model stand-in for _prepare_layer_inputs: streaming holds no model."""


def _streamed_glm5_next_state(config: dict, embedded):
    """Streamed counterpart of the glm5_next branch of _prepare_layer_inputs."""
    text_config = config.get("text_config") or {}
    hc_mult = int(text_config.get("hc_mult") or config.get("hc_mult") or 0)
    if hc_mult <= 0:
        raise RuntimeError("glm5_next streaming requires a positive hc_mult")
    return _expand_hc_streams(embedded, hc_mult), create_attention_mask(
        embedded, None, return_array=True
    )


def _prepare_streamed_walk_inputs(
    config: dict,
    calib_data,
    embedded,
    *,
    embed_inputs: bool = True,
) -> dict[str, Any]:
    """Build boundary inputs, masks, and state for streamed layer walks."""
    model_type = _stream_source_model_type(config)
    if model_type == "flint":
        return {
            "inputs": embedded if embed_inputs else None,
            "mask": None,
            "layer_masks": None,
            "position_ids": {"kind": _FLINT_LAYER_STATE_KIND},
            "slot_states": None,
            "block_driven_attention_mask": False,
        }
    if _is_hy_v4_config(config):
        inputs, layer_masks, hy_state = _streamed_hy_v4_state(
            config, calib_data, embedded
        )
        return {
            "inputs": inputs if embed_inputs else None,
            "mask": None,
            "layer_masks": layer_masks,
            "position_ids": hy_state,
            "slot_states": lambda ranges: [
                _hy_v4_slot_state(hy_state, lo, hi) for lo, hi in ranges
            ],
            "block_driven_attention_mask": False,
        }
    if model_type == "glm5_next":
        inputs, attention_mask = _streamed_glm5_next_state(config, embedded)
        return {
            "inputs": inputs if embed_inputs else None,
            "mask": attention_mask,
            "layer_masks": None,
            "position_ids": {"kind": _GLM5_NEXT_LAYER_STATE_KIND},
            "slot_states": None,
            "block_driven_attention_mask": True,
        }
    if is_qwen4_exp_model_type(model_type):
        inputs, layer_masks, q4_pos = _streamed_qwen4_exp_state(
            config, calib_data, embedded
        )
        return {
            "inputs": inputs if embed_inputs else None,
            "mask": None,
            "layer_masks": layer_masks,
            "position_ids": _streamed_qwen4_exp_slot_state(
                calib_data, q4_pos, 0, int(calib_data.shape[0])
            ),
            "slot_states": lambda ranges: [
                _streamed_qwen4_exp_slot_state(calib_data, q4_pos, lo, hi)
                for lo, hi in ranges
            ],
            "block_driven_attention_mask": False,
        }
    inputs, masks, position_ids = _prepare_layer_inputs(
        _StreamingNoModel(),
        [None],
        calib_data,
        embedded[:1] if not embed_inputs else embedded,
        noncausal=_noncausal_attention(config),
    )
    return {
        "inputs": inputs if embed_inputs else None,
        "mask": masks[0],
        "layer_masks": None,
        "sample_tokens": calib_data[:1],
        "sliding_masks": {},
        "position_ids": position_ids,
        "slot_states": (
            (lambda ranges: [position_ids[lo:hi] for lo, hi in ranges])
            if isinstance(position_ids, mx.array)
            else None
        ),
        "block_driven_attention_mask": False,
    }


def _streamed_block_mask(block, full_mask, sample_tokens, sliding_masks: dict):
    if _is_recurrent_layer(block):
        return None
    if full_mask is not None and _is_sliding_layer(block, None):
        window = getattr(block, "sliding_window", None) or getattr(
            getattr(block, "self_attn", None), "sliding_window", None
        )
        if window:
            mask = sliding_masks.get(window)
            if mask is None:
                mask = create_attention_mask(
                    sample_tokens, None, window_size=window, return_array=True
                )
                sliding_masks[window] = mask
            return mask
    return full_mask


def _streamed_layer_mask(walk: dict[str, Any], layer_idx: int, block):
    if walk.get("block_driven_attention_mask"):
        return None if bool(getattr(block, "is_linear", False)) else walk["mask"]
    layer_masks = walk.get("layer_masks")
    if layer_masks is not None:
        return layer_masks[layer_idx]
    sample_tokens = walk.get("sample_tokens")
    sliding_masks = walk.get("sliding_masks")
    if sample_tokens is not None and sliding_masks is not None:
        return _streamed_block_mask(block, walk["mask"], sample_tokens, sliding_masks)
    if _is_recurrent_layer(block):
        return None
    return walk["mask"]


def _run_streamed_mtp_head(
    source,
    config,
    collector,
    calib_data,
    working,
    ranges,
    *,
    prefix: str,
    build_head_fn,
    run_batch_fn,
    need_norm: bool = False,
) -> int:
    plan = _streamed_source_plan(source, config, preserve_mtp=True)
    head, extra = build_head_fn(plan)
    head.eval()
    head.load_weights(
        [
            (key[len(prefix) :], plan.pop(key))
            for key in list(plan)
            if key.startswith(prefix)
        ],
        strict=True,
    )
    embed_weight = plan.pop(_STREAM_EMBED_KEY)
    embed = nn.Embedding(*embed_weight.shape)
    embed.weight = embed_weight
    to_eval = [head.parameters(), embed.parameters()]
    norm = None
    if need_norm:
        norm = nn.RMSNorm(int(embed_weight.shape[1]), eps=float(extra.rms_norm_eps))
        norm.weight = plan.pop("language_model.model.norm.weight")
        to_eval.append(norm.parameters())
    del embed_weight
    mx.eval(*to_eval)
    installed = collector.install(head, name_prefix=prefix)
    try:
        for hidden, (lo, hi) in zip(working, ranges):
            run_batch_fn(head, hidden, calib_data[lo:hi, 1:], embed, norm)
    finally:
        collector.restore(head)
    return installed


def _collect_streamed_qwen4_mtp(source, config, collector, calib_data, working, ranges):
    """Collect the head after the trunk generator has released its last block."""
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpMTPModule

    def _run(head, hidden, ids, embed, _norm):
        cache = [QSAKVCache() for _ in head.layers]
        outputs = head(hidden[:, :-1, :], ids, embed, cache)
        mx.eval(*outputs)

    return _run_streamed_mtp_head(
        source,
        config,
        collector,
        calib_data,
        working,
        ranges,
        prefix="mtp.",
        build_head_fn=lambda _p: (
            Qwen4ExpMTPModule(TextConfig.from_dict(config["text_config"])),
            None,
        ),
        run_batch_fn=_run,
    )


def _streamed_hy_v4_hc_head(plan, config: dict):
    """Hy4's stream-collapsing head, sourced from the checkpoint."""
    from omlx.patches.hy_v4.config import ModelConfig
    from omlx.patches.hy_v4.layers import HyperHead

    head = HyperHead(ModelConfig.from_dict(config).text_config)
    prefix = "language_model.model.hc_head."
    head.load_weights(
        [(k[len(prefix) :], plan.pop(k)) for k in list(plan) if k.startswith(prefix)],
        strict=True,
    )
    head.eval()
    mx.eval(head.parameters())
    return head


_QWEN4_EXP_FINAL_MIXER_PREFIX = "language_model.model.hyper_connection_mixer."


def _streamed_qwen4_exp_final_modules(source, config, *, materialize_head: bool = True):
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedResidual

    plan = _streamed_source_plan(source, config)
    head_key = "language_model.lm_head.weight"
    keys = [key for key in plan if key.startswith(_QWEN4_EXP_FINAL_MIXER_PREFIX)]
    if not keys or head_key not in plan:
        return None
    mixer = Qwen4ExpGatedResidual(
        TextConfig.from_dict(config.get("text_config") or config), use_combine=False
    )
    mixer.load_weights(
        [(key[len(_QWEN4_EXP_FINAL_MIXER_PREFIX) :], plan.pop(key)) for key in keys],
        strict=True,
    )
    if materialize_head:
        head_weight = plan.pop(head_key)
        head = nn.Linear(head_weight.shape[-1], head_weight.shape[0], bias=False)
        head.weight = head_weight
    else:
        head = nn.Linear(mixer.hidden_size, 1, bias=False)
    mixer.eval()
    head.eval()
    mx.eval(mixer.parameters())
    if materialize_head:
        mx.eval(head.parameters())
    return mixer, head


def _collect_streamed_qwen4_exp_final(source, config, collector, working) -> int:
    built = _streamed_qwen4_exp_final_modules(source, config, materialize_head=False)
    if built is None:
        return 0
    mixer, head = built
    before = len(collector.entries)
    collector.install(mixer, name_prefix=_QWEN4_EXP_FINAL_MIXER_PREFIX)
    try:
        for hidden in working:
            mixed = mixer._forward(hidden)
            collector.collect_dense("language_model.lm_head", head, mixed)
    finally:
        collector.restore(mixer)
    del mixer, head, built
    mx.clear_cache()
    return 1 if len(collector.entries) > before else 0


def _refine_streamed_qwen4_exp_final(source, config, working, writer, stats) -> None:
    built = _streamed_qwen4_exp_final_modules(source, config)
    if built is None:
        return
    _refine_qwen4_exp_final(*built, working, writer, stats)
    del built
    mx.clear_cache()


def _refine_qwen4_exp_final(mixer, head, hidden_states, writer, stats) -> None:
    collector = _OQGramCollector()
    collector.install(mixer, name_prefix=_QWEN4_EXP_FINAL_MIXER_PREFIX)
    modules = dict(collector._prefixed_modules)
    try:
        for hidden in hidden_states:
            collector.begin_forward()
            mixed = mixer._forward(hidden)
            if head is not None:
                collector.collect_dense("language_model.lm_head", head, mixed)
        if head is not None:
            modules["language_model.lm_head"] = head
        _refine_captured(collector, modules, writer, stats)
    finally:
        collector.restore(mixer)


def _collect_streamed_untied_lm_head(source, config, collector, working) -> int:
    """Streamed counterpart of _collect_untied_lm_head_imatrix."""
    plan = _streamed_source_plan(source, config)
    norm_key = "language_model.model.norm.weight"
    head_key = "language_model.lm_head.weight"
    if head_key not in plan or norm_key not in plan:
        return 0
    collapse = (
        _streamed_hy_v4_hc_head(plan, config) if _is_hy_v4_config(config) else None
    )
    head_weight = plan.pop(head_key)
    norm_weight = plan.pop(norm_key)
    hidden_size = int(head_weight.shape[1])
    norm = nn.RMSNorm(hidden_size, eps=_stream_final_norm_eps(config))
    norm.weight = norm_weight
    head = nn.Linear(hidden_size, int(head_weight.shape[0]), bias=False)
    head.weight = head_weight
    norm.eval()
    head.eval()
    mx.eval(norm.parameters(), head.parameters())
    before = len(collector.entries)
    for hidden in working:
        if collapse is not None:
            h = collapse(hidden)
        elif getattr(hidden, "ndim", 0) == 4:
            h = hidden.mean(axis=2)
        else:
            h = hidden
        collector.collect_dense("language_model.lm_head", head, norm(h))
    del norm, head, head_weight, norm_weight, collapse
    mx.clear_cache()
    return 1 if len(collector.entries) > before else 0


def _collect_streamed_glm5_next_mtp(
    source, config, collector, calib_data, working, ranges
) -> int:
    """Streamed counterpart of the glm5_next branch of _collect_mtp_head_imatrix."""
    from mlx_vlm.models.glm5_next import language as g5_lang
    from mlx_vlm.models.glm5_next.config import TextConfig
    from omlx.patches.mlx_vlm_mtp import glm5_next_vlm_runtime

    glm5_next_vlm_runtime.apply()
    return _run_streamed_mtp_head(
        source,
        config,
        collector,
        calib_data,
        working,
        ranges,
        prefix="language_model.mtp.0.",
        build_head_fn=lambda _p: (
            g5_lang.Glm5NextMTPBlock(TextConfig.from_dict(config["text_config"])),
            None,
        ),
        run_batch_fn=lambda head, hidden, ids, embed, _n: _run_glm5_next_mtp_blocks(
            [head], hidden, embed, ids
        ),
    )


def _qwen3_5_stream_mtp_head(config: dict):
    """The MTP head oMLX attaches to the resident Qwen3.5 model, and its args."""
    if _is_vlm_load(config):
        from omlx.patches.mlx_vlm_mtp import apply_mlx_vlm_mtp_runtime_patch

        apply_mlx_vlm_mtp_runtime_patch(_stream_source_model_type(config))
    else:
        from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch

        apply_mlx_lm_mtp_patch()
    args, layer_cls = _qwen3_5_stream_text_args(config)
    return sys.modules[layer_cls.__module__].MTPModule(args), args


def _collect_streamed_qwen3_5_mtp(
    source, config, collector, calib_data, working, ranges
) -> int:
    """Streamed counterpart of the generic branch of _collect_mtp_head_imatrix."""
    from mlx_lm.models.cache import KVCache

    def _run(head, hidden, ids, embed, norm):
        cache = [KVCache() for _ in head.layers]
        out = head(norm(hidden[:, :-1, :]), ids, embed, cache)
        mx.eval(out)

    return _run_streamed_mtp_head(
        source,
        config,
        collector,
        calib_data,
        working,
        ranges,
        prefix="language_model.mtp.",
        build_head_fn=lambda _p: _qwen3_5_stream_mtp_head(config),
        run_batch_fn=_run,
        need_norm=True,
    )


def _collect_imatrix_streaming(
    source,
    tokenizer,
    config,
    *,
    calib_dataset: str = _OQE_CALIB_DATASET,
    num_samples: int = 128,
    seq_length: int = 512,
    progress_callback=None,
    progress_start: float = 13.0,
    progress_end: float = 18.0,
    trust_remote_code: bool = False,
    calib_data=None,
    calib_seed: int = _OQE_STREAM_CALIB_SEED,
    require_mtp_entries: bool = True,
) -> tuple[dict[str, OQImatrixEntry], dict[str, Any]]:
    """Collect the oQe imatrix with one decoder layer resident at a time."""
    from omlx.utils.model_loading import _checkpoint_has_mtp_weights, _has_mtp_heads

    source = Path(source)
    model_type = _stream_source_model_type(config)
    is_glm5_next = model_type == "glm5_next"
    is_qwen4_exp = is_qwen4_exp_model_type(model_type)
    is_hy_v4 = _is_hy_v4_config(config)
    collect_mtp = (
        require_mtp_entries
        and (is_qwen4_exp or is_glm5_next or _is_qwen3_5_stream(config))
        and _has_mtp_heads(config)
        and _checkpoint_has_mtp_weights(source)
    )
    adaptive_max_samples, step_samples = _adaptive_sample_bounds(num_samples)
    if calib_data is None:
        mx.random.seed(int(calib_seed))
        calib_data = _load_calibration_data(
            tokenizer,
            dataset=calib_dataset,
            num_samples=adaptive_max_samples,
            seq_length=seq_length,
        )
    if calib_data is None:
        return {}, {"dataset": calib_dataset, "processed_samples": 0}

    available_samples = int(calib_data.shape[0])
    max_samples = min(available_samples, adaptive_max_samples)
    batch_plan = _oqe_calibration_batch_plan(
        config, requested_samples=step_samples, seq_length=seq_length
    )
    micro_batch_size = int(batch_plan["micro_batch_size"])
    calib_data = calib_data[:max_samples]
    if is_qwen4_exp:
        _qwen4_exp_apply_compat_patch()

    def embed_rows(weight, lo: int, hi: int):
        rows = _streamed_embed(weight, calib_data[lo:hi], config)
        if is_qwen4_exp:
            rows, _, _ = _streamed_qwen4_exp_state(config, calib_data[lo:hi], rows)
        elif is_glm5_next:
            rows, _ = _streamed_glm5_next_state(config, rows)
        elif is_hy_v4:
            rows, _, _ = _streamed_hy_v4_state(config, calib_data[lo:hi], rows)
        mx.eval(rows)
        return rows

    embed_weight = _streamed_embed_weight(source, config)
    embedded = _streamed_embed(embed_weight, calib_data[:1], config)
    mx.eval(embedded)
    del embed_weight
    mx.clear_cache()

    walk = _prepare_streamed_walk_inputs(
        config, calib_data, embedded, embed_inputs=False
    )
    del embedded

    text_config = config.get("text_config") or {}
    total_layers = int(
        text_config.get("num_hidden_layers") or config.get("num_hidden_layers") or 0
    )

    collector = OQImatrixCollector(
        skip=config.get("_oq_imatrix_capture_skip", frozenset())
    )
    installed = switch_capture_modules = micro_batches = processed_samples = (
        round_index
    ) = 0
    capture_module_classes: dict[str, int] = {}
    rounds: list[dict[str, Any]] = []
    require_expert_counts = False
    coverage, coverage_sufficient, collection_sufficient = _imatrix_round_status(
        collector.entries, 0, num_samples, require_expert_counts
    )

    logger.info(
        "oQe imatrix streaming: adaptive max=%d, step=%d, micro-batch=%d "
        "(available=%s, capture budget=%s)",
        max_samples,
        step_samples,
        micro_batch_size,
        format_bytes(int(batch_plan["live_available_bytes"]), decimals=1),
        format_bytes(int(batch_plan["capture_budget_bytes"]), decimals=1),
    )

    while processed_samples < max_samples:
        round_start = processed_samples
        round_stop = min(round_start + step_samples, max_samples)
        ranges = _stream_round_micro_ranges(round_start, round_stop, micro_batch_size)
        round_weight = _streamed_embed_weight(source, config)
        working = [embed_rows(round_weight, lo, hi) for lo, hi in ranges]
        del round_weight
        mx.clear_cache()
        slot_states = walk["slot_states"](ranges) if walk["slot_states"] else None

        first_streamed_layer = round_index == 0
        for layer_idx, block, _is_moe in _iter_streamed_layer_blocks(
            source, config, trust_remote_code=trust_remote_code
        ):
            prefix = f"{_STREAM_TEXT_LAYER_PREFIX}{layer_idx}."
            layer_installed = collector.install(block, name_prefix=prefix)
            if round_index == 0:
                installed += layer_installed
            if first_streamed_layer:
                first_streamed_layer = False
                if layer_installed == 0:
                    collector.restore(block)
                    raise RuntimeError(
                        f"streamed layer {layer_idx}: collector installed 0 "
                        f"capture modules on {type(block).__name__}; the source "
                        "layout does not match the capture predicate. Refusing "
                        f"to sweep all {total_layers} layers for an empty imatrix"
                    )
            layer_mask = _streamed_layer_mask(walk, layer_idx, block)
            try:
                for slot in range(len(working)):
                    out, _ = _forward_layer_result(
                        block,
                        working[slot],
                        layer_mask,
                        (
                            slot_states[slot]
                            if slot_states is not None
                            else walk["position_ids"]
                        ),
                        layer_idx=layer_idx,
                    )
                    if out is None:
                        raise RuntimeError(
                            f"streamed layer {layer_idx} forward returned no "
                            f"output for {type(block).__name__}: every "
                            "signature in the (inputs, mask, None, "
                            "position_ids) family failed; refusing to "
                            "continue with a partial imatrix"
                        )
                    mx.eval(out)
                    working[slot] = out
            finally:
                collector.restore(block)
            del block
            mx.synchronize()
            mx.clear_cache()
            active = _check_stream_active_memory(
                f"streamed layer {layer_idx}", layer_idx
            )
            logger.info(
                "oQe imatrix streaming: round %d layer %d/%d done (active %.1f GB, peak %.1f GB, cache %.1f GB)",
                round_index + 1,
                layer_idx + 1,
                total_layers,
                active / 1e9,
                mx.get_peak_memory() / 1e9,
                mx.get_cache_memory() / 1e9,
            )
            layer_frac = (layer_idx + 1) / total_layers if total_layers else 1.0
            round_span = round_stop - round_start
            frac = (round_start + round_span * layer_frac) / max(max_samples, 1)
            pct = progress_start + min(max(frac, 0.0), 1.0) * (
                progress_end - progress_start
            )
            _emit_progress(
                progress_callback,
                "imatrix",
                pct,
                f"oQe imatrix streaming round {round_index + 1}: layer {layer_idx + 1}/{total_layers or '?'}",
                {
                    "round": round_index + 1,
                    "layer": layer_idx,
                    "processed_samples": processed_samples,
                    "round_samples": round_span,
                    "max_samples": max_samples,
                    "micro_batch_size": micro_batch_size,
                    "active_memory_bytes": int(active),
                },
            )

        if (
            is_qwen4_exp
            or is_glm5_next
            or is_hy_v4
            or model_type in ("flint", "muse_glimmer")
        ):
            if is_qwen4_exp:
                head_entries = _collect_streamed_qwen4_exp_final(
                    source, config, collector, working
                )
            else:
                head_entries = _collect_streamed_untied_lm_head(
                    source, config, collector, working
                )
            if round_index == 0:
                installed += head_entries

        if collect_mtp:
            collect_head = (
                _collect_streamed_glm5_next_mtp
                if is_glm5_next
                else (
                    _collect_streamed_qwen3_5_mtp
                    if _is_qwen3_5_stream(config)
                    else _collect_streamed_qwen4_mtp
                )
            )
            head_installed = collect_head(
                source, config, collector, calib_data, working, ranges
            )
            if round_index == 0:
                installed += head_installed

        if round_index == 0:
            capture_module_classes = dict(collector.capture_module_classes)
            switch_capture_modules = int(collector.switch_capture_modules)
            require_expert_counts = _imatrix_requires_expert_counts(
                config, switch_capture_modules
            )
            if installed == 0:
                return {}, {
                    "dataset": calib_dataset,
                    "installed_modules": 0,
                    "processed_samples": 0,
                }

        del working, slot_states
        mx.clear_cache()

        processed_samples = round_stop
        micro_batches += len(ranges)
        round_index += 1
        coverage, coverage_sufficient, collection_sufficient = _record_imatrix_round(
            collector,
            processed_samples,
            max_samples,
            num_samples,
            require_expert_counts,
            rounds,
            "oQe imatrix streaming",
            f"round {round_index} done",
        )
        if collection_sufficient or _imatrix_coverage_stalled(rounds):
            break

    _warn_missing_expert_counts(
        "oQe imatrix streaming", require_expert_counts, coverage
    )

    metadata = _build_imatrix_metadata(
        calib_dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
        step_samples=step_samples,
        max_samples=max_samples,
        available_samples=available_samples,
        micro_batch_size=micro_batch_size,
        micro_batches=micro_batches,
        batch_plan=batch_plan,
        processed_samples=processed_samples,
        installed=installed,
        capture_module_classes=capture_module_classes,
        switch_capture_modules=switch_capture_modules,
        require_expert_counts=require_expert_counts,
        coverage_sufficient=coverage_sufficient,
        collection_sufficient=collection_sufficient,
        coverage=coverage,
        rounds=rounds,
        extra={"load_kind": "streaming"},
    )
    return _oq_imatrix_entries(collector.entries, config), metadata


_OQE_REFINE_SEQ_LENGTH = 512
_OQE_REFINE_EXPERT_BYTES = 4 << 30
# Quantizing an expert range keeps about this many float32 copies of its weights
# alive (input, rotation, error, error @ H, ...); down projections have few
# inputs and many outputs, so their ranges must count the weights too.
_OQE_REFINE_WEIGHT_COPIES = 10
# Model types whose calibration walk runs outside the generic layer path.
# V4.1 never reaches this path: its exporter refines its routed experts itself.
_OQE_REFINE_UNSUPPORTED_TYPES = frozenset({"deepseek_v41", "muse_spark"})


class _OQGramCollector(OQImatrixCollector):
    """Collect input Gram matrices X^T X for oQe code refinement."""

    def __init__(self, skip: frozenset = frozenset()):
        super().__init__(skip)
        self.grams: dict[str, mx.array] = {}
        self.switch_rows: dict[str, list[tuple[mx.array, np.ndarray, np.ndarray]]] = {}
        self.aliases: dict[str, str] = {}
        self._readers: dict[tuple[int, ...], tuple[tuple, str]] = {}

    def begin_forward(self) -> None:
        self._readers = {}

    def _first_reader(self, name: str, *arrays) -> bool:
        key = tuple(id(a) for a in arrays)
        seen = self._readers.get(key)
        if seen is None:
            self._readers[key] = (arrays, name)
            return True
        if seen[1] != name:
            self.aliases[name] = seen[1]
        return False

    def collect_dense(self, name: str, module, x) -> None:
        try:
            in_dim = self._module_in_dim(module)
            if int(x.shape[-1]) != in_dim or not self._first_reader(name, x):
                return
            rows = x.reshape(-1, in_dim).astype(mx.float32)
            gram = rows.T @ rows
            if name in self.grams:
                gram = gram + self.grams[name]
            mx.eval(gram)
            self.grams[name] = gram
        except Exception as e:
            logger.debug("oQe refine dense capture skipped for %s: %s", name, e)

    def collect_multi(self, name: str, module, x, *, transpose: bool = True) -> None:
        return None

    def collect_switch(self, name: str, module, x, indices) -> None:
        try:
            in_dim = int(getattr(module, "input_dims", module.weight.shape[-1]))
            if int(x.shape[-1]) != in_dim or not self._first_reader(name, x, indices):
                return
            mx.eval(x, indices)
            rows = x.reshape(-1, in_dim).astype(mx.bfloat16)
            idx = np.asarray(indices).astype(np.int64)
            idx_2d = (
                idx.reshape(-1, idx.shape[-1]) if idx.ndim > 1 else idx.reshape(-1, 1)
            )
            if rows.shape[0] == idx_2d.shape[0]:
                row_ids = np.repeat(np.arange(idx_2d.shape[0]), idx_2d.shape[1])
            elif rows.shape[0] == idx_2d.size:
                row_ids = np.arange(idx_2d.size)
            else:
                return
            mx.eval(rows)
            self.switch_rows.setdefault(name, []).append(
                (rows, row_ids, idx_2d.reshape(-1))
            )
        except Exception as e:
            logger.debug("oQe refine switch capture skipped for %s: %s", name, e)

    def _merged_rows(self, name: str):
        parts = self.switch_rows[name]
        if len(parts) > 1:
            offsets = np.cumsum([0] + [int(p[0].shape[0]) for p in parts])
            merged = (
                mx.concatenate([p[0] for p in parts], axis=0),
                np.concatenate([p[1] + off for p, off in zip(parts, offsets)]),
                np.concatenate([p[2] for p in parts]),
            )
            mx.eval(merged[0])
            parts = self.switch_rows[name] = [merged]
        return parts[0]

    def expert_ranges(self, name: str, n_experts: int, in_dim: int, out_dim: int):
        counts = np.bincount(self._merged_rows(name)[2], minlength=n_experts)
        first, used = 0, 0
        for e in range(n_experts):
            cost = (
                (in_dim + int(counts[e]) + _OQE_REFINE_WEIGHT_COPIES * out_dim)
                * in_dim
                * 4
            )
            if e > first and used + cost > _OQE_REFINE_EXPERT_BYTES:
                yield first, e
                first, used = e, 0
            used += cost
        yield first, n_experts

    def owner(self, name: str) -> str:
        owner = self.aliases.get(name, name)
        if owner not in self.switch_rows:
            raise RuntimeError(f"oQe: no calibration input for {name}")
        return owner

    def switch_gram(self, name: str, first: int, stop: int):
        rows, row_ids, experts = self._merged_rows(name)
        keep = (experts >= first) & (experts < stop)
        row_ids, experts = row_ids[keep], experts[keep] - first
        order = np.argsort(experts, kind="stable")
        counts = np.bincount(experts, minlength=stop - first)
        ends = np.cumsum(counts)
        segments = mx.array(np.stack([ends - counts, ends], axis=1).astype(np.uint32))
        picked = rows[mx.array(row_ids[order].astype(np.int32))].astype(mx.float32)
        gram = mx.segmented_mm(picked.T, picked, segments)
        mx.eval(gram)
        return gram


class _OQRefineWriter:
    """Read affine tensors from output shards and write refined ones back."""

    def __init__(self, output: Path, weight_map: dict[str, str], quantization: dict):
        self.output, self.weight_map, self.quantization = (
            output,
            weight_map,
            quantization,
        )
        self.pending: dict[str, dict[str, mx.array]] = {}
        self.last_layer: dict[str, int] = {}
        self._read_name: str | None = None
        self._read_tensors: dict[str, mx.array] = {}
        for key, shard in weight_map.items():
            if key.endswith(".scales") and self.spec(key[:-7]) is not None:
                layer = _extract_layer_index(key[:-7])
                self.last_layer[shard] = max(
                    self.last_layer.get(shard, -1), layer if layer >= 0 else sys.maxsize
                )

    def spec(self, base: str) -> tuple[int, int] | None:
        if (
            f"{base}.weight" not in self.weight_map
            or f"{base}.biases" not in self.weight_map
        ):
            return None
        entry = self.quantization.get(base)
        cfg = entry if isinstance(entry, dict) else self.quantization
        return (
            (int(cfg["bits"]), int(cfg["group_size"]))
            if cfg.get("mode", "affine") == "affine"
            else None
        )

    def read(self, base: str):
        shard = self.weight_map[f"{base}.weight"]
        if self._read_name != shard:
            self._read_tensors, self._read_name = (
                mx.load(str(self.output / shard)),
                shard,
            )
        return tuple(
            self._read_tensors[f"{base}.{p}"] for p in ("weight", "scales", "biases")
        )

    def write(self, base: str, packed) -> None:
        self.pending.setdefault(self.weight_map[f"{base}.weight"], {})[
            f"{base}.weight"
        ] = packed

    def process(self, collector, modules: dict, stats: dict) -> None:
        _refine_captured(collector, modules, self, stats)

    def layer_done(self, layer_idx: int) -> None:
        for shard, last in list(self.last_layer.items()):
            if last <= layer_idx:
                self._flush(shard)

    def finish(self) -> None:
        for shard in list(self.last_layer):
            self._flush(shard)

    def _flush(self, shard: str) -> None:
        self.last_layer.pop(shard, None)
        if not (pending := self.pending.pop(shard, None)):
            return
        if self._read_name == shard:
            self._read_name, self._read_tensors = None, {}
        path = self.output / shard
        tensors = mx.load(str(path))
        tensors.update(pending)
        mx.eval(list(tensors.values()))
        tmp = path.with_name(f".refine-{shard}")
        mx.save_safetensors(str(tmp), tensors, metadata={"format": "mlx"})
        os.replace(tmp, path)
        mx.clear_cache()


def _load_oqe_refine_calibration(tokenizer, num_samples: int, seq_length: int):
    calib = _load_calibration_data(
        tokenizer,
        dataset=_OQE_CALIB_DATASET,
        num_samples=num_samples,
        seq_length=seq_length,
    )
    path = Path(__file__).parent / "oqe_refine_calibration_data.json"
    if not path.exists():
        raise FileNotFoundError(f"oQe refinement calibration data not found: {path}")
    if calib is None:
        return None
    extra = json.loads(path.read_text(encoding="utf-8"))
    base_data = json.loads(
        (Path(__file__).parent / "oqe_calibration_data.json").read_text(
            encoding="utf-8"
        )
    )
    n = _OQE_REFINE_EXTRA_SAMPLES
    rows = [
        calib,
        *(
            _token_rows(tokenizer, extra[lang], seq_length)[:n]
            for lang in ("de", "fr", "es")
        ),
    ]
    chunks = _token_rows(tokenizer, base_data["code"], seq_length)
    if chunks.shape[0] > 0:
        rows.append(
            chunks[mx.random.permutation(chunks.shape[0], key=mx.random.key(1))[:n]]
        )
    out = mx.concatenate([r.astype(calib.dtype) for r in rows], axis=0)
    logger.info(f"oQe refine calibration: {out.shape[0]} samples x {seq_length} tokens")
    return out


def _token_rows(tokenizer, texts, seq_length: int):
    ids = [i for text in texts for i in _encoded_ids(tokenizer, text)]
    return mx.array(
        ids[: (len(ids) // seq_length) * seq_length], dtype=mx.int32
    ).reshape(-1, seq_length)


def _refine_expert_chunks(collector, owner, targets):
    first_src, first_packed = targets[0][0], targets[0][1]
    n_exp, out_dim = int(first_packed.shape[0]), int(first_packed.shape[1])
    in_dim = (
        int(first_src.shape[-1])
        if isinstance(first_src, mx.array)
        else int(first_packed.shape[2]) * 32 // targets[0][4]
    )
    parts, sums = [[] for _ in targets], [[0.0, 0.0, False] for _ in targets]
    for first, stop in collector.expert_ranges(owner, n_exp, in_dim, out_dim):
        hessian = _shrunk_gram(collector.switch_gram(owner, first, stop))
        for i, (src, packed, scales, biases, bits, gs) in enumerate(targets):
            w_slice = (
                src[first:stop]
                if isinstance(src, mx.array)
                else _float_experts(src, first, stop)
            )
            res = _refine_affine_codes(
                w_slice,
                packed[first:stop],
                scales[first:stop],
                biases[first:stop],
                hessian,
                bits,
                gs,
            )
            if res is None:
                parts[i].append(packed[first:stop])
                continue
            parts[i].append(res[0])
            sums[i][0] += res[1]
            sums[i][1] += res[2]
            sums[i][2] = True
        del hessian
        mx.clear_cache()
    return [
        (mx.concatenate(p, axis=0), b, a) if c else None
        for p, (b, a, c) in zip(parts, sums)
    ]


def _refine_switch_codes(collector, owner, targets):
    return _refine_expert_chunks(collector, owner, [t[1:] for t in targets])


def _refine_captured(collector, modules: dict, writer, stats: dict) -> None:
    groups: dict[str, list] = {}
    for name, module in modules.items():
        spec, weight = writer.spec(name), getattr(module, "weight", None)
        if spec is None or weight is None:
            continue
        if weight.dtype not in (mx.bfloat16, mx.float16, mx.float32):
            stats["quantized"] += 1
            continue
        packed, scales, biases = writer.read(name)
        if tuple(packed.shape[:-1]) != tuple(weight.shape[:-1]) or int(
            packed.shape[-1]
        ) * 32 // spec[0] != int(weight.shape[-1]):
            continue
        groups.setdefault(collector.aliases.get(name, name), []).append(
            (name, weight, packed, scales, biases, *spec)
        )
    for owner in list(groups):
        targets = groups.pop(owner)
        if owner in collector.grams:
            hessian = _shrunk_gram(collector.grams.pop(owner))
            results = [
                _refine_affine_codes(w, p, s, b, hessian, bits, gs)
                for _, w, p, s, b, bits, gs in targets
            ]
            del hessian
        elif owner in collector.switch_rows:
            results = _refine_switch_codes(collector, owner, targets)
            collector.switch_rows.pop(owner)
        else:
            continue
        for target, result in zip(targets, results):
            if result is None:
                stats["kept"] += 1
                continue
            writer.write(target[0], result[0])
            stats["tensors"] += 1
            stats["before"] += result[1]
            stats["after"] += result[2]
        del targets, results
        mx.clear_cache()


def _float_experts(module, first: int, stop: int) -> mx.array:
    if "scales" not in module:
        return module.weight[first:stop].astype(mx.float32)
    biases = module.get("biases")
    return mx.dequantize(
        module.weight[first:stop],
        module.scales[first:stop],
        None if biases is None else biases[first:stop],
        group_size=module.group_size,
        bits=module.bits,
        mode=module.mode,
    ).astype(mx.float32)


def _refine_expert_grams(output, weight_map, quantization, names, grams, progress):
    expert_map = {k: v for k, v in weight_map.items() if k.rsplit(".", 1)[0] in names}
    writer = _OQRefineWriter(Path(output), expert_map, quantization)
    layer_count = len({_extract_layer_index(name) for name in names})
    stats = {"tensors": 0, "kept": 0, "before": 0.0, "after": 0.0}
    for done, (layer, modules, collector) in enumerate(grams, start=1):
        for name, module in modules.items():
            if name not in names:
                continue
            packed, scales, biases = writer.read(name)
            bits, group_size = writer.spec(name)
            (result,) = _refine_expert_chunks(
                collector,
                collector.owner(name),
                [(module, packed, scales, biases, bits, group_size)],
            )
            if result is None:
                stats["kept"] += 1
                continue
            writer.write(name, result[0])
            stats["tensors"] += 1
            stats["before"] += result[1]
            stats["after"] += result[2]
        writer.layer_done(layer)
        if progress is not None:
            progress(done, layer_count)
        logger.info(
            "oQe expert refine: layer %d done (%d/%d)", layer, done, layer_count
        )
    writer.finish()
    gain = 1.0 - stats["after"] / stats["before"] if stats["before"] > 0 else 0.0
    logger.info(
        "oQe expert refine: %d tensors refined (%d kept), Hessian error -%.1f%%",
        stats["tensors"],
        stats["kept"],
        100.0 * gain,
    )
    return {"status": "done", **stats, "hessian_error_reduction": round(gain, 4)}


def _refine_head(model, layers, hidden_states, writer, stats) -> None:
    """Refine an untied head and any Qwen4 mixer applied before it."""
    core = _find_layer_model(model, layers)
    mixer = getattr(core, "hyper_connection_mixer", None)
    heads = [
        (path, module)
        for path, module in model.named_modules()
        if path.split(".")[-1] == "lm_head"
        and "mtp" not in path
        and writer.spec(path) is not None
    ]
    if len(heads) > 1 or (mixer is None and len(heads) != 1):
        return
    name, module = heads[0] if heads else (None, None)
    if module is not None:
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2:
            return
    if mixer is not None:
        _refine_qwen4_exp_final(mixer, module, hidden_states, writer, stats)
        return
    norm = getattr(core, "norm", None)
    if norm is None:
        return
    collector = _OQGramCollector()
    for hidden in hidden_states:
        collector.begin_forward()
        collector.collect_dense(name, module, norm(hidden))
    _refine_captured(collector, {name: module}, writer, stats)


def _refine_slots(block, prefix, layer_idx, run_slots, writer, stats) -> None:
    collector = _OQGramCollector()
    collector.install(block, name_prefix=prefix)
    modules = dict(collector._prefixed_modules)
    try:
        complete = run_slots(collector)
    finally:
        collector.restore(block)
    if complete:
        writer.process(collector, modules, stats)
    else:
        logger.warning("oQe refine: layer %d forward failed, layer skipped", layer_idx)
        stats["skipped_layers"] += 1
    collector.begin_forward()
    collector.switch_rows.clear()
    collector.grams.clear()
    del collector
    writer.layer_done(layer_idx)
    mx.synchronize()
    mx.clear_cache()


def _refine_oqe_resident(
    model_path, config, writer, stats, *, trust_remote_code, progress
):
    model, tokenizer = _load_calibration_model(
        model_path, config, trust_remote_code=trust_remote_code
    )
    calib = _load_calibration_data(
        tokenizer,
        dataset=_OQE_REFINE_CALIB_DATASET,
        num_samples=_OQE_REFINE_SAMPLES,
        seq_length=_OQE_REFINE_SEQ_LENGTH,
    )
    embed_fn, layers = _find_model_layers(model)
    if calib is None or embed_fn is None or layers is None:
        logger.warning("oQe refine: no calibration data or decoder layers, skipped")
        return
    paths: dict[int, str] = {}
    references: Counter[int] = Counter()
    for path, module in model.named_modules():
        paths[id(module)] = path
        references[id(module)] += 1
    visits_left = Counter(map(id, layers))
    plan = _oqe_calibration_batch_plan(
        config,
        requested_samples=int(calib.shape[0]),
        seq_length=int(calib.shape[1]),
        model_bytes=_calibration_resident_checkpoint_bytes(model_path, config),
    )
    micro = max(1, int(plan["micro_batch_size"]))
    noncausal = _noncausal_attention(config)
    slots = []
    for lo in range(0, int(calib.shape[0]), micro):
        batch = calib[lo : lo + micro]
        hidden, masks, state = _prepare_layer_inputs(
            model, layers, batch, embed_fn(batch), noncausal=noncausal
        )
        mx.eval(hidden)
        slots.append([hidden, masks, state])

    for layer_idx, block in enumerate(layers):

        def run_slots(collector, layer_idx=layer_idx, block=block):
            complete = True
            for slot in slots:
                collector.begin_forward()
                state = slot[2]
                prev = (
                    state.get("prev_topk_indices")
                    if isinstance(state, dict) and state.get("kind") == "glm_moe_dsa"
                    else None
                )
                mask = slot[1][layer_idx] if layer_idx < len(slot[1]) else None
                out, aux = _forward_layer_result(
                    block, slot[0], mask, state, layer_idx=layer_idx
                )
                # Same as the imatrix walk: a failed forward keeps its input.
                if out is None:
                    complete = False
                    continue
                _commit_layer_forward_aux(state, layer_idx, aux, fallback=prev)
                mx.eval(out)
                slot[0] = out
            return complete

        _refine_slots(
            block, f"{paths[id(block)]}.", layer_idx, run_slots, writer, stats
        )
        visits_left[id(block)] -= 1
        if visits_left[id(block)] == 0:
            block_refs = references[id(block)]
            for module in block.modules():
                references[id(module)] -= block_refs

            def releasable(module, key, value):
                return references[id(module)] == 0 and nn.Module.valid_parameter_filter(
                    module, key, value
                )

            block.apply(lambda _: mx.array([]), releasable)
            mx.clear_cache()
        progress(layer_idx + 1, len(layers))

    # Dict states and hyper-connection streams build the head input differently.
    qwen4_exp = _is_qwen4_exp_config(config)
    plain = all(s[0].ndim == 3 for s in slots) and (
        qwen4_exp or not any(isinstance(s[2], dict) for s in slots)
    )
    if plain and stats["skipped_layers"] == 0:
        _refine_head(model, layers, [s[0] for s in slots], writer, stats)
    del model, tokenizer


def _refine_oqe_streamed(source, config, writer, stats, *, trust_remote_code, progress):
    tokenizer = load_mlx_lm_tokenizer(
        Path(source), {"trust_remote_code": trust_remote_code}
    )
    calib = _load_calibration_data(
        tokenizer,
        dataset=_OQE_REFINE_CALIB_DATASET,
        num_samples=_OQE_REFINE_SAMPLES,
        seq_length=_OQE_REFINE_SEQ_LENGTH,
    )
    if calib is None:
        logger.warning("oQe refine: no calibration data, skipped")
        return
    is_qwen4_exp = is_qwen4_exp_model_type(_stream_source_model_type(config))
    if is_qwen4_exp:
        _qwen4_exp_apply_compat_patch()
    embed_weight = _streamed_embed_weight(source, config)
    embedded = _streamed_embed(embed_weight, calib, config)
    del embed_weight
    mx.eval(embedded)
    walk = _prepare_streamed_walk_inputs(config, calib, embedded)
    embedded = walk["inputs"]
    mx.eval(embedded)
    plan = _oqe_calibration_batch_plan(
        config, requested_samples=int(calib.shape[0]), seq_length=int(calib.shape[1])
    )
    ranges = _stream_round_micro_ranges(
        0, int(calib.shape[0]), max(1, int(plan["micro_batch_size"]))
    )
    working = [embedded[lo:hi] for lo, hi in ranges]
    slot_states = (
        walk["slot_states"](ranges) if walk["slot_states"] is not None else None
    )
    text_config = config.get("text_config") or config
    total_layers = int(text_config.get("num_hidden_layers") or 0)
    for layer_idx, block, _is_moe in _iter_streamed_layer_blocks(
        source, config, trust_remote_code=trust_remote_code
    ):
        layer_mask = _streamed_layer_mask(walk, layer_idx, block)

        def run_slots(
            collector, layer_idx=layer_idx, block=block, layer_mask=layer_mask
        ):
            complete = True
            for slot in range(len(working)):
                collector.begin_forward()
                out, _ = _forward_layer_result(
                    block,
                    working[slot],
                    layer_mask,
                    (
                        slot_states[slot]
                        if slot_states is not None
                        else walk["position_ids"]
                    ),
                    layer_idx=layer_idx,
                )
                if out is None:
                    complete = False
                    continue
                mx.eval(out)
                working[slot] = out
            return complete

        _refine_slots(
            block,
            f"{_STREAM_TEXT_LAYER_PREFIX}{layer_idx}.",
            layer_idx,
            run_slots,
            writer,
            stats,
        )
        del block
        progress(layer_idx + 1, total_layers)

    if is_qwen4_exp and stats["skipped_layers"] == 0:
        _refine_streamed_qwen4_exp_final(source, config, working, writer, stats)


def _new_refine_stats() -> dict:
    return {
        "tensors": 0,
        "kept": 0,
        "quantized": 0,
        "skipped_layers": 0,
        "before": 0.0,
        "after": 0.0,
    }


def _finish_refine_walk(writer, stats: dict, started: float) -> float:
    writer.finish()
    mx.synchronize()
    mx.clear_cache()
    if stats["quantized"]:
        logger.warning(
            "oQe refine: %d modules with quantized source weights kept their rounding",
            stats["quantized"],
        )
    return _time.monotonic() - started


def _refine_progress_cb(
    progress_callback, stage: str, base: float, span: float, label: str
):
    def progress(done: int, total: int) -> None:
        _emit_progress(
            progress_callback,
            stage,
            base + span * (done / max(total, 1)),
            f"{label}, layer {done}/{total}",
        )

    return progress


def _refine_oqe_output(
    source: Path,
    output: Path,
    config: dict,
    weight_map: dict[str, str],
    quantization: dict,
    *,
    streamed: bool,
    requires_proxy: bool,
    trust_remote_code: bool,
    progress_callback,
) -> dict | None:
    """Hessian code refinement of a finished oQe build, written in place."""
    model_type = str(config.get("model_type", "")).replace("-", "_")
    if model_type in _OQE_REFINE_UNSUPPORTED_TYPES or inkling2_layout.is_inkling2(
        config
    ):
        logger.info("oQe refine: not available for model_type=%s, skipped", model_type)
        return {"status": "skipped", "reason": f"model_type {model_type}"}
    if requires_proxy and not streamed:
        logger.info(
            "oQe refine: the source does not fit in memory and this model type "
            "has no streamed calibration walk, skipped"
        )
        return {"status": "skipped", "reason": "calibrated through a proxy"}

    progress = _refine_progress_cb(
        progress_callback, "refine", 90.0, 2.0, "oQe code refinement"
    )
    if model_type == "ernie5_5_moe":
        return ernie5_5_oq.refine_experts(
            source, output, weight_map, quantization, progress=progress
        )
    if model_type == mistral_large5_oq.MODEL_TYPE:
        return mistral_large5_oq.refine_experts(
            source,
            config,
            output,
            weight_map,
            quantization,
            progress=progress,
        )
    writer = _OQRefineWriter(output, weight_map, quantization)
    stats = _new_refine_stats()
    started = _time.monotonic()
    (_refine_oqe_streamed if streamed else _refine_oqe_resident)(
        str(source),
        config,
        writer,
        stats,
        trust_remote_code=trust_remote_code,
        progress=progress,
    )
    seconds = _finish_refine_walk(writer, stats, started)
    gain = 1.0 - stats["after"] / stats["before"] if stats["before"] > 0 else 0.0
    logger.info(
        "oQe refine: %d tensors refined (%d kept), Hessian error -%.1f%% in %.0fs",
        stats["tensors"],
        stats["kept"],
        100.0 * gain,
        seconds,
    )
    return {
        "status": "done",
        "tensors": stats["tensors"],
        "kept": stats["kept"],
        "quantized_sources": stats["quantized"],
        "skipped_layers": stats["skipped_layers"],
        "hessian_error_reduction": round(gain, 4),
        "seconds": round(seconds, 1),
    }


def _plan_oqh_bits(
    shapes: dict[str, tuple],
    config: dict,
    oq_level,
    group_size: int,
    source_quant_info,
) -> dict[str, int]:
    """{path: bits} of the oQh targets within the bytes of their affine plan."""
    scheme = oqh_targets.scheme_for(config)
    if scheme is None:
        return {}
    planned = {}
    for path, shape in shapes.items():
        if not scheme.is_target(path, shape):
            continue
        bits, gs, mode = _get_predicate_bits(
            f"{path}.weight", config, oq_level, group_size
        )
        source = source_quant_info(f"{path}.weight")
        if source is not None and bits is not None and bits >= source["bits"]:
            continue
        if bits is not None and mode == "affine" and shape[-1] % gs == 0:
            planned[path] = {"bits": bits, "group_size": gs, "mode": mode}
    return oqh_targets.reinvest(
        shapes,
        planned,
        config.get("_oq_sensitivity_map") or {},
        scheme.group_size(oq_level),
        routed_scores=config.get("_oq_routed_sensitivity_map"),
    )


def _write_oqh_output(
    source: Path,
    output: Path,
    config: dict,
    weight_map: dict[str, str],
    quantization: dict,
    target_bits: dict[str, int],
    dtype,
    shard_index: int,
    *,
    group_size: int | None = None,
    streamed: bool,
    trust_remote_code: bool,
    progress_callback,
) -> dict:
    """Write the oQh tensors of a build from original weights and input Grams."""
    writer = OqhWriter(
        _OQRefineWriter(output, weight_map, quantization),
        target_bits,
        dtype,
        shard_index,
        oqh_targets.scheme_for(config),
        group_size,
    )
    stats = _new_refine_stats()
    started = _time.monotonic()
    progress = _refine_progress_cb(
        progress_callback, "oqh", 70.0, 22.0, "oQh quantization"
    )
    if config.get("model_type") == "ernie5_5_moe":
        ernie5_5_oq.write_oqh(source, writer, stats, progress)
    else:
        (_refine_oqe_streamed if streamed else _refine_oqe_resident)(
            str(source),
            config,
            writer,
            stats,
            trust_remote_code=trust_remote_code,
            progress=progress,
        )
    seconds = _finish_refine_walk(writer, stats, started)
    before, after = stats.get("oqh_before", 0.0), stats.get("oqh_after", 0.0)
    gain = 1.0 - after / before if before > 0 else 0.0
    logger.info(
        "oQh: %d tensors, Hessian error -%.1f%% against plain rounding in %.0fs",
        stats.get("oqh_tensors", 0),
        100.0 * gain,
        seconds,
    )
    return {
        "status": "done",
        "tensors": stats.get("oqh_tensors", 0),
        "refined_affine": stats["tensors"],
        "skipped_layers": stats["skipped_layers"],
        "hessian_error_reduction": round(gain, 4),
        "seconds": round(seconds, 1),
        "entries": writer.entries,
        "shards": writer.shard_index,
    }


def _load_calibration_model(
    model_path: str,
    config: dict,
    *,
    trust_remote_code: bool = False,
    mtp_mode: str = "conditional",
    use_lm_config_override: bool = True,
):
    """Load the source model lazily for calibration or sensitivity passes."""
    from omlx.utils.model_loading import (
        _checkpoint_has_mtp_weights,
        _has_mtp_heads,
        maybe_apply_pre_load_patches,
    )

    is_vlm = _is_vlm_load(config)
    has_mtp_weights = _checkpoint_has_mtp_weights(model_path)
    has_mtp_heads = _has_mtp_heads(config)
    calibration_settings = _calibration_model_settings(
        config,
        has_mtp_heads=has_mtp_heads,
        has_mtp_weights=has_mtp_weights,
    )
    patch_kwargs: dict[str, Any] = {"for_vlm": is_vlm}
    if calibration_settings is not None:
        patch_kwargs["model_settings"] = calibration_settings
    maybe_apply_pre_load_patches(model_path, **patch_kwargs)

    restore_mtp_active = None
    has_mtp = has_mtp_heads and has_mtp_weights
    should_toggle_mtp = (
        has_mtp
        if mtp_mode == "conditional"
        else (is_vlm and has_mtp if mtp_mode == "vlm_only" else (not is_vlm or has_mtp))
    )
    if should_toggle_mtp:
        try:
            from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active

            if not is_vlm and mtp_mode == "always_lm":
                from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch

                apply_mlx_lm_mtp_patch()
            if is_vlm:
                from omlx.patches.mlx_vlm_mtp import (
                    apply_mlx_vlm_mtp_patch,
                    apply_mlx_vlm_mtp_runtime_patch,
                )

                apply_mlx_vlm_mtp_patch()
                apply_mlx_vlm_mtp_runtime_patch()
            prev_active = is_mtp_active()
            set_mtp_active(True)

            def _restore_mtp_active():
                set_mtp_active(prev_active)

            restore_mtp_active = _restore_mtp_active
        except Exception as e:
            logger.debug("MTP runtime patch skipped for calibration load: %s", e)

    try:
        if _is_muse_spark(config):
            model, tokenizer = _load_muse_spark_calibration_model(model_path)
        elif is_vlm:
            from mlx_lm.tokenizer_utils import load as load_tokenizer
            from mlx_vlm.utils import load_model as vlm_load_model

            model = vlm_load_model(
                Path(model_path),
                lazy=True,
                trust_remote_code=trust_remote_code,
                strict=False,
            )
            tokenizer = load_tokenizer(
                Path(model_path), {"trust_remote_code": trust_remote_code}
            )
        else:
            from omlx.utils.model_loading import lm_load_compat as lm_load

            lm_kwargs: dict[str, Any] = {
                "lazy": True,
                "trust_remote_code": trust_remote_code,
            }
            if use_lm_config_override:
                lm_kwargs["model_config"] = _sensitivity_lm_config_override(
                    config, model_path
                )
            model, tokenizer = lm_load(model_path, **lm_kwargs)
    except Exception as e:
        logger.error("oQe calibration: model load failed (%s)", e)
        raise RuntimeError(f"oQe calibration model load failed: {e}") from e
    finally:
        if restore_mtp_active is not None:
            restore_mtp_active()

    return model, tokenizer


def _collect_imatrix(
    model_path: str,
    config: dict,
    *,
    calib_dataset: str = _OQE_CALIB_DATASET,
    num_samples: int = 128,
    seq_length: int = 512,
    trust_remote_code: bool = False,
    progress_callback=None,
    progress_start: float = 13.0,
    progress_end: float = 18.0,
) -> tuple[dict[str, OQImatrixEntry], dict[str, Any]]:
    if str(config.get("model_type", "")).replace("-", "_") == "deepseek_v41":
        from .patches.deepseek_v41.calibration import collect_checkpoint_imatrix

        return collect_checkpoint_imatrix(
            model_path,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
        )
    if config.get("model_type") == "ernie5_5_moe":
        return ernie5_5_oq.collect_checkpoint_imatrix(
            model_path,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
        )
    if config.get("model_type") == mistral_large5_oq.MODEL_TYPE:
        return mistral_large5_oq.collect_checkpoint_imatrix(
            model_path,
            config,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
        )

    model, tokenizer = _load_calibration_model(
        model_path, config, trust_remote_code=trust_remote_code
    )

    try:
        model_bytes = _calibration_resident_checkpoint_bytes(model_path, config)
        return _collect_imatrix_from_model(
            model,
            tokenizer,
            config,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
            model_bytes=model_bytes,
        )
    finally:
        del model, tokenizer
        mx.synchronize()
        mx.clear_cache()


def _oqe_cache_missing_mtp_entries(
    cache: OQImatrixData, config: dict, model_path: str
) -> bool:
    """True when the model declares MTP heads but the cache predates the
    MTP-head collection pass (no ``mtp.*`` entries) — force a recollect so
    the head gets calibrated quantization instead of landing in "missing"."""
    if _is_hy_v4_config(config):
        # DFly2 drafts from target caches; no calibration pass runs it, so
        # its linears quantize without imatrix entries.
        return False
    collection = cache.metadata.get("collection")
    if (
        config.get("model_type")
        in ("deepseek_v41", "ernie5_5_moe", mistral_large5_oq.MODEL_TYPE)
        and isinstance(collection, dict)
        and collection.get("uncalibrated_policy") == "preserve_source_precision"
    ):
        return False
    try:
        from omlx.utils.model_loading import (
            _checkpoint_has_mtp_weights,
            _has_mtp_heads,
        )

        if not _has_mtp_heads(config) or not _checkpoint_has_mtp_weights(model_path):
            return False
    except Exception:
        return False
    return not any(".mtp." in key or key.startswith("mtp.") for key in cache.entries)


def _load_or_collect_imatrix(
    model_path: str,
    config: dict,
    *,
    cache_path: str,
    reuse_cache: bool,
    num_samples: int,
    seq_length: int,
    strict: bool,
    trust_remote_code: bool,
    calib_dataset: str = _OQE_CALIB_DATASET,
    progress_callback=None,
    progress_start: float = 13.0,
    progress_end: float = 18.0,
    load_path_factory: Callable[[], str] | None = None,
    stream_calibration: bool = False,
    require_mtp_entries: bool = True,
) -> OQImatrixData:
    path = Path(cache_path)
    expected = _source_imatrix_signature(
        Path(model_path),
        config,
        num_samples=num_samples,
        seq_length=seq_length,
        calib_dataset=calib_dataset,
    )
    if reuse_cache and path.exists():
        cache = _load_oqe_imatrix(path)
        if not (
            _oqe_cache_matches(cache, expected)
            and _oqe_cache_covers_capture_skip(cache, config)
        ):
            logger.info("oQe imatrix: cache metadata mismatch, recollecting %s", path)
        elif stream_calibration and _oqe_cache_load_kind(cache) != "streaming":
            logger.info(
                "oQe imatrix: streaming calibration requested but cache %s was collected as %s, recollecting",
                path,
                _oqe_cache_load_kind(cache) or "an unknown load kind",
            )
        elif require_mtp_entries and _oqe_cache_missing_mtp_entries(
            cache, config, model_path
        ):
            logger.info(
                "oQe imatrix: cache predates MTP-head collection (no mtp.* entries), recollecting %s",
                path,
            )
        elif not _oqe_cache_has_required_expert_coverage(cache):
            logger.info(
                "oQe imatrix: cache missing required expert coverage, recollecting %s",
                path,
            )
        else:
            cache.reused = True
            logger.info("oQe imatrix: using cache %s", path)
            _emit_progress(
                progress_callback,
                "imatrix",
                progress_end,
                f"Using oQe imatrix cache ({len(cache.entries)} entries)",
                {"cache_path": str(path), "entry_count": len(cache.entries)},
            )
            return cache

    logger.info(
        "oQe imatrix: collecting %d samples x %d tokens from %s%s",
        num_samples,
        seq_length,
        calib_dataset,
        " (layer streaming)" if stream_calibration else "",
    )
    if stream_calibration:
        from mlx_lm.tokenizer_utils import load as load_tokenizer

        if is_qwen4_exp_model_type(_stream_source_model_type(config)):
            _qwen4_exp_apply_compat_patch()
        tokenizer = load_tokenizer(
            Path(model_path), {"trust_remote_code": trust_remote_code}
        )
        entries, collection_metadata = _collect_imatrix_streaming(
            model_path,
            tokenizer,
            config,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            trust_remote_code=trust_remote_code,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
            require_mtp_entries=require_mtp_entries,
        )
    else:
        load_path = load_path_factory() if load_path_factory is not None else model_path
        entries, collection_metadata = _collect_imatrix(
            load_path,
            config,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            trust_remote_code=trust_remote_code,
            progress_callback=progress_callback,
            progress_start=progress_start,
            progress_end=progress_end,
        )
    if not entries:
        raise RuntimeError(
            "oQe imatrix collection produced no entries "
            f"(stage={collection_metadata.get('failure_stage', 'unknown')}: "
            f"{collection_metadata.get('failure_reason', 'collector returned no captured activations')})"
        )
    metadata = {
        **expected,
        "capture_skip": sorted(config.get("_oq_imatrix_capture_skip", ())),
        "entry_count": len(entries),
        "load_kind": collection_metadata.get("load_kind", "resident"),
        "collection": collection_metadata,
        "expert_coverage": collection_metadata.get("coverage", {}),
        "requires_expert_counts": bool(
            collection_metadata.get("requires_expert_counts", False)
        ),
        "processed_samples": int(collection_metadata.get("processed_samples", 0)),
    }
    _save_oqe_imatrix(path, entries, metadata)
    logger.info("oQe imatrix: wrote cache %s (%d entries)", path, len(entries))
    return OQImatrixData(
        entries=entries, metadata=metadata, path=str(path), reused=False
    )


def _block_sensitivity_targets(
    block, config: dict, oq_level, *, routed: bool
) -> dict[str, list]:
    base_bits = _base_bits_for_level(oq_level)
    routed_high = next((b for b in _VALID_QUANT_BITS if b > base_bits), None)
    groups: dict[str, list] = {"other": [], "routed": []} if routed else {"other": []}
    flat_leaves = tree_flatten(block.leaf_modules(), is_leaf=nn.Module.is_module)
    if not isinstance(flat_leaves, list):
        return groups
    for path, module in flat_leaves:
        if getattr(getattr(module, "weight", None), "ndim", 0) < 2:
            continue
        if isinstance(module, (nn.Embedding, nn.QuantizedEmbedding)):
            continue
        path = _normalize_quant_path(path)
        if config.get("model_type") == "deepseek_v41" and (
            path.startswith("engram.") or path.endswith("wo_a")
        ):
            continue
        if _is_muse_spark(config):
            path = muse_spark_layout.oq_names(path)[0]
        low: int | None
        if _is_routed_expert(path):
            if not routed or _routed_expert_projection(path) != "down":
                continue
            group, low, high = "routed", base_bits, routed_high
        else:
            low, _, _ = _get_predicate_bits(
                path, config, oq_level, _OQ_DEFAULT_GROUP_SIZE
            )
            group, high = "other", 8
        in_dim = module.weight.shape[-1]
        if hasattr(module, "scales"):
            in_dim = in_dim * 32 // module.bits
            high = min(high or 0, module.bits)
            if low is not None and low >= module.bits:
                lower = [b for b in _VALID_QUANT_BITS if b < module.bits]
                low = max(lower, default=None)
        group_size = _affine_perturb_group_size(_OQ_DEFAULT_GROUP_SIZE, in_dim)
        if low is None or high is None or low >= high or group_size is None:
            continue
        groups[group].append((module, low, high, group_size))
    return groups


def _sensitivity_targets(model, config: dict, oq_level, *, routed: bool) -> dict:
    _, layers = _find_model_layers(model)
    names = {id(module): name for name, module in model.named_modules()}
    targets = {}
    for block in layers or []:
        layer = int(names[id(block)].rsplit(".", 1)[1])
        if layer not in targets:
            targets[layer] = (
                block,
                _block_sensitivity_targets(block, config, oq_level, routed=routed),
            )
    return targets


def _sensitivity_routes(config: dict, oq_level, hadamard: bool) -> bool:
    return _config_expects_moe_expert_counts(config) and (
        hadamard or oq_level in _ROUTED_LAYER_BOOST_LEVELS
    )


def _sensitivity_from_maps(maps: dict, config: dict, oq_level) -> dict:
    for group, scores in maps.items():
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        logger.info(
            f"oQ{oq_level:g}: {group} layer sensitivity (descending): "
            + ", ".join(f"L{i}={s:.4g}" for i, s in ranked)
        )
    if "routed" in maps:
        config["_oq_routed_sensitivity_map"] = {
            str(k): v for k, v in maps["routed"].items()
        }
    return dict(maps["other"])


def _measure_sensitivity_from_model(
    model,
    tokenizer,
    config,
    oq_level,
    calib_dataset="code_multilingual",
    num_samples=32,
    seq_length=256,
    *,
    hadamard: bool = False,
):
    """Measure output-change per-layer sensitivity on an already-loaded model."""
    from omlx import oq_sensitivity

    calib_data = _load_calibration_data(
        tokenizer,
        dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
    )
    if calib_data is None:
        return {}
    targets = _sensitivity_targets(
        model, config, oq_level, routed=_sensitivity_routes(config, oq_level, hadamard)
    )
    if not targets:
        return {}
    architectures = config.get("architectures") or []
    embedding = config.get("model_type") in EMBEDDING_MODEL_TYPES or any(
        arch in EMBEDDING_ARCHITECTURES for arch in architectures
    )
    forward = model if embedding else (getattr(model, "language_model", None) or model)
    maps = oq_sensitivity.layer_fisher(model, forward, calib_data, targets)
    return _sensitivity_from_maps(maps, config, oq_level)


class _StreamedHead(nn.Module):
    def __init__(self, parts: dict, tail):
        super().__init__()
        self.parts = parts
        self._tail = tail

    def __call__(self, hidden):
        return self._tail(hidden)


def _stream_final_norm_eps(config: dict) -> float:
    text = config.get("text_config") or config
    default = 1e-5 if _stream_source_model_type(config) == "muse_glimmer" else 1e-6
    return float(text.get("rms_norm_eps") or default)


def _streamed_output_head(source, config: dict) -> nn.Module:
    model_type = _stream_source_model_type(config)
    if is_qwen4_exp_model_type(model_type):
        built = _streamed_qwen4_exp_final_modules(source, config)
        if built is None:
            raise RuntimeError("qwen4_exp streamed output head missing final modules")
        mixer, head = built
        return _StreamedHead(
            {"mixer": mixer, "head": head}, lambda h: head(mixer._forward(h))
        )
    plan = _streamed_source_plan(source, config)
    base = _STREAM_TEXT_LAYER_PREFIX[: -len("model.layers.")]
    head_key = f"{base}lm_head.weight"
    if head_key not in plan:
        head_key = _STREAM_EMBED_KEY
    weight = plan.pop(head_key)
    text = config.get("text_config") or config
    glimmer = None
    if model_type == "muse_glimmer":
        from mlx_vlm.models.muse_glimmer.config import ModelConfig

        glimmer = ModelConfig.from_dict(config).text_config
    width = int(weight.shape[1])
    eps = (
        float(glimmer.rms_norm_eps)
        if glimmer is not None
        else _stream_final_norm_eps(config)
    )
    norm = nn.RMSNorm(width, eps=eps)
    norm.weight = plan.pop(f"{base}model.norm.weight")
    if model_type == "minimax_m3_vl" and text.get("use_gemma_norm", True):
        norm.weight = 1.0 + norm.weight.astype(mx.float32)
    head = nn.Linear(width, int(weight.shape[0]), bias=False)
    head.weight = weight
    parts: dict[str, nn.Module] = {"norm": norm, "head": head}
    if _is_hy_v4_config(config):
        parts["collapse"] = _streamed_hy_v4_hc_head(plan, config)

    def tail(hidden):
        if "collapse" in parts:
            hidden = parts["collapse"](hidden)
        elif hidden.ndim == 4:
            hidden = hidden.mean(axis=2)
        if glimmer is not None:
            logits = head(norm(hidden)) * glimmer.output_multiplier
            cap = glimmer.final_logit_softcapping
            return mx.tanh(logits / cap) * cap
        if not _is_muse_spark(config):
            return head(norm(hidden))
        out = head(norm(hidden).astype(weight.dtype)).astype(mx.float32)
        cap = float(text["final_logit_softcapping"])
        return mx.tanh(out * float(text["output_multiplier"]) / cap) * cap

    return _StreamedHead(parts, tail)


def _measure_sensitivity_streaming(
    model_path,
    config: dict,
    oq_level,
    *,
    calib_dataset: str = "code_multilingual",
    num_samples: int = _SENS_NUM_SAMPLES,
    seq_length: int = _SENS_SEQ_LENGTH,
    trust_remote_code: bool = False,
    hadamard: bool = False,
) -> dict[int, float]:
    """Measure output-change per-layer sensitivity with one decoder layer resident."""
    from omlx import oq_sensitivity

    source = Path(model_path)
    model_type = _stream_source_model_type(config)
    is_qwen4_exp = is_qwen4_exp_model_type(model_type)
    is_glm5_next = model_type == "glm5_next"
    is_hy_v4 = _is_hy_v4_config(config)
    if is_qwen4_exp:
        _qwen4_exp_apply_compat_patch()
    tokenizer = load_mlx_lm_tokenizer(source, {"trust_remote_code": trust_remote_code})
    calib_data = _load_calibration_data(
        tokenizer,
        dataset=calib_dataset,
        num_samples=num_samples,
        seq_length=seq_length,
    )
    if calib_data is None:
        return {}

    def embed_rows(weight, lo: int, hi: int):
        rows = _streamed_embed(weight, calib_data[lo:hi], config)
        if is_qwen4_exp:
            rows, _, _ = _streamed_qwen4_exp_state(config, calib_data[lo:hi], rows)
        elif is_glm5_next:
            rows, _ = _streamed_glm5_next_state(config, rows)
        elif is_hy_v4:
            rows, _, _ = _streamed_hy_v4_state(config, calib_data[lo:hi], rows)
        mx.eval(rows)
        return rows

    embed_weight = _streamed_embed_weight(source, config)
    embedded = _streamed_embed(embed_weight, calib_data[:1], config)
    mx.eval(embedded)
    walk = _prepare_streamed_walk_inputs(
        config, calib_data, embedded, embed_inputs=False
    )
    del embedded
    row_ranges = [(row, row + 1) for row in range(int(calib_data.shape[0]))]
    inputs = [embed_rows(embed_weight, lo, hi) for lo, hi in row_ranges]
    del embed_weight
    mx.clear_cache()
    slot_states = (
        walk["slot_states"](row_ranges)
        if walk["slot_states"] is not None
        else [walk["position_ids"]] * len(row_ranges)
    )
    routed = _sensitivity_routes(config, oq_level, hadamard)

    def runner(layer_idx: int, block):
        mask = _streamed_layer_mask(walk, layer_idx, block)

        def run(row: int, x):
            out, _ = _forward_layer_result(
                block, x, mask, slot_states[row], layer_idx=layer_idx
            )
            if out is None:
                raise RuntimeError(
                    f"streamed layer {layer_idx}: {type(block).__name__} forward "
                    "failed for every calling convention"
                )
            return out

        return run

    def forward_layers():
        for layer_idx, block, _ in _iter_streamed_layer_blocks(
            source, config, trust_remote_code=trust_remote_code
        ):
            yield layer_idx, block, runner(layer_idx, block)
            del block

    def reverse_layers():
        for layer_idx, block, _ in _iter_streamed_layer_blocks(
            source, config, trust_remote_code=trust_remote_code, reverse=True
        ):
            groups = _block_sensitivity_targets(block, config, oq_level, routed=routed)
            yield layer_idx, block, runner(layer_idx, block), groups
            del block, groups

    maps = oq_sensitivity.streamed_layer_fisher(
        inputs,
        forward_layers(),
        functools.partial(_streamed_output_head, source, config),
        reverse_layers(),
    )
    return _sensitivity_from_maps(maps, config, oq_level)


def _measure_sensitivity(
    model_path: str,
    config: dict,
    oq_level,
    calib_dataset="code_multilingual",
    num_samples=32,
    seq_length=256,
    trust_remote_code: bool = False,
    hadamard: bool = False,
):
    """Measure sensitivity by loading model temporarily. Used by streaming path."""
    try:
        model, tokenizer = _load_calibration_model(
            model_path, config, trust_remote_code=trust_remote_code, mtp_mode="vlm_only"
        )
    except Exception:
        return {}

    sensitivity = _measure_sensitivity_from_model(
        model,
        tokenizer,
        config,
        oq_level,
        calib_dataset,
        num_samples,
        seq_length,
        hadamard=hadamard,
    )
    del model, tokenizer
    mx.synchronize()
    mx.clear_cache()
    return sensitivity


_AFFINE_GROUP_SIZES = (32, 64, 128)


def _affine_perturb_group_size(group_size: int, in_dim: int):
    """Group size for an affine perturbation re-quant of a row of ``in_dim``.

    The sensitivity perturbation always re-quantizes with ``mode="affine"``,
    and affine kernels only implement group sizes 32/64/128. The source
    module's own group size is therefore not always reusable: nvfp4 modules
    carry ``group_size=16``, which mx.quantize rejects. Keep the module's size
    whenever affine supports it, so affine/mxfp4/mxfp8 sources perturb exactly
    as before; otherwise take the supported size closest to it (smallest on a
    tie) that still divides the row. Returns None when none divides it, in
    which case the module cannot be perturbed and is skipped.
    """
    usable = [g for g in _AFFINE_GROUP_SIZES if in_dim % g == 0]
    if not usable:
        return None
    if group_size in usable:
        return group_size
    return min(usable, key=lambda g: (abs(g - group_size), g))


def _build_proxy_for_sensitivity(
    model_path: str,
    *,
    config: dict | None = None,
    dtype: str,
    working_dir: str | None = None,
    trust_remote_code: bool = False,
    preserve_mtp: bool = False,
) -> Path:
    """Build a temporary uniform 4-bit proxy for calibration passes.

    Used when the source model exceeds the live calibration budget and
    full-fp16 sensitivity measurement / oQe imatrix collection is not feasible. The
    proxy keeps oQ data-driven; without it, quantize_oq_streaming aborts
    the run with a RuntimeError.

    ``working_dir`` controls where the proxy is written. Defaults to the
    system temp dir when None, but callers should pass the parent of the
    output directory so the proxy lands on the same volume the user has
    already provisioned for the quantized output. This avoids the trap of
    Linux ``/tmp`` being tmpfs (RAM-backed), which would defeat the whole
    point of the OOM-driven proxy.

    ``preserve_mtp`` keeps the MTP head in the proxy so the imatrix head
    pass can exercise its linears; sensitivity-only proxies leave it off.

    The caller is responsible for deleting the returned directory.
    """
    # Reserve a unique temp name and let the streaming writer create it.
    proxy_dir = Path(tempfile.mkdtemp(prefix="omlx_oq_proxy_", dir=working_dir))
    shutil.rmtree(proxy_dir)
    _build_streaming_proxy_for_sensitivity(
        model_path,
        proxy_dir,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        preserve_mtp=preserve_mtp,
    )
    return proxy_dir


def _build_streaming_proxy_for_sensitivity(
    model_path: str,
    output_path: Path,
    *,
    dtype: str,
    trust_remote_code: bool = False,
    preserve_mtp: bool = False,
) -> None:
    """Build a loadable 4-bit sensitivity proxy without loading the source."""
    del trust_remote_code

    source, output = Path(model_path), Path(output_path)
    if output.exists():
        raise ValueError(f"Proxy output directory already exists: {output}")

    config = json.loads((source / "config.json").read_text())
    _validate_oq_dtype_for_model(config, dtype)
    target_dtype = mx.bfloat16 if dtype == "bfloat16" else mx.float16

    weight_files = _source_weight_files(source)
    if not weight_files:
        raise ValueError(f"No .safetensors files found in {model_path}")

    all_weights = _LazyTensorIndex(weight_files, config=config)
    all_weights, cast_predicate, _ = _discover_or_fallback_sanitize(
        all_weights,
        config,
        source=source,
        text_only=False,
        preserve_mtp=preserve_mtp,
        allow_eager=False,
    )

    config["_oq_non_quantizable"] = _build_non_quantizable_set(config)
    config["_oq_use_budget_plan"] = False
    config["_oq_boost_map"] = {}
    output.mkdir(parents=True, exist_ok=False)

    base_bits, base_gs, base_mode = _PROXY_QUANT_BITS, _PROXY_QUANT_GROUP_SIZE, "affine"
    quantization_config = {"group_size": base_gs, "bits": base_bits, "mode": base_mode}
    writer = _ShardWriter(output)

    def _proxy_spec(tensor_name: str, _shape) -> tuple[int | None, int, str]:
        pred = universal_quant_predicate(tensor_name, None, config, _PROXY_QUANT_BITS)
        gs = (
            _QWEN4_EXP_NGRAM_GROUP_SIZE
            if _is_qwen4_exp_ngram_embedding_tensor(tensor_name, config)
            else base_gs
        )
        return (base_bits if pred is not False else None, gs, base_mode)

    per_layer_config = _stream_quantize_tensors(
        all_weights,
        writer,
        config,
        target_dtype=target_dtype,
        cast_predicate=cast_predicate,
        base_spec=(base_bits, base_gs, base_mode),
        get_spec=_proxy_spec,
        preserve_mtp=preserve_mtp,
    )

    del all_weights
    mx.synchronize()
    mx.clear_cache()
    writer.flush()
    writer.finalize_filenames()
    if writer.shard_idx > 1:
        writer.write_index()

    _finalize_quant_config(
        source,
        output,
        config,
        quantization_config,
        per_layer_config,
        dtype,
        preserve_mtp=preserve_mtp,
    )


def _measure_sensitivity_from_quantized_model(
    model_path: str,
    config: dict,
    oq_level,
    calib_dataset="code_multilingual",
    num_samples=32,
    seq_length=256,
    trust_remote_code: bool = False,
    hadamard: bool = False,
):
    """Measure output-change sensitivity on a quantized model."""
    if config.get("model_type") == "ernie5_5_moe":
        return ernie5_5_oq.measure_sensitivity(
            model_path,
            bits=_base_bits_for_level(oq_level),
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
        )
    if config.get("model_type") == mistral_large5_oq.MODEL_TYPE:
        return mistral_large5_oq.measure_sensitivity(
            model_path,
            config,
            oq_level,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
        )
    try:
        model, tokenizer = _load_calibration_model(
            model_path,
            config,
            trust_remote_code=trust_remote_code,
            mtp_mode="always_lm",
            use_lm_config_override=False,
        )
    except Exception:
        return {}

    if config.get("model_type") == "glm_moe_dsa":
        capped_samples = min(num_samples, 16)
        capped_seq = min(seq_length, 128)
        if capped_samples != num_samples or capped_seq != seq_length:
            logger.info(
                "GLM MoE DSA proxy sensitivity: capping calibration to "
                f"{capped_samples} samples x {capped_seq} tokens"
            )
        num_samples, seq_length = capped_samples, capped_seq

    try:
        return _measure_sensitivity_from_model(
            model,
            tokenizer,
            config,
            oq_level,
            calib_dataset,
            num_samples,
            seq_length,
            hadamard=hadamard,
        )
    finally:
        del model, tokenizer
        mx.synchronize()
        mx.clear_cache()
